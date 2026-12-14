"""
Bot-suggested speculative trades.

The bot proposes; you decide. A suggestion is a Telegram message with the
research, a size and an exit plan, and ½× / ✅ / 2× / ❌ buttons. Nothing is
ever bought without a press.

Pipeline (code filters run BEFORE the paid Claude research):
  1. Candidates: CoinGecko new + trending coins (coin_researcher.get_new_coins),
     daily while the sleeve has a budget; plus /newcoins results.
  2. prefilter(): a trading Binance USDT pair; not excluded/leveraged/core/
     already in the sleeve; Binance 24h volume and trading-history minimums;
     CoinGecko price matches Binance (several tokens share a ticker — a
     mismatch means it's probably not the same coin); not cooling down after
     you dismissed it; daily cap not reached.
  3. Claude research must say "buy" with score ≥ SPEC_SUGGEST_MIN_SCORE.
     Research reads the project's own marketing, which can talk a model into
     a high score — that's why step 2 exists and why you approve.
  4. Size = a share of the budget (capped by room), exits = the sleeve's
     default stop + SPEC_SUGGEST_TP_PCT. At approval it's re-checked
     (spec_sleeve.check_open) and refused if the price drifted too far.

Every suggestion is recorded — taken, dismissed or expired — and its 7- and
30-day returns are filled in later, so you can see whether the bot's spec
picks are any good (and whether the ones you took beat the ones you didn't).
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass

import config
import universe
import risk_settings
import spec_sleeve

logger = logging.getLogger(__name__)

STATE_KEY = "spec_suggestions"
MAX_RECORDS = 300
DAY = 86400


# ── Ledger ──────────────────────────────────────────────────────────────────

def load() -> list[dict]:
    import database as db
    raw = db.get_state(STATE_KEY)
    return json.loads(raw) if raw else []


def save(records: list[dict]) -> None:
    import database as db
    db.set_state(STATE_KEY, json.dumps(records[-MAX_RECORDS:]))


def add(rec: dict) -> None:
    records = load()
    records.append(rec)
    save(records)


def mark(sid: str, status: str, **extra) -> None:
    records = load()
    for r in records:
        if r["id"] == sid:
            r["status"] = status
            r.update(extra)
    save(records)


def sent_today(records: list[dict], now: float | None = None) -> int:
    today = time.strftime("%Y-%m-%d", time.localtime(now or time.time()))
    return sum(1 for r in records
               if time.strftime("%Y-%m-%d", time.localtime(r["created_at"])) == today)


def blocked_reason(symbol: str, records: list[dict], now: float | None = None) -> str | None:
    """Why `symbol` mustn't be suggested now (cooldown / already pending), or None."""
    now = now or time.time()
    cooldown = config.SPEC_SUGGEST_COOLDOWN_DAYS * DAY
    for r in reversed(records):
        if r["symbol"] != symbol:
            continue
        live = now - r["created_at"] < config.SPEC_SUGGEST_TTL_HOURS * 3600
        if r["status"] == "pending" and live:
            return "a suggestion for it is already waiting for you"
        # a "pending" past its TTL was orphaned (e.g. by a restart): treat as expired
        passed = r["status"] in ("dismissed", "expired") or (r["status"] == "pending" and not live)
        if passed and now - r.get("decided_at", r["created_at"]) < cooldown:
            return f"you passed on it less than {config.SPEC_SUGGEST_COOLDOWN_DAYS} days ago"
    return None


# ── Filters ─────────────────────────────────────────────────────────────────

def prefilter(exchange, base: str, cg_price: float | None,
              records: list[dict], now: float | None = None) -> str | None:
    """
    Cheap code checks before any Claude research. Returns the reason a coin
    is rejected, or None if it may go on to research.
    """
    base = base.upper()
    symbol = f"{base}/USDT"
    if base in config.SPEC_EXCLUDED_BASES or spec_sleeve._LEVERAGED.match(base):
        return "stablecoin / fiat / wrapped / leveraged token"
    if universe.is_core(symbol):
        return "core coin"
    try:
        if symbol in spec_sleeve.load()["positions"]:
            return "already in the spec sleeve"
    except Exception:
        pass
    reason = blocked_reason(symbol, records, now)
    if reason:
        return reason

    if not exchange.markets:
        exchange.load_markets()
    market = exchange.markets.get(symbol)
    if not market or not market.get("spot", True) or market.get("active") is False:
        return f"no trading {config.EXCHANGE_NAME} USDT pair"

    ticker = exchange.fetch_ticker(symbol)
    price = float(ticker.get("last") or 0)
    qv = float(ticker.get("quoteVolume") or 0)
    if qv < config.SPEC_SUGGEST_MIN_VOLUME_USD:
        return f"{config.EXCHANGE_NAME} 24h volume ${qv:,.0f} below ${config.SPEC_SUGGEST_MIN_VOLUME_USD:,.0f}"
    if not cg_price or price <= 0 or \
            abs(price / cg_price - 1) > config.SPEC_SUGGEST_PRICE_MATCH_PCT:
        return (f"CoinGecko price ${cg_price or 0:,.8g} doesn't match {config.EXCHANGE_NAME} ${price:,.8g} "
                f"— probably a different token with the same ticker")

    first = exchange.fetch_ohlcv(symbol, "1d", since=1_500_000_000_000, limit=1)
    if not first:
        return f"no {config.EXCHANGE_NAME} trading history"
    age_days = ((now or time.time()) * 1000 - first[0][0]) / (DAY * 1000)
    if age_days < config.SPEC_SUGGEST_MIN_AGE_DAYS:
        return f"only {age_days:.0f} days of {config.EXCHANGE_NAME} history (< {config.SPEC_SUGGEST_MIN_AGE_DAYS})"
    return None


def passes_research(report: dict) -> bool:
    return (report.get("verdict") == "buy"
            and float(report.get("investment_score") or 0) >= config.SPEC_SUGGEST_MIN_SCORE)


# ── A suggestion ────────────────────────────────────────────────────────────

@dataclass
class Suggestion:
    id: str
    plan: spec_sleeve.SpecPlan
    report: dict
    size_options: dict[float, float]          # 0.5 / 2.0 → dollars (only if valid & different)


def proposed_usd(budget: float, room: float) -> float:
    floor = config.MIN_TRADE_USD
    usd = max(floor, round(budget * config.SPEC_SUGGEST_BUDGET_SHARE, 2))
    return min(usd, room)


def build(exchange, report: dict, core_value: float, usdt_free: float) -> Suggestion:
    """Size it, re-run every sleeve check, and work out the ½× / 2× choices.
    Raises ValueError if the sleeve can't take it."""
    base = str(report["symbol"]).upper()
    budget = risk_settings.spec_budget(core_value)
    room = spec_sleeve.room(budget, spec_sleeve.load())
    usd = proposed_usd(budget, room)
    plan = spec_sleeve.check_open(exchange, base, usd, config.SPEC_DEFAULT_STOP_PCT,
                                  config.SPEC_SUGGEST_TP_PCT, core_value, usdt_free)
    options = {}
    for mult in (0.5, 2.0):
        alt = round(min(room, max(config.MIN_TRADE_USD, usd * mult)), 2)
        if abs(alt - usd) < 0.01 or alt > usdt_free - 1.0:
            continue
        try:
            spec_sleeve.check_open(exchange, base, alt, plan.stop_pct, plan.tp_pct,
                                   core_value, usdt_free)
        except ValueError:
            continue
        options[mult] = alt
    return Suggestion(id=str(uuid.uuid4()), plan=plan, report=report, size_options=options)


def record(s: Suggestion, now: float | None = None) -> None:
    add({
        "id": s.id, "symbol": s.plan.symbol, "coin_id": s.report.get("coin_id"),
        "score": s.report.get("investment_score"), "usd": s.plan.usd,
        "price": s.plan.price, "created_at": int(now or time.time()),
        "status": "pending", "research_id": s.report.get("_db_id"),
    })


def describe(s: Suggestion) -> str:
    """Plain-text suggestion message."""
    r, p = s.report, s.plan
    risks = r.get("risks") or []
    opps = r.get("opportunities") or []
    lines = [
        f"💡 SPEC SUGGESTION — {r.get('name', p.symbol)} ({p.symbol})",
        f"Research score {r.get('investment_score')}/100 · verdict {r.get('verdict')}",
        "",
        str(r.get("summary") or "").strip(),
    ]
    if opps:
        lines += ["", "Upside: " + "; ".join(map(str, opps[:3]))]
    if risks:
        lines += ["Risks:  " + "; ".join(map(str, risks[:4]))]
    lines += [
        "",
        f"Proposed: buy ${p.usd:.2f} @ ~${p.price:,.8g}",
        f"Exit: stop −{p.stop_pct:.0%} ({p.stop_type}), take-profit +{p.tp_pct:.0%}",
        f"Sleeve room after: ${p.room_after:.2f} of ${p.budget:.2f}",
    ]
    for w in p.warnings:
        lines.append(f"⚠️ {w}")
    lines += [
        "",
        "The research reads the project's own materials and can be fooled — this is a "
        "speculation, sized so the sleeve budget caps the loss.",
        f"⏰ Valid {config.SPEC_SUGGEST_TTL_HOURS} h · ❌ = don't suggest it again for "
        f"{config.SPEC_SUGGEST_COOLDOWN_DAYS} days",
    ]
    return "\n".join(lines)


def drift_reason(s: Suggestion, price_now: float) -> str | None:
    if s.plan.price <= 0:
        return None
    drift = price_now / s.plan.price - 1
    if abs(drift) > config.SPEC_SUGGEST_MAX_DRIFT_PCT:
        return (f"price moved {drift:+.0%} since the suggestion "
                f"(limit ±{config.SPEC_SUGGEST_MAX_DRIFT_PCT:.0%}) — not bought")
    return None


# ── Forward record ──────────────────────────────────────────────────────────

def update_outcomes(exchange, now: float | None = None) -> int:
    """Fill in 7- and 30-day returns for suggestions old enough. Returns how many."""
    now = now or time.time()
    records = load()
    changed = 0
    prices: dict[str, float] = {}
    for r in records:
        for days, key in ((7, "ret_7d"), (30, "ret_30d")):
            if key in r or now - r["created_at"] < days * DAY or not r.get("price"):
                continue
            sym = r["symbol"]
            if sym not in prices:
                try:
                    prices[sym] = float(exchange.fetch_ticker(sym)["last"])
                except Exception:
                    prices[sym] = 0.0
            if prices[sym] > 0:
                r[key] = round(prices[sym] / r["price"] - 1, 4)
                changed += 1
    if changed:
        save(records)
    return changed


def describe_record(records: list[dict]) -> str:
    """How the bot's spec picks did — taken vs passed on."""
    if not records:
        return "No spec suggestions yet."

    def stats(rs, key):
        vals = [r[key] for r in rs if key in r]
        if not vals:
            return "—"
        avg = sum(vals) / len(vals)
        wins = sum(1 for v in vals if v > 0)
        return f"avg {avg:+.0%}, {wins}/{len(vals)} up"

    taken = [r for r in records if r["status"] == "taken"]
    passed = [r for r in records if r["status"] in ("dismissed", "expired")]
    lines = [f"💡 Spec suggestions: {len(records)} sent · {len(taken)} taken · "
             f"{len(passed)} passed on",
             f"Taken   7d: {stats(taken, 'ret_7d')}   30d: {stats(taken, 'ret_30d')}",
             f"Passed  7d: {stats(passed, 'ret_7d')}   30d: {stats(passed, 'ret_30d')}",
             "", "Recent:"]
    for r in records[-6:][::-1]:
        ret = r.get("ret_30d", r.get("ret_7d"))
        lines.append(f"  {time.strftime('%m-%d', time.localtime(r['created_at']))} "
                     f"{r['symbol']:<12} score {r.get('score')}  {r['status']:<9}"
                     + (f"  {ret:+.0%}" if ret is not None else ""))
    return "\n".join(lines)
