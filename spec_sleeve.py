"""
Speculative sleeve — a ring-fenced budget for trades YOU choose.

    /spec PEPE 8 [stop 30 | nostop] [tp 50]     open (asks ✅ first)
    /spec close PEPE                            sell it (asks ✅ first)
    /spec                                       budget, room, open positions
    /spec reset                                 forget realised losses

Rules (code-enforced, not advisory):
- Budget: /risk spec_budget $20 or 10%, capped at RISK_CEILINGS (25% of the
  core portfolio). Room = budget − cost of open positions + realised LOSSES
  (gains don't extend it) — so across trades you can lose at most the
  budget until you raise it or /spec reset.
- Coins: must be a trading Binance /USDT pair; not a core coin
  (universe.is_core: UNIVERSE + SYMBOLS) or one with a core position; not a stablecoin, fiat,
  wrapped or leveraged token. Thin 24h volume is a warning, not a refusal —
  you decide.
- Exits are chosen per trade: a stop % (market STOP_LOSS where the pair
  allows it — stop-limits can be gapped through on thin coins), a take-profit
  % the bot executes without asking again (you approved it with the trade),
  or no stop at all (the budget caps the loss).
- Accounting: the circuit breakers judge the CORE portfolio as if spec trades
  never happened. A spec buy only moves cash into a coin; spec P&L (open and
  realised) is taken out of the breaker total (core_view), so a speculative
  loss can't halt your main strategy — the budget is the sleeve's breaker.

State lives in bot_state["spec_sleeve"]:
    {"positions": {"PEPE/USDT": {"qty", "cost", "stop_pct", "tp_pct",
                                 "opened_at"}},
     "realised_pnl": float}
"""
from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field

import config
import universe
import risk_settings

logger = logging.getLogger(__name__)

STATE_KEY = "spec_sleeve"
_LEVERAGED = re.compile(r".+(UP|DOWN|BULL|BEAR)$")


# ── Ledger ──────────────────────────────────────────────────────────────────

def load() -> dict:
    import database as db
    raw = db.get_state(STATE_KEY)
    state = json.loads(raw) if raw else {}
    state.setdefault("positions", {})
    state.setdefault("realised_pnl", 0.0)
    return state


def save(state: dict) -> None:
    import database as db
    db.set_state(STATE_KEY, json.dumps(state))


def record_open(symbol: str, qty: float, cost: float,
                stop_pct: float | None, tp_pct: float | None) -> None:
    state = load()
    pos = state["positions"].get(symbol)
    if pos:   # adding to an open spec position: average in, latest exits win
        pos["qty"] += qty
        pos["cost"] += cost
        # "nostop" on an add-on places no new stop, so the old one (and its
        # percentage) still stands; likewise a missing tp keeps the old one
        pos.update(stop_pct=pos.get("stop_pct") if stop_pct is None else stop_pct,
                   tp_pct=pos.get("tp_pct") if tp_pct is None else tp_pct)
    else:
        state["positions"][symbol] = {"qty": qty, "cost": cost, "stop_pct": stop_pct,
                                      "tp_pct": tp_pct, "opened_at": int(time.time())}
    save(state)


def record_close(symbol: str, proceeds: float) -> float:
    """Close a position at `proceeds` USD; returns its realised P&L."""
    state = load()
    pos = state["positions"].pop(symbol, None)
    if not pos:
        return 0.0
    pnl = proceeds - pos["cost"]
    state["realised_pnl"] = state.get("realised_pnl", 0.0) + pnl
    save(state)
    return pnl


def record_sell(symbol: str, qty_sold: float, proceeds: float) -> float:
    """
    Book a sell the bot placed. A full fill closes the position; a partial
    fill closes only that share (its slice of the cost) and the rest stays
    open in the ledger. Returns the realised P&L of what was sold.
    """
    state = load()
    pos = state["positions"].get(symbol)
    if not pos or qty_sold <= 0:
        return 0.0
    if qty_sold >= pos["qty"] * (1 - 1e-6):
        state["positions"].pop(symbol)
        cost_sold = pos["cost"]
    else:
        cost_sold = pos["cost"] * qty_sold / pos["qty"]
        pos["qty"] -= qty_sold
        pos["cost"] -= cost_sold
    pnl = proceeds - cost_sold
    state["realised_pnl"] = state.get("realised_pnl", 0.0) + pnl
    save(state)
    return pnl


def reset_losses() -> float:
    state = load()
    old = state.get("realised_pnl", 0.0)
    state["realised_pnl"] = 0.0
    save(state)
    return old


# ── Accounting ──────────────────────────────────────────────────────────────

def open_cost(state: dict) -> float:
    return sum(p["cost"] for p in state["positions"].values())


def room(budget: float, state: dict) -> float:
    """What may still be put at risk: budget − open cost + realised losses."""
    return max(0.0, budget - open_cost(state) + min(0.0, state.get("realised_pnl", 0.0)))


def core_view(full: dict, state: dict, sleeve: str = "spec") -> dict:
    """
    The portfolio as the CORE strategy and its circuit breakers should see
    it: a sleeve's holdings removed (only the ledger qty — any coins of that
    kind you hold outside the sleeve stay core), and its P&L taken out of
    the total. Adds full[sleeve] with the sleeve's own numbers. Apply once
    per sleeve (spec, then fear): "gross_total_usd" stays the whole account.
    """
    holdings = {b: dict(h) for b, h in full["holdings"].items()}
    spec_value = 0.0
    for symbol, pos in state["positions"].items():
        base = symbol.split("/")[0]
        h = holdings.get(base)
        if not h:
            continue
        price = h.get("price") or 0.0
        spec_qty = min(pos["qty"], h.get("amount", 0.0))
        spec_value += spec_qty * price
        left = max(0.0, h.get("amount", 0.0) - spec_qty)
        if left * price < 0.01:
            holdings.pop(base)
        else:
            h.update(amount=round(left, 8), usd_value=round(left * price, 2))

    cost = open_cost(state)
    realised = state.get("realised_pnl", 0.0)
    pnl = (spec_value - cost) + realised
    core_total = full["total_usd"] - pnl
    core_crypto = max(0.0, full["total_crypto_usd"] - spec_value)
    return {
        **full,
        "holdings": holdings,
        "total_usd": round(core_total, 2),
        "total_crypto_usd": round(core_crypto, 2),
        "crypto_alloc_pct": round(core_crypto / core_total * 100, 1) if core_total > 0 else 0,
        sleeve: {"value": round(spec_value, 2), "open_cost": round(cost, 2),
                 "realised_pnl": round(realised, 2), "pnl": round(pnl, 2),
                 "positions": len(state["positions"])},
        "gross_total_usd": full.get("gross_total_usd", full["total_usd"]),
    }


# ── Opening a trade ─────────────────────────────────────────────────────────

@dataclass
class SpecPlan:
    symbol: str
    usd: float
    price: float
    stop_pct: float | None
    tp_pct: float | None
    stop_type: str | None          # "STOP_LOSS" | "STOP_LOSS_LIMIT" | None
    budget: float
    room_after: float
    quote_volume: float | None
    warnings: list[str] = field(default_factory=list)


def parse_open(args: list[str]) -> tuple[str, float, float | None, float | None]:
    """['PEPE', '8', 'stop', '30', 'tp', '50'] → ('PEPE', 8.0, 0.30, 0.50)."""
    if len(args) < 2:
        raise ValueError("usage: /spec COIN DOLLARS [stop 30 | nostop] [tp 50]")
    base = args[0].upper().split("/")[0]
    try:
        usd = float(args[1].replace("$", "").replace(",", ""))
    except ValueError:
        raise ValueError(f"'{args[1]}' isn't a dollar amount")
    stop, tp, rest = config.SPEC_DEFAULT_STOP_PCT, None, [a.lower() for a in args[2:]]
    i = 0
    while i < len(rest):
        word = rest[i]
        if word == "nostop":
            stop, i = None, i + 1
            continue
        if word in ("stop", "tp") and i + 1 < len(rest):
            try:
                pct = float(rest[i + 1].rstrip("%")) / 100.0
            except ValueError:
                raise ValueError(f"'{rest[i + 1]}' isn't a percent")
            if word == "stop":
                if not 0 < pct < 1:
                    raise ValueError("stop must be between 0% and 100% below entry")
                stop = pct
            else:
                if pct <= 0:
                    raise ValueError("tp must be above 0%")
                tp = pct
            i += 2
            continue
        raise ValueError(f"don't understand '{word}' — use stop 30, nostop, tp 50")
    return base, usd, stop, tp


def stop_type_for(market: dict) -> str:
    """A market stop where the pair allows it, else a stop-limit."""
    order_types = ((market.get("info") or {}).get("orderTypes")) or []
    return "STOP_LOSS" if "STOP_LOSS" in order_types else "STOP_LOSS_LIMIT"


def check_open(exchange, base: str, usd: float, stop_pct: float | None,
               tp_pct: float | None, core_value: float, usdt_free: float) -> SpecPlan:
    """Every code-level check before a spec buy. Raises ValueError with the reason."""
    symbol = f"{base}/USDT"
    if base in config.SPEC_EXCLUDED_BASES or _LEVERAGED.match(base):
        raise ValueError(f"{base} can't be spec-traded (stablecoin, fiat, wrapped "
                         f"or leveraged token)")
    if universe.is_core(symbol):
        raise ValueError(f"{base} is a core coin (in the bot's universe) — the bot trades "
                         f"it; spec is for others")
    try:
        import database as db
        if db.get_position(symbol)["qty"] > 0:
            raise ValueError(f"the core strategy holds a {base} position — close it first")
    except ValueError:
        raise
    except Exception:
        pass

    if not exchange.markets:
        exchange.load_markets()
    market = exchange.markets.get(symbol)
    if not market or not market.get("spot", True) or market.get("active") is False:
        raise ValueError(f"{symbol} isn't a trading {config.EXCHANGE_NAME} spot pair")

    budget = risk_settings.spec_budget(core_value)
    if budget <= 0:
        raise ValueError("the spec sleeve is off — set a budget: /risk spec_budget $20 or 10%")
    state = load()
    available = room(budget, state)
    if usd > available + 1e-9:
        raise ValueError(f"${usd:.2f} is over the sleeve's room: ${available:.2f} left "
                         f"of a ${budget:.2f} budget")

    min_cost = float(((market.get("limits") or {}).get("cost") or {}).get("min")
                     or config.EXCHANGE_MIN_NOTIONAL_FALLBACK)
    floor = max(config.MIN_TRADE_USD, round(min_cost * 1.05, 2))
    if usd < floor:
        raise ValueError(f"minimum spec trade is ${floor:.2f} for {symbol}")
    if usdt_free < usd + 1.0:
        raise ValueError(f"not enough spendable USDT: ${usdt_free:.2f}")

    ticker = exchange.fetch_ticker(symbol)
    price = float(ticker.get("last") or 0)
    if price <= 0:
        raise ValueError(f"no price for {symbol}")
    qv = ticker.get("quoteVolume")
    warnings = []
    if qv is not None and float(qv) < config.SPEC_MIN_QUOTE_VOLUME_USD:
        warnings.append(f"thin market: ${float(qv):,.0f} traded in 24h — "
                        f"fills and stops can slip badly")
    if stop_pct is None:
        warnings.append("no stop: this position can go to zero (your budget caps the loss)")

    stop_type = None
    if stop_pct is not None:
        stop_type = stop_type_for(market)
        if stop_type == "STOP_LOSS_LIMIT":
            warnings.append(f"{symbol} only allows stop-limit orders: the stop's limit sits "
                            f"{config.SPEC_STOP_LIMIT_GAP:.0%} under the trigger and may not "
                            f"fill in a fast drop")

    return SpecPlan(symbol=symbol, usd=round(usd, 2), price=price, stop_pct=stop_pct,
                    tp_pct=tp_pct, stop_type=stop_type, budget=budget,
                    room_after=available - usd,
                    quote_volume=float(qv) if qv is not None else None,
                    warnings=warnings)


def describe_plan(plan: SpecPlan) -> str:
    """Plain-text approval prompt for a spec buy."""
    exits = []
    if plan.stop_pct is not None:
        exits.append(f"stop −{plan.stop_pct:.0%} (≈${plan.price * (1 - plan.stop_pct):,.8g}, "
                     f"{plan.stop_type})")
    else:
        exits.append("no stop")
    if plan.tp_pct is not None:
        exits.append(f"take-profit +{plan.tp_pct:.0%} (≈${plan.price * (1 + plan.tp_pct):,.8g}) "
                     f"— the bot sells there without asking again")
    lines = [
        "🎲 SPECULATIVE TRADE — CONFIRM",
        "",
        f"Buy ${plan.usd:.2f} of {plan.symbol} @ ~${plan.price:,.8g}",
        f"Exit: {', '.join(exits)}",
        f"Sleeve: ${plan.room_after:.2f} room left after this, of a ${plan.budget:.2f} budget",
    ]
    if plan.quote_volume is not None:
        lines.append(f"24h volume: ${plan.quote_volume:,.0f}")
    for w in plan.warnings:
        lines.append(f"⚠️ {w}")
    lines += ["", "Spec losses don't trip the main circuit breakers — the budget is the limit.",
              "⏰ Expires in 5 minutes"]
    return "\n".join(lines)


def describe(state: dict, budget: float, prices: dict[str, float]) -> str:
    """Plain-text sleeve status for /spec."""
    lines = [f"🎲 Spec sleeve — budget {risk_settings.spec_budget_label()} "
             f"(${budget:.2f} now), room ${room(budget, state):.2f}"]
    if not state["positions"]:
        lines.append("No open spec positions.")
    for symbol, p in state["positions"].items():
        price = prices.get(symbol)
        if price:
            value = p["qty"] * price
            pnl = value - p["cost"]
            lines.append(f"{symbol}: ${value:.2f} (cost ${p['cost']:.2f}, "
                         f"{'+' if pnl >= 0 else '−'}${abs(pnl):.2f})")
        else:
            lines.append(f"{symbol}: cost ${p['cost']:.2f} (no price)")
        exits = [f"stop −{p['stop_pct']:.0%}" if p.get("stop_pct") else "no stop"]
        if p.get("tp_pct"):
            exits.append(f"tp +{p['tp_pct']:.0%}")
        lines.append("   " + ", ".join(exits))
    r = state.get("realised_pnl", 0.0)
    lines.append(f"Realised P&L: {'+' if r >= 0 else '−'}${abs(r):.2f}"
                 + ("  (losses count against the budget — /spec reset to clear)" if r < 0 else ""))
    lines += ["", "Open: /spec PEPE 8 stop 30 tp 50  ·  Close: /spec close PEPE"]
    return "\n".join(lines)
