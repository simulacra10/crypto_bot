"""
Claude-Powered BTC Trading Bot
================================
Claude (Haiku) analyses market data + world news every 4h and decides:
  buy / hold / sell  →  Python executes with hard safety limits.

Features:
  - PostgreSQL persistent storage (trades, snapshots, lessons, reviews, research)
  - World news context: crypto, macro, gold headlines injected every cycle
  - Self-correction: evaluates past trades, generates lessons for future cycles
  - Historical context: last 5 decisions injected into Claude's prompt
  - Live-trade confirmation: LIVE mode requires Telegram ✅/❌ approval first
  - Weekly deep review: Claude Fable generates lessons from 7-day performance
  - NEW COIN RESEARCH: Claude Fable scores newly listed coins 0-100 for investment

Telegram commands (BTC trading):
  /start    — begin the trading loop
  /stop     — pause the bot
  /status   — portfolio snapshot
  /analyze  — trigger immediate analysis
  /history  — last 5 trades with outcomes
  /lessons  — lessons Claude has self-learned
  /review   — trigger a weekly deep-review now (Fable)

Telegram commands (coin research):
  /newcoins          — scan CoinGecko for new/trending coins, score top 3
  /research <symbol> — deep-dive research on any specific coin (Fable)
  /watchlist         — view your saved investment watchlist

  /help     — full command list
"""
import asyncio
import datetime
import time
import json
import logging
import sys
import uuid as uuid_mod
from telegram import (
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Update,
)
from telegram.error import BadRequest
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
)

import coin_selection
import config
import risk_settings
import fear_sleeve
import spec_sleeve
import spec_suggest
import universe
import market_data as md
import claude_analyzer
import account
import executor
import order_journal
import database as db
import attribution
import self_correction
import weekly_review
import coin_researcher
import ml_signal
import ws_stream
import multi_asset
import analytics
import grid_dca
import rl_position
import coin_screener
import report_generator
import thesis_generator

# ── Logging ────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler("bot.log"), logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)
# httpx logs every Telegram getUpdates poll at INFO with the bot token in
# the URL — that put >1.6M plaintext copies of the token into bot.log.
# (Also hides the Anthropic SDK's per-call request lines; same client.)
logging.getLogger("httpx").setLevel(logging.WARNING)

# ── Global state ───────────────────────────────────────────────────────────
bot_active    = False
# Trading session: +1 on every start. An order flow records it when it
# begins and is refused at the order if the bot stopped since — even if it
# was started again: an approval given before a /stop is void after /start.
_session_id   = 0


def _trading_in(session: int) -> bool:
    """Still trading, in the same session the order flow began in."""
    return bot_active and _session_id == session
analysis_loop = None
exchange      = None
tg_app        = None
baseline_usd  = None
_last_ml_prediction = None   # (direction, price_at_prediction) for drift tracking
_last_ml_price      = None
_ws_tasks: list     = []     # WebSocket background tasks
_emergency_event: asyncio.Event | None = None  # set by anomaly detector to wake the loop

# Pending live-trade confirmations: conf_id → (asyncio.Event, {"approved": bool})
_pending: dict[str, tuple[asyncio.Event, dict]] = {}

# ── Circuit-breaker state ──────────────────────────────────────────────────
_session_peak_usd: float | None = None   # highest portfolio value since /start
_daily_start_usd:  float | None = None   # portfolio at start of current calendar day
_daily_date:       str          = ""     # ISO date when _daily_start_usd was recorded
_sizing_scale:     float        = 1.0    # position-size multiplier (halved at 10% drawdown)
_weekly_start_usd: float | None = None   # portfolio at start of current ISO week
_weekly_key:       str          = ""     # ISO year-week when _weekly_start_usd was recorded
_cycle_failures:   int          = 0      # consecutive failed analysis cycles

# The coins the last cycle chose to analyse (coin_selection.py); None until
# the first cycle — the anchors (config.SYMBOLS) run until then.
_selection: coin_selection.Selection | None = None

# Execution-health window: True/False for whether each recently SUBMITTED
# order actually filled. Gate-skips (Low USDT, allocation cap, R:R, dust)
# don't count — only orders that reached the exchange. A run of failures
# here means our sizing/precision is producing invalid orders, which no
# portfolio-value circuit breaker would ever catch (rejected orders don't
# move the portfolio). Reset on restart; re-accumulates within a few cycles.
_exec_window: list[bool] = []
EXEC_WINDOW_SIZE   = 6   # look back this many submitted orders
EXEC_FAIL_ALERT    = 3   # alert when this many of the window failed
_exec_alerted:     bool  = False  # de-dupe: alert once per failure streak


def _persist_halt(reason: str) -> bool:
    """Record a durable halt so auto-start cannot resurrect trading past it.
    False = not saved: a restart would not know about this halt."""
    try:
        db.set_state("halted", reason)
        return True
    except Exception as exc:
        logger.error("Failed to persist halt state: %s", exc)
        return False


# ── Orders: dispatch, booking and recovery (see executor's order journal) ────
_inflight: set = set()     # order dispatches still running — a /stop doesn't cut them off


class BookingFailed(Exception):
    """A fill came back but couldn't be recorded (it stays journaled)."""


def _guard(session: int):
    """For the executor: checked in its worker thread right before an order
    is sent, so a /stop after the flow's last check still stops it."""
    return lambda: _trading_in(session)


async def _dispatch(call, book=None) -> dict:
    """
    Run an order (`call`, in a worker thread) and book its result — to the
    end even if the flow that started it is cancelled: /stop cancels the
    cycle, but the worker keeps going and what it fills must be recorded.

    `book(result)` writes the records. For a fill (result["journal_id"]) it
    runs in one transaction with deleting the journal entry, and only if this
    call deleted it — so a fill is booked exactly once: here, or by recovery.

    A fill whose stop-loss isn't in place (rejected, or its old stop's state
    unknown) keeps its entry, in the same transaction, as a protection task:
    marked booked, with the cover it needs. Recovery clears it only once that
    stop is verified on the exchange. When this fill's own stop is verified,
    the coin's other tasks are checked against what's resting now, and each
    that is covered is cleared (_clear_covered_tasks).
    """
    async def run():
        result = await asyncio.to_thread(call)
        cid = result.get("journal_id")
        try:
            with db.atomic():
                entry = executor.JOURNAL.get(cid) if cid else None
                owned = executor.JOURNAL.drop(cid) if cid else True
                if book is not None and owned:
                    book(result)
                if cid and owned and entry is not None:
                    _keep_protection_task(cid, entry, result)
        except Exception as exc:
            if not cid:
                raise
            await _halt_unbooked(result, exc)
            raise BookingFailed(f"{result.get('action')} filled but not recorded: {exc}") from exc
        if cid and result.get("protected") is True and (entry or {}).get("symbol"):
            try:
                await asyncio.to_thread(_clear_covered_tasks, entry["symbol"])
            except Exception as exc:        # they stay; the next start checks them
                logger.warning("Couldn't check %s's other protection tasks: %s",
                               entry["symbol"], exc)
        return result

    task = asyncio.ensure_future(run())
    _inflight.add(task)
    task.add_done_callback(_inflight.discard)
    return await asyncio.shield(task)


def _keep_protection_task(cid: str, entry: dict, result: dict) -> None:
    """Inside _dispatch's transaction, after booking a fill. The task is
    cleared only when the executor explicitly reports the stop verified (or
    not needed): a result without that — the stop work raised partway —
    keeps it, with the cover worked out from the journal if need be."""
    cover = result.get("cover") or entry.get("cover")
    if result.get("protected") is not True:
        if not cover and result.get("btc_amount"):
            cover = executor.recovery_cover(
                entry, float(result["btc_amount"]),
                float(result.get("amount_usd") or 0) / float(result["btc_amount"]))
        executor.JOURNAL.put(cid, {**entry, "booked": True, "cover": cover,
                                   "ts": int(time.time())})
        logger.error("%s: fill recorded, stop-loss not in place — kept as a protection "
                     "task (%s); buys of it are paused", entry.get("symbol"), cid)


def _coin_entries(symbol: str) -> tuple[dict[str, dict], list[str]]:
    """This coin's protection tasks, and its entries that aren't (orders not
    settled, or left by the previous version)."""
    tasks, pending = {}, []
    for cid, e in executor.JOURNAL.all().items():
        if e.get("symbol") != symbol:
            continue
        if e.get("booked") and e.get("book") != "legacy":
            tasks[cid] = e
        else:
            pending.append(cid)
    return tasks, pending


def _clear_covered_tasks(symbol: str) -> list[str]:
    """Drop each of the coin's protection tasks that what's resting on the
    exchange now covers — checked, never assumed. Nothing is cleared while
    one of the coin's orders is unsettled. Returns the ids cleared."""
    tasks, pending = _coin_entries(symbol)
    if pending:
        return []
    cleared = [cid for cid, t in tasks.items() if t.get("cover")
               and executor.protection_gap(exchange, symbol, t["cover"]) is None]
    for cid in cleared:
        executor.JOURNAL.drop(cid)
    return cleared


async def _halt_unbooked(result: dict, exc: Exception) -> None:
    global bot_active
    cid = result["journal_id"]
    bot_active = False
    logger.error("Fill of order %s couldn't be recorded: %s", cid, exc)
    _persist_halt(f"fill not recorded: order {cid}")
    await notify("⛔ *Halted — a fill couldn't be recorded*\n" + _esc(
        f"Order {cid} filled, but writing it to the database failed ({exc}). It's kept "
        f"in the order journal: /start books it once the database is back."))


async def _halt_for_unknown_order(result: dict, symbol: str) -> None:
    """The exchange may or may not have executed an order: stop trading and
    say which order. No record was changed; the order stays journaled and
    every /start looks it up again before trading resumes."""
    global bot_active
    cid = result["outcome_unknown"]
    reason = f"order outcome unknown: {symbol} {cid}"
    bot_active = False
    saved = _persist_halt(reason)
    db.log_event("order_unknown", reason, "error", {"symbol": symbol, "client_order_id": cid,
                                                    "error": result.get("error")})
    await notify(
        "⛔ *Halted — order outcome unknown*\n" + _esc(
            f"{symbol} order {cid}: {config.EXCHANGE_NAME} may or may not have executed "
            f"it, and looking it up failed. The bot's records weren't changed.\n"
            f"/start looks it up again and books it before trading resumes; /orders "
            f"shows it."
            + ("" if saved else "\n⚠️ The halt couldn't be saved — the unsettled order "
                                "still keeps trading from starting.")))


def _book_recovered(cid: str, e: dict, filled: float, cost: float) -> None:
    """Record a fill found by recovery, in the ledger the order was for."""
    symbol, side = e["symbol"], e["side"]
    if e.get("book") == "spec":
        if side == "buy":
            spec_sleeve.record_open(symbol, filled, cost, e.get("stop_pct"), e.get("tp_pct"))
        else:
            spec_sleeve.record_sell(symbol, filled, cost)
    elif e.get("book") == "fear":
        if side == "buy":     # the day it was placed for: the rule buys once a day
            day = (datetime.datetime.fromtimestamp(e["ts"], datetime.timezone.utc)
                   .date().isoformat() if e.get("ts") else None)
            fear_sleeve.record_buy(filled, cost, day=day)
        else:
            fear_sleeve.record_sell(filled, cost)
    elif e.get("manual"):     # /buy: a position, but not one of the strategy's trades
        db.update_position(symbol, side, filled, cost)
    else:
        db.update_position(symbol, side, filled, cost)
        db.log_trade({"action": side, "amount_usd": cost, "btc_amount": filled,
                      "success": True},
                     {"action": side, "trade_usd": round(cost, 2), "confidence": 0.0,
                      "reason": f"order {cid} recovered after an interruption",
                      "recovered": True},
                     {"symbol": symbol, "price": cost / filled})
    db.log_event("order_recovered", f"{side} {symbol} {filled:.8g} for ${cost:.2f} ({cid})",
                 data={"client_order_id": cid, "symbol": symbol, "side": side,
                       "qty": filled, "usd": cost, "book": e.get("book")})


def _recover_one(cid: str, e: dict) -> tuple[bool, str]:
    """Settle one interrupted order: (settled?, what happened). Its fill is
    booked; the stop-loss its position should have becomes a protection task
    (booked, with its cover) for _protect_positions — never placed here, as
    one coin's tasks must be placed and verified together."""
    symbol = e["symbol"]
    if e.get("book") == "legacy":
        return _recover_legacy(cid, e)
    order = executor.lookup_order(exchange, symbol, cid)       # raises → unsettled
    if order is not None and not executor.is_final(order):
        return False, f"still {order.get('status')} on {config.EXCHANGE_NAME}"
    filled, cost = (executor.fill_amounts(exchange, order, symbol, e["side"])
                    if order is not None else (0.0, 0.0))
    cover, blind = executor.recovery_need(e, filled, cost / filled if filled else None,
                                          exchange)
    with db.atomic():
        if executor.JOURNAL.drop(cid):             # booked by nobody else
            if filled > 0:
                _book_recovered(cid, e, filled, cost)
            if cover or blind:     # its stop is checked with the rest (blind: by hand)
                executor.JOURNAL.put(cid, {**e, "booked": True, "cover": cover})
    return True, (f"filled {filled:.8g} for ${cost:.2f} — now recorded" if filled > 0
                  else "never filled — nothing to record")


def _protect_positions() -> tuple[list[str], list[str]]:
    """Every protection task, one coin at a time: place ONE stop that
    satisfies all of that coin's tasks together (executor.combine_covers),
    then verify each task against what's resting, and clear them only if
    all pass. Settled one by one, a later task's stop replaced the stop an
    earlier one had just been cleared for. Returns (done, unsettled) lines."""
    coins = {e["symbol"] for e in executor.JOURNAL.all().values()
             if e.get("booked") and e.get("book") != "legacy"}
    done, unsettled = [], []
    for symbol in sorted(coins):
        tasks, pending = _coin_entries(symbol)
        if pending:     # a stop placed now could be the one that order's fill changes
            unsettled.append(f"{symbol}: stop-loss not checked yet — waiting for "
                             f"{', '.join(pending)} to settle first")
            continue
        blind = [cid for cid, t in tasks.items() if not t.get("cover")]
        for cid in blind:
            unsettled.append(f"{symbol} order {cid}: its fill is recorded, but not the "
                             f"stop-loss it needs — check the position's stop by hand")
        tasks = {cid: t for cid, t in tasks.items() if t.get("cover")}
        if not tasks:
            continue
        names = ", ".join(tasks)

        def save(target, tasks=tasks):
            # before any stop is cancelled: every task now asks for the whole
            # merged target, so a failed replacement can't be retried smaller
            with db.atomic():
                for cid, t in tasks.items():
                    t["cover"] = target
                    executor.JOURNAL.put(cid, t)
        try:
            executor.protect(exchange, symbol,
                             executor.combine_covers([t["cover"] for t in tasks.values()]),
                             save=save)
            gaps = {cid: executor.protection_gap(exchange, symbol, t["cover"])
                    for cid, t in tasks.items()}
        except Exception as exc:
            unsettled.append(f"{symbol} ({names}): couldn't check its stop-loss ({exc})")
            continue
        missing = {cid: g for cid, g in gaps.items() if g}
        if missing:
            cid, gap = next(iter(missing.items()))
            unsettled.append(f"{symbol} ({names}): stop-loss not in place — {gap}")
            continue
        for cid in tasks:
            executor.JOURNAL.drop(cid)
        done.append(f"{symbol}: stop-loss verified ({names})")
    return done, unsettled


def _recover_legacy(cid: str, e: dict) -> tuple[bool, str]:
    """An order the previous version left unsettled: it didn't record which
    ledger the order was for, nor the stop a sell released, so only a buy
    that never reached the exchange is settled automatically."""
    order = executor.lookup_order(exchange, e["symbol"], cid)
    if order is None and e.get("side") == "buy":
        executor.JOURNAL.drop(cid)
        return True, "left by the previous version; it never reached the exchange"
    state = ("not on the exchange" if order is None
             else f"{order.get('status')}, filled {order.get('filled')}")
    return False, (f"left by the previous version ({state}). The bot can't tell which "
                   f"records it belongs to or whether its stop-loss was put back: check "
                   f"the position and its stop on {config.EXCHANGE_NAME}, fix the records "
                   f"by hand if it filled, then /orders drop {cid}")


def _recover_orders() -> tuple[list[str], list[str]]:
    """Every journal entry: (settled lines, unsettled lines). An unsettled
    entry is never deleted."""
    migrate = getattr(executor.JOURNAL, "migrate", None)
    if migrate and migrate():           # the previous version's unsettled orders
        logger.warning("Moved the previous version's unsettled orders into the journal")
    done, unsettled = [], []
    for cid, e in executor.JOURNAL.all().items():
        if e.get("booked"):
            continue                    # protection only: _protect_positions
        what = f"{e.get('side')} {e.get('symbol')} order {cid}"
        try:
            ok, note = _recover_one(cid, e)
        except Exception as exc:
            ok, note = False, f"couldn't check it ({exc})"
        (done if ok else unsettled).append(f"{what}: {note}")
    protected, unprotected = _protect_positions()
    return done + protected, unsettled + unprotected


ORDERS_WAIT_SEC = 120


async def _settle_orders() -> str | None:
    """
    Before trading starts (boot and every /start): let orders still being
    placed finish, then settle every journal entry. Returns why trading must
    not start — any entry left unsettled — or None.
    """
    if _inflight:
        _, pending = await asyncio.wait(set(_inflight), timeout=ORDERS_WAIT_SEC)
        if pending:
            return "an order is still being placed — try again in a minute"
    try:
        done, unsettled = await asyncio.to_thread(_recover_orders)
    except Exception as exc:
        done, unsettled = [], [f"couldn't read the order journal ({exc})"]
    for line in done:
        logger.warning("Order journal: %s", line)
    if done:
        await notify("♻️ *Interrupted orders settled*\n" + _esc("\n".join(done)))
    if not unsettled:
        return None
    reason = "unsettled orders: " + "; ".join(unsettled)
    logger.error("%s — trading stays off", reason)
    _persist_halt(reason[:500])          # the journal entry itself blocks every start too
    try:
        db.log_event("order_unknown", reason[:200], "error", {"orders": unsettled})
    except Exception:
        pass
    return (reason + ". Trading stays off until they're settled: /start tries again; "
            "/orders lists them.")


async def _check_execution_health(result: dict, symbol: str):
    """
    Track whether SUBMITTED orders are actually filling, and alert on a run
    of exchange rejections. Only orders that reached the exchange count —
    gate-skips (insufficient balance, allocation cap, R:R, dust) are normal
    and ignored. This is the monitor that would have caught the two-week
    $0-notional failure within hours: rejected orders don't move the
    portfolio, so no value-based circuit breaker ever fires on them.
    """
    global _exec_window, _exec_alerted

    if result.get("outcome_unknown"):
        await _halt_for_unknown_order(result, symbol)

    if not result.get("submitted"):
        return  # order never reached the exchange — not an execution outcome

    _exec_window.append(bool(result.get("success")))
    if len(_exec_window) > EXEC_WINDOW_SIZE:
        _exec_window = _exec_window[-EXEC_WINDOW_SIZE:]

    fails = _exec_window.count(False)

    if fails >= EXEC_FAIL_ALERT and not _exec_alerted:
        _exec_alerted = True
        err = result.get("error", "unknown")
        logger.error("Execution health: %d/%d recent orders REJECTED — %s",
                     fails, len(_exec_window), err)
        db.log_event("execution_failure",
                     f"{fails}/{len(_exec_window)} recent orders rejected",
                     "error", {"last_error": err, "symbol": symbol})
        await notify(
            f"🚨 *Execution health warning*\n"
            f"{fails} of the last {len(_exec_window)} submitted orders were "
            f"*rejected by the exchange* \\(not risk\\-gated skips\\)\\.\n"
            f"Latest: `{_esc(str(err)[:120])}`\n"
            f"Trades are being decided but not filling — check sizing/precision\\."
        )
    elif fails == 0:
        _exec_alerted = False  # clean streak — re-arm the alert


async def _warn_if_unprotected(result: dict, symbol: str):
    """
    Alert when a filled buy/sell left its position WITHOUT a stop-loss resting
    on the exchange. The executor tries to place a protective bracket but the
    exchange can reject it (e.g. PERCENT_PRICE_BY_SIDE, MAX_NUM_ALGO_ORDERS);
    that used to be swallowed as "non-fatal", silently leaving live positions
    unprotected. Surface it instead.

    Also alerts when a sell FAILED after the executor had cancelled the
    resting stop (it must cancel first: the stop locks the coins) and the
    stop could not be put back (`stop_lost`).
    """
    sym = symbol.split("/")[0]
    if result.get("stop_lost"):
        logger.warning("%s sell failed and the cancelled stop-loss could not be restored", sym)
        db.log_event("unprotected_position",
                     f"{sym} sell failed; cancelled stop-loss not restored",
                     "warning", {"symbol": symbol, "error": result.get("error")})
        await notify(
            f"⚠️ *Position unprotected*\n"
            f"A {_esc(sym)} sell cancelled its stop\\-loss and "
            f"{'only partly filled' if result.get('success') else 'failed'}; the stop could "
            f"*not* be put back on the {_esc(sym)} still held\\. Check open orders\\."
        )
        return
    if result.get("remainder_unprotected"):
        gap = result["remainder_unprotected"]
        logger.warning("%s sold only partly; what's left has no verified stop-loss: %s", sym, gap)
        db.log_event("unprotected_position", f"{sym} partial sell left unprotected: {gap}",
                     "warning", {"symbol": symbol})
        await notify(
            f"⚠️ *Position unprotected*\n"
            f"A {_esc(sym)} sell filled only partly, and what's left has no verified "
            f"stop\\-loss: {_esc(gap)}\\. Buys of {_esc(sym)} are paused until it's "
            f"settled: /stop, then /start \\(or see /orders\\)\\."
        )
        return
    if result.get("take_profit"):
        return   # a filled take-profit is flat — no stop needed
    if not (result.get("success") and result.get("submitted")):
        return
    if result.get("action") not in ("buy", "sell"):
        return
    if result.get("stop_protected"):
        return
    logger.warning("%s %s filled but stop-loss NOT placed on exchange — position unprotected",
                   sym, result.get("action"))
    db.log_event("unprotected_position",
                 f"{sym} {result.get('action')} filled without an exchange stop-loss",
                 "warning", {"symbol": symbol})
    await notify(
        f"⚠️ *Position unprotected*\n"
        f"{sym} {result.get('action', '').upper()} filled, but the stop\\-loss "
        f"order was *rejected by the exchange*\\. The position has no resting "
        f"stop right now — check open orders\\."
    )


async def _check_take_profit(exchange, snap: dict) -> bool:
    """
    Bot-managed take-profit: if the accumulated position is up >= TAKE_PROFIT_PCT
    vs its average entry, market-sell it to bank the gain and go flat.

    The Decision agent never emits "sell" and the exchange take-profit order was
    removed (spot balance conflict with the stop), so without this the bot only
    ever bought and held — gains were never realised. This restores the exit
    that drives ~80% of the backtested edge. Returns True if it sold.

    Every submitted order, filled or rejected, feeds the execution-health
    monitor (take-profit rejections were invisible to it before 2026-09-26).
    """
    session = _session_id
    symbol = snap.get("symbol", config.SYMBOL)
    base = symbol.split("/")[0]
    pos = db.get_position(symbol)
    if pos["qty"] <= 0 or pos["avg_entry"] <= 0:
        return False

    price = snap["price"]
    gain_pct = (price / pos["avg_entry"] - 1) * 100
    if gain_pct < config.TAKE_PROFIT_PCT:
        return False

    # Reconcile tracked qty with the REAL balance — an exchange-side stop may
    # have closed the position without the bot observing it, leaving stale
    # cost-basis state. Sell only what's actually held; if it's gone, reset.
    # TOTAL held, not "free": our own resting stop locks the whole position,
    # so free is ~0 while it's protected — which made this reset every
    # protected position to flat instead of selling it. take_profit_sell
    # cancels that stop before selling, releasing the coins.
    usdt_free = 0.0
    try:
        balance = exchange.fetch_balance()
        actual, _ = md.held(balance, base)
        _, usdt_free = md.held(balance, "USDT")
        # the fear sleeve's coins aren't the core position's to sell
        actual = max(0.0, actual - fear_sleeve.held_qty(_fear_state(), base))
    except Exception:
        actual = pos["qty"]
    sell_qty = min(pos["qty"], actual)
    if sell_qty <= 0:
        db.update_position(symbol, "sell", pos["qty"], 0.0)  # stale state → flat
        logger.info("Take-profit: tracked %s position gone from exchange — reset to flat", base)
        return False

    # LIVE mode: a take-profit is a real market sell, so it needs the same
    # Telegram approval as every other live trade. Before this it ran ahead
    # of the approval step, contradicting "every live trade needs approval".
    if not config.TESTNET:
        approval_decision = {
            "action": "sell", "trade_usd": round(sell_qty * price, 2),
            "confidence": 1.0, "risk": "low", "signals": ["take_profit"],
            "reason": (f"Take-profit: position +{gain_pct:.2f}% vs avg entry "
                       f"${pos['avg_entry']:,.2f}"),
        }
        preview = {"planned_usd": round(sell_qty * price, 2), "planned_qty": sell_qty}
        confirmed = await request_confirmation(
            approval_decision, snap, {"usdt": usdt_free, "btc": sell_qty}, preview=preview,
        )
        if not confirmed:
            logger.info("Take-profit rejected/expired by user — %s position kept.", base)
            return False
        # The approval can take minutes: re-check what it relied on
        fresh = await _recheck_take_profit(exchange, symbol, base, pos, price, sell_qty, session)
        if fresh is None:
            return False
        price, sell_qty = fresh

    if not _trading_in(session):
        logger.info("Take-profit for %s not placed — the bot was stopped", base)
        return False

    def tp_decision(r: dict) -> dict:
        return {"action": "sell", "trade_usd": r["amount_usd"], "confidence": 1.0,
                "risk": "low", "reason": f"Take-profit: position +{gain_pct:.2f}% vs avg entry"}

    def book(r: dict) -> None:
        if r["success"]:
            db.update_position(symbol, "sell", r["btc_amount"], r["amount_usd"])
            db.log_trade(r, tp_decision(r), snap)

    result = await _dispatch(
        lambda: executor.take_profit_sell(exchange, symbol, sell_qty, pos["avg_entry"], price,
                                          guard=_guard(session)),
        book)
    await _check_execution_health(result, symbol)
    await _warn_if_unprotected(result, symbol)   # a failed sell may have lost the stop
    if not result["success"]:
        logger.warning("Take-profit sell did not execute: %s", result.get("error"))
        return False

    if result.get("partial"):
        left = sell_qty - result["btc_amount"]
        await notify(f"⚠️ {_esc(base)} take\\-profit filled only partly: "
                     f"{_esc(f'{left:.8g}')} {_esc(base)} still held"
                     + (", stop\\-loss put back on it" if result.get("reprotected_qty") else ""))
    db.log_event("take_profit",
                 f"{base} take-profit +{gain_pct:.2f}% (${result['amount_usd']:.2f})",
                 data={"symbol": symbol, "gain_pct": round(gain_pct, 2),
                       "avg_entry": round(pos["avg_entry"], 2)})
    await notify(
        f"💰 *Take\\-profit* {_esc(base)}  \\+{gain_pct:.2f}%\n"
        f"Sold the position for ${result['amount_usd']:.2f} "
        f"\\(avg entry ${pos['avg_entry']:,.0f} → ${price:,.0f}\\)"
    )
    return True


async def _recheck_take_profit(ex, symbol: str, base: str, pos: dict, price: float,
                               qty: float, session: int) -> tuple | None:
    """After you approve a take-profit: refuse it if the bot stopped, the
    position changed, the price moved more than APPROVAL_MAX_DRIFT_PCT or the
    gain fell under TAKE_PROFIT_PCT. Returns (fresh price, qty to sell — never
    more than approved or held), or None (reported)."""
    async def refuse(why: str):
        logger.info("Take-profit for %s not placed after approval — %s", base, why)
        await notify(f"⛔ {_esc(base)} take\\-profit *not placed*: {_esc(why)}")

    if not _trading_in(session):
        await refuse("the bot was stopped or halted while waiting for your approval")
        return None
    now = db.get_position(symbol)
    if (now["qty"], now["avg_entry"]) != (pos["qty"], pos["avg_entry"]):
        await refuse("the position changed while waiting for your approval")
        return None
    try:
        fresh = float((await asyncio.to_thread(ex.fetch_ticker, symbol))["last"])
        held, _ = md.held(await asyncio.to_thread(ex.fetch_balance), base)
        held = max(0.0, held - fear_sleeve.held_qty(_fear_state(), base))
    except Exception as exc:
        await refuse(f"couldn't re-check price and balance ({exc})")
        return None
    drift = fresh / price - 1
    if abs(drift) > config.APPROVAL_MAX_DRIFT_PCT:
        await refuse(f"price moved {drift:+.1%} since the prompt "
                     f"(limit ±{config.APPROVAL_MAX_DRIFT_PCT:.0%})")
        return None
    if (fresh / pos["avg_entry"] - 1) * 100 < config.TAKE_PROFIT_PCT:
        await refuse(f"no longer +{config.TAKE_PROFIT_PCT}% above the average entry")
        return None
    qty = min(qty, held)
    if qty <= 0:
        await refuse(f"no {base} left to sell")
        return None
    return fresh, qty


# ── Circuit-breaker helpers ────────────────────────────────────────────────

LOSS_STREAK_WATERMARK = "loss_streak_cleared_at"  # bot_state: newest trade id at last /start


def _count_consecutive_losses() -> int:
    """
    Count trailing consecutive 'wrong' outcomes from the most recent trades.

    Only trades newer than the /start watermark count. The window is read
    from the trades table and a halt stops anything from writing to it, so
    without the watermark a halted bot re-halted seconds after every /start
    (prod, 2026-09-05 → 09-26). /start is the human override: it clears the
    streak the same way it re-baselines the other gates.
    """
    try:
        cleared_at = int(db.get_state(LOSS_STREAK_WATERMARK) or 0)
    except Exception as exc:
        logger.warning("Could not read loss-streak watermark, counting all: %s", exc)
        cleared_at = 0
    trades = db.get_recent_trades(10, actionable=True)  # newest first; holds would crowd out losses
    count = 0
    for t in trades:
        if cleared_at and t.get("id") is not None and int(t["id"]) <= cleared_at:
            continue  # reviewed at the last /start (rows are ordered by time, not id)
        outcome = t.get("outcome")
        if outcome == "wrong":
            count += 1
        elif outcome == "correct":
            break
        # trades with no outcome yet (unevaluated) are skipped
    return count


async def _check_circuit_breakers(total: float) -> bool:
    """
    Evaluate all five circuit-breaker conditions against the current portfolio value.

    Returns True  → trading may proceed (sizing scale may be adjusted).
    Returns False → bot paused; run_cycle should return immediately.

    Mutates: bot_active, _sizing_scale, _session_peak_usd,
             _daily_start_usd, _daily_date
    """
    global bot_active, _session_peak_usd, _daily_start_usd, _daily_date, _sizing_scale
    global _weekly_start_usd, _weekly_key

    today = datetime.date.today().isoformat()

    # Reset daily baseline at the start of each calendar day
    if _daily_date != today:
        _daily_start_usd = total
        _daily_date = today
        logger.info("Circuit breakers: new day — daily baseline $%.2f", total)

    # Reset weekly baseline at the start of each ISO week
    iso = datetime.date.today().isocalendar()
    week_key = f"{iso[0]}-W{iso[1]:02d}"
    if _weekly_key != week_key:
        _weekly_start_usd = total
        _weekly_key = week_key
        logger.info("Circuit breakers: new week %s — weekly baseline $%.2f", week_key, total)

    # Track session peak for drawdown calculation
    if _session_peak_usd is None or total > _session_peak_usd:
        _session_peak_usd = total

    # 1. Daily loss gate — 3% intraday drop pauses trading for the rest of the day
    if _daily_start_usd and total < _daily_start_usd * (1 - risk_settings.get("daily_loss_halt")):
        daily_loss_pct = (_daily_start_usd - total) / _daily_start_usd * 100
        logger.warning("Circuit breaker: daily loss %.1f%% — pausing bot", daily_loss_pct)
        db.log_event("circuit_breaker", f"Daily loss {daily_loss_pct:.1f}%", "warning",
                     {"daily_start": _daily_start_usd, "current": total})
        bot_active = False
        _persist_halt(f"daily loss gate: -{daily_loss_pct:.1f}% intraday")
        await notify(
            f"⚠️ *Daily loss gate triggered*\n"
            f"Down {daily_loss_pct:.1f}% today "
            f"\\(${_daily_start_usd:.2f} → ${total:.2f}\\)\\.\n"
            f"Trading paused for the rest of today\\. Use /start tomorrow\\."
        )
        return False

    # 1b. Weekly loss gate — 6% drop from the week's start halts until review
    if _weekly_start_usd and total < _weekly_start_usd * (1 - risk_settings.get("weekly_loss_halt")):
        weekly_loss_pct = (_weekly_start_usd - total) / _weekly_start_usd * 100
        logger.warning("Circuit breaker: weekly loss %.1f%% — halting bot", weekly_loss_pct)
        db.log_event("circuit_breaker", f"Weekly loss {weekly_loss_pct:.1f}%", "warning",
                     {"weekly_start": _weekly_start_usd, "current": total})
        bot_active = False
        _persist_halt(f"weekly loss gate: -{weekly_loss_pct:.1f}% this week")
        await notify(
            f"⛔ *Weekly loss gate triggered*\n"
            f"Down {weekly_loss_pct:.1f}% this week "
            f"\\(${_weekly_start_usd:.2f} → ${total:.2f}\\)\\.\n"
            f"Bot halted — review the strategy before /start\\."
        )
        return False

    # 2. Consecutive loss gate — 5 straight losses means strategy needs review
    consec = _count_consecutive_losses()
    if consec >= config.CONSECUTIVE_LOSS_HALT:
        logger.warning("Circuit breaker: %d consecutive losses — pausing bot", consec)
        db.log_event("circuit_breaker", f"Consecutive losses: {consec}", "warning")
        bot_active = False
        _persist_halt(f"consecutive loss gate: {consec} losses in a row")
        await notify(
            f"⚠️ *Consecutive loss gate triggered*\n"
            f"{consec} losses in a row\\.\n"
            f"Bot paused — review strategy, then /start to resume\\."
        )
        return False

    # 3 & 4. Drawdown gates — measured from session peak
    drawdown = (_session_peak_usd - total) / _session_peak_usd if _session_peak_usd else 0.0

    if drawdown >= risk_settings.get("drawdown_halt"):
        logger.warning("Circuit breaker: critical drawdown %.1f%% — halting bot", drawdown * 100)
        db.log_event("circuit_breaker", f"Critical drawdown {drawdown:.1%}", "warning",
                     {"peak": _session_peak_usd, "current": total})
        bot_active = False
        _persist_halt(f"critical drawdown halt: {drawdown:.1%} from session peak")
        await notify(
            f"⛔ *Critical drawdown halt*\n"
            f"{drawdown:.1%} drawdown from session peak "
            f"\\(${_session_peak_usd:.2f} → ${total:.2f}\\)\\.\n"
            f"Bot halted\\. Use /start to resume after reviewing\\."
        )
        return False

    if drawdown >= config.DRAWDOWN_REDUCE_PCT:
        if _sizing_scale != 0.5:
            _sizing_scale = 0.5
            logger.warning("Circuit breaker: %.1f%% drawdown — position sizing halved", drawdown * 100)
            db.log_event("circuit_breaker", f"Sizing halved — {drawdown:.1%} drawdown", "warning")
            await notify(
                f"⚠️ *Position sizing reduced 50%*\n"
                f"{drawdown:.1%} drawdown from session peak\\.\n"
                f"Trading continues at half\\-size until portfolio recovers\\."
            )
    else:
        # Recovered above the reduce threshold — restore full sizing
        if _sizing_scale != 1.0:
            _sizing_scale = 1.0
            logger.info("Circuit breakers: drawdown recovered — full sizing restored")

    # 5. Equity MA gate — below 20-snapshot rolling average means equity is trending down
    try:
        snaps = db.get_snapshots(limit=20)
        if len(snaps) >= 20:
            equity_ma = sum(s["total_usd"] for s in snaps) / len(snaps)
            if total < equity_ma * 0.99 and _sizing_scale == 1.0:
                _sizing_scale = 0.5
                logger.info(
                    "Circuit breaker: equity $%.2f below 20-snapshot MA $%.2f — sizing at 50%%",
                    total, equity_ma,
                )
                db.log_event("circuit_breaker",
                             f"Equity below MA: ${total:.2f} < ${equity_ma:.2f}", "info")
    except Exception:
        pass  # non-fatal — snapshots may not exist yet

    # Persist a risk snapshot so the dashboard can show live safety state
    try:
        db.set_state("risk_status", json.dumps({
            "total_usd":        round(total, 2),
            "session_peak_usd": round(_session_peak_usd or 0, 2),
            "daily_start_usd":  round(_daily_start_usd or 0, 2),
            "weekly_start_usd": round(_weekly_start_usd or 0, 2),
            "sizing_scale":     _sizing_scale,
            "drawdown_pct":     round(drawdown * 100, 2),
            "checked_at":       datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }))
    except Exception:
        pass

    return True


# ── WebSocket anomaly handler ──────────────────────────────────────────────

_emergency_trigger: "ws_stream.AnomalyEvent | None" = None  # the critical event that woke the loop
_last_emergency_at: float = 0.0     # time.time() of the last emergency wake


async def _on_anomaly(event: ws_stream.AnomalyEvent):
    """
    Called by the WebSocket anomaly detector.

    Warning-level events (volume spikes, breakouts) are logged by ws_stream
    and fed into the next analysis via get_ws_context — never announced: they
    fire thousands of times and the bot takes no action on them. A critical
    event (flash crash, liquidation cascade) wakes the loop for an emergency
    analysis, which announces itself once with the trigger and then reports
    its decision. If the bot is halted and cannot act, send one compact line.
    """
    global _emergency_trigger, _last_emergency_at
    if event.severity != "critical":
        return

    if _emergency_event and bot_active:
        since = time.time() - _last_emergency_at
        if since < config.EMERGENCY_MIN_GAP_MIN * 60:
            # it still reaches the next analysis through get_ws_context
            logger.info("Emergency wake skipped: %s — last one %.0f min ago (min gap %d)",
                        event.event_type, since / 60, config.EMERGENCY_MIN_GAP_MIN)
            return
        _last_emergency_at = time.time()
        logger.info("Emergency wake: %s — triggering immediate analysis", event.event_type)
        _emergency_trigger = event
        _emergency_event.set()
        return

    await notify(f"{_anomaly_headline(event)}\nBot is halted — no action taken\\.")


def _anomaly_headline(event: ws_stream.AnomalyEvent) -> str:
    """One MarkdownV2 line: what happened, where, how big."""
    emoji = {"flash_crash": "🔻", "liquidation_cascade": "💀",
             "breakout": "🚀", "volume_spike": "📊"}.get(event.event_type, "⚠️")
    sym = event.symbol.replace("usdt", "").upper()
    kind = event.event_type.replace("_", " ")
    return (f"{emoji} *{_esc(sym)} {_esc(kind)}* — "
            f"${_esc(f'{event.price:,.6g}')} \\({_esc(f'{event.change_pct:+.1f}')}% in 5 min\\)\n"
            f"{_esc(event.detail)}")


def _emergency_wake_text(event: ws_stream.AnomalyEvent | None) -> str:
    """The one message for the action taken on a critical anomaly; the cycle's decision follows."""
    if event is None:
        return "⚡ *Emergency analysis triggered by anomaly detector*"
    return (f"⚡ *Emergency analysis*\n{_anomaly_headline(event)}\n"
            f"Running the cycle now; decision follows\\.")


# ── Live-trade confirmation flow ────────────────────────────────────────────

def _confirmation_message(decision: dict, snap: dict, port: dict,
                          preview: dict | None = None) -> str:
    price   = snap["price"]
    base    = snap.get("symbol", config.SYMBOL).split("/")[0]
    # Prefer the executor's dry-run size (what will actually fill) over
    # Claude's advisory trade_usd, which the executor overrides.
    if preview and preview.get("planned_usd"):
        exec_usd = preview["planned_usd"]
        exec_qty = preview["planned_qty"]
    else:
        exec_usd = decision["trade_usd"]
        exec_qty = exec_usd / price
    # Every dynamic value goes through _esc: MarkdownV2 rejects an unescaped
    # '.', '(', '+', '-' etc., and a price like "$12.34" always has one — so
    # without escaping, Telegram refused every confirmation and no
    # approval-gated live trade could ever be sent.
    signals = ", ".join(decision.get("signals", [])) or "—"
    signals = signals.replace("\\", "\\\\").replace("`", "\\`")  # code-span rules
    e = lambda v: _esc(str(v))
    usd_txt   = e(f"${exec_usd:.2f}")
    qty_txt   = e(f"({exec_qty:.6f} {base})")
    price_txt = e(f"${price:,}")
    conf_txt  = e(f"{decision.get('confidence', 0):.0%}")
    fg_txt    = e(f"{snap.get('fear_greed', '?')}/100 ({snap.get('fear_greed_lbl', '?')})")
    usdt_txt  = e(f"${port.get('usdt', 0):.2f}")
    hold_txt  = e(f"{port.get('btc', 0):.6f}")
    return (
        f"⏳ *LIVE TRADE — CONFIRM BEFORE EXECUTION*\n\n"
        f"Action:     *{e(decision['action'].upper())}*\n"
        f"Amount:     *{usd_txt}*  {qty_txt}\n"
        f"{e(base)} price:  *{price_txt}*\n"
        f"Confidence: {conf_txt}  \\|  Risk: {e(decision.get('risk', '?'))}\n\n"
        f"📊 Signals: `{signals}`\n"
        f"💬 _{e(decision.get('reason', ''))}_\n\n"
        f"RSI {e(snap.get('rsi', '?'))}  \\|  F\\&G {fg_txt}\n"
        f"Portfolio: {usdt_txt} USDT  \\+  {hold_txt} {e(base)}\n\n"
        f"⏰ Auto\\-expires in 5 minutes"
    )


# Approval buttons → size multiplier applied to the executor's own sizing
# (still clamped to the coin's limits by the executor). 0 = not approved.
APPROVAL_SCALES = {"approve": 1.0, "half": 0.5, "double": 2.0, "reject": 0.0}
_SCALE_LABEL = {0.5: "½×", 1.0: "1×", 2.0: "2×"}


def _approval_keyboard(conf_id: str, preview: dict | None,
                       size_options: dict[float, dict] | None,
                       execute_label: str = "✅ Execute",
                       cancel_label: str = "❌ Cancel") -> InlineKeyboardMarkup:
    """
    ✅ Execute (1×) and ❌ Cancel, plus ½× / 2× buttons for each alternative
    size whose dry run succeeded AND differs from 1× — after the coin's
    limits, the exchange minimum and the allocation cap, ½× or 2× often comes
    out the same as 1×, and a button that changes nothing is misleading.
    """
    base_usd = (preview or {}).get("planned_usd")
    execute_lbl = f"{execute_label} ${base_usd:.2f}" if base_usd else execute_label
    rows = []
    alts, seen = [], {round(base_usd or 0, 2)}
    for mult, action in ((0.5, "half"), (2.0, "double")):
        p = (size_options or {}).get(mult)
        if not p or not p.get("success"):
            continue
        usd = round(p.get("planned_usd") or 0, 2)
        if usd <= 0 or usd in seen:
            continue
        seen.add(usd)
        alts.append(InlineKeyboardButton(f"{_SCALE_LABEL[mult]} ${usd:.2f}",
                                         callback_data=f"{action}_{conf_id}"))
    if alts:
        rows.append(alts)
    rows.append([
        InlineKeyboardButton(execute_lbl, callback_data=f"approve_{conf_id}"),
        InlineKeyboardButton(cancel_label, callback_data=f"reject_{conf_id}"),
    ])
    return InlineKeyboardMarkup(rows)


async def request_confirmation(decision: dict, snap: dict, port: dict,
                               timeout: int = 300, preview: dict | None = None,
                               size_options: dict[float, dict] | None = None) -> float:
    """
    Send a Telegram inline-button confirmation request and wait up to
    `timeout` seconds. Returns the size multiplier you chose — 1.0 for
    ✅ Execute, 0.5 / 2.0 for the size buttons — or 0.0 if rejected/expired
    (so `if not await request_confirmation(...)` still means "not approved").
    Only called when TESTNET=false. `preview` is the executor's 1× dry run;
    `size_options` maps 0.5 / 2.0 to their dry runs, to offer size buttons.
    """
    conf_id = str(uuid_mod.uuid4())
    event   = asyncio.Event()
    verdict = {"approved": False, "scale": 0.0}
    _pending[conf_id] = (event, verdict)

    db.save_pending_confirmation(conf_id, decision, snap, port)

    msg_text = _confirmation_message(decision, snap, port, preview=preview)
    keyboard = _approval_keyboard(conf_id, preview, size_options)

    sent = await tg_app.bot.send_message(
        chat_id=config.TELEGRAM_CHAT_ID,
        text=msg_text,
        parse_mode="MarkdownV2",
        reply_markup=keyboard,
    )

    try:
        await asyncio.wait_for(event.wait(), timeout=timeout)
        scale = verdict["scale"] if verdict["approved"] else 0.0
        if scale:
            chosen = (size_options or {}).get(scale) if scale != 1.0 else preview
            usd = (chosen or {}).get("planned_usd")
            what = _esc(f"{_SCALE_LABEL.get(scale, f'{scale}x')}" + (f" ${usd:.2f}" if usd else ""))
            suffix = f"\n\n✅ *Executing {what}\\.\\.\\.*"
        else:
            suffix = "\n\n❌ *Order cancelled*"
        await tg_app.bot.edit_message_text(
            chat_id=config.TELEGRAM_CHAT_ID,
            message_id=sent.message_id,
            text=msg_text + suffix,
            parse_mode="MarkdownV2",
        )
        return scale

    except asyncio.TimeoutError:
        db.update_confirmation_status(conf_id, "expired")
        await tg_app.bot.edit_message_text(
            chat_id=config.TELEGRAM_CHAT_ID,
            message_id=sent.message_id,
            text=msg_text + "\n\n⏰ *Expired — trade skipped*",
            parse_mode="MarkdownV2",
        )
        return 0.0

    finally:
        _pending.pop(conf_id, None)


async def handle_callback(update: Update, _ctx: ContextTypes.DEFAULT_TYPE):
    """
    Handle inline button callbacks:
      approve_<uuid>  / reject_<uuid>   — live trade confirmations
      wl_<SYM>_<db_id>_<price>          — add coin to watchlist
    """
    query = update.callback_query
    if not _auth(update):
        logger.warning("Ignored button press from unauthorised user %s in chat %s",
                       getattr(update.effective_user, "id", "?"),
                       getattr(update.effective_chat, "id", "?"))
        await query.answer("Not authorised", show_alert=True)
        return
    await query.answer()

    data = query.data or ""
    if not data:
        return

    # ── Watchlist button ──────────────────────────────────────────────────
    if data.startswith("wl_"):
        parts = data.split("_", 3)   # wl, symbol, db_id, price
        if len(parts) >= 3:
            _, symbol, db_id, *price_parts = parts
            price = float(price_parts[0]) if price_parts else 0.0
            # Look up coin details from the research record
            try:
                row = db.get_research_by_id(int(db_id)) or {}
                coin_researcher.add_to_watchlist(
                    row.get("coin_id", symbol.lower()),
                    symbol,
                    row.get("name", symbol),
                    price,
                    row.get("suggested_usd", 0),
                    db_id,
                )
                await query.edit_message_reply_markup(None)
                await query.message.reply_text(
                    f"📌 *{symbol}* added to watchlist\\!  Use /watchlist to view\\.",
                    parse_mode="MarkdownV2",
                )
            except Exception as exc:
                logger.error("Watchlist callback error: %s", exc)
        return

    # ── Trade confirmation buttons ────────────────────────────────────────
    if "_" not in data:
        return

    action, conf_id = data.split("_", 1)
    if conf_id not in _pending:
        try:
            await query.edit_message_reply_markup(None)
        except Exception:
            pass
        return

    if action not in APPROVAL_SCALES:
        return
    event, verdict = _pending[conf_id]
    verdict["scale"] = APPROVAL_SCALES[action]
    verdict["approved"] = verdict["scale"] > 0
    db.update_confirmation_status(
        conf_id, "approved" if verdict["approved"] else "rejected"
    )
    event.set()


# ── Core cycle ─────────────────────────────────────────────────────────────

def _spec_state() -> dict:
    """The spec sleeve ledger; empty (with a warning) if it can't be read."""
    try:
        return spec_sleeve.load()
    except Exception as exc:
        logger.warning("Could not read the spec sleeve — treating it as empty: %s", exc)
        return {"positions": {}, "realised_pnl": 0.0}


def _fear_state() -> dict:
    """The fear sleeve ledger; empty (with a warning) if it can't be read."""
    try:
        return fear_sleeve.load()
    except Exception as exc:
        logger.warning("Could not read the fear sleeve — treating it as empty: %s", exc)
        return {"positions": {}, "realised_pnl": 0.0}


def _fear_reserved(base: str) -> float:
    """Coins of `base` the fear sleeve holds — never under the core's stops
    (executor.reserved_qty, set at startup)."""
    return fear_sleeve.held_qty(fear_sleeve.load(), base)


def _core_portfolio() -> dict:
    """
    The portfolio the CORE strategy and its circuit breakers see: every coin
    held, minus the spec and fear sleeves' holdings and P&L
    (spec_sleeve.core_view). full["spec"] and full["fear"] carry the sleeves'
    numbers; full["gross_total_usd"] the whole account.
    """
    full = spec_sleeve.core_view(multi_asset.get_full_portfolio(exchange), _spec_state())
    return spec_sleeve.core_view(full, _fear_state(), "fear")


def _cycle_symbols() -> list[str]:
    """Coins analysed this cycle, in run order: the last selection, else the
    anchors (SYMBOLS) — only coins that passed universe validation."""
    ok = set(universe.tradable())
    chosen = _selection.symbols if _selection else config.SYMBOLS
    return [s for s in chosen if s in ok]


def _open_positions(core_port: dict) -> list[str]:
    """Coins the bot bought and still holds (MAX_OPEN_POSITIONS counts these)."""
    return coin_selection.open_positions(core_port, list(db.list_position_symbols()))


def _select_coins() -> coin_selection.Selection:
    """Rank the universe and pick this cycle's coins (blocking: run in a thread)."""
    core = _core_portfolio()
    positions = _open_positions(core)
    tradable = universe.tradable()
    ranking = coin_selection.rank(exchange, tradable)
    sel = coin_selection.select(ranking, tradable, config.SYMBOLS, positions,
                                set(_spec_state()["positions"]))
    logger.info("Selected %s (open positions %d/%d%s)",
                ", ".join(f"{s.split('/')[0]}[{sel.why[s]}]" for s in sel.symbols),
                len(positions), config.MAX_OPEN_POSITIONS, ", full" if sel.full else "")
    db.log_event("selection", ", ".join(s.split("/")[0] for s in sel.symbols),
                 data={"symbols": sel.symbols, "why": sel.why,
                       "scores": {r.symbol: r.score for r in sel.ranking},
                       "open_positions": positions})
    return sel


def _stream_symbols() -> list[str]:
    """Live streams for every coin the bot trades or holds a position in."""
    syms = list(_cycle_symbols())
    try:
        syms += db.list_position_symbols()
    except Exception:
        pass
    return sorted({universe.ws_symbol(s) for s in syms})


async def _validate_universe() -> str:
    """Startup check of config.UNIVERSE against the exchange. Returns a status line."""
    try:
        v = await asyncio.to_thread(universe.validate, exchange)
    except Exception as exc:
        logger.warning("Universe validation failed (%s) — using the configured list", exc)
        return "Universe: not validated (exchange unavailable) — using the configured list"
    db.log_event("universe", f"{len(v.tradable)} tradable, {len(v.dropped)} dropped",
                 data={"tradable": v.tradable, "dropped": v.dropped})
    skipped = [s for s in config.SYMBOLS if s not in v.tradable]
    if skipped:
        logger.warning("Configured SYMBOLS failing validation, not traded: %s", skipped)
    line = f"Universe: {len(v.tradable)}/{len(universe.configured())} coins tradable"
    if v.dropped:
        line += " — dropped " + ", ".join(
            f"{s.split('/')[0]} ({r})" for s, r in v.dropped.items())
    return line


async def run_cycle():
    """
    One full interval: portfolio-wide checks once, then the coins for this
    cycle are chosen (coin_selection.py) and each runs the same pipeline,
    strongest first.

    Previously BTC and ETH each had their own ~200-line copy of the pipeline,
    which drifted: ETH got BTC's ML prediction, never logged refused/rejected
    trades, and fixes had to be applied twice.

    A failure in the portfolio phase (exchange/data down) propagates to _loop,
    so the CYCLE_FAILURE_HALT breaker can count it — before, every exception
    was swallowed here and that breaker could never trip. Per-asset failures
    are contained so one asset can't block the others.
    """
    global _selection
    btc_snap = await _portfolio_phase()
    if btc_snap is None:
        return
    try:   # the fear sleeve's rule: buy BTC once a day in extreme fear
        await _fear_check(btc_snap)
    except Exception:
        logger.exception("Fear sleeve check failed")
    try:   # which coins to analyse: anchors + open positions + the top N
        _selection = await asyncio.to_thread(_select_coins)
    except Exception as exc:
        logger.warning("Coin selection failed (%s) — reusing the last one", exc)
    try:   # live streams follow the coins traded / held (no-op when unchanged)
        await ws_stream.resubscribe(await asyncio.to_thread(_stream_symbols))
    except Exception as exc:
        logger.warning("WebSocket resubscribe failed: %s", exc)
    for symbol in _cycle_symbols():
        await _run_asset_cycle(symbol, snap=btc_snap if symbol == config.SYMBOL else None)
    await _manage_unlisted_positions()
    await _manage_spec_positions()
    await _maybe_alt_review()
    try:   # 7/30-day returns of past suggestions (the forward record)
        await asyncio.to_thread(spec_suggest.update_outcomes, exchange)
    except Exception as exc:
        logger.debug("Suggestion outcome update failed: %s", exc)


ALT_REVIEW_KEY = "alt_review_sent"


async def _maybe_alt_review() -> None:
    """
    Rollout checkpoint: once ALT_REVIEW_TRADES trades in coins beyond the
    anchors have an evaluated outcome, send their per-coin record (once) —
    review it before widening the universe. A reminder; nothing is paused.
    """
    try:
        if db.get_state(ALT_REVIEW_KEY):
            return
        summary = await asyncio.to_thread(analytics.alt_summary)
    except Exception as exc:
        logger.debug("Alt review check failed: %s", exc)
        return
    if summary["evaluated"] < config.ALT_REVIEW_TRADES:
        return
    db.set_state(ALT_REVIEW_KEY, json.dumps({"at": datetime.datetime.now().isoformat(),
                                             "evaluated": summary["evaluated"]}))
    db.log_event("alt_review", f"{summary['evaluated']} evaluated alt trades",
                 data=summary)
    lines = analytics.format_per_asset(summary["per_asset"])
    await notify(
        f"🧭 *Alt rollout checkpoint*\n"
        + _esc(f"{summary['evaluated']} alt trades now have an outcome: "
               f"{summary['win_rate']:.0%} win rate, net ${summary['pnl_usd']:+.2f} "
               f"(decision P&L after costs; "
               f"{', '.join(x.split('/')[0] for x in config.SYMBOLS)} not included).") + "\n"
        + "\n".join(_esc(line) for line in lines) + "\n"
        + _esc("Review these before adding coins to config.UNIVERSE. "
               "/performance has the full report.")
    )


async def _manage_unlisted_positions() -> None:
    """
    Tracked positions not analysed this cycle (a coin dropped from the
    universe) still need their exit: run the take-profit check for each. No
    analysis and no new buys — the resting stop-loss stays on the exchange
    as before. (Spec positions have their own ledger and aren't tracked here.)
    """
    try:
        cycle = set(_cycle_symbols())
        unlisted = [s for s in db.list_position_symbols() if s not in cycle]
    except Exception as exc:
        logger.warning("Could not list tracked positions: %s", exc)
        return
    for symbol in unlisted:
        if not bot_active:
            return
        try:
            price = float(exchange.fetch_ticker(symbol)["last"])
            await _check_take_profit(exchange, {"symbol": symbol, "price": price})
        except Exception as exc:
            logger.warning("%s: take-profit check for unlisted position failed: %s",
                           symbol, exc)


async def _portfolio_phase() -> dict | None:
    """
    Learning, valuation and circuit breakers — once per interval, before any
    asset trades. Returns the primary (BTC) snapshot to reuse, or None when
    trading must not proceed this interval (a breaker or the stop-loss halted).
    """
    global baseline_usd, bot_active

    logger.info("── analysis cycle start ──")
    db.log_event("cycle_start", "Analysis cycle started")
    try:
        snap = md.get_market_snapshot(exchange)
        full_port = _core_portfolio()
        base = config.SYMBOL.split("/")[0]
        port = {"usdt": full_port["usdt"],
                "btc": full_port["holdings"].get(base, {}).get("amount", 0)}

        # Evaluate previous ML prediction for drift detection
        if _last_ml_prediction and _last_ml_price:
            ml_signal.log_prediction_outcome(
                _last_ml_prediction, _last_ml_price, snap["price"]
            )

        # Evaluate outcomes of unevaluated decisions incl. holds (self-correction + RL)
        lessons = self_correction.evaluate_and_learn(current_price=snap["price"])
        attribution.persist_scoreboard()  # refresh Phase-2 scoreboard for API/dashboard
        for lesson in lessons:
            db.log_event("lesson", lesson, data={"source": "self_correction"})
        if lessons:
            joined = "\n".join(f"_{_esc(lesson)}_" for lesson in lessons[:3])
            await notify(
                f"🧠 *Lesson(s) learned from recent decisions:*\n{joined}"
            )
            # Feed RL agent with trade outcome reward
            try:
                last_trade = db.get_recent_trades(1)
                if last_trade and last_trade[0].get("outcome"):
                    t = last_trade[0]
                    entry_px = t.get("price", snap["price"])
                    pnl_pct = (snap["price"] / entry_px - 1) * 100 if entry_px > 0 else 0
                    reward = rl_position.compute_reward("hold", pnl_pct)
                    rl_position.learn(reward, snap, port, entry_px)
            except Exception:
                pass

        # The circuit breakers read this total: it must be the WHOLE portfolio
        # (all USDT + every asset, incl. coins locked by our stop-loss).
        # It used to be free USDT + free BTC only — ETH was never counted.
        total = db.save_snapshot(full_port["usdt_total"], port["btc"], snap["price"],
                                 total_usd=full_port["total_usd"])
        logger.info(
            "BTC $%.0f | RSI %.0f | F&G %s | TF=%s(%d/3) | Portfolio $%.2f",
            snap["price"], snap["rsi"], snap["fear_greed"],
            snap.get("tf_direction", "?"), snap.get("tf_agreement", 0), total,
        )
    except Exception as exc:
        logger.exception("Cycle error (portfolio phase)")
        db.log_event("error", str(exc), "error")
        await notify("⚠️ Cycle error — check bot\\.log")
        raise   # counted by _loop's CYCLE_FAILURE_HALT breaker

    # Circuit-breaker checks (daily loss, consecutive losses, drawdown, equity MA)
    if not await _check_circuit_breakers(total):
        return None

    # Stop-loss guard (legacy — kept for backward compatibility)
    if baseline_usd and total < baseline_usd * (1 - config.STOP_LOSS_PCT):
        msg = (
            f"⛔ *Stop\\-loss triggered\\!*\n"
            f"Started: ${baseline_usd:.2f} → Now: ${total:.2f} "
            f"\\({(total / baseline_usd - 1) * 100:.1f}%\\)\nBot paused\\."
        )
        logger.warning("Stop-loss hit. Pausing bot.")
        db.log_event("stop_loss", f"Portfolio dropped to ${total:.2f}", "warning",
                     {"baseline": baseline_usd, "current": total})
        bot_active = False
        await notify(msg)
        return None

    return snap


def _asset_snapshot(symbol: str) -> dict:
    """Market snapshot for any configured symbol, with market-wide Fear & Greed."""
    if symbol == config.SYMBOL:
        return md.get_market_snapshot(exchange)
    snap = multi_asset.get_asset_snapshot(exchange, symbol)
    fg = md.get_fear_greed()
    snap["fear_greed"] = fg["value"]
    snap["fear_greed_lbl"] = fg["label"]
    return snap


def _apply_timeframe_gate(decision: dict, snap: dict, base: str) -> None:
    """Block directional trades when < 2/3 timeframes agree with them."""
    tf_direction = snap.get("tf_direction", "mixed")
    tf_agreement = snap.get("tf_agreement", 0)
    if decision["action"] not in ("buy", "sell") or tf_agreement >= 2:
        return
    # Only block if the agreed direction contradicts or doesn't support the trade
    action_dir = "bullish" if decision["action"] == "buy" else "bearish"
    if tf_direction == action_dir:
        return
    original_action = decision["action"]
    decision["action"] = "hold"
    decision["reason"] = (
        f"Timeframe gate: only {tf_agreement}/3 timeframes agree ({tf_direction}) "
        f"— {original_action} blocked. Original: {decision['reason']}"
    )
    logger.info(
        "%s timeframe gate: blocked %s — %d/3 TFs agree, direction=%s",
        base, original_action, tf_agreement, tf_direction,
    )
    db.log_event("timeframe_gate",
                 f"{base} blocked {original_action}: {tf_agreement}/3 agree, {tf_direction}",
                 data={"symbol": snap.get("symbol"),
                       "tf_1h": snap.get("tf_regime_1h"),
                       "tf_4h": snap.get("tf_regime_4h"),
                       "tf_1d": snap.get("tf_regime_1d")})


def _apply_allocation_caps(decision: dict, base: str, cfg: dict, full_port: dict,
                           positions: list[str] | None = None) -> None:
    """Block a buy when this asset, or total crypto, is at its cap, or when it
    would open one coin more than MAX_OPEN_POSITIONS. Uses the whole
    portfolio: the executor's own cap only sees one asset + USDT."""
    if decision["action"] != "buy":
        return
    full = coin_selection.blocks_new_position(f"{base}/USDT", positions or [])
    if full:
        decision["action"] = "hold"
        decision["reason"] = f"Position limit: {full} — was: {decision['reason']}"
        logger.info("%s position limit: buy blocked (%s)", base, full)
        return
    total_usd = full_port["total_usd"]
    held_usd = full_port["holdings"].get(base, {}).get("usd_value", 0)
    alloc = held_usd / total_usd if total_usd > 0 else 0
    if alloc >= cfg["max_alloc_pct"]:
        decision["action"] = "hold"
        decision["reason"] = (
            f"{base} already at {alloc:.0%} (max {cfg['max_alloc_pct']:.0%}) "
            f"— was: {decision['reason']}"
        )
        logger.info("%s allocation cap: buy blocked at %.1f%%", base, alloc * 100)
    elif full_port["crypto_alloc_pct"] >= risk_settings.get("max_crypto") * 100:
        decision["action"] = "hold"
        decision["reason"] = (
            f"Total crypto at {full_port['crypto_alloc_pct']:.0f}% "
            f"(max {risk_settings.get('max_crypto'):.0%}) — was: {decision['reason']}"
        )
        logger.info("Total-crypto cap: %s buy blocked at %.1f%%",
                    base, full_port["crypto_alloc_pct"])


async def _recheck_after_approval(symbol: str, base: str, cfg: dict, decision: dict,
                                  snap: dict, session: int | None = None) -> tuple | None:
    """
    After you approve a live trade (up to 5 minutes later): refuse it if the
    bot was stopped or halted meanwhile, or the price moved more than
    APPROVAL_MAX_DRIFT_PCT; otherwise re-read balances and re-apply the caps
    and the position limit. Returns (snap, full_port, port) to execute with,
    or None when the trade must not go ahead (logged and reported).
    """
    def refuse(why: str):
        logger.info("%s trade not placed after approval — %s", base, why)
        db.log_trade({"action": decision["action"], "amount_usd": 0, "btc_amount": 0,
                      "success": False, "error": f"after approval: {why}"}, decision, snap)
        return notify(f"⛔ {_esc(base)} trade *not placed*: {_esc(why)}")

    if not (bot_active if session is None else _trading_in(session)):
        await refuse("the bot was stopped or halted while waiting for your approval")
        return None
    try:
        price = float((await asyncio.to_thread(exchange.fetch_ticker, symbol))["last"])
        full_port = await asyncio.to_thread(_core_portfolio)
    except Exception as exc:
        await refuse(f"couldn't re-check price and balances ({exc})")
        return None
    drift = price / snap["price"] - 1 if snap.get("price") else 0.0
    if abs(drift) > config.APPROVAL_MAX_DRIFT_PCT:
        await refuse(f"price moved {drift:+.1%} since the analysis "
                     f"(limit ±{config.APPROVAL_MAX_DRIFT_PCT:.0%})")
        return None
    action, reason = decision["action"], decision["reason"]
    _apply_allocation_caps(decision, base, cfg, full_port, _open_positions(full_port))
    if decision["action"] != action:
        why = decision["reason"].split(" — was:")[0]
        decision.update(action=action, reason=reason)   # the record keeps what you approved
        await refuse(why)
        return None
    port = {"usdt": full_port["usdt"],
            "btc": full_port["holdings"].get(base, {}).get("amount", 0),
            "total_usd": full_port["total_usd"]}
    return {**snap, "price": price}, full_port, port


async def _run_asset_cycle(symbol: str, snap: dict | None = None) -> None:
    """Take-profit → analysis → gates → (approval) → execution → notify, for one asset."""
    global _last_ml_prediction, _last_ml_price

    base = symbol.split("/")[0]
    cfg = config.asset_limits(symbol)
    session = _session_id

    # A circuit breaker, stop-loss or /stop may have halted the bot during an
    # earlier asset — never trade after a halt.
    if not bot_active:
        logger.info("%s cycle skipped — bot halted", base)
        return

    logger.info("── %s analysis ──", base)
    try:
        if snap is None:
            snap = _asset_snapshot(symbol)

        # Bot-managed take-profit — the only profit-realisation path (the agent
        # never sells). Realise the position if it's up to target.
        await _check_take_profit(exchange, snap)

        # Read the portfolio AFTER a possible take-profit (core view: the
        # spec sleeve's coins and P&L don't count against core caps)
        full_port = _core_portfolio()
        port = {
            "usdt": full_port["usdt"],
            # this asset's base amount ("btc" key kept for the shared pipeline)
            "btc": full_port["holdings"].get(base, {}).get("amount", 0),
            # whole-portfolio value, so the executor's per-coin cap is a share
            # of everything held, not of USDT + this coin
            "total_usd": full_port["total_usd"],
        }

        if symbol == config.SYMBOL:
            await _manage_grid(snap, port)   # grid_dca trades config.SYMBOL only

        # Claude multi-agent pipeline (market + sentiment + ML → decision).
        # Blocking (several Claude calls): run off the event loop so Telegram
        # buttons and commands stay responsive during analysis.
        decision = await asyncio.to_thread(claude_analyzer.analyze, snap, port, exchange=exchange)
        if not bot_active:
            # /stop (or a halt) arrived while analysis ran in its thread
            logger.info("%s cycle aborted after analysis — bot was stopped meanwhile", base)
            return

        _apply_timeframe_gate(decision, snap, base)

        # Per-asset advisory limits
        decision["trade_usd"] = max(
            cfg["min_trade_usd"],
            min(cfg["max_trade_usd"], float(decision.get("trade_usd", cfg["base_trade_usd"]))),
        )

        # Circuit-breaker sizing scale (0.5 when in drawdown / equity below MA)
        if _sizing_scale < 1.0 and decision["action"] in ("buy", "sell"):
            original_usd = decision["trade_usd"]
            decision["trade_usd"] = max(
                cfg["min_trade_usd"], round(original_usd * _sizing_scale, 2)
            )
            logger.info(
                "%s sizing scale %.0f%% applied: $%.2f → $%.2f",
                base, _sizing_scale * 100, original_usd, decision["trade_usd"],
            )

        # Mirror-ready alert the moment a validated gate fires (independent of
        # whether caps/approval let the bot itself act on it)
        await _maybe_gate_alert(decision, snap)

        _apply_allocation_caps(decision, base, cfg, full_port, _open_positions(full_port))

        # In LIVE mode, get human approval before any buy/sell — show the
        # ACTUAL executed size (risk-managed + min-notional bump), not
        # Claude's advisory trade_usd, so the number you approve matches
        # what fills.
        if not config.TESTNET and decision["action"] in ("buy", "sell"):
            preview = await asyncio.to_thread(
                executor.execute, exchange, decision, snap, port,
                size_scale=_sizing_scale, dry_run=True)
            if not preview.get("success"):
                # The executor would refuse this order (no edge, low USDT,
                # dust…) — don't ask you to approve something that won't run.
                logger.info("%s trade not sent for approval — executor refused: %s",
                            base, preview.get("error"))
                db.log_trade(preview, decision, snap)
                return
            # Dry-run ½× and 2× too, so the size buttons show exact amounts
            # (after limits, minimums and caps) and only appear when they differ.
            size_options = {}
            for mult in (0.5, 2.0):
                size_options[mult] = await asyncio.to_thread(
                    executor.execute, exchange, decision, snap, port,
                    size_scale=_sizing_scale * mult, dry_run=True)
            user_scale = await request_confirmation(decision, snap, port, preview=preview,
                                                    size_options=size_options)
            if not user_scale:
                logger.info("%s trade rejected/expired by user — skipping.", base)
                db.log_trade(
                    {"action": decision["action"], "amount_usd": 0,
                     "btc_amount": 0, "success": False, "error": "user_rejected"},
                    decision, snap,
                )
                return
            decision["user_size_mult"] = float(user_scale)   # kept with the trade
            approved = preview if float(user_scale) == 1.0 else size_options[float(user_scale)]
            max_usd = float(approved["planned_usd"])
            # The approval can take minutes: re-check everything it relied on
            fresh = await _recheck_after_approval(symbol, base, cfg, decision, snap, session)
            if fresh is None:
                return
            snap, full_port, port = fresh
        else:
            user_scale = 1.0
            max_usd = None

        if decision["action"] in ("buy", "sell") and not _trading_in(session):
            logger.info("%s %s not placed — the bot was stopped", base, decision["action"])
            return

        # Execute (executor has its own code-level safety checks; the
        # circuit-breaker sizing scale — and the size you chose — must reach
        # the EXECUTED amount)
        def book(r: dict) -> None:
            if r.get("success") and decision["action"] in ("buy", "sell"):
                db.update_position(symbol, decision["action"],
                                   r.get("btc_amount", 0), r.get("amount_usd", 0))
            if r.get("risk_data"):
                decision["risk_data"] = r["risk_data"]
            db.log_trade(r, decision, snap)

        scale = _sizing_scale * float(user_scale)
        result = await _dispatch(
            lambda: executor.execute(exchange, decision, snap, port, size_scale=scale,
                                     max_usd=max_usd, guard=_guard(session)),
            book)
        await _check_execution_health(result, symbol)
        await _warn_if_unprotected(result, symbol)
        # event names kept stable for report_generator / dashboard
        event = "trade" if symbol == config.SYMBOL else f"trade_{base.lower()}"
        db.log_event(event, f"{base} {decision['action'].upper()} ${decision['trade_usd']:.2f}",
                     data={"symbol": symbol, "action": decision["action"],
                           "amount": decision["trade_usd"],
                           "price": snap["price"], "success": result["success"],
                           "confidence": decision["confidence"],
                           "news_sentiment": decision.get("news_sentiment", "")})

        # Track ML prediction for drift detection next cycle (only the asset
        # the model was trained on has one)
        if ml_signal.has_model_for(symbol):
            _last_ml_prediction = decision.get("ml_prediction", None)
            _last_ml_price = snap["price"]

        await notify(_cycle_summary(decision, snap, base, full_port["total_usd"], result))

    except Exception as exc:
        logger.exception("%s cycle error", base)
        db.log_event("error", f"{base}: {exc}", "error", {"symbol": symbol})
        await notify(f"⚠️ {_esc(base)} cycle error — {_esc(str(exc)[:100])}")


async def _manage_grid(snap: dict, port: dict) -> None:
    """Grid/DCA for a sideways regime (off unless GRID_ENABLED)."""
    bb_width = (snap["bb_upper"] - snap["bb_lower"]) / snap["price"] * 100 if snap["price"] > 0 else 99
    is_sideways = (
        snap["rsi"] > 35 and snap["rsi"] < 65
        and bb_width < 6
        and snap.get("ichimoku_signal", "") == "inside_cloud_neutral"
    )
    if config.GRID_ENABLED and is_sideways and not grid_dca.is_grid_active():
        grid_plan = grid_dca.compute_grid_plan(snap, port)
        if grid_plan.strategy != "none":
            grid_result = grid_dca.execute_grid(exchange, grid_plan)
            logger.info("Grid activated: %s", grid_result)
            await notify(
                f"📐 *{_esc(grid_plan.strategy.upper())} activated*\n"
                f"_{_esc(grid_plan.rationale)}_"
            )
    elif not is_sideways and grid_dca.is_grid_active():
        cancelled = grid_dca.cancel_grid(exchange)
        logger.info("Grid cancelled — regime change (%d orders)", cancelled)
        await notify(f"📐 Grid cancelled — market no longer sideways \\({cancelled} orders\\)")


def _cycle_summary(decision: dict, snap: dict, base: str, total_usd: float,
                   result: dict) -> str:
    """Telegram summary of one asset's decision (MarkdownV2, values escaped)."""
    e = lambda v: _esc(str(v))
    emoji = {"buy": "🟢", "hold": "⚪", "sell": "🔴"}.get(decision["action"], "⚪")
    mode = " 🔴 LIVE" if not config.TESTNET else " 📝 PAPER" if config.PAPER else ""
    price_txt = e(f"${snap['price']:,}")
    conf_txt = e(f"{decision.get('confidence', 0):.0%}")
    lines = [
        f"{emoji} *{e(base)} {e(decision['action'].upper())}*{e(mode)}  \\|  {e(base)} {price_txt}",
        f"RSI {e(snap.get('rsi', '?'))}  \\|  "
        f"F\\&G {e(snap.get('fear_greed', '?'))}/100 {e('(' + str(snap.get('fear_greed_lbl', '?')) + ')')}",
        f"Portfolio: {e(f'${total_usd:.2f}')}  \\|  Confidence {conf_txt}",
        f"💬 _{e(decision.get('reason', ''))}_",
    ]
    if decision.get("market_assessment"):
        lines.append(f"📊 Market: {e(decision['market_assessment'])}")
    if decision.get("news_sentiment"):
        lines.append(f"📰 News: {e(decision['news_sentiment'])}")
    social = decision.get("social_sentiment", "")
    if social and social != "no social data":
        lines.append(f"💬 Social: {e(social)}")
    ml_pred, ml_prob = decision.get("ml_prediction", ""), decision.get("ml_probability")
    if ml_pred and ml_prob is not None:
        lines.append(f"🤖 ML: {e(ml_pred.upper())} {e(f'({ml_prob:.0%} up prob)')}")
    fr = snap.get("funding_rate")
    if fr is not None:
        lines.append(f"📈 Funding: {e(f'{fr}%')}  \\|  L/S: {e(snap.get('long_short_ratio', '?'))}")
    if result.get("error"):
        lines.append(f"⚠️ Skipped: {e(result['error'])}")
    try:
        lines.append(f"📊 {e(analytics.format_compact_report())}")
    except Exception:
        pass
    return "\n".join(lines)


async def _send_daily_briefing():
    """Send a plain-English morning briefing via Telegram."""
    try:
        snap = md.get_market_snapshot(exchange)
        price = snap["price"]
        total = _core_portfolio()["gross_total_usd"]
        fg = snap.get("fear_greed", "?")
        fg_lbl = snap.get("fear_greed_lbl", "")
        rsi = snap.get("rsi", "?")

        # Yesterday's trades
        trades = db.get_recent_trades(20)
        yesterday_buys = len([t for t in trades if t["action"] == "buy" and t.get("success")])
        yesterday_sells = len([t for t in trades if t["action"] == "sell" and t.get("success")])
        yesterday_holds = len([t for t in trades if t["action"] == "hold"])

        # Build briefing
        lines = [
            f"Good morning! Here's your daily crypto briefing:\n",
            f"BTC: ${price:,.0f} | RSI: {rsi} | Fear & Greed: {fg}/100 ({fg_lbl})",
            f"Portfolio: ${total:,.2f}",
            f"",
            f"Yesterday: {yesterday_holds} holds, {yesterday_buys} buys, {yesterday_sells} sells",
        ]

        if yesterday_buys == 0 and yesterday_sells == 0:
            lines.append("The bot held cash all day — conditions weren't favorable for trading. This is disciplined behavior.")

        # Market mood context
        if fg != "?" and int(fg) <= 20:
            lines.append("\nMarket mood: Extreme Fear. Historically, extreme fear periods often precede recoveries — but timing is uncertain.")
        elif fg != "?" and int(fg) >= 75:
            lines.append("\nMarket mood: Greed. Prices may be overextended. The bot will be cautious about new entries.")

        lines.append("\nNothing requires your action. The bot is monitoring 24/7.")

        await notify("\n".join(lines))
        logger.info("Daily briefing sent")
    except Exception as exc:
        logger.debug("Daily briefing error: %s", exc)


async def _loop():
    """Periodic loop: run cycle → sleep → check weekly review → repeat."""
    global bot_active, _emergency_event, _emergency_trigger, _cycle_failures
    _emergency_event = asyncio.Event()

    _last_briefing_date = ""

    while bot_active:
        _emergency_event.clear()

        # Daily morning briefing — once per day
        today_str = datetime.date.today().isoformat()
        if today_str != _last_briefing_date:
            _last_briefing_date = today_str
            try:
                await _send_daily_briefing()
            except Exception:
                logger.debug("Daily briefing failed")
        await _maybe_daily_spec_scan()

        # Exchange-error circuit breaker: a cycle that raises must not kill
        # the loop silently (the process would look healthy while trading is
        # dead), and repeated failures mean the exchange/API is unhealthy —
        # halt durably rather than retry forever.
        try:
            await run_cycle()         # every asset in config.SYMBOLS
            _cycle_failures = 0
        except Exception as exc:
            _cycle_failures += 1
            logger.error("Analysis cycle failed (%d/%d): %s",
                         _cycle_failures, config.CYCLE_FAILURE_HALT, exc, exc_info=True)
            db.log_event("cycle_error", str(exc)[:200], "error",
                         {"consecutive": _cycle_failures})
            if _cycle_failures >= config.CYCLE_FAILURE_HALT:
                bot_active = False
                _persist_halt(
                    f"cycle failure gate: {_cycle_failures} consecutive failures "
                    f"({str(exc)[:80]})"
                )
                await notify(
                    f"⛔ *Cycle failure halt*\n"
                    f"{_cycle_failures} consecutive analysis cycles failed\\.\n"
                    f"Last error: {_esc(str(exc)[:100])}\n"
                    f"Bot halted — investigate, then /start to resume\\."
                )
                break

        # Weekly deep-review check (Fable — runs ~once per week)
        if weekly_review.should_run():
            await notify("📊 Running weekly deep review with Claude Fable…")
            try:
                summary = weekly_review.run()
                await notify(
                    f"📊 *Weekly Review Complete*\n\n_{_esc(summary)}_"
                )
            except Exception:
                logger.exception("Weekly review error")
            try:
                await notify(_esc(attribution.report_text()))
            except Exception:
                logger.exception("Attribution report error")

        # ML model training/retraining (weekly, runs locally on VPS)
        if ml_signal.should_retrain():
            logger.info("ML model retraining triggered...")
            try:
                meta = await asyncio.to_thread(ml_signal.train_model, exchange)
                if "error" not in meta:
                    await notify(
                        f"🤖 *ML Model Retrained*\n"
                        f"Samples: {meta.get('samples', 0):,}\n"
                        f"Features: {meta.get('n_features', 0)}\n"
                        f"CV Accuracy: {meta.get('cv_accuracy', 0):.1%}\n"
                        f"F1 Score: {meta.get('cv_f1', 0):.3f}"
                    )
                else:
                    logger.warning("ML training skipped: %s", meta["error"])
            except Exception:
                logger.exception("ML training error")

        # Interruptible sleep — wakes early on flash crash / liquidation cascade
        sleep_secs = config.ANALYSIS_INTERVAL_HOURS * 3600
        for _ in range(sleep_secs):
            if not bot_active:
                return
            if _emergency_event.is_set():
                logger.info("Emergency event — sleep interrupted for immediate analysis")
                await notify(_emergency_wake_text(_emergency_trigger))
                _emergency_trigger = None
                break
            await asyncio.sleep(1)


# ── Telegram helpers ────────────────────────────────────────────────────────

def _gate_alert_text(decision: dict, snap: dict) -> str | None:
    """
    Mirror-ready gate alert: everything a human needs to place the same trade
    on a personal account within minutes. Returns None when no gate fired.

    Entry/target/stop use the identical ±PROFIT_TARGET_PCT barriers and
    LOOKAHEAD_HOURS time exit that produced the OOS validation record —
    the mirrored trade must be the trade that was validated, not a variant.
    """
    if decision.get("ml_buy_signal"):
        side = "BUY"
    elif decision.get("ml_sell_signal"):
        side = "SELL"
    else:
        return None

    price = float(snap["price"])
    symbol = snap.get("symbol") or config.SYMBOL
    prob = decision.get("ml_probability")
    pt = ml_signal.PROFIT_TARGET_PCT / 100
    sl = ml_signal.STOP_LOSS_PCT / 100
    target = price * (1 + pt) if side == "BUY" else price * (1 - pt)
    stop = price * (1 - sl) if side == "BUY" else price * (1 + sl)
    prob_txt = f"p={prob:.3f} cleared the validated gate" if prob is not None else "validated gate fired"

    return (
        f"🎯 GATE SIGNAL — {symbol} {side}\n"
        f"{prob_txt}\n\n"
        f"To mirror on a personal account (act within ~15 min, 1h-bar signal):\n"
        f"• Entry: market ≈ ${price:,.2f}\n"
        f"• Target: ${target:,.2f} ({'+' if side == 'BUY' else '-'}{ml_signal.PROFIT_TARGET_PCT}%)\n"
        f"• Stop: ${stop:,.2f} ({'-' if side == 'BUY' else '+'}{ml_signal.STOP_LOSS_PCT}%)\n"
        f"• Time exit: close after {ml_signal.LOOKAHEAD_HOURS}h if neither hits\n"
        f"• Suggested clip while verifying: $20–50\n\n"
        f"Basis: 123 OOS trades, 113W/10L. This signal extends the forward record."
    )


async def _maybe_gate_alert(decision: dict, snap: dict):
    """Send the mirror alert whenever a gate fires — even if the bot itself
    ends up capped, halted, or rejected: a human mirroring manually still
    wants the signal, and the event must enter the forward record."""
    text = _gate_alert_text(decision, snap)
    if not text:
        return
    symbol = snap.get("symbol") or config.SYMBOL
    side = "BUY" if decision.get("ml_buy_signal") else "SELL"
    db.log_event(
        "gate_signal",
        f"{symbol} {side} gate @ ${float(snap['price']):,.2f}",
        data={"symbol": symbol, "side": side, "price": snap["price"],
              "ml_probability": decision.get("ml_probability")},
    )
    await notify(_esc(text))


def _esc(text: str) -> str:
    """Escape MarkdownV2 special characters."""
    for ch in r"\_*[]()~`>#+-=|{}.!":
        text = text.replace(ch, f"\\{ch}")
    return text


async def _reply_md(update: Update, text: str, reply_markup=None) -> None:
    """Reply in MarkdownV2; if Telegram rejects the formatting, reply with the
    same text unformatted rather than not at all. Long texts are cut to fit."""
    msg = update.effective_message
    try:
        await msg.reply_text(text[:4000], parse_mode="MarkdownV2",
                             reply_markup=reply_markup)
    except BadRequest as exc:
        logger.warning("MarkdownV2 reply rejected (%s) — sending it as plain text", exc)
        await msg.reply_text(text.replace("\\", "")[:4000], reply_markup=reply_markup)


async def notify(text: str):
    if tg_app and config.TELEGRAM_CHAT_ID:
        try:
            await tg_app.bot.send_message(
                chat_id=config.TELEGRAM_CHAT_ID,
                text=text,
                parse_mode="MarkdownV2",
            )
        except Exception:
            # MarkdownV2 failed — retry as plain text (strip formatting)
            try:
                plain = text.replace("\\", "")
                await tg_app.bot.send_message(
                    chat_id=config.TELEGRAM_CHAT_ID,
                    text=plain,
                )
            except Exception as e2:
                logger.error("Telegram notify error: %s", e2)


def _auth(update: Update) -> bool:
    """
    Right chat AND right person. Checking only the chat let any member of a
    group chat approve live trades or /start the bot.
    """
    chat, user = update.effective_chat, update.effective_user
    if chat is None or user is None or str(chat.id) != config.TELEGRAM_CHAT_ID:
        return False
    allowed = config.TELEGRAM_ALLOWED_USER_IDS or {config.TELEGRAM_CHAT_ID}
    return str(user.id) in allowed


# ── Telegram command handlers ───────────────────────────────────────────────

async def _start_trading() -> str:
    """
    Initialise circuit-breaker baselines, websocket streams and the analysis
    loop. Shared by the /start command and process-boot auto-start.
    Caller must ensure the loop is not already active.
    Returns the human-readable status message.
    """
    global bot_active, analysis_loop, baseline_usd, _ws_tasks, _session_id
    global _session_peak_usd, _daily_start_usd, _daily_date, _sizing_scale

    _session_id += 1      # approvals from an earlier session are void

    # Same valuation as the cycle's circuit-breaker total (core portfolio)
    baseline_usd = _core_portfolio()["total_usd"]

    # Initialise circuit-breaker baselines for this session
    _session_peak_usd = baseline_usd
    _daily_start_usd  = baseline_usd
    _daily_date       = datetime.date.today().isoformat()
    _sizing_scale     = 1.0

    # Which universe coins can actually be traded (pair listed, trading,
    # minimums fit the coin's limits, enough volume)
    universe_line = await _validate_universe()

    # Start WebSocket real-time streams + anomaly detection
    ws_stream.on_anomaly(_on_anomaly)
    _ws_tasks = await ws_stream.start(await asyncio.to_thread(_stream_symbols))

    bot_active    = True
    analysis_loop = asyncio.create_task(_loop())

    logger.info("Bot started. Baseline: $%.2f", baseline_usd)
    db.log_event("bot_start", f"Bot started — baseline ${baseline_usd:.2f}",
                 data={"mode": ("PAPER" if config.PAPER else "TESTNET") if config.TESTNET else "LIVE",
                       "baseline": baseline_usd})

    mode = (("PAPER — simulated account, real prices" if config.PAPER else "TESTNET")
            if config.TESTNET else "🔴 LIVE — trades need your approval")
    return (
        f"✅ Bot started on {config.EXCHANGE_NAME} ({mode})\n"
        f"Portfolio: ${baseline_usd:.2f}\n"
        f"Interval: {config.ANALYSIS_INTERVAL_HOURS}h | "
        f"Stop-loss: -{config.STOP_LOSS_PCT:.0%}\n"
        f"WebSocket: real-time price + anomaly detection active\n"
        f"{universe_line}"
    )


async def _post_init(app: Application):
    """
    Auto-start the trading loop when the process boots.

    Without this, every systemd restart left the bot ALIVE BUT IDLE until a
    human sent /start in Telegram (observed live: 20h of zero cycles after a
    restart while telegram polling kept the process looking healthy).
    Opt out with BOT_AUTO_START=false.
    """
    import os
    # Settle interrupted orders on every boot, auto-start or not: fills are
    # booked now, and one that can't be settled keeps trading off.
    refusal = await _settle_orders()
    if refusal:
        logger.warning("Auto-start SUPPRESSED — %s", refusal)
        try:
            await app.bot.send_message(chat_id=config.TELEGRAM_CHAT_ID,
                                       text=f"♻️ Bot process restarted, but trading stays OFF: "
                                            f"{refusal}")
        except Exception:
            pass
        return
    if os.getenv("BOT_AUTO_START", "true").lower() not in ("1", "true", "yes"):
        logger.info("Auto-start disabled (BOT_AUTO_START) — waiting for /start")
        return
    if bot_active:
        return

    # A durable halt (circuit breaker or manual /stop) outranks auto-start —
    # a systemd restart must never resurrect trading past a risk halt.
    halt_reason = None
    try:
        halt_reason = db.get_state("halted")
    except Exception as exc:
        # fail closed: an unreadable halt record might be a halt
        logger.warning("Could not read halt state: %s", exc)
        halt_reason = f"halt state unreadable ({exc})"
    if halt_reason:
        logger.warning("Auto-start SUPPRESSED — durable halt active: %s", halt_reason)
        try:
            await app.bot.send_message(
                chat_id=config.TELEGRAM_CHAT_ID,
                text=(f"♻️ Bot process restarted, but trading stays HALTED:\n"
                      f"{halt_reason}\n\nSend /start to clear the halt and resume."),
            )
        except Exception:
            pass
        return

    text = await _start_trading()
    logger.info("Auto-started trading loop on process boot")
    try:
        await app.bot.send_message(
            chat_id=config.TELEGRAM_CHAT_ID,
            text="♻️ Bot process restarted — trading loop auto-started.\n\n" + text,
        )
    except Exception as exc:
        logger.warning("Auto-start Telegram notify failed: %s", exc)


async def cmd_start(update: Update, _ctx: ContextTypes.DEFAULT_TYPE):
    global _cycle_failures
    if not _auth(update):
        return
    if bot_active:
        await update.effective_message.reply_text("Bot is already running.")
        return

    # Interrupted orders are settled first; one that can't be keeps trading off
    # (and the halt in place) — /start can't override what the exchange did.
    refusal = await _settle_orders()
    if refusal:
        await update.effective_message.reply_text(f"⛔ Not started — {refusal}")
        return

    # /start is the explicit human override that clears any durable halt
    try:
        if db.get_state("halted"):
            db.clear_state("halted")
            logger.info("Durable halt cleared by /start")
    except Exception as exc:
        logger.warning("Could not clear halt state: %s", exc)
    _cycle_failures = 0

    # The consecutive-loss gate reads the trades table, which a halt freezes —
    # mark the newest trade as reviewed so the streak restarts from here. Any
    # /start does this, not only one after a loss halt: the human override
    # re-baselines every gate.
    try:
        newest = db.get_recent_trades(1)
        watermark = int(newest[0]["id"]) if newest else 0
        db.set_state(LOSS_STREAK_WATERMARK, watermark)
        logger.info("Loss streak cleared by /start (watermark trade id %d)", watermark)
    except Exception as exc:
        logger.warning("Could not set loss-streak watermark: %s", exc)

    text = await _start_trading()
    await update.effective_message.reply_text(text)


async def cmd_stop(update: Update, _ctx: ContextTypes.DEFAULT_TYPE):
    global bot_active, analysis_loop
    if not _auth(update):
        return
    bot_active = False
    saved = _persist_halt("manual stop via /stop")  # survives systemd restarts
    if analysis_loop:
        analysis_loop.cancel()
    await ws_stream.stop()
    for t in _ws_tasks:
        t.cancel()
    text = ("⛔ Bot stopped (WebSocket streams closed). Pending approvals will be "
            "refused if pressed.")
    if _inflight:
        text += ("\nAn order already on its way to the exchange can't be recalled: "
                 "its fill will still be recorded.")
    if not saved:
        text += ("\n\n⚠️ The stop could NOT be saved to the database: if the bot "
                 "restarts it will start trading again. Check the database, or set "
                 "BOT_AUTO_START=false.")
    await update.effective_message.reply_text(text)
    logger.info("Bot stopped by user.")
    db.log_event("bot_stop", "Bot stopped by user")


def _holding_lines(full: dict) -> list[str]:
    """
    /status, one line per coin held: amount, value, share of the portfolio
    and — for a position the bot bought — average entry and unrealised P&L.
    Then open positions against MAX_OPEN_POSITIONS and what was analysed.
    """
    total = full["total_usd"] or 0
    try:
        tracked = set(db.list_position_symbols())
    except Exception:
        tracked = set()
    lines = []
    held = sorted(((b, h) for b, h in full["holdings"].items() if h["amount"] > 0),
                  key=lambda bh: -bh[1].get("usd_value", 0))
    for base, h in held:
        line = (f"{base}:  {h['amount']:.6g} (${h['usd_value']:.2f}, "
                f"{h['usd_value'] / total * 100 if total else 0:.0f}%)")
        symbol = f"{base}/USDT"
        if symbol in tracked:
            pos = db.get_position(symbol)
            if pos["avg_entry"] > 0 and h.get("price"):
                line += (f"  avg ${pos['avg_entry']:,.6g} → "
                         f"{(h['price'] / pos['avg_entry'] - 1) * 100:+.1f}%")
        lines.append(line)
    positions = coin_selection.open_positions(full, sorted(tracked))
    analysed = ", ".join(s.split("/")[0] for s in _cycle_symbols()) or "none"
    lines.append(f"Positions: {len(positions)}/{config.MAX_OPEN_POSITIONS}  |  "
                 f"analysing {analysed}")
    return lines


async def cmd_status(update: Update, _ctx: ContextTypes.DEFAULT_TYPE):
    if not _auth(update):
        return
    try:
        snap    = md.get_market_snapshot(exchange)
        full    = _core_portfolio()
        btc_h   = full["holdings"].get("BTC", {})
        port    = {"usdt": full["usdt"], "btc": btc_h.get("amount", 0)}
        btc_val = btc_h.get("usd_value", 0)
        total   = full["total_usd"]
        alloc   = btc_val / total * 100 if total else 0
        bot_state = "🟢 Running" if bot_active else "⛔ Stopped"
        mode    = ("📝 PAPER" if config.PAPER else "TESTNET") if config.TESTNET else "🔴 LIVE"

        # Real-time WebSocket data
        rt_btc = ws_stream.get_realtime_state("btcusdt")
        rt_eth = ws_stream.get_realtime_state("ethusdt")
        ws_status = "🟢 WS" if rt_btc["connected"] else "⚪ WS off"
        ws_lines = [ws_status]
        if rt_btc["connected"] and rt_btc["price"] > 0:
            ws_lines.append(f"BTC ${rt_btc['price']:,.0f} ({rt_btc['price_change_5m_pct']:+.2f}% 5m)")
        if rt_eth["connected"] and rt_eth["price"] > 0:
            ws_lines.append(f"ETH ${rt_eth['price']:,.0f} ({rt_eth['price_change_5m_pct']:+.2f}% 5m)")

        await update.effective_message.reply_text(
            f"📊 *Status: {bot_state} ({mode})*\n"
            f"BTC: ${snap['price']:,}  |  RSI {snap['rsi']}  |  F&G {snap['fear_greed']}\n"
            f"USDT: ${full['usdt_total']:.2f} (${port['usdt']:.2f} spendable)\n"
            + "".join(f"{line}\n" for line in _holding_lines(full))
            + f"Total: ${total:.2f}  |  BTC alloc {alloc:.0f}%  |  "
            f"crypto {full['crypto_alloc_pct']:.0f}%\n"
            + (f"Spec sleeve: ${full['spec']['value']:.2f} in {full['spec']['positions']} "
               f"position(s), P&L {full['spec']['pnl']:+.2f}  |  account "
               f"${full['gross_total_usd']:.2f}\n" if full["spec"]["positions"]
               or full["spec"]["realised_pnl"] else "")
            + (f"Fear sleeve: ${full['fear']['value']:.2f} of BTC (cost "
               f"${full['fear']['open_cost']:.2f}), P&L {full['fear']['pnl']:+.2f}  |  "
               f"/fear\n" if full["fear"]["positions"] or full["fear"]["realised_pnl"] else "")
            + (f"{exchange.summary()}\n" if getattr(exchange, "paper", False) else "")
            + f"{' | '.join(ws_lines)}",
            parse_mode="Markdown",
        )
    except Exception as e:
        await update.effective_message.reply_text(f"Error: {e}")


async def cmd_analyze(update: Update, _ctx: ContextTypes.DEFAULT_TYPE):
    if not _auth(update):
        return
    await update.effective_message.reply_text("🔍 Running one-off analysis…")
    try:
        await run_cycle()
    except Exception as exc:   # already logged + notified by the cycle
        logger.warning("One-off analysis failed: %s", exc)


async def cmd_history(update: Update, _ctx: ContextTypes.DEFAULT_TYPE):
    if not _auth(update):
        return
    rows = db.get_recent_trades(5)
    if not rows:
        await update.effective_message.reply_text("No trades yet.")
        return
    lines = ["*Last 5 trades:*"]
    for row in rows:
        e = {"buy": "🟢", "sell": "🔴", "hold": "⚪"}.get(row["action"], "⚪")
        outcome  = f" [{row['outcome']}]" if row.get("outcome") else ""
        status   = "✓" if row["success"] else f"✗ {row.get('error') or ''}"
        lines.append(
            f"{e} {row['created_at'][:10]}  "
            f"{row['action'].upper()}  "
            f"${row['amount_usd']:.2f}  "
            f"@${row.get('price', 0):,.0f}  "
            f"{status}{outcome}"
        )
    await update.effective_message.reply_text("\n".join(lines), parse_mode="Markdown")


async def cmd_lessons(update: Update, _ctx: ContextTypes.DEFAULT_TYPE):
    if not _auth(update):
        return
    lessons = db.get_active_lessons(10)
    if not lessons:
        await update.effective_message.reply_text("No lessons learned yet. Keep trading!")
        return
    lines = ["*Active lessons Claude has learned:*"]
    for i, l in enumerate(lessons, 1):
        lines.append(f"{i}. {l}")
    await update.effective_message.reply_text("\n".join(lines), parse_mode="Markdown")


async def cmd_review(update: Update, _ctx: ContextTypes.DEFAULT_TYPE):
    if not _auth(update):
        return
    await update.effective_message.reply_text("📊 Running deep review with Claude Fable (may take a few minutes)…")
    try:
        summary = weekly_review.run()
        await update.effective_message.reply_text(
            f"📊 *Weekly Review*\n\n{summary}",
            parse_mode="Markdown",
        )
    except Exception as e:
        await update.effective_message.reply_text(f"Review error: {e}")


async def cmd_newcoins(update: Update, _ctx: ContextTypes.DEFAULT_TYPE):
    """Scan CoinGecko for newly listed + trending coins; score top 3 with Fable."""
    if not _auth(update):
        return
    await update.effective_message.reply_text(
        "🔍 Scanning new coins\\.\\.\\. this takes 60\\-90 seconds while Claude reads "
        "GitHub stats, market data, and community metrics for each candidate\\.",
        parse_mode="MarkdownV2",
    )

    loop = asyncio.get_event_loop()
    try:
        reports = await loop.run_in_executor(None, coin_researcher.scan_new_coins)
    except Exception as e:
        logger.exception("New coin scan error")
        await update.effective_message.reply_text(f"Scan error: {e}")
        return

    _background(_suggest_from_reports(reports))   # "buy" picks that pass the filters
    await _reply_md(update, coin_researcher.format_scan_summary(reports))

    # Send full report + watchlist button for each 'buy' or 'watch' verdict
    for r in reports:
        if r.get("verdict") in ("buy", "watch"):
            full = coin_researcher.format_deep_report(r)
            keyboard = InlineKeyboardMarkup([[
                InlineKeyboardButton(
                    "📌 Add to Watchlist",
                    callback_data=f"wl_{r['symbol']}_{r.get('_db_id', '')}_{r.get('price_usd', 0)}",
                )
            ]])
            await _reply_md(update, full, reply_markup=keyboard)


async def cmd_research(update: Update, _ctx: ContextTypes.DEFAULT_TYPE):
    """Deep research on any coin by symbol or name: /research RNDR"""
    if not _auth(update):
        return
    args = (_ctx.args or [])
    if not args:
        await update.effective_message.reply_text(
            "Usage: /research \\<symbol or name\\>\nExample: /research RNDR",
            parse_mode="MarkdownV2",
        )
        return

    query = " ".join(args).strip()
    await update.effective_message.reply_text(
        f"🔬 Researching *{_esc(query)}* with Claude Fable \\(may take a few minutes\\)\\.\\.\\.",
        parse_mode="MarkdownV2",
    )

    loop = asyncio.get_event_loop()
    try:
        report = await loop.run_in_executor(
            None, coin_researcher.research_by_query, query
        )
    except Exception as e:
        logger.exception("Research error for %s", query)
        await update.effective_message.reply_text(f"Research error: {e}")
        return

    if not report:
        await update.effective_message.reply_text(
            f"❌ Coin '{_esc(query)}' not found on CoinGecko\\. "
            f"Try the full name or CoinGecko ID\\.",
            parse_mode="MarkdownV2",
        )
        return

    full = coin_researcher.format_deep_report(report)
    keyboard = None
    if report.get("verdict") in ("buy", "watch"):
        keyboard = InlineKeyboardMarkup([[
            InlineKeyboardButton(
                "📌 Add to Watchlist",
                callback_data=f"wl_{report['symbol']}_{report.get('_db_id', '')}_{report.get('price_usd', 0)}",
            )
        ]])

    await _reply_md(update, full, reply_markup=keyboard)


async def cmd_watchlist(update: Update, _ctx: ContextTypes.DEFAULT_TYPE):
    """Show saved investment watchlist."""
    if not _auth(update):
        return
    items = coin_researcher.get_watchlist()
    if not items:
        await update.effective_message.reply_text(
            "Watchlist is empty\\. Use /newcoins or /research then tap *📌 Add to Watchlist*\\.",
            parse_mode="MarkdownV2",
        )
        return

    lines = ["📌 *Your Investment Watchlist*\n"]
    for item in items:
        lines.append(
            f"• *{_esc(item['symbol'])}* — {_esc(item['name'])}\n"
            f"  Entry price: ${_esc(str(item.get('entry_price', '?')))}\n"
            f"  Target invest: ${_esc(str(item.get('target_usd', '?')))}"
        )

    recent = coin_researcher.get_recent_research(5)
    if recent:
        lines.append("\n*Recent research:*")
        for r in recent:
            v = {"buy": "✅", "watch": "👀", "avoid": "❌"}.get(r.get("verdict", ""), "❓")
            wl = " 📌" if r.get("on_watchlist") else ""
            lines.append(
                f"  {v} {_esc(r['symbol'])} {r.get('investment_score', 0)}/100{_esc(wl)} "
                f"— {_esc(r.get('summary', '')[:60])}"
            )

    await update.effective_message.reply_text("\n".join(lines), parse_mode="MarkdownV2")


async def cmd_performance(update: Update, _ctx: ContextTypes.DEFAULT_TYPE):
    """Show performance analytics — /performance or /performance 7 or /performance 30."""
    if not _auth(update):
        return
    args = _ctx.args or []
    days = None
    if args:
        try:
            days = int(args[0])
        except ValueError:
            pass

    try:
        report = analytics.format_report(days)
        await update.effective_message.reply_text(report, parse_mode="Markdown")
    except Exception as e:
        await update.effective_message.reply_text(f"Analytics error: {e}")


async def cmd_screen(update: Update, _ctx: ContextTypes.DEFAULT_TYPE):
    """Scan top 50 coins and rank by momentum score."""
    if not _auth(update):
        return
    await update.effective_message.reply_text("📊 Scanning top 50 coins by momentum...")
    loop = asyncio.get_event_loop()
    try:
        results = await loop.run_in_executor(None, coin_screener.run_screening, 50)
        msg = coin_screener.format_screening_telegram(results)
        await update.effective_message.reply_text(msg)
    except Exception as e:
        await update.effective_message.reply_text(f"Screening error: {e}")


async def cmd_report(update: Update, _ctx: ContextTypes.DEFAULT_TYPE):
    """Generate weekly market report with Claude Fable."""
    if not _auth(update):
        return
    args = _ctx.args or []
    days = 7
    if args:
        try:
            days = int(args[0])
        except ValueError:
            pass

    await update.effective_message.reply_text(f"📊 Generating {days}-day market report with Claude Fable (may take a few minutes)...")
    loop = asyncio.get_event_loop()
    try:
        report = await loop.run_in_executor(None, report_generator.generate_report, days, "weekly" if days <= 7 else "monthly")
        if report.get("content"):
            content = report["content"]
            # Split if too long for Telegram
            if len(content) > 4000:
                await update.effective_message.reply_text(content[:4000])
                await update.effective_message.reply_text(content[4000:8000])
            else:
                await update.effective_message.reply_text(content)
        else:
            await update.effective_message.reply_text("Report generation failed — check logs.")
    except Exception as e:
        await update.effective_message.reply_text(f"Report error: {e}")


async def cmd_thesis(update: Update, _ctx: ContextTypes.DEFAULT_TYPE):
    """Generate investment thesis for any coin: /thesis SOL or /thesis SOL 5000"""
    if not _auth(update):
        return
    args = _ctx.args or []
    if not args:
        await update.effective_message.reply_text("Usage: /thesis <symbol> [portfolio_size]\nExample: /thesis SOL 10000")
        return

    query = args[0].strip()
    portfolio_size = 10000
    if len(args) > 1:
        try:
            portfolio_size = float(args[1])
        except ValueError:
            pass

    await update.effective_message.reply_text(f"🔬 Generating investment thesis for *{query.upper()}* (portfolio: ${portfolio_size:,.0f})...\nThis uses Claude Fable and may take a few minutes.", parse_mode="Markdown")
    loop = asyncio.get_event_loop()
    try:
        result = await loop.run_in_executor(None, thesis_generator.generate_thesis, query, portfolio_size)
        if not result:
            await update.effective_message.reply_text(f"Coin '{query}' not found on CoinGecko.")
            return
        if result.get("error"):
            await update.effective_message.reply_text(f"Thesis error: {result['error']}")
            return

        thesis = result["thesis"]
        header = f"📋 *Investment Thesis — {result['symbol']}*\n{result['name']} | ${result.get('price', 0):,.4f} | Cap: ${(result.get('market_cap') or 0)/1e9:.1f}B\n\n"

        # Split if too long
        full = header + thesis
        if len(full) > 4000:
            await update.effective_message.reply_text(full[:4000], parse_mode="Markdown")
            if len(thesis) > 3800:
                await update.effective_message.reply_text(thesis[3800:7600])
        else:
            await update.effective_message.reply_text(full, parse_mode="Markdown")
    except Exception as e:
        await update.effective_message.reply_text(f"Thesis error: {e}")


# ── Speculative sleeve (/spec) ──────────────────────────────────────────────

_bg_tasks: set[asyncio.Task] = set()   # keep refs: a bare create_task can be GC'd


def _background(coro) -> None:
    """
    Run a flow that waits for a button press OUTSIDE the update handler:
    Telegram updates are processed one at a time, so a handler awaiting its
    own ✅ would deadlock — the press could never be handled.
    """
    task = asyncio.create_task(coro)
    _bg_tasks.add(task)
    task.add_done_callback(_bg_tasks.discard)


async def _say(text: str) -> None:
    """Plain-text Telegram message (no Markdown — prices are full of . and $)."""
    if tg_app and config.TELEGRAM_CHAT_ID:
        try:
            await tg_app.bot.send_message(chat_id=config.TELEGRAM_CHAT_ID, text=text)
        except Exception as exc:
            logger.error("Telegram send failed: %s", exc)


async def _ask_choice(text: str, usd: float | None, timeout: int = 300,
                      size_options: dict[float, float] | None = None,
                      execute_label: str = "✅ Execute",
                      cancel_label: str = "❌ Cancel") -> float | None:
    """
    Plain-text prompt with ✅ / ❌ (and ½× / 2× when `size_options` maps those
    multipliers to dollar amounts). Returns the chosen multiplier, 0.0 if
    rejected, None if it expired.
    """
    conf_id = str(uuid_mod.uuid4())
    event = asyncio.Event()
    verdict = {"approved": False, "scale": 0.0}
    _pending[conf_id] = (event, verdict)
    previews = {m: {"success": True, "planned_usd": u} for m, u in (size_options or {}).items()}
    keyboard = _approval_keyboard(conf_id, {"planned_usd": usd} if usd else None, previews,
                                  execute_label=execute_label, cancel_label=cancel_label)
    sent = await tg_app.bot.send_message(chat_id=config.TELEGRAM_CHAT_ID, text=text,
                                         reply_markup=keyboard)
    try:
        await asyncio.wait_for(event.wait(), timeout=timeout)
        scale = verdict["scale"] if verdict["approved"] else 0.0
        if scale:
            chosen = usd if scale == 1.0 else (size_options or {}).get(scale)
            suffix = "\n\n✅ Executing" + (f" ${chosen:.2f}…" if chosen else "…")
        else:
            suffix = "\n\n❌ " + cancel_label.lstrip("❌ ").strip()
    except asyncio.TimeoutError:
        scale, suffix = None, "\n\n⏰ Expired — nothing done"
    finally:
        _pending.pop(conf_id, None)
    try:
        await tg_app.bot.edit_message_text(chat_id=config.TELEGRAM_CHAT_ID,
                                           message_id=sent.message_id, text=text + suffix)
    except Exception:
        pass
    return scale


async def _ask_approval(text: str, usd: float | None, timeout: int = 300) -> bool:
    """✅/❌ approval for a plain-text prompt (spec trades). True = approved."""
    return bool(await _ask_choice(text, usd, timeout=timeout))


# One spec order at a time: room is checked, the order placed and the ledger
# updated under this lock, so two approvals can't both spend the same room
# (or a close race a take-profit for the same coins).
_spec_order_lock = asyncio.Lock()

STOPPED_REASON = "the bot is stopped or halted — send /start first"


def _spec_existing_qty(symbol: str) -> float:
    return float((_spec_state()["positions"].get(symbol) or {}).get("qty", 0.0))


async def _spec_open_flow(base: str, usd: float, stop_pct, tp_pct) -> None:
    session = _session_id
    if not bot_active:
        await _say(f"⚠️ Not opened — {STOPPED_REASON}.")
        return

    def check():
        core = _core_portfolio()
        return spec_sleeve.check_open(exchange, base, usd, stop_pct, tp_pct,
                                      core["total_usd"], core["usdt"])
    try:
        plan = await asyncio.to_thread(check)
    except ValueError as exc:
        await _say(f"⚠️ {exc}")
        return
    except Exception as exc:
        logger.exception("Spec check failed")
        await _say(f"⚠️ Spec check failed: {exc}")
        return

    if not await _ask_approval(spec_sleeve.describe_plan(plan), plan.usd):
        return
    async with _spec_order_lock:
        if not bot_active:
            await _say(f"⚠️ {base} not bought — {STOPPED_REASON}.")
            return
        try:   # re-check: price, room and balances may have moved while you decided
            plan = await asyncio.to_thread(check)
        except ValueError as exc:
            await _say(f"⚠️ Not bought — {exc}")
            return
        if not _trading_in(session):       # checked at the order, after every await
            await _say(f"⚠️ {base} not bought — {STOPPED_REASON}.")
            return

        existing = _spec_existing_qty(plan.symbol)

        def book(r: dict) -> None:
            if r["success"]:
                spec_sleeve.record_open(plan.symbol, r["btc_amount"], r["amount_usd"],
                                        plan.stop_pct, plan.tp_pct)

        result = await _dispatch(
            lambda: executor.spec_buy(exchange, plan.symbol, plan.usd, plan.price,
                                      plan.stop_pct, plan.stop_type, existing,
                                      guard=_guard(session), tp_pct=plan.tp_pct),
            book)
        await _check_execution_health(result, plan.symbol)
        if not result["success"]:
            db.log_event("spec_trade", f"{plan.symbol} buy failed: {result.get('error')}",
                         "warning", {"symbol": plan.symbol, "usd": plan.usd})
            await _say(f"⚠️ Spec buy of {plan.symbol} failed: {result.get('error')}")
            return
    db.log_event("spec_trade", f"{plan.symbol} BUY ${result['amount_usd']:.2f}",
                 data={"symbol": plan.symbol, "action": "buy", "usd": result["amount_usd"],
                       "qty": result["btc_amount"], "price": result.get("fill_price"),
                       "stop_pct": plan.stop_pct, "tp_pct": plan.tp_pct})
    msg = (f"🎲 Bought {result['btc_amount']:.8g} {base} for ${result['amount_usd']:.2f} "
           f"@ ${result.get('fill_price', plan.price):,.8g}")
    if plan.stop_pct is not None:
        msg += (f"\nStop −{plan.stop_pct:.0%} placed ({plan.stop_type})" if result["stop_protected"]
                else "\n⚠️ The stop was REJECTED by the exchange — the position has no stop. "
                     "Check open orders, or /spec close " + base)
    await _say(msg)


async def _spec_close_flow(coin: str) -> None:
    base = coin.upper().split("/")[0]
    symbol = f"{base}/USDT"
    pos = _spec_state()["positions"].get(symbol)
    if not pos:
        await _say(f"⚠️ No open spec position in {base}.")
        return
    try:
        price = float((await asyncio.to_thread(exchange.fetch_ticker, symbol))["last"])
        held, _ = md.held(await asyncio.to_thread(exchange.fetch_balance), base)
    except Exception as exc:
        await _say(f"⚠️ Couldn't price {symbol}: {exc}")
        return
    qty = min(pos["qty"], held)
    value = qty * price
    pnl = value - pos["cost"]
    text = (f"🎲 SELL SPEC POSITION — CONFIRM\n\nSell {qty:.8g} {base} (~${value:.2f}) "
            f"@ ~${price:,.8g}\nCost ${pos['cost']:.2f} → P&L {'+' if pnl >= 0 else '−'}"
            f"${abs(pnl):.2f}\n\n⏰ Expires in 5 minutes")
    if not await _ask_approval(text, value):
        return
    await _spec_sell(symbol, pos, qty, price, reason="closed by you", approved=True)


def _spec_remainder_stop(symbol: str, pos: dict, avg: float) -> dict | None:
    """The stop a spec position was opened with, for what a partial sell
    leaves: its stop % under the average entry, the pair's stop type."""
    if pos.get("stop_pct") is None:
        return None
    market = (getattr(exchange, "markets", None) or {}).get(symbol) or {}
    return {"stop_price": avg * (1 - pos["stop_pct"]),
            "stop_type": spec_sleeve.stop_type_for(market),
            "limit_gap": config.SPEC_STOP_LIMIT_GAP}


async def _spec_sell(symbol: str, pos: dict, qty: float, price: float, reason: str,
                     approved: bool = False) -> bool:
    """Sell `qty` of a spec position. approved=True: after your approval,
    which can be minutes old — the position must be unchanged, the price
    within APPROVAL_MAX_DRIFT_PCT, and no more than is held is sold."""
    async with _spec_order_lock:
        asked = pos
        pos = _spec_state()["positions"].get(symbol)   # may have closed meanwhile
        if not pos:
            return False
        if approved:
            base = symbol.split("/")[0]
            if (pos["qty"], pos["cost"]) != (asked["qty"], asked["cost"]):
                await _say(f"⚠️ {base} not sold — the position changed while you decided.")
                return False
            try:
                fresh = float((await asyncio.to_thread(exchange.fetch_ticker, symbol))["last"])
                held, _ = md.held(await asyncio.to_thread(exchange.fetch_balance), base)
            except Exception as exc:
                await _say(f"⚠️ {base} not sold — couldn't re-check price and balance: {exc}")
                return False
            drift = fresh / price - 1
            if abs(drift) > config.APPROVAL_MAX_DRIFT_PCT:
                await _say(f"⚠️ {base} not sold — price moved {drift:+.1%} since the prompt "
                           f"(limit ±{config.APPROVAL_MAX_DRIFT_PCT:.0%}). Send /spec close again.")
                return False
            price, qty = fresh, min(qty, held)
        qty = min(qty, pos["qty"])
        avg = pos["cost"] / pos["qty"] if pos["qty"] else price
        booked = {"pnl": 0.0}

        def book(r: dict) -> None:   # only what actually filled leaves the ledger
            if r["success"]:
                booked["pnl"] = spec_sleeve.record_sell(symbol, r["btc_amount"],
                                                        r["amount_usd"])

        # no guard: closing a spec position reduces risk and works while stopped
        result = await _dispatch(
            lambda: executor.take_profit_sell(
                exchange, symbol, qty, avg, price, book="spec",
                needs_stop=pos.get("stop_pct") is not None,
                remainder_stop=_spec_remainder_stop(symbol, pos, avg),
                position_qty=pos["qty"]),
            book)
        await _check_execution_health(result, symbol)
        await _warn_if_unprotected(result, symbol)   # a failed/partial sell may lose the stop
        if not result["success"]:
            await _say(f"⚠️ Spec sell of {symbol} failed: {result.get('error')}")
            return False
        pnl = booked["pnl"]
    db.log_event("spec_trade", f"{symbol} SELL ${result['amount_usd']:.2f} ({reason})",
                 data={"symbol": symbol, "action": "sell", "usd": result["amount_usd"],
                       "qty": result["btc_amount"], "pnl": round(pnl, 2), "reason": reason,
                       "partial": bool(result.get("partial"))})
    msg = (f"🎲 Sold {result['btc_amount']:.8g} {symbol.split('/')[0]} for "
           f"${result['amount_usd']:.2f} — {reason}, P&L {'+' if pnl >= 0 else '−'}${abs(pnl):.2f}")
    if result.get("partial"):
        msg += (f"\n⚠️ Only part filled: {qty - result['btc_amount']:.8g} still held and "
                f"still in the sleeve" + (", stop put back on it"
                                          if result.get("reprotected_qty") else ""))
    await _say(msg)
    return True


def _spec_exit_proceeds(symbol: str, pos: dict, price: float) -> float:
    """
    What a position closed OUTSIDE the bot (its stop fired, or you sold on
    Binance) brought in: the account's sell fills since it opened, else the
    stop price (or the current price) as an estimate.
    """
    try:
        trades = exchange.fetch_my_trades(symbol, since=int(pos.get("opened_at", 0)) * 1000)
        sells = [t for t in trades if t.get("side") == "sell"]
        if sells:
            return float(sum(t.get("cost") or 0 for t in sells))
    except Exception as exc:
        logger.debug("fetch_my_trades %s failed: %s", symbol, exc)
    if pos.get("stop_pct") and pos["qty"]:
        exit_px = pos["cost"] / pos["qty"] * (1 - pos["stop_pct"])   # ≈ where the stop sat
    else:
        exit_px = price
    return pos["qty"] * exit_px


async def _manage_spec_positions() -> None:
    """
    Each cycle: notice spec positions the exchange already closed (stop
    fired, or sold by hand) and book them; sell at the take-profit you set.
    """
    state = _spec_state()
    if not state["positions"]:
        return
    try:
        bal = await asyncio.to_thread(exchange.fetch_balance)
    except Exception as exc:
        logger.warning("Spec management: balance unavailable: %s", exc)
        return
    for symbol, pos in list(state["positions"].items()):
        base = symbol.split("/")[0]
        try:
            price = float((await asyncio.to_thread(exchange.fetch_ticker, symbol))["last"])
        except Exception as exc:
            logger.warning("Spec management: no price for %s: %s", symbol, exc)
            continue
        held, _ = md.held(bal, base)
        if held < pos["qty"] * 0.5:
            proceeds = await asyncio.to_thread(_spec_exit_proceeds, symbol, pos, price)
            async with _spec_order_lock:
                if symbol not in _spec_state()["positions"]:
                    continue   # booked by a sell that finished meanwhile
                pnl = spec_sleeve.record_close(symbol, proceeds)
            db.log_event("spec_trade", f"{symbol} closed on the exchange (stop or manual)",
                         data={"symbol": symbol, "action": "sell", "usd": round(proceeds, 2),
                               "pnl": round(pnl, 2), "reason": "closed on exchange"})
            await _say(f"🎲 {symbol} spec position is closed on the exchange (stop fired or "
                       f"sold by hand) — booked ≈${proceeds:.2f}, P&L "
                       f"{'+' if pnl >= 0 else '−'}${abs(pnl):.2f}")
            continue
        avg = pos["cost"] / pos["qty"] if pos["qty"] else 0
        if pos.get("tp_pct") and avg > 0 and price >= avg * (1 + pos["tp_pct"]):
            await _spec_sell(symbol, pos, min(pos["qty"], held), price,
                             reason=f"take-profit +{pos['tp_pct']:.0%} you set")


# ── Bot-suggested spec trades (spec_suggest.py) ─────────────────────────────

_last_spec_scan_date = ""


def _sleeve_on() -> bool:
    try:
        return risk_settings.spec_budget(_core_portfolio()["total_usd"]) > 0
    except Exception:
        return False


async def _offer_suggestion(report: dict) -> None:
    """Size + check a researched coin, send it to you, act on your choice."""
    def prep():
        records = spec_suggest.load()
        if spec_suggest.sent_today(records) >= config.SPEC_SUGGEST_MAX_PER_DAY:
            raise ValueError("daily suggestion limit reached")
        reason = spec_suggest.blocked_reason(f"{str(report['symbol']).upper()}/USDT", records)
        if reason:
            raise ValueError(reason)
        core = _core_portfolio()
        sugg = spec_suggest.build(exchange, report, core["total_usd"], core["usdt"])
        spec_suggest.record(sugg)
        return sugg
    try:
        sugg = await asyncio.to_thread(prep)
    except ValueError as exc:
        logger.info("Spec suggestion for %s dropped: %s", report.get("symbol"), exc)
        return
    except Exception:
        logger.exception("Spec suggestion for %s failed", report.get("symbol"))
        return

    plan = sugg.plan
    session = _session_id       # a press after a stop (and a new /start) is void
    db.log_event("spec_suggestion", f"{plan.symbol} suggested (score {report.get('investment_score')})",
                 data={"id": sugg.id, "symbol": plan.symbol, "usd": plan.usd, "price": plan.price,
                       "score": report.get("investment_score")})
    scale = await _ask_choice(spec_suggest.describe(sugg), plan.usd,
                              timeout=config.SPEC_SUGGEST_TTL_HOURS * 3600,
                              size_options=sugg.size_options,
                              execute_label="✅ Take it", cancel_label="❌ Dismiss")
    if not scale:
        status = "expired" if scale is None else "dismissed"
        spec_suggest.mark(sugg.id, status, decided_at=int(time.time()))
        return

    usd = plan.usd if scale == 1.0 else sugg.size_options[scale]
    base = plan.symbol.split("/")[0]
    async with _spec_order_lock:
        await _take_suggestion(sugg, plan, base, usd, scale, session)


async def _take_suggestion(sugg, plan, base: str, usd: float, scale: float,
                           session: int | None = None) -> None:
    """Re-check and buy a suggestion you took (called under _spec_order_lock)."""
    session = _session_id if session is None else session
    if not _trading_in(session):   # a suggestion stays open for hours; a halt since then wins
        spec_suggest.mark(sugg.id, "refused", decided_at=int(time.time()), reason="bot stopped")
        await _say(f"⚠️ {plan.symbol} not bought — {STOPPED_REASON}.")
        return

    def recheck():
        core = _core_portfolio()
        fresh = spec_sleeve.check_open(exchange, base, usd, plan.stop_pct, plan.tp_pct,
                                       core["total_usd"], core["usdt"])
        reason = spec_suggest.drift_reason(sugg, fresh.price)
        if reason:
            raise ValueError(reason)
        return fresh
    try:
        fresh = await asyncio.to_thread(recheck)
    except ValueError as exc:
        spec_suggest.mark(sugg.id, "refused", decided_at=int(time.time()), reason=str(exc))
        await _say(f"⚠️ {plan.symbol} not bought — {exc}")
        return
    if not _trading_in(session):           # at the order, after every await
        spec_suggest.mark(sugg.id, "refused", decided_at=int(time.time()), reason="bot stopped")
        await _say(f"⚠️ {plan.symbol} not bought — {STOPPED_REASON}.")
        return

    existing = _spec_existing_qty(fresh.symbol)

    def book(r: dict) -> None:
        if r["success"]:
            spec_sleeve.record_open(fresh.symbol, r["btc_amount"], r["amount_usd"],
                                    fresh.stop_pct, fresh.tp_pct)

    result = await _dispatch(
        lambda: executor.spec_buy(exchange, fresh.symbol, fresh.usd, fresh.price,
                                  fresh.stop_pct, fresh.stop_type, existing,
                                  guard=_guard(session), tp_pct=fresh.tp_pct),
        book)
    await _check_execution_health(result, fresh.symbol)
    if not result["success"]:
        spec_suggest.mark(sugg.id, "failed", decided_at=int(time.time()), reason=result.get("error"))
        await _say(f"⚠️ Spec buy of {fresh.symbol} failed: {result.get('error')}")
        return
    spec_suggest.mark(sugg.id, "taken", decided_at=int(time.time()),
                      usd=round(result["amount_usd"], 2), scale=scale)
    db.log_event("spec_trade", f"{fresh.symbol} BUY ${result['amount_usd']:.2f} (suggested)",
                 data={"symbol": fresh.symbol, "action": "buy", "usd": result["amount_usd"],
                       "qty": result["btc_amount"], "price": result.get("fill_price"),
                       "suggestion": sugg.id, "scale": scale})
    msg = (f"🎲 Bought {result['btc_amount']:.8g} {base} for ${result['amount_usd']:.2f} "
           f"@ ${result.get('fill_price', fresh.price):,.8g}")
    msg += (f"\nStop −{fresh.stop_pct:.0%} placed, take-profit +{fresh.tp_pct:.0%}"
            if result["stop_protected"] else
            "\n⚠️ The stop was REJECTED by the exchange — /spec close " + base + " or check orders")
    await _say(msg)


async def _suggest_from_reports(reports: list[dict]) -> None:
    """Offer each researched coin that passes the filters (from /newcoins or the daily scan)."""
    if not await asyncio.to_thread(_sleeve_on):
        return
    records = await asyncio.to_thread(spec_suggest.load)
    for r in reports:
        if not spec_suggest.passes_research(r):
            continue
        reason = await asyncio.to_thread(spec_suggest.prefilter, exchange, str(r["symbol"]),
                                         r.get("price_usd"), records)
        if reason:
            logger.info("Spec suggestion: %s filtered — %s", r.get("symbol"), reason)
            continue
        _background(_offer_suggestion(r))


def _scan_for_suggestions() -> list[dict]:
    """Daily: CoinGecko candidates → code filters → Claude research (capped)."""
    records = spec_suggest.load()
    if spec_suggest.sent_today(records) >= config.SPEC_SUGGEST_MAX_PER_DAY:
        return []
    reports = []
    for c in coin_researcher.get_new_coins():
        if len(reports) >= config.SPEC_SUGGEST_MAX_RESEARCH:
            break
        reason = spec_suggest.prefilter(exchange, c["symbol"], c.get("price"), records)
        if reason:
            logger.info("Spec scan: %s filtered — %s", c["symbol"], reason)
            continue
        detail = coin_researcher.fetch_coin_detail(c["id"])
        report = coin_researcher.research_coin(detail) if detail else None
        if report:
            report["_db_id"] = coin_researcher.save_research(report)
            reports.append(report)
    return reports


async def _daily_spec_scan() -> None:
    try:
        reports = await asyncio.to_thread(_scan_for_suggestions)
        logger.info("Spec scan: %d coin(s) researched", len(reports))
        await _suggest_from_reports(reports)
    except Exception:
        logger.exception("Daily spec scan failed")


async def _maybe_daily_spec_scan() -> None:
    """Once a day, only while the sleeve has a budget (research costs money)."""
    global _last_spec_scan_date
    today = datetime.date.today().isoformat()
    if today == _last_spec_scan_date:
        return
    _last_spec_scan_date = today
    if await asyncio.to_thread(_sleeve_on):
        _background(_daily_spec_scan())


def _spec_status_text() -> str:
    state = _spec_state()
    core = _core_portfolio()
    prices = {}
    for symbol in state["positions"]:
        try:
            prices[symbol] = float(exchange.fetch_ticker(symbol)["last"])
        except Exception:
            pass
    return spec_sleeve.describe(state, risk_settings.spec_budget(core["total_usd"]), prices)


async def cmd_spec(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    """
    /spec                              — sleeve budget, room, positions
    /spec PEPE 8 [stop 30|nostop] [tp 50] — open (asks ✅ first)
    /spec close PEPE                   — sell a spec position (asks ✅ first)
    /spec reset                        — forget realised losses
    """
    if not _auth(update):
        return
    args = list(ctx.args or [])
    try:
        if not args:
            text = await asyncio.to_thread(_spec_status_text)
        elif args[0].lower() in ("suggestions", "picks"):
            text = spec_suggest.describe_record(await asyncio.to_thread(spec_suggest.load))
        elif args[0].lower() == "reset":
            old = spec_sleeve.reset_losses()
            db.log_event("spec_trade", f"realised P&L reset (was {old:+.2f})")
            text = f"↩️ Spec realised P&L reset (was {'+' if old >= 0 else '−'}${abs(old):.2f})."
        elif args[0].lower() == "close":
            if len(args) != 2:
                raise ValueError("usage: /spec close COIN")
            _background(_spec_close_flow(args[1]))
            return
        else:
            base, usd, stop, tp = spec_sleeve.parse_open(args)
            await update.effective_message.reply_text(f"🔍 Checking {base}…")
            _background(_spec_open_flow(base, usd, stop, tp))
            return
    except ValueError as exc:
        text = f"⚠️ {exc}"
    await update.effective_message.reply_text(text)


# ── /buy: a core buy of the size YOU choose ─────────────────────────────────

BUY_USAGE = ("usage: /buy COIN DOLLARS [stop PERCENT | nostop], or PERCENT% of the "
             "portfolio — e.g. /buy BTC 100, /buy BTC 50%, /buy BTC 20 stop 15")


def parse_buy(args: list[str]) -> tuple[str, float, bool, float | None, bool]:
    """(coin, amount, amount-is-a-share, stop_pct, no_stop):
    ['BTC', '100'] → ('BTC', 100.0, False, None, False)   the bot's own stop
    ['BTC', '50%', 'stop', '15'] → ('BTC', 0.5, True, 0.15, False)
    ['BTC', '20', 'nostop'] → ('BTC', 20.0, False, None, True)"""
    if len(args) < 2:
        raise ValueError(BUY_USAGE)
    base = args[0].upper().split("/")[0]
    raw = args[1].replace("$", "").replace(",", "")
    pct = raw.endswith("%")
    try:
        value = float(raw.rstrip("%"))
    except ValueError:
        raise ValueError(f"'{args[1]}' isn't a dollar amount or a percent")
    if pct:
        if not 0 < value <= 100:
            raise ValueError("a percent must be above 0 and at most 100")
        value /= 100.0
    elif value <= 0:
        raise ValueError("the amount must be above $0")

    rest = [a.lower() for a in args[2:]]
    stop_pct, no_stop = None, False
    if rest == ["nostop"]:
        no_stop = True
    elif len(rest) == 2 and rest[0] == "stop":
        try:
            stop_pct = float(rest[1].rstrip("%")) / 100.0
        except ValueError:
            raise ValueError(f"'{args[3]}' isn't a percent")
        if not 0 < stop_pct < 1:
            raise ValueError("the stop must be between 0% and 100% below the price")
    elif rest:
        raise ValueError(BUY_USAGE)
    return base, value, pct, stop_pct, no_stop


def _manual_buy_plan(base: str, amount: float, pct: bool,
                     stop_pct: float | None = None, no_stop: bool = False) -> dict:
    """Everything /buy shows and then executes, from fresh data (blocking).
    Raises ValueError when the buy mustn't happen."""
    symbol = f"{base}/USDT"
    if symbol not in universe.tradable():
        raise ValueError(f"{base} isn't one of the coins the bot trades "
                         f"({', '.join(s.split('/')[0] for s in universe.tradable())}). "
                         f"For other coins: /spec")
    snap = _asset_snapshot(symbol)
    full = _core_portfolio()
    total = full["total_usd"]
    usd = round(total * amount, 2) if pct else round(amount, 2)
    full_slot = coin_selection.blocks_new_position(symbol, _open_positions(full))
    if full_slot:
        raise ValueError(f"position limit: {full_slot}")
    max_crypto = risk_settings.get("max_crypto")
    crypto_after = (full["total_crypto_usd"] + usd) / total if total > 0 else 1.0
    if crypto_after > max_crypto:
        room = max(0.0, max_crypto * total - full["total_crypto_usd"])
        raise ValueError(f"crypto would be {crypto_after:.0%} of the portfolio "
                         f"(max {max_crypto:.0%}); at most ${room:.2f} more fits")
    held = full["holdings"].get(base, {}).get("amount", 0)
    port = {"usdt": full["usdt"], "btc": held, "total_usd": total}
    preview = executor.manual_buy(exchange, snap, port, usd, dry_run=True,
                                  stop_pct=stop_pct, no_stop=no_stop)
    if not preview["success"]:
        raise ValueError(preview["error"])
    pos = db.get_position(symbol)
    return {"symbol": symbol, "base": base, "snap": snap, "port": port, "usd": usd,
            "stop_pct": stop_pct, "no_stop": no_stop, "held": held,
            "pos_qty": float(pos.get("qty") or 0), "pos_cost": float(pos.get("cost") or 0),
            "total": total, "pct": amount if pct else None, "preview": preview,
            "held_usd": held * snap["price"], "crypto_after": crypto_after,
            "max_crypto": max_crypto}


def describe_manual_buy(plan: dict) -> str:
    """The approval prompt: what /buy will spend, and the stop it gets."""
    base, price, pv = plan["base"], plan["snap"]["price"], plan["preview"]
    share = f" ({plan['pct']:.0%} of the ${plan['total']:,.2f} portfolio)" if plan["pct"] else ""
    after = (plan["held_usd"] + plan["usd"]) / plan["total"] if plan["total"] else 0.0
    limits = config.asset_limits(plan["symbol"])
    stop = pv["stop_loss"]
    if plan["no_stop"]:
        stop_line = (f"No stop-loss on this buy — if {base} falls, nothing sells it"
                     + (f" (the stop on the {base} you already hold stays as it is)"
                        if plan["held"] > 0 else ""))
    else:
        kind = ("a stop-market: sells at the market once hit" if pv["stop_type"] == "STOP_LOSS"
                else "a stop-limit")
        whose = "your stop" if plan["stop_pct"] else "the bot's usual stop"
        stop_line = (f"Stop-loss ${stop:,.2f} ({stop / price - 1:+.1%}) — {whose}, {kind}, "
                     f"on your whole {base} position")
    # Take-profit is the bot's: each cycle, it sells the WHOLE position once it's
    # TAKE_PROFIT_PCT over its average entry (no order rests on the exchange)
    # the tracked position (cost / qty), as db.update_position books this buy
    qty_after = plan["pos_qty"] + pv["planned_qty"]
    avg_after = ((plan["pos_cost"] + plan["usd"]) / qty_after
                 if plan["pos_qty"] > 0 and qty_after > 0 else price)
    tp = avg_after * (1 + config.TAKE_PROFIT_PCT / 100)
    lines = [
        f"🛒 Manual buy — {base}" + ("  (paper trading)" if config.PAPER else ""),
        f"Spend ${plan['usd']:,.2f}{share}",
        f"≈ {pv['planned_qty']:.8g} {base} @ ${price:,.2f}",
        stop_line,
        f"Take-profit: at each analysis the bot sells your whole {base} position once it's "
        f"{config.TAKE_PROFIT_PCT:g}% over its average entry (≈ ${tp:,.2f})",
        f"After: {base} {after:.0%} of the portfolio (max {limits['max_alloc_pct']:.0%}), "
        f"crypto {plan['crypto_after']:.0%} (max {plan['max_crypto']:.0%})",
        "",
        f"Your size, not the strategy's: the ${limits['max_trade_usd']:.0f}-per-trade limit "
        f"doesn't apply. From then on the bot manages the position like its own: "
        f"a later buy by the bot replaces the stop with its usual one.",
    ]
    return "\n".join(lines)


# One /buy at a time: two approvals can't both spend the same USDT
_buy_order_lock = asyncio.Lock()


async def _buy_flow(base: str, amount: float, pct: bool,
                    stop_pct: float | None = None, no_stop: bool = False) -> None:
    session = _session_id
    if not bot_active:
        await _say(f"⚠️ Not bought — {STOPPED_REASON}.")
        return
    try:
        plan = await asyncio.to_thread(_manual_buy_plan, base, amount, pct, stop_pct, no_stop)
    except ValueError as exc:
        await _say(f"⚠️ {base} not bought — {exc}")
        return
    except Exception as exc:
        logger.exception("/buy check failed")
        await _say(f"⚠️ {base} not bought — couldn't check it: {exc}")
        return

    if not await _ask_approval(describe_manual_buy(plan), plan["usd"]):
        return
    async with _buy_order_lock:
        approved = plan
        try:   # re-check: price, balances and caps may have moved while you decided
            plan = await asyncio.to_thread(_manual_buy_plan, base, approved["usd"], False,
                                           stop_pct, no_stop)
        except ValueError as exc:
            await _say(f"⚠️ {base} not bought — {exc}")
            return
        except Exception as exc:
            await _say(f"⚠️ {base} not bought — couldn't re-check it: {exc}")
            return
        drift = plan["snap"]["price"] / approved["snap"]["price"] - 1
        if abs(drift) > config.APPROVAL_MAX_DRIFT_PCT:
            await _say(f"⚠️ {base} not bought — the price moved {drift:+.1%} while you "
                       f"decided (limit ±{config.APPROVAL_MAX_DRIFT_PCT:.0%}). /buy again "
                       f"to see the new numbers.")
            return
        if not _trading_in(session):       # checked at the order, after every await
            await _say(f"⚠️ {base} not bought — {STOPPED_REASON}.")
            return
        symbol = plan["symbol"]

        def book(r: dict) -> None:
            if r.get("success"):
                db.update_position(symbol, "buy", r["btc_amount"], r["amount_usd"])

        result = await _dispatch(
            lambda: executor.manual_buy(exchange, plan["snap"], plan["port"], plan["usd"],
                                        guard=_guard(session), stop_pct=stop_pct,
                                        no_stop=no_stop),
            book)
        await _check_execution_health(result, symbol)
        if not result["success"]:
            db.log_event("manual_trade", f"{symbol} buy failed: {result.get('error')}",
                         "warning", {"symbol": symbol, "usd": plan["usd"]})
            await _say(f"⚠️ {base} buy failed: {result.get('error')}")
            return
        await _warn_if_unprotected(result, symbol)
    db.log_event("manual_trade", f"{symbol} BUY ${result['amount_usd']:.2f}",
                 data={"symbol": symbol, "action": "buy", "usd": result["amount_usd"],
                       "qty": result["btc_amount"], "price": result.get("fill_price"),
                       "stop_loss": result.get("stop_loss")})
    msg = (f"🛒 Bought {result['btc_amount']:.8g} {base} for ${result['amount_usd']:,.2f} "
           f"@ ${result.get('fill_price', plan['snap']['price']):,.2f}")
    if no_stop:
        msg += "\nNo stop-loss placed (nostop)."
    elif result.get("stop_protected"):
        msg += f"\nStop-loss ${result['stop_loss']:,.2f} placed on the whole position"
    else:
        msg += "\n⚠️ The stop-loss was NOT confirmed on the exchange — see the warning above."
    await _say(msg)


# ── Fear sleeve (/fear, fear_sleeve.py) ────────────────────────────────────

# One fear order at a time: the rule's buy and /fear sell can't overlap
_fear_order_lock = asyncio.Lock()
_fear_asking = False        # live: a buy is waiting for your ✅ — don't ask again


def _utc_today() -> str:
    return datetime.datetime.now(datetime.timezone.utc).date().isoformat()


def _fear_plan(fear_greed, today: str, snap: dict | None = None) -> dict:
    """Today's fear buy as the rule sees it now (fear_sleeve.plan_buy), with
    what it was decided on."""
    symbol = config.FEAR_SYMBOL
    full = _core_portfolio()
    state = _fear_state()
    budget = risk_settings.fear_budget(full["total_usd"])
    plan = {"usd": 0.0, "why": "the fear sleeve is off (no budget)", "tell": False,
            "state": state, "budget": budget, "price": None}
    if budget <= 0:
        return plan
    price = (snap["price"] if snap and snap.get("symbol", config.SYMBOL) == symbol
             else float(exchange.fetch_ticker(symbol)["last"]))
    usd, why, tell = fear_sleeve.plan_buy(
        state, budget, risk_settings.get("fear_daily"), fear_greed, today,
        full["usdt"], executor._min_notional(exchange, symbol))
    plan.update(usd=usd, why=why, tell=tell, price=price)
    return plan


async def _fear_check(snap: dict) -> None:
    """
    The fear sleeve's rule, once per analysis: buy fear_daily of FEAR_SYMBOL
    when the Fear & Greed index is under FEAR_BUY_BELOW and it hasn't bought
    today (UTC). Paper trading buys without asking; live trading asks ✅ in
    the background (the analysis doesn't wait), and a no skips the day.
    """
    global _fear_asking
    if _fear_asking:
        return
    session = _session_id
    today = _utc_today()
    fg, label = snap.get("fear_greed"), snap.get("fear_greed_lbl") or ""
    plan = await asyncio.to_thread(_fear_plan, fg, today, snap)
    if not plan["usd"]:
        logger.info("Fear sleeve: no buy — %s", plan["why"])
        if plan["tell"] and plan["state"].get("last_note_day") != today:
            await asyncio.to_thread(fear_sleeve.mark_day, "last_note_day", today)
            await _say(f"😨 Fear sleeve: no buy today — {plan['why']}.")
        return
    if config.LIVE:
        _fear_asking = True
        _background(_fear_ask_then_buy(plan, fg, label, today, session))
        return
    await _fear_buy(plan, fg, label, today, session)


async def _fear_ask_then_buy(plan: dict, fg, label: str, today: str, session) -> None:
    global _fear_asking
    base = config.FEAR_SYMBOL.split("/")[0]
    try:
        text = (f"😨 FEAR SLEEVE BUY — CONFIRM\n\nBuy ${plan['usd']:.2f} of {base} "
                f"@ ~${plan['price']:,.2f}\nFear & Greed {fg} ({label}): under "
                f"{config.FEAR_BUY_BELOW}\nNo stop, no take-profit — the sleeve holds "
                f"until you /fear sell\n\n⏰ Expires in 1 hour")
        if not await _ask_approval(text, plan["usd"], timeout=3600):
            await asyncio.to_thread(fear_sleeve.mark_day, "last_buy_day", today)
            return
        fresh = await asyncio.to_thread(_fear_plan, fg, today)   # the ✅ can be an hour old
        if not fresh["usd"]:
            await _say(f"😨 Fear sleeve: not bought — {fresh['why']}.")
            return
        drift = fresh["price"] / plan["price"] - 1
        if abs(drift) > config.APPROVAL_MAX_DRIFT_PCT:
            await asyncio.to_thread(fear_sleeve.mark_day, "last_buy_day", today)
            await _say(f"😨 Fear sleeve: not bought — {base} moved {drift:+.1%} since the "
                       f"prompt (limit ±{config.APPROVAL_MAX_DRIFT_PCT:.0%}).")
            return
        fresh["usd"] = min(fresh["usd"], plan["usd"])     # never more than you approved
        await _fear_buy(fresh, fg, label, today, session)
    finally:
        _fear_asking = False


async def _fear_buy(plan: dict, fg, label: str, today: str, session) -> None:
    symbol = config.FEAR_SYMBOL
    base = symbol.split("/")[0]
    async with _fear_order_lock:
        if not _trading_in(session):
            logger.info("Fear buy of %s not placed — the bot was stopped", base)
            return

        def book(r: dict) -> None:
            if r["success"]:
                fear_sleeve.record_buy(r["btc_amount"], r["amount_usd"], day=today)

        result = await _dispatch(
            lambda: executor.fear_buy(exchange, symbol, plan["usd"], plan["price"],
                                      guard=_guard(session)),
            book)
        if not result["success"] and result.get("submitted"):
            # sent and refused (or its outcome unknown): not again today
            await asyncio.to_thread(fear_sleeve.mark_day, "last_buy_day", today)
    await _check_execution_health(result, symbol)
    if not result["success"]:
        if result.get("submitted") or plan["state"].get("last_note_day") != today:
            await asyncio.to_thread(fear_sleeve.mark_day, "last_note_day", today)
            await _say(f"⚠️ Fear sleeve: {base} buy failed — {result.get('error')}")
        return
    db.log_event("fear_trade", f"{symbol} BUY ${result['amount_usd']:.2f} (F&G {fg})",
                 data={"symbol": symbol, "action": "buy", "usd": result["amount_usd"],
                       "qty": result["btc_amount"], "price": result.get("fill_price"),
                       "fear_greed": fg})
    msg = (f"😨 Fear buy: {result['btc_amount']:.8g} {base} for ${result['amount_usd']:.2f} "
           f"@ ${result.get('fill_price') or plan['price']:,.2f} — Fear & Greed {fg} ({label})")
    pos = fear_sleeve.position(await asyncio.to_thread(_fear_state))
    if pos and pos["qty"] > 0:
        value = pos["qty"] * (result.get("fill_price") or plan["price"])
        msg += (f"\nSleeve: {pos['qty']:.8g} {base}, cost ${pos['cost']:.2f} of "
                f"${plan['budget']:.2f}, worth ${value:.2f} ({value / pos['cost'] - 1:+.1%})")
    msg += "\nNo stop, no take-profit. /fear for status, /fear sell to sell."
    await _say(msg)


def _fear_status_text() -> str:
    fg = md.get_fear_greed()
    full = _core_portfolio()
    try:
        price = float(exchange.fetch_ticker(config.FEAR_SYMBOL)["last"])
    except Exception:
        price = None
    return fear_sleeve.describe(_fear_state(), risk_settings.fear_budget(full["total_usd"]),
                                risk_settings.fear_budget_label(),
                                risk_settings.get("fear_daily"), fg.get("value"),
                                fg.get("label", ""), price)


async def _fear_sell_flow() -> None:
    """/fear sell: everything the sleeve holds, after your ✅ — re-checked
    then (the sleeve unchanged, the price within APPROVAL_MAX_DRIFT_PCT),
    and never more than is free to sell."""
    symbol = config.FEAR_SYMBOL
    base = symbol.split("/")[0]
    pos = fear_sleeve.position(await asyncio.to_thread(_fear_state))
    if not pos or pos["qty"] <= 0:
        await _say("😨 The fear sleeve holds nothing to sell.")
        return
    try:
        price = float((await asyncio.to_thread(exchange.fetch_ticker, symbol))["last"])
    except Exception as exc:
        await _say(f"⚠️ Couldn't price {base}: {exc}")
        return
    value = pos["qty"] * price
    pnl = value - pos["cost"]
    text = (f"😨 SELL THE FEAR SLEEVE — CONFIRM\n\nSell {pos['qty']:.8g} {base} "
            f"(~${value:.2f}) @ ~${price:,.2f}\nCost ${pos['cost']:.2f} → P&L "
            f"{'+' if pnl >= 0 else '−'}${abs(pnl):.2f} ({value / pos['cost'] - 1:+.1%})\n\n"
            f"⏰ Expires in 5 minutes")
    if not await _ask_approval(text, value):
        return
    async with _fear_order_lock:
        now = fear_sleeve.position(await asyncio.to_thread(_fear_state))
        if not now or (now["qty"], now["cost"]) != (pos["qty"], pos["cost"]):
            await _say("⚠️ Not sold — the fear sleeve changed while you decided. "
                       "Send /fear sell again.")
            return
        try:
            fresh = float((await asyncio.to_thread(exchange.fetch_ticker, symbol))["last"])
            _, free = md.held(await asyncio.to_thread(exchange.fetch_balance), base)
        except Exception as exc:
            await _say(f"⚠️ Not sold — couldn't re-check price and balance: {exc}")
            return
        drift = fresh / price - 1
        if abs(drift) > config.APPROVAL_MAX_DRIFT_PCT:
            await _say(f"⚠️ Not sold — {base} moved {drift:+.1%} since the prompt "
                       f"(limit ±{config.APPROVAL_MAX_DRIFT_PCT:.0%}). Send /fear sell again.")
            return
        qty = min(now["qty"], free)       # the core's stop locks its own coins, not these
        booked = {"pnl": 0.0}

        def book(r: dict) -> None:        # only what filled leaves the ledger
            if r["success"]:
                booked["pnl"] = fear_sleeve.record_sell(r["btc_amount"], r["amount_usd"])

        # no guard: selling reduces risk, and works while the bot is stopped
        result = await _dispatch(lambda: executor.fear_sell(exchange, symbol, qty, fresh), book)
    await _check_execution_health(result, symbol)
    if not result["success"]:
        await _say(f"⚠️ Fear sleeve sell failed: {result.get('error')}")
        return
    pnl = booked["pnl"]
    db.log_event("fear_trade", f"{symbol} SELL ${result['amount_usd']:.2f} (by you)",
                 data={"symbol": symbol, "action": "sell", "usd": result["amount_usd"],
                       "qty": result["btc_amount"], "pnl": round(pnl, 2)})
    msg = (f"😨 Sold {result['btc_amount']:.8g} {base} for ${result['amount_usd']:.2f} — "
           f"P&L {'+' if pnl >= 0 else '−'}${abs(pnl):.2f}")
    if result.get("partial"):
        msg += (f"\n⚠️ Only part filled: {now['qty'] - result['btc_amount']:.8g} {base} "
                f"still held, still in the sleeve")
    await _say(msg)


async def cmd_fear(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    """/fear — the fear sleeve's status; /fear sell — sell it all (asks ✅)."""
    if not _auth(update):
        return
    args = [a.lower() for a in (ctx.args or [])]
    if args == ["sell"]:
        _background(_fear_sell_flow())
        return
    if args:
        await update.effective_message.reply_text(
            "usage: /fear (status) or /fear sell. Settings: /risk fear_budget $60 "
            "(or 30%), /risk fear_daily $5")
        return
    try:
        text = await asyncio.to_thread(_fear_status_text)
    except Exception as exc:
        text = f"⚠️ Couldn't read the fear sleeve: {exc}"
    await update.effective_message.reply_text(text)


async def cmd_buy(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    """/buy BTC 100 — buy $100 of BTC; /buy BTC 50% — half the portfolio;
    add stop 15 (your stop, 15% under) or nostop. Asks ✅ first."""
    if not _auth(update):
        return
    try:
        base, amount, pct, stop_pct, no_stop = parse_buy(list(ctx.args or []))
    except ValueError as exc:
        await update.effective_message.reply_text(f"⚠️ {exc}")
        return
    await update.effective_message.reply_text(f"🔍 Checking {base}…")
    _background(_buy_flow(base, amount, pct, stop_pct, no_stop))


async def cmd_universe(update: Update, _ctx: ContextTypes.DEFAULT_TYPE):
    """/universe — which coins the bot may trade on its own, and why any were dropped."""
    if not _auth(update):
        return
    text = universe.describe() + "\n\n" + coin_selection.describe(_selection)
    await update.effective_message.reply_text(text)


async def cmd_risk(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    """
    /risk                       — show every setting, its range and default
    /risk max_trade 12          — change a global setting
    /risk ETH max_alloc 20      — change a per-coin setting
    /risk reset [setting]       — back to the configured default(s)
    """
    if not _auth(update):
        return
    args = list(ctx.args or [])
    # the coins traded now, plus any coin you've set a limit for
    coins = list(dict.fromkeys([s.split("/")[0] for s in _cycle_symbols()]
                               + risk_settings.coins_with_overrides()))
    try:
        if not args:
            text = risk_settings.describe(coins)
        elif args[0].lower() == "reset":
            label = risk_settings.reset(args[1:] or None)
            text = f"↩️ Reset {label} to default."
            db.log_event("risk_setting", f"reset {label}", data={"reset": args[1:] or "all"})
        else:
            label, old, new = risk_settings.set_value(args[:-1], args[-1])
            text = f"✅ {label}: {old} → {new}"
            db.log_event("risk_setting", f"{label}: {old} → {new}",
                         data={"setting": label, "old": old, "new": new})
            logger.info("Risk setting changed by user: %s %s → %s", label, old, new)
    except ValueError as exc:
        text = f"⚠️ {exc}"
    # plain text: the table has $, %, () and . that MarkdownV2 would reject
    await update.effective_message.reply_text(text)


async def cmd_help(update: Update, _ctx: ContextTypes.DEFAULT_TYPE):
    if not _auth(update):
        return
    await update.effective_message.reply_text(
        "📈 *Trading*\n"
        "/start    — start the trading loop\n"
        "/stop     — pause the bot\n"
        "/status   — portfolio & market snapshot\n"
        "/risk     — view or change your risk limits\n"
        "/buy BTC 100 — buy $100 of a coin the bot trades (or /buy BTC 50%); "
        "add stop 15 for your own stop 15% under, or nostop\n"
        "/universe — coins the bot may trade, and which it analysed last cycle\n"
        "/spec     — speculative sleeve: your own risky trades, own budget\n"
        "/fear     — fear sleeve: buys BTC once a day in extreme fear, by rule\n"
        "/orders   — interrupted orders that keep trading off\n"
        "/analyze  — run an immediate analysis\n"
        "/history  — last 5 trades with outcomes\n"
        "/lessons  — lessons Claude has self-learned\n"
        "/review   — run weekly deep review now\n"
        "/performance — analytics (or /performance 7)\n\n"
        "🔍 *Coin Research*\n"
        "/newcoins          — scan & score new/trending coins\n"
        "/research <symbol> — deep-dive any specific coin\n"
        "/watchlist         — view saved investment watchlist\n\n"
        "📊 *Advisory Tools*\n"
        "/screen            — scan top 50 coins by momentum\n"
        "/report            — generate weekly market report\n"
        "/report 30         — generate 30-day report\n"
        "/thesis <symbol>   — full investment thesis\n"
        "/thesis SOL 5000   — thesis for $5K portfolio\n\n"
        "/help     — this message",
        parse_mode="Markdown",
    )


async def cmd_orders(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    """/orders — the order journal's unsettled entries (each keeps trading
    off). /orders drop CID — forget one you've settled by hand (stopped only)."""
    if not _auth(update):
        return
    args = list(ctx.args or [])
    if args[:1] == ["drop"]:
        if len(args) != 2:
            await _say("Usage: /orders drop <order id>")
            return
        if bot_active:
            await _say("Send /stop first.")
            return
        if await asyncio.to_thread(executor.JOURNAL.drop, args[1]):
            db.log_event("order_dropped", f"journal entry {args[1]} dropped by you", "warning",
                         {"client_order_id": args[1]})
            await _say(f"Dropped {args[1]}. Nothing was recorded for it: if it filled, the "
                       f"bot's records are missing that fill. /start when ready.")
        else:
            await _say(f"No unsettled order {args[1]}.")
        return
    try:
        entries = await asyncio.to_thread(executor.JOURNAL.all)
    except Exception as exc:
        await _say(f"⚠️ Couldn't read the order journal: {exc}")
        return
    if not entries:
        await _say("No interrupted orders.")
        return
    lines = [f"• {cid}: {e.get('side')} {e.get('symbol')} "
             f"({time.strftime('%Y-%m-%d %H:%M', time.localtime(e.get('ts', 0)))})"
             + (" — recorded, stop-loss still owed" if e.get("booked") else "")
             + (" — from the previous version" if e.get("book") == "legacy" else "")
             for cid, e in entries.items()]
    await _say("Interrupted orders — /start looks each up and records it:\n" + "\n".join(lines)
               + f"\n\nIf one can't be settled, check it on {config.EXCHANGE_NAME} by its id; "
                 "once its fill is in the records by hand (or it never filled), "
                 "/orders drop <id>.")


# ── Entry point ────────────────────────────────────────────────────────────

def _open_account():
    """(exchange, None), or (None, why not) when this database belongs to
    another account than the one .env selects. The check runs before the
    paper account is opened: opening one writes it to the database, and a
    fresh database would then look as if it had trading history."""
    exchange = None if config.PAPER else md.get_exchange()   # paper: no identity to read
    try:
        refused = account.check(exchange)   # one database, one trading account
    except Exception as exc:
        refused = f"couldn't check which account this database belongs to ({exc})"
    if refused:
        return None, refused
    return exchange or md.get_exchange(), None


def main():
    global exchange, tg_app

    missing = [
        k for k in (
            "ANTHROPIC_API_KEY", "BINANCE_API_KEY", "BINANCE_SECRET",
            "TELEGRAM_TOKEN", "TELEGRAM_CHAT_ID",
        )
        if not getattr(config, k, None)
        and not (config.PAPER and k.startswith("BINANCE_"))   # paper uses no keys
    ]
    if missing:
        logger.error("Missing env vars: %s", missing)
        sys.exit(1)

    db.init()
    try:
        exchange, refused = _open_account()
    except RuntimeError as exc:         # e.g. TESTNET=true on Binance.US
        logger.error("%s", exc)
        sys.exit(1)
    if refused:
        logger.error("Not starting: %s", refused)
        sys.exit(1)
    risk_settings.load()   # /risk overrides survive restarts
    executor.reserved_qty = _fear_reserved   # the core's stops never cover these
    # Every order is journaled in the database before its first side effect;
    # interrupted ones are settled before trading starts (_settle_orders).
    executor.JOURNAL = order_journal.DbJournal()

    logger.info(
        "Exchange: %s %s | Symbol: %s | Interval: %dh",
        config.EXCHANGE_NAME, config.MODE.upper(),
        config.SYMBOL, config.ANALYSIS_INTERVAL_HOURS,
    )
    if not config.TESTNET:
        logger.warning("LIVE MODE — every buy/sell will require Telegram confirmation")
    if not config.BINANCE_COM_DATA:
        logger.info("%s: no futures data (funding, open interest, liquidations) "
                    "or binance.com whale/flow reads — shown as N/A", config.EXCHANGE_NAME)
    if config.GRID_REQUESTED and not config.GRID_ENABLED:
        logger.warning("GRID_ENABLED ignored: grid orders skip approval, so they run on "
                       "testnet only")

    tg_app = Application.builder().token(config.TELEGRAM_TOKEN).post_init(_post_init).build()
    tg_app.add_handler(CommandHandler("start",   cmd_start))
    tg_app.add_handler(CommandHandler("stop",    cmd_stop))
    tg_app.add_handler(CommandHandler("status",  cmd_status))
    tg_app.add_handler(CommandHandler("analyze", cmd_analyze))
    tg_app.add_handler(CommandHandler("history", cmd_history))
    tg_app.add_handler(CommandHandler("lessons",   cmd_lessons))
    tg_app.add_handler(CommandHandler("review",    cmd_review))
    tg_app.add_handler(CommandHandler("performance", cmd_performance))
    # Coin research commands
    tg_app.add_handler(CommandHandler("newcoins",  cmd_newcoins))
    tg_app.add_handler(CommandHandler("research",  cmd_research))
    tg_app.add_handler(CommandHandler("watchlist", cmd_watchlist))
    # Advisory tools
    tg_app.add_handler(CommandHandler("screen",    cmd_screen))
    tg_app.add_handler(CommandHandler("report",    cmd_report))
    tg_app.add_handler(CommandHandler("thesis",    cmd_thesis))
    tg_app.add_handler(CommandHandler("risk",      cmd_risk))
    tg_app.add_handler(CommandHandler("universe",  cmd_universe))
    tg_app.add_handler(CommandHandler("spec",      cmd_spec))
    tg_app.add_handler(CommandHandler("fear",      cmd_fear))
    tg_app.add_handler(CommandHandler("orders",    cmd_orders))
    tg_app.add_handler(CommandHandler("buy",       cmd_buy))
    tg_app.add_handler(CommandHandler("help",      cmd_help))
    tg_app.add_handler(CallbackQueryHandler(handle_callback))

    logger.info("Telegram bot ready — trading loop auto-starts on boot "
                "(BOT_AUTO_START=false to require manual /start)")
    tg_app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
