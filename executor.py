"""
Trade executor with integrated risk management.

Flow:
  1. Receives Claude's decision (action + confidence)
  2. Risk manager calculates optimal size (Kelly + ATR + confidence)
  3. Executor validates safety checks (allocation cap, minimum balance)
  4. Places market order + OCO stop-loss/take-profit on Binance
  5. Returns detailed result with risk metadata

Code is the last line of defence — never blindly trust Claude's output.
"""
import logging
import math
import time
import uuid

import ccxt
import config
import ml_signal
import risk_manager
import risk_settings

logger = logging.getLogger(__name__)

# Every order the bot places carries a client order id starting with this
# tag, and only a tagged order counts as the bot's: it never cancels one you
# placed by hand. An untagged order — yours, another tool's, or a stop the bot
# placed before tagging existed — is always left alone (an audit showed the
# old "untagged and older than tagging" rule also caught manual orders).
ORDER_TAG = "cbot"


def _client_id(kind: str) -> str:
    """Binance newClientOrderId (≤ 36 chars, [A-Za-z0-9_-])."""
    return f"{ORDER_TAG}-{kind}-{uuid.uuid4().hex[:20]}"


# ── Order journal and outcomes ───────────────────────────────────────────────
# A market order's fill must reach the bot's records exactly once, whatever
# happens in between: a timeout that comes back after the exchange executed
# the order, a crash, a database error, /stop cancelling the cycle.
#
#   1. Before the FIRST side effect — for a sell that's cancelling the
#      protective stop — the operation is written to JOURNAL under its client
#      id, with the stops it will cancel. If that write fails, nothing is done.
#   2. The order is sent with that id. Anything short of a definite rejection
#      is settled by looking the order up until it reaches a final status;
#      if it can't be, the caller gets OrderOutcomeUnknown and the entry stays.
#   3. A fill is returned with result["journal_id"]: main applies it to the
#      ledger and deletes the entry in ONE database transaction. An order that
#      didn't fill deletes its entry here, once its stops are back.
#
# An entry still in the journal is therefore an order whose fill was never
# recorded (or whose position may have lost its stop): recovery looks it up,
# restores protection, books it and only then deletes it. Trading doesn't
# start while any entry is unsettled.

class OrderOutcomeUnknown(Exception):
    """The exchange may or may not have executed this order."""

    def __init__(self, cid: str, symbol: str, side: str, cause):
        self.cid, self.symbol, self.side = cid, symbol, side
        super().__init__(f"{side} {symbol} order {cid}: outcome unknown ({cause})")


class Halted(Exception):
    """The bot stopped before the order was sent: nothing was placed."""


class JournalError(Exception):
    """The operation couldn't be journaled, so it wasn't started."""


NOT_SENT = (Halted, JournalError)       # nothing reached the exchange


# Definite rejections: the exchange refused the order, nothing was placed.
_REJECTED = (ccxt.InsufficientFunds, ccxt.InvalidOrder, ccxt.BadSymbol, ccxt.BadRequest,
             ccxt.AuthenticationError, ccxt.PermissionDenied, ccxt.NotSupported,
             ccxt.ArgumentsRequired, ccxt.AccountSuspended, Halted)

# ccxt's unified statuses: Binance FILLED → closed, CANCELED → canceled,
# EXPIRED / EXPIRED_IN_MATCH → expired, REJECTED → rejected. NEW and
# PARTIALLY_FILLED are "open": the fill can still grow.
TERMINAL = frozenset({"closed", "canceled", "cancelled", "expired", "rejected"})


class MemoryJournal:
    """The journal's interface. main swaps in order_journal.DbJournal (one
    bot_state row per entry); this in-memory one serves tests and tools."""

    def __init__(self):
        self._entries: dict[str, dict] = {}

    def put(self, cid: str, entry: dict) -> None:
        self._entries[cid] = dict(entry)

    def get(self, cid: str) -> dict | None:
        e = self._entries.get(cid)
        return dict(e) if e is not None else None

    def drop(self, cid: str) -> bool:
        """Delete the entry; True if it was there (the caller now owns it)."""
        return self._entries.pop(cid, None) is not None

    def all(self) -> dict[str, dict]:
        return {k: dict(v) for k, v in self._entries.items()}


JOURNAL = MemoryJournal()
LOOKUP_TRIES = 3
_sleep = time.sleep


def _check(guard) -> None:
    """guard: the caller's "may this order still go out?" — checked in this
    worker thread right before the exchange is touched, so a /stop that
    lands after the caller's last check still stops the order."""
    if guard is not None and not guard():
        raise Halted("the bot was stopped before the order was sent")


def _begin(symbol: str, side: str, guard, **fields) -> str:
    """Journal an operation before its first side effect; return its client
    id. Raises (and does nothing) if stopped or if the entry can't be saved."""
    _check(guard)
    cid = _client_id(side)
    try:
        JOURNAL.put(cid, {"symbol": symbol, "side": side, "ts": int(time.time()), **fields})
    except Exception as exc:
        raise JournalError(f"couldn't journal the {side} {symbol} order, so it wasn't "
                           f"sent: {exc}") from exc
    return cid


def _end(cid: str) -> None:
    """The operation left nothing to book or protect: close its entry."""
    try:
        JOURNAL.drop(cid)
    except Exception as exc:        # recovery finds it not filled and closes it then
        logger.warning("Couldn't close journal entry %s: %s", cid, exc)


def lookup_order(exchange, symbol: str, cid: str) -> dict | None:
    """The order with client id `cid`; None only if EVERY try says there's
    no such order (it may take a moment to show). Raises if it can't tell."""
    error = None
    for attempt in range(LOOKUP_TRIES):
        if attempt:
            _sleep(1.5 * attempt)
        try:
            return exchange.fetch_order(None, symbol, {"origClientOrderId": cid})
        except ccxt.OrderNotFound:
            continue
        except Exception as exc:
            error = exc
    if error is not None:
        raise error
    return None


def is_final(order) -> bool:
    return (isinstance(order, dict) and order.get("status") in TERMINAL
            and order.get("filled") is not None)


def _submit(exchange, symbol: str, side: str, cid: str, place, guard=None) -> dict:
    """Send the journaled order `cid` through `place(params)` and return it
    in a final status, with its fill. Raises the exchange's error (or Halted)
    if it definitely wasn't placed, OrderOutcomeUnknown if that can't be
    told. The journal entry is left to the caller either way."""
    _check(guard)                       # the last moment before the wire
    try:
        order = place({"newClientOrderId": cid})
    except _REJECTED:
        raise
    except Exception as exc:
        logger.warning("%s %s order %s: %s — looking it up", side, symbol, cid, exc)
        try:
            order = lookup_order(exchange, symbol, cid)
        except Exception as look_exc:
            raise OrderOutcomeUnknown(cid, symbol, side, exc) from look_exc
        if order is None:               # never reached the book
            raise
    for attempt in range(LOOKUP_TRIES):
        if is_final(order):
            return order
        if attempt:
            _sleep(1.5 * attempt)
        try:
            order = lookup_order(exchange, symbol, cid) or order
        except Exception as exc:
            logger.warning("Order %s lookup failed: %s", cid, exc)
    if is_final(order):
        return order
    status = order.get("status") if isinstance(order, dict) else None
    raise OrderOutcomeUnknown(cid, symbol, side,
                              f"still {status}" if status else "no final status reported")


def fill_amounts(exchange, order: dict, symbol: str, side: str | None = None) -> tuple[float, float]:
    """(coins, USDT) an order moved, as the ledger records them: a buy's
    coins net of a fee taken in the coin. A looked-up order carries no fees,
    so they're read from the order's trades (best effort)."""
    filled = float(order.get("filled") or 0)
    if filled <= 0:
        return 0.0, 0.0
    cost = float(order.get("cost") or filled * float(order.get("average") or 0))
    if (side or order.get("side")) == "sell":
        return filled, cost
    fee = _base_fee(order, symbol)
    if not fee and not (order.get("fees") or order.get("fee")) and order.get("id"):
        try:
            trades = exchange.fetch_my_trades(symbol, params={"orderId": order["id"]})
            fee = sum(_base_fee(t, symbol) for t in trades if str(t.get("order")) == str(order["id"]))
        except Exception as exc:
            logger.debug("Fee lookup for order %s failed: %s", order.get("id"), exc)
    return max(filled - fee, 0.0), cost


def _protect_list(orders: list[dict]) -> list[dict]:
    """What _restore_orders needs to put cancelled stops back (JSON-safe)."""
    out = []
    for o in orders:
        info = o.get("info") or {}
        out.append({"id": o.get("id"), "side": o.get("side"),
                    "type": info.get("type") or str(o.get("type") or "").upper(),
                    "amount": o.get("amount"), "remaining": o.get("remaining"),
                    "stopPrice": o.get("stopPrice") or o.get("triggerPrice")
                    or info.get("stopPrice"),
                    "price": o.get("price")})
    return out


# ── Protection ───────────────────────────────────────────────────────────────
# What a position should be covered by is a "cover": the quantity, the stop
# trigger and the order type the bot meant to place. Each operation journals
# its cover right after the fill, before placing the stop; if the stop isn't
# then in place, the fill is still booked but the entry stays as a protection
# task (main._dispatch). Recovery clears it only once protection_gap() finds
# the cover on the exchange.

STOP_TYPES = frozenset({"STOP_LOSS", "STOP_LOSS_LIMIT"})
STOP_MATCH_TOL = 0.01       # a stop may sit this far under the intended trigger


class StopUncertain(Exception):
    """A stop's cancellation got no answer and its state couldn't be read."""

    def __init__(self, msg: str, cancelled: list[dict]):
        super().__init__(msg)
        self.cancelled = cancelled          # the ones confirmed cancelled before it


def _order_type(o: dict) -> str:
    return str((o.get("info") or {}).get("type") or o.get("type") or "").upper()


def _trigger(o: dict) -> float:
    return float(o.get("stopPrice") or o.get("triggerPrice")
                 or (o.get("info") or {}).get("stopPrice") or 0)


def make_cover(qty: float, stop_price, stop_type: str | None = None,
               limit_gap: float | None = None, whole: bool = False) -> dict | None:
    """A cover, or None when there's nothing to protect or no stop was asked
    for. whole=True: it covers the whole position (a later one replaces it)."""
    if not stop_price or qty <= 0:
        return None
    return {"qty": float(qty), "stop_price": float(stop_price),
            "stop_type": stop_type or "STOP_LOSS_LIMIT",
            "limit_gap": float(0.001 if limit_gap is None else limit_gap), "whole": whole}


def cover_from_orders(orders: list[dict], qty: float | None = None) -> dict | None:
    """The cover a set of the bot's stops gave (all of it, or `qty`): their
    total at the lowest trigger among them."""
    stops = [o for o in orders if _order_type(o) in STOP_TYPES and _trigger(o) > 0]
    if not stops:
        return None
    total = sum(float(o.get("remaining") or o.get("amount") or 0) for o in stops)
    low = min(stops, key=_trigger)
    gap = None
    if _order_type(low) == "STOP_LOSS_LIMIT" and low.get("price"):
        gap = max(0.0, 1 - float(low["price"]) / _trigger(low))
    return make_cover(total if qty is None else min(qty, total), _trigger(low),
                      _order_type(low), gap)


def protection_gap(exchange, symbol: str, cover: dict | None) -> str | None:
    """None if `cover` is in place on the exchange, else what's missing.

    In place means: the bot's own sell orders of a stop type, each with a
    working trigger — under the market, and not more than STOP_MATCH_TOL
    under the intended one — together covering the intended quantity, or
    all that's held if that's less. Any tagged order no longer passes."""
    if not cover:
        return None
    base = symbol.split("/")[0]
    held = _held_total(exchange, base)
    if held is None:
        raise RuntimeError(f"couldn't read the {base} balance")
    need = _amount_to_precision(exchange, symbol, min(float(cover["qty"]), held))
    price = float(exchange.fetch_ticker(symbol)["last"])
    if need <= 0 or need * price < _min_notional(exchange, symbol):
        return None                     # nothing (sellable) left to protect
    if cover["stop_price"] >= price:
        return (f"the price (${price:,.8g}) is already under the stop it needs "
                f"(${cover['stop_price']:,.8g})")
    floor = cover["stop_price"] * (1 - STOP_MATCH_TOL)
    covered = sum(float(o.get("remaining") or o.get("amount") or 0)
                  for o in exchange.fetch_open_orders(symbol)
                  if is_bot_order(o) and o.get("side") == "sell"
                  and _order_type(o) in STOP_TYPES and floor <= _trigger(o) < price)
    if covered >= need * (1 - 1e-6):
        return None
    return (f"its stop-loss covers {covered:.8g} of {need:.8g} {base} "
            f"(at ${cover['stop_price']:,.8g} or tighter)")


def protect(exchange, symbol: str, cover: dict | None) -> str | None:
    """Put `cover` in place unless it already is. None once verified on the
    exchange, else what's still missing."""
    gap = protection_gap(exchange, symbol, cover)
    if gap is None or "already under" in gap:
        return gap
    held = _held_total(exchange, symbol.split("/")[0]) or 0.0
    qty = _amount_to_precision(exchange, symbol, min(float(cover["qty"]), held))
    _place_exit_orders(exchange, symbol, qty, cover["stop_price"],
                       stop_type=cover["stop_type"], limit_gap=cover["limit_gap"])
    return protection_gap(exchange, symbol, cover)


def recovery_cover(entry: dict, filled: float, avg_price: float | None) -> dict | None:
    """What an interrupted operation's position should be covered by: the
    cover it journaled after its fill, else the one it was about to create —
    for a buy, the position it added to plus the fill (never the whole
    balance, which may hold coins that aren't this position's); for a sell,
    what its released stop covered, less what was sold."""
    if entry.get("cover"):
        return entry["cover"]
    if entry["side"] == "buy":
        if filled <= 0:
            return None                 # a buy that didn't fill changed nothing
        stop = entry.get("stop_price")
        if not stop and entry.get("stop_pct") is not None and avg_price:
            stop = avg_price * (1 - float(entry["stop_pct"]))
        return make_cover(float(entry.get("existing") or 0) + filled, stop,
                          entry.get("stop_type"), entry.get("limit_gap"), whole=True)
    base = cover_from_orders(entry.get("protect") or [])
    if not base:
        return None
    return make_cover(base["qty"] - filled, base["stop_price"], base["stop_type"],
                      base["limit_gap"])


def _note_cover(cid: str, result: dict, cover: dict | None) -> None:
    """Journal the cover an operation is about to put in place (right after
    its fill, before the stop), so a crash in between leaves recovery the
    exact quantity and trigger. Best effort: recovery can work it out."""
    result["cover"] = cover
    try:
        entry = JOURNAL.get(cid)
        if entry is not None:
            JOURNAL.put(cid, {**entry, "cover": cover})
    except Exception as exc:
        logger.warning("Couldn't journal the stop for order %s: %s", cid, exc)


def _held_total(exchange, base: str) -> float | None:
    try:
        return float((exchange.fetch_balance().get(base) or {}).get("total") or 0)
    except Exception:
        return None


def is_bot_order(order: dict) -> bool:
    """Positive evidence only: the bot's client-id tag."""
    cid = str(order.get("clientOrderId")
              or (order.get("info") or {}).get("clientOrderId") or "")
    return cid.startswith(ORDER_TAG + "-")


def _filled_qty(order: dict) -> float:
    """What an order actually filled. _submit guarantees `filled` is known —
    a missing one is never taken as a full fill (re-audit 2026-12-14), and a
    reported 0 stays 0 (the old `filled or qty` made it a full one)."""
    filled = order.get("filled") if isinstance(order, dict) else None
    if filled is None:
        raise RuntimeError("order reported no fill amount")
    return float(filled)


def _market_buy(exchange: ccxt.binance, symbol: str, usd: float, price: float,
                guard=None, **journal) -> tuple:
    """
    Market-buy by QUOTE amount (Binance quoteOrderQty): spend at most `usd`
    whatever the price does between the decision and the fill. Buying a base
    quantity worked out from an earlier price could spend more than approved.
    Journaled first (`journal`: what recovery needs to book it and give it
    its stop). Returns (filled_qty, spent_usd, order, journal id); raises if
    nothing filled — the entry stays only if the outcome is unknown.
    """
    cost = math.floor(usd * 100) / 100
    cid = _begin(symbol, "buy", guard, cost=cost, price=price, **journal)
    try:
        order = _submit(exchange, symbol, "buy", cid,
                        lambda p: exchange.create_market_buy_order_with_cost(symbol, cost, p),
                        guard)
    except OrderOutcomeUnknown:
        raise
    except Exception:
        _end(cid)
        raise
    filled = _filled_qty(order)
    if filled <= 0:
        _end(cid)
        raise RuntimeError(f"buy of ${cost:.2f} {symbol} did not fill "
                           f"(status {order.get('status')})")
    spent = float(order.get("cost") or filled * price)
    return max(filled - _base_fee(order, symbol), 0.0), spent, order, cid


def _market_sell(exchange: ccxt.binance, symbol: str, qty: float, price: float,
                 result: dict, guard=None, **journal) -> tuple:
    """
    Release the bot's stop on `symbol` (it locks the coins) and market-sell
    `qty`. The sell is journaled BEFORE the stop is cancelled, with the stop
    itself, so a crash in between leaves recovery what it needs to put it
    back. If the sell doesn't fill, the stop is restored here (result
    ["stop_lost"] if it can't be) and the entry closed once it is. Returns
    (order, journal id, cancelled orders); raises if nothing was sold.
    """
    base = symbol.split("/")[0]
    try:
        resting = [o for o in exchange.fetch_open_orders(symbol) if is_bot_order(o)]
    except Exception as exc:
        logger.debug("Could not list open orders for %s: %s", symbol, exc)
        resting = []
    cid = _begin(symbol, "sell", guard, qty=qty, price=price,
                 protect=_protect_list(resting), **journal)
    released = cover_from_orders(resting)     # what the stop covered before

    def put_back(orders, max_amount=None) -> None:
        if orders and not _restore_orders(exchange, symbol, orders, max_amount=max_amount):
            result["stop_lost"] = True

    try:
        cancelled = _cancel(exchange, symbol, resting)
    except StopUncertain as e:
        # A stop may or may not still be resting: don't sell on that. Put back
        # what was surely cancelled; the entry stays for recovery to verify.
        put_back(e.cancelled)
        result["stop_lost"] = True
        raise

    def nothing_sold() -> None:
        """Put the stop back; close the entry only once it's verified."""
        put_back(cancelled)
        try:
            gap = protection_gap(exchange, symbol, released)
        except Exception as exc:
            gap = f"couldn't check it ({exc})"
        if gap is None:
            result.pop("stop_lost", None)
            _end(cid)
        else:
            result["stop_lost"] = True
            logger.error("%s: stop-loss not verified after the failed sell — %s", symbol, gap)

    result["submitted"] = True
    try:
        order = _submit(exchange, symbol, "sell", cid,
                        lambda p: exchange.create_market_sell_order(symbol, qty, p), guard)
    except OrderOutcomeUnknown as e:
        result["outcome_unknown"] = e.cid
        put_back(cancelled, _held_total(exchange, base))   # a stop only over what's held
        raise
    except Exception:
        nothing_sold()
        raise
    if _filled_qty(order) <= 0:
        nothing_sold()
        raise RuntimeError(f"sell of {qty:.8g} {base} did not fill "
                           f"(status {order.get('status')})")
    return order, cid, cancelled


def _base_fee(order: dict, symbol: str) -> float:
    """Fee taken in the coin bought. Unless fees are paid in BNB, Binance(.US)
    deducts a buy's fee from the coins received, so the account holds
    `filled - fee`; a stop sized on the gross `filled` is rejected for
    insufficient balance, leaving the position unprotected."""
    if not isinstance(order, dict):
        return 0.0
    base = symbol.split("/")[0]
    fees = order.get("fees") or ([order["fee"]] if order.get("fee") else [])
    return sum(float(f.get("cost") or 0) for f in fees
               if isinstance(f, dict) and f.get("currency") == base)


def _cancel(exchange: ccxt.binance, symbol: str, orders: list[dict]) -> list[dict]:
    """
    Cancel these (the bot's) orders; return the ones now cancelled.

    A failed cancel isn't proof the order is still resting: the exchange may
    have cancelled it and the answer been lost. So the order is looked up —
    cancelled or expired counts as cancelled, open means it still covers the
    coins, closed means it fired. If its state can't be read, StopUncertain
    (carrying the ones cancelled so far): the caller must not go on as if
    the stop were either there or gone.
    """
    cancelled = []
    for o in orders:
        try:
            exchange.cancel_order(o["id"], symbol)
            cancelled.append(o)
            continue
        except Exception as exc:
            error = exc
        try:
            status = (exchange.fetch_order(o["id"], symbol) or {}).get("status")
        except Exception as look_exc:
            raise StopUncertain(f"{symbol} stop {o.get('id')}: the cancel failed ({error}) "
                                f"and its state couldn't be read ({look_exc})", cancelled)
        logger.info("%s order %s: cancel failed (%s); it is %s", symbol, o.get("id"),
                    error, status)
        if status in ("canceled", "cancelled", "expired"):
            cancelled.append(o)
        elif status not in ("open", "closed"):
            raise StopUncertain(f"{symbol} stop {o.get('id')}: the cancel failed ({error}) "
                                f"and it is {status}", cancelled)
    return cancelled


def _cancel_open_orders(exchange: ccxt.binance, symbol: str) -> list[dict]:
    """
    Cancel the BOT'S open orders on `symbol` (is_bot_order); return the ones
    actually cancelled. Orders you placed yourself are left alone.

    Selling requires this first: our whole-position stop-loss LOCKS the coins
    it covers, so a market sell with it resting fails for insufficient
    balance. Keep the returned orders so _restore_orders() can put the stop
    back if the sell then fails.
    """
    try:
        orders = exchange.fetch_open_orders(symbol)
    except Exception as exc:
        logger.debug("Could not list open orders for %s: %s", symbol, exc)
        return []
    mine = []
    for o in orders:
        if is_bot_order(o):
            mine.append(o)
        else:
            logger.info("Leaving %s order %s alone — not placed by the bot",
                        symbol, o.get("id"))
    return _cancel(exchange, symbol, mine)      # raises StopUncertain if it can't tell


def _restore_orders(exchange: ccxt.binance, symbol: str, orders: list[dict],
                    max_amount: float | None = None) -> bool:
    """
    Re-place orders cancelled by _cancel_open_orders (after a failed or
    partly filled sell), so the position isn't left without its stop.
    max_amount caps each re-placed order (the coins still held). Returns True
    if every order was restored (or there was nothing to restore).
    """
    ok = True
    budget = max_amount            # shared across orders: never over-commit
    for o in orders:
        info = o.get("info") or {}
        order_type = info.get("type") or str(o.get("type") or "").upper()
        amount = float(o.get("remaining") or o.get("amount") or 0)
        if budget is not None:
            amount = _amount_to_precision(exchange, symbol, min(amount, budget))
            if amount <= 0:
                continue
            budget -= amount
        trigger = o.get("stopPrice") or o.get("triggerPrice") or info.get("stopPrice")
        params = {"timeInForce": "GTC", "newClientOrderId": _client_id("sl")}
        if trigger:
            params["stopPrice"] = trigger
        try:
            exchange.create_order(symbol=symbol, type=order_type, side=o.get("side"),
                                  amount=amount, price=o.get("price"), params=params)
            logger.info("Restored %s %s order (%s %s @ %s)", symbol, order_type,
                        o.get("side"), amount, trigger or o.get("price"))
        except Exception as exc:
            ok = False
            logger.error("Could not restore %s order %s: %s", symbol, o.get("id"), exc)
    return ok


def _place_exit_orders(exchange: ccxt.binance, symbol: str,
                       qty: float, stop_loss: float,
                       stop_type: str = "STOP_LOSS_LIMIT", limit_gap: float = 0.001) -> dict:
    """
    Place ONE protective stop-loss covering the whole position.

    The bot's existing open orders for the symbol are cancelled first (yours
    are left alone — see is_bot_order). The bot buys
    repeatedly without closing each position, so per-trade stops used to
    accumulate until Binance rejected new ones with MAX_NUM_ALGO_ORDERS —
    leaving fresh positions unprotected. Cancelling first keeps exactly one
    stop covering the whole holding.

    Spot LONG-ONLY bot: it only ever holds the asset (a "sell" is a partial
    trim, not a short), so the protective stop always sits on the SELL side.

    Returns order refs plus `stop_protected` (True only if the stop-loss is
    actually resting on the exchange) so the caller can alert when a position
    is left unprotected instead of swallowing the failure.
    """
    result = {"stop_loss_order": None, "take_profit_order": None, "stop_protected": False}
    exit_side = "sell"
    base = symbol.split("/")[0]

    # Cancel any existing open orders for this symbol so the bracket doesn't
    # accumulate (MAX_NUM_ALGO_ORDERS) — we re-place one covering the whole
    # position below. If an old stop's state can't be told, placing a second
    # could double-commit the coins: report unprotected (the journal keeps
    # the protection task, and recovery verifies what's really there).
    try:
        _cancel_open_orders(exchange, symbol)
    except StopUncertain as exc:
        logger.warning("Stop-loss not placed — %s", exc)
        result["stop_uncertain"] = True
        return result

    # Protective stop-loss ONLY. We deliberately do NOT place a separate
    # take-profit: on spot, a whole-position stop reserves the entire base
    # balance, so a second sell order for the same units fails with
    # "insufficient balance". Profit-taking is handled by the strategy (the
    # analysis loop trims on sell signals), so the exchange-side order just
    # needs to be the safety net. (An OCO would sell the whole position on
    # either leg, which contradicts the 10%-trim exit logic.)
    # stop_type "STOP_LOSS" = market order once triggered (always fills; used
    # for spec trades where the pair allows it). "STOP_LOSS_LIMIT" rests a
    # limit `limit_gap` under the trigger and can be gapped through.
    try:
        trigger = _price_to_precision(exchange, symbol, stop_loss)
        if stop_type == "STOP_LOSS":
            sl_limit = None
            params = {"stopPrice": trigger}
        else:
            sl_limit = _price_to_precision(exchange, symbol, stop_loss * (1 - limit_gap))
            params = {"stopPrice": trigger, "timeInForce": "GTC"}
        params["newClientOrderId"] = _client_id("sl")
        result["stop_loss_order"] = exchange.create_order(
            symbol=symbol,
            type=stop_type,
            side=exit_side,
            amount=qty,
            price=sl_limit,
            params=params,
        )
        result["stop_protected"] = True
        logger.info(
            "Stop-loss placed: %s %.6f %s %s trigger=$%.8g limit=%s",
            exit_side.upper(), qty, base, stop_type, stop_loss,
            f"${sl_limit:.8g}" if sl_limit is not None else "market",
        )
    except Exception as exc:
        logger.warning("Stop-loss order FAILED — position unprotected: %s", exc)

    return result


def _long_stop_for_trim(price: float, sell_side_stop: float) -> float:
    """
    Stop for the long that remains after a trim. The risk manager returns a
    short-side stop (price + k*ATR) for a "sell"; reflect it below price to get
    the long-side stop with the same regime-aware distance (price - k*ATR).
    Returns 0 (no stop) if the input is unusable.
    """
    if price <= 0 or sell_side_stop <= 0:
        return 0.0
    distance = abs(sell_side_stop - price)
    stop = price - distance
    return round(stop, 2) if 0 < stop < price else 0.0


def _amount_to_precision(exchange: ccxt.binance, symbol: str, qty: float) -> float:
    """
    Round an order quantity to the exchange's LOT_SIZE step for this symbol.
    ccxt normalizes the step per market; hardcoded rounding breaks the moment
    a new asset with a different step is added. Falls back to the raw qty if
    the market isn't loaded.
    """
    try:
        return float(exchange.amount_to_precision(symbol, qty))
    except Exception:
        return qty


def _price_to_precision(exchange: ccxt.binance, symbol: str, price: float) -> float:
    """Round a price to the exchange's PRICE_FILTER tick for this symbol."""
    try:
        return float(exchange.price_to_precision(symbol, price))
    except Exception:
        return float(f"{price:.8g}")   # keep sub-cent prices


def _min_notional(exchange: ccxt.binance, symbol: str) -> float:
    """
    The exchange's real minimum order value (price * qty) for this symbol,
    read from ccxt's normalized market limits. Binance rejects any order
    below this with a NOTIONAL filter error — risk-managed sizing (Kelly
    /ATR/confidence, or a circuit-breaker halving) can shrink well below
    it, so this must be checked at order time, not assumed from config.
    Falls back to a conservative constant if markets aren't loaded yet.
    """
    try:
        cost_min = exchange.markets.get(symbol, {}).get("limits", {}).get("cost", {}).get("min")
        if cost_min:
            return float(cost_min)
    except Exception:
        pass
    return config.EXCHANGE_MIN_NOTIONAL_FALLBACK


def spec_buy(exchange: ccxt.binance, symbol: str, usd: float, price: float,
             stop_pct: float | None, stop_type: str | None,
             existing_qty: float = 0.0, guard=None, tp_pct: float | None = None) -> dict:
    """
    Speculative-sleeve buy: market-buy `usd` worth of `symbol` (by quote
    amount, so it never spends more), then (optionally) a stop `stop_pct`
    under the actual fill price. Sizing and every policy check already
    happened in spec_sleeve.check_open and your approval — this only
    enforces exchange limits.

    existing_qty: the sleeve's position already open in this coin. Placing
    the new stop cancels the old one, so the new stop covers the WHOLE
    position (old + new, capped at what's held) — it used to cover only the
    new fill, leaving the earlier buy without a stop.

    guard: checked right before the order is sent (see _check). tp_pct is
    only journaled, so recovery can book the position with its exits.
    """
    base = symbol.split("/")[0]
    result = {"action": "buy", "amount_usd": 0.0, "btc_amount": 0.0, "order": None,
              "success": False, "error": None, "submitted": False, "spec": True,
              "stop_protected": False}
    qty = _amount_to_precision(exchange, symbol, usd / price)
    min_qty = (exchange.markets.get(symbol, {})
               .get("limits", {}).get("amount", {}).get("min") or 0)
    if qty <= 0 or qty < min_qty:
        result["error"] = f"qty {qty} below {symbol} minimum {min_qty}"
        return result
    if usd < _min_notional(exchange, symbol):
        result["error"] = f"${usd:.2f} below {symbol} minimum notional"
        return result

    try:
        result["submitted"] = True
        filled, cost, order, cid = _market_buy(
            exchange, symbol, usd, price, guard, book="spec", stop_pct=stop_pct,
            stop_type=stop_type, tp_pct=tp_pct, limit_gap=config.SPEC_STOP_LIMIT_GAP,
            existing=max(0.0, existing_qty))
        fill_price = cost / filled if filled else price
        result.update(success=True, amount_usd=cost, btc_amount=filled, order=order,
                      fill_price=fill_price, journal_id=cid)
        logger.info("SPEC BUY %.8g %s for $%.2f @ $%.8g", filled, base, cost, fill_price)
    except Exception as e:
        result["error"] = str(e)
        if isinstance(e, NOT_SENT):
            result["submitted"] = False
        if isinstance(e, OrderOutcomeUnknown):
            result["outcome_unknown"] = e.cid
        logger.error("Spec buy %s failed: %s", symbol, e)
        return result

    if stop_pct is not None and stop_type:
        cover = filled + max(0.0, existing_qty)
        if existing_qty > 0:
            try:   # never ask the stop to cover more than is actually held
                bal = exchange.fetch_balance()
                held = float((bal.get(base) or {}).get("total") or 0)
                if held > 0:
                    cover = min(cover, held)
            except Exception as exc:
                logger.debug("Balance check for %s stop failed: %s", symbol, exc)
        stop_qty = _amount_to_precision(exchange, symbol, cover)
        _note_cover(cid, result, make_cover(stop_qty, fill_price * (1 - stop_pct), stop_type,
                                            config.SPEC_STOP_LIMIT_GAP, whole=True))
        exits = _place_exit_orders(exchange, symbol, stop_qty, fill_price * (1 - stop_pct),
                                   stop_type=stop_type, limit_gap=config.SPEC_STOP_LIMIT_GAP)
        result["stop_order"] = exits.get("stop_loss_order")
        result["stop_protected"] = exits.get("stop_protected", False)
        result["stop_qty"] = stop_qty
    else:
        result["stop_protected"] = True   # no stop was asked for — nothing missing
    result["protected"] = result["stop_protected"]
    return result


def take_profit_sell(exchange: ccxt.binance, symbol: str, qty: float,
                     avg_entry: float, price: float, guard=None, book: str = "core") -> dict:
    """
    Market-sell the whole position to REALISE a gain (bot-managed take-profit).
    Cancels any resting stop order first so it isn't orphaned. Separate from
    execute()'s "sell" path, which only trims 10% — take-profit banks the
    full position and goes flat, matching the round-trip the backtest models.
    Also closes spec positions (book="spec": the ledger recovery books it to).
    """
    base = symbol.split("/")[0]
    result = {
        "action": "sell", "amount_usd": 0.0, "btc_amount": 0.0, "order": None,
        "success": False, "error": None, "submitted": False, "take_profit": True,
    }
    qty = _amount_to_precision(exchange, symbol, qty)
    min_qty = (exchange.markets.get(symbol, {})
               .get("limits", {}).get("amount", {}).get("min", 0.00001))
    if qty < min_qty:
        result["error"] = f"TP qty {qty:.8f} below minimum {min_qty}"
        return result

    # NOTIONAL filter: Binance rejects any order below its minimum value. A
    # dust position can clear LOT_SIZE and still be unsellable — 36 ETH
    # take-profits were rejected this way in Aug 2026. Refuse before submit.
    notional = qty * price
    min_notional = _min_notional(exchange, symbol)
    if notional < min_notional:
        result["error"] = (f"TP notional ${notional:.2f} below exchange "
                           f"minimum ${min_notional:.2f}")  # caller logs it
        return result

    # The resting stop-loss locks the coins (the sell would fail for
    # insufficient balance) and would be orphaned once we're flat:
    # _market_sell journals the sell, then releases it.
    try:
        order, cid, cancelled = _market_sell(exchange, symbol, qty, price, result, guard,
                                             book=book)
    except Exception as e:
        result["error"] = str(e)
        if isinstance(e, NOT_SENT) or not result.get("submitted"):
            result["submitted"] = False
        logger.error("Take-profit sell failed: %s", e)
        return result

    filled_qty = _filled_qty(order)
    filled_usd = float(order.get("cost") or filled_qty * price)
    result.update({"success": True, "amount_usd": filled_usd,
                   "btc_amount": filled_qty, "order": order, "journal_id": cid})
    gain = (price / avg_entry - 1) * 100 if avg_entry > 0 else 0.0
    logger.info(
        "TAKE-PROFIT: sold %.6f %s @ $%.0f (avg entry $%.0f, +%.2f%%) for $%.2f",
        filled_qty, base, price, avg_entry, gain, filled_usd,
    )
    if filled_qty < qty * (1 - 1e-6):
        result["partial"] = True
        logger.warning("Take-profit: only %.8g of %.8g %s sold", filled_qty, qty, base)

    # Whatever the cancelled stop covered and wasn't sold — a partial fill,
    # or coins held beyond the tracked qty — must get its stop back.
    covered = sum(float(o.get("remaining") or o.get("amount") or 0) for o in cancelled)
    left = _amount_to_precision(exchange, symbol, covered - filled_qty)
    if cancelled and left > 0 and left * price >= min_notional:
        _note_cover(cid, result, cover_from_orders(cancelled, qty=left))
    if cancelled and left > 0:
        if left * price < min_notional:
            logger.info("Take-profit: %.8g %s left is below the exchange minimum — "
                        "too small to protect", left, base)
        elif _restore_orders(exchange, symbol, cancelled, max_amount=left):
            result["reprotected_qty"] = left
        else:
            result["stop_lost"] = True
    result["protected"] = not result.get("stop_lost")
    return result


def _sized_amount(action: str, decision: dict, recommended_usd: float,
                  size_scale: float = 1.0, limits: dict | None = None,
                  gate_allowed: bool = True) -> tuple[float, bool]:
    """
    Final executed size from the risk-managed recommendation.

    - size_scale: circuit-breaker multiplier (0.5 in drawdowns) times the
      size you chose at approval (½× / 1× / 2×). Previously
      main.py only scaled the advisory decision["trade_usd"], which execute()
      ignores — so drawdown halving never affected real orders.
    - Validated ML gate buys earn GATE_TRADE_MULT up to MAX_GATE_TRADE_USD
      (alpha-sleeve tier; evidence basis in ROADMAP.md Phase 0 exit).
    - limits: this coin's config.asset_limits() — floor at its min_trade_usd.
    - gate_allowed: only the asset the ML model was trained on may earn the
      gate multiplier (defence in depth; the analyzer already gives other
      assets no gate flags).
    Returns (amount_usd, gate_trade).
    """
    limits = limits or config.asset_limits(None)
    amount = recommended_usd * size_scale
    gate = False
    if action == "buy" and decision.get("ml_buy_signal") and gate_allowed:
        amount = amount * config.GATE_TRADE_MULT
        gate = True
    # Ceiling AFTER every multiplier — size_scale can now exceed 1 (the
    # approval prompt's 2× button), and that must never lift a trade past
    # the coin's max (or the gate ceiling for a gate trade).
    ceiling = risk_settings.get("max_gate_trade") if gate else limits["max_trade_usd"]
    amount = min(amount, ceiling)
    return max(limits["min_trade_usd"], round(amount, 2)), gate


def execute(exchange: ccxt.binance, decision: dict, snapshot: dict,
            portfolio: dict, size_scale: float = 1.0, dry_run: bool = False,
            max_usd: float | None = None, guard=None) -> dict:
    """
    Size and (unless dry_run) place a market order + bracket exits.

    max_usd: the amount you approved (live mode). Sizing is recomputed here
    from fresh balances, and the order never exceeds what you approved; buys
    go in by quote amount so the price moving can't raise the spend either.

    dry_run=True runs the full sizing + gate pipeline and returns the exact
    order that WOULD be submitted (planned_usd / planned_qty), without
    touching the exchange. Used to show the true executed size in the LIVE
    confirmation prompt, so the number you approve matches what fills.

    guard: checked in this thread right before an order is sent (see _check).
    """
    action = decision["action"]
    confidence = decision.get("confidence", 0.5)
    price = snapshot["price"]
    # Trade the analysed symbol — the ETH cycle passes ETH/USDT snapshots.
    # (portfolio["btc"] holds the base-asset amount for whichever symbol this is)
    symbol = snapshot.get("symbol") or config.SYMBOL
    base = symbol.split("/")[0]

    # Risk manager determines optimal position size and stop levels
    risk = risk_manager.assess_trade(action, confidence, snapshot, portfolio)

    # Risk-managed size, then circuit-breaker scale + alpha-sleeve gate tier
    limits = config.asset_limits(symbol)
    amount, gate_trade = _sized_amount(action, decision, risk.recommended_usd, size_scale,
                                       limits=limits,
                                       gate_allowed=ml_signal.has_model_for(symbol))
    if gate_trade:
        logger.info(
            "Alpha-sleeve: validated ML gate — size $%.2f (base $%.2f x%.1f, cap $%.0f)",
            amount, risk.recommended_usd, config.GATE_TRADE_MULT, risk_settings.get("max_gate_trade"),
        )

    result = {
        "action": action,
        "amount_usd": 0.0,
        "btc_amount": 0.0,
        "order": None,
        "stop_order": None,
        "success": False,
        "error": None,
        "submitted": False,   # True once an order was actually sent to the exchange
        "planned_usd": 0.0,   # dry_run: the size that would be ordered
        "planned_qty": 0.0,   # dry_run: the base qty that would be ordered
        "risk_data": {
            "recommended_usd": risk.recommended_usd,
            "stop_loss": risk.stop_loss_price,
            "take_profit": risk.take_profit_price,
            "trailing_distance": risk.trailing_stop_distance,
            "risk_reward": risk.risk_reward_ratio,
            "kelly_fraction": risk.kelly_fraction,
            "atr_multiplier": risk.atr_multiplier,
            "rationale": risk.position_rationale,
        },
    }

    if action == "buy":
        # The live record shows no edge (Kelly ≤ 0 over enough evaluated
        # trades) — refuse before the min-notional bump turns $0 into $5.
        if risk.no_edge:
            result["error"] = (
                f"No edge: Kelly ≤ 0 over the live record — buy skipped "
                f"({risk.position_rationale})"
            )
            logger.info(result["error"])
            return result

        # Bump to the exchange's real minimum notional BEFORE the balance
        # and allocation checks below, so those checks validate the size
        # that will actually be submitted — not the pre-bump one.
        min_notional = _min_notional(exchange, symbol)
        if amount < min_notional:
            bumped = round(min_notional * 1.01, 2)  # 1% buffer for price drift before fill
            logger.info(
                "BUY %s: sizing bumped $%.2f → $%.2f to clear exchange minimum notional ($%.2f)",
                base, amount, bumped, min_notional,
            )
            amount = bumped

        if max_usd is not None and amount > max_usd:
            logger.info("BUY %s: $%.2f capped at the $%.2f you approved", base, amount, max_usd)
            amount = round(max_usd, 2)

        if portfolio["usdt"] < amount + 1.0:
            result["error"] = f"Low USDT: have ${portfolio['usdt']:.2f}, need ${amount:.2f}+fee"
            logger.warning(result["error"])
            return result

        # Per-coin allocation cap against the WHOLE portfolio when the caller
        # passes it (total_usd); usdt + this coin alone overstates the share
        # (other holdings are missing from the denominator).
        btc_val = portfolio["btc"] * price
        total = portfolio.get("total_usd") or (portfolio["usdt"] + btc_val)
        cap = limits["max_alloc_pct"]
        new_alloc = (btc_val + amount) / total if total > 0 else 1.0
        if new_alloc > cap:
            result["error"] = f"Would exceed {cap:.0%} {base} cap ({new_alloc:.1%})"
            logger.warning(result["error"])
            return result

        # Reject if risk/reward ratio is too low
        if risk.risk_reward_ratio > 0 and risk.risk_reward_ratio < 1.0:
            result["error"] = f"R:R too low ({risk.risk_reward_ratio:.1f}), need ≥1.0"
            logger.warning(result["error"])
            return result

        btc_qty = _amount_to_precision(exchange, symbol, amount / price)

        if dry_run:
            result.update({"planned_usd": amount, "planned_qty": btc_qty, "success": True})
            return result

        try:
            result["submitted"] = True
            # by quote amount: spends at most `amount` whatever the price does
            filled_qty, filled_usd, order, cid = _market_buy(
                exchange, symbol, amount, price, guard, book="core",
                stop_price=risk.stop_loss_price or None, existing=portfolio["btc"])
            result.update({
                "success": True, "amount_usd": filled_usd,
                "btc_amount": filled_qty, "order": order, "journal_id": cid,
            })
            logger.info(
                "BUY %.6f %s for $%.2f @ $%.0f | SL=$%.0f TP=$%.0f R:R=%.1f",
                filled_qty, base, filled_usd, price,
                risk.stop_loss_price, risk.take_profit_price, risk.risk_reward_ratio,
            )

            # Protect the WHOLE resulting position (prior holding + this fill),
            # not just this trade's slice — one bracket covers everything.
            if risk.stop_loss_price > 0:
                cover = portfolio["btc"] + filled_qty
                try:    # never ask the stop to cover more than is actually held
                    held = float((exchange.fetch_balance().get(base) or {}).get("total") or 0)
                    if held > 0:
                        cover = min(cover, held)
                except Exception as exc:
                    logger.debug("Balance check for %s stop failed: %s", symbol, exc)
                total_qty = _amount_to_precision(exchange, symbol, cover)
                _note_cover(cid, result, make_cover(total_qty, risk.stop_loss_price,
                                                    whole=True))
                exit_orders = _place_exit_orders(
                    exchange, symbol, total_qty, risk.stop_loss_price,
                )
                result["stop_order"] = exit_orders.get("stop_loss_order")
                result["tp_order"] = exit_orders.get("take_profit_order")
                result["stop_protected"] = exit_orders.get("stop_protected", False)
            result["protected"] = result.get("stop_protected", risk.stop_loss_price <= 0)

        except Exception as e:
            result["error"] = str(e)
            if isinstance(e, NOT_SENT):
                result["submitted"] = False
            if isinstance(e, OrderOutcomeUnknown):
                result["outcome_unknown"] = e.cid
            logger.error("BUY failed: %s", e)

    elif action == "sell":
        if portfolio["btc"] <= 0:
            result["error"] = f"No {base} to sell"
            return result

        # Risk-managed sell: use recommended amount or 10% of holdings, whichever is less
        holding_usd = portfolio["btc"] * price
        sell_usd = min(amount, holding_usd * 0.10)

        # A 10% trim can fall below the exchange's minimum notional even
        # when the recommended amount wouldn't — bump up to the minimum
        # (safe: it only means trimming a slightly larger slice), unless
        # the whole position is smaller than the minimum (dust — can't be
        # sold via a market order at all).
        min_notional = _min_notional(exchange, symbol)
        if sell_usd < min_notional:
            if holding_usd >= min_notional:
                # Cap at the full holding — never propose selling more
                # than is actually owned.
                bumped = min(round(min_notional * 1.01, 2), round(holding_usd, 2))
                logger.info(
                    "SELL %s: sizing bumped $%.2f → $%.2f (10%% trim was below exchange minimum $%.2f)",
                    base, sell_usd, bumped, min_notional,
                )
                sell_usd = bumped
            else:
                result["error"] = (
                    f"Position (${holding_usd:.2f}) below exchange minimum "
                    f"(${min_notional:.2f}) — too small to sell"
                )
                logger.warning(result["error"])
                return result

        btc_qty = _amount_to_precision(exchange, symbol, sell_usd / price)

        min_qty = (exchange.markets.get(symbol, {})
                   .get("limits", {}).get("amount", {}).get("min", 0.00001))
        if btc_qty < min_qty:
            result["error"] = f"Sell qty {btc_qty:.8f} below minimum {min_qty}"
            logger.warning(result["error"])
            return result

        if dry_run:
            result.update({"planned_usd": sell_usd, "planned_qty": btc_qty, "success": True})
            return result

        # Our resting stop locks the whole position — _market_sell journals
        # the trim, releases the stop and puts it back if the sell fails; on
        # success a new stop for the remainder replaces it.
        try:
            order, cid, _ = _market_sell(exchange, symbol, btc_qty, price, result, guard,
                                         book="core")
            filled_qty = _filled_qty(order)
            filled_usd = float(order.get("cost") or filled_qty * price)
            result.update({
                "success": True, "amount_usd": filled_usd,
                "btc_amount": filled_qty, "order": order, "journal_id": cid,
            })
            # The risk manager sizes stops for the ACTION, so a "sell" gets a
            # short-side stop ABOVE price. On this long-only spot bot a sell
            # is a trim, and what remains is still a long: its stop must sit
            # BELOW price. Placing the short-side stop was rejected by Binance
            # (stop would trigger immediately) right after _place_exit_orders
            # had cancelled the old stop — leaving the remainder unprotected.
            long_stop = _long_stop_for_trim(price, risk.stop_loss_price)
            logger.info(
                "SELL %.6f %s for $%.2f @ $%.0f | SL(remaining long)=$%.0f",
                filled_qty, base, filled_usd, price, long_stop,
            )

            # Protect the REMAINING long after the trim (prior holding − sold).
            remaining_qty = _amount_to_precision(exchange, symbol, max(0.0, portfolio["btc"] - filled_qty))
            if long_stop > 0 and remaining_qty > 0:
                _note_cover(cid, result, make_cover(remaining_qty, long_stop, whole=True))
                exit_orders = _place_exit_orders(
                    exchange, symbol, remaining_qty, long_stop,
                )
                result["stop_order"] = exit_orders.get("stop_loss_order")
                result["tp_order"] = exit_orders.get("take_profit_order")
                result["stop_protected"] = exit_orders.get("stop_protected", False)
            result["protected"] = result.get("stop_protected", True)

        except Exception as e:
            result["error"] = str(e)
            if isinstance(e, NOT_SENT) or not result.get("submitted"):
                result["submitted"] = False
            logger.error("SELL failed: %s", e)

    else:  # hold
        result["success"] = True
        logger.info("HOLD — no trade | Risk assessment: %s", risk.position_rationale)

    return result
