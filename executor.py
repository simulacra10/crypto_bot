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


# ── Order outcomes ───────────────────────────────────────────────────────────
# A market order's outcome must be KNOWN before any ledger, budget or stop is
# changed. An error is not proof the order failed: a timeout or server error
# can come back after the exchange executed it, and a response without
# `filled` says nothing about the fill. So every market order gets its own
# tagged client id, recorded as pending BEFORE it is sent (PENDING_HOOK
# persists it; if that fails the order isn't sent), and anything short of a
# definite rejection is settled by looking the order up by that id. If it
# still can't be settled the caller gets OrderOutcomeUnknown — main halts and
# reports it, and the pending record lets the next start check it again.

class OrderOutcomeUnknown(Exception):
    """The exchange may or may not have executed this order."""

    def __init__(self, cid: str, symbol: str, side: str, cause):
        self.cid, self.symbol, self.side = cid, symbol, side
        super().__init__(f"{side} {symbol} order {cid}: outcome unknown ({cause})")


# Definite rejections: the exchange refused the order, nothing was placed.
_REJECTED = (ccxt.InsufficientFunds, ccxt.InvalidOrder, ccxt.BadSymbol, ccxt.BadRequest,
             ccxt.AuthenticationError, ccxt.PermissionDenied, ccxt.NotSupported,
             ccxt.ArgumentsRequired, ccxt.AccountSuspended)

PENDING: dict[str, dict] = {}       # client id → intent, until its outcome is known
PENDING_HOOK = None                 # main: persists PENDING (raises if it can't)
LOOKUP_TRIES = 3
_sleep = time.sleep


def _pending_changed():
    if PENDING_HOOK is not None:
        PENDING_HOOK(dict(PENDING))


def _pending_add(cid: str, intent: dict):
    PENDING[cid] = intent
    try:
        _pending_changed()
    except Exception:
        PENDING.pop(cid, None)
        raise


def _pending_done(cid: str):
    if PENDING.pop(cid, None) is not None:
        try:
            _pending_changed()
        except Exception as exc:     # the order is settled; a stale record is re-checked later
            logger.warning("Couldn't clear pending order %s: %s", cid, exc)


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


def _submit(exchange, symbol: str, side: str, place) -> dict:
    """Send a market order through `place(params)` with a tagged client id,
    and return it with a known `filled`. Raises the exchange's error if it
    definitely wasn't placed, OrderOutcomeUnknown if that can't be told."""
    cid = _client_id(side)
    _pending_add(cid, {"symbol": symbol, "side": side, "ts": int(time.time())})
    try:
        order = place({"newClientOrderId": cid})
    except _REJECTED:
        _pending_done(cid)
        raise
    except Exception as exc:
        logger.warning("%s %s order %s: %s — looking it up", side, symbol, cid, exc)
        try:
            order = lookup_order(exchange, symbol, cid)
        except Exception as look_exc:
            raise OrderOutcomeUnknown(cid, symbol, side, exc) from look_exc
        if order is None:               # never reached the book
            _pending_done(cid)
            raise
    if not isinstance(order, dict) or order.get("filled") is None:
        try:
            order = lookup_order(exchange, symbol, cid) or order
        except Exception as exc:
            logger.warning("Order %s lookup failed: %s", cid, exc)
        if not isinstance(order, dict) or order.get("filled") is None:
            raise OrderOutcomeUnknown(cid, symbol, side, "no fill amount reported")
    _pending_done(cid)
    return order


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


def _market_buy(exchange: ccxt.binance, symbol: str, usd: float, price: float) -> tuple:
    """
    Market-buy by QUOTE amount (Binance quoteOrderQty): spend at most `usd`
    whatever the price does between the decision and the fill. Buying a base
    quantity worked out from an earlier price could spend more than approved.
    Returns (filled_qty, spent_usd, order). Raises if nothing filled.
    """
    cost = math.floor(usd * 100) / 100
    order = _submit(exchange, symbol, "buy",
                    lambda p: exchange.create_market_buy_order_with_cost(symbol, cost, p))
    filled = _filled_qty(order)
    if filled <= 0:
        raise RuntimeError(f"buy of ${cost:.2f} {symbol} did not fill "
                           f"(status {order.get('status')})")
    spent = float(order.get("cost") or filled * price)
    return max(filled - _base_fee(order, symbol), 0.0), spent, order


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


def _cancel_open_orders(exchange: ccxt.binance, symbol: str) -> list[dict]:
    """
    Cancel the BOT'S open orders on `symbol` (is_bot_order); return the ones
    actually cancelled. Orders you placed yourself are left alone.

    Selling requires this first: our whole-position stop-loss LOCKS the coins
    it covers, so a market sell with it resting fails for insufficient
    balance. Keep the returned orders so _restore_orders() can put the stop
    back if the sell then fails.
    """
    cancelled = []
    try:
        for o in exchange.fetch_open_orders(symbol):
            if not is_bot_order(o):
                logger.info("Leaving %s order %s alone — not placed by the bot",
                            symbol, o.get("id"))
                continue
            try:
                exchange.cancel_order(o["id"], symbol)
                cancelled.append(o)
            except Exception as exc:
                logger.debug("Could not cancel order %s: %s", o.get("id"), exc)
    except Exception as exc:
        logger.debug("Could not list open orders for %s: %s", symbol, exc)
    return cancelled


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
    # position below.
    _cancel_open_orders(exchange, symbol)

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
             existing_qty: float = 0.0) -> dict:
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
        filled, cost, order = _market_buy(exchange, symbol, usd, price)
        fill_price = cost / filled if filled else price
        result.update(success=True, amount_usd=cost, btc_amount=filled, order=order,
                      fill_price=fill_price)
        logger.info("SPEC BUY %.8g %s for $%.2f @ $%.8g", filled, base, cost, fill_price)
    except Exception as e:
        result["error"] = str(e)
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
        exits = _place_exit_orders(exchange, symbol, stop_qty, fill_price * (1 - stop_pct),
                                   stop_type=stop_type, limit_gap=config.SPEC_STOP_LIMIT_GAP)
        result["stop_order"] = exits.get("stop_loss_order")
        result["stop_protected"] = exits.get("stop_protected", False)
        result["stop_qty"] = stop_qty
    else:
        result["stop_protected"] = True   # no stop was asked for — nothing missing
    return result


def take_profit_sell(exchange: ccxt.binance, symbol: str, qty: float,
                     avg_entry: float, price: float) -> dict:
    """
    Market-sell the whole position to REALISE a gain (bot-managed take-profit).
    Cancels any resting stop order first so it isn't orphaned. Separate from
    execute()'s "sell" path, which only trims 10% — take-profit banks the
    full position and goes flat, matching the round-trip the backtest models.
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

    # Cancel the resting stop-loss: it locks the coins (the sell would fail
    # for insufficient balance) and would be orphaned once we're flat.
    cancelled = _cancel_open_orders(exchange, symbol)

    try:
        result["submitted"] = True
        order = _submit(exchange, symbol, "sell",
                        lambda p: exchange.create_market_sell_order(symbol, qty, p))
    except Exception as e:
        result["error"] = str(e)
        logger.error("Take-profit sell failed: %s", e)
        # put the stop back — on an unknown outcome, only over what's still held
        held = None
        if isinstance(e, OrderOutcomeUnknown):
            result["outcome_unknown"] = e.cid
            held = _held_total(exchange, base)
        if cancelled and not _restore_orders(exchange, symbol, cancelled, max_amount=held):
            result["stop_lost"] = True
        return result

    filled_qty = _filled_qty(order)
    if filled_qty <= 0:
        result["error"] = f"sell of {qty:.8g} {base} did not fill (status {order.get('status')})"
        logger.error("Take-profit: %s", result["error"])
        if cancelled and not _restore_orders(exchange, symbol, cancelled):
            result["stop_lost"] = True
        return result

    filled_usd = float(order.get("cost") or filled_qty * price)
    result.update({"success": True, "amount_usd": filled_usd,
                   "btc_amount": filled_qty, "order": order})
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
    if cancelled and left > 0:
        if left * price < min_notional:
            logger.info("Take-profit: %.8g %s left is below the exchange minimum — "
                        "too small to protect", left, base)
        elif _restore_orders(exchange, symbol, cancelled, max_amount=left):
            result["reprotected_qty"] = left
        else:
            result["stop_lost"] = True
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
            max_usd: float | None = None) -> dict:
    """
    Size and (unless dry_run) place a market order + bracket exits.

    max_usd: the amount you approved (live mode). Sizing is recomputed here
    from fresh balances, and the order never exceeds what you approved; buys
    go in by quote amount so the price moving can't raise the spend either.

    dry_run=True runs the full sizing + gate pipeline and returns the exact
    order that WOULD be submitted (planned_usd / planned_qty), without
    touching the exchange. Used to show the true executed size in the LIVE
    confirmation prompt, so the number you approve matches what fills.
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
            filled_qty, filled_usd, order = _market_buy(exchange, symbol, amount, price)
            result.update({
                "success": True, "amount_usd": filled_usd,
                "btc_amount": filled_qty, "order": order,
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
                exit_orders = _place_exit_orders(
                    exchange, symbol, total_qty, risk.stop_loss_price,
                )
                result["stop_order"] = exit_orders.get("stop_loss_order")
                result["tp_order"] = exit_orders.get("take_profit_order")
                result["stop_protected"] = exit_orders.get("stop_protected", False)

        except Exception as e:
            result["error"] = str(e)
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

        # Our resting stop locks the whole position — release it first or the
        # sell fails for insufficient balance. Restored below if the sell fails;
        # on success a new stop for the remainder replaces it.
        cancelled = _cancel_open_orders(exchange, symbol)
        try:
            result["submitted"] = True
            try:
                order = _submit(exchange, symbol, "sell",
                                lambda p: exchange.create_market_sell_order(symbol, btc_qty, p))
            except Exception as e:
                held = None
                if isinstance(e, OrderOutcomeUnknown):
                    held = _held_total(exchange, base)   # stop only over what's held
                if cancelled and not _restore_orders(exchange, symbol, cancelled,
                                                     max_amount=held):
                    result["stop_lost"] = True
                raise
            filled_qty = _filled_qty(order)
            if filled_qty <= 0:
                if cancelled and not _restore_orders(exchange, symbol, cancelled):
                    result["stop_lost"] = True
                raise RuntimeError(f"sell of {btc_qty:.8g} {base} did not fill "
                                   f"(status {order.get('status')})")
            filled_usd = float(order.get("cost") or filled_qty * price)
            result.update({
                "success": True, "amount_usd": filled_usd,
                "btc_amount": filled_qty, "order": order,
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
                exit_orders = _place_exit_orders(
                    exchange, symbol, remaining_qty, long_stop,
                )
                result["stop_order"] = exit_orders.get("stop_loss_order")
                result["tp_order"] = exit_orders.get("take_profit_order")
                result["stop_protected"] = exit_orders.get("stop_protected", False)

        except Exception as e:
            result["error"] = str(e)
            if isinstance(e, OrderOutcomeUnknown):
                result["outcome_unknown"] = e.cid
            logger.error("SELL failed: %s", e)

    else:  # hold
        result["success"] = True
        logger.info("HOLD — no trade | Risk assessment: %s", risk.position_rationale)

    return result
