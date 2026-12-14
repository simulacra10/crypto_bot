"""
Paper trading — a simulated spot account on real market data.

PAPER=true swaps the trading account for PaperExchange: prices, candles,
markets and volumes come from the real exchange (Binance.US by default, no
keys), while balances, orders and fills are simulated and kept in the
database, so a paper account survives restarts. Nothing is ever sent to the
exchange's private API.

What it simulates, to behave like the real account:
  - market buys by quote amount at the live ask, market sells at the live bid,
    both with PAPER_SLIPPAGE_PCT on top
  - the fee (PAPER_FEE_PCT) taken from what you receive: the coin on a buy,
    USDT on a sell — as Binance.US does unless you pay fees with BNB
  - the exchange's precision and minimum order value
  - resting stop orders (STOP_LOSS, STOP_LOSS_LIMIT) that lock the coins they
    cover and trigger on real 1-minute candle lows, including between cycles
    (checked against the candles since the last look)
  - "insufficient balance" when an order needs coins or USDT that are locked
    or missing

Approximations: a fill moves no market (orders are tiny next to the volume);
a triggered stop-limit fills at the trigger (minus slippage) unless the
candle opened below its limit, in which case it rests until the price comes
back up to the limit.

Start over (with the bot stopped):
    venv/bin/python paper_exchange.py reset [USDT]
"""
from __future__ import annotations

import json
import logging
import math
import threading
import time

import ccxt

import config
import database as db

logger = logging.getLogger(__name__)

STATE_KEY = "paper_account"
STOP_TYPES = ("STOP_LOSS", "STOP_LOSS_LIMIT")
SETTLE_EVERY_SEC = 20          # don't re-scan candles more often than this
MAX_TRADES_KEPT = 2000

# Public, read-only calls passed straight to the real exchange.
_PUBLIC = {
    "load_markets", "fetch_ticker", "fetch_tickers", "fetch_ohlcv", "fetch_order_book",
    "amount_to_precision", "price_to_precision", "cost_to_precision", "market",
    "parse_timeframe", "milliseconds", "seconds", "iso8601", "symbols", "markets",
    "markets_by_id", "currencies", "id", "name", "timeframes", "has", "urls", "options",
}


def new_account(usdt: float | None = None) -> dict:
    usdt = float(config.PAPER_START_USDT if usdt is None else usdt)
    now = int(time.time() * 1000)
    return {"balances": {"USDT": usdt}, "orders": [], "trades": [], "next_id": 1,
            "started_at": now, "start_usdt": usdt, "checked_at": now}


class PaperExchange:
    """ccxt-shaped spot account: the methods the bot calls, simulated."""

    paper = True

    def __init__(self, data, state: dict | None = None, persist: bool = True):
        self._data = data                  # real exchange, public data only
        self._lock = threading.RLock()
        self._persist = persist
        self._settled_at = 0.0
        if state is None:
            raw = db.get_state(STATE_KEY)  # raises if the DB is down: fail closed
            if raw:
                state = json.loads(raw)
            else:
                state = new_account()
                logger.info("Paper account opened with %.2f USDT", state["start_usdt"])
                self._state = state
                self._save()
        self._state = state

    # ── public data ──────────────────────────────────────────────────────────
    def __getattr__(self, name):
        if name in _PUBLIC:
            return getattr(self._data, name)
        raise AttributeError(f"paper mode doesn't simulate {name}()")

    def set_sandbox_mode(self, _on):
        raise RuntimeError("paper mode has no sandbox")

    # ── state ────────────────────────────────────────────────────────────────
    def _save(self):
        if not self._persist:
            return
        st = self._state
        st["trades"] = st["trades"][-MAX_TRADES_KEPT:]
        db.set_state(STATE_KEY, json.dumps(st))

    def _prune(self):
        """Keep every open order and the last 100 finished ones."""
        orders = self._state["orders"]
        done = [o for o in orders if o["status"] != "open"][-100:]
        self._state["orders"] = [o for o in orders if o["status"] == "open" or o in done]

    def _bal(self, asset: str) -> float:
        return float(self._state["balances"].get(asset, 0.0))

    def _add(self, asset: str, qty: float):
        b = self._state["balances"]
        b[asset] = b.get(asset, 0.0) + qty
        if abs(b[asset]) < 1e-12:
            b[asset] = 0.0

    def _locked(self, asset: str) -> float:
        return sum(o["remaining"] for o in self._state["orders"]
                   if o["status"] == "open" and o["symbol"].split("/")[0] == asset)

    def _free(self, asset: str) -> float:
        return self._bal(asset) - self._locked(asset)

    def _next_id(self) -> str:
        n = self._state["next_id"]
        self._state["next_id"] = n + 1
        return f"paper-{n}"

    # ── market helpers ───────────────────────────────────────────────────────
    def _market(self, symbol: str) -> dict:
        if not self._data.markets:
            self._data.load_markets()
        m = self._data.markets.get(symbol)
        if not m or m.get("active") is False:
            raise ccxt.BadSymbol(f"paper: {symbol} isn't a trading market")
        return m

    def _min_cost(self, symbol: str) -> float:
        return float(((self._market(symbol).get("limits") or {}).get("cost") or {}).get("min") or 0)

    def _qty(self, symbol: str, qty: float) -> float:
        return float(self._data.amount_to_precision(symbol, qty))

    def _quote(self, symbol: str) -> tuple[float, float]:
        t = self._data.fetch_ticker(symbol)
        last = float(t.get("last") or 0)
        bid = float(t.get("bid") or last)
        ask = float(t.get("ask") or last)
        if last <= 0 or bid <= 0 or ask <= 0:
            raise ccxt.ExchangeError(f"paper: no price for {symbol}")
        return bid, ask

    @staticmethod
    def _rates() -> tuple[float, float]:
        return config.PAPER_FEE_PCT / 100, config.PAPER_SLIPPAGE_PCT / 100

    def _fill(self, symbol: str, side: str, qty: float, price: float, order_id: str,
              ts: int | None = None, cid: str | None = None) -> dict:
        """Book a fill: balances, fee from what's received, the trade record."""
        base, quote = symbol.split("/")
        fee_rate, _ = self._rates()
        cost = qty * price
        if side == "buy":
            fee = {"cost": qty * fee_rate, "currency": base}
            self._add(quote, -cost)
            self._add(base, qty - fee["cost"])
        else:
            fee = {"cost": cost * fee_rate, "currency": quote}
            self._add(base, -qty)
            self._add(quote, cost - fee["cost"])
        ts = ts or int(time.time() * 1000)
        trade = {"id": f"t-{order_id}", "order": order_id, "symbol": symbol, "side": side,
                 "amount": qty, "price": price, "cost": cost, "fee": fee, "timestamp": ts,
                 "clientOrderId": cid}
        self._state["trades"].append(trade)
        return self._filled_order(trade)

    @staticmethod
    def _filled_order(trade: dict) -> dict:
        return {"id": trade["order"], "clientOrderId": trade.get("clientOrderId"),
                "symbol": trade["symbol"], "type": "market", "side": trade["side"],
                "status": "closed", "amount": trade["amount"], "filled": trade["amount"],
                "remaining": 0.0, "price": trade["price"], "average": trade["price"],
                "cost": trade["cost"], "fee": trade["fee"], "fees": [trade["fee"]],
                "timestamp": trade["timestamp"], "trades": [trade], "info": {"paper": True}}

    # ── stops: trigger on real candles ───────────────────────────────────────
    def _settle(self, force: bool = False):
        """Fill any resting stop the market reached since the last look."""
        now = time.time()
        if not force and now - self._settled_at < SETTLE_EVERY_SEC:
            return
        self._settled_at = now
        st = self._state
        since = int(st.get("checked_at") or now * 1000)
        open_stops = [o for o in st["orders"] if o["status"] == "open"]
        if not open_stops:
            st["checked_at"] = int(now * 1000)
            return
        changed = failed = False
        for symbol in sorted({o["symbol"] for o in open_stops}):
            try:
                candles = self._candles(symbol, since)
            except Exception as exc:
                logger.warning("Paper: couldn't check %s stops (%s) — next time", symbol, exc)
                failed = True     # keep checked_at: the gap is re-scanned later
                continue
            for ts, op, hi, lo, _cl, _v in candles:
                # only candles that start after the stop was placed: an earlier
                # dip must not fire it
                for o in [o for o in st["orders"]
                          if o["symbol"] == symbol and o["status"] == "open"
                          and ts >= o["timestamp"]]:
                    changed |= self._touch(o, ts, op, hi, lo)
        if not failed:
            st["checked_at"] = int(now * 1000)
        if changed:
            self._save()

    def _candles(self, symbol: str, since: int) -> list:
        """1m candles from `since` to now (1h ones past ~16 hours)."""
        span_min = (time.time() * 1000 - since) / 60_000
        tf = "1m" if span_min <= 990 else "1h"
        out, cursor = [], since - since % (60_000 if tf == "1m" else 3_600_000)
        for _ in range(20):
            batch = self._data.fetch_ohlcv(symbol, tf, since=cursor, limit=1000)
            if not batch:
                break
            out += batch
            if len(batch) < 1000:
                break
            cursor = batch[-1][0] + 1
        return out

    def _touch(self, o: dict, ts: int, op: float, hi: float, lo: float) -> bool:
        """Did this candle fill stop order `o`? Books the fill if so."""
        _, slip = self._rates()
        trigger, limit = float(o["stopPrice"]), o.get("price")
        if not o.get("triggered"):
            if lo > trigger:
                return False
            o["triggered"] = True
            start = min(op, trigger)                 # opened below: gapped through
        else:
            start = None
        if o["type"] == "STOP_LOSS":
            px = (start if start is not None else op) * (1 - slip)
        else:
            limit = float(limit)
            if start is not None and start >= limit:
                px = max(limit, start * (1 - slip))
            elif hi >= limit:                        # resting limit: price came back
                px = limit
            else:
                return True                          # triggered, resting below
        self._close_stop(o, px, ts)
        return True

    def _close_stop(self, o: dict, px: float, ts: int):
        qty = o["remaining"]
        o.update(status="closed", filled=qty, remaining=0.0, average=px, closed_at=ts)
        self._fill(o["symbol"], "sell", qty, px, o["id"], ts=ts, cid=o.get("clientOrderId"))
        self._prune()
        logger.info("Paper: %s stop filled — sold %.8g @ %.8g", o["symbol"], qty, px)

    # ── the account (what the bot calls) ─────────────────────────────────────
    def fetch_balance(self, params=None) -> dict:
        with self._lock:
            self._settle()
            out = {"free": {}, "used": {}, "total": {}, "info": {"paper": True}}
            for asset in self._state["balances"]:
                total = max(self._bal(asset), 0.0)
                used = min(self._locked(asset), total)
                if total <= 0 and used <= 0:
                    continue
                row = {"free": total - used, "used": used, "total": total}
                out[asset] = row
                for k in ("free", "used", "total"):
                    out[k][asset] = row[k]
            return out

    def create_market_buy_order_with_cost(self, symbol: str, cost: float, params=None) -> dict:
        with self._lock:
            self._settle()
            params = params or {}
            quote = symbol.split("/")[1]
            cost = float(cost)
            if cost < self._min_cost(symbol):
                raise ccxt.InvalidOrder(f"paper: ${cost:.2f} is below {symbol}'s "
                                        f"minimum ${self._min_cost(symbol):g}")
            if cost > self._free(quote) + 1e-9:
                raise ccxt.InsufficientFunds(
                    f"paper: insufficient balance — {cost:.2f} {quote} needed, "
                    f"{self._free(quote):.2f} free")
            _, ask = self._quote(symbol)
            _, slip = self._rates()
            px = ask * (1 + slip)
            qty = self._qty(symbol, cost / px)
            if qty <= 0:
                raise ccxt.InvalidOrder(f"paper: ${cost:.2f} buys less than {symbol}'s step")
            order = self._fill(symbol, "buy", qty, px, self._next_id(),
                               cid=params.get("newClientOrderId"))
            self._save()
            return order

    def create_market_sell_order(self, symbol: str, amount: float, params=None) -> dict:
        with self._lock:
            self._settle()
            params = params or {}
            base = symbol.split("/")[0]
            qty = self._qty(symbol, float(amount))
            if qty <= 0 or qty > self._free(base) + 1e-12:
                raise ccxt.InsufficientFunds(
                    f"paper: Account has insufficient balance for requested action "
                    f"({qty:.8g} {base} asked, {self._free(base):.8g} free)")
            bid, _ = self._quote(symbol)
            _, slip = self._rates()
            px = bid * (1 - slip)
            if qty * px < self._min_cost(symbol):
                raise ccxt.InvalidOrder(f"paper: ${qty * px:.2f} is below {symbol}'s "
                                        f"minimum ${self._min_cost(symbol):g}")
            order = self._fill(symbol, "sell", qty, px, self._next_id(),
                               cid=params.get("newClientOrderId"))
            self._save()
            return order

    def create_order(self, symbol: str, type: str, side: str, amount: float,
                     price: float | None = None, params: dict | None = None) -> dict:
        with self._lock:
            self._settle()
            params = params or {}
            kind = type.upper()
            if kind not in STOP_TYPES or side != "sell":
                raise ccxt.NotSupported(f"paper: {kind} {side} orders aren't simulated "
                                        f"(the bot only rests sell stops)")
            allowed = (self._market(symbol).get("info") or {}).get("orderTypes")
            if allowed and kind not in allowed:
                raise ccxt.InvalidOrder(f"paper: {symbol} doesn't allow {kind}")
            if kind == "STOP_LOSS_LIMIT" and price is None:
                raise ccxt.InvalidOrder("paper: STOP_LOSS_LIMIT needs a limit price")
            base = symbol.split("/")[0]
            qty = self._qty(symbol, float(amount))
            stop = float(params.get("stopPrice") or 0)
            if qty <= 0 or stop <= 0:
                raise ccxt.InvalidOrder("paper: a stop needs an amount and a stopPrice")
            if qty > self._free(base) + 1e-12:
                raise ccxt.InsufficientFunds(
                    f"paper: Account has insufficient balance for requested action "
                    f"({qty:.8g} {base} asked, {self._free(base):.8g} free)")
            bid, _ = self._quote(symbol)
            if stop >= bid:
                raise ccxt.InvalidOrder("paper: Stop price would trigger immediately.")
            if qty * stop < self._min_cost(symbol):
                raise ccxt.InvalidOrder(f"paper: ${qty * stop:.2f} is below {symbol}'s "
                                        f"minimum ${self._min_cost(symbol):g}")
            o = {"id": self._next_id(), "clientOrderId": params.get("newClientOrderId"),
                 "symbol": symbol, "type": kind, "side": "sell", "amount": qty,
                 "remaining": qty, "filled": 0.0, "price": None if price is None else float(price),
                 "stopPrice": stop, "status": "open", "timestamp": int(time.time() * 1000),
                 "info": {"type": kind, "paper": True}}
            self._state["orders"].append(o)
            self._save()
            return dict(o)

    def fetch_open_orders(self, symbol: str | None = None, since=None, limit=None,
                          params=None) -> list[dict]:
        with self._lock:
            self._settle()
            return [dict(o) for o in self._state["orders"]
                    if o["status"] == "open" and (symbol is None or o["symbol"] == symbol)]

    def cancel_order(self, id: str, symbol: str | None = None, params=None) -> dict:
        with self._lock:
            self._settle(force=True)        # a stop that already fired can't be cancelled
            for o in self._state["orders"]:
                if o["id"] == id and o["status"] == "open":
                    o["status"] = "canceled"
                    self._prune()
                    self._save()
                    return dict(o)
            raise ccxt.OrderNotFound(f"paper: no open order {id}")

    def fetch_order(self, id: str | None, symbol: str | None = None, params=None) -> dict:
        """By order id, or by client id (params origClientOrderId), as on Binance."""
        cid = (params or {}).get("origClientOrderId")

        def match(x, oid):
            return (symbol is None or x["symbol"] == symbol) and (
                (cid is not None and x.get("clientOrderId") == cid)
                or (id is not None and oid == id))
        with self._lock:
            self._settle()
            for o in self._state["orders"]:
                if match(o, o["id"]) and o["status"] != "closed":   # resting or cancelled
                    return dict(o)
            for t in self._state["trades"]:
                if match(t, t["order"]):
                    return self._filled_order(t)
            raise ccxt.OrderNotFound(f"paper: no order {id or cid}")

    def fetch_my_trades(self, symbol: str | None = None, since: int | None = None,
                        limit=None, params=None) -> list[dict]:
        with self._lock:
            self._settle()
            return [dict(t) for t in self._state["trades"]
                    if (symbol is None or t["symbol"] == symbol)
                    and (since is None or t["timestamp"] >= since)]

    # ── reporting ────────────────────────────────────────────────────────────
    def summary(self) -> str:
        with self._lock:
            st = self._state
            started = time.strftime("%Y-%m-%d", time.localtime(st["started_at"] / 1000))
            fees = sum(t["fee"]["cost"] * (t["price"] if t["fee"]["currency"] != "USDT" else 1)
                       for t in st["trades"])
            n_open = sum(1 for o in st["orders"] if o["status"] == "open")
            return (f"📝 Paper account since {started}: started with "
                    f"${st['start_usdt']:,.2f} USDT, {len(st['trades'])} fills, "
                    f"${fees:,.2f} in fees, {n_open} stop(s) resting")


def reset(usdt: float | None = None) -> dict:
    """Start a new paper account (the old one, with its history, is replaced)."""
    acct = new_account(usdt)
    db.set_state(STATE_KEY, json.dumps(acct))
    return acct


if __name__ == "__main__":
    import sys
    if len(sys.argv) >= 2 and sys.argv[1] == "reset":
        db.init()
        a = reset(float(sys.argv[2]) if len(sys.argv) > 2 else None)
        print(f"Paper account reset: {a['start_usdt']:,.2f} USDT, no positions or orders.")
        print("The bot's own records (trades, positions, spec sleeve) are unchanged: "
              "use a fresh database for a clean slate.")
    else:
        print(__doc__)
