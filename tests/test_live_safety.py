"""
Live-trading safety fixes (2026-12-13 code review).

(a) A sell is a TRIM on this long-only spot bot, but the risk manager returns a
    short-side stop (ABOVE price) for "sell". The executor cancelled the old
    stop and then tried to place that one, which Binance rejects, so the
    remaining long was left unprotected. The re-placed stop must sit BELOW price.
(b) Take-profit sold without Telegram approval in LIVE mode, contradicting
    "every live trade needs approval".
(c) The confirmation prompt is MarkdownV2 but never escaped its values, so
    any price with a '.' made Telegram reject the message. Every approval-gated
    live trade failed (closed, but it never traded).
(d) Grid/DCA is off unless GRID_ENABLED, and sub-minimum levels are never
    submitted.

Run on the VPS:
    cd /var/www/crypto_bot && venv/bin/python -m unittest tests.test_live_safety -v
"""
import asyncio
import math
import unittest

import config
import executor
import grid_dca
import main
import risk_manager

BTC = "BTC/USDT"
ETH = "ETH/USDT"

# MarkdownV2 reserved characters; '*', '_' and '`' are used as formatting here.
_RESERVED = set(r"[]()~>#+-=|{}.!") | {"\\"}


def unescaped_reserved(text: str) -> list[str]:
    """Reserved chars Telegram would reject, ignoring `code spans`."""
    bad, i, in_code = [], 0, False
    while i < len(text):
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "`":
            in_code = not in_code
        elif not in_code and ch in _RESERVED:
            bad.append(ch)
        i += 1
    return bad


class FakeExchange:
    def __init__(self, symbol=BTC, cost_min=5.0):
        self.markets = {symbol: {"limits": {"cost": {"min": cost_min},
                                            "amount": {"min": 0.00001}}}}
        self.created: list[dict] = []
        self.cancelled: list[str] = []
        self.limit_orders: list[tuple] = []
        self.open_orders = [{"id": "old-stop", "clientOrderId": "cbot-sl-old"}]
        self.held = 0.002

    def fetch_balance(self):
        return {"BTC": {"total": self.held, "free": self.held}}

    def fetch_ticker(self, symbol):
        return {"last": 100_000.0}

    def amount_to_precision(self, symbol, qty):
        return f"{math.floor(qty * 1e6) / 1e6:.6f}"

    def price_to_precision(self, symbol, price):
        return f"{price:.2f}"

    def fetch_open_orders(self, symbol):
        return list(self.open_orders)

    def cancel_order(self, order_id, symbol):
        self.cancelled.append(order_id)
        self.open_orders = [o for o in self.open_orders if o["id"] != order_id]

    def create_market_sell_order(self, symbol, qty, params=None):
        self.held -= qty
        return {"status": "closed", "filled": qty, "cost": qty * 100_000.0}

    def create_order(self, **kw):
        self.created.append(kw)
        self.open_orders.append({"id": "new-stop", "status": "open", "type": kw["type"],
                                 "side": "sell", "amount": float(kw["amount"]),
                                 "remaining": float(kw["amount"]), "price": kw.get("price"),
                                 "clientOrderId": (kw.get("params") or {}).get("newClientOrderId"),
                                 "stopPrice": (kw.get("params") or {}).get("stopPrice")})
        return {"id": "new-stop", "status": "open", "type": kw["type"], "side": "sell", "amount": float(kw["amount"]), "remaining": float(kw["amount"]), "price": kw.get("price"), "stopPrice": (kw.get("params") or {}).get("stopPrice")}

    def create_limit_order(self, symbol, side, qty, price, params=None):
        self.limit_orders.append((side, qty, price))
        return {"id": f"grid-{len(self.limit_orders)}"}


class TrimStopSide(unittest.TestCase):
    def test_long_stop_is_reflected_below_price(self):
        self.assertEqual(executor._long_stop_for_trim(100_000.0, 102_000.0), 98_000.0)

    def test_unusable_input_means_no_stop(self):
        self.assertEqual(executor._long_stop_for_trim(100_000.0, 0.0), 0.0)
        self.assertEqual(executor._long_stop_for_trim(100.0, 300.0), 0.0)  # would be < 0

    def test_sell_replaces_stop_below_market_for_the_remaining_long(self):
        orig = risk_manager.assess_trade
        # what the risk manager really returns for "sell": stop ABOVE price
        risk_manager.assess_trade = lambda *a, **k: risk_manager.TradeRisk(
            recommended_usd=10.0, stop_loss_price=102_000.0, take_profit_price=95_000.0,
            trailing_stop_distance=1000.0, risk_reward_ratio=2.5, kelly_fraction=0.0,
            atr_multiplier=1.0, position_rationale="test",
        )
        try:
            ex = FakeExchange()
            result = executor.execute(
                ex, {"action": "sell", "confidence": 0.7, "trade_usd": 10.0},
                {"symbol": BTC, "price": 100_000.0}, {"usdt": 50.0, "btc": 0.002},
            )
        finally:
            risk_manager.assess_trade = orig
        self.assertTrue(result["success"], result.get("error"))
        self.assertEqual(len(ex.created), 1, "a new stop must be placed for the remainder")
        stop = ex.created[0]
        self.assertEqual(stop["side"], "sell")
        self.assertLess(float(stop["params"]["stopPrice"]), 100_000.0,
                        "a long's stop above market triggers immediately / is rejected")
        self.assertTrue(result["stop_protected"])


class ConfirmationMessage(unittest.TestCase):
    def test_every_reserved_character_is_escaped(self):
        msg = main._confirmation_message(
            {"action": "sell", "trade_usd": 12.34, "confidence": 0.7, "risk": "low",
             "signals": ["take_profit", "rsi>70"],
             "reason": "Take-profit: position +3.21% vs avg entry $2,000.50 (ok!)"},
            {"symbol": ETH, "price": 2600.5, "rsi": 71.2, "fear_greed": 55,
             "fear_greed_lbl": "Greed"},
            {"usdt": 123.45, "btc": 0.0123},
            preview={"planned_usd": 12.34, "planned_qty": 0.004745},
        )
        self.assertEqual(unescaped_reserved(msg), [], msg)

    def test_missing_sentiment_fields_do_not_crash(self):
        # the ETH cycle runs take-profit BEFORE fear_greed is on the snapshot
        msg = main._confirmation_message(
            {"action": "sell", "trade_usd": 20.0},
            {"symbol": ETH, "price": 2600.0}, {"usdt": 0.0, "btc": 0.01},
        )
        self.assertIn("SELL", msg)


class TakeProfitNeedsApprovalInLive(unittest.TestCase):
    def setUp(self):
        self._orig = {
            "TESTNET": config.TESTNET,
            "get_position": main.db.get_position,
            "update_position": main.db.update_position,
            "log_trade": main.db.log_trade,
            "log_event": main.db.log_event,
            "notify": main.notify,
            "take_profit_sell": main.executor.take_profit_sell,
            "request_confirmation": main.request_confirmation,
        }
        self._bot_active = main.bot_active
        main.bot_active = True       # a running bot; the stopped case has its own test
        self.sells: list[tuple] = []
        self.asked: list[dict] = []

        async def fake_notify(*a, **k):
            pass

        main.db.get_position = lambda s: {"qty": 0.5, "cost": 1000.0, "avg_entry": 2000.0}
        main.db.update_position = lambda *a, **k: None
        main.db.log_trade = lambda *a, **k: "1"
        main.db.log_event = lambda *a, **k: None
        main.notify = fake_notify
        main.executor.take_profit_sell = lambda ex, sym, qty, *a, **k: (
            self.sells.append((sym, qty)) or
            {"action": "sell", "success": True, "submitted": True,
             "amount_usd": qty * 2600.0, "btc_amount": qty}
        )
        main._exec_window = []
        main._exec_alerted = False

    def tearDown(self):
        config.TESTNET = self._orig.pop("TESTNET")
        main.bot_active = self._bot_active
        main.request_confirmation = self._orig.pop("request_confirmation")
        main.executor.take_profit_sell = self._orig.pop("take_profit_sell")
        main.notify = self._orig.pop("notify")
        for name, fn in self._orig.items():
            setattr(main.db, name, fn)
        main._exec_window = []
        main._exec_alerted = False

    def _run(self, approve: bool, stop_meanwhile: bool = False, price_then=2600.0,
             held=0.5, position_then=None) -> bool:
        async def fake_confirm(decision, snap, port, timeout=300, preview=None):
            self.asked.append({"decision": decision, "preview": preview})
            if stop_meanwhile:
                main.bot_active = False
            Ex.price = price_then                  # what the market does while you decide
            Ex.held = held
            if position_then:
                main.db.get_position = lambda s: position_then
            return approve
        main.request_confirmation = fake_confirm

        class Ex:
            price, held = 2600.0, 0.5

            def fetch_balance(self):
                return {"ETH": {"free": self.held, "total": self.held}, "USDT": {"free": 10.0}}

            def fetch_ticker(self, symbol):
                return {"last": self.price}

        return asyncio.run(main._check_take_profit(Ex(), {"symbol": ETH, "price": 2600.0}))

    def test_live_rejection_keeps_the_position(self):
        config.TESTNET = False
        self.assertFalse(self._run(approve=False))
        self.assertEqual(len(self.asked), 1)
        self.assertEqual(self.sells, [], "no sell without approval in LIVE mode")

    def test_a_stop_while_you_decide_cancels_the_take_profit(self):
        config.TESTNET = False
        self.assertFalse(self._run(approve=True, stop_meanwhile=True))
        self.assertEqual(self.sells, [])

    # ── re-audit (2026-12-14): the approval can be 5 minutes old ──

    def test_a_price_drop_while_you_decide_cancels_it(self):
        config.TESTNET = False
        self.assertFalse(self._run(approve=True, price_then=2520.0))      # −3.1%
        self.assertEqual(self.sells, [])

    def test_a_changed_position_cancels_it(self):
        config.TESTNET = False
        self.assertFalse(self._run(approve=True, position_then={
            "qty": 0.8, "cost": 1700.0, "avg_entry": 2125.0}))
        self.assertEqual(self.sells, [])

    def test_never_sells_more_than_is_held_now(self):
        config.TESTNET = False
        self.assertTrue(self._run(approve=True, held=0.3))
        self.assertEqual(self.sells, [(ETH, 0.3)])

    def test_it_sells_at_the_fresh_price(self):
        config.TESTNET = False
        captured = []
        main.executor.take_profit_sell = lambda ex, sym, qty, avg, px, **k: (
            captured.append(px) or {"action": "sell", "success": True, "submitted": True,
                                    "amount_usd": qty * px, "btc_amount": qty})
        self.assertTrue(self._run(approve=True, price_then=2610.0))
        self.assertEqual(captured, [2610.0])

    def test_live_approval_sells_the_previewed_qty(self):
        config.TESTNET = False
        self.assertTrue(self._run(approve=True))
        self.assertEqual(self.asked[0]["preview"]["planned_qty"], 0.5)
        self.assertEqual(self.sells, [(ETH, 0.5)])

    def test_testnet_does_not_ask(self):
        config.TESTNET = True
        self.assertTrue(self._run(approve=False))
        self.assertEqual(self.asked, [])


class GridSafety(unittest.TestCase):
    def tearDown(self):
        grid_dca._active_grid = None
        grid_dca._active_orders = []

    def test_grid_is_off_by_default(self):
        self.assertFalse(config.GRID_ENABLED)

    def test_sub_minimum_levels_are_never_submitted(self):
        ex = FakeExchange(symbol=config.SYMBOL, cost_min=5.0)
        plan = grid_dca._build_grid_plan(100_000.0, 97_000.0, 103_000.0, 1.0, usdt=100.0)
        self.assertTrue(plan.levels)
        result = grid_dca.execute_grid(ex, plan)
        self.assertEqual(ex.limit_orders, [], "$3 levels are below Binance's $5 minimum")
        self.assertEqual(result["placed"], 0)


if __name__ == "__main__":
    unittest.main()
