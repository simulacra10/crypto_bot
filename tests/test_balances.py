"""
Free vs total balances (2026-12-13).

The bot keeps a whole-position STOP_LOSS_LIMIT resting on Binance, which
LOCKS the coins it covers ("used", not "free"). Every balance read used
"free", so a protected position looked like ~0:
  - the portfolio total behind the circuit breakers dropped it — and never
    included ETH at all (free USDT + free BTC only);
  - take-profit concluded the position was gone and reset it to flat;
  - sell trims found nothing to sell (and would fail on the locked coins);
  - each buy's new whole-position stop covered only the new fill.

Run on the VPS:
    cd /var/www/crypto_bot && venv/bin/python -m unittest tests.test_balances -v
"""
import asyncio
import math
import unittest

import ccxt
from unittest import mock

import config
import executor
import main
import market_data
import multi_asset
import risk_manager

BTC = "BTC/USDT"


class LockingExchange:
    """
    Binance-like spot balances: a resting stop LOCKS its amount. Market sells
    can only use free coins; cancelling the stop frees them again.
    """

    def __init__(self, btc=0.002, usdt=150.0, eth=0.0, stop_qty=None,
                 fail_sell=False, fail_restore=False):
        self.btc, self.usdt, self.eth = btc, usdt, eth
        self.open_orders = []
        if stop_qty:
            self.open_orders.append(self._stop(stop_qty, 95_000.0, "old-stop"))
        self.fail_sell, self.fail_restore = fail_sell, fail_restore
        self.sold, self.created = [], []
        self.markets = {s: {"limits": {"cost": {"min": 5.0}, "amount": {"min": 0.00001}}}
                        for s in (BTC, "ETH/USDT")}

    @staticmethod
    def _stop(qty, trigger, oid):
        return {"id": oid, "clientOrderId": f"cbot-sl-{oid}",   # placed by the bot
                "type": "stop_loss_limit", "side": "sell", "amount": qty,
                "remaining": qty, "price": round(trigger * 0.999, 2), "stopPrice": trigger,
                "info": {"type": "STOP_LOSS_LIMIT"}}

    def locked(self):
        return sum(o["amount"] for o in self.open_orders)

    def fetch_balance(self):
        locked = self.locked()
        return {"BTC": {"free": self.btc - locked, "used": locked, "total": self.btc},
                "ETH": {"free": self.eth, "used": 0.0, "total": self.eth},
                "USDT": {"free": self.usdt, "used": 0.0, "total": self.usdt}}

    def fetch_ticker(self, symbol):
        return {"last": 100_000.0 if symbol == BTC else 2500.0}

    def fetch_open_orders(self, symbol):
        return list(self.open_orders)

    def cancel_order(self, oid, symbol):
        self.open_orders = [o for o in self.open_orders if o["id"] != oid]

    def create_market_sell_order(self, symbol, qty, params=None):
        if self.fail_sell:
            raise ccxt.InvalidOrder("binance -1013 something went wrong")
        if qty > self.btc - self.locked() + 1e-12:
            raise ccxt.InsufficientFunds("binance -2010 Account has insufficient balance")
        self.btc -= qty
        self.sold.append(qty)
        return {"status": "closed", "filled": qty, "cost": qty * 100_000.0}

    def create_market_buy_order_with_cost(self, symbol, cost, params=None):
        qty = cost / 100_000.0
        self.btc += qty
        self.usdt -= cost
        return {"status": "closed", "filled": qty, "cost": cost}

    def create_order(self, symbol, type, side, amount, price=None, params=None):
        if self.fail_restore:
            raise Exception("binance -1013 PERCENT_PRICE_BY_SIDE")
        trigger = float((params or {})["stopPrice"])
        self.created.append({"type": type, "amount": float(amount), "stopPrice": trigger})
        self.open_orders.append(self._stop(float(amount), trigger, f"stop-{len(self.created)}"))
        return {**self.open_orders[-1], "status": "open"}

    def amount_to_precision(self, symbol, qty):
        return f"{math.floor(qty * 1e6) / 1e6:.6f}"

    def price_to_precision(self, symbol, price):
        return f"{price:.2f}"


class Held(unittest.TestCase):
    def test_total_includes_coins_locked_by_the_stop(self):
        bal = LockingExchange(btc=0.002, stop_qty=0.002).fetch_balance()
        self.assertEqual(market_data.held(bal, "BTC"), (0.002, 0.0))

    def test_falls_back_to_free_plus_used(self):
        self.assertEqual(market_data.held({"BTC": {"free": 0.1, "used": 0.2}}, "BTC"),
                         (0.30000000000000004, 0.1))

    def test_missing_asset_is_zero(self):
        self.assertEqual(market_data.held({}, "SOL"), (0.0, 0.0))


class FullPortfolio(unittest.TestCase):
    def test_protected_btc_and_eth_are_both_counted(self):
        ex = LockingExchange(btc=0.002, usdt=150.0, eth=0.01, stop_qty=0.002)
        with mock.patch.object(config, "SYMBOLS", [BTC, "ETH/USDT"]):
            p = multi_asset.get_full_portfolio(ex)
        self.assertEqual(p["holdings"]["BTC"]["amount"], 0.002)   # was 0 (all locked)
        self.assertEqual(p["holdings"]["BTC"]["free"], 0.0)
        self.assertEqual(p["usdt"], 150.0)
        self.assertAlmostEqual(p["total_usd"], 150.0 + 200.0 + 25.0)

    def test_get_portfolio_reports_the_protected_btc(self):
        port = market_data.get_portfolio(LockingExchange(btc=0.002, stop_qty=0.002))
        self.assertEqual(port["btc"], 0.002)


def _risk(stop_side_price):
    return risk_manager.TradeRisk(
        recommended_usd=10.0, stop_loss_price=stop_side_price, take_profit_price=0.0,
        trailing_stop_distance=1000.0, risk_reward_ratio=2.0, kelly_fraction=0.0,
        atr_multiplier=1.0, position_rationale="test",
    )


class SellWithRestingStop(unittest.TestCase):
    def _sell(self, ex, holding):
        with mock.patch.object(risk_manager, "assess_trade", return_value=_risk(102_000.0)):
            return executor.execute(ex, {"action": "sell", "confidence": 0.7},
                                    {"symbol": BTC, "price": 100_000.0},
                                    {"usdt": 150.0, "btc": holding})

    def test_trim_releases_the_stop_sells_and_reprotects_the_rest(self):
        ex = LockingExchange(btc=0.002, stop_qty=0.002)
        result = self._sell(ex, 0.002)
        self.assertTrue(result["success"], result.get("error"))
        self.assertEqual(len(ex.sold), 1)
        self.assertEqual([o["amount"] for o in ex.open_orders], [round(0.002 - ex.sold[0], 6)])
        self.assertTrue(result["stop_protected"])

    def test_failed_sell_puts_the_original_stop_back(self):
        ex = LockingExchange(btc=0.002, stop_qty=0.002, fail_sell=True)
        result = self._sell(ex, 0.002)
        self.assertFalse(result["success"])
        self.assertEqual(ex.created, [{"type": "STOP_LOSS_LIMIT", "amount": 0.002,
                                       "stopPrice": 95_000.0}])
        self.assertFalse(result.get("stop_lost", False))

    def test_unrestorable_stop_is_flagged(self):
        ex = LockingExchange(btc=0.002, stop_qty=0.002, fail_sell=True, fail_restore=True)
        self.assertTrue(self._sell(ex, 0.002)["stop_lost"])


class BuyProtectsWholePosition(unittest.TestCase):
    def test_new_stop_covers_prior_locked_holding_plus_the_fill(self):
        ex = LockingExchange(btc=0.002, stop_qty=0.002)
        held_total = market_data.get_portfolio(ex)["btc"]          # 0.002, not 0
        with mock.patch.object(risk_manager, "assess_trade", return_value=_risk(98_000.0)):
            result = executor.execute(ex, {"action": "buy", "confidence": 0.7},
                                      {"symbol": BTC, "price": 100_000.0},
                                      {"usdt": 150.0, "btc": held_total})
        self.assertTrue(result["success"], result.get("error"))
        self.assertAlmostEqual(ex.created[-1]["amount"], 0.002 + result["btc_amount"], places=6)


class TakeProfitWithRestingStop(unittest.TestCase):
    def setUp(self):
        self.updates, self.notes = [], []

        async def fake_notify(text, *a, **k):
            self.notes.append(text)

        self.patch = mock.patch.multiple(
            main.db, get_position=lambda s: {"qty": 0.002, "cost": 160.0, "avg_entry": 80_000.0},
            update_position=lambda *a, **k: self.updates.append(a),
            log_trade=lambda *a, **k: "1", log_event=lambda *a, **k: None)
        self.patch.start()
        self.patch_n = mock.patch.object(main, "notify", fake_notify)
        self.patch_n.start()
        self.patch_a = mock.patch.object(main, "bot_active", True)   # a running cycle
        self.patch_a.start()
        main._exec_window, main._exec_alerted = [], False

    def tearDown(self):
        self.patch.stop()
        self.patch_n.stop()
        self.patch_a.stop()
        main._exec_window, main._exec_alerted = [], False

    def test_protected_position_is_sold_not_reset_to_flat(self):
        ex = LockingExchange(btc=0.002, stop_qty=0.002)
        with mock.patch.object(config, "TESTNET", True):
            sold = asyncio.run(main._check_take_profit(ex, {"symbol": BTC, "price": 100_000.0}))
        self.assertTrue(sold)
        self.assertEqual(ex.sold, [0.002])
        self.assertEqual(ex.open_orders, [], "flat — the stop is gone too")
        self.assertEqual(self.updates[0][1:3], ("sell", 0.002))

    def test_failed_take_profit_restores_the_stop(self):
        ex = LockingExchange(btc=0.002, stop_qty=0.002, fail_sell=True)
        with mock.patch.object(config, "TESTNET", True):
            sold = asyncio.run(main._check_take_profit(ex, {"symbol": BTC, "price": 100_000.0}))
        self.assertFalse(sold)
        self.assertEqual(len(ex.open_orders), 1)
        self.assertFalse(any("unprotected" in n.lower() for n in self.notes))

    def test_lost_stop_after_failed_take_profit_alerts(self):
        ex = LockingExchange(btc=0.002, stop_qty=0.002, fail_sell=True, fail_restore=True)
        with mock.patch.object(config, "TESTNET", True):
            asyncio.run(main._check_take_profit(ex, {"symbol": BTC, "price": 100_000.0}))
        self.assertTrue(any("unprotected" in n.lower() for n in self.notes), self.notes)


class SnapshotUsesWholePortfolio(unittest.TestCase):
    def test_breaker_total_includes_eth_and_locked_coins(self):
        from tests.test_asset_cycle import CycleHarness

        class H(CycleHarness):
            def runTest(self):
                pass
        h = H()
        h.setUp()
        try:
            h.run_cycle()
            args, kwargs = h.db.save_snapshot.call_args
            self.assertEqual(kwargs["total_usd"], 200.0)   # 170 USDT + $20 BTC + $10 ETH
        finally:
            h.tearDown()


if __name__ == "__main__":
    unittest.main()
