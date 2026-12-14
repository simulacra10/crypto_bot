"""
/buy — a core buy of the size you choose (2026-12-14).

Your amount, not the strategy's: the per-trade max, the risk-managed size and
the no-edge / R:R refusals don't apply. Still enforced: the exchange minimum,
USDT, the coin's and total crypto's allocation caps, the position limit, a
stop-loss on the whole position, your ✅, and the re-checks after it. A manual
buy is booked as a position but never as one of the strategy's trades, so
Kelly, the loss streak and the record Claude learns from stay the bot's own.
"""
import asyncio
import unittest
from unittest import mock

import config
import executor
import main
import risk_manager
import risk_settings as rs
from tests.test_spec_sleeve import FakeEx

BTC = "BTC/USDT"
PRICE = 50_000.0


class BtcEx(FakeEx):
    def __init__(self, **kw):
        super().__init__(price=PRICE, **kw)
        self.markets[BTC]["limits"]["amount"]["min"] = 0.00001
        self.buys = []

    def amount_to_precision(self, symbol, qty):
        return f"{qty:.5f}"

    def price_to_precision(self, symbol, price):
        return f"{price:.2f}"

    def create_market_buy_order_with_cost(self, symbol, cost, params=None):
        self.buys.append(cost)
        return super().create_market_buy_order_with_cost(symbol, cost, params)


def risk(stop=48_000.0, tp=53_000.0):
    return risk_manager.TradeRisk(recommended_usd=6.0, stop_loss_price=stop,
                                  take_profit_price=tp, trailing_stop_distance=0.0,
                                  risk_reward_ratio=1.5, kelly_fraction=0.0,
                                  atr_multiplier=1.0, position_rationale="test",
                                  no_edge=True)    # the strategy sees no edge: /buy still may


def port(usdt=200.0, btc=0.0, total=200.0):
    return {"usdt": usdt, "btc": btc, "total_usd": total}


SNAP = {"symbol": BTC, "price": PRICE, "atr": 1000.0, "atr_pct": 2.0}


class Parse(unittest.TestCase):
    def test_forms(self):
        self.assertEqual(main.parse_buy(["btc", "100"]), ("BTC", 100.0, False))
        self.assertEqual(main.parse_buy(["BTC", "$1,000"]), ("BTC", 1000.0, False))
        self.assertEqual(main.parse_buy(["BTC/USDT", "50%"]), ("BTC", 0.5, True))

    def test_errors(self):
        for args in ([], ["BTC"], ["BTC", "lots"], ["BTC", "0"], ["BTC", "150%"],
                     ["BTC", "-5"], ["BTC", "10", "extra"]):
            with self.assertRaises(ValueError, msg=args):
                main.parse_buy(args)


class ManualBuyOrder(unittest.TestCase):
    def setUp(self):
        p = mock.patch.object(executor.risk_manager, "assess_trade", return_value=risk())
        p.start()
        self.addCleanup(p.stop)
        self.ex = BtcEx()

    def plan(self, usd, **kw):
        return executor.manual_buy(self.ex, SNAP, port(**kw), usd, dry_run=True)

    def test_your_size_goes_past_the_per_trade_max_and_a_no_edge_record(self):
        self.assertGreater(100.0, config.asset_limits(BTC)["max_trade_usd"])
        r = self.plan(100.0)
        self.assertTrue(r["success"], r["error"])
        self.assertEqual(r["planned_usd"], 100.0)
        self.assertEqual(self.ex.buys, [])                       # dry run sends nothing

    def test_refusals(self):
        cap = config.asset_limits(BTC)["max_alloc_pct"]
        cases = {
            "below": self.plan(3.0),                              # exchange minimum
            "not enough USDT": self.plan(100.0, usdt=50.0),
            f"max {cap:.0%}": self.plan(200.0 * cap + 10),        # the coin's cap
        }
        for why, r in cases.items():
            self.assertFalse(r["success"])
            self.assertIn(why, r["error"])

    def test_no_stop_level_no_buy(self):
        with mock.patch.object(executor.risk_manager, "assess_trade",
                               return_value=risk(stop=0.0)):
            r = self.plan(100.0)
        self.assertFalse(r["success"])
        self.assertIn("stop-loss", r["error"])

    def test_the_buy_gets_a_stop_on_the_whole_position(self):
        held = 0.001
        self.ex.balance = {"BTC": {"total": held + 100.0 / PRICE}}
        r = executor.manual_buy(self.ex, SNAP, port(usdt=250.0, btc=held, total=300.0), 100.0)
        self.assertTrue(r["success"], r["error"])
        self.assertEqual(self.ex.buys, [100.0])
        self.assertTrue(r["protected"])
        stop = next(o for o in self.ex.orders if o["side"] == "sell")
        self.assertAlmostEqual(float(stop["amount"]), held + 100.0 / PRICE, places=5)
        entry = executor.JOURNAL.get(r["journal_id"])
        self.assertTrue(entry["manual"])                         # recovery knows it's yours
        self.assertEqual(entry["book"], "core")


class Flow(unittest.TestCase):
    def setUp(self):
        self.said, self.events, self.asked = [], [], []
        self.ex = BtcEx(balance={"USDT": {"free": 200.0, "total": 200.0}})
        self.core = {"total_usd": 200.0, "usdt": 200.0, "total_crypto_usd": 0.0,
                     "crypto_alloc_pct": 0.0, "holdings": {}}

        async def say(text):
            self.said.append(text)

        async def nothing(*a, **k):
            return None

        self.booked = mock.Mock()
        for p in (
            mock.patch.multiple(main, exchange=self.ex, _say=say, bot_active=True,
                                _check_execution_health=nothing,
                                _warn_if_unprotected=nothing,
                                _core_portfolio=lambda: self.core,
                                _open_positions=lambda core: [],
                                _asset_snapshot=lambda symbol: dict(SNAP, price=self.ex.price)),
            mock.patch.object(main.universe, "tradable", return_value=[BTC, "ETH/USDT"]),
            mock.patch.object(rs, "_overrides", {}),
            mock.patch.object(executor.risk_manager, "assess_trade", return_value=risk()),
            mock.patch.object(main.db, "update_position", self.booked),
            mock.patch.object(main.db, "log_event",
                              side_effect=lambda *a, **k: self.events.append(a)),
            mock.patch.object(main.db, "log_trade"),
        ):
            p.start()
            self.addCleanup(p.stop)

    def approve(self, answer=True, during=None):
        async def ask(text, usd, timeout=300):
            self.asked.append(text)
            if during:
                during()
            return answer
        return mock.patch.object(main, "_ask_approval", ask)

    def test_half_the_portfolio_in_btc(self):
        with self.approve():
            asyncio.run(main._buy_flow("BTC", 0.5, True))
        self.assertEqual(self.ex.buys, [100.0])
        self.assertIn("Spend $100.00 (50% of the $200.00 portfolio)", self.asked[0])
        self.assertIn("per-trade limit doesn't apply", self.asked[0])
        symbol, side, qty, usd = self.booked.call_args.args
        self.assertEqual((symbol, side, usd), (BTC, "buy", 100.0))
        main.db.log_trade.assert_not_called()       # not one of the strategy's trades
        self.assertEqual(self.events[-1][0], "manual_trade")
        self.assertIn("Bought", self.said[-1])
        self.assertIn("Stop-loss", self.said[-1])
        self.assertEqual(executor.JOURNAL.all(), {})  # booked and protected: nothing owed

    def test_rejected_does_nothing(self):
        with self.approve(False):
            asyncio.run(main._buy_flow("BTC", 100.0, False))
        self.assertEqual(self.ex.buys, [])
        self.booked.assert_not_called()

    def test_refused_before_asking(self):
        self.core.update(total_crypto_usd=140.0, crypto_alloc_pct=70.0, usdt=60.0)
        cases = [(("PEPE", 10.0, False), "isn't one of the coins"),
                 (("BTC", 50.0, False), "at most $20.00 more fits")]     # 80% crypto cap
        for args, why in cases:
            with self.approve():
                asyncio.run(main._buy_flow(*args))
            self.assertIn(why, self.said[-1])
        self.assertEqual(self.asked, [])
        self.assertEqual(self.ex.buys, [])

    def test_a_stopped_bot_buys_nothing(self):
        with mock.patch.object(main, "bot_active", False), self.approve():
            asyncio.run(main._buy_flow("BTC", 100.0, False))
        self.assertEqual(self.asked, [])
        self.assertIn("stopped", self.said[-1])

    def test_a_stop_while_you_decide_cancels_it(self):
        with self.approve(during=lambda: setattr(main, "bot_active", False)):
            asyncio.run(main._buy_flow("BTC", 100.0, False))
        self.assertEqual(self.ex.buys, [])
        self.assertIn("not bought", self.said[-1])

    def test_a_price_move_while_you_decide_cancels_it(self):
        def move():
            self.ex.price = PRICE * (1 + config.APPROVAL_MAX_DRIFT_PCT + 0.01)
        with self.approve(during=move):
            asyncio.run(main._buy_flow("BTC", 100.0, False))
        self.assertEqual(self.ex.buys, [])
        self.assertIn("price moved", self.said[-1])

    def test_the_amount_you_approved_is_the_amount_bought(self):
        """A percent is worked out once, for the prompt: the portfolio's value
        moving while you decide doesn't change what's spent."""
        def grow():
            self.core.update(total_usd=220.0, usdt=220.0)
        with self.approve(during=grow):
            asyncio.run(main._buy_flow("BTC", 0.5, True))
        self.assertEqual(self.ex.buys, [100.0])


class Recovery(unittest.TestCase):
    def test_a_recovered_manual_buy_is_a_position_not_a_strategy_trade(self):
        with mock.patch.object(main.db, "update_position") as pos, \
             mock.patch.object(main.db, "log_trade") as trade, \
             mock.patch.object(main.db, "log_event"):
            main._book_recovered("cbot-buy-x", {"symbol": BTC, "side": "buy", "book": "core",
                                                "manual": True}, 0.002, 100.0)
        pos.assert_called_once_with(BTC, "buy", 0.002, 100.0)
        trade.assert_not_called()


if __name__ == "__main__":
    unittest.main()
