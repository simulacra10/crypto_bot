"""
Fear sleeve — /fear (2026-12-14).

A rule, not a model: while the Fear & Greed index is under FEAR_BUY_BELOW,
buy fear_daily of BTC once a UTC day up to the sleeve's budget. No stop and
no take-profit; it sells only on /fear sell. Its coins are kept out of the
core book, so the bot's stops, take-profit and trims never touch them.
"""
import asyncio
import json
import unittest
from unittest import mock

import config
import executor
import fear_sleeve as fs
import main
import risk_settings as rs
import spec_sleeve as ss
from tests.test_manual_buy import BtcEx, PRICE

BTC = "BTC/USDT"
TODAY = "2026-12-14"


class Store(unittest.TestCase):
    """bot_state in a dict."""

    def setUp(self):
        self.store = {}
        for p in (mock.patch("database.set_state",
                             side_effect=lambda k, v: self.store.__setitem__(k, v)),
                  mock.patch("database.get_state", side_effect=lambda k: self.store.get(k))):
            p.start()
            self.addCleanup(p.stop)

    def hold(self, qty, cost, **extra):
        self.store[fs.STATE_KEY] = json.dumps(
            {"positions": {BTC: {"qty": qty, "cost": cost, "buys": 1}},
             "realised_pnl": 0.0, **extra})


class Rule(unittest.TestCase):
    def plan(self, state=None, budget=60.0, daily=5.0, fg=10, usdt=100.0, min_usd=1.0):
        st = {"positions": {}, "realised_pnl": 0.0, **(state or {})}
        return fs.plan_buy(st, budget, daily, fg, TODAY, usdt, min_usd)

    def test_buys_the_daily_amount_in_extreme_fear(self):
        self.assertEqual(self.plan(), (5.0, "", False))
        self.assertEqual(self.plan(fg=config.FEAR_BUY_BELOW - 1)[0], 5.0)

    def test_routine_no_buys_stay_quiet(self):
        for kw, why in (({"budget": 0.0}, "off"),
                        ({"fg": config.FEAR_BUY_BELOW}, "buys under"),
                        ({"fg": None}, "unavailable"),
                        ({"state": {"last_buy_day": TODAY}}, "already bought today")):
            usd, reason, tell = self.plan(**kw)
            self.assertEqual((usd, tell), (0.0, False), kw)
            self.assertIn(why, reason)

    def test_the_budget_caps_it(self):
        held = {"positions": {BTC: {"qty": 0.001, "cost": 57.0}}}
        self.assertEqual(self.plan(state=held)[0], 3.0)             # what's left
        usd, why, tell = self.plan(state=held, min_usd=5.0)
        self.assertEqual((usd, tell), (0.0, True))
        self.assertIn("budget used", why)

    def test_usdt_caps_it(self):
        self.assertEqual(self.plan(usdt=3.6)[0], 3.1)                # less a margin
        usd, why, tell = self.plan(usdt=1.2)
        self.assertEqual((usd, tell), (0.0, True))
        self.assertIn("not enough USDT", why)

    def test_whole_cents(self):
        self.assertEqual(self.plan(daily=5.0, usdt=5.287)[0], 4.78)    # 4.787 → down


class Ledger(Store):
    def test_buys_add_up_and_a_sell_realises(self):
        fs.record_buy(0.0001, 5.0, day="2026-12-13")
        fs.record_buy(0.0001, 4.0, day=TODAY)
        st = fs.load()
        self.assertEqual(st["last_buy_day"], TODAY)
        self.assertEqual(fs.position(st)["buys"], 2)
        self.assertAlmostEqual(fs.held_qty(st, "BTC"), 0.0002)
        self.assertEqual(fs.held_qty(st, "ETH"), 0.0)
        self.assertAlmostEqual(fs.record_sell(0.0001, 6.0), 1.5)     # half the cost: 4.50
        self.assertAlmostEqual(fs.position(fs.load())["cost"], 4.5)
        self.assertAlmostEqual(fs.record_sell(0.0001, 3.0), -1.5)
        self.assertIsNone(fs.position(fs.load()))
        self.assertAlmostEqual(fs.load()["realised_pnl"], 0.0)


class CoreView(unittest.TestCase):
    def test_the_core_never_sees_the_sleeves_coins(self):
        full = {"usdt": 50.0, "usdt_total": 50.0, "total_usd": 200.0,
                "total_crypto_usd": 150.0, "crypto_alloc_pct": 75.0,
                "holdings": {"BTC": {"amount": 0.003, "price": PRICE, "usd_value": 150.0}}}
        fear = {"positions": {BTC: {"qty": 0.001, "cost": 60.0}}, "realised_pnl": 0.0}
        spec = {"positions": {}, "realised_pnl": 0.0}
        core = ss.core_view(ss.core_view(full, spec), fear, "fear")
        self.assertAlmostEqual(core["holdings"]["BTC"]["amount"], 0.002)
        self.assertEqual(core["fear"]["value"], 50.0)
        self.assertEqual(core["fear"]["pnl"], -10.0)
        self.assertEqual(core["total_usd"], 210.0)      # the sleeve's loss isn't the core's
        self.assertEqual(core["total_crypto_usd"], 100.0)
        self.assertEqual(core["gross_total_usd"], 200.0)
        self.assertIn("spec", core)


class Settings(unittest.TestCase):
    def setUp(self):
        p = mock.patch.object(rs, "_overrides", {})
        p.start()
        self.addCleanup(p.stop)
        q = mock.patch.object(rs, "_save")
        q.start()
        self.addCleanup(q.stop)

    def test_budget_in_dollars_or_percent_under_its_ceiling(self):
        self.assertEqual(rs.fear_budget(200.0), 0.0)                  # off by default
        self.assertEqual(rs.set_value(["fear_budget"], "$60"), ("fear_budget", "off", "$60.00"))
        self.assertEqual(rs.fear_budget(200.0), 60.0)
        rs.set_value(["fear_budget"], "30%")
        self.assertEqual(rs.fear_budget(200.0), 60.0)
        self.assertEqual(rs.fear_budget_label(), "30% of portfolio")
        with self.assertRaisesRegex(ValueError, "between 0% and 50%"):
            rs.set_value(["fear_budget"], "60%")
        rs.set_value(["fear_budget"], "$500")
        self.assertEqual(rs.fear_budget(200.0), 100.0)                # 50% ceiling
        self.assertEqual(rs.reset(["fear_budget"]), "fear_budget")
        self.assertEqual(rs.fear_budget(200.0), 0.0)

    def test_the_spec_budget_is_its_own(self):
        rs.set_value(["fear_budget"], "$60")
        rs.set_value(["spec_budget"], "$20")
        self.assertEqual((rs.spec_budget(200.0), rs.fear_budget(200.0)), (20.0, 60.0))

    def test_daily_amount(self):
        self.assertEqual(rs.get("fear_daily"), config.FEAR_DAILY_USD)
        rs.set_value(["fear_daily"], "8")
        self.assertEqual(rs.get("fear_daily"), 8.0)
        with self.assertRaisesRegex(ValueError, "between"):
            rs.set_value(["fear_daily"], "100")
        self.assertIn("fear_budget", rs.describe([]))
        self.assertIn("fear_daily", rs.describe([]))


class Orders(unittest.TestCase):
    def setUp(self):
        self.ex = BtcEx()

    def test_a_buy_places_no_stop_and_owes_nothing(self):
        r = executor.fear_buy(self.ex, BTC, 5.0, PRICE)
        self.assertTrue(r["success"] and r["protected"], r["error"])
        self.assertEqual(self.ex.buys, [5.0])
        self.assertEqual(self.ex.orders, [])                          # no stop
        self.assertEqual(executor.JOURNAL.get(r["journal_id"])["book"], "fear")
        self.assertIsNone(executor.recovery_cover(executor.JOURNAL.get(r["journal_id"]),
                                                  r["btc_amount"], PRICE))

    def test_below_the_minimum_isnt_sent(self):
        r = executor.fear_buy(self.ex, BTC, 2.0, PRICE)               # FakeEx minimum $5
        self.assertFalse(r["success"] or r["submitted"])
        self.assertEqual(self.ex.buys, [])

    def test_a_sell_leaves_the_cores_stop_resting(self):
        self.ex.open_orders.append({"id": "core", "side": "sell", "type": "STOP_LOSS_LIMIT",
                                    "amount": 0.002, "remaining": 0.002, "stopPrice": 46000.0,
                                    "clientOrderId": "cbot-sl-core"})
        r = executor.fear_sell(self.ex, BTC, 0.0002, PRICE)
        self.assertTrue(r["success"] and r["protected"], r["error"])
        self.assertEqual(self.ex.sells, [0.0002])
        self.assertEqual([o["id"] for o in self.ex.open_orders], ["core"])
        entry = executor.JOURNAL.get(r["journal_id"])
        self.assertEqual((entry["book"], entry["protect"]), ("fear", []))
        self.ex.balance = {"BTC": {"total": 0.002}}
        self.assertEqual(executor.recovery_need(entry, 0.0002, PRICE, self.ex), (None, False))

    def test_the_cores_stops_are_never_sized_over_the_sleeves_coins(self):
        self.ex.balance = {"BTC": {"total": 0.003}}
        self.assertEqual(executor._held_total(self.ex, "BTC"), 0.003)
        with mock.patch.object(executor, "reserved_qty", lambda base: 0.001):
            self.assertAlmostEqual(executor._held_total(self.ex, "BTC"), 0.002)
            # a stale core position of 0.003 BTC: what's left to cover is the core's 0.002
            _, why = executor.remainder_need(self.ex, BTC, None, 0.0, 0.003, True, None)
            self.assertIn("0.002 BTC left", why)


class Flow(Store):
    """The rule in the cycle, /fear sell, and recovery — in paper mode."""

    def setUp(self):
        super().setUp()
        self.said, self.events, self.asked = [], [], []
        self.ex = BtcEx(balance={"USDT": {"free": 100.0, "total": 100.0}})
        self.core = {"total_usd": 200.0, "usdt": 100.0}

        async def say(text):
            self.said.append(text)

        async def nothing(*a, **k):
            return None

        for p in (
            mock.patch.multiple(main, exchange=self.ex, _say=say, bot_active=True,
                                _check_execution_health=nothing,
                                _core_portfolio=lambda: self.core),
            mock.patch.object(rs, "_overrides", {"fear_budget_usd": 60.0}),
            mock.patch.object(config, "LIVE", False),
            mock.patch.object(main, "_utc_today", lambda: TODAY),
            mock.patch.object(main.db, "log_event",
                              side_effect=lambda *a, **k: self.events.append(a)),
        ):
            p.start()
            self.addCleanup(p.stop)

    def cycle(self, fg=6):
        asyncio.run(main._fear_check({"symbol": BTC, "price": PRICE, "fear_greed": fg,
                                      "fear_greed_lbl": "Extreme Fear"}))

    def test_buys_once_a_day_in_extreme_fear_without_asking(self):
        self.cycle()
        self.assertEqual(self.ex.buys, [config.FEAR_DAILY_USD])
        st = fs.load()
        self.assertEqual(st["last_buy_day"], TODAY)
        self.assertAlmostEqual(fs.position(st)["cost"], config.FEAR_DAILY_USD)
        self.assertIn("Fear buy", self.said[-1])
        self.assertIn("No stop, no take-profit", self.said[-1])
        self.assertEqual(self.events[-1][0], "fear_trade")
        self.assertEqual(executor.JOURNAL.all(), {})
        self.cycle()                                            # the next analysis, same day
        self.assertEqual(len(self.ex.buys), 1)

    def test_no_buy_outside_extreme_fear_or_while_stopped(self):
        self.cycle(fg=config.FEAR_BUY_BELOW)
        with mock.patch.object(main, "bot_active", False):
            self.cycle()
        self.assertEqual(self.ex.buys, [])
        self.assertEqual(self.said, [])

    def test_a_used_budget_is_said_once_a_day(self):
        self.hold(0.0012, 60.0)
        self.cycle()
        self.cycle()
        self.assertEqual(self.ex.buys, [])
        self.assertEqual(len(self.said), 1)
        self.assertIn("budget used", self.said[0])

    def test_sell_after_your_ok_leaves_the_core_alone(self):
        self.hold(0.0002, 9.0)
        self.ex.balance = {"BTC": {"total": 0.0022, "free": 0.0002}}   # core's stop locks 0.002

        async def ok(text, usd, timeout=300):
            self.asked.append(text)
            return True
        with mock.patch.object(main, "_ask_approval", ok):
            asyncio.run(main._fear_sell_flow())
        self.assertIn("SELL THE FEAR SLEEVE", self.asked[0])
        self.assertEqual(self.ex.sells, [0.0002])
        self.assertIsNone(fs.position(fs.load()))
        self.assertIn("P&L +$1.00", self.said[-1])

    def test_live_asks_and_a_no_skips_the_day(self):
        plan = asyncio.run(asyncio.to_thread(main._fear_plan, 6, TODAY))
        for answer, buys in ((False, []), (True, [config.FEAR_DAILY_USD])):
            async def ask(text, usd, timeout=300):
                self.asked.append(text)
                return answer
            self.store.pop(fs.STATE_KEY, None)
            with mock.patch.object(main, "_ask_approval", ask), \
                 mock.patch.object(config, "LIVE", True):
                asyncio.run(main._fear_ask_then_buy(plan, 6, "Extreme Fear", TODAY,
                                                    main._session_id))
            self.assertEqual(self.ex.buys, buys)
            self.assertEqual(fs.load().get("last_buy_day"), TODAY)   # asked: done for today
        self.assertIn("FEAR SLEEVE BUY — CONFIRM", self.asked[0])
        self.assertFalse(main._fear_asking)

    def test_recovery_books_to_the_sleeve(self):
        main._book_recovered("c1", {"symbol": BTC, "side": "buy", "book": "fear",
                                    "ts": 1_765_700_000}, 0.0001, 5.0)
        st = fs.load()
        self.assertAlmostEqual(fs.position(st)["qty"], 0.0001)
        self.assertEqual(st["last_buy_day"], "2025-12-14")
        main._book_recovered("c2", {"symbol": BTC, "side": "sell", "book": "fear"}, 0.0001, 6.0)
        self.assertIsNone(fs.position(fs.load()))

    def test_take_profit_never_sells_the_sleeves_coins(self):
        """A stale core position (its stop already sold it) and the sleeve's
        coins on the exchange: the take-profit resets the core, sells nothing."""
        self.hold(0.001, 45.0)
        self.ex.balance = {"BTC": {"total": 0.001, "free": 0.001}}
        booked = mock.Mock()
        with mock.patch.object(main.db, "get_position",
                               return_value={"qty": 0.002, "cost": 90.0, "avg_entry": 45_000.0}), \
             mock.patch.object(main.db, "update_position", booked), \
             mock.patch.object(config, "TESTNET", True):
            sold = asyncio.run(main._check_take_profit(self.ex, {"symbol": BTC, "price": PRICE}))
        self.assertFalse(sold)
        self.assertEqual(self.ex.sells, [])
        self.assertEqual(booked.call_args.args[:2], (BTC, "sell"))    # core reset to flat


if __name__ == "__main__":
    unittest.main()
