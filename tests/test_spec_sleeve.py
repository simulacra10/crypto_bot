"""
Speculative sleeve — /spec (2026-12-13).

A ring-fenced budget for trades you choose: code-enforced budget and coin
checks, an exit you pick per trade, and accounting that keeps spec P&L out of
the core circuit breakers.

Run on the VPS:
    cd /var/www/crypto_bot && venv/bin/python -m unittest tests.test_spec_sleeve -v
"""
import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest import mock

import config
import executor
import main
import risk_settings as rs
import spec_sleeve as ss

PEPE = "PEPE/USDT"


class StoreCase(unittest.TestCase):
    """bot_state in a dict; spec budget $20 unless a test changes it."""

    def setUp(self):
        self.store = {}
        self.patches = [
            mock.patch.object(rs, "_overrides", {"spec_budget_usd": 20.0}),
            mock.patch("database.set_state", side_effect=lambda k, v: self.store.__setitem__(k, v)),
            mock.patch("database.get_state", side_effect=lambda k: self.store.get(k)),
            mock.patch("database.get_position", return_value={"qty": 0.0, "cost": 0.0,
                                                              "avg_entry": 0.0}),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()


class FakeEx:
    def __init__(self, price=0.00001, qv=5_000_000, order_types=("STOP_LOSS", "STOP_LOSS_LIMIT"),
                 balance=None):
        mk = lambda types: {"spot": True, "active": True,
                            "limits": {"cost": {"min": 5.0}, "amount": {"min": 1.0}},
                            "info": {"orderTypes": list(types)}}
        self.markets = {PEPE: mk(order_types), "BTC/USDT": mk(order_types),
                        "THIN/USDT": mk(("STOP_LOSS_LIMIT",)),
                        "BTCUP/USDT": mk(order_types), "USDC/USDT": mk(order_types)}
        self.price, self.qv = price, qv
        self.balance = balance or {}
        self.orders, self.sells, self.open_orders = [], [], []

    def load_markets(self):
        return self.markets

    def fetch_ticker(self, symbol):
        return {"last": self.price, "quoteVolume": self.qv}

    def fetch_balance(self):
        return self.balance

    def amount_to_precision(self, symbol, qty):
        return f"{int(qty)}"

    def price_to_precision(self, symbol, price):
        return f"{price:.10f}"

    def create_market_buy_order_with_cost(self, symbol, cost, params=None):
        qty = cost / self.price
        return {"status": "closed", "filled": qty, "cost": cost}

    def create_market_sell_order(self, symbol, qty, params=None):
        self.sells.append(qty)
        return {"status": "closed", "filled": qty, "cost": qty * self.price}

    def fetch_open_orders(self, symbol):
        return list(self.open_orders)

    def cancel_order(self, oid, symbol):
        self.open_orders = [o for o in self.open_orders if o["id"] != oid]

    def create_order(self, symbol, type, side, amount, price=None, params=None):
        self.orders.append({"type": type, "side": side, "amount": amount, "price": price,
                            "params": params})
        self.open_orders.append({"id": f"o{len(self.orders)}", "side": side, "type": type,
                                 "amount": float(amount), "remaining": float(amount),
                                 "price": price, "stopPrice": (params or {}).get("stopPrice"),
                                 "clientOrderId": (params or {}).get("newClientOrderId")})
        return {"id": f"o{len(self.orders)}", "status": "open", "type": type, "side": "sell", "amount": float(amount), "remaining": float(amount), "price": price, "stopPrice": (params or {}).get("stopPrice")}


class ParseOpen(unittest.TestCase):
    def test_forms(self):
        self.assertEqual(ss.parse_open(["pepe", "8"]),
                         ("PEPE", 8.0, config.SPEC_DEFAULT_STOP_PCT, None))
        self.assertEqual(ss.parse_open(["PEPE", "$8", "stop", "30", "tp", "50%"]),
                         ("PEPE", 8.0, 0.30, 0.50))
        self.assertEqual(ss.parse_open(["PEPE", "8", "nostop", "tp", "100"]),
                         ("PEPE", 8.0, None, 1.0))

    def test_errors(self):
        for args, msg in ((["PEPE"], "usage"), (["PEPE", "x"], "dollar"),
                          (["PEPE", "8", "stop", "150"], "between"),
                          (["PEPE", "8", "moon"], "don't understand")):
            with self.assertRaisesRegex(ValueError, msg):
                ss.parse_open(args)


class CheckOpen(StoreCase):
    def check(self, base="PEPE", usd=8.0, stop=0.25, tp=None, ex=None, core=200.0, usdt=100.0):
        return ss.check_open(ex or FakeEx(), base, usd, stop, tp, core, usdt)

    def test_a_good_trade_passes_with_a_market_stop(self):
        plan = self.check()
        self.assertEqual((plan.symbol, plan.usd, plan.stop_type), (PEPE, 8.0, "STOP_LOSS"))
        self.assertAlmostEqual(plan.room_after, 12.0)
        self.assertEqual(plan.warnings, [])

    def test_refusals(self):
        cases = [
            ({"base": "USDC"}, "can't be spec-traded"),
            ({"base": "BTCUP"}, "can't be spec-traded"),
            ({"base": "BTC"}, "core coin"),
            ({"base": "NOPE"}, "isn't a trading"),
            ({"usd": 25.0}, "over the sleeve's room"),
            ({"usd": 5.0}, "minimum spec trade"),
            ({"usdt": 5.0}, "not enough spendable USDT"),
        ]
        for kw, msg in cases:
            with self.subTest(kw=kw), self.assertRaisesRegex(ValueError, msg):
                self.check(**kw)

    def test_sleeve_off_without_a_budget(self):
        with mock.patch.object(rs, "_overrides", {}):
            with self.assertRaisesRegex(ValueError, "sleeve is off"):
                self.check()

    def test_core_position_in_the_coin_blocks_it(self):
        with mock.patch("database.get_position",
                        return_value={"qty": 1.0, "cost": 5.0, "avg_entry": 5.0}):
            with self.assertRaisesRegex(ValueError, "core strategy holds"):
                self.check()

    def test_warnings_you_decide_on(self):
        plan = self.check(base="THIN", ex=FakeEx(qv=50_000))
        self.assertEqual(plan.stop_type, "STOP_LOSS_LIMIT")
        joined = " ".join(plan.warnings)
        self.assertIn("thin market", joined)
        self.assertIn("only allows stop-limit", joined)
        self.assertIn("no stop", " ".join(self.check(stop=None).warnings))

    def test_percent_budget_follows_the_core_portfolio_and_its_ceiling(self):
        with mock.patch.object(rs, "_overrides", {"spec_budget_pct": 0.10}):
            self.assertAlmostEqual(self.check(core=200.0).budget, 20.0)
            self.assertAlmostEqual(self.check(core=100.0, usd=6.0).budget, 10.0)
        with mock.patch.object(rs, "_overrides", {"spec_budget_usd": 500.0}):
            self.assertAlmostEqual(self.check(core=200.0).budget,
                                   config.RISK_CEILINGS["spec_budget_pct"] * 200.0)


class Room(StoreCase):
    def test_losses_shrink_room_gains_dont_extend_it(self):
        ss.record_open(PEPE, 800_000, 8.0, 0.25, None)
        self.assertAlmostEqual(ss.room(20.0, ss.load()), 12.0)
        ss.record_close(PEPE, 2.0)                       # −$6
        self.assertAlmostEqual(ss.room(20.0, ss.load()), 14.0)
        ss.record_open(PEPE, 800_000, 8.0, 0.25, None)
        ss.record_close(PEPE, 30.0)                      # +$22 → net +$16
        self.assertAlmostEqual(ss.room(20.0, ss.load()), 20.0)

    def test_reset_forgets_losses(self):
        ss.record_open(PEPE, 1, 8.0, None, None)
        ss.record_close(PEPE, 0.0)
        self.assertAlmostEqual(ss.reset_losses(), -8.0)
        self.assertAlmostEqual(ss.room(20.0, ss.load()), 20.0)


def full(usdt=180.0, pepe_qty=0.0, pepe_px=0.00001, btc_usd=0.0):
    pepe_val = pepe_qty * pepe_px
    total = usdt + pepe_val + btc_usd
    return {"usdt": usdt, "usdt_total": usdt, "total_usd": total,
            "total_crypto_usd": pepe_val + btc_usd,
            "crypto_alloc_pct": (pepe_val + btc_usd) / total * 100,
            "holdings": {"BTC": {"amount": btc_usd / 1e5, "price": 1e5, "usd_value": btc_usd},
                         "PEPE": {"amount": pepe_qty, "price": pepe_px, "usd_value": pepe_val}}}


class CoreView(unittest.TestCase):
    def state(self, qty=2_000_000, cost=20.0, realised=0.0):
        return {"positions": {PEPE: {"qty": qty, "cost": cost}}, "realised_pnl": realised}

    def test_a_spec_buy_does_not_look_like_a_core_loss(self):
        before = ss.core_view(full(usdt=200.0), {"positions": {}, "realised_pnl": 0.0})
        after = ss.core_view(full(usdt=180.0, pepe_qty=2_000_000), self.state())
        self.assertAlmostEqual(before["total_usd"], 200.0)
        self.assertAlmostEqual(after["total_usd"], 200.0)

    def test_spec_losses_stay_out_of_the_breaker_total(self):
        crashed = ss.core_view(full(usdt=180.0, pepe_qty=2_000_000, pepe_px=0.000002),
                               self.state())                         # worth $4, cost $20
        self.assertAlmostEqual(crashed["total_usd"], 200.0)
        self.assertAlmostEqual(crashed["spec"]["pnl"], -16.0)
        self.assertAlmostEqual(crashed["gross_total_usd"], 184.0)    # the account, honestly

    def test_realised_spec_losses_stay_out_too(self):
        # sold for $4 → USDT 184, ledger empty, realised −16
        v = ss.core_view(full(usdt=184.0), {"positions": {}, "realised_pnl": -16.0})
        self.assertAlmostEqual(v["total_usd"], 200.0)

    def test_spec_coins_leave_core_holdings_and_caps(self):
        v = ss.core_view(full(usdt=150.0, pepe_qty=2_000_000, btc_usd=30.0), self.state())
        self.assertNotIn("PEPE", v["holdings"])
        self.assertAlmostEqual(v["total_crypto_usd"], 30.0)
        self.assertAlmostEqual(v["crypto_alloc_pct"], 15.0)

    def test_coins_held_outside_the_sleeve_stay_core(self):
        v = ss.core_view(full(usdt=180.0, pepe_qty=3_000_000), self.state())  # 1M extra
        self.assertAlmostEqual(v["holdings"]["PEPE"]["amount"], 1_000_000)


class SpecBuyOrders(unittest.TestCase):
    def test_market_stop_where_the_pair_allows_it(self):
        ex = FakeEx(price=0.00001)
        r = executor.spec_buy(ex, PEPE, 8.0, 0.00001, 0.25, "STOP_LOSS")
        self.assertTrue(r["success"] and r["stop_protected"])
        stop = ex.orders[-1]
        self.assertEqual((stop["type"], stop["side"], stop["price"]), ("STOP_LOSS", "sell", None))
        self.assertAlmostEqual(float(stop["params"]["stopPrice"]), 0.0000075)

    def test_stop_limit_fallback_uses_the_wider_gap(self):
        ex = FakeEx(price=0.00001)
        executor.spec_buy(ex, PEPE, 8.0, 0.00001, 0.25, "STOP_LOSS_LIMIT")
        stop = ex.orders[-1]
        self.assertAlmostEqual(stop["price"], 0.0000075 * (1 - config.SPEC_STOP_LIMIT_GAP))

    def test_nostop_places_no_order(self):
        ex = FakeEx()
        r = executor.spec_buy(ex, PEPE, 8.0, 0.00001, None, None)
        self.assertTrue(r["stop_protected"])
        self.assertEqual(ex.orders, [])


class Flows(StoreCase):
    def setUp(self):
        super().setUp()
        self.said, self.events = [], []
        self.ex = FakeEx(balance={"USDT": {"free": 100.0, "total": 100.0}})

        async def say(text):
            self.said.append(text)

        async def nothing(*a, **k):
            return None

        core = ss.core_view(full(usdt=100.0), {"positions": {}, "realised_pnl": 0.0})
        self.more = [
            mock.patch.multiple(main, exchange=self.ex, _say=say, bot_active=True,
                                _check_execution_health=nothing, _warn_if_unprotected=nothing,
                                _core_portfolio=lambda: core),
            mock.patch.object(main.db, "log_event",
                              side_effect=lambda *a, **k: self.events.append(a)),
            mock.patch.object(main.db, "log_trade"),
        ]
        for p in self.more:
            p.start()

    def tearDown(self):
        for p in reversed(self.more):
            p.stop()
        super().tearDown()

    def approve(self, answer):
        async def ask(text, usd, timeout=300):
            self.asked = text
            return answer
        return mock.patch.object(main, "_ask_approval", ask)

    def test_approved_open_buys_records_and_skips_core_trade_log(self):
        with self.approve(True):
            asyncio.run(main._spec_open_flow("PEPE", 8.0, 0.25, 0.5))
        pos = ss.load()["positions"][PEPE]
        self.assertAlmostEqual(pos["cost"], 8.0, places=3)
        self.assertEqual((pos["stop_pct"], pos["tp_pct"]), (0.25, 0.5))
        main.db.log_trade.assert_not_called()      # Kelly/attribution stay core-only
        self.assertEqual(self.events[-1][0], "spec_trade")
        self.assertIn("SPECULATIVE TRADE", self.asked)
        self.assertIn("Stop −25% placed", self.said[-1])

    def test_rejected_open_does_nothing(self):
        with self.approve(False), mock.patch.object(executor, "spec_buy") as buy:
            asyncio.run(main._spec_open_flow("PEPE", 8.0, 0.25, None))
        buy.assert_not_called()
        self.assertEqual(ss.load()["positions"], {})

    def test_refusal_is_explained_without_asking(self):
        with self.approve(True), mock.patch.object(executor, "spec_buy") as buy:
            asyncio.run(main._spec_open_flow("BTC", 8.0, 0.25, None))
        buy.assert_not_called()
        self.assertIn("core coin", self.said[-1])

    # ── audit fixes (2026-12-14) ──

    def test_a_stopped_bot_refuses_a_spec_open_before_asking(self):
        with mock.patch.object(main, "bot_active", False), self.approve(True), \
             mock.patch.object(executor, "spec_buy") as buy:
            asyncio.run(main._spec_open_flow("PEPE", 8.0, 0.25, None))
        buy.assert_not_called()
        self.assertIn("stopped", self.said[-1])

    def test_a_stop_while_you_decide_cancels_the_buy(self):
        async def ask_then_stop(text, usd, timeout=300):
            main.bot_active = False          # /stop or a breaker during the prompt
            return True
        with mock.patch.object(main, "_ask_approval", ask_then_stop), \
             mock.patch.object(executor, "spec_buy") as buy:
            asyncio.run(main._spec_open_flow("PEPE", 8.0, 0.25, None))
        buy.assert_not_called()
        self.assertIn("not bought", self.said[-1])

    # ── re-audit (2026-12-14) ──

    def test_a_stop_during_the_recheck_cancels_the_buy(self):
        """The halt was checked, then the fresh price/balance check awaited:
        a /stop in that window still bought."""
        real = main.spec_sleeve.check_open
        calls = []

        def check_then_stop(*a, **k):
            calls.append(1)
            if len(calls) == 2:              # the post-approval re-check
                main.bot_active = False
            return real(*a, **k)
        with self.approve(True), \
             mock.patch.object(main.spec_sleeve, "check_open", check_then_stop), \
             mock.patch.object(executor, "spec_buy") as buy:
            asyncio.run(main._spec_open_flow("PEPE", 8.0, 0.25, None))
        buy.assert_not_called()
        self.assertIn("not bought", self.said[-1])

    def test_an_approval_from_before_a_stop_and_start_is_void(self):
        async def ask_across_restart(text, usd, timeout=300):
            main._session_id += 1            # /stop, then /start: running again
            return True
        with mock.patch.object(main, "_ask_approval", ask_across_restart), \
             mock.patch.object(main, "_session_id", 7), \
             mock.patch.object(executor, "spec_buy") as buy:
            asyncio.run(main._spec_open_flow("PEPE", 8.0, 0.25, None))
        buy.assert_not_called()

    def test_closing_rechecks_price_after_you_approve(self):
        ss.record_open(PEPE, 2_000_000, 20.0, 0.25, None)
        pos = ss.load()["positions"][PEPE]
        asked = self.ex.price
        self.ex.price = asked * 0.95                 # 5% lower by the time you press
        asyncio.run(main._spec_sell(PEPE, pos, 2_000_000, asked, "closed by you", approved=True))
        self.assertIn(PEPE, ss.load()["positions"])  # not sold
        self.assertIn("price moved", self.said[-1])

    def test_closing_refuses_if_the_position_changed(self):
        ss.record_open(PEPE, 2_000_000, 20.0, 0.25, None)
        pos = dict(ss.load()["positions"][PEPE])
        ss.record_open(PEPE, 1_000_000, 10.0, 0.25, None)   # added to meanwhile
        asyncio.run(main._spec_sell(PEPE, pos, 2_000_000, self.ex.price, "closed by you",
                                    approved=True))
        self.assertEqual(ss.load()["positions"][PEPE]["qty"], 3_000_000)
        self.assertIn("position changed", self.said[-1])

    def test_two_approvals_cannot_spend_the_same_room(self):
        async def both():           # $20 budget: room for one $12 buy, not two
            await asyncio.gather(main._spec_open_flow("PEPE", 12.0, 0.25, None),
                                 main._spec_open_flow("PEPE", 12.0, 0.25, None))
        with self.approve(True):
            asyncio.run(both())
        self.assertAlmostEqual(ss.load()["positions"][PEPE]["cost"], 12.0, places=3)
        self.assertTrue(any("room" in s for s in self.said), self.said)

    def test_adding_to_a_position_protects_all_of_it(self):
        ss.record_open(PEPE, 800_000, 8.0, 0.25, None)
        self.ex.balance = {"USDT": {"free": 100.0, "total": 100.0},
                           "PEPE": {"free": 0, "used": 800_000, "total": 1_600_000}}
        with self.approve(True):
            asyncio.run(main._spec_open_flow("PEPE", 8.0, 0.25, None))
        self.assertEqual(float(self.ex.orders[-1]["amount"]), 1_600_000)   # was 800,000

    def test_a_partly_filled_close_keeps_the_rest_in_the_sleeve(self):
        ss.record_open(PEPE, 2_000_000, 20.0, 0.25, None)
        self.ex.open_orders = [{"id": "s1", "clientOrderId": "cbot-sl-1", "side": "sell",
                                "amount": 2_000_000, "remaining": 2_000_000,
                                "stopPrice": 0.0000075, "price": 0.0000072,
                                "info": {"type": "STOP_LOSS_LIMIT"}}]
        self.ex.create_market_sell_order = lambda sym, qty, params=None: {
            "status": "closed", "filled": qty / 2, "cost": qty / 2 * self.ex.price}
        self.ex.balance = {**self.ex.balance, "PEPE": {"total": 1_000_000, "free": 1_000_000}}
        pos = ss.load()["positions"][PEPE]
        asyncio.run(main._spec_sell(PEPE, pos, 2_000_000, self.ex.price, "test"))
        left = ss.load()["positions"][PEPE]
        self.assertEqual((left["qty"], round(left["cost"], 6)), (1_000_000, 10.0))
        self.assertEqual(float(self.ex.orders[-1]["amount"]), 1_000_000)   # stop back on the rest
        self.assertIn("Only part filled", self.said[-1])

    def test_take_profit_you_set_sells_without_asking(self):
        ss.record_open(PEPE, 800_000, 8.0, 0.25, 0.5)
        self.ex.price = 0.000016                     # +60%
        self.ex.balance = {"PEPE": {"free": 0, "used": 800_000, "total": 800_000}}
        with self.approve(False):
            asyncio.run(main._manage_spec_positions())
        self.assertEqual(self.ex.sells, [800_000])
        self.assertEqual(ss.load()["positions"], {})
        self.assertAlmostEqual(ss.load()["realised_pnl"], 12.8 - 8.0)

    def test_position_closed_by_its_stop_is_booked(self):
        ss.record_open(PEPE, 800_000, 8.0, 0.25, None)
        self.ex.balance = {"PEPE": {"free": 0, "used": 0, "total": 0}}
        self.ex.fetch_my_trades = lambda sym, since=None: [{"side": "sell", "cost": 5.9}]
        asyncio.run(main._manage_spec_positions())
        self.assertEqual(ss.load()["positions"], {})
        self.assertAlmostEqual(ss.load()["realised_pnl"], 5.9 - 8.0)
        self.assertIn("closed on the exchange", self.said[-1])

    def test_close_asks_then_sells(self):
        ss.record_open(PEPE, 800_000, 8.0, None, None)
        self.ex.balance = {"PEPE": {"free": 800_000, "total": 800_000}}
        with self.approve(True):
            asyncio.run(main._spec_close_flow("pepe"))
        self.assertEqual(self.ex.sells, [800_000])
        self.assertIn("SELL SPEC POSITION", self.asked)
        self.assertEqual(ss.load()["positions"], {})


class CommandDoesNotBlockTheUpdateLoop(StoreCase):
    def test_open_returns_while_approval_is_still_pending(self):
        started = []

        async def slow_flow(*a):
            started.append(a)
            await asyncio.sleep(3600)          # would deadlock if awaited in the handler

        update = SimpleNamespace(effective_chat=SimpleNamespace(id=111),
                                 effective_user=SimpleNamespace(id=111),
                                 effective_message=SimpleNamespace(reply_text=mock.AsyncMock()))

        async def scenario():
            await asyncio.wait_for(main.cmd_spec(update, SimpleNamespace(args=["PEPE", "8"])), 1)
            await asyncio.sleep(0)
            for t in list(main._bg_tasks):
                t.cancel()

        with mock.patch.multiple(config, TELEGRAM_CHAT_ID="111", TELEGRAM_ALLOWED_USER_IDS=set()), \
             mock.patch.object(main, "_spec_open_flow", slow_flow):
            asyncio.run(scenario())
        self.assertEqual(started, [("PEPE", 8.0, config.SPEC_DEFAULT_STOP_PCT, None)])


class BudgetSetting(StoreCase):
    def test_dollars_or_percent(self):
        self.assertEqual(rs.set_value(["spec_budget"], "$15")[2], "$15.00")
        self.assertAlmostEqual(rs.spec_budget(200.0), 15.0)
        self.assertEqual(rs.set_value(["spec_budget"], "10%")[2], "10% of portfolio")
        self.assertAlmostEqual(rs.spec_budget(300.0), 30.0)
        self.assertEqual(json.loads(self.store[rs.STATE_KEY]), {"spec_budget_pct": 0.10})

    def test_ambiguous_or_over_ceiling_is_refused(self):
        with self.assertRaisesRegex(ValueError, r"say \$20"):
            rs.set_value(["spec_budget"], "20")
        with self.assertRaisesRegex(ValueError, "RISK_CEILINGS"):
            rs.set_value(["spec_budget"], "40%")


if __name__ == "__main__":
    unittest.main()
