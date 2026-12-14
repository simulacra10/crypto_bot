"""
Order outcomes and recovery (re-audits of 2026-12-14).

Every market order is journaled before its first side effect — for a sell,
before its stop is cancelled — and its entry is deleted only in the same
transaction that books its fill. An entry left over (a crash, a database
error, an outcome the exchange wouldn't confirm) is settled before trading
starts: looked up, its stop put back, booked exactly once. Until it is,
neither boot nor /start trades.

    venv/bin/python -m unittest tests.test_order_outcomes -v
"""
import asyncio
import contextlib
import threading
import unittest
from unittest import mock

import ccxt

import account
import config
import executor
import main
import risk_manager
import spec_sleeve as ss

ETH = "ETH/USDT"


class Ex:
    """A spot account with one ETH position and its resting stop."""

    def __init__(self):
        self.eth, self.usdt, self.price = 1.0, 100.0, 2500.0
        self.log: list[tuple] = []        # side effects, in order
        self.sent: list[dict] = []        # params of each market order
        self.book: dict[str, dict] = {}   # cid → order, as the exchange knows it
        self.on_send = None               # raised after (or instead of) executing
        self.execute = True
        self.reply = None                 # replace the reply: dict of fields
        self.lookup_status = None         # what a lookup reports as status
        self.lookup_error = None
        self.stops = [{"id": "s1", "clientOrderId": "cbot-sl-1", "side": "sell",
                       "type": "STOP_LOSS_LIMIT", "amount": 1.0, "remaining": 1.0,
                       "stopPrice": 2000.0, "price": 1990.0}]
        self.placed: list[dict] = []
        self.cancel_error = None          # cancel_order raises this…
        self.cancel_went_through = True   # …after cancelling anyway (a lost reply)
        self.stop_lookup = None           # fetch_order by id: status, or an exception
        self.reject_stops = False
        self.fill_ratio = 1.0             # how much of a market order fills
        self.markets = {ETH: {"limits": {"amount": {"min": 0.0001}, "cost": {"min": 5.0}},
                              "info": {"orderTypes": ["MARKET", "STOP_LOSS_LIMIT"]}}}

    def amount_to_precision(self, s, q):
        return f"{q:.4f}"

    def price_to_precision(self, s, p):
        return f"{p:.2f}"

    def fetch_open_orders(self, s):
        return list(self.stops)

    def cancel_order(self, oid, s):
        self.log.append(("cancel", oid))
        if self.cancel_error and not self.cancel_went_through:
            raise self.cancel_error
        self.stops = [o for o in self.stops if o["id"] != oid]
        if self.cancel_error:
            raise self.cancel_error

    def create_order(self, symbol, type, side, amount, price=None, params=None):
        params = params or {}
        if self.reject_stops:
            raise ccxt.InvalidOrder("-2010 Stop price would trigger immediately")
        o = {"id": f"n{len(self.placed)}", "status": "open",
             "clientOrderId": params.get("newClientOrderId"),
             "side": side, "amount": amount, "remaining": amount, "type": type,
             "stopPrice": params.get("stopPrice"), "price": price}
        self.placed.append(o)
        self.stops.append(o)
        self.log.append(("stop", amount))
        return o

    def fetch_balance(self):
        return {"ETH": {"free": self.eth, "total": self.eth},
                "USDT": {"free": self.usdt, "total": self.usdt}}

    def fetch_ticker(self, s):
        return {"last": self.price}

    def fetch_my_trades(self, symbol, since=None, limit=None, params=None):
        return []

    def _fill(self, side, qty, params):
        self.sent.append(params or {})
        self.log.append(("send", side))
        cid = (params or {}).get("newClientOrderId")
        qty *= self.fill_ratio
        if self.execute:
            sign = 1 if side == "buy" else -1
            self.eth += sign * qty
            self.usdt -= sign * qty * self.price
            self.book[cid] = {"id": f"x{len(self.book)}", "clientOrderId": cid,
                              "side": side, "status": "closed", "filled": qty,
                              "cost": qty * self.price}
        if self.on_send:
            raise self.on_send
        if self.reply is not None:
            return {"id": "x", "side": side, **self.reply}
        return dict(self.book[cid])

    def create_market_sell_order(self, symbol, qty, params=None):
        return self._fill("sell", qty, params)

    def create_market_buy_order_with_cost(self, symbol, cost, params=None):
        return self._fill("buy", cost / self.price, params)

    def fetch_order(self, oid, symbol, params=None):
        if oid is not None:                       # a stop, by its order id
            if isinstance(self.stop_lookup, Exception):
                raise self.stop_lookup
            if self.stop_lookup is None:          # a resting stop, as it is
                return next(dict(o, status="open") for o in self.stops if o["id"] == oid)
            return {"id": oid, "status": self.stop_lookup}
        if self.lookup_error:
            raise self.lookup_error
        cid = (params or {}).get("origClientOrderId")
        if cid not in self.book:
            raise ccxt.OrderNotFound(f"no order {cid}")
        out = dict(self.book[cid])
        if self.lookup_status:
            out["status"] = self.lookup_status
        return out


class LoggingJournal(executor.MemoryJournal):
    def __init__(self, log):
        super().__init__()
        self.log = log

    def put(self, cid, entry):
        self.log.append(("journal", cid))
        super().put(cid, entry)


class Executor(unittest.TestCase):
    def setUp(self):
        self.ex = Ex()
        executor.JOURNAL = LoggingJournal(self.ex.log)

    def sell(self, guard=None):
        return executor.take_profit_sell(self.ex, ETH, 1.0, 2000.0, 2500.0, guard=guard)

    def entries(self):
        return executor.JOURNAL.all()

    # finding 4: journal before the stop comes off
    def test_the_sell_is_journaled_with_its_stop_before_the_stop_is_cancelled(self):
        r = self.sell()
        self.assertTrue(r["success"])
        kinds = [e[0] for e in self.ex.log]
        self.assertEqual(kinds[:3], ["journal", "cancel", "send"])
        entry = self.entries()[r["journal_id"]]
        self.assertEqual(entry["protect"][0]["stopPrice"], 2000.0)
        self.assertEqual(entry["book"], "core")

    def test_if_the_journal_cant_be_written_nothing_is_touched(self):
        def broken(cid, entry):
            raise RuntimeError("database down")
        executor.JOURNAL.put = broken
        r = self.sell()
        self.assertFalse(r["success"])
        self.assertFalse(r["submitted"])
        self.assertEqual(self.ex.log, [], "no stop cancelled, no order sent")

    # finding 1: the entry outlives the fill until it's booked
    def test_a_fill_stays_journaled_until_it_is_booked(self):
        r = self.sell()
        self.assertIn(r["journal_id"], self.entries())

    def test_a_fill_that_is_not_final_is_not_accepted(self):
        self.ex.reply = {"status": "open", "filled": 0.4, "cost": 1000.0}
        self.ex.lookup_status = "open"
        r = self.sell()
        self.assertFalse(r["success"])
        self.assertIn(r["outcome_unknown"], self.entries(), "kept for recovery")

    def test_a_partial_reply_is_followed_to_its_final_fill(self):
        self.ex.reply = {"status": "open", "filled": 0.4, "cost": 1000.0}
        r = self.sell()                          # the lookup finds it closed, all sold
        self.assertTrue(r["success"])
        self.assertEqual(r["btc_amount"], 1.0)

    def test_a_timeout_after_the_order_executed_books_the_real_fill(self):
        self.ex.on_send = ccxt.RequestTimeout("read timed out")
        r = self.sell()
        self.assertTrue(r["success"], r)
        self.assertEqual(r["btc_amount"], 1.0)
        self.assertEqual(self.ex.placed, [], "no stop over coins that are gone")

    def test_an_order_that_never_arrived_restores_the_stop_and_closes_its_entry(self):
        self.ex.execute = False
        self.ex.on_send = ccxt.NetworkError("connection reset")
        r = self.sell()
        self.assertFalse(r["success"])
        self.assertNotIn("outcome_unknown", r)
        self.assertEqual(len(self.ex.placed), 1, "still held: the stop comes back")
        self.assertEqual(self.entries(), {})

    def test_unknown_when_the_lookup_fails_too(self):
        self.ex.on_send = ccxt.ExchangeNotAvailable("503")
        self.ex.lookup_error = ccxt.NetworkError("still down")
        r = self.sell()
        self.assertFalse(r["success"])
        self.assertIn(r["outcome_unknown"], self.entries())
        self.assertEqual(self.ex.placed, [], "nothing held any more: no stop restored")

    def test_a_rejection_is_not_looked_up(self):
        self.ex.execute = False
        self.ex.on_send = ccxt.InsufficientFunds("-2010")
        self.ex.lookup_error = AssertionError("looked up a rejected order")
        r = self.sell()
        self.assertFalse(r["success"])
        self.assertEqual(self.entries(), {})

    # finding 3: the halt is checked in the worker, at the order
    def test_a_stop_after_the_flow_checked_still_stops_the_order(self):
        calls = []

        def guard():                  # running when the flow checked; /stop lands after
            calls.append(1)
            return len(calls) == 1
        r = self.sell(guard)
        self.assertFalse(r["success"])
        self.assertFalse(r["submitted"])
        self.assertNotIn(("send", "sell"), self.ex.log)
        self.assertEqual(len(self.ex.placed), 1, "the stop it released is put back")
        self.assertEqual(self.entries(), {})

    def test_a_stopped_bot_touches_nothing(self):
        r = self.sell(lambda: False)
        self.assertFalse(r["submitted"])
        self.assertEqual(self.ex.log, [])

    def test_a_buy_journals_what_recovery_needs(self):
        r = executor.spec_buy(self.ex, ETH, 50.0, 2500.0, 0.2, "STOP_LOSS_LIMIT",
                              tp_pct=0.5)
        entry = self.entries()[r["journal_id"]]
        self.assertEqual((entry["book"], entry["stop_pct"], entry["tp_pct"]),
                         ("spec", 0.2, 0.5))


class Harness(unittest.TestCase):
    """main with a fake exchange, an in-memory bot_state and recorded writes."""

    def setUp(self):
        self.ex = Ex()
        self.state, self.halts, self.said = {}, [], []
        self.positions, self.trades = [], []

        async def say(text, *a, **k):
            self.said.append(text)
        for p in (mock.patch.multiple(main, exchange=self.ex, _say=say, notify=say,
                                      bot_active=True),
                  mock.patch.object(main, "_persist_halt",
                                    lambda r: self.halts.append(r) or True),
                  mock.patch.object(main.db, "log_event"),
                  mock.patch.object(main.db, "get_state", lambda k: self.state.get(k)),
                  mock.patch.object(main.db, "set_state",
                                    lambda k, v: self.state.__setitem__(k, v)),
                  mock.patch.object(main.db, "update_position",
                                    lambda *a: self.positions.append(a)),
                  mock.patch.object(main.db, "log_trade",
                                    lambda *a: self.trades.append(a) or "1")):
            p.start()
            self.addCleanup(p.stop)

    def journal(self, cid, **entry):
        executor.JOURNAL.put(cid, {"symbol": ETH, "ts": 0, "price": 2500.0, **entry})

    def executed(self, cid, side, qty):
        self.ex.book[cid] = {"id": "x9", "clientOrderId": cid, "side": side,
                             "status": "closed", "filled": qty, "cost": qty * 2500.0}


class Dispatch(Harness):
    def test_the_fill_and_its_entry_go_together(self):
        def call():
            return executor.take_profit_sell(self.ex, ETH, 1.0, 2000.0, 2500.0)
        r = asyncio.run(main._dispatch(call, lambda r: main.db.update_position(
            ETH, "sell", r["btc_amount"], r["amount_usd"])))
        self.assertEqual(len(self.positions), 1)
        self.assertEqual(executor.JOURNAL.all(), {})
        self.assertTrue(r["success"])

    def test_a_fill_that_cant_be_recorded_stays_journaled_and_halts(self):
        def call():
            return executor.take_profit_sell(self.ex, ETH, 1.0, 2000.0, 2500.0)

        def broken(r):
            raise RuntimeError("database down")

        @contextlib.contextmanager
        def transaction():           # what database.atomic does: all or nothing
            saved = executor.JOURNAL.all()
            try:
                yield
            except Exception:
                executor.JOURNAL._entries = saved
                raise
        with mock.patch.object(main.db, "atomic", transaction), \
             self.assertRaises(main.BookingFailed):
            asyncio.run(main._dispatch(call, broken))
        self.assertEqual(len(executor.JOURNAL.all()), 1)
        self.assertFalse(main.bot_active)
        self.assertTrue(self.halts)

    def test_a_fill_already_booked_by_recovery_is_not_booked_again(self):
        def call():
            r = executor.take_profit_sell(self.ex, ETH, 1.0, 2000.0, 2500.0)
            executor.JOURNAL.drop(r["journal_id"])      # recovery got there first
            return r
        booked = []
        asyncio.run(main._dispatch(call, booked.append))
        self.assertEqual(booked, [])

    def test_a_stop_that_cancels_the_flow_does_not_lose_the_fill(self):
        """/stop cancels the cycle while the order is out: before, the worker
        filled it and nothing recorded it."""
        release, booked = threading.Event(), []

        def call():
            release.wait(5)
            return executor.take_profit_sell(self.ex, ETH, 1.0, 2000.0, 2500.0)

        async def scenario():
            flow = asyncio.ensure_future(main._dispatch(call, booked.append))
            await asyncio.sleep(0.05)
            flow.cancel()                             # /stop cancels the cycle
            release.set()
            await asyncio.gather(*main._inflight, return_exceptions=True)
            return flow
        flow = asyncio.run(scenario())
        self.assertTrue(flow.cancelled())
        self.assertEqual(len(booked), 1, "booked although the flow was cancelled")
        self.assertEqual(executor.JOURNAL.all(), {})


class Recovery(Harness):
    def test_a_fill_found_after_a_crash_is_booked_once(self):
        self.journal("cbot-buy-a", side="buy", book="core", cost=50.0, stop_price=2300.0)
        self.executed("cbot-buy-a", "buy", 0.02)
        self.ex.stops = []                          # crashed before its stop went on
        self.assertIsNone(asyncio.run(main._settle_orders()))
        self.assertEqual(self.positions, [(ETH, "buy", 0.02, 50.0)])
        self.assertEqual(len(self.trades), 1)
        self.assertEqual(executor.JOURNAL.all(), {})
        self.assertEqual(len(self.ex.placed), 1, "its stop is placed")
        self.assertIsNone(asyncio.run(main._settle_orders()))
        self.assertEqual(len(self.positions), 1, "not booked twice")

    def test_a_spec_buy_is_booked_into_the_sleeve_with_its_exits(self):
        self.journal("cbot-buy-b", side="buy", book="spec", cost=50.0, stop_pct=0.2,
                     stop_type="STOP_LOSS_LIMIT", tp_pct=0.5)
        self.executed("cbot-buy-b", "buy", 0.02)
        asyncio.run(main._settle_orders())
        pos = ss.load()["positions"][ETH]
        self.assertEqual((pos["qty"], pos["stop_pct"], pos["tp_pct"]), (0.02, 0.2, 0.5))
        self.assertEqual(self.positions, [], "not in the core ledger")

    def test_a_crash_between_cancelling_the_stop_and_selling_puts_the_stop_back(self):
        self.journal("cbot-sell-c", side="sell", book="core", qty=1.0,
                     protect=executor._protect_list(self.ex.stops))
        self.ex.stops = []                          # cancelled; the sell never went out
        self.assertIsNone(asyncio.run(main._settle_orders()))
        self.assertEqual(len(self.ex.placed), 1)
        self.assertEqual(self.positions, [])
        self.assertEqual(executor.JOURNAL.all(), {})

    def test_an_order_that_cant_be_checked_keeps_its_entry_and_trading_off(self):
        self.journal("cbot-sell-d", side="sell", book="core", qty=1.0, protect=[])
        self.ex.lookup_error = ccxt.NetworkError("down")
        refusal = asyncio.run(main._settle_orders())
        self.assertIn("cbot-sell-d", refusal)
        self.assertIn("cbot-sell-d", executor.JOURNAL.all(), "never erased")
        self.assertTrue(self.halts)

    def test_the_entry_survives_a_halt_that_cant_be_saved(self):
        """Before: the record was erased first, then the halt write failed."""
        self.journal("cbot-sell-e", side="sell", book="core", qty=1.0, protect=[])
        self.ex.lookup_error = ccxt.NetworkError("down")
        with mock.patch.object(main, "_persist_halt", lambda r: False):
            self.assertIsNotNone(asyncio.run(main._settle_orders()))
        self.assertIn("cbot-sell-e", executor.JOURNAL.all())
        self.assertIsNotNone(asyncio.run(main._settle_orders()),
                             "the entry alone still blocks the next start")

    def test_an_order_still_open_is_not_settled(self):
        self.journal("cbot-buy-f", side="buy", book="core", cost=50.0)
        self.executed("cbot-buy-f", "buy", 0.01)
        self.ex.lookup_status = "open"
        self.assertIsNotNone(asyncio.run(main._settle_orders()))
        self.assertEqual(self.positions, [])

    def test_start_refuses_and_keeps_the_halt_while_an_order_is_unsettled(self):
        self.journal("cbot-sell-g", side="sell", book="core", qty=1.0, protect=[])
        self.ex.lookup_error = ccxt.NetworkError("down")
        self.state["halted"] = "order outcome unknown"
        replies = []

        class Msg:
            async def reply_text(self, text, **k):
                replies.append(text)
        update = mock.Mock(effective_message=Msg())
        with mock.patch.multiple(main, bot_active=False, _auth=lambda u: True), \
             mock.patch.object(main.db, "clear_state") as clear, \
             mock.patch.object(main, "_start_trading") as start:
            asyncio.run(main.cmd_start(update, None))
        start.assert_not_called()
        clear.assert_not_called()
        self.assertIn("Not started", replies[0])

    def test_boot_does_not_auto_start_while_an_order_is_unsettled(self):
        self.journal("cbot-sell-h", side="sell", book="core", qty=1.0, protect=[])
        self.ex.lookup_error = ccxt.NetworkError("down")
        app = mock.Mock()
        app.bot.send_message = mock.AsyncMock()
        with mock.patch.multiple(main, bot_active=False), \
             mock.patch.object(main, "_start_trading") as start:
            asyncio.run(main._post_init(app))
        start.assert_not_called()


class BotHalts(Harness):
    def test_spec_sell_with_unknown_outcome(self):
        self.ex.on_send = ccxt.RequestTimeout("timed out")
        self.ex.lookup_error = ccxt.NetworkError("down")
        ss.record_open(ETH, 1.0, 2000.0, 0.2, "STOP_LOSS_LIMIT")
        before = ss.load()["positions"][ETH]
        asyncio.run(main._spec_sell(ETH, dict(before), 1.0, 2500.0, "test"))
        self.assertEqual(ss.load()["positions"][ETH], before, "ledger untouched")
        self.assertFalse(main.bot_active)
        self.assertTrue(any("outcome unknown" in s for s in self.said), self.said)
        self.assertEqual(len(executor.JOURNAL.all()), 1, "kept for /start to settle")


class ProtectionSurvives(Harness):
    """Third audit, finding 1: a fill is booked, but the entry stays as a
    protection task until the stop is verified on the exchange."""

    def buy(self, existing=0.0):
        return lambda: executor.spec_buy(self.ex, ETH, 50.0, 2500.0, 0.2, "STOP_LOSS_LIMIT",
                                         existing, tp_pct=0.5)

    def test_a_rejected_stop_keeps_a_protection_task(self):
        self.ex.reject_stops = True
        booked = []
        r = asyncio.run(main._dispatch(self.buy(), booked.append))
        self.assertTrue(r["success"])
        self.assertEqual(len(booked), 1, "the fill is booked")
        task = executor.JOURNAL.all()[r["journal_id"]]
        self.assertTrue(task["booked"])
        self.assertAlmostEqual(task["cover"]["stop_price"], 2000.0)
        # the next start places the stop, verifies it, and only then clears the task
        self.ex.reject_stops = False
        self.assertIsNone(asyncio.run(main._settle_orders()))
        self.assertEqual(executor.JOURNAL.all(), {})
        self.assertEqual(booked and len(booked), 1, "not booked again")

    def test_the_task_blocks_trading_while_the_stop_cant_be_placed(self):
        self.ex.reject_stops = True
        asyncio.run(main._dispatch(self.buy(), lambda r: None))
        refusal = asyncio.run(main._settle_orders())
        self.assertIn("stop-loss not in place", refusal)
        self.assertEqual(len(executor.JOURNAL.all()), 1)

    def test_a_sell_whose_remainder_lost_its_stop_keeps_a_task(self):
        self.ex.stops[0].update(amount=1.0, remaining=1.0)
        self.ex.reject_stops = True
        r = asyncio.run(main._dispatch(
            lambda: executor.take_profit_sell(self.ex, ETH, 0.4, 2000.0, 2500.0), None))
        task = executor.JOURNAL.all()[r["journal_id"]]
        self.assertAlmostEqual(task["cover"]["qty"], 0.6)

    def owe(self, stop):
        self.journal("cbot-buy-owed", side="buy", book="core", booked=True,
                     cover=executor.make_cover(1.0, stop, whole=True))

    def sell_half(self):
        return asyncio.run(main._dispatch(
            lambda: executor.take_profit_sell(self.ex, ETH, 0.5, 2000.0, 2500.0), None))

    def test_a_later_stop_clears_a_task_only_if_it_covers_it(self):
        self.owe(2100.0)
        self.sell_half()        # the 2000 stop is put back over the 0.5 left: too loose
        self.assertIn("cbot-buy-owed", executor.JOURNAL.all(),
                      "before: any later whole-position stop cleared it, unchecked")
        executor.JOURNAL = executor.MemoryJournal()
        self.ex = Ex()
        self.owe(2000.0)
        self.sell_half()        # covers all that's held now
        self.assertNotIn("cbot-buy-owed", executor.JOURNAL.all())

    def test_the_cover_is_journaled_before_the_stop_is_placed(self):
        """A crash between fill and stop leaves the exact cover, not a guess."""
        seen = []
        real = self.ex.create_order

        def spy(**kw):
            seen.append({k: v.get("cover") for k, v in executor.JOURNAL.all().items()})
            return real(**kw)
        self.ex.create_order = spy
        executor.spec_buy(self.ex, ETH, 50.0, 2500.0, 0.2, "STOP_LOSS_LIMIT", 1.0)
        cover = list(seen[0].values())[0]
        self.assertAlmostEqual(cover["qty"], 1.02)


class StrictVerification(Harness):
    """Finding 2: any tagged sell order no longer counts as protection."""

    def crashed_buy(self, existing, filled, **extra):
        self.journal("cbot-buy-v", side="buy", book="spec", cost=filled * 2500.0,
                     stop_pct=0.2, stop_type="STOP_LOSS_LIMIT", existing=existing, **extra)
        self.executed("cbot-buy-v", "buy", filled)

    def test_an_old_stop_over_the_old_position_is_not_enough(self):
        self.ex.eth = 1.5                       # 1.0 before, 0.5 bought, then a crash
        self.crashed_buy(existing=1.0, filled=0.5)
        self.assertIsNone(asyncio.run(main._settle_orders()))
        stops = [o for o in self.ex.stops if executor.is_bot_order(o)]
        self.assertEqual(len(stops), 1)
        self.assertAlmostEqual(float(stops[0]["amount"]), 1.5)

    def test_a_tagged_order_that_isnt_a_stop_doesnt_count(self):
        self.ex.stops = [{"id": "t1", "clientOrderId": "cbot-tp-1", "side": "sell",
                          "type": "LIMIT", "amount": 1.0, "remaining": 1.0, "price": 3000.0}]
        self.journal("cbot-sell-w", side="sell", book="core", qty=1.0,
                     protect=executor._protect_list([{
                         "id": "s1", "side": "sell", "type": "STOP_LOSS_LIMIT",
                         "amount": 1.0, "remaining": 1.0, "stopPrice": 2000.0,
                         "price": 1990.0}]))
        self.assertIsNone(asyncio.run(main._settle_orders()))
        self.assertEqual(len(self.ex.placed), 1, "a real stop was placed")

    def test_a_stop_far_under_the_intended_trigger_doesnt_count(self):
        cover = executor.make_cover(1.0, 2000.0)
        self.ex.stops[0]["stopPrice"] = 1500.0
        self.assertIn("covers 0", executor.protection_gap(self.ex, ETH, cover))
        self.ex.stops[0].update(stopPrice=1990.0, price=1985.0)   # within 1%: fine
        self.assertIsNone(executor.protection_gap(self.ex, ETH, cover))
        self.ex.stops[0]["price"] = 1990.0         # but no room under it to fill
        self.assertIsNotNone(executor.protection_gap(self.ex, ETH, cover))

    def test_a_recovered_buy_covers_the_position_not_the_whole_balance(self):
        self.ex.eth = 5.02                      # 5 ETH that aren't the sleeve's
        self.ex.stops = []
        self.crashed_buy(existing=0.0, filled=0.02)
        asyncio.run(main._settle_orders())
        self.assertAlmostEqual(float(self.ex.placed[0]["amount"]), 0.02)

    def test_a_price_already_under_the_stop_is_reported_not_papered_over(self):
        self.ex.stops = []
        self.crashed_buy(existing=0.0, filled=0.02)
        self.ex.price = 1900.0
        refusal = asyncio.run(main._settle_orders())
        self.assertIn("already under the stop", refusal)
        self.assertEqual(len(self.positions) + len(ss.load()["positions"]), 1,
                         "the fill is booked; only protection is owed")


class ProtectionTogether(Harness):
    """Fourth audit, finding 1: one coin's protection tasks are settled
    together, so a later task's stop can't replace one an earlier task was
    cleared for."""

    def task(self, cid, qty, stop):
        self.journal(cid, side="buy", book="core", booked=True,
                     cover=executor.make_cover(qty, stop, "STOP_LOSS_LIMIT", 0.001, whole=True))

    def bot_stops(self):
        return [(float(o["amount"]), float(o["stopPrice"])) for o in self.ex.stops
                if executor.is_bot_order(o)]

    def test_two_tasks_end_with_one_stop_that_satisfies_both(self):
        self.ex.eth, self.ex.stops = 10.0, []
        self.task("cbot-buy-a", 10.0, 2000.0)
        self.task("cbot-buy-b", 5.0, 2100.0)
        self.assertIsNone(asyncio.run(main._settle_orders()))
        self.assertEqual(self.bot_stops(), [(10.0, 2100.0)],
                         "before: 5 @ 2100 replaced 10 @ 2000 and both were cleared")
        self.assertEqual(executor.JOURNAL.all(), {})

    def test_either_order_gives_the_same_stop(self):
        self.ex.eth, self.ex.stops = 10.0, []
        self.task("cbot-buy-b", 5.0, 2100.0)
        self.task("cbot-buy-a", 10.0, 2000.0)
        asyncio.run(main._settle_orders())
        self.assertEqual(self.bot_stops(), [(10.0, 2100.0)])

    def test_none_is_cleared_unless_all_are_covered(self):
        self.ex.eth, self.ex.stops = 10.0, []
        self.task("cbot-buy-a", 10.0, 2000.0)
        self.task("cbot-buy-b", 5.0, 2100.0)
        real = executor.protect
        with mock.patch.object(executor, "protect",
                               lambda ex, sym, cover: real(ex, sym, {**cover, "qty": 5.0})):
            self.assertIsNotNone(asyncio.run(main._settle_orders()))
        self.assertEqual(set(executor.JOURNAL.all()), {"cbot-buy-a", "cbot-buy-b"})

    def test_a_recovered_fill_joins_the_coins_other_tasks(self):
        self.ex.eth, self.ex.stops = 10.0, []
        self.task("cbot-buy-a", 10.0, 2000.0)
        self.journal("cbot-buy-c", side="buy", book="spec", cost=50.0, stop_pct=0.16,
                     stop_type="STOP_LOSS_LIMIT", existing=9.98)
        self.executed("cbot-buy-c", "buy", 0.02)       # stop 2100, over all 10 ETH
        self.assertIsNone(asyncio.run(main._settle_orders()))
        self.assertEqual(self.bot_stops(), [(10.0, 2100.0)])


class BuysPausedWhileOwed(Harness):
    """Fifth audit, finding 3: while a coin owes a stop-loss, the running
    bot doesn't add to it; exits still work."""

    def setUp(self):
        super().setUp()
        self.journal("cbot-buy-owed", side="buy", book="core", booked=True,
                     cover=executor.make_cover(1.0, 2100.0, whole=True))

    def test_a_buy_of_that_coin_is_refused_before_anything_is_sent(self):
        r = executor.spec_buy(self.ex, ETH, 50.0, 2500.0, 0.2, "STOP_LOSS_LIMIT", 1.0)
        self.assertFalse(r["success"])
        self.assertFalse(r["submitted"])
        self.assertIn("stop-loss still owed", r["error"])
        self.assertNotIn(("send", "buy"), self.ex.log)
        self.assertEqual(list(executor.JOURNAL.all()), ["cbot-buy-owed"])

    def test_an_unsettled_order_pauses_buys_too(self):
        executor.JOURNAL = executor.MemoryJournal()
        self.journal("cbot-sell-x", side="sell", book="core")
        r = executor.spec_buy(self.ex, ETH, 50.0, 2500.0, 0.2, "STOP_LOSS_LIMIT", 1.0)
        self.assertFalse(r["submitted"])

    def test_other_coins_and_sells_still_trade(self):
        executor.JOURNAL.put("cbot-buy-other", {"symbol": "SOL/USDT", "side": "buy",
                                                "booked": True, "cover": None})
        executor.JOURNAL.drop("cbot-buy-owed")
        r = executor.spec_buy(self.ex, ETH, 50.0, 2500.0, 0.2, "STOP_LOSS_LIMIT", 1.0)
        self.assertTrue(r["success"], r["error"])
        self.journal("cbot-buy-owed", side="buy", book="core", booked=True,
                     cover=executor.make_cover(1.0, 2100.0, whole=True))
        self.assertTrue(executor.take_profit_sell(self.ex, ETH, 0.5, 2000.0, 2500.0)["success"])


class ExistingCoverKept(Harness):
    """Fifth audit, finding 1: recovery never shrinks a stop, and waits for
    the coin's unsettled orders."""

    def test_a_smaller_tighter_task_keeps_the_larger_stops_quantity(self):
        self.ex.eth = 10.0
        self.ex.stops[0].update(amount=10.0, remaining=10.0)        # 10 @ 2000
        self.journal("cbot-buy-5", side="buy", book="core", booked=True,
                     cover=executor.make_cover(5.0, 2100.0, whole=True))
        self.assertIsNone(asyncio.run(main._settle_orders()))
        stops = [(float(o["amount"]), float(o["stopPrice"])) for o in self.ex.stops]
        self.assertEqual(stops, [(10.0, 2100.0)], "before: 5 @ 2100 replaced 10 @ 2000")

    def test_a_stop_market_stays_a_stop_market(self):
        self.ex.markets[ETH]["info"]["orderTypes"].append("STOP_LOSS")
        self.ex.stops[0].update(type="STOP_LOSS", price=None)
        self.journal("cbot-buy-t", side="buy", book="core", booked=True,
                     cover=executor.make_cover(1.0, 2100.0, whole=True))
        asyncio.run(main._settle_orders())
        self.assertEqual([o["type"] for o in self.ex.stops], ["STOP_LOSS"])

    def test_the_coins_stop_waits_for_its_unsettled_sell(self):
        self.journal("cbot-buy-5", side="buy", book="core", booked=True,
                     cover=executor.make_cover(1.0, 2100.0, whole=True))
        self.journal("cbot-sell-open", side="sell", book="core")
        self.ex.book["cbot-sell-open"] = {"id": "x1", "clientOrderId": "cbot-sell-open",
                                          "side": "sell", "status": "open", "filled": 0.0}
        refusal = asyncio.run(main._settle_orders())
        self.assertIn("waiting for cbot-sell-open", refusal)
        self.assertEqual(self.ex.placed, [], "no stop replaced while the sell is open")


class PartialExitRemainder(Harness):
    """Fifth audit, finding 2: a partial exit with no stop to put back."""

    def setUp(self):
        super().setUp()
        self.ex.stops, self.ex.eth = [], 10.0
        self.ex.fill_ratio = 0.4

    def sell(self, **kw):
        return asyncio.run(main._dispatch(
            lambda: executor.take_profit_sell(self.ex, ETH, 10.0, 2000.0, 2500.0, **kw), None))

    def test_no_known_stop_is_not_called_protected(self):
        r = self.sell()
        self.assertTrue(r["partial"])
        self.assertFalse(r["protected"], "before: protected=True with no stop anywhere")
        self.assertTrue(executor.JOURNAL.all()[r["journal_id"]]["booked"])

    def test_the_positions_own_stop_is_placed_on_what_is_left(self):
        r = self.sell(remainder_stop={"stop_price": 2000.0, "stop_type": "STOP_LOSS_LIMIT",
                                      "limit_gap": 0.03})
        self.assertTrue(r["protected"])
        self.assertEqual([(float(o["amount"]), o["stopPrice"]) for o in self.ex.stops],
                         [(6.0, 2000.0)])
        self.assertEqual(executor.JOURNAL.all(), {})

    def test_a_position_opened_without_a_stop_needs_none(self):
        r = self.sell(needs_stop=False)
        self.assertTrue(r["protected"])
        self.assertEqual(self.ex.placed, [])


class Crash(BaseException):
    """The process dying mid-operation (not an error anything catches)."""


class RemainderSizedToThePosition(Harness):
    """Sixth audit, finding 1: a partial exit covers the whole remainder,
    not just what the old stop covered."""

    def setUp(self):
        super().setUp()
        self.ex.eth = 10.0
        self.ex.stops[0].update(amount=5.0, remaining=5.0)     # covers 5 of 10
        self.ex.fill_ratio = 0.4

    def sell(self):
        return asyncio.run(main._dispatch(
            lambda: executor.take_profit_sell(self.ex, ETH, 10.0, 2000.0, 2500.0), None))

    def test_the_six_left_get_a_six_unit_stop(self):
        r = self.sell()
        self.assertTrue(r["protected"])
        self.assertEqual([float(o["amount"]) for o in self.ex.stops if
                          executor.is_bot_order(o)], [6.0], "before: 1 of the 6")
        self.assertEqual(executor.JOURNAL.all(), {})

    def test_if_six_cant_be_covered_it_isnt_called_protected(self):
        self.ex.reject_stops = True
        r = self.sell()
        self.assertFalse(r["protected"])
        task = executor.JOURNAL.all()[r["journal_id"]]
        self.assertEqual(task["cover"]["qty"], 6.0)


class RemainderSurvivesACrash(Harness):
    """Finding 2: what the remainder needs is journaled before the sell."""

    def crash_after_the_fill(self, **kw):
        self.ex.stops, self.ex.eth, self.ex.fill_ratio = [], 10.0, 0.4
        with mock.patch.object(executor, "remainder_cover", side_effect=Crash):
            with self.assertRaises(Crash):
                executor.take_profit_sell(self.ex, ETH, 10.0, 2000.0, 2500.0, book="spec", **kw)
        self.ex.fill_ratio = 1.0
        ss.record_open(ETH, 10.0, 20000.0, 0.2, None)

    def test_recovery_places_the_positions_stop_on_the_remainder(self):
        self.crash_after_the_fill(remainder_stop={"stop_price": 1600.0,
                                                  "stop_type": "STOP_LOSS_LIMIT",
                                                  "limit_gap": 0.03})
        entry = next(iter(executor.JOURNAL.all().values()))
        self.assertEqual((entry["position_qty"], entry["needs_stop"]), (10.0, True))
        self.assertIsNone(asyncio.run(main._settle_orders()))
        self.assertEqual([(float(o["amount"]), o["stopPrice"]) for o in self.ex.stops],
                         [(6.0, 1600.0)])
        self.assertAlmostEqual(ss.load()["positions"][ETH]["qty"], 6.0, msg="fill booked")

    def test_with_no_stop_known_it_stays_for_you_to_settle(self):
        self.crash_after_the_fill()
        refusal = asyncio.run(main._settle_orders())
        self.assertIn("check the position's stop by hand", refusal,
                      "before: the fill was booked and the entry cleared")
        self.assertEqual(len(executor.JOURNAL.all()), 1)

    def test_a_position_opened_without_a_stop_needs_none_after_a_crash(self):
        self.crash_after_the_fill(needs_stop=False)
        self.assertIsNone(asyncio.run(main._settle_orders()))
        self.assertEqual(self.ex.placed, [])


class MergedTargetIsDurable(Harness):
    """Finding 3: the merged target is journaled before the old stop goes."""

    def setUp(self):
        super().setUp()
        self.ex.eth = 10.0
        self.ex.stops[0].update(amount=10.0, remaining=10.0)   # 10 @ 2000
        self.journal("cbot-buy-5", side="buy", book="core", booked=True,
                     cover=executor.make_cover(5.0, 2100.0, whole=True))

    def test_a_failed_replacement_is_retried_at_full_size(self):
        self.ex.reject_stops = True
        self.assertIsNotNone(asyncio.run(main._settle_orders()))
        self.assertEqual(self.ex.stops, [], "the old stop was cancelled")
        self.assertEqual(executor.JOURNAL.all()["cbot-buy-5"]["cover"]["qty"], 10.0)
        self.ex.reject_stops = False
        self.assertIsNone(asyncio.run(main._settle_orders()))
        self.assertEqual([(float(o["amount"]), o["stopPrice"]) for o in self.ex.stops],
                         [(10.0, 2100.0)], "before: retried as 5 and cleared")

    def test_nothing_is_cancelled_if_the_target_cant_be_saved(self):
        real_put = executor.JOURNAL.put

        def put(cid, e):
            if e.get("cover", {}).get("qty") == 10.0:
                raise RuntimeError("database down")
            real_put(cid, e)
        executor.JOURNAL.put = put
        self.assertIsNotNone(asyncio.run(main._settle_orders()))
        self.assertEqual([o["id"] for o in self.ex.stops], ["s1"])


class SameRemainderEitherWay(Harness):
    """Seventh audit: a sell that completes and the same sell recovered
    after a crash leave the same protection — one rule, a fresh balance."""

    def close_4_of_10(self, crash=False, held_after=6.0):
        """A spec close that submits 4 of a tracked 10 (the balance said 4
        were sellable) and fills all 4; no stop known for the rest."""
        self.ex.stops, self.ex.eth = [], 4.0 + held_after
        call = lambda: executor.take_profit_sell(self.ex, ETH, 4.0, 2000.0, 2500.0,
                                                 book="spec", position_qty=10.0)
        if not crash:
            return asyncio.run(main._dispatch(call, None))
        with mock.patch.object(executor, "remainder_need", side_effect=Crash):
            with self.assertRaises(Crash):
                call()
        ss.record_open(ETH, 10.0, 20000.0, 0.2, None)
        return asyncio.run(main._settle_orders())

    def test_a_full_fill_that_leaves_six_held_is_not_called_protected(self):
        r = self.close_4_of_10()
        self.assertFalse(r["protected"], "before: protected=True, judged on 4 − 4")
        self.assertIsNone(executor.JOURNAL.all()[r["journal_id"]]["cover"])

    def test_recovery_agrees(self):
        self.assertIn("by hand", self.close_4_of_10(crash=True))

    def test_nothing_held_after_means_nothing_to_protect_either_way(self):
        r = self.close_4_of_10(held_after=0.0)          # the tracked 10 was stale
        self.assertTrue(r["protected"])
        self.assertEqual(executor.JOURNAL.all(), {})
        executor.JOURNAL = executor.MemoryJournal()
        self.assertIsNone(self.close_4_of_10(crash=True, held_after=0.0))

    def trim(self, crash=False):
        """A core trim of a 10 ETH position whose stop is a stop-market at
        2450; the trim's own new long stop would be a looser 2400 stop-limit."""
        self.ex.eth = 10.0
        self.ex.markets[ETH]["info"]["orderTypes"].append("STOP_LOSS")
        self.ex.stops[0].update(type="STOP_LOSS", price=None, stopPrice=2450.0,
                                amount=10.0, remaining=10.0)
        risk = risk_manager.TradeRisk(
            recommended_usd=2500.0, stop_loss_price=2600.0, take_profit_price=0.0,
            trailing_stop_distance=100.0, risk_reward_ratio=2.0, kelly_fraction=0.0,
            atr_multiplier=1.0, position_rationale="test")
        call = lambda: executor.execute(self.ex, {"action": "sell", "confidence": 0.7},
                                        {"symbol": ETH, "price": 2500.0},
                                        {"usdt": 100.0, "btc": 10.0})
        with mock.patch.object(risk_manager, "assess_trade", return_value=risk):
            if not crash:
                return asyncio.run(main._dispatch(call, None))
            with mock.patch.object(executor, "remainder_need", side_effect=Crash):
                with self.assertRaises(Crash):
                    call()
            self.positions = []
            return asyncio.run(main._settle_orders())

    def stops(self):
        return [(o["type"], o["stopPrice"]) for o in self.ex.stops]

    def test_a_trim_keeps_the_stronger_stop_it_released(self):
        r = self.trim()
        self.assertTrue(r["success"], r["error"])
        self.assertTrue(r["protected"])
        self.assertEqual(self.stops(), [("STOP_LOSS", 2450.0)],
                         "before: a STOP_LOSS_LIMIT at 2400 replaced it")

    def test_a_recovered_trim_leaves_the_same_stop(self):
        self.assertIsNone(self.trim(crash=True))
        self.assertEqual(self.stops(), [("STOP_LOSS", 2450.0)])


class ProtectionNotAssumed(Harness):
    """Finding 2: a fill keeps its task unless its stop is reported verified."""

    def test_an_incomplete_result_keeps_the_task(self):
        self.journal("cbot-buy-i", side="buy", book="core", cost=50.0, existing=0.0,
                     stop_price=2000.0)
        r = asyncio.run(main._dispatch(
            lambda: {"success": True, "journal_id": "cbot-buy-i", "btc_amount": 0.02,
                     "amount_usd": 50.0}, lambda r: None))
        task = executor.JOURNAL.all()["cbot-buy-i"]
        self.assertTrue(task["booked"])
        self.assertAlmostEqual(task["cover"]["qty"], 0.02, msg="worked out from the journal")
        self.assertTrue(r["success"])

    def test_a_trim_whose_stop_step_raised_keeps_its_task(self):
        from tests.test_balances import LockingExchange, SellWithRestingStop
        ex = LockingExchange(btc=0.002, stop_qty=0.002)
        with mock.patch.object(executor, "_place_exit_orders",
                               side_effect=RuntimeError("bug after the fill")):
            r = asyncio.run(main._dispatch(
                lambda: SellWithRestingStop._sell(None, ex, 0.002), lambda r: None))
        self.assertTrue(r["success"])
        self.assertTrue(executor.JOURNAL.all()[r["journal_id"]]["booked"],
                        "before: a missing flag counted as protected and the entry went")

    def test_a_verified_stop_clears_it(self):
        r = asyncio.run(main._dispatch(
            lambda: executor.spec_buy(self.ex, ETH, 50.0, 2500.0, 0.2, "STOP_LOSS_LIMIT", 0.0),
            lambda r: None))
        self.assertTrue(r["protected"])
        self.assertEqual(executor.JOURNAL.all(), {})


class StopStrength(Harness):
    """Finding 3: the stop's type, limit and state are checked, at recovery
    and when it's placed."""

    def test_a_stop_limit_doesnt_satisfy_a_stop_market_task(self):
        cover = executor.make_cover(1.0, 2000.0, "STOP_LOSS")
        self.assertIn("stop-market", executor.protection_gap(self.ex, ETH, cover))
        self.ex.stops[0]["type"] = "STOP_LOSS"
        self.assertIsNone(executor.protection_gap(self.ex, ETH, cover))

    def test_a_stop_market_satisfies_a_stop_limit_task(self):
        self.ex.stops[0].update(type="STOP_LOSS", price=None)
        self.assertIsNone(executor.protection_gap(self.ex, ETH, executor.make_cover(1.0, 2000.0)))

    def test_a_stop_limit_with_less_room_than_asked_doesnt_count(self):
        cover = executor.make_cover(1.0, 2000.0, "STOP_LOSS_LIMIT", 0.03)
        self.ex.stops[0]["price"] = 1990.0              # 0.5% under, 3% asked
        self.assertIn("room to fill", executor.protection_gap(self.ex, ETH, cover))
        self.ex.stops[0]["price"] = 1940.0
        self.assertIsNone(executor.protection_gap(self.ex, ETH, cover))

    def test_a_partly_filled_stop_counts_only_what_remains(self):
        self.ex.stops[0]["remaining"] = 0.4
        self.assertIn("covers 0.4 of 1", executor.protection_gap(
            self.ex, ETH, executor.make_cover(1.0, 2000.0)))

    def test_a_stop_that_isnt_resting_after_placement_isnt_protection(self):
        self.ex.stops = []
        real = self.ex.create_order

        def placed_then_gone(**kw):
            o = real(**kw)
            self.ex.stops.remove(o)
            return {"id": o["id"]}                       # an ACK, as Binance sends
        self.ex.create_order = placed_then_gone
        self.ex.stop_lookup = "expired"
        r = executor.spec_buy(self.ex, ETH, 50.0, 2500.0, 0.2, "STOP_LOSS_LIMIT", 0.0)
        self.assertFalse(r["protected"], "before: protected once create_order returned")

    def test_an_acknowledged_stop_is_read_back(self):
        self.ex.stops = []
        real = self.ex.create_order
        self.ex.create_order = lambda **kw: {"id": real(**kw)["id"]}
        r = executor.spec_buy(self.ex, ETH, 50.0, 2500.0, 0.2, "STOP_LOSS_LIMIT", 0.0)
        self.assertTrue(r["protected"])


class AmbiguousCancel(unittest.TestCase):
    """Finding 3: a cancel whose reply is lost is looked up before going on."""

    def setUp(self):
        self.ex = Ex()
        self.ex.cancel_error = ccxt.RequestTimeout("cancel timed out")

    def sell(self):
        return executor.take_profit_sell(self.ex, ETH, 1.0, 2000.0, 2500.0)

    def test_a_cancel_that_went_through_is_put_back_after_a_failed_sell(self):
        self.ex.stop_lookup = "canceled"
        self.ex.execute = False
        self.ex.on_send = ccxt.InsufficientFunds("-2010")
        r = self.sell()
        self.assertFalse(r["success"])
        self.assertEqual(len(self.ex.placed), 1, "before: skipped, the stop was lost")
        self.assertEqual(executor.JOURNAL.all(), {}, "closed once the stop is verified")

    def test_a_cancel_that_cant_be_confirmed_stops_the_sell(self):
        self.ex.stop_lookup = ccxt.NetworkError("down")
        r = self.sell()
        self.assertFalse(r["success"])
        self.assertNotIn(("send", "sell"), self.ex.log)
        self.assertTrue(r["stop_lost"])
        self.assertEqual(len(executor.JOURNAL.all()), 1, "kept for recovery to verify")

    def test_a_failed_sell_whose_stop_cant_be_put_back_keeps_its_entry(self):
        self.ex.cancel_error = None
        self.ex.reject_stops = True
        self.ex.execute = False
        self.ex.on_send = ccxt.InsufficientFunds("-2010")
        r = self.sell()
        self.assertTrue(r["stop_lost"])
        self.assertEqual(len(executor.JOURNAL.all()), 1)


class LegacyOrders(Harness):
    """Finding 4: orders the previous version left under pending_orders."""

    def test_a_legacy_sell_blocks_trading_until_settled_by_hand(self):
        self.journal("cbot-sell-old", side="sell", book="legacy")
        refusal = asyncio.run(main._settle_orders())
        self.assertIn("previous version", refusal)
        self.assertIn("/orders drop cbot-sell-old", refusal)
        self.assertIn("cbot-sell-old", executor.JOURNAL.all())

    def test_a_legacy_buy_that_never_reached_the_exchange_is_settled(self):
        self.journal("cbot-buy-old", side="buy", book="legacy")
        self.assertIsNone(asyncio.run(main._settle_orders()))

    def test_a_legacy_fill_is_never_booked_by_guess(self):
        self.journal("cbot-buy-old2", side="buy", book="legacy")
        self.executed("cbot-buy-old2", "buy", 0.02)
        self.assertIsNotNone(asyncio.run(main._settle_orders()))
        self.assertEqual(self.positions, [])

    def test_the_journal_migrates_them_first(self):
        class Migrating(executor.MemoryJournal):
            def migrate(self):
                self.put("cbot-sell-old3", {"symbol": ETH, "side": "sell", "ts": 0,
                                            "book": "legacy"})
                return 1
        executor.JOURNAL = Migrating()
        self.assertIsNotNone(asyncio.run(main._settle_orders()))


class PaperLookup(unittest.TestCase):
    def test_paper_orders_can_be_found_by_client_id(self):
        from tests.test_paper import SOL, account as paper_account
        with mock.patch.multiple(config, PAPER_FEE_PCT=0.1, PAPER_SLIPPAGE_PCT=0.0):
            ex, _ = paper_account()
            ex.create_market_buy_order_with_cost(SOL, 50.0, {"newClientOrderId": "cbot-buy-1"})
            got = ex.fetch_order(None, SOL, {"origClientOrderId": "cbot-buy-1"})
            self.assertEqual(got["status"], "closed")
            self.assertGreater(got["filled"], 0)
            ex.create_order(SOL, "STOP_LOSS", "sell", 0.1, None,
                            {"stopPrice": 90.0, "newClientOrderId": "cbot-sl-2"})
            self.assertEqual(ex.fetch_order(None, SOL, {"origClientOrderId": "cbot-sl-2"})
                             ["status"], "open")
            with self.assertRaises(ccxt.OrderNotFound):
                ex.fetch_order(None, SOL, {"origClientOrderId": "cbot-buy-9"})


class OneDatabaseOneAccount(unittest.TestCase):
    """A database belongs to one exchange + mode and, live, one exchange account."""

    def setUp(self):
        self.state, self.history = {}, False
        for p in (mock.patch.object(account.db, "get_state", lambda k: self.state.get(k)),
                  mock.patch.object(account.db, "set_state",
                                    lambda k, v: self.state.__setitem__(k, v)),
                  mock.patch.object(account.db, "clear_state",
                                    lambda k: self.state.pop(k, None) is not None),
                  mock.patch.object(account.db, "has_trading_history",
                                    lambda: self.history),
                  mock.patch.multiple(config, EXCHANGE="binanceus", MODE="paper",
                                      PAPER=True, BINANCE_API_KEY="key-1")):
            p.start()
            self.addCleanup(p.stop)

    def live(self):
        p = mock.patch.multiple(config, MODE="live", PAPER=False)
        p.start()
        self.addCleanup(p.stop)

    @staticmethod
    def exchange(uid=None):
        ex = mock.Mock()
        ex.fetch_balance.return_value = {"info": {"uid": uid} if uid else {}}
        return ex

    def test_a_fresh_database_is_bound_to_the_account(self):
        self.assertIsNone(account.check(self.exchange()))
        self.assertEqual(self.state[account.STATE_KEY], "binanceus:paper")
        self.assertNotIn(account.ID_KEY, self.state, "paper has no exchange account")

    def test_switching_paper_to_live_on_the_same_database_is_refused(self):
        account.check()
        self.live()
        why = account.check(self.exchange(1))
        self.assertIn("binanceus:paper", why)
        self.assertIn("PG_DATABASE", why)

    def test_another_exchange_is_refused(self):
        account.check()
        with mock.patch.object(config, "EXCHANGE", "binance"):
            self.assertIsNotNone(account.check())

    def test_history_from_before_the_check_must_be_claimed(self):
        self.history = True
        why = account.check()
        self.assertIn("account.py bind", why)
        account.bind()
        self.assertIsNone(account.check())

    # finding 5: two live accounts on one exchange
    def test_another_live_account_on_the_same_exchange_is_refused(self):
        self.live()
        self.assertIsNone(account.check(self.exchange(111)))
        why = account.check(self.exchange(222))
        self.assertIn("another", why)
        self.assertIn("uid:111", why)

    def test_a_new_api_key_for_the_same_account_is_fine(self):
        self.live()
        account.check(self.exchange(111))
        with mock.patch.object(config, "BINANCE_API_KEY", "key-2"):
            self.assertIsNone(account.check(self.exchange(111)))

    def test_without_a_user_id_a_new_key_must_be_confirmed(self):
        self.live()
        self.assertIsNone(account.check(self.exchange()))
        with mock.patch.object(config, "BINANCE_API_KEY", "key-2"):
            why = account.check(self.exchange())
            self.assertIn("bind --force", why)
            account.bind(self.exchange())
            self.assertIsNone(account.check(self.exchange()))

    def test_a_binding_from_before_account_ids_adopts_the_id(self):
        self.state[account.STATE_KEY] = "binanceus:live"
        self.live()
        self.assertIsNone(account.check(self.exchange(111)))
        self.assertEqual(self.state[account.ID_KEY], "uid:111")

    # third audit, finding 5
    def test_a_legacy_live_database_with_history_must_be_bound_explicitly(self):
        self.state[account.STATE_KEY] = "binanceus:live"
        self.history = True
        self.live()
        why = account.check(self.exchange(111))
        self.assertIn("account.py bind", why)
        self.assertNotIn(account.ID_KEY, self.state, "nothing adopted")
        account.bind(self.exchange(111))
        self.assertIsNone(account.check(self.exchange(111)))

    def test_startup_refuses_a_mismatch_before_anything_else(self):
        self.state[account.STATE_KEY] = "binanceus:live"
        with mock.patch.multiple(config, ANTHROPIC_API_KEY="k", TELEGRAM_TOKEN="t",
                                 TELEGRAM_CHAT_ID="1"), \
             mock.patch.object(main.db, "init"), \
             mock.patch.object(main.md, "get_exchange", return_value=self.exchange()), \
             mock.patch.object(main.risk_settings, "load") as load, \
             self.assertRaises(SystemExit):
            main.main()
        load.assert_not_called()



class PaperStartup(unittest.TestCase):
    """Starting paper trading on a fresh database: the account check must not
    see the paper account that startup itself opens as earlier history."""

    def setUp(self):
        import database
        import paper_exchange as pe
        from tests.test_paper import Market
        self.state = {}

        def history():    # database.has_trading_history over the dict
            return any(k.startswith("position_") or k in ("spec_sleeve", pe.STATE_KEY)
                       for k in self.state)
        for p in (mock.patch.object(database, "get_state", lambda k: self.state.get(k)),
                  mock.patch.object(database, "set_state",
                                    lambda k, v: self.state.__setitem__(k, v)),
                  mock.patch.object(database, "has_trading_history", history),
                  mock.patch.object(main.md, "public_exchange", Market),
                  mock.patch.multiple(config, EXCHANGE="binanceus", MODE="paper",
                                      PAPER=True)):
            p.start()
            self.addCleanup(p.stop)

    def test_a_fresh_database_starts_and_restarts(self):
        for _ in range(2):                                  # first start, then a restart
            exchange, refused = main._open_account()
            self.assertIsNone(refused)
            self.assertTrue(getattr(exchange, "paper", False))
        self.assertEqual(self.state[account.STATE_KEY], "binanceus:paper")

    def test_a_database_of_another_account_is_still_refused(self):
        self.state[account.STATE_KEY] = "binanceus:live"
        exchange, refused = main._open_account()
        self.assertIsNone(exchange)
        self.assertIn("binanceus:live", refused)
        self.assertNotIn("paper_account", self.state)       # nothing opened


if __name__ == "__main__":
    unittest.main()
