"""
Orders whose outcome isn't known (re-audit 2026-12-14).

A timeout or server error can come back after the exchange executed the
order, and a response without `filled` says nothing about the fill. Before,
the first was booked as a failure (stop put back over coins already sold)
and the second as a full fill. Now every market order carries a tagged
client id, is saved as pending before it's sent, and is looked up by that id;
if that fails too, the bot halts without touching any record.

    venv/bin/python -m unittest tests.test_order_outcomes -v
"""
import asyncio
import json
import unittest
from unittest import mock

import ccxt

import account
import config
import executor
import main
import spec_sleeve as ss

ETH = "ETH/USDT"


class Ex:
    """A spot account with one ETH position and its resting stop."""

    def __init__(self):
        self.eth, self.usdt, self.price = 1.0, 0.0, 2500.0
        self.sent: list[dict] = []        # params of each market order
        self.book: dict[str, dict] = {}   # cid → order, as the exchange knows it
        self.on_send = None               # raise after (or instead of) executing
        self.execute = True
        self.reply_without_fill = False
        self.lookup_error = None
        self.stops = [{"id": "s1", "clientOrderId": "cbot-sl-1", "side": "sell",
                       "type": "STOP_LOSS_LIMIT", "amount": 1.0, "remaining": 1.0,
                       "stopPrice": 2000.0, "price": 1990.0}]
        self.placed: list[dict] = []
        self.markets = {ETH: {"limits": {"amount": {"min": 0.0001}, "cost": {"min": 5.0}},
                              "info": {"orderTypes": ["MARKET", "STOP_LOSS_LIMIT"]}}}

    def amount_to_precision(self, s, q):
        return f"{q:.4f}"

    def price_to_precision(self, s, p):
        return f"{p:.2f}"

    def fetch_open_orders(self, s):
        return list(self.stops)

    def cancel_order(self, oid, s):
        self.stops = [o for o in self.stops if o["id"] != oid]

    def create_order(self, symbol, type, side, amount, price=None, params=None):
        o = {"id": f"n{len(self.placed)}", "amount": amount, "type": type}
        self.placed.append(o)
        return o

    def fetch_balance(self):
        return {"ETH": {"free": self.eth, "total": self.eth},
                "USDT": {"free": self.usdt, "total": self.usdt}}

    def fetch_ticker(self, s):
        return {"last": self.price}

    def create_market_sell_order(self, symbol, qty, params=None):
        self.sent.append(params or {})
        cid = (params or {}).get("newClientOrderId")
        if self.execute:
            self.eth -= qty
            self.usdt += qty * self.price
            self.book[cid] = {"id": "x1", "clientOrderId": cid, "status": "closed",
                              "filled": qty, "cost": qty * self.price}
        if self.on_send:
            raise self.on_send
        if self.reply_without_fill:
            return {"id": "x1", "status": None, "filled": None}
        return dict(self.book[cid])

    def fetch_order(self, oid, symbol, params=None):
        if self.lookup_error:
            raise self.lookup_error
        cid = (params or {}).get("origClientOrderId")
        if cid not in self.book:
            raise ccxt.OrderNotFound(f"no order {cid}")
        return dict(self.book[cid])


class Executor(unittest.TestCase):
    def setUp(self):
        self.ex = Ex()
        self.saved: list[dict] = []
        p = mock.patch.object(executor, "PENDING_HOOK", lambda d: self.saved.append(d))
        p.start()
        self.addCleanup(p.stop)
        self.addCleanup(executor.PENDING.clear)

    def sell(self):
        return executor.take_profit_sell(self.ex, ETH, 1.0, 2000.0, 2500.0)

    def test_every_market_order_carries_a_tagged_client_id_saved_first(self):
        r = self.sell()
        self.assertTrue(r["success"])
        cid = self.ex.sent[0]["newClientOrderId"]
        self.assertTrue(executor.is_bot_order({"clientOrderId": cid}))
        self.assertIn(cid, self.saved[0], "saved as pending before it was sent")
        self.assertEqual(self.saved[-1], {}, "cleared once its outcome is known")

    def test_if_the_intent_cant_be_saved_nothing_is_sent(self):
        def broken(_):
            raise RuntimeError("database down")
        with mock.patch.object(executor, "PENDING_HOOK", broken):
            r = self.sell()
        self.assertFalse(r["success"])
        self.assertEqual(self.ex.sent, [])
        self.assertEqual(executor.PENDING, {})

    def test_a_timeout_after_the_order_executed_books_the_real_fill(self):
        """Before: a failure — and the stop went back on coins already sold."""
        self.ex.on_send = ccxt.RequestTimeout("read timed out")
        r = self.sell()
        self.assertTrue(r["success"], r)
        self.assertEqual(r["btc_amount"], 1.0)
        self.assertEqual(self.ex.placed, [], "no stop over coins that are gone")

    def test_a_reply_without_fill_is_looked_up_not_taken_as_full(self):
        self.ex.reply_without_fill = True
        real = self.ex.create_market_sell_order
        self.ex.create_market_sell_order = (       # the exchange filled only half
            lambda symbol, qty, params=None: real(symbol, qty / 2, params))
        r = self.sell()
        self.assertTrue(r["success"])
        self.assertEqual(r["btc_amount"], 0.5)
        self.assertTrue(r.get("partial"))

    def test_a_timeout_for_an_order_that_never_arrived_is_a_failure(self):
        self.ex.execute = False
        self.ex.on_send = ccxt.NetworkError("connection reset")
        r = self.sell()
        self.assertFalse(r["success"])
        self.assertNotIn("outcome_unknown", r)
        self.assertEqual(len(self.ex.placed), 1, "still held: the stop comes back")
        self.assertEqual(executor.PENDING, {})

    def test_unknown_when_the_lookup_fails_too(self):
        self.ex.on_send = ccxt.ExchangeNotAvailable("503")
        self.ex.lookup_error = ccxt.NetworkError("still down")
        r = self.sell()
        self.assertFalse(r["success"])
        cid = self.ex.sent[0]["newClientOrderId"]
        self.assertEqual(r["outcome_unknown"], cid)
        self.assertIn(cid, executor.PENDING, "kept for the next start to check")
        self.assertEqual(self.ex.placed, [], "nothing held any more: no stop restored")

    def test_a_reply_without_fill_and_no_lookup_is_unknown(self):
        self.ex.reply_without_fill = True
        self.ex.lookup_error = ccxt.NetworkError("down")
        r = self.sell()
        self.assertFalse(r["success"])
        self.assertIn("outcome_unknown", r)

    def test_a_rejection_is_not_looked_up(self):
        self.ex.execute = False
        self.ex.on_send = ccxt.InsufficientFunds("-2010")
        self.ex.lookup_error = AssertionError("looked up a rejected order")
        r = self.sell()
        self.assertFalse(r["success"])
        self.assertNotIn("outcome_unknown", r)


class BotHalts(unittest.TestCase):
    """An unknown outcome halts the bot and leaves every record as it was."""

    def setUp(self):
        self.said, self.halts = [], []

        async def say(text):
            self.said.append(text)
        self.ex = Ex()
        self.ex.on_send = ccxt.RequestTimeout("timed out")
        self.ex.lookup_error = ccxt.NetworkError("down")
        self.state = {}
        for p in (mock.patch.multiple(main, exchange=self.ex, _say=say, notify=say,
                                      bot_active=True),
                  mock.patch.object(main, "_persist_halt",
                                    lambda r: self.halts.append(r) or True),
                  mock.patch.object(main.db, "log_event"),
                  mock.patch.object(main.db, "get_state", lambda k: self.state.get(k)),
                  mock.patch.object(main.db, "set_state",
                                    lambda k, v: self.state.__setitem__(k, v)),
                  mock.patch.object(executor, "PENDING_HOOK", None)):
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(executor.PENDING.clear)

    def test_spec_sell_with_unknown_outcome(self):
        ss.record_open(ETH, 1.0, 2000.0, 0.2, "STOP_LOSS_LIMIT")
        before = ss.load()["positions"][ETH]
        pos = dict(before)
        asyncio.run(main._spec_sell(ETH, pos, 1.0, 2500.0, "test"))
        self.assertEqual(ss.load()["positions"][ETH], before, "ledger untouched")
        self.assertFalse(main.bot_active)
        self.assertTrue(self.halts and "unknown" in self.halts[0])
        self.assertTrue(any("outcome unknown" in s for s in self.said), self.said)


class StartupReconcile(unittest.TestCase):
    def setUp(self):
        self.state, self.halts = {}, []
        self.ex = Ex()
        for p in (mock.patch.object(main, "exchange", self.ex),
                  mock.patch.object(main.db, "get_state", lambda k: self.state.get(k)),
                  mock.patch.object(main.db, "set_state",
                                    lambda k, v: self.state.__setitem__(k, v)),
                  mock.patch.object(main.db, "log_event"),
                  mock.patch.object(main, "_persist_halt",
                                    lambda r: self.halts.append(r) or True)):
            p.start()
            self.addCleanup(p.stop)

    def pending(self, cid):
        self.state[main.PENDING_KEY] = json.dumps({cid: {"symbol": ETH, "side": "sell",
                                                         "ts": 0}})

    def test_an_order_that_executed_while_down_halts_and_is_named(self):
        self.ex.book["cbot-sell-a"] = {"status": "closed", "filled": 1.0}
        self.pending("cbot-sell-a")
        main._reconcile_pending()
        self.assertEqual(len(self.halts), 1)
        self.assertIn("cbot-sell-a", self.halts[0])
        self.assertEqual(json.loads(self.state[main.PENDING_KEY]), {})

    def test_an_order_that_never_arrived_is_forgotten(self):
        self.pending("cbot-sell-b")
        main._reconcile_pending()
        self.assertEqual(self.halts, [])
        self.assertEqual(json.loads(self.state[main.PENDING_KEY]), {})

    def test_an_order_that_cant_be_checked_halts(self):
        self.ex.lookup_error = ccxt.NetworkError("down")
        self.pending("cbot-sell-c")
        main._reconcile_pending()
        self.assertIn("couldn't check", self.halts[0])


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
    """Paper and live shared positions, the spec sleeve, halts and the
    trades table: a database now belongs to one exchange + mode."""

    def setUp(self):
        self.state, self.history = {}, False
        for p in (mock.patch.object(account.db, "get_state", lambda k: self.state.get(k)),
                  mock.patch.object(account.db, "set_state",
                                    lambda k, v: self.state.__setitem__(k, v)),
                  mock.patch.object(account.db, "has_trading_history",
                                    lambda: self.history),
                  mock.patch.multiple(config, EXCHANGE="binanceus", MODE="paper")):
            p.start()
            self.addCleanup(p.stop)

    def test_a_fresh_database_is_bound_to_the_account(self):
        self.assertIsNone(account.check())
        self.assertEqual(self.state[account.STATE_KEY], "binanceus:paper")
        self.assertIsNone(account.check())

    def test_switching_paper_to_live_on_the_same_database_is_refused(self):
        account.check()
        with mock.patch.object(config, "MODE", "live"):
            why = account.check()
        self.assertIn("binanceus:paper", why)
        self.assertIn("PG_DATABASE", why)
        self.assertEqual(self.state[account.STATE_KEY], "binanceus:paper")

    def test_another_exchange_is_refused(self):
        account.check()
        with mock.patch.object(config, "EXCHANGE", "binance"):
            self.assertIsNotNone(account.check())

    def test_history_from_before_the_check_must_be_claimed(self):
        self.history = True
        why = account.check()
        self.assertIn("account.py bind", why)
        self.assertNotIn(account.STATE_KEY, self.state)
        account.bind()
        self.assertIsNone(account.check())

    def test_startup_refuses_a_mismatch(self):
        self.state[account.STATE_KEY] = "binanceus:live"
        with mock.patch.multiple(config, ANTHROPIC_API_KEY="k", TELEGRAM_TOKEN="t",
                                 TELEGRAM_CHAT_ID="1", PAPER=True), \
             mock.patch.object(main.db, "init"), \
             mock.patch.object(main.md, "get_exchange") as get_exchange, \
             self.assertRaises(SystemExit):
            main.main()
        get_exchange.assert_not_called()


if __name__ == "__main__":
    unittest.main()
