"""
Paper trading — Binance.US support, Phase B (2026-12-14).

PaperExchange simulates the account (balances, fills, fees, resting stops)
on real market data; here the market data is a fake. The executor runs
against it unchanged, which is also how a real bug showed: buy fees come out
of the coins received, so a stop sized on the gross fill was rejected.

Run on the VPS:
    cd /var/www/crypto_bot && venv/bin/python -m unittest tests.test_paper -v
"""
import importlib
import json
import os
import unittest
from unittest import mock

import ccxt

import config
import executor
import market_data as md
import paper_exchange as pe
import risk_manager

SOL = "SOL/USDT"
MIN = 60_000


class Market:
    """Public market data: one SOL/USDT market, a settable quote and candles."""

    def __init__(self, price=100.0, spread=0.1):
        self.price, self.spread = price, spread
        self.candles = []
        self.markets = {SOL: {"active": True, "spot": True,
                              "limits": {"cost": {"min": 1.0}, "amount": {"min": 0.001}},
                              "info": {"orderTypes": ["MARKET", "STOP_LOSS", "STOP_LOSS_LIMIT"]}}}

    def load_markets(self):
        return self.markets

    def fetch_ticker(self, symbol):
        return {"last": self.price, "bid": self.price - self.spread / 2,
                "ask": self.price + self.spread / 2}

    def fetch_ohlcv(self, symbol, tf, since=None, limit=None):
        return [c for c in self.candles if since is None or c[0] >= since]

    def amount_to_precision(self, symbol, qty):
        return f"{int(qty * 1000) / 1000:.3f}"

    def price_to_precision(self, symbol, price):
        return f"{price:.4f}"


def account(usdt=200.0, data=None):
    data = data or Market()
    return pe.PaperExchange(data, state=pe.new_account(usdt), persist=False), data


class Case(unittest.TestCase):
    def setUp(self):
        p = mock.patch.multiple(config, PAPER_FEE_PCT=0.1, PAPER_SLIPPAGE_PCT=0.0)
        p.start()
        self.addCleanup(p.stop)
        self.ex, self.mkt = account()

    def candle(self, ts, op, hi, lo, cl):
        self.mkt.candles.append([ts, op, hi, lo, cl, 1.0])

    def settle(self):
        self.ex._settle(force=True)


class Fills(Case):
    def test_buy_spends_the_amount_and_the_fee_comes_from_the_coins(self):
        o = self.ex.create_market_buy_order_with_cost(SOL, 10.0)
        self.assertAlmostEqual(o["price"], 100.05)               # the ask
        self.assertEqual(o["filled"], 0.099)                     # 10 / 100.05, to the step
        self.assertEqual(o["fees"][0]["currency"], "SOL")
        bal = self.ex.fetch_balance()
        self.assertAlmostEqual(bal["SOL"]["total"], 0.099 * 0.999)
        self.assertAlmostEqual(bal["USDT"]["total"], 200 - 0.099 * 100.05)

    def test_sell_pays_at_the_bid_less_the_fee(self):
        self.ex.create_market_buy_order_with_cost(SOL, 50.0)
        usdt = self.ex.fetch_balance()["USDT"]["total"]
        o = self.ex.create_market_sell_order(SOL, 0.2)
        self.assertAlmostEqual(o["price"], 99.95)
        self.assertAlmostEqual(self.ex.fetch_balance()["USDT"]["total"],
                               usdt + 0.2 * 99.95 * 0.999)

    def test_refusals_match_the_exchange(self):
        with self.assertRaises(ccxt.InsufficientFunds):
            self.ex.create_market_buy_order_with_cost(SOL, 500.0)
        with self.assertRaises(ccxt.InvalidOrder):
            self.ex.create_market_buy_order_with_cost(SOL, 0.5)       # under the $1 minimum
        with self.assertRaises(ccxt.InsufficientFunds):
            self.ex.create_market_sell_order(SOL, 1.0)                # holds none
        with self.assertRaises(AttributeError):
            self.ex.withdraw("USDT", 10, "addr")                      # never reaches anything real


class Stops(Case):
    def setUp(self):
        super().setUp()
        self.ex.create_market_buy_order_with_cost(SOL, 50.0)
        self.qty = self.ex.fetch_balance()["SOL"]["total"]
        self.stop = self.ex.create_order(SOL, "STOP_LOSS_LIMIT", "sell", 0.4, 90.0,
                                         {"stopPrice": 91.0, "newClientOrderId": "cbot-sl-x"})
        self.t0 = self.stop["timestamp"]

    def test_a_stop_locks_its_coins(self):
        bal = self.ex.fetch_balance()
        self.assertAlmostEqual(bal["SOL"]["used"], 0.4)
        with self.assertRaises(ccxt.InsufficientFunds):     # why the bot cancels first
            self.ex.create_market_sell_order(SOL, self.qty)
        self.ex.cancel_order(self.stop["id"], SOL)
        self.ex.create_market_sell_order(SOL, 0.4)
        self.assertEqual(self.ex.fetch_open_orders(SOL), [])

    def test_bot_ownership_tag_survives(self):
        self.assertTrue(executor.is_bot_order(self.ex.fetch_open_orders(SOL)[0]))

    def test_a_stop_above_the_price_is_refused(self):
        with self.assertRaises(ccxt.InvalidOrder):
            self.ex.create_order(SOL, "STOP_LOSS", "sell", 0.01, None, {"stopPrice": 101.0})

    def test_a_dip_before_the_stop_existed_does_not_fire_it(self):
        self.candle(self.t0 - MIN, 100, 100, 80, 99)
        self.settle()
        self.assertEqual(len(self.ex.fetch_open_orders(SOL)), 1)

    def test_a_dip_through_the_trigger_sells(self):
        self.candle(self.t0 + MIN, 99, 99, 90.5, 92)
        self.settle()
        self.assertEqual(self.ex.fetch_open_orders(SOL), [])
        sale = self.ex.fetch_my_trades(SOL)[-1]
        self.assertEqual((sale["side"], sale["amount"], sale["price"]), ("sell", 0.4, 91.0))

    def test_a_gap_through_the_limit_rests_until_the_price_returns(self):
        self.candle(self.t0 + MIN, 89, 89.5, 88, 89)          # opened under the 90 limit
        self.settle()
        self.assertEqual(self.ex.fetch_open_orders(SOL)[0]["triggered"], True)
        self.candle(self.t0 + 2 * MIN, 89, 90.2, 89, 90)
        self.settle()
        self.assertEqual(self.ex.fetch_open_orders(SOL), [])
        self.assertEqual(self.ex.fetch_my_trades(SOL)[-1]["price"], 90.0)

    def test_a_market_stop_fills_at_the_open_after_a_gap(self):
        self.ex.cancel_order(self.stop["id"], SOL)
        s = self.ex.create_order(SOL, "STOP_LOSS", "sell", 0.4, None, {"stopPrice": 91.0})
        self.candle(s["timestamp"] + MIN, 85, 86, 84, 85)
        self.settle()
        self.assertEqual(self.ex.fetch_my_trades(SOL)[-1]["price"], 85.0)


class Persistence(unittest.TestCase):
    def test_the_account_survives_a_restart(self):
        store = {}
        with mock.patch.object(pe.db, "get_state", side_effect=store.get), \
             mock.patch.object(pe.db, "set_state", side_effect=store.__setitem__), \
             mock.patch.multiple(config, PAPER_START_USDT=150.0, PAPER_FEE_PCT=0.1,
                                 PAPER_SLIPPAGE_PCT=0.0):
            a = pe.PaperExchange(Market())
            a.create_market_buy_order_with_cost(SOL, 20.0)
            b = pe.PaperExchange(Market())
        self.assertEqual(json.loads(store[pe.STATE_KEY])["start_usdt"], 150.0)
        self.assertAlmostEqual(b.fetch_balance()["SOL"]["total"], a.fetch_balance()["SOL"]["total"])

    def test_no_database_no_paper_account(self):
        with mock.patch.object(pe.db, "get_state", side_effect=Exception("db down")):
            with self.assertRaises(Exception):
                pe.PaperExchange(Market())


class ExecutorOnPaper(Case):
    """The executor's real order paths against the simulated account."""

    def risk(self):
        return risk_manager.TradeRisk(
            recommended_usd=20.0, stop_loss_price=92.0, take_profit_price=120.0,
            trailing_stop_distance=1.0, risk_reward_ratio=2.0, kelly_fraction=0.05,
            atr_multiplier=1.0, position_rationale="test")

    def buy(self):
        port = {"usdt": 200.0, "btc": 0.0, "total_usd": 200.0}
        with mock.patch.object(risk_manager, "assess_trade", return_value=self.risk()), \
             mock.patch.dict(config.ASSET_CONFIG, {SOL: {"max_trade_usd": 20.0,
                                                         "max_alloc_pct": 0.5}}):
            return executor.execute(self.ex, {"action": "buy", "confidence": 0.7},
                                    {"symbol": SOL, "price": 100.0}, port)

    def test_a_buy_is_protected_despite_the_fee(self):
        r = self.buy()
        self.assertTrue(r["success"], r["error"])
        self.assertTrue(r["stop_protected"])                  # gross-qty stop was rejected
        held = self.ex.fetch_balance()["SOL"]["total"]
        self.assertAlmostEqual(r["btc_amount"], held)          # what's recorded is what's held
        stop = self.ex.fetch_open_orders(SOL)[0]
        self.assertLessEqual(stop["amount"], held)

    def test_take_profit_cancels_the_stop_and_sells_it_all(self):
        self.buy()
        held = self.ex.fetch_balance()["SOL"]["total"]
        qty = float(self.ex.amount_to_precision(SOL, held))
        r = executor.take_profit_sell(self.ex, SOL, qty, 95.0, 100.0)
        self.assertTrue(r["success"], r.get("error"))
        self.assertEqual(self.ex.fetch_open_orders(SOL), [])
        self.assertLess(self.ex.fetch_balance().get("SOL", {}).get("total", 0), 0.001)


class Modes(unittest.TestCase):
    def tearDown(self):
        importlib.reload(config)

    def mode(self, **env):
        with mock.patch.dict(os.environ, env):
            for k in ("PAPER", "TESTNET", "EXCHANGE"):
                if k not in env:
                    os.environ.pop(k, None)
            importlib.reload(config)
        return config.MODE, config.TESTNET

    def test_which_mode(self):
        self.assertEqual(self.mode(), ("paper", True))                       # the default
        self.assertEqual(self.mode(TESTNET="false"), ("paper", True))        # paper still
        self.assertEqual(self.mode(PAPER="", TESTNET="false"), ("paper", True))
        self.assertEqual(self.mode(PAPER="false", TESTNET="false"), ("live", False))
        self.assertEqual(self.mode(EXCHANGE="binance"), ("paper", True))
        self.assertEqual(self.mode(EXCHANGE="binance", PAPER="false"), ("testnet", True))

    def test_a_typo_never_means_live(self):
        """Re-audit: with PAPER=false, any TESTNET value but "true" meant live."""
        for env in ({"PAPER": "false", "TESTNET": "ture"}, {"PAPER": "flase"},
                    {"PAPER": "false", "TESTNET": "yes"}):
            with self.subTest(env=env), self.assertRaises(ValueError):
                self.mode(**env)
        self.assertEqual(self.mode(PAPER=" FALSE ", TESTNET="False"), ("live", False))

    def test_paper_mode_never_uses_your_keys(self):
        with mock.patch.multiple(config, PAPER=True, BINANCE_API_KEY="k", BINANCE_SECRET="s"), \
             mock.patch.object(pe.db, "get_state", return_value=json.dumps(pe.new_account(50))):
            ex = md.get_exchange()
        self.assertIsInstance(ex, pe.PaperExchange)
        self.assertFalse(ex._data.apiKey)

    def test_no_grid_in_paper(self):
        with mock.patch.dict(os.environ, {"GRID_ENABLED": "true", "PAPER": "true",
                                          "TESTNET": "true"}):
            importlib.reload(config)
        self.assertFalse(config.GRID_ENABLED)


if __name__ == "__main__":
    unittest.main()
