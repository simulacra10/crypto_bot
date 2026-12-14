"""
Tradable universe — allowlist Phase 2 (2026-12-13).

config.UNIVERSE is checked against the exchange at startup; coins that can't
be traded properly are dropped with a reason. Universe coins are core-only
(never spec), and the live streams follow the coins traded or held.

Run on the VPS:
    cd /var/www/crypto_bot && venv/bin/python -m unittest tests.test_universe -v
"""
import asyncio
import unittest
from unittest import mock

import config
import main
import risk_settings as rs
import spec_sleeve as ss
import spec_suggest as sg
import universe
import ws_stream
from tests.test_spec_sleeve import StoreCase


def market(min_cost=5.0, active=True):
    return {"spot": True, "active": active, "limits": {"cost": {"min": min_cost},
                                                       "amount": {"min": 0.0001}}}


class Ex:
    def __init__(self, markets, volumes=None, tickers_fail=False):
        self.markets = markets
        self.volumes = volumes or {}
        self.tickers_fail = tickers_fail

    def load_markets(self):
        return self.markets

    def fetch_tickers(self, symbols):
        if self.tickers_fail:
            raise RuntimeError("rate limited")
        return {s: {"quoteVolume": self.volumes.get(s, 1e9)} for s in symbols}

    def fetch_ticker(self, symbol):
        return {"last": 1.0, "quoteVolume": self.volumes.get(symbol, 1e9)}


class Validate(unittest.TestCase):
    UNIVERSE = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "DOGE/USDT", "TON/USDT",
                "USDC/USDT", "PEPE/USDT", "FDUSD/USDT", "XYZ/USDT"]

    def setUp(self):
        self.patches = [mock.patch.object(config, "UNIVERSE", self.UNIVERSE),
                        mock.patch.object(config, "SYMBOLS", ["BTC/USDT", "ETH/USDT"]),
                        mock.patch.object(rs, "_overrides", {}),
                        mock.patch.object(universe, "_state", universe.Validation())]
        for p in self.patches:
            p.start()
        self.markets = {s: market() for s in self.UNIVERSE if s != "XYZ/USDT"}
        self.markets["TON/USDT"] = market(active=False)
        self.markets["PEPE/USDT"] = market(min_cost=50.0)        # over its $8 max trade

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()

    def test_live_drops_each_bad_coin_with_its_reason(self):
        ex = Ex(self.markets, volumes={"DOGE/USDT": 3e6})      # under $20M
        with mock.patch.multiple(config, TESTNET=False, MODE="live", UNIVERSE_MIN_QUOTE_VOLUME_USD=20e6):
            v = universe.validate(ex)
        self.assertEqual(v.tradable, ["BTC/USDT", "ETH/USDT", "SOL/USDT"])
        self.assertIn("volume", v.dropped["DOGE/USDT"])
        self.assertIn("not trading", v.dropped["TON/USDT"])
        self.assertIn("stablecoin", v.dropped["USDC/USDT"])
        self.assertIn("stablecoin", v.dropped["FDUSD/USDT"])
        self.assertIn("minimum order $50", v.dropped["PEPE/USDT"])
        self.assertEqual(v.dropped["XYZ/USDT"], f"not listed on {config.EXCHANGE_NAME}")
        self.assertEqual(universe.tradable(), v.tradable)

    def test_testnet_skips_volume_and_explains_missing_pairs(self):
        ex = Ex(self.markets, volumes={"DOGE/USDT": 10.0})
        with mock.patch.multiple(config, TESTNET=True, MODE="testnet"):
            v = universe.validate(ex)
        self.assertIn("DOGE/USDT", v.tradable)
        self.assertIn("testnet", v.dropped["XYZ/USDT"])

    def test_a_failed_volume_call_does_not_empty_the_universe(self):
        with mock.patch.object(config, "TESTNET", False):
            v = universe.validate(Ex(self.markets, tickers_fail=True))
        self.assertIn("SOL/USDT", v.tradable)

    def test_before_validation_the_configured_list_is_used(self):
        self.assertEqual(universe.tradable(), universe.configured())
        with mock.patch.object(config, "SYMBOLS", ["BTC/USDT", "LTC/USDT"]):
            self.assertTrue(universe.is_core("LTC/USDT"))     # SYMBOLS are core too

    def test_cycle_only_analyses_symbols_that_passed(self):
        with mock.patch.object(config, "TESTNET", False):
            universe.validate(Ex(self.markets))
        with mock.patch.object(config, "SYMBOLS", ["BTC/USDT", "TON/USDT"]):
            self.assertEqual(main._cycle_symbols(), ["BTC/USDT"])

    def test_describe(self):
        with mock.patch.object(config, "TESTNET", False):
            universe.validate(Ex(self.markets))
        text = universe.describe()
        self.assertIn("4 of 9 coins tradable", text)
        self.assertIn("TON: listed but not trading", text)


class CoreCoinsAreNotSpec(StoreCase):
    def test_a_universe_coin_is_refused_by_the_sleeve_and_suggestions(self):
        from tests.test_spec_sleeve import FakeEx
        ex = FakeEx()
        ex.markets["SOL/USDT"] = ex.markets["PEPE/USDT"]
        with mock.patch.object(config, "UNIVERSE", config.UNIVERSE + ["SOL/USDT"]):
            with self.assertRaisesRegex(ValueError, "core coin"):
                ss.check_open(ex, "SOL", 8.0, 0.25, None, 200.0, 100.0)
            self.assertEqual(sg.prefilter(ex, "SOL", 0.00001, []), "core coin")


class Streams(unittest.TestCase):
    def test_stream_names(self):
        self.assertEqual(ws_stream.spot_streams(["solusdt"]),
                         ["solusdt@kline_1m", "solusdt@aggTrade", "solusdt@miniTicker"])
        self.assertEqual(ws_stream.futures_streams(["solusdt"]), ["solusdt@forceOrder"])
        self.assertEqual(universe.ws_symbol("DOGE/USDT"), "dogeusdt")

    def test_streams_follow_traded_and_held_coins(self):
        with mock.patch.object(main, "_cycle_symbols", return_value=["BTC/USDT", "ETH/USDT"]), \
             mock.patch.object(main.db, "list_position_symbols", return_value=["SOL/USDT"]):
            self.assertEqual(main._stream_symbols(), ["btcusdt", "ethusdt", "solusdt"])

    def test_resubscribe_reconnects_only_on_change(self):
        opened = []

        async def fake_connect(url, streams, name):
            opened.append((name, tuple(streams)))
            await asyncio.sleep(3600)

        async def fake_anomaly():
            await asyncio.sleep(3600)

        async def scenario():
            tasks = await ws_stream.start(["ethusdt"])
            await asyncio.sleep(0)
            self.assertEqual(ws_stream.subscribed(), ["btcusdt", "ethusdt"])   # BTC always
            self.assertFalse(await ws_stream.resubscribe(["ethusdt", "btcusdt"]))
            self.assertTrue(await ws_stream.resubscribe(["ethusdt", "solusdt"]))
            await asyncio.sleep(0)
            self.assertEqual(ws_stream.subscribed(), ["btcusdt", "ethusdt", "solusdt"])
            await ws_stream.stop()
            for t in tasks + ws_stream._conn_tasks:
                t.cancel()

        with mock.patch.object(ws_stream, "_connect_stream", fake_connect), \
             mock.patch.object(ws_stream, "_anomaly_loop", fake_anomaly):
            asyncio.run(scenario())
        spot = [s for name, s in opened if name == "spot"]
        self.assertEqual(len(spot), 2)
        self.assertIn("solusdt@aggTrade", spot[-1])
        self.assertNotIn("solusdt@aggTrade", spot[0])


class RiskShowsTradedAndOverriddenCoins(unittest.TestCase):
    def test_coins_listed(self):
        with mock.patch.object(rs, "_overrides", {"SOL.max_trade": 7.0, "max_trade": 12.0}):
            self.assertEqual(rs.coins_with_overrides(), ["SOL"])


if __name__ == "__main__":
    unittest.main()
