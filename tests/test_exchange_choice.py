"""
Exchange choice — Binance.US support, Phase A (2026-12-14).

EXCHANGE=binanceus points every connection at Binance.US: the trading
account, market data for ML / backtests / outcomes, and the live stream.
binance.com-only data (futures, liquidations, its whale and flow reads) is
skipped, not fetched from a blocked server. Binance.US has no testnet, so
TESTNET=true there means paper trading (PAPER=false with it refuses to
start). A model trained on binance.com gives no
signal until it is retrained on the exchange being traded.

Run on the VPS:
    cd /var/www/crypto_bot && venv/bin/python -m unittest tests.test_exchange_choice -v
"""
import asyncio
import importlib
import os
import unittest
from datetime import datetime, timezone
from unittest import mock

import ccxt

import config
import market_data as md
import ml_signal
import multi_asset
import onchain_macro
import universe
import whale_monitor
import ws_stream
from tests.test_universe import Ex, market

US = {"EXCHANGE": "binanceus", "BINANCE_COM_DATA": False, "TESTNET_AVAILABLE": False,
      "EXCHANGE_NAME": "Binance.US"}


class Settings(unittest.TestCase):
    def tearDown(self):
        importlib.reload(config)            # back to the real environment

    def load(self, **env):
        with mock.patch.dict(os.environ, env):
            importlib.reload(config)
        return config

    def test_binance_us_is_the_default(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("EXCHANGE", None)
            importlib.reload(config)
        self.assertEqual((config.EXCHANGE, config.EXCHANGE_NAME), ("binanceus", "Binance.US"))
        self.assertFalse(config.BINANCE_COM_DATA)
        self.assertFalse(config.TESTNET_AVAILABLE)
        self.assertEqual(config.UNIVERSE_MIN_QUOTE_VOLUME_USD, 100_000)

    def test_binance_com_settings(self):
        c = self.load(EXCHANGE="Binance ")
        self.assertEqual((c.EXCHANGE, c.EXCHANGE_NAME), ("binance", "Binance"))
        self.assertTrue(c.BINANCE_COM_DATA)
        self.assertTrue(c.TESTNET_AVAILABLE)
        self.assertEqual(c.UNIVERSE_MIN_QUOTE_VOLUME_USD, 20_000_000)

    def test_an_unknown_exchange_is_refused(self):
        with self.assertRaises(ValueError):
            self.load(EXCHANGE="coinbase")


class Connections(unittest.TestCase):
    def test_binance_us_has_no_testnet(self):
        with mock.patch.multiple(config, TESTNET=True, PAPER=False, **US), \
             mock.patch.object(ccxt, "binanceus") as cls:
            with self.assertRaisesRegex(RuntimeError, "no testnet"):
                md.get_exchange()
        cls.assert_not_called()             # its keys never go to binance.com's testnet

    def test_live_binance_us_account(self):
        with mock.patch.multiple(config, TESTNET=False, PAPER=False, BINANCE_API_KEY="k",
                                 BINANCE_SECRET="s", **US):
            ex = md.get_exchange()
        self.assertIsInstance(ex, ccxt.binanceus)
        self.assertEqual(ex.apiKey, "k")
        self.assertIn("binance.us", ex.urls["api"]["public"])

    def test_market_data_comes_from_the_exchange_traded(self):
        with mock.patch.multiple(config, **US):
            ex = md.public_exchange()
        self.assertIsInstance(ex, ccxt.binanceus)
        self.assertFalse(ex.apiKey)

    def test_binance_testnet_still_works(self):
        with mock.patch.multiple(config, TESTNET=True, PAPER=False, EXCHANGE="binance",
                                 TESTNET_AVAILABLE=True):
            ex = md.get_exchange()
        self.assertIn("testnet", ex.urls["api"]["public"])


class BinanceComDataIsSkipped(unittest.TestCase):
    def setUp(self):
        p = mock.patch.multiple(config, **US)
        p.start()
        self.addCleanup(p.stop)
        self.get = mock.patch("requests.get", side_effect=AssertionError("fetched")).start()
        self.addCleanup(mock.patch.stopall)

    def test_futures_data_is_na_without_a_request(self):
        self.assertIsNone(md.get_derivatives_data()["funding_rate"])
        self.assertIsNone(multi_asset.get_asset_derivatives("SOLUSDT")["open_interest_qty"])
        self.get.assert_not_called()

    def test_whale_and_flow_reads_are_skipped(self):
        self.assertEqual(whale_monitor._get_binance_large_trades()["net_flow"], "neutral")
        self.assertEqual(onchain_macro.get_exchange_net_flow()["direction"], "unknown")
        self.get.assert_not_called()


class LiveStream(unittest.TestCase):
    def opened(self, **cfg):
        urls = []

        async def fake_connect(url, streams, name):
            urls.append(url)

        async def go():
            with mock.patch.multiple(config, **cfg), \
                 mock.patch.object(ws_stream, "_connect_stream", fake_connect):
                await asyncio.gather(*ws_stream._open_connections(["btcusdt"]))
        asyncio.run(go())
        return urls

    def test_binance_us_streams_spot_only(self):
        self.assertEqual(self.opened(**US), ["wss://stream.binance.us:9443/stream"])

    def test_binance_streams_spot_and_futures(self):
        self.assertEqual(self.opened(EXCHANGE="binance", BINANCE_COM_DATA=True),
                         [ws_stream.SPOT_WS, ws_stream.FUTURES_WS])


class UnlistedCoinDoesNotSkipTheVolumeCheck(unittest.TestCase):
    """ccxt fails a whole fetch_tickers batch for one unlisted symbol: the
    volume check was then skipped for every coin (AVAX passed on $1k)."""

    class StrictEx(Ex):
        def fetch_tickers(self, symbols):
            missing = [s for s in symbols if s not in self.markets]
            if missing:
                raise ccxt.BadSymbol(f"binanceus does not have market symbol {missing[0]}")
            return super().fetch_tickers(symbols)

    def test_thin_coin_is_dropped_next_to_an_unlisted_one(self):
        syms = ["BTC/USDT", "AVAX/USDT", "TON/USDT"]
        ex = self.StrictEx({"BTC/USDT": market(1.0), "AVAX/USDT": market(1.0)},
                           {"BTC/USDT": 11e6, "AVAX/USDT": 964.0})
        with mock.patch.multiple(config, UNIVERSE=syms, SYMBOLS=["BTC/USDT"],
                                 TESTNET=False, MODE="live", UNIVERSE_MIN_QUOTE_VOLUME_USD=500_000, **US), \
             mock.patch.object(universe, "_state", universe.Validation()):
            v = universe.validate(ex)
        self.assertEqual(v.tradable, ["BTC/USDT"])
        self.assertEqual(v.dropped["AVAX/USDT"], "24h volume $964 below $500k")
        self.assertEqual(v.dropped["TON/USDT"], "not listed on Binance.US")


class ModelFromAnotherExchange(unittest.TestCase):
    def meta(self, exchange=None):
        m = {"trained_at": datetime.now(timezone.utc).isoformat()}
        if exchange:
            m["exchange"] = exchange
        return m

    def test_a_binance_model_gives_no_signal_on_binance_us(self):
        with mock.patch.multiple(config, **US), \
             mock.patch.object(ml_signal, "_load_model", return_value=({"m": 1}, self.meta())), \
             mock.patch.object(ml_signal, "_market_data_exchange",
                               side_effect=AssertionError("predicted")):
            r = ml_signal.predict(None, "BTC/USDT")
        self.assertFalse(r["ml_available"])

    def test_it_is_retrained_on_the_exchange_traded(self):
        with mock.patch.object(ml_signal.MODEL_PATH.__class__, "exists", return_value=True), \
             mock.patch.object(ml_signal, "check_drift", return_value={"drift_detected": False}):
            with mock.patch.multiple(config, **US), \
                 mock.patch.object(ml_signal, "_load_model", return_value=({"m": 1}, self.meta())):
                self.assertTrue(ml_signal.should_retrain())
            with mock.patch.multiple(config, **US), \
                 mock.patch.object(ml_signal, "_load_model",
                                   return_value=({"m": 1}, self.meta("binanceus"))):
                self.assertFalse(ml_signal.should_retrain())
            with mock.patch.object(config, "EXCHANGE", "binance"), \
                 mock.patch.object(ml_signal, "_load_model", return_value=({"m": 1}, self.meta())):
                self.assertFalse(ml_signal.should_retrain())     # binance model on binance


if __name__ == "__main__":
    unittest.main()
