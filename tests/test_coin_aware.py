"""
Coin-aware analysis — allowlist Phase 1 (2026-12-13).

The three agents were written for Bitcoin: an ETH or SOL cycle got "you are a
Bitcoin analyst", BTC's 55% allocation rule and $15 max, BTC decision history,
BTC Reddit/on-chain/options data presented as if it were about the coin, and
prices rounded to cents (a $0.12 coin's bands all read 0.12).

Run on the VPS:
    cd /var/www/crypto_bot && venv/bin/python -m unittest tests.test_coin_aware -v
"""
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

import pandas as pd

import claude_analyzer as ca
import config
import database
import multi_asset
import news_fetcher as nf
import risk_settings as rs


def snapshot(symbol, price):
    return {"symbol": symbol, "price": price, "change_24h_pct": 1.2, "change_7d_pct": -3.0,
            "vs_sma20_pct": 0.5, "vs_sma50_pct": -1.0, "rsi": 48.0,
            "bb_upper": price * 1.05, "bb_lower": price * 0.95, "volume_24h_btc": 123456.0,
            "fear_greed": 55, "fear_greed_lbl": "Greed", "funding_rate": None,
            "open_interest_btc": None, "open_interest_usd": None, "long_short_ratio": None}


class Analyze(unittest.TestCase):
    """Runs analyze() with every feed stubbed and records what each agent was sent."""

    def setUp(self):
        self.calls = {}
        self.history = []

        def fake_call(agent, system, prompt, max_tokens=400, defaults=None):
            self.calls[agent] = (system, prompt)
            if agent == "decision":
                return {"action": "buy", "trade_usd": 15, "confidence": 0.7}
            return dict(defaults or {})

        feeds = {
            "news_fetcher": {"get_news_context": "CRYPTO NEWS:\n  [CoinDesk] Markets calm",
                             "get_market_sentiment_summary": "neutral",
                             "get_coin_news": "ETH (Ethereum) NEWS (last 12h):\n  [CoinDesk] Ethereum upgrade ships"},
            "social_sentiment": {"get_social_context": "REDDIT r/Bitcoin: bullish",
                                 "get_btc_social_data": {"summary": "bullish"}},
            "onchain_data": {"get_onchain_context": "HASH RATE: rising"},
            "cross_asset": {"get_cross_asset_context": "DXY: down", "get_cross_asset_data": {}},
            "options_data": {"get_options_context": "DERIBIT BTC P/C 0.6", "get_options_data": {}},
            "whale_monitor": {"get_whale_context": "WHALES: BTC accumulation", "get_whale_data": {}},
            "onchain_macro": {"get_onchain_macro_context": "MVRV-Z 1.2", "get_mvrv_z": {}},
            "ws_stream": {"get_ws_context": "", "get_realtime_price": 0.0},
            "grid_dca": {"get_grid_context": "ACTIVE GRID: 3 levels"},
        }
        self.patches = [mock.patch.object(ca, "_call_claude", side_effect=fake_call),
                        mock.patch.object(rs, "_overrides", {}),
                        mock.patch.object(ca.db, "get_active_lessons", return_value=[]),
                        mock.patch.object(ca.db, "get_recent_trades",
                                          side_effect=lambda n=5: self.history[:n]),
                        mock.patch.object(ca.ml_signal, "has_model_for", return_value=False)]
        for mod, fns in feeds.items():
            for fn, ret in fns.items():
                self.patches.append(mock.patch.object(getattr(ca, mod), fn, return_value=ret))
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()

    def run_for(self, symbol, price, coin_amt=0.0, total=200.0):
        port = {"usdt": 100.0, "btc": coin_amt, "total_usd": total}
        return ca.analyze(snapshot(symbol, price), port)

    # ── alts ────────────────────────────────────────────────────────────────

    def test_eth_agents_are_told_it_is_ethereum(self):
        self.run_for("ETH/USDT", 3000.0, coin_amt=0.01)
        for agent in ("market", "sentiment", "decision"):
            system, _ = self.calls[agent]
            self.assertIn("Ethereum (ETH)", system, agent)
        self.assertNotIn("Bitcoin trading", self.calls["decision"][0])
        _, market = self.calls["market"]
        self.assertIn("123,456.0 ETH", market)
        self.assertIn("N/A (no Binance futures market)", market)

    def test_eth_decision_uses_eth_limits_and_whole_portfolio_allocation(self):
        decision = self.run_for("ETH/USDT", 3000.0, coin_amt=0.01, total=300.0)   # $30 of $300
        system, prompt = self.calls["decision"]
        lim = config.asset_limits("ETH/USDT")
        self.assertIn(f"Max trade size: ${lim['max_trade_usd']:g} per action", system)
        alloc = round(lim["max_alloc_pct"] * 100) - 5
        self.assertIn(f"ETH allocation > {alloc}%", system)
        self.assertIn("ETH alloc:  10.0%", prompt)
        self.assertNotIn("BTC", prompt)
        self.assertEqual(decision["trade_usd"], lim["max_trade_usd"])     # 15 clamped

    def test_btc_feeds_are_labelled_as_market_context_for_alts(self):
        self.run_for("ETH/USDT", 3000.0)
        system, prompt = self.calls["sentiment"]
        self.assertIn("ALT-COIN RULES", system)
        self.assertLess(prompt.index("Ethereum upgrade ships"), prompt.index("BTC MARKET CONTEXT"))
        ctx = prompt[prompt.index("BTC MARKET CONTEXT"):]
        for feed in ("REDDIT r/Bitcoin", "HASH RATE", "DERIBIT BTC", "WHALES"):
            self.assertIn(feed, ctx)

    def test_alt_history_and_grid_are_its_own(self):
        self.history = [
            {"created_at": "2026-12-12 08:00", "action": "buy", "price": 97000,
             "decision": {"trade_usd": 10}, "market": {"symbol": "BTC/USDT"}},
            {"created_at": "2026-12-12 04:00", "action": "hold", "price": 3010,
             "decision": {"trade_usd": 0}, "market": {"symbol": "ETH/USDT"}},
            {"created_at": "2026-12-11 04:00", "action": "buy", "price": 96000,
             "decision": {"trade_usd": 5}, "market": {}},                   # legacy = BTC
        ]
        self.run_for("ETH/USDT", 3000.0)
        _, prompt = self.calls["decision"]
        self.assertIn("@$3,010", prompt)
        self.assertNotIn("97,000", prompt)
        self.assertNotIn("ACTIVE GRID", prompt)

        self.run_for("BTC/USDT", 97000.0)
        _, prompt = self.calls["decision"]
        self.assertIn("@$97,000", prompt)
        self.assertIn("@$96,000", prompt)
        self.assertNotIn("3,010", prompt)
        self.assertIn("ACTIVE GRID", prompt)

    # ── BTC keeps its rules ──────────────────────────────────────────────────

    def test_btc_rules_unchanged(self):
        decision = self.run_for("BTC/USDT", 97000.0, coin_amt=0.0005)
        system, prompt = self.calls["decision"]
        self.assertIn("Max trade size: $15 per action", system)
        self.assertIn("BTC allocation > 55%", system)
        self.assertIn("BTC:", prompt)
        s_system, s_prompt = self.calls["sentiment"]
        self.assertIn("covering Bitcoin.", s_system)
        self.assertNotIn("ALT-COIN RULES", s_system)
        self.assertNotIn("BTC MARKET CONTEXT", s_prompt)
        self.assertEqual(decision["trade_usd"], 15.0)
        nf.get_coin_news.assert_not_called()


class CoinNews(unittest.TestCase):
    def test_whole_word_matching(self):
        self.assertTrue(nf._mentions("Solana ETFs see inflows", "SOL", "Solana"))
        self.assertTrue(nf._mentions("SOL breaks $250", "SOL", "Solana"))
        self.assertFalse(nf._mentions("Miners SOLD 2,000 BTC", "SOL", "Solana"))
        self.assertFalse(nf._mentions("Console sales", "SOL", "Solana"))
        self.assertFalse(nf._mentions("Bitcoin hits record", "ETH", "Ethereum"))
        self.assertTrue(nf._mentions("ethereum gas falls", "ETH", "Ethereum"))

    def test_coin_section_or_an_explicit_none(self):
        now = datetime.now(timezone.utc)
        items = [(now, "CoinDesk", "Solana outage resolved"), (now, "CoinDesk", "Fed holds rates")]
        with mock.patch.object(nf, "_fetch_rss", return_value=items), \
             mock.patch.object(config, "NEWS_API_KEY", ""):
            sol = nf.get_coin_news("SOL", "Solana")
            ada = nf.get_coin_news("ADA", "Cardano")
        self.assertIn("Solana outage resolved", sol)
        self.assertNotIn("Fed holds", sol)
        self.assertIn("No Cardano-specific headlines", ada)

    def test_feeds_are_fetched_once_per_cache_window(self):
        now = datetime.now(timezone.utc)
        nf._rss_cache.clear()
        with mock.patch.object(nf, "_fetch_rss_uncached",
                               return_value=[(now, "X", "a"), (now - timedelta(hours=20), "X", "old")]) as f:
            first = nf._fetch_rss("X", "http://feed", nf._cutoff())
            second = nf._fetch_rss("X", "http://feed", nf._cutoff())
        nf._rss_cache.clear()
        self.assertEqual(f.call_count, 1)
        self.assertEqual(first, second)
        self.assertEqual([t for _, _, t in first], ["a"])


class LowPricedCoins(unittest.TestCase):
    def test_snapshot_keeps_significant_figures(self):
        rows = []
        for i in range(168):
            p = 0.12 + 0.002 * ((i % 10) - 5) / 5 + i * 0.00005
            rows.append([i * 3_600_000, p, p * 1.004, p * 0.996, p, 1_000_000 + i])
        ex = mock.Mock()
        ex.fetch_ohlcv.return_value = rows
        no_deriv = {"funding_rate": None, "funding_rate_annual": None, "open_interest_qty": None,
                    "long_short_ratio": None, "long_pct": None, "short_pct": None}
        with mock.patch.object(multi_asset, "get_asset_derivatives", return_value=no_deriv):
            snap = multi_asset.get_asset_snapshot(ex, "DOGE/USDT")
        self.assertNotEqual(snap["bb_upper"], snap["bb_lower"])
        self.assertNotEqual(snap["sma20"], snap["price"])
        self.assertGreater(snap["atr"], 0)
        self.assertAlmostEqual(snap["price"], rows[-1][4], places=5)
        self.assertEqual(multi_asset._px(97123.456), 97123.5)   # BTC-sized: unaffected in practice

    def test_price_columns_are_widened_once(self):
        executed = []

        def fake_execute(sql, params=None, fetch=None):
            executed.append(sql)
            if "information_schema" in sql:
                return {"scale": 2 if params[1] == "price" and params[0] == "trades" else 10}
            return None

        with mock.patch.object(database, "_execute", side_effect=fake_execute):
            database._widen_price_columns()
        alters = [s for s in executed if s.startswith("ALTER")]
        self.assertEqual(alters, ["ALTER TABLE trades MODIFY price DECIMAL(24,10) NOT NULL DEFAULT 0"])


if __name__ == "__main__":
    unittest.main()
