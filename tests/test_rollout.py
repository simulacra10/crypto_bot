"""
Alt rollout — allowlist Phase 4 (2026-12-13).

Per-coin numbers in /status and analytics, the one-time review reminder
after ALT_REVIEW_TRADES evaluated alt trades, and the trade windows that
judge trading (Kelly, the loss streak, all-time stats) reading executed
buys/sells only — with several coins analysed a cycle, holds would push
real trades out of a fixed-size window.

Run on the VPS:
    cd /var/www/crypto_bot && venv/bin/python -m unittest tests.test_rollout -v
"""
import asyncio
import unittest
from unittest import mock

import analytics
import config
import main
import risk_manager


def trade(symbol, action="buy", price=100.0, after=None, usd=8.0, market_as_text=False):
    market = {"symbol": symbol} if symbol else {}
    if market_as_text:
        import json
        market = json.dumps(market)
    return {"action": action, "success": 1, "price": price, "price_after_4h": after,
            "amount_usd": usd, "market": market, "outcome": None}


class Rows:
    """db.get_recent_trades over a fixed newest-first list, honouring actionable."""

    def __init__(self, rows):
        self.rows = rows
        self.calls = []

    def __call__(self, n=5, actionable=False):
        self.calls.append((n, actionable))
        rows = [r for r in self.rows
                if not actionable or (r["action"] in ("buy", "sell") and r["success"])]
        return rows[:n]


class TradeWindowsSkipHolds(unittest.TestCase):
    def test_loss_streak_sees_losses_behind_a_wall_of_holds(self):
        rows = Rows([{"action": "hold", "success": 1, "outcome": "missed_opportunity", "id": 99 - i}
                     for i in range(12)]
                    + [{"action": "buy", "success": 1, "outcome": "wrong", "id": 80 - i}
                       for i in range(5)])
        with mock.patch.object(main.db, "get_recent_trades", rows), \
             mock.patch.object(main.db, "get_state", return_value=None):
            self.assertEqual(main._count_consecutive_losses(), 5)
        with mock.patch.object(risk_manager.db, "get_recent_trades", rows):
            self.assertEqual(risk_manager._get_consecutive_losses(), 5)

    def test_kelly_stats_read_executed_trades_only(self):
        rows = Rows([trade("SOL/USDT", "hold")] * 60 + [trade("SOL/USDT", after=110.0)] * 3)
        with mock.patch.object(risk_manager.db, "get_recent_trades", rows):
            stats = risk_manager._get_trade_stats()
        self.assertEqual(rows.calls, [(50, True)])
        self.assertEqual(stats["total_trades"], 3)

    def test_all_time_stats_count_holds_separately(self):
        rows = Rows([trade("BTC/USDT", "hold")] * 600 + [trade("BTC/USDT", after=101.0)])
        with mock.patch.object(analytics.db, "get_recent_trades", rows), \
             mock.patch.object(analytics.db, "count_holds", return_value=600), \
             mock.patch.object(analytics, "_get_snapshots", return_value=[]):
            m = analytics.compute_metrics()
        self.assertEqual((m["total_trades"], m["holds"]), (1, 600))
        self.assertEqual(rows.calls, [(analytics.ALL_TIME_LIMIT, True)])


class PerCoin(unittest.TestCase):
    def test_breakdown_has_net_pnl_and_expectancy_busiest_first(self):
        cost = config.DECISION_COST_PCT
        rows = [trade("SOL/USDT", after=110.0), trade("SOL/USDT", after=95.0),
                trade("SOL/USDT"),                                   # not evaluated yet
                trade("ETH/USDT", after=102.0, market_as_text=True),
                trade(None, after=99.0)]                             # old row → BTC
        per = analytics._per_asset_breakdown(rows)
        self.assertEqual(list(per), ["SOL", "ETH", "BTC"])
        sol = per["SOL"]
        self.assertEqual((sol["trades"], sol["evaluated"], sol["wins"], sol["losses"]),
                         (3, 2, 1, 1))
        expected = 8.0 * ((10 - cost) + (-5 - cost)) / 100
        self.assertAlmostEqual(sol["pnl_usd"], round(expected, 2))
        self.assertAlmostEqual(sol["expectancy_usd"], round(expected / 2, 3))
        self.assertEqual(per["ETH"]["wins"], 1)
        line = analytics.format_per_asset({"SOL": sol})[0]
        self.assertIn("SOL: 3 trades (2 evaluated), 50% WR, net $+0.38", line)

    def test_alt_summary_leaves_out_the_anchors(self):
        rows = Rows([trade("SOL/USDT", after=110.0), trade("XRP/USDT", after=90.0),
                     trade("BTC/USDT", after=120.0), trade("ETH/USDT", after=120.0)])
        with mock.patch.object(analytics.db, "get_recent_trades", rows):
            s = analytics.alt_summary(["BTC/USDT", "ETH/USDT"])
        self.assertEqual(set(s["per_asset"]), {"SOL", "XRP"})
        self.assertEqual((s["evaluated"], s["win_rate"]), (2, 0.5))


class StatusLines(unittest.TestCase):
    def test_each_held_coin_shows_share_entry_and_pnl(self):
        full = {"total_usd": 200.0, "holdings": {
            "BTC": {"amount": 0.0002, "usd_value": 20.0, "price": 100_000.0, "priced": True},
            "SOL": {"amount": 0.05, "usd_value": 7.5, "price": 150.0, "priced": True},
            "ETH": {"amount": 0, "usd_value": 0, "price": 0, "priced": True}}}
        positions = {"SOL/USDT": {"qty": 0.05, "cost": 7.0, "avg_entry": 140.0}}
        with mock.patch.object(main.db, "list_position_symbols", return_value=["SOL/USDT"]), \
             mock.patch.object(main.db, "get_position", side_effect=lambda s: positions[s]), \
             mock.patch.object(main, "_selection", None), \
             mock.patch.object(main.universe, "tradable", return_value=["BTC/USDT", "ETH/USDT"]), \
             mock.patch.object(config, "MAX_OPEN_POSITIONS", 4):
            lines = main._holding_lines(full)
        self.assertEqual(lines[0], "BTC:  0.0002 ($20.00, 10%)")
        self.assertEqual(lines[1], "SOL:  0.05 ($7.50, 4%)  avg $140 → +7.1%")
        self.assertEqual(lines[2], "Positions: 1/4  |  analysing BTC, ETH")


class AltReviewReminder(unittest.TestCase):
    def run_check(self, evaluated, sent=None):
        notes, state = [], {}

        async def fake_notify(text):
            notes.append(text)

        summary = {"evaluated": evaluated, "trades": evaluated + 2, "pnl_usd": 1.25,
                   "win_rate": 0.6, "per_asset": {"SOL": {
                       "trades": evaluated, "evaluated": evaluated, "wins": 0, "losses": 0,
                       "win_rate": 0.6, "volume_usd": 240.0, "pnl_usd": 1.25,
                       "expectancy_usd": 0.04}}}
        with mock.patch.object(main.db, "get_state", return_value=sent), \
             mock.patch.object(main.db, "set_state", side_effect=state.__setitem__), \
             mock.patch.object(main.db, "log_event"), \
             mock.patch.object(main.analytics, "alt_summary", return_value=summary), \
             mock.patch.object(main, "notify", fake_notify), \
             mock.patch.object(config, "ALT_REVIEW_TRADES", 30):
            asyncio.run(main._maybe_alt_review())
        return notes, state

    def test_not_before_the_threshold(self):
        self.assertEqual(self.run_check(29), ([], {}))

    def test_sent_once_at_the_threshold(self):
        notes, state = self.run_check(30)
        self.assertEqual(len(notes), 1)
        self.assertIn("30 alt trades now have an outcome: 60% win rate", notes[0])
        self.assertIn("SOL: 30 trades", notes[0])
        self.assertIn(main.ALT_REVIEW_KEY, state)

    def test_never_repeated(self):
        self.assertEqual(self.run_check(45, sent='{"evaluated": 30}'), ([], {}))


if __name__ == "__main__":
    unittest.main()
