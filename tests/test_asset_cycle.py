"""
Merged per-asset cycle + ML scoped to the asset it was trained on (2026-12-13).

(a) ml_signal.predict() always used BTC/USDT data, and the ETH cycle called it
    too — so a BTC gate sized ETH buys at 3x, put BTC's signal in ETH's
    prompt and raised "ETH BUY gate" alerts. Other assets now get no ML.
(b) BTC and ETH had separate copies of the cycle. One _run_asset_cycle()
    now runs for every symbol in config.SYMBOLS.
(c) Portfolio-phase failures propagate so _loop's CYCLE_FAILURE_HALT
    breaker can count them (run_cycle swallowed every exception before).

Run on the VPS:
    cd /var/www/crypto_bot && venv/bin/python -m unittest tests.test_asset_cycle -v
"""
import asyncio
import unittest
from unittest import mock

import config
import main
import ml_signal

BTC, ETH = "BTC/USDT", "ETH/USDT"


def snap(symbol, price):
    return {"symbol": symbol, "price": price, "rsi": 50.0, "fear_greed": 50,
            "fear_greed_lbl": "Neutral", "tf_direction": "bullish", "tf_agreement": 3,
            "bb_upper": price * 1.1, "bb_lower": price * 0.9, "atr": price * 0.01,
            "atr_pct": 1.0}


def full_port(btc_usd=20.0, eth_usd=10.0, usdt=170.0):
    total = usdt + btc_usd + eth_usd
    return {"usdt": usdt, "usdt_total": usdt, "total_usd": total,
            "total_crypto_usd": btc_usd + eth_usd,
            "crypto_alloc_pct": (btc_usd + eth_usd) / total * 100,
            "holdings": {"BTC": {"amount": btc_usd / 100_000, "usd_value": btc_usd},
                         "ETH": {"amount": eth_usd / 2500, "usd_value": eth_usd}}}


class MlScopedToTrainedAsset(unittest.TestCase):
    def test_only_the_trained_symbol_has_a_model(self):
        self.assertTrue(ml_signal.has_model_for(BTC))
        self.assertFalse(ml_signal.has_model_for(ETH))

    def test_eth_prediction_never_loads_the_btc_model_or_fetches_data(self):
        ex = mock.MagicMock()
        with mock.patch.object(ml_signal, "_load_model") as load, \
             mock.patch.object(ml_signal, "_market_data_exchange") as data_ex:
            result = ml_signal.predict(ex, ETH)
        load.assert_not_called()
        data_ex.assert_not_called()
        self.assertFalse(result["ml_available"])
        self.assertIsNone(result["ml_probability_up"])

    def test_context_reuses_a_given_prediction(self):
        with mock.patch.object(ml_signal, "predict") as predict:
            self.assertEqual(ml_signal.get_ml_context(None, ETH, data={"ml_available": False}), "")
        predict.assert_not_called()


class CycleHarness(unittest.TestCase):
    """main.* collaborators replaced with fakes; records what each asset did."""

    def setUp(self):
        self.analyzed: list[str] = []
        self.executed: list[str] = []
        self.events: list[tuple] = []
        self.trades: list[dict] = []
        self.notes: list[str] = []
        self.decisions = {BTC: "buy", ETH: "buy"}
        self.analyze_error: dict[str, Exception] = {}

        async def fake_notify(text, *a, **k):
            self.notes.append(text)

        async def ok(*a, **k):
            return True

        async def nothing(*a, **k):
            return None

        def fake_analyze(s, port, exchange=None):
            sym = s["symbol"]
            self.analyzed.append(sym)
            if sym in self.analyze_error:
                raise self.analyze_error[sym]
            return {"action": self.decisions[sym], "trade_usd": 8.0, "confidence": 0.7,
                    "risk": "low", "reason": "test", "signals": [],
                    "ml_buy_signal": False, "ml_sell_signal": False}

        def fake_execute(ex, decision, s, port, size_scale=1.0, dry_run=False,
                         max_usd=None, guard=None):
            if not dry_run:
                self.executed.append(s["symbol"])
            return {"action": decision["action"], "success": True, "submitted": not dry_run,
                    "amount_usd": 8.0, "btc_amount": 0.0001, "planned_usd": 8.0,
                    "planned_qty": 0.0001, "error": None}

        md = mock.MagicMock()
        md.get_market_snapshot.side_effect = lambda ex: snap(BTC, 100_000.0)
        md.get_portfolio.return_value = {"usdt": 170.0, "btc": 0.0002}
        md.get_fear_greed.return_value = {"value": 50, "label": "Neutral"}
        multi = mock.MagicMock()
        multi.get_asset_snapshot.side_effect = lambda ex, sym: {
            k: v for k, v in snap(sym, 2500.0).items() if not k.startswith("fear")}
        multi.get_full_portfolio.side_effect = lambda ex: full_port()
        db = mock.MagicMock()
        db.save_snapshot.return_value = 200.0
        db.log_event.side_effect = lambda *a, **k: self.events.append(a)
        db.log_trade.side_effect = lambda r, d, s: self.trades.append(
            {"symbol": s["symbol"], "result": r})
        self_corr = mock.MagicMock()
        self_corr.evaluate_and_learn.return_value = []

        self.patches = [
            mock.patch.multiple(
                main, md=md, multi_asset=multi, db=db, self_correction=self_corr,
                attribution=mock.MagicMock(), analytics=mock.MagicMock(),
                notify=fake_notify, _check_circuit_breakers=ok,
                _check_take_profit=nothing, _maybe_gate_alert=nothing,
                _check_execution_health=nothing, _warn_if_unprotected=nothing,
                request_confirmation=ok, exchange=mock.MagicMock(),
                bot_active=True, baseline_usd=None, _sizing_scale=1.0,
                _last_ml_prediction=None, _last_ml_price=None, _selection=None,
            ),
            mock.patch.object(main.claude_analyzer, "analyze", side_effect=fake_analyze),
            mock.patch.object(main.executor, "execute", side_effect=fake_execute),
            mock.patch.object(config, "SYMBOLS", [BTC, ETH]),
            mock.patch.object(config, "TESTNET", True),
            mock.patch.object(main.spec_sleeve, "load",
                              side_effect=lambda: {"positions": {}, "realised_pnl": 0.0}),
        ]
        for p in self.patches:
            p.start()
        self.md, self.multi, self.db = md, multi, db

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()

    def run_cycle(self):
        asyncio.run(main.run_cycle())


class MergedCycle(CycleHarness):
    def test_every_configured_asset_runs_through_the_same_pipeline(self):
        self.run_cycle()
        self.assertEqual(self.analyzed, [BTC, ETH])
        self.assertEqual(self.executed, [BTC, ETH])
        self.assertEqual([t["symbol"] for t in self.trades], [BTC, ETH])

    def test_btc_reuses_the_portfolio_snapshot_and_eth_gets_its_own(self):
        self.run_cycle()
        self.assertEqual(self.md.get_market_snapshot.call_count, 1)
        self.multi.get_asset_snapshot.assert_called_once_with(mock.ANY, ETH)

    def test_trade_event_names_stay_stable_for_reports(self):
        self.run_cycle()
        names = [e[0] for e in self.events]
        self.assertIn("trade", names)
        self.assertIn("trade_eth", names)

    def test_a_breaker_trip_stops_every_asset(self):
        async def tripped(total):
            return False
        with mock.patch.object(main, "_check_circuit_breakers", tripped):
            self.run_cycle()
        self.assertEqual(self.analyzed, [])

    def test_a_halt_during_btc_stops_eth(self):
        def halt_then_hold(s, port, exchange=None):
            self.analyzed.append(s["symbol"])
            main.bot_active = False
            return {"action": "hold", "trade_usd": 0.0, "confidence": 0.5,
                    "risk": "low", "reason": "x", "signals": []}
        with mock.patch.object(main.claude_analyzer, "analyze", side_effect=halt_then_hold):
            self.run_cycle()
        self.assertEqual(self.analyzed, [BTC])
        self.assertEqual(self.executed, [])

    def test_one_asset_failing_does_not_block_the_next(self):
        self.analyze_error[BTC] = RuntimeError("claude timeout")
        self.run_cycle()
        self.assertEqual(self.executed, [ETH])
        self.assertTrue(any(e[0] == "error" and "BTC" in e[1] for e in self.events))

    def test_portfolio_phase_failure_reaches_the_failure_breaker(self):
        self.md.get_market_snapshot.side_effect = RuntimeError("exchange down")
        with self.assertRaises(RuntimeError):
            self.run_cycle()
        self.assertEqual(self.analyzed, [])

    def test_eth_allocation_cap_blocks_the_buy(self):
        # ETH at 25% of the book, cap is ASSET_CONFIG max_alloc_pct
        cap = config.ASSET_CONFIG[ETH]["max_alloc_pct"]
        self.multi.get_full_portfolio.side_effect = lambda ex: full_port(
            btc_usd=0.0, eth_usd=cap * 100 + 1, usdt=100 - cap * 100 - 1 + 0.0)
        self.decisions[BTC] = "hold"
        self.run_cycle()
        eth_trade = [t for t in self.trades if t["symbol"] == ETH][0]
        self.assertEqual(eth_trade["result"]["action"], "hold")

    def test_live_rejection_is_logged_for_every_asset(self):
        async def reject(*a, **k):
            return False
        with mock.patch.object(config, "TESTNET", False), \
             mock.patch.object(main, "request_confirmation", reject):
            self.run_cycle()
        self.assertEqual(self.executed, [])
        rejected = [t["symbol"] for t in self.trades
                    if t["result"].get("error") == "user_rejected"]
        self.assertEqual(rejected, [BTC, ETH])   # ETH rejections were never logged

    def test_ml_drift_tracking_only_follows_the_model_asset(self):
        def with_ml(s, port, exchange=None):
            self.analyzed.append(s["symbol"])
            return {"action": "hold", "trade_usd": 0.0, "confidence": 0.5, "risk": "low",
                    "reason": "x", "signals": [], "ml_prediction": f"up-{s['symbol']}"}
        with mock.patch.object(main.claude_analyzer, "analyze", side_effect=with_ml):
            self.run_cycle()
        self.assertEqual(main._last_ml_prediction, f"up-{BTC}")
        self.assertEqual(main._last_ml_price, 100_000.0)


class CycleSummary(unittest.TestCase):
    def test_summary_is_valid_markdown_v2(self):
        from tests.test_live_safety import unescaped_reserved
        decision = {"action": "buy", "confidence": 0.7, "reason": "RSI 31.5 (oversold) + MACD cross!",
                    "market_assessment": "up-trend, 2.1% above EMA", "news_sentiment": "mixed (+0.2)",
                    "ml_prediction": "up", "ml_probability": 0.63}
        s = dict(snap(ETH, 2600.55), funding_rate=0.01, long_short_ratio=1.2)
        with mock.patch.object(main, "analytics", mock.MagicMock(
                format_compact_report=lambda: "WR 55.0% | PnL +1.2%")):
            msg = main._cycle_summary(decision, s, "ETH", 201.37, {"error": "Low USDT (need $6.06)"})
        self.assertEqual(unescaped_reserved(msg), [], msg)


if __name__ == "__main__":
    unittest.main()
