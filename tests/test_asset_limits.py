"""
Phase 0 of multi-coin trading (2026-12-13).

(a) Per-coin limits are ENFORCED. ASSET_CONFIG's max_trade_usd /
    max_alloc_pct used to clamp only the advisory trade_usd; orders were
    sized from the global $6–15 limits and capped at the BTC allocation (60%)
    for every coin. ETH's $10 / 25% limits now bind, unknown coins get small
    defaults, and only the ML model's asset can earn the gate multiplier.
(b) Every coin held is valued, not only config.SYMBOLS — a coin dropped from
    the list while still held used to vanish from the circuit-breaker total.
(c) Tracked positions in coins outside config.SYMBOLS still get their
    take-profit check each cycle.

Run on the VPS:
    cd /var/www/crypto_bot && venv/bin/python -m unittest tests.test_asset_limits -v
"""
import asyncio
import unittest
from unittest import mock

import config
import executor
import main
import multi_asset
import risk_manager

BTC, ETH, SOL = "BTC/USDT", "ETH/USDT", "SOL/USDT"

# A record with a real edge, so Kelly sizes well above every cap
EDGE = {"win_rate": 0.75, "avg_win_pct": 3.0, "avg_loss_pct": 1.0,
        "total_trades": 80, "wins": 60, "losses": 20}


def assess(symbol, price, port):
    return risk_manager.assess_trade(
        "buy", 0.9, {"symbol": symbol, "price": price, "atr": price * 0.005, "atr_pct": 0.5},
        port, stats=EDGE, use_rl=False, consecutive_losses=0)


class AssetLimits(unittest.TestCase):
    def test_configured_coin_uses_its_own_limits(self):
        lim = config.asset_limits(ETH)
        self.assertEqual(lim["max_trade_usd"], config.ASSET_CONFIG[ETH]["max_trade_usd"])
        self.assertEqual(lim["max_alloc_pct"], config.ASSET_CONFIG[ETH]["max_alloc_pct"])

    def test_unknown_coin_gets_the_small_defaults(self):
        lim = config.asset_limits(SOL)
        self.assertEqual(lim["max_trade_usd"], config.DEFAULT_ASSET_LIMITS["max_trade_usd"])
        self.assertEqual(lim["base"], "SOL")

    def test_global_floor_and_ceiling_stay_absolute(self):
        with mock.patch.dict(config.ASSET_CONFIG,
                             {SOL: {"min_trade_usd": 1.0, "max_trade_usd": 500.0}}):
            lim = config.asset_limits(SOL)
        self.assertEqual(lim["min_trade_usd"], config.MIN_TRADE_USD)
        self.assertEqual(lim["max_trade_usd"], config.MAX_TRADE_USD)


class SizingRespectsCoinLimits(unittest.TestCase):
    PORT = {"usdt": 1000.0, "btc": 0.0, "total_usd": 1000.0}

    def test_eth_recommendation_is_capped_at_eths_max(self):
        r = assess(ETH, 2500.0, self.PORT)
        self.assertEqual(r.recommended_usd, config.asset_limits(ETH)["max_trade_usd"])

    def test_btc_keeps_its_higher_cap(self):
        r = assess(BTC, 100_000.0, self.PORT)
        self.assertEqual(r.recommended_usd, config.asset_limits(BTC)["max_trade_usd"])

    def test_unknown_coin_is_capped_at_the_default(self):
        r = assess(SOL, 150.0, self.PORT)
        self.assertEqual(r.recommended_usd, config.DEFAULT_ASSET_LIMITS["max_trade_usd"])

    def test_gate_multiplier_only_for_the_model_asset(self):
        lim_eth, lim_btc = config.asset_limits(ETH), config.asset_limits(BTC)
        eth, gate_e = executor._sized_amount("buy", {"ml_buy_signal": True}, 10.0,
                                             limits=lim_eth, gate_allowed=False)
        btc, gate_b = executor._sized_amount("buy", {"ml_buy_signal": True}, 10.0,
                                             limits=lim_btc, gate_allowed=True)
        self.assertEqual((eth, gate_e), (10.0, False))
        self.assertTrue(gate_b)
        self.assertGreater(btc, 10.0)


class FakeEx:
    def __init__(self, cost_min=5.0):
        self.markets = {s: {"limits": {"cost": {"min": cost_min}, "amount": {"min": 1e-6}}}
                        for s in (BTC, ETH, SOL)}
        self.bought = []

    def amount_to_precision(self, symbol, qty):
        return f"{qty:.6f}"

    def price_to_precision(self, symbol, price):
        return f"{price:.2f}"

    def create_market_buy_order_with_cost(self, symbol, cost, params=None):
        self.bought.append((symbol, cost / 2500.0))
        return {"status": "closed", "filled": cost / 2500.0, "cost": cost}

    def fetch_open_orders(self, symbol):
        return []

    def create_order(self, **kw):
        return {"id": "stop", "status": "open", "type": kw["type"], "side": "sell", "amount": float(kw["amount"]), "remaining": float(kw["amount"]), "price": kw.get("price"), "stopPrice": (kw.get("params") or {}).get("stopPrice")}


class ExecutorAllocationCap(unittest.TestCase):
    def _buy_eth(self, port):
        risk = risk_manager.TradeRisk(
            recommended_usd=10.0, stop_loss_price=2400.0, take_profit_price=2700.0,
            trailing_stop_distance=50.0, risk_reward_ratio=2.0, kelly_fraction=0.05,
            atr_multiplier=1.0, position_rationale="test")
        with mock.patch.object(risk_manager, "assess_trade", return_value=risk):
            return executor.execute(FakeEx(), {"action": "buy", "confidence": 0.7},
                                    {"symbol": ETH, "price": 2500.0}, port, dry_run=True)

    def test_eth_cap_is_a_share_of_the_whole_portfolio(self):
        # $45 ETH of a $200 portfolio: +$10 → 27.5% > ETH's 25% cap
        r = self._buy_eth({"usdt": 100.0, "btc": 45.0 / 2500, "total_usd": 200.0})
        self.assertFalse(r["success"])
        self.assertIn("ETH cap", r["error"])

    def test_buy_within_the_cap_passes(self):
        # $30 ETH + $10 = 20% of $200 ≤ 25%. Without total_usd the executor
        # divided by usdt + ETH only ($130) → 31% and wrongly refused it.
        r = self._buy_eth({"usdt": 100.0, "btc": 30.0 / 2500, "total_usd": 200.0})
        self.assertTrue(r["success"], r.get("error"))


class LockedBalance:
    """ccxt-shaped balance with a coin outside config.SYMBOLS."""

    def __init__(self, extra=None, batched=True):
        self.extra = extra or {"SOL": 0.5}
        self.batched = batched

    def fetch_balance(self):
        totals = {"USDT": 100.0, "BTC": 0.0002, **self.extra}
        bal = {a: {"free": v, "used": 0.0, "total": v} for a, v in totals.items()}
        bal["total"] = dict(totals)
        return bal

    def fetch_tickers(self, symbols):
        if not self.batched:
            raise Exception("not supported")
        px = {BTC: 100_000.0, ETH: 2500.0, SOL: 150.0}
        return {s: {"last": px[s]} for s in symbols if s in px}

    def fetch_ticker(self, symbol):
        if symbol == "SCAM/USDT":
            raise Exception("BadSymbol")
        return {"last": {BTC: 100_000.0, SOL: 150.0}[symbol]}


class EveryHeldCoinIsValued(unittest.TestCase):
    def test_coin_outside_symbols_counts_in_the_total(self):
        with mock.patch.object(config, "SYMBOLS", [BTC, ETH]):
            p = multi_asset.get_full_portfolio(LockedBalance())
        self.assertEqual(p["holdings"]["SOL"]["usd_value"], 75.0)
        self.assertAlmostEqual(p["total_usd"], 100.0 + 20.0 + 75.0)
        self.assertIn("ETH", p["holdings"])          # configured coins always listed

    def test_unpriceable_coin_is_flagged_not_fatal(self):
        with mock.patch.object(config, "SYMBOLS", [BTC]):
            p = multi_asset.get_full_portfolio(
                LockedBalance(extra={"SOL": 0.5, "SCAM": 1000.0}, batched=False))
        self.assertFalse(p["holdings"]["SCAM"]["priced"])
        self.assertEqual(p["holdings"]["SCAM"]["usd_value"], 0)
        self.assertAlmostEqual(p["total_usd"], 100.0 + 20.0 + 75.0)

    def test_sub_cent_prices_keep_their_precision(self):
        class Pepe(LockedBalance):
            def fetch_tickers(self, symbols):
                return {s: {"last": 0.0000123 if s == "PEPE/USDT" else 100_000.0}
                        for s in symbols}
        with mock.patch.object(config, "SYMBOLS", [BTC]):
            p = multi_asset.get_full_portfolio(Pepe(extra={"PEPE": 1_000_000.0}))
        self.assertGreater(p["holdings"]["PEPE"]["price"], 0)
        self.assertAlmostEqual(p["holdings"]["PEPE"]["usd_value"], 12.3)


class UnlistedPositionsKeepTheirExit(unittest.TestCase):
    def test_take_profit_runs_for_tracked_coins_outside_symbols(self):
        checked = []

        async def fake_tp(ex, snap):
            checked.append(snap)
            return False

        ex = mock.MagicMock()
        ex.fetch_ticker.return_value = {"last": 150.0}
        with mock.patch.object(config, "SYMBOLS", [BTC, ETH]), \
             mock.patch.multiple(main, exchange=ex, bot_active=True, _check_take_profit=fake_tp), \
             mock.patch.object(main.db, "list_position_symbols", return_value=[BTC, SOL]):
            asyncio.run(main._manage_unlisted_positions())
        self.assertEqual(checked, [{"symbol": SOL, "price": 150.0}])


if __name__ == "__main__":
    unittest.main()
