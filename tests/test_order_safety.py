"""
Order safety — fixes from an independent audit of fix/live-trading-safety
(2026-12-14). Each test fails on the code before the fix.

  - the bot cancels only its own orders (tagged client ids; untagged orders
    count as its own only if older than when tagging began)
  - a partly filled or unfilled sell keeps the rest protected
  - buys go in by dollar amount, capped at what you approved
  - /stop says when the halt couldn't be saved; boot fails closed when the
    halt can't be read
  - grid orders (no approval) run on testnet only; the API binds to loopback

The spec-sleeve and live-cycle halves of these fixes are tested in
test_spec_sleeve, test_spec_suggest, test_live_safety and test_size_buttons.

Run on the VPS:
    cd /var/www/crypto_bot && venv/bin/python -m unittest tests.test_order_safety -v
"""
import asyncio
import importlib
import os
import unittest
from pathlib import Path
from unittest import mock

import config
import executor
import main
import risk_manager

SOL = "SOL/USDT"
CUTOFF = 1_765_000_000_000          # when tagging began (ms)


def stop(oid, qty, cid=None, ts=None, trigger=90.0):
    return {"id": oid, "clientOrderId": cid, "timestamp": ts, "side": "sell",
            "type": "stop_loss_limit", "amount": qty, "remaining": qty,
            "price": round(trigger * 0.999, 4), "stopPrice": trigger,
            "info": {"type": "STOP_LOSS_LIMIT"}}


class Ex:
    """Spot exchange fake: open orders, market sells that may fill partly,
    buys by cost, stop placement."""

    def __init__(self, open_orders=(), fill_ratio=1.0, price=100.0):
        self.open_orders = list(open_orders)
        self.fill_ratio, self.price = fill_ratio, price
        self.held = sum(float(o.get("amount") or 0) for o in self.open_orders) or 10.0
        self.cancelled, self.created, self.sells, self.buys = [], [], [], []
        self.markets = {SOL: {"limits": {"cost": {"min": 5.0}, "amount": {"min": 0.001}}}}

    def amount_to_precision(self, symbol, qty):
        return f"{int(qty * 1000) / 1000:.3f}"

    def price_to_precision(self, symbol, price):
        return f"{price:.4f}"

    def fetch_open_orders(self, symbol):
        return list(self.open_orders)

    def fetch_ticker(self, symbol):
        return {"last": self.price}

    def fetch_balance(self):           # what's left after the sells so far
        held = max(0.0, self.held - sum(s * self.fill_ratio for s in self.sells))
        return {"SOL": {"total": held, "free": held}}

    def cancel_order(self, oid, symbol):
        self.cancelled.append(oid)
        self.open_orders = [o for o in self.open_orders if o["id"] != oid]

    def create_market_sell_order(self, symbol, qty, params=None):
        filled = qty * self.fill_ratio
        self.sells.append(qty)
        return {"status": "closed", "filled": filled, "cost": filled * self.price,
                "status": "closed" if filled else "expired"}

    def create_market_buy_order_with_cost(self, symbol, cost, params=None):
        self.buys.append(cost)
        return {"status": "closed", "filled": cost / self.price, "cost": cost}

    def create_order(self, symbol, type, side, amount, price=None, params=None):
        self.created.append({"type": type, "amount": float(amount), "params": params or {}})
        self.open_orders.append({**stop(f"new-{len(self.created)}", float(amount),
                                        cid=(params or {}).get("newClientOrderId"),
                                        trigger=float((params or {}).get("stopPrice") or 0)),
                                 "type": type, "price": price, "info": {"type": type}})
        return {"id": f"new-{len(self.created)}", "status": "open", "type": type, "side": "sell", "amount": float(amount), "remaining": float(amount), "price": price, "stopPrice": (params or {}).get("stopPrice")}


class OnlyOwnOrdersAreCancelled(unittest.TestCase):
    def setUp(self):
        self.ex = Ex([stop("tagged", 1, cid="cbot-sl-abc", ts=CUTOFF + 5),
                      stop("old-manual", 1, cid="web_1a2b", ts=CUTOFF - 5),
                      stop("untagged", 1, cid=None, ts=CUTOFF - 9),
                      stop("yours", 1, cid="web_7f3a", ts=CUTOFF + 9)])

    def test_only_tagged_orders_are_the_bots(self):
        """Re-audit (2026-12-14): untagged orders older than tagging used to
        count as the bot's — which included orders you placed by hand."""
        cancelled = executor._cancel_open_orders(self.ex, SOL)
        self.assertEqual([o["id"] for o in cancelled], ["tagged"])
        self.assertEqual([o["id"] for o in self.ex.open_orders],
                         ["old-manual", "untagged", "yours"])

    def test_placing_a_stop_keeps_your_order_and_tags_the_new_one(self):
        executor._place_exit_orders(self.ex, SOL, 2.0, 90.0)
        self.assertEqual([o["id"] for o in self.ex.open_orders],
                         ["old-manual", "untagged", "yours", "new-1"])
        self.assertTrue(self.ex.created[-1]["params"]["newClientOrderId"].startswith("cbot-sl-"))
        self.assertLessEqual(len(self.ex.created[-1]["params"]["newClientOrderId"]), 36)


class PartialSells(unittest.TestCase):
    def test_partial_take_profit_puts_the_stop_back_on_the_rest(self):
        ex = Ex([stop("s1", 2.0, cid="cbot-sl-1")], fill_ratio=0.5)
        r = executor.take_profit_sell(ex, SOL, 2.0, 80.0, 100.0)
        self.assertTrue(r["success"])
        self.assertTrue(r["partial"])
        self.assertAlmostEqual(r["btc_amount"], 1.0)
        self.assertEqual(r["reprotected_qty"], 1.0)
        self.assertEqual(ex.created[-1]["amount"], 1.0)          # stop on what's left
        self.assertNotIn("stop_lost", r)

    def test_unfilled_sell_is_a_failure_and_the_stop_comes_back(self):
        ex = Ex([stop("s1", 2.0, cid="cbot-sl-1")], fill_ratio=0.0)
        r = executor.take_profit_sell(ex, SOL, 2.0, 80.0, 100.0)
        self.assertFalse(r["success"])                 # `filled or qty` called this a sale
        self.assertIn("did not fill", r["error"])
        self.assertEqual(ex.created[-1]["amount"], 2.0)

    def test_full_fill_leaves_nothing_to_protect(self):
        ex = Ex([stop("s1", 2.0, cid="cbot-sl-1")])
        r = executor.take_profit_sell(ex, SOL, 2.0, 80.0, 100.0)
        self.assertTrue(r["success"])
        self.assertNotIn("partial", r)
        self.assertEqual(ex.created, [])

    def test_failed_partial_reprotection_raises_the_alarm(self):
        ex = Ex([stop("s1", 2.0, cid="cbot-sl-1")], fill_ratio=0.5)
        ex.create_order = mock.Mock(side_effect=Exception("-2010"))
        r = executor.take_profit_sell(ex, SOL, 2.0, 80.0, 100.0)
        self.assertTrue(r["stop_lost"])

    def test_restore_cap_is_shared_across_cancelled_orders(self):
        ex = Ex()
        orders = [stop("a", 2.0, cid="cbot-sl-a"), stop("b", 2.0, cid="cbot-sl-b")]
        self.assertTrue(executor._restore_orders(ex, SOL, orders, max_amount=3.0))
        self.assertEqual([o["amount"] for o in ex.created], [2.0, 1.0])


class BuysSpendAtMostTheAmount(unittest.TestCase):
    def risk(self):
        return risk_manager.TradeRisk(
            recommended_usd=8.0, stop_loss_price=90.0, take_profit_price=120.0,
            trailing_stop_distance=1.0, risk_reward_ratio=2.0, kelly_fraction=0.05,
            atr_multiplier=1.0, position_rationale="test")

    def buy(self, ex, **kw):
        with mock.patch.object(risk_manager, "assess_trade", return_value=self.risk()):
            return executor.execute(ex, {"action": "buy", "confidence": 0.7},
                                    {"symbol": SOL, "price": 100.0},
                                    {"usdt": 150.0, "btc": 0.0, "total_usd": 200.0}, **kw)

    def test_buy_is_placed_by_dollar_amount(self):
        ex = Ex()
        r = self.buy(ex)
        self.assertTrue(r["success"], r["error"])
        self.assertEqual(ex.buys, [8.0])               # quote amount, not a base qty

    def test_the_approved_amount_is_a_ceiling(self):
        ex = Ex()
        r = self.buy(ex, size_scale=2.0, max_usd=6.5)
        self.assertEqual(ex.buys, [6.5])
        self.assertAlmostEqual(r["amount_usd"], 6.5)

    def test_spec_buy_is_placed_by_dollar_amount(self):
        ex = Ex()
        r = executor.spec_buy(ex, SOL, 8.0, 100.0, None, None)
        self.assertTrue(r["success"], r["error"])
        self.assertEqual(ex.buys, [8.0])


class HaltPersistence(unittest.TestCase):
    def test_stop_says_when_the_halt_was_not_saved(self):
        update = mock.MagicMock()
        update.effective_message.reply_text = mock.AsyncMock()

        async def noop(*a, **k):
            return None

        with mock.patch.object(main, "_auth", return_value=True), \
             mock.patch.object(main.db, "set_state", side_effect=Exception("db down")), \
             mock.patch.object(main.db, "log_event"), \
             mock.patch.object(main.ws_stream, "stop", noop), \
             mock.patch.multiple(main, bot_active=True, analysis_loop=None, _ws_tasks=[]):
            asyncio.run(main.cmd_stop(update, None))
        self.assertIn("could NOT be saved", update.effective_message.reply_text.call_args.args[0])

    def test_boot_does_not_trade_when_the_halt_cannot_be_read(self):
        app = mock.MagicMock()
        app.bot.send_message = mock.AsyncMock()
        start = mock.AsyncMock(return_value="started")
        with mock.patch.dict(os.environ, {"BOT_AUTO_START": "true"}), \
             mock.patch.object(main.db, "get_state", side_effect=Exception("db down")), \
             mock.patch.multiple(main, bot_active=False, _start_trading=start):
            asyncio.run(main._post_init(app))
        start.assert_not_called()
        self.assertIn("HALTED", app.bot.send_message.call_args.kwargs["text"])


class GridAndApi(unittest.TestCase):
    def reload(self, **env):
        with mock.patch.dict(os.environ, env):
            importlib.reload(config)
            return config.GRID_ENABLED

    def tearDown(self):
        importlib.reload(config)            # back to the real environment

    def test_grid_runs_on_testnet_only(self):
        self.assertFalse(self.reload(GRID_ENABLED="true", TESTNET="false", EXCHANGE="binance", PAPER="false"))
        self.assertTrue(self.reload(GRID_ENABLED="true", TESTNET="true", EXCHANGE="binance", PAPER="false"))
        self.assertFalse(self.reload(GRID_ENABLED="false", TESTNET="true", EXCHANGE="binance", PAPER="false"))

    def test_api_unit_binds_to_loopback_by_default(self):
        text = (Path(__file__).resolve().parent.parent / "deploy" / "install.sh").read_text()
        self.assertIn('API_HOST="${API_HOST:-127.0.0.1}"', text)
        self.assertIn("--host $API_HOST", text)
        self.assertNotIn("--host 0.0.0.0", text)


if __name__ == "__main__":
    unittest.main()
