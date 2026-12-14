"""
Size buttons on the live approval prompt (2026-12-13).

½× / 1× / 2× let you lean in or out of a trade the bot proposes. The choice
multiplies the executor's own risk-managed size and is still clamped to the
coin's limits; buttons only appear when their dry run succeeds and gives a
different amount from 1×.

Run on the VPS:
    cd /var/www/crypto_bot && venv/bin/python -m unittest tests.test_size_buttons -v
"""
import asyncio
import unittest
from types import SimpleNamespace
from unittest import mock

import config
import executor
import main
from tests.test_asset_cycle import BTC, ETH, CycleHarness, full_port

LIM = config.asset_limits(BTC)   # $6–15


class ScaledSizing(unittest.TestCase):
    def test_double_never_exceeds_the_coins_max(self):
        amount, _ = executor._sized_amount("buy", {}, 12.0, size_scale=2.0, limits=LIM)
        self.assertEqual(amount, LIM["max_trade_usd"])

    def test_double_below_the_max_is_honoured(self):
        amount, _ = executor._sized_amount("buy", {}, 7.0, size_scale=2.0, limits=LIM)
        self.assertEqual(amount, 14.0)

    def test_half_is_floored_at_the_coins_min(self):
        amount, _ = executor._sized_amount("buy", {}, 8.0, size_scale=0.5, limits=LIM)
        self.assertEqual(amount, LIM["min_trade_usd"])

    def test_gate_trade_doubled_stops_at_the_gate_ceiling(self):
        amount, gate = executor._sized_amount("buy", {"ml_buy_signal": True}, 15.0,
                                              size_scale=2.0, limits=LIM)
        self.assertTrue(gate)
        self.assertEqual(amount, config.MAX_GATE_TRADE_USD)


def labels(kb):
    return [[b.text for b in row] for row in kb.inline_keyboard]


def ok(usd):
    return {"success": True, "planned_usd": usd}


class ApprovalKeyboard(unittest.TestCase):
    def test_all_three_sizes_when_they_differ(self):
        kb = main._approval_keyboard("id", ok(8.0), {0.5: ok(6.0), 2.0: ok(15.0)})
        self.assertEqual(labels(kb), [["½× $6.00", "2× $15.00"],
                                      ["✅ Execute $8.00", "❌ Cancel"]])

    def test_sizes_that_change_nothing_are_hidden(self):
        # already at the max → 2× would be the same order
        kb = main._approval_keyboard("id", ok(15.0), {0.5: ok(7.5), 2.0: ok(15.0)})
        self.assertEqual(labels(kb)[0], ["½× $7.50"])

    def test_sizes_the_executor_would_refuse_are_hidden(self):
        refused = {"success": False, "error": "Would exceed 60% BTC cap"}
        kb = main._approval_keyboard("id", ok(8.0), {0.5: ok(8.0), 2.0: refused})
        self.assertEqual(labels(kb), [["✅ Execute $8.00", "❌ Cancel"]])

    def test_callback_data_fits_telegrams_64_byte_limit(self):
        cid = "0" * 36
        kb = main._approval_keyboard(cid, ok(8.0), {0.5: ok(6.0), 2.0: ok(15.0)})
        for row in kb.inline_keyboard:
            for b in row:
                self.assertLessEqual(len(b.callback_data.encode()), 64)


class CallbackSetsTheScale(unittest.TestCase):
    def _press(self, action):
        event, verdict = asyncio.Event(), {"approved": False, "scale": 0.0}
        main._pending["cid"] = (event, verdict)
        query = mock.MagicMock()
        query.data = f"{action}_cid"
        query.answer = mock.AsyncMock()
        update = SimpleNamespace(callback_query=query,
                                 effective_chat=SimpleNamespace(id=111),
                                 effective_user=SimpleNamespace(id=111))
        with mock.patch.multiple(config, TELEGRAM_CHAT_ID="111", TELEGRAM_ALLOWED_USER_IDS=set()), \
             mock.patch.object(main.db, "update_confirmation_status"):
            asyncio.run(main.handle_callback(update, None))
        main._pending.pop("cid", None)
        return verdict, event.is_set()

    def test_each_button(self):
        for action, scale in (("half", 0.5), ("approve", 1.0), ("double", 2.0), ("reject", 0.0)):
            verdict, fired = self._press(action)
            self.assertEqual(verdict["scale"], scale, action)
            self.assertEqual(verdict["approved"], scale > 0, action)
            self.assertTrue(fired)

    def test_unknown_action_is_ignored(self):
        verdict, fired = self._press("triple")
        self.assertFalse(fired)
        self.assertFalse(verdict["approved"])


class CycleExecutesTheChosenSize(CycleHarness):
    def test_choosing_double_reaches_the_executor(self):
        scales, asked = [], []

        def record(ex, decision, s, port, size_scale=1.0, dry_run=False, max_usd=None,
                   guard=None):
            scales.append((s["symbol"], size_scale, dry_run))
            return {"action": decision["action"], "success": True, "submitted": not dry_run,
                    "amount_usd": 8.0 * size_scale, "btc_amount": 0.0001,
                    "planned_usd": 8.0 * size_scale, "planned_qty": 0.0001, "error": None}

        async def choose_double(decision, snap, port, timeout=300, preview=None,
                                size_options=None):
            asked.append(sorted(size_options))
            return 2.0 if snap["symbol"] == BTC else 0.0

        main.exchange.fetch_ticker.side_effect = lambda sym: {   # unchanged since analysis
            "last": 100_000.0 if sym == BTC else 2500.0}
        with mock.patch.object(config, "TESTNET", False), \
             mock.patch.object(main.executor, "execute", side_effect=record), \
             mock.patch.object(main, "request_confirmation", choose_double):
            self.run_cycle()

        self.assertEqual(asked, [[0.5, 2.0], [0.5, 2.0]])
        self.assertIn((BTC, 2.0, False), scales)                 # executed at 2×
        self.assertFalse(any(s == ETH and not dry for s, _, dry in scales))  # ETH rejected
        btc = [t for t in self.trades if t["symbol"] == BTC][0]
        self.assertTrue(btc["result"]["success"])


class CycleRechecksAfterApproval(CycleHarness):
    """Live approval can take 5 minutes: what it relied on is checked again."""

    def setUp(self):
        super().setUp()
        self.calls = []
        self.price = {BTC: 100_000.0, ETH: 2500.0}
        main.exchange.fetch_ticker.side_effect = lambda sym: {"last": self.price[sym]}

    def run_live(self, answer=1.0, during=None):
        def record(ex, decision, s, port, size_scale=1.0, dry_run=False, max_usd=None,
                   guard=None):
            if not dry_run:
                self.calls.append((s["symbol"], size_scale, max_usd, s["price"]))
            return {"action": decision["action"], "success": True, "submitted": not dry_run,
                    "amount_usd": 8.0 * size_scale, "btc_amount": 0.0001,
                    "planned_usd": 8.0 * size_scale, "planned_qty": 0.0001, "error": None}

        async def approve(decision, snap, port, timeout=300, preview=None, size_options=None):
            if during:
                during(snap["symbol"])
            return answer if snap["symbol"] == BTC else 0.0

        with mock.patch.object(config, "TESTNET", False), \
             mock.patch.object(main.executor, "execute", side_effect=record), \
             mock.patch.object(main, "request_confirmation", approve):
            self.run_cycle()

    def test_the_amount_you_approved_is_the_ceiling(self):
        self.run_live(answer=2.0)
        self.assertEqual(self.calls, [(BTC, 2.0, 16.0, 100_000.0)])

    def test_a_stop_and_start_while_you_decide_places_nothing(self):
        with mock.patch.object(main, "_session_id", 1):
            self.run_live(during=lambda sym: setattr(main, "_session_id", 2))
        self.assertEqual(self.calls, [])

    def test_a_stop_while_you_decide_places_nothing(self):
        self.run_live(during=lambda sym: setattr(main, "bot_active", False))
        self.assertEqual(self.calls, [])
        self.assertTrue(any("not placed" in n for n in self.notes), self.notes)

    def test_a_price_jump_while_you_decide_places_nothing(self):
        self.run_live(during=lambda sym: self.price.update({BTC: 103_000.0}))
        self.assertEqual(self.calls, [])
        self.assertTrue(any("price moved" in n for n in self.notes), self.notes)

    def test_small_moves_execute_at_the_fresh_price(self):
        self.run_live(during=lambda sym: self.price.update({BTC: 100_500.0}))
        self.assertEqual(self.calls, [(BTC, 1.0, 8.0, 100_500.0)])

    def test_a_cap_reached_while_you_decide_places_nothing(self):
        def fill_btc(sym):
            self.multi.get_full_portfolio.side_effect = lambda ex: full_port(btc_usd=400.0)  # 69% > 60%
        self.run_live(during=fill_btc)
        self.assertEqual(self.calls, [])
        self.assertTrue(any("already at" in n for n in self.notes), self.notes)


class RequestConfirmationReturnsTheScale(unittest.TestCase):
    def _run(self, press, timeout=1):
        bot = mock.MagicMock()
        bot.send_message = mock.AsyncMock(return_value=SimpleNamespace(message_id=1))
        bot.edit_message_text = mock.AsyncMock()

        async def scenario():
            task = asyncio.create_task(main.request_confirmation(
                {"action": "buy", "trade_usd": 8.0, "confidence": 0.7, "risk": "low",
                 "reason": "r"},
                {"symbol": BTC, "price": 100_000.0}, {"usdt": 100.0, "btc": 0.0},
                timeout=timeout, preview={**ok(8.0), "planned_qty": 0.00008}, size_options={0.5: ok(6.0), 2.0: ok(15.0)}))
            await asyncio.sleep(0)            # let it register and send
            if press:
                (cid,) = list(main._pending)
                event, verdict = main._pending[cid]
                verdict.update(approved=True, scale=APPROVAL[press])
                event.set()
            return await task

        with mock.patch.object(main, "tg_app", SimpleNamespace(bot=bot)), \
             mock.patch.multiple(main.db, save_pending_confirmation=mock.MagicMock(),
                                 update_confirmation_status=mock.MagicMock()):
            scale = asyncio.run(scenario())
        return scale, bot.edit_message_text.call_args.kwargs["text"]

    def test_double_returns_two_and_says_what_runs(self):
        from tests.test_live_safety import unescaped_reserved
        scale, text = self._run("double")
        self.assertEqual(scale, 2.0)
        self.assertIn("Executing 2× $15\\.00", text)
        self.assertEqual(unescaped_reserved(text), [], text)

    def test_timeout_returns_zero(self):
        scale, text = self._run(None, timeout=0.05)
        self.assertEqual(scale, 0.0)
        self.assertIn("Expired", text)


APPROVAL = main.APPROVAL_SCALES


class TakeProfitPromptHasNoSizeButtons(unittest.TestCase):
    def test_plain_keyboard_without_options(self):
        kb = main._approval_keyboard("id", {"planned_usd": 50.0}, None)
        self.assertEqual(labels(kb), [["✅ Execute $50.00", "❌ Cancel"]])


if __name__ == "__main__":
    unittest.main()
