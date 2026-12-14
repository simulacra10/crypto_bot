"""
/risk — human-set risk limits with hard ceilings (2026-12-13).

Settings move freely inside [floor, ceiling]; ceilings live in
config.RISK_CEILINGS (code change to raise). Circuit breakers can only be
tightened from chat. Overrides persist in bot_state and are clamped on read.

Run on the VPS:
    cd /var/www/crypto_bot && venv/bin/python -m unittest tests.test_risk_settings -v
"""
import asyncio
import datetime
import json
import unittest
from types import SimpleNamespace
from unittest import mock

import config
import executor
import main
import risk_settings as rs

ETH = "ETH/USDT"


class RiskSettingsCase(unittest.TestCase):
    """Fresh overrides per test; persistence goes to a dict, not the database."""

    def setUp(self):
        self.store = {}
        self.patches = [
            mock.patch.object(rs, "_overrides", {}),
            mock.patch("database.set_state", side_effect=lambda k, v: self.store.__setitem__(k, v)),
            mock.patch("database.get_state", side_effect=lambda k: self.store.get(k)),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()


class Defaults(RiskSettingsCase):
    def test_untouched_settings_equal_config(self):
        self.assertEqual(rs.get("max_trade"), config.MAX_TRADE_USD)
        self.assertEqual(rs.get("max_gate_trade"), config.MAX_GATE_TRADE_USD)
        self.assertEqual(rs.get("max_crypto"), config.MAX_TOTAL_CRYPTO_PCT)
        self.assertEqual(rs.get("daily_loss_halt"), config.DAILY_LOSS_HALT_PCT)
        self.assertEqual(config.asset_limits(ETH)["max_trade_usd"],
                         config.ASSET_CONFIG[ETH]["max_trade_usd"])


class Changing(RiskSettingsCase):
    def test_value_inside_the_range_takes_effect_and_persists(self):
        label, old, new = rs.set_value(["max_trade"], "12")
        self.assertEqual((label, old, new), ("max_trade", "$15.00", "$12.00"))
        self.assertEqual(rs.get("max_trade"), 12.0)
        self.assertEqual(json.loads(self.store[rs.STATE_KEY]), {"max_trade": 12.0})

    def test_percent_settings_take_percent(self):
        rs.set_value(["max_crypto"], "70")
        self.assertAlmostEqual(rs.get("max_crypto"), 0.70)
        rs.set_value(["max_crypto"], "65%")
        self.assertAlmostEqual(rs.get("max_crypto"), 0.65)

    def test_above_the_ceiling_is_refused_not_clamped(self):
        with self.assertRaisesRegex(ValueError, "RISK_CEILINGS"):
            rs.set_value(["max_trade"], str(config.RISK_CEILINGS["max_trade_usd"] + 1))
        self.assertEqual(rs.get("max_trade"), config.MAX_TRADE_USD)   # unchanged

    def test_breakers_can_tighten_but_not_loosen(self):
        rs.set_value(["daily_loss_halt"], "1.5")
        self.assertAlmostEqual(rs.get("daily_loss_halt"), 0.015)
        with self.assertRaisesRegex(ValueError, "only be tightened"):
            rs.set_value(["daily_loss_halt"], str(config.DAILY_LOSS_HALT_PCT * 100 + 1))

    def test_bad_input_is_explained(self):
        for args, raw, msg in ((["max_trade"], "abc", "isn't a number"),
                               (["max_trade"], "12%", "dollars"),
                               (["nope"], "1", "unknown setting")):
            with self.assertRaisesRegex(ValueError, msg):
                rs.set_value(args, raw)

    def test_reset_one_and_all(self):
        rs.set_value(["max_trade"], "12")
        rs.set_value(["max_crypto"], "70")
        rs.reset(["max_trade"])
        self.assertEqual(rs.get("max_trade"), config.MAX_TRADE_USD)
        self.assertAlmostEqual(rs.get("max_crypto"), 0.70)
        rs.reset()
        self.assertEqual(rs.get("max_crypto"), config.MAX_TOTAL_CRYPTO_PCT)

    def test_overrides_survive_a_restart(self):
        rs.set_value(["ETH", "max_alloc"], "20")
        rs._overrides.clear()                       # "restart"
        rs.load()
        self.assertAlmostEqual(config.asset_limits(ETH)["max_alloc_pct"], 0.20)


class PerCoin(RiskSettingsCase):
    def test_coin_override_reaches_the_limits_used_for_orders(self):
        rs.set_value(["ETH", "max_trade"], "8")
        rs.set_value(["eth", "max_alloc"], "20")    # case-insensitive coin
        lim = config.asset_limits(ETH)
        self.assertEqual(lim["max_trade_usd"], 8.0)
        self.assertAlmostEqual(lim["max_alloc_pct"], 0.20)

    def test_coin_cannot_exceed_the_global_max(self):
        with self.assertRaisesRegex(ValueError, "raise that first"):
            rs.set_value(["ETH", "max_trade"], "20")
        rs.set_value(["max_trade"], "25")
        rs.set_value(["ETH", "max_trade"], "20")
        self.assertEqual(config.asset_limits(ETH)["max_trade_usd"], 20.0)

    def test_lowering_the_global_max_cuts_coin_overrides_back(self):
        rs.set_value(["max_trade"], "25")
        rs.set_value(["ETH", "max_trade"], "20")
        rs.set_value(["max_trade"], "9")
        self.assertEqual(config.asset_limits(ETH)["max_trade_usd"], 9.0)


class Enforcement(RiskSettingsCase):
    def test_gate_ceiling_follows_the_setting(self):
        rs.set_value(["max_gate_trade"], "20")
        amount, gate = executor._sized_amount("buy", {"ml_buy_signal": True}, 15.0,
                                              limits=config.asset_limits("BTC/USDT"))
        self.assertTrue(gate)
        self.assertEqual(amount, 20.0)

    def test_tightened_daily_halt_trips_earlier(self):
        rs.set_value(["daily_loss_halt"], "1")
        today = datetime.date.today().isoformat()
        iso = datetime.date.today().isocalendar()

        async def nothing(*a, **k):
            return None

        with mock.patch.multiple(main, bot_active=True, _daily_start_usd=200.0,
                                 _daily_date=today, _weekly_start_usd=200.0,
                                 _weekly_key=f"{iso[0]}-W{iso[1]:02d}",
                                 _session_peak_usd=200.0, _persist_halt=lambda *a: None,
                                 notify=nothing), \
             mock.patch.object(main.db, "log_event"):
            ok = asyncio.run(main._check_circuit_breakers(197.0))   # -1.5% < default 3%
            halted = not main.bot_active
        self.assertFalse(ok)
        self.assertTrue(halted)


class Command(RiskSettingsCase):
    def _send(self, *args, user=111):
        # As Telegram sends a command typed into an edited message: no
        # update.message, only edited_message (what effective_message gives)
        update = SimpleNamespace(effective_chat=SimpleNamespace(id=111),
                                 effective_user=SimpleNamespace(id=user),
                                 message=None,
                                 effective_message=SimpleNamespace(reply_text=mock.AsyncMock()))
        with mock.patch.multiple(config, TELEGRAM_CHAT_ID="111", TELEGRAM_ALLOWED_USER_IDS=set()), \
             mock.patch.object(main.db, "log_event") as log:
            asyncio.run(main.cmd_risk(update, SimpleNamespace(args=list(args))))
        reply = update.effective_message.reply_text
        return (reply.call_args.args[0] if reply.called else None), log

    def test_show(self):
        text, _ = self._send()
        self.assertIn("max_trade", text)
        self.assertIn("ETH max_alloc", text)

    def test_set_replies_and_logs(self):
        text, log = self._send("ETH", "max_trade", "8")
        self.assertEqual(text, "✅ ETH max_trade: $10.00 → $8.00")
        self.assertEqual(log.call_args.args[0], "risk_setting")

    def test_refusal_is_a_reply_not_a_crash(self):
        text, log = self._send("max_trade", "999")
        self.assertTrue(text.startswith("⚠️"))
        log.assert_not_called()

    def test_reset(self):
        self._send("max_trade", "12")
        text, _ = self._send("reset", "max_trade")
        self.assertIn("Reset max_trade", text)
        self.assertEqual(rs.get("max_trade"), config.MAX_TRADE_USD)

    def test_strangers_are_ignored(self):
        text, _ = self._send("max_trade", "30", user=999)
        self.assertIsNone(text)
        self.assertEqual(rs.get("max_trade"), config.MAX_TRADE_USD)


if __name__ == "__main__":
    unittest.main()
