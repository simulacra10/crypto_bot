"""
Anomaly alerts (2026-09-26): the WebSocket detector fired 3,000+ volume-spike
warnings and every one went to Telegram — pure noise, since the bot takes no
action on a warning-level event. Rule: an anomaly is announced only when it
leads to an action (an emergency analysis, which announces itself once with
the trigger and then reports its decision), or is critical while the bot is
halted and cannot act.

Run on the VPS:
    cd /var/www/crypto_bot && venv/bin/python -m unittest tests.test_anomaly_alerts -v
"""
import asyncio
import unittest

import main
import ws_stream


def _event(event_type, severity, symbol="btcusdt", price=84_000.0, change=-2.4):
    return ws_stream.AnomalyEvent(
        event_type=event_type, severity=severity, symbol=symbol,
        price=price, change_pct=change, detail=f"{event_type} detail")


class AnomalyAlerts(unittest.TestCase):
    def setUp(self):
        self.sent: list[str] = []
        self._orig = (main.notify, main.bot_active, main._emergency_event,
                      getattr(main, "_emergency_trigger", None), main._last_emergency_at)

        async def fake_notify(text, *a, **k):
            self.sent.append(text)

        main.notify = fake_notify
        main.bot_active = True
        main._emergency_event = asyncio.Event()
        main._emergency_trigger = None
        main._last_emergency_at = 0.0

    def tearDown(self):
        (main.notify, main.bot_active, main._emergency_event,
         main._emergency_trigger, main._last_emergency_at) = self._orig

    def fire(self, event):
        asyncio.run(main._on_anomaly(event))

    def test_volume_spike_is_never_announced(self):
        self.fire(_event("volume_spike", "warning", change=0.0))
        self.assertEqual(self.sent, [])
        self.assertFalse(main._emergency_event.is_set())

    def test_breakout_warning_is_never_announced(self):
        self.fire(_event("breakout", "warning", change=2.3))
        self.assertEqual(self.sent, [])
        self.assertFalse(main._emergency_event.is_set())

    def test_critical_while_active_wakes_the_loop_without_its_own_message(self):
        ev = _event("flash_crash", "critical")
        self.fire(ev)
        self.assertEqual(self.sent, [], "the emergency cycle announces itself, once")
        self.assertTrue(main._emergency_event.is_set())
        self.assertIs(main._emergency_trigger, ev)

    def test_critical_while_halted_sends_one_compact_alert(self):
        main.bot_active = False
        self.fire(_event("liquidation_cascade", "critical",
                         symbol="ethusdt", price=2_600.0, change=-3.1))
        self.assertEqual(len(self.sent), 1, self.sent)
        self.assertIn("ETH", self.sent[0])
        self.assertIn("liquidation cascade", self.sent[0].lower())
        self.assertIn("halted", self.sent[0].lower())
        self.assertFalse(main._emergency_event.is_set())

    def test_emergency_wake_text_names_the_trigger(self):
        text = main._emergency_wake_text(
            _event("flash_crash", "critical", price=83_900.0, change=-2.4))
        plain = text.replace("\\", "")  # strip MarkdownV2 escapes
        self.assertIn("BTC", plain)
        self.assertIn("flash crash", plain.lower())
        self.assertIn("83,900", plain)
        self.assertIn("-2.4%", plain)


if __name__ == "__main__":
    unittest.main()


class FlashCrashOnThinMarkets(unittest.TestCase):
    """Binance.US (2026-12-14): one trade on a thin book can print 2% lower
    and recover within seconds, and every flash crash wakes a full extra
    cycle. 30 days of candles: 36 wakes a month, 12 with these two rules."""

    def setUp(self):
        from unittest import mock
        self.mock = mock
        self.now = 1_000_000.0
        self.fired = []
        p = [mock.patch.object(ws_stream.time, "time", lambda: self.now),
             mock.patch.object(ws_stream, "_fire_anomaly", self.capture),
             mock.patch.object(ws_stream, "_symbols", {})]
        for x in p:
            x.start()
            self.addCleanup(x.stop)
        self.ss = ws_stream._get_sym("solusdt")

    async def capture(self, event):
        self.fired.append(event.event_type)

    def tick(self, price, seconds=2):
        """Advance the clock and run the detector, as the 2 s loop does."""
        self.now += seconds
        self.ss.price = price
        self.ss.price_history.append((self.now, price))
        asyncio.run(ws_stream._check_anomalies())

    def flat_then(self, price):
        for _ in range(150):           # 5 minutes at 100
            self.tick(100.0)
        self.tick(price)

    def test_a_print_that_recovers_is_not_a_crash(self):
        self.flat_then(97.0)
        for _ in range(10):            # 20 s later it's back
            self.tick(99.5)
        self.assertNotIn("flash_crash", self.fired)

    def test_a_drop_that_holds_a_minute_is(self):
        self.flat_then(97.0)
        for _ in range(25):            # 50 s: not yet
            self.tick(97.0)
        self.assertNotIn("flash_crash", self.fired)
        for _ in range(6):
            self.tick(97.0)
        self.assertIn("flash_crash", self.fired)

    def test_a_surge_is_still_reported(self):
        self.flat_then(103.0)
        self.assertIn("breakout", self.fired)


class EmergencyCyclesAreSpaced(unittest.TestCase):
    setUp, tearDown, fire = AnomalyAlerts.setUp, AnomalyAlerts.tearDown, AnomalyAlerts.fire

    def test_a_second_crash_within_the_hour_does_not_wake_again(self):
        from unittest import mock
        with mock.patch.object(main, "_last_emergency_at", 0.0), \
             mock.patch.object(main.time, "time", side_effect=[10_000.0, 10_000.0, 11_000.0]):
            self.fire(_event("flash_crash", "critical"))
            self.assertTrue(main._emergency_event.is_set())
            main._emergency_event.clear()              # the cycle ran
            self.fire(_event("flash_crash", "critical", symbol="ethusdt"))
        self.assertFalse(main._emergency_event.is_set())

    def test_after_the_gap_it_wakes(self):
        from unittest import mock
        with mock.patch.object(main, "_last_emergency_at", 10_000.0), \
             mock.patch.object(main.time, "time", return_value=10_000.0 + 61 * 60):
            self.fire(_event("flash_crash", "critical"))
        self.assertTrue(main._emergency_event.is_set())
