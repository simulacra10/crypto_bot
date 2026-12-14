"""
Bot-suggested spec trades (2026-12-13).

The bot proposes, you decide: code filters before the paid research, a daily
cap and a dismissal cooldown, a re-check (incl. price drift) when you press,
and a forward record of every suggestion's 7/30-day return.

Run on the VPS:
    cd /var/www/crypto_bot && venv/bin/python -m unittest tests.test_spec_suggest -v
"""
import asyncio
import time
import unittest
from unittest import mock

import config
import executor
import main
import risk_settings as rs
import spec_sleeve as ss
import spec_suggest as sg
from tests.test_spec_sleeve import PEPE, FakeEx, StoreCase, full

NOW = time.mktime((2025, 12, 6, 12, 0, 0, 0, 0, -1))   # local noon: day maths stay put
DAY = 86400


class SuggestEx(FakeEx):
    """FakeEx plus listing history, a CoinGecko-matching price and volume."""

    def __init__(self, age_days=60, **kw):
        kw.setdefault("price", 0.00001)
        kw.setdefault("qv", 5_000_000)
        super().__init__(**kw)
        self.age_days = age_days
        self.ohlcv_calls = 0

    def fetch_ohlcv(self, symbol, tf, since=None, limit=None):
        self.ohlcv_calls += 1
        return [[int((NOW - self.age_days * DAY) * 1000), 1, 1, 1, 1, 1]]


def report(symbol="PEPE", score=78, verdict="buy", price=0.00001):
    return {"symbol": symbol, "name": symbol.title(), "investment_score": score,
            "verdict": verdict, "price_usd": price, "coin_id": symbol.lower(),
            "summary": "Momentum + listings.", "risks": ["anon team"],
            "opportunities": ["new CEX listings"], "_db_id": "42"}


class Prefilter(StoreCase):
    def check(self, base="PEPE", cg=0.00001, records=(), **kw):
        return sg.prefilter(SuggestEx(**kw), base, cg, list(records), now=NOW)

    def test_a_good_candidate_passes(self):
        self.assertIsNone(self.check())

    def test_rejections(self):
        cases = [
            ({"base": "USDC"}, "stablecoin"),
            ({"base": "BTC"}, "core coin"),
            ({"base": "NOPE"}, "no trading Binance"),
            ({"qv": 200_000}, "volume"),
            ({"age_days": 3}, "days of Binance"),
            ({"cg": 0.00002}, "different token"),          # ticker collision
            ({"cg": None}, "different token"),
        ]
        for kw, msg in cases:
            with self.subTest(kw=kw):
                self.assertIn(msg, self.check(**kw) or "")

    def test_already_in_the_sleeve(self):
        ss.record_open(PEPE, 1_000_000, 10.0, 0.25, None)
        self.assertIn("already in the spec sleeve", self.check())


class Cooldown(unittest.TestCase):
    def rec(self, status, age_h, decided_age_h=None):
        r = {"symbol": PEPE, "status": status, "created_at": NOW - age_h * 3600}
        if decided_age_h is not None:
            r["decided_at"] = NOW - decided_age_h * 3600
        return r

    def test_pending_blocks_while_live(self):
        self.assertIn("waiting", sg.blocked_reason(PEPE, [self.rec("pending", 2)], NOW))

    def test_orphaned_pending_counts_as_passed_on(self):
        reason = sg.blocked_reason(PEPE, [self.rec("pending", config.SPEC_SUGGEST_TTL_HOURS + 1)], NOW)
        self.assertIn("passed on", reason)

    def test_dismissed_cools_down_then_frees(self):
        self.assertIn("passed on", sg.blocked_reason(PEPE, [self.rec("dismissed", 30, 24)], NOW))
        days = config.SPEC_SUGGEST_COOLDOWN_DAYS + 1
        self.assertIsNone(sg.blocked_reason(PEPE, [self.rec("dismissed", days * 24, days * 24)], NOW))

    def test_taken_does_not_block(self):
        self.assertIsNone(sg.blocked_reason(PEPE, [self.rec("taken", 30, 29)], NOW))

    def test_daily_count(self):
        recs = [self.rec("dismissed", 1), self.rec("taken", 2), self.rec("taken", 49)]
        self.assertEqual(sg.sent_today(recs, NOW), 2)


class Research(unittest.TestCase):
    def test_only_strong_buys(self):
        self.assertTrue(sg.passes_research(report(score=70)))
        self.assertFalse(sg.passes_research(report(score=69)))
        self.assertFalse(sg.passes_research(report(verdict="watch", score=90)))


class Build(StoreCase):
    def test_size_is_a_share_of_the_budget_with_valid_alternatives(self):
        s = sg.build(SuggestEx(), report(), core_value=200.0, usdt_free=100.0)   # budget $20
        self.assertAlmostEqual(s.plan.usd, 8.0)                 # 40% of $20
        self.assertEqual((s.plan.stop_pct, s.plan.tp_pct),
                         (config.SPEC_DEFAULT_STOP_PCT, config.SPEC_SUGGEST_TP_PCT))
        # ½× of $8 is $4 → floored to the $6 minimum, still a real alternative
        self.assertEqual(s.size_options, {0.5: 6.0, 2.0: 16.0})

    def test_alternatives_beyond_the_room_are_cut(self):
        ss.record_open("DOGE/USDT", 10, 10.0, None, None)       # $10 room left
        s = sg.build(SuggestEx(), report(), core_value=200.0, usdt_free=100.0)
        self.assertEqual(s.size_options, {0.5: 6.0, 2.0: 10.0})  # 2× capped at the room

    def test_message_carries_the_research_and_the_caveat(self):
        text = sg.describe(sg.build(SuggestEx(), report(), 200.0, 100.0))
        for bit in ("SPEC SUGGESTION", "score 78/100", "anon team", "can be fooled", "Valid 12 h"):
            self.assertIn(bit, text)

    def test_drift(self):
        s = sg.build(SuggestEx(), report(), 200.0, 100.0)
        self.assertIsNone(sg.drift_reason(s, 0.0000105))
        self.assertIn("moved", sg.drift_reason(s, 0.0000125))


class ForwardRecord(StoreCase):
    def test_returns_fill_in_when_due(self):
        sg.save([{"id": "a", "symbol": PEPE, "price": 0.00001, "created_at": NOW - 8 * DAY,
                  "status": "dismissed"},
                 {"id": "b", "symbol": PEPE, "price": 0.00002, "created_at": NOW - 31 * DAY,
                  "status": "taken"}])
        self.assertEqual(sg.update_outcomes(SuggestEx(price=0.000015), now=NOW), 3)
        a, b = sg.load()
        self.assertEqual((a["ret_7d"], "ret_30d" in a), (0.5, False))
        self.assertEqual((b["ret_7d"], b["ret_30d"]), (-0.25, -0.25))
        text = sg.describe_record(sg.load())
        self.assertIn("1 taken", text)
        self.assertIn("Passed  7d: avg +50%", text)


class OfferFlow(StoreCase):
    def setUp(self):
        super().setUp()
        self.said, self.events = [], []
        self.ex = SuggestEx()

        async def say(text):
            self.said.append(text)

        async def nothing(*a, **k):
            return None

        core = ss.core_view(full(usdt=100.0, btc_usd=100.0),
                            {"positions": {}, "realised_pnl": 0.0})      # core $200
        self.more = [
            mock.patch.multiple(main, exchange=self.ex, _say=say, bot_active=True,
                                _check_execution_health=nothing, _core_portfolio=lambda: core),
            mock.patch.object(main.db, "log_event",
                              side_effect=lambda *a, **k: self.events.append(a)),
        ]
        for p in self.more:
            p.start()

    def tearDown(self):
        for p in reversed(self.more):
            p.stop()
        super().tearDown()

    def choose(self, answer, then=None):
        async def ask(text, usd, timeout=300, size_options=None, execute_label="", cancel_label=""):
            self.prompt, self.opts, self.ttl = text, size_options, timeout
            if then:
                then()
            return answer
        return mock.patch.object(main, "_ask_choice", ask)

    def run_offer(self):
        asyncio.run(main._offer_suggestion(report()))
        return sg.load()[-1]

    def test_a_halt_since_the_suggestion_refuses_it(self):
        with self.choose(1.0, then=lambda: setattr(main, "bot_active", False)), \
             mock.patch.object(executor, "spec_buy") as buy:
            rec = self.run_offer()
        buy.assert_not_called()
        self.assertEqual(rec["status"], "refused")
        self.assertIn("stopped", self.said[-1])

    def test_a_press_after_a_stop_and_start_is_void(self):
        """Re-audit: a suggestion stays open 12 h; /stop then /start made an
        old press valid again."""
        with mock.patch.object(main, "_session_id", 3), \
             self.choose(1.0, then=lambda: setattr(main, "_session_id", 4)), \
             mock.patch.object(executor, "spec_buy") as buy:
            rec = self.run_offer()
        buy.assert_not_called()
        self.assertEqual(rec["status"], "refused")

    def test_take_it_buys_and_records(self):
        with self.choose(1.0):
            rec = self.run_offer()
        self.assertEqual(rec["status"], "taken")
        self.assertIn(PEPE, ss.load()["positions"])
        self.assertEqual(self.ttl, config.SPEC_SUGGEST_TTL_HOURS * 3600)
        self.assertIn("Bought", self.said[-1])

    def test_double_buys_the_bigger_size(self):
        with self.choose(2.0), mock.patch.object(executor, "spec_buy",
                                                 wraps=executor.spec_buy) as buy:
            rec = self.run_offer()
        self.assertAlmostEqual(buy.call_args.args[2], 16.0)
        self.assertEqual(rec["scale"], 2.0)

    def test_dismiss_and_expiry_are_recorded_without_buying(self):
        for answer, status in ((0.0, "dismissed"), (None, "expired")):
            with self.subTest(status=status), self.choose(answer), \
                 mock.patch.object(executor, "spec_buy") as buy:
                self.store.pop(sg.STATE_KEY, None)
                rec = self.run_offer()
            buy.assert_not_called()
            self.assertEqual(rec["status"], status)

    def test_price_drift_while_you_decided_is_refused(self):
        def pump():
            self.ex.price = 0.000013                       # +30%
        with self.choose(1.0, then=pump), mock.patch.object(executor, "spec_buy") as buy:
            rec = self.run_offer()
        buy.assert_not_called()
        self.assertEqual(rec["status"], "refused")
        self.assertIn("moved", self.said[-1])

    def test_daily_limit_sends_nothing(self):
        sg.save([{"id": str(i), "symbol": f"X{i}/USDT", "status": "taken",
                  "created_at": time.time()} for i in range(config.SPEC_SUGGEST_MAX_PER_DAY)])
        with self.choose(1.0) as _:
            asyncio.run(main._offer_suggestion(report()))
        self.assertFalse(hasattr(self, "prompt"))


class Sources(StoreCase):
    def setUp(self):
        super().setUp()
        self.offered = []

        async def offer(r):
            self.offered.append(r["symbol"])

        def bg(coro):
            asyncio.get_event_loop().create_task(coro)

        self.ex = SuggestEx()
        core = ss.core_view(full(usdt=100.0, btc_usd=100.0), {"positions": {}, "realised_pnl": 0.0})
        self.more = [mock.patch.multiple(main, exchange=self.ex, _offer_suggestion=offer,
                                         _core_portfolio=lambda: core)]
        for p in self.more:
            p.start()

    def tearDown(self):
        for p in reversed(self.more):
            p.stop()
        super().tearDown()

    def run_reports(self, reports):
        async def scenario():
            await main._suggest_from_reports(reports)
            await asyncio.sleep(0)
        asyncio.run(scenario())

    def test_only_strong_buys_that_pass_the_filters_are_offered(self):
        self.run_reports([report(), report(score=60), report(verdict="watch"),
                          report(symbol="BTC"), report(price=0.0005)])   # last: collision
        self.assertEqual(self.offered, ["PEPE"])

    def test_nothing_while_the_sleeve_is_off(self):
        with mock.patch.object(rs, "_overrides", {}):
            self.run_reports([report()])
        self.assertEqual(self.offered, [])

    def test_daily_scan_filters_before_paying_for_research(self):
        cands = [{"id": "usdc", "symbol": "USDC", "price": 1.0},
                 {"id": "pepe", "symbol": "PEPE", "price": 0.00001},
                 {"id": "fake", "symbol": "PEPE", "price": 0.5}]       # collision
        with mock.patch.object(main.coin_researcher, "get_new_coins", return_value=cands), \
             mock.patch.object(main.coin_researcher, "fetch_coin_detail",
                               side_effect=lambda cid: {"id": cid}) as detail, \
             mock.patch.object(main.coin_researcher, "research_coin",
                               side_effect=lambda d: report()) as research, \
             mock.patch.object(main.coin_researcher, "save_research", return_value="9"):
            reports = main._scan_for_suggestions()
        detail.assert_called_once_with("pepe")
        self.assertEqual(research.call_count, 1)
        self.assertEqual(reports[0]["_db_id"], "9")

    def test_daily_scan_runs_once_a_day_and_only_with_a_budget(self):
        started = []
        with mock.patch.multiple(main, _daily_spec_scan=lambda: started.append(1) or asyncio.sleep(0),
                                 _last_spec_scan_date=""):
            asyncio.run(main._maybe_daily_spec_scan())
            asyncio.run(main._maybe_daily_spec_scan())
            self.assertEqual(len(started), 1)
            main._last_spec_scan_date = ""
            with mock.patch.object(rs, "_overrides", {}):
                asyncio.run(main._maybe_daily_spec_scan())
        self.assertEqual(len(started), 1)


if __name__ == "__main__":
    unittest.main()
