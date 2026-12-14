"""
Per-cycle coin selection — allowlist Phase 3 (2026-12-13).

Each cycle analyses the anchors (SYMBOLS), every open position and the top N
universe coins by momentum, strongest first; coins with an open spec
position are skipped, and MAX_OPEN_POSITIONS caps how many coins are held.

Run on the VPS:
    cd /var/www/crypto_bot && venv/bin/python -m unittest tests.test_coin_selection -v
"""
import unittest
from unittest import mock

import coin_selection as cs
import config
import main
from tests.test_asset_cycle import CycleHarness, full_port

BTC, ETH, SOL, XRP, DOGE, ADA, LINK = (f"{c}/USDT" for c in
                                       ("BTC", "ETH", "SOL", "XRP", "DOGE", "ADA", "LINK"))
UNI = [BTC, ETH, SOL, XRP, DOGE, ADA, LINK]


def closes(start, daily_pct, days=31):
    out, px = [], start
    for _ in range(days):
        out.append(px)
        px *= 1 + daily_pct / 100
    return out


def candles(cl):
    return [[i, c, c, c, c, 1.0] for i, c in enumerate(cl)]


def ranks(*pairs):
    return [cs.Rank(sym, score, 0.0, 0.0, True) for sym, score in pairs]


class Score(unittest.TestCase):
    def test_rising_coin_scores_above_neutral_and_falling_below(self):
        up = cs.score(closes(100, 1.0))
        down = cs.score(closes(100, -1.0))
        flat = cs.score([100.0] * 31)
        self.assertGreater(up.score, 50)
        self.assertLess(down.score, 50)
        self.assertEqual(flat.score, 45)       # not above its average: −5
        self.assertAlmostEqual(up.change_7d, (1.01 ** 7 - 1) * 100, places=1)
        self.assertTrue(up.above_sma20)

    def test_extremes_are_clamped(self):
        self.assertEqual(cs.score(closes(100, 20.0)).score, 90)    # 50+20+15+5
        self.assertEqual(cs.score(closes(100, -20.0)).score, 10)   # 50−20−15−5

    def test_too_little_history_is_unranked(self):
        self.assertIsNone(cs.score([100.0] * (cs.MIN_CANDLES - 1)))
        self.assertIsNotNone(cs.score([100.0] * cs.MIN_CANDLES))


class RankUniverse(unittest.TestCase):
    def test_best_first_and_unreadable_coins_left_out(self):
        data = {BTC: closes(100, 0.2), SOL: closes(100, 1.5), XRP: closes(100, -1.0),
                DOGE: closes(100, 1.0)[:5]}

        def fetch(sym, tf, limit):
            self.assertEqual((tf, limit), ("1d", 31))
            if sym == ADA:
                raise RuntimeError("timeout")
            return candles(data[sym])

        ex = mock.MagicMock()
        ex.fetch_ohlcv.side_effect = fetch
        out = cs.rank(ex, [BTC, SOL, XRP, DOGE, ADA])
        self.assertEqual([r.symbol for r in out], [SOL, BTC, XRP])


class OpenPositions(unittest.TestCase):
    def port(self, **usd):
        return {"holdings": {b: {"amount": 1.0 if v else 0.0, "usd_value": v, "priced": True}
                             for b, v in usd.items()}}

    def test_only_tracked_coins_still_held_count(self):
        port = self.port(BTC=20.0, SOL=7.0, XRP=0.0, DOGE=0.4, BNB=50.0)
        tracked = [BTC, SOL, XRP, DOGE, "TON/USDT"]
        # XRP: stopped out on the exchange; DOGE: dust; TON: not in the
        # portfolio at all; BNB: held but never bought by the bot
        self.assertEqual(cs.open_positions(port, tracked), [BTC, SOL])

    def test_an_unpriced_holding_still_counts(self):
        port = {"holdings": {"SOL": {"amount": 3.0, "usd_value": 0, "priced": False}}}
        self.assertEqual(cs.open_positions(port, [SOL]), [SOL])

    def test_the_limit_blocks_only_a_new_coin(self):
        held = [BTC, ETH, SOL, XRP]
        with mock.patch.object(config, "MAX_OPEN_POSITIONS", 4):
            self.assertIn("max 4", cs.blocks_new_position(DOGE, held))
            self.assertIsNone(cs.blocks_new_position(SOL, held))       # adding to one
            self.assertIsNone(cs.blocks_new_position(DOGE, held[:3]))


class Select(unittest.TestCase):
    def setUp(self):
        p = mock.patch.multiple(config, MAX_OPEN_POSITIONS=4, CYCLE_TOP_N=3)
        p.start()
        self.addCleanup(p.stop)

    def test_anchors_held_and_top_n_run_strongest_first(self):
        ranking = ranks((SOL, 80), (DOGE, 75), (BTC, 70), (XRP, 60), (ETH, 55), (LINK, 40))
        sel = cs.select(ranking, UNI, [BTC, ETH], [LINK], set())
        self.assertEqual(sel.symbols, [SOL, DOGE, BTC, ETH, LINK])
        self.assertEqual(sel.why, {BTC: "anchor", ETH: "anchor", LINK: "held",
                                   SOL: "top 3", DOGE: "top 3"})
        self.assertNotIn(XRP, sel.symbols)          # 4th — not analysed
        self.assertFalse(sel.full)

    def test_a_spec_position_coin_is_skipped(self):
        ranking = ranks((SOL, 80), (DOGE, 75), (XRP, 60), (ADA, 50))
        sel = cs.select(ranking, UNI, [BTC], [], {SOL})
        self.assertEqual(sel.symbols, [DOGE, XRP, ADA, BTC])
        self.assertNotIn(SOL, [r.symbol for r in sel.ranking])

    def test_full_book_adds_no_new_coins_but_keeps_held_and_anchors(self):
        ranking = ranks((SOL, 80), (DOGE, 75), (XRP, 60))
        held = [BTC, ETH, XRP, ADA]
        sel = cs.select(ranking, UNI, [BTC, ETH], held, set())
        self.assertTrue(sel.full)
        self.assertEqual(sel.symbols, [XRP, BTC, ETH, ADA])      # ranked, then unranked
        self.assertEqual(sel.why[XRP], "held")

    def test_ranking_unavailable_falls_back_to_anchors_and_holdings(self):
        sel = cs.select([], UNI, [BTC, ETH], [SOL], set())
        self.assertEqual(sel.symbols, [BTC, ETH, SOL])

    def test_coins_outside_the_tradable_list_are_never_chosen(self):
        ranking = ranks((SOL, 80), ("TON/USDT", 90))
        sel = cs.select(ranking, [BTC, SOL], [BTC, ETH], ["TON/USDT"], set())
        self.assertEqual(sel.symbols, [SOL, BTC])

    def test_describe(self):
        ranking = [cs.Rank(SOL, 80, 12.5, 30.0, True), cs.Rank(XRP, 40, -3.0, -8.0, False)]
        sel = cs.select(ranking, UNI, [BTC], [], set(), top_n=1)
        text = cs.describe(sel)
        self.assertIn("SOL: top 1 — score 80, 7d +12.5%, 30d +30.0%", text)
        self.assertIn("BTC: anchor — unranked", text)
        self.assertIn("Open positions: 0/4", text)
        self.assertIn("Not analysed: XRP (40)", text)
        self.assertIn("not chosen yet", cs.describe(None))


class CycleUsesTheSelection(CycleHarness):
    def setUp(self):
        super().setUp()
        self.decisions.update({SOL: "buy", XRP: "buy", DOGE: "buy"})
        data = {BTC: closes(100, 0.2), ETH: closes(100, -0.5), SOL: closes(100, 1.5),
                XRP: closes(100, 1.0), DOGE: closes(100, -2.0)}
        main.exchange.fetch_ohlcv.side_effect = lambda sym, tf, limit: candles(data[sym])
        self.db.list_position_symbols.return_value = []
        for p in (mock.patch.object(main.universe, "tradable",
                                    return_value=[BTC, ETH, SOL, XRP, DOGE]),
                  mock.patch.multiple(config, CYCLE_TOP_N=2, MAX_OPEN_POSITIONS=4)):
            p.start()
            self.addCleanup(p.stop)

    def test_top_coins_join_the_anchors_in_rank_order(self):
        self.run_cycle()
        self.assertEqual(self.analyzed, [SOL, XRP, BTC, ETH])
        self.assertEqual(main._cycle_symbols(), [SOL, XRP, BTC, ETH])
        sel_events = [e for e in self.events if e[0] == "selection"]
        self.assertEqual(sel_events[0][1], "SOL, XRP, BTC, ETH")

    def test_a_full_book_analyses_only_anchors_and_holdings(self):
        held = {"BTC": 20.0, "ETH": 10.0, "LINK": 8.0, "ADA": 8.0}
        port = full_port()
        port["holdings"] = {b: {"amount": 1.0, "usd_value": v, "priced": True}
                            for b, v in held.items()}
        self.multi.get_full_portfolio.side_effect = lambda ex: port
        self.db.list_position_symbols.return_value = [BTC, ETH, "LINK/USDT", "ADA/USDT"]
        with mock.patch.object(main.universe, "tradable",
                               return_value=[BTC, ETH, SOL, XRP, DOGE, "LINK/USDT", "ADA/USDT"]):
            self.decisions.update({"LINK/USDT": "hold", "ADA/USDT": "hold"})
            self.run_cycle()
            # full: SOL/XRP (top 2) aren't even analysed; held coins still are
            self.assertEqual(sorted(self.analyzed), sorted(
                [BTC, ETH, "LINK/USDT", "ADA/USDT"]))

    def test_the_gate_refuses_a_new_coin_when_full(self):
        decision = {"action": "buy", "reason": "momentum"}
        port = full_port()
        main._apply_allocation_caps(decision, "SOL", config.asset_limits(SOL), port,
                                    [BTC, ETH, XRP, DOGE])
        self.assertEqual(decision["action"], "hold")
        self.assertIn("Position limit: already holding 4 coins", decision["reason"])

    def test_a_failed_selection_keeps_the_last_one(self):
        main._selection = cs.select([], [BTC, ETH, SOL], [BTC, ETH], [SOL], set())
        with mock.patch.object(main, "_select_coins", side_effect=RuntimeError("down")):
            self.run_cycle()
        self.assertEqual(self.analyzed, [BTC, ETH, SOL])


if __name__ == "__main__":
    unittest.main()
