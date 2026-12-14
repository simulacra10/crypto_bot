"""
(a) No edge → no buy: with enough EVALUATED trades and Kelly ≤ 0, sizing used
    to fall back to the base size and the $6 floor, so a losing record kept
    buying. Below the evidence threshold the base size is still used.
(b) Telegram auth checks the person, not just the chat.
(c) Each thread gets its own database connection (analysis/execution now run in
    worker threads via asyncio.to_thread).

Run on the VPS:
    cd /var/www/crypto_bot && venv/bin/python -m unittest tests.test_sizing_auth_threads -v
"""
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

import config
import database
import executor
import main
import risk_manager

SNAP = {"price": 100_000.0, "atr": 1500.0, "atr_pct": 1.5, "symbol": "BTC/USDT"}
PORT = {"usdt": 150.0, "btc": 0.0005}


def stats(win_rate, wins, losses):
    return {"win_rate": win_rate, "avg_win_pct": 1.0, "avg_loss_pct": 1.5,
            "total_trades": wins + losses, "wins": wins, "losses": losses}


def assess(action, st):
    return risk_manager.assess_trade(action, 0.7, SNAP, PORT, stats=st,
                                     use_rl=False, consecutive_losses=0)


class NoEdgeNoBuy(unittest.TestCase):
    def test_losing_record_with_enough_evidence_skips_buys(self):
        r = assess("buy", stats(0.40, 12, 18))
        self.assertTrue(r.no_edge)
        self.assertEqual(r.recommended_usd, 0)

    def test_thin_evidence_keeps_the_base_size(self):
        r = assess("buy", stats(0.40, 5, 7))
        self.assertFalse(r.no_edge)
        self.assertGreaterEqual(r.recommended_usd, config.MIN_TRADE_USD)

    def test_unevaluated_trades_do_not_count_as_evidence(self):
        # _get_trade_stats reports total_trades=len(rows) when none are evaluated
        st = {"win_rate": 0.5, "avg_win_pct": 1.5, "avg_loss_pct": 1.5,
              "total_trades": 50, "wins": 0, "losses": 0}
        self.assertFalse(assess("buy", st).no_edge)

    def test_sells_are_never_blocked(self):
        self.assertFalse(assess("sell", stats(0.40, 12, 18)).no_edge)

    def test_a_real_edge_still_buys(self):
        st = {"win_rate": 0.70, "avg_win_pct": 2.0, "avg_loss_pct": 1.0,
              "total_trades": 60, "wins": 42, "losses": 18}
        r = assess("buy", st)
        self.assertFalse(r.no_edge)
        self.assertGreater(r.recommended_usd, 0)

    def test_executor_refuses_before_touching_the_exchange(self):
        no_edge = risk_manager.TradeRisk(
            recommended_usd=0.0, stop_loss_price=97_000.0, take_profit_price=104_000.0,
            trailing_stop_distance=1500.0, risk_reward_ratio=2.3, kelly_fraction=0.0,
            atr_multiplier=1.0, position_rationale="test", no_edge=True,
        )
        ex = mock.MagicMock()
        with mock.patch.object(risk_manager, "assess_trade", return_value=no_edge):
            for dry in (True, False):
                result = executor.execute(ex, {"action": "buy", "confidence": 0.7},
                                          SNAP, PORT, dry_run=dry)
                self.assertFalse(result["success"])
                self.assertFalse(result["submitted"])
                self.assertIn("No edge", result["error"])
        ex.create_market_buy_order.assert_not_called()
        ex.create_order.assert_not_called()


class TelegramAuth(unittest.TestCase):
    def setUp(self):
        self._orig = (config.TELEGRAM_CHAT_ID, config.TELEGRAM_ALLOWED_USER_IDS)

    def tearDown(self):
        config.TELEGRAM_CHAT_ID, config.TELEGRAM_ALLOWED_USER_IDS = self._orig

    @staticmethod
    def upd(chat_id, user_id):
        return SimpleNamespace(effective_chat=SimpleNamespace(id=chat_id),
                               effective_user=SimpleNamespace(id=user_id))

    def test_private_chat_owner_is_allowed(self):
        config.TELEGRAM_CHAT_ID, config.TELEGRAM_ALLOWED_USER_IDS = "111", set()
        self.assertTrue(main._auth(self.upd(111, 111)))

    def test_group_members_are_refused_without_an_allowlist(self):
        config.TELEGRAM_CHAT_ID, config.TELEGRAM_ALLOWED_USER_IDS = "-1001", set()
        self.assertFalse(main._auth(self.upd(-1001, 222)))

    def test_allowlist_admits_only_listed_users(self):
        config.TELEGRAM_CHAT_ID, config.TELEGRAM_ALLOWED_USER_IDS = "-1001", {"111"}
        self.assertTrue(main._auth(self.upd(-1001, 111)))
        self.assertFalse(main._auth(self.upd(-1001, 222)))

    def test_other_chats_are_refused(self):
        config.TELEGRAM_CHAT_ID, config.TELEGRAM_ALLOWED_USER_IDS = "111", set()
        self.assertFalse(main._auth(self.upd(999, 111)))


class PerThreadDbConnection(unittest.TestCase):
    def test_each_thread_gets_its_own_connection(self):
        with mock.patch.object(database, "_connect",
                               side_effect=lambda: mock.MagicMock(closed=False, broken=False)):
            database._local = threading.local()
            conns = {}

            def grab(name):
                conns[name] = (database._db(), database._db())

            threads = [threading.Thread(target=grab, args=(n,)) for n in ("a", "b")]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            database._local = threading.local()

        self.assertIs(conns["a"][0], conns["a"][1], "reused within a thread")
        self.assertIsNot(conns["a"][0], conns["b"][0], "never shared across threads")


if __name__ == "__main__":
    unittest.main()
