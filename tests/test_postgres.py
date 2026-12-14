"""
PostgreSQL data layer — against a real server (2026-12-13).

Skipped unless TEST_DATABASE_URL points at a database it may wipe, e.g.
    TEST_DATABASE_URL=postgresql://postgres:test@127.0.0.1:54329/crypto_bot_test \\
        venv/bin/python -m unittest tests.test_postgres -v

Checks that every SQL statement in the code still prepares on Postgres
(columns, types, ON CONFLICT targets), and that the behaviour the code was
written against under MySQL holds: dict rows, JSON as text, bools as 0/1,
INSERT ids, wide prices, naive local timestamps, the 4h-outcome interval.
"""
import ast
import glob
import json
import os
import unittest
from datetime import datetime, timedelta
from unittest import mock

import config
import database as db

URL = os.getenv("TEST_DATABASE_URL")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sql_literals():
    """(where, sql) for every plain-string SQL passed to _execute in the code."""
    out = []
    for path in sorted(glob.glob(os.path.join(ROOT, "*.py"))):
        name = os.path.basename(path)
        if name in ("portfolio.py", "migrate_mysql_to_postgres.py"):   # legacy sqlite / tool
            continue
        tree = ast.parse(open(path).read())
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and node.args
                    and getattr(node.func, "attr", getattr(node.func, "id", None)) == "_execute"):
                arg = node.args[0]
                parts = [arg] if isinstance(arg, ast.Constant) else (
                    [arg.left, arg.right] if isinstance(arg, ast.BinOp) else None)
                if parts and all(isinstance(p, ast.Constant) and isinstance(p.value, str)
                                 for p in parts):
                    out.append((f"{name}:{node.lineno}", "".join(p.value for p in parts)))
    return out


@unittest.skipUnless(URL, "set TEST_DATABASE_URL to run against PostgreSQL")
class Postgres(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.patch = mock.patch.object(config, "DATABASE_URL", URL)
        cls.patch.start()
        from tests import REAL_ATOMIC   # unit tests run atomic() as a plain block
        cls.patch_tx = mock.patch.object(db, "atomic", REAL_ATOMIC)
        cls.patch_tx.start()
        db._local.conn = None
        db._db().execute("DROP SCHEMA public CASCADE; CREATE SCHEMA public")
        db.init()
        db.init()                                   # the schema is idempotent

    @classmethod
    def tearDownClass(cls):
        db._local.conn = None
        cls.patch_tx.stop()
        cls.patch.stop()

    def test_every_sql_statement_prepares(self):
        stmts = sql_literals()
        self.assertGreater(len(stmts), 40)
        conn = db._db()
        for i, (where, sql) in enumerate(stmts):
            n = 0

            def numbered(_):
                nonlocal n
                n += 1
                return f"${n}"
            import re
            pg = re.sub(r"%s", numbered, sql)
            with self.subTest(where=where):
                conn.execute(f"PREPARE s{i} AS {pg}")
                conn.execute(f"DEALLOCATE s{i}")

    def test_state_upsert_and_positions(self):
        db.set_state("halt_reason", "a")
        db.set_state("halt_reason", "b")
        self.assertEqual(db.get_state("halt_reason"), "b")
        db.clear_state("halt_reason")
        self.assertIsNone(db.get_state("halt_reason"))
        db.update_position("DOGE/USDT", "buy", 100.0, 12.0)
        db.set_state("positionXfake", "{}")       # LIKE must treat _ literally
        self.assertIn("DOGE/USDT", db.list_position_symbols())
        self.assertNotIn("Xfake", " ".join(db.list_position_symbols()))

    def test_trading_history_is_detected(self):
        for k in ("spec_sleeve", "paper_account"):
            db.clear_state(k)
        db._execute("DELETE FROM trades")
        db._execute("DELETE FROM bot_state WHERE k LIKE 'position%%'")
        db.set_state("positionXfake", "{}")           # _ is literal in the LIKE
        db.set_state("halted", "x")                   # a halt alone isn't history
        self.assertFalse(db.has_trading_history())
        db.set_state("paper_account", "{}")
        self.assertTrue(db.has_trading_history())
        db.clear_state("paper_account")
        db.update_position("DOGE/USDT", "buy", 1.0, 1.0)
        self.assertTrue(db.has_trading_history())
        db.clear_state("halted")

    def test_a_failed_booking_keeps_the_journal_entry(self):
        """database.atomic: the entry's delete and the booking commit together."""
        import order_journal
        j = order_journal.DbJournal()
        j.put("cbot-sell-t1", {"symbol": "ETH/USDT", "side": "sell"})
        with self.assertRaises(RuntimeError):
            with db.atomic():
                self.assertTrue(j.drop("cbot-sell-t1"))
                db.update_position("ETH/USDT", "sell", 1.0, 2500.0)
                raise RuntimeError("booking failed")
        self.assertIn("cbot-sell-t1", j.all(), "rolled back with the booking")
        with db.atomic():
            self.assertTrue(j.drop("cbot-sell-t1"))
        self.assertFalse(j.drop("cbot-sell-t1"), "only one caller ever owns it")
        self.assertEqual(j.all(), {})

    def test_the_previous_versions_pending_orders_move_into_the_journal(self):
        import json
        import order_journal
        j = order_journal.DbJournal()
        db.set_state(order_journal.LEGACY_KEY, json.dumps(
            {"cbot-sell-l1": {"symbol": "ETH/USDT", "side": "sell", "ts": 1}}))
        self.assertEqual(j.migrate(), 1)
        self.assertEqual(j.get("cbot-sell-l1")["book"], "legacy")
        self.assertIsNone(db.get_state(order_journal.LEGACY_KEY))
        self.assertEqual(j.migrate(), 0)
        j.drop("cbot-sell-l1")

    def test_two_settlers_of_one_order_book_it_once(self):
        """A /start recovery and a late dispatch settling the same fill: the
        second delete waits for the first transaction, then finds nothing."""
        import threading
        import order_journal
        j = order_journal.DbJournal()
        j.put("cbot-buy-t2", {"symbol": "ETH/USDT", "side": "buy"})
        got, first_in = {}, threading.Event()
        release = threading.Event()

        def settle(name, hold):
            db._local.conn = None                 # each thread its own connection
            with db.atomic():
                got[name] = j.drop("cbot-buy-t2")
                if hold:
                    first_in.set()
                    release.wait(5)
        a = threading.Thread(target=settle, args=("a", True))
        a.start()
        first_in.wait(5)
        b = threading.Thread(target=settle, args=("b", False))
        b.start()
        b.join(0.5)
        self.assertTrue(b.is_alive(), "the second settler waits for the first")
        release.set()
        a.join(5)
        b.join(5)
        self.assertEqual(got, {"a": True, "b": False})

    def test_trades_round_trip_like_mysql(self):
        tid = db.log_trade({"action": "buy", "success": True, "amount_usd": 7.5,
                            "btc_amount": 61.234},
                           {"trade_usd": 7.5, "reason": "x"},
                           {"symbol": "DOGE/USDT", "price": 0.1234567891})
        self.assertTrue(tid.isdigit())
        row = db.get_recent_trades(1)[0]
        self.assertEqual(str(row["id"]), tid)
        self.assertEqual(row["success"], 1)
        self.assertIsInstance(row["decision"], dict)          # parsed by the layer's callers
        self.assertEqual(row["market"]["symbol"], "DOGE/USDT")
        self.assertAlmostEqual(float(row["price"]), 0.1234567891, places=10)
        raw = db._execute("SELECT decision FROM trades WHERE id = %s", (tid,), fetch="one")
        self.assertIsInstance(raw["decision"], str)           # JSON comes back as text
        db.update_trade_outcome(tid, "correct", 0.13)
        self.assertEqual(db._execute("SELECT outcome FROM trades WHERE id = %s", (tid,),
                                     fetch="one")["outcome"], "correct")

    def test_actionable_window_and_hold_count(self):
        db._execute("DELETE FROM trades")
        for action, ok in (("buy", True), ("hold", True), ("sell", False), ("hold", True)):
            db.log_trade({"action": action, "success": ok}, {}, {"symbol": "SOL/USDT",
                                                                 "price": 1.0})
        self.assertEqual([r["action"] for r in db.get_recent_trades(10, actionable=True)],
                         ["buy"])
        self.assertEqual(len(db.get_recent_trades(10)), 4)
        self.assertEqual(db.count_holds(), 2)
        self.assertEqual(db.count_holds(datetime.now() + timedelta(hours=1)), 0)

    def test_outcome_window_uses_local_naive_time(self):
        old = datetime.now() - timedelta(hours=config.OUTCOME_HORIZON_HOURS + 1)
        fresh = datetime.now() - timedelta(minutes=5)
        ids = []
        for ts in (old, fresh):
            ids.append(db._execute(
                "INSERT INTO trades (action, success, price, created_at) VALUES ('hold', 1, 1, %s)",
                (ts,), fetch="id"))
        due = {r["id"] for r in db.get_unevaluated_trades(100)}
        self.assertIn(ids[0], due)
        self.assertNotIn(ids[1], due)
        now_db = db._execute("SELECT LOCALTIMESTAMP AS t", fetch="one")["t"]
        self.assertLess(abs((now_db - datetime.now()).total_seconds()), 120)

    def test_lessons_bools_and_ids(self):
        lid = db.save_lesson("Don't chase pumps", "self_correction", None, "timing")
        self.assertIn("Don't chase pumps", db.get_active_lessons(10))
        db._execute("UPDATE lessons SET active = %s WHERE id = %s", (False, int(lid)))
        self.assertNotIn("Don't chase pumps", db.get_active_lessons(10))
        db.increment_lesson_applied(int(lid))

    def test_research_watchlist_events_and_logs(self):
        rid = db.insert_coin_research({"coin_id": "solana", "symbol": "SOL", "name": "Solana",
                                       "investment_score": 72, "risks": ["x"],
                                       "raw_data": {"a": 1}, "price_usd": 0.00001234})
        self.assertIsInstance(rid, int)
        for price in (1.0, 2.0):
            db.upsert_watchlist({"coin_id": "solana", "symbol": "SOL", "entry_price": price,
                                 "research_id": rid})
        wl = db.get_watchlist()
        self.assertEqual(len(wl), 1)
        self.assertEqual(float(wl[0]["entry_price"]), 2.0)
        db.update_research_watchlist(rid)
        self.assertEqual(db.get_research_by_id(rid)["coin_id"], "solana")
        db.log_event("universe", "ok", data={"tradable": ["BTC/USDT"]})
        self.assertEqual(db.get_events(1)[0]["data"], {"tradable": ["BTC/USDT"]})
        db.log_claude_call("c1", "market", "m", "p", "r", 1, 2, 3)
        self.assertEqual(db.get_claude_logs(cycle_id="c1")[0]["agent"], "market")

    def test_snapshots_reviews_backtests_confirmations(self):
        self.assertEqual(db.save_snapshot(100.0, 0.001, 97000.0, total_usd=197.0), 197.0)
        self.assertIsNotNone(db.get_first_snapshot_total())
        self.assertTrue(db.get_snapshots(10))
        now = datetime.now()
        db.save_weekly_review(now - timedelta(days=7), now, 3, 2, 1, 1.5, "ok")
        self.assertIsNotNone(db.get_last_weekly_review_date())
        db.save_backtest_run(6, "2026-01-01", "2026-06-30", 10, 6, 4, 0.6, 1.1, 1.2, 5.0,
                             1.3, 4.2, [1, 2], {"k": 1})
        db.save_pending_confirmation("c-1", {"a": 1}, {"b": 2}, {"c": 3})
        db.update_confirmation_status("c-1", "approved")

    def test_screener_upsert(self):
        import coin_screener
        row = {"scan_date": "2026-12-13", "coin_id": "solana", "symbol": "SOL", "name": "Solana",
               "price_usd": 1.0, "market_cap": 1e9, "volume_24h": 1e8, "change_24h_pct": 1.0,
               "change_7d_pct": 2.0, "change_30d_pct": 3.0, "momentum_score": 50,
               "risk_tier": "tier2", "category": "L1", "sparkline_7d": [1, 2]}
        for score in (50, 60):
            coin_screener._save_screening({**row, "momentum_score": score})
        rows = coin_screener.get_latest_screening()
        self.assertEqual([r["momentum_score"] for r in rows if r["coin_id"] == "solana"], [60])

    def test_dropped_connection_is_replaced(self):
        db._db().close()
        self.assertEqual(db._execute("SELECT 1 AS x", fetch="one")["x"], 1)


class FakeMySQL:
    """Rows shaped the way pymysql returns them: JSON as text, Decimal, naive datetimes, 0/1."""

    def __init__(self, data):
        self.data = data

    def tables(self):
        return set(self.data)

    def count(self, table):
        return len(self.data[table])

    def rows(self, table):
        yield from self.data[table]


@unittest.skipUnless(URL, "set TEST_DATABASE_URL to run against PostgreSQL")
class MigrateFromMySQL(unittest.TestCase):
    def setUp(self):
        from decimal import Decimal
        import migrate_mysql_to_postgres as mig
        self.mig = mig
        self.patch = mock.patch.object(config, "DATABASE_URL", URL)
        self.patch.start()
        db._local.conn = None
        self.pg = db._db()
        self.pg.execute("DROP SCHEMA public CASCADE; CREATE SCHEMA public")
        ts = datetime(2026, 11, 1, 8, 0, 0)
        self.src = FakeMySQL({
            "bot_state": [
                {"k": "halt_reason", "v": "daily loss", "updated_at": ts},
                {"k": "position_BTC/USDT", "v": json.dumps({"qty": 0.0002, "cost": 19.5}),
                 "updated_at": ts},
                {"k": "spec_sleeve", "v": json.dumps({"positions": {}, "realised_pnl": -3.0}),
                 "updated_at": ts},
            ],
            "trades": [
                {"id": 17, "action": "buy", "amount_usd": Decimal("7.50"),
                 "btc_qty": Decimal("0.00007700"), "price": Decimal("97000.00"),
                 "decision": json.dumps({"trade_usd": 7.5}), "market": json.dumps({"symbol": "BTC/USDT"}),
                 "success": 1, "error": None, "outcome": "correct",
                 "price_after_4h": Decimal("98000.00"), "lesson_generated": 0, "created_at": ts},
                {"id": 42, "action": "hold", "amount_usd": Decimal("0"), "btc_qty": Decimal("0"),
                 "price": Decimal("3000.00"), "decision": "{}", "market": "{}", "success": 1,
                 "error": "bad\x00byte", "outcome": None, "price_after_4h": None,
                 "lesson_generated": 0, "created_at": ts},
            ],
            "lessons": [{"id": 5, "lesson": "wait for confirmation", "source": "self_correction",
                         "trade_id": 17, "category": "timing", "times_applied": 2, "active": 1,
                         "created_at": ts}],
            "coin_watchlist": [],
        })

    def tearDown(self):
        db._local.conn = None
        self.patch.stop()

    def test_copies_everything_keeps_ids_and_moves_sequences_on(self):
        lines = []
        copied = self.mig.migrate(self.src, self.pg, out=lines.append)
        self.assertEqual(copied["trades"], 2)
        self.assertEqual(copied["bot_state"], 3)
        self.assertEqual(db.get_state("halt_reason"), "daily loss")
        self.assertEqual(db.get_position("BTC/USDT")["cost"], 19.5)
        self.assertIn("wait for confirmation", db.get_active_lessons())
        new_id = int(db.log_trade({"action": "hold", "success": True}, {}, {"price": 1}))
        self.assertEqual(new_id, 43)                                  # after the copied 42
        self.assertEqual(db._execute("SELECT error FROM trades WHERE id = 42",
                                     fetch="one")["error"], "badbyte")
        self.assertTrue(any("NUL" in l for l in lines))
        self.assertTrue(any("narrative_tracking" in l and "skipped" in l for l in lines))

    def test_refuses_a_non_empty_target_unless_replacing(self):
        self.mig.migrate(self.src, self.pg, out=lambda *_: None)
        with self.assertRaises(SystemExit):
            self.mig.migrate(self.src, self.pg, out=lambda *_: None)
        copied = self.mig.migrate(self.src, self.pg, replace=True, out=lambda *_: None)
        self.assertEqual(copied["trades"], 2)

    def test_a_count_mismatch_rolls_everything_back(self):
        class Short(FakeMySQL):
            def count(self, table):
                return len(self.data[table]) + (1 if table == "lessons" else 0)
        with self.assertRaisesRegex(RuntimeError, "lessons"):
            self.mig.migrate(Short(self.src.data), self.pg, out=lambda *_: None)
        self.assertIsNone(db.get_state("halt_reason"))               # bot_state rolled back too


if __name__ == "__main__":
    unittest.main()
