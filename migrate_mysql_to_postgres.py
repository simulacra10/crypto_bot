#!/usr/bin/env python3
"""
One-off copy of the bot's MySQL database into PostgreSQL.

    venv/bin/python migrate_mysql_to_postgres.py --check   # counts only, writes nothing
    venv/bin/python migrate_mysql_to_postgres.py           # copy

Reads MYSQL_* from .env (the old database) and DATABASE_URL / PG_* (the new
one). STOP THE BOT AND THE API FIRST
(sudo systemctl stop crypto-bot crypto-bot-api): rows written during the copy
would be missed.

What it does:
  1. applies postgres_schema.sql to the target;
  2. refuses if any target table already has rows (pass --replace to empty
     them first — e.g. to re-run after a failed attempt);
  3. copies every table, keeping ids, in one transaction — all or nothing;
  4. moves each id sequence past the highest copied id;
  5. checks row counts match, table by table.

bot_state is the important one: halt flags, tracked positions (cost basis for
take-profit), the spec sleeve ledger, suggestions and /risk overrides. Trades
and lessons carry the Kelly/self-correction history.

Postgres can't store NUL (\\x00) characters in text or JSON; any found are
removed and counted in the report.
"""
from __future__ import annotations

import argparse
import itertools
import sys

TABLES = [
    "bot_state", "portfolio_snapshots", "trades", "lessons", "weekly_reviews",
    "pending_confirmations", "bot_events", "coin_research", "coin_watchlist",
    "backtest_runs", "claude_api_logs", "coin_screenings", "market_reports",
    "narrative_tracking",
]


class MySQLSource:
    """Reads tables from the old MySQL database (streamed, not loaded whole)."""

    def __init__(self):
        import pymysql
        from pymysql.cursors import SSDictCursor

        import config
        self._cursor_class = SSDictCursor
        self.conn = pymysql.connect(
            host=config.MYSQL_HOST, port=config.MYSQL_PORT, user=config.MYSQL_USER,
            password=config.MYSQL_PASSWORD, database=config.MYSQL_DATABASE,
            charset="utf8mb4", connect_timeout=10,
        )

    def tables(self) -> set[str]:
        with self.conn.cursor() as cur:
            cur.execute("SHOW TABLES")
            return {r[0] for r in cur.fetchall()}

    def count(self, table: str) -> int:
        with self.conn.cursor() as cur:
            cur.execute(f"SELECT COUNT(*) FROM `{table}`")
            return int(cur.fetchone()[0])

    def rows(self, table: str):
        with self.conn.cursor(self._cursor_class) as cur:
            cur.execute(f"SELECT * FROM `{table}`")
            yield from cur


def _clean(value, stats: dict, table: str):
    if isinstance(value, str) and "\x00" in value:
        stats[table] = stats.get(table, 0) + 1
        return value.replace("\x00", "")
    if isinstance(value, (bytes, bytearray)):
        return _clean(bytes(value).decode("utf-8", "replace"), stats, table)
    return value


def _pg_columns(pg, table: str) -> list[str]:
    rows = pg.execute(
        "SELECT column_name FROM information_schema.columns "
        "WHERE table_schema = current_schema() AND table_name = %s ORDER BY ordinal_position",
        (table,)).fetchall()
    return [r["column_name"] for r in rows]


def migrate(source, pg, replace: bool = False, check: bool = False, out=print) -> dict:
    """Copy every table from `source` into the Postgres connection `pg`.
    Returns {table: rows copied}. Raises (and rolls back) on any mismatch."""
    import database as db

    src_tables = source.tables()
    with open(db.SCHEMA_FILE) as f:
        pg.execute(f.read())

    if check:
        for t in TABLES:
            n = source.count(t) if t in src_tables else None
            out(f"  {t:<24} {'(not in MySQL)' if n is None else n}")
        return {}

    busy = [t for t in TABLES if pg.execute(f"SELECT 1 FROM {t} LIMIT 1").fetchone()]
    if busy and not replace:
        raise SystemExit(f"Target already has rows in: {', '.join(busy)} — "
                         f"refusing to mix data (use --replace to empty them first)")

    copied, nul_fixes = {}, {}
    with pg.transaction():
        if replace:
            pg.execute("TRUNCATE " + ", ".join(TABLES) + " RESTART IDENTITY")
        for t in TABLES:
            if t not in src_tables:
                out(f"  {t:<24} skipped (not in MySQL)")
                continue
            target_cols = _pg_columns(pg, t)
            rows = source.rows(t)
            first = next(rows, None)
            n = 0
            if first is not None:
                cols = [c for c in first if c in target_cols]
                dropped = [c for c in first if c not in target_cols]
                if dropped:
                    out(f"  {t}: MySQL-only columns not copied: {dropped}")
                with pg.cursor().copy(f"COPY {t} ({', '.join(cols)}) FROM STDIN") as cp:
                    for row in itertools.chain([first], rows):
                        cp.write_row([_clean(row[c], nul_fixes, t) for c in cols])
                        n += 1
                if "id" in cols and t != "pending_confirmations":
                    pg.execute(
                        f"SELECT setval(pg_get_serial_sequence('{t}', 'id'), "
                        f"(SELECT COALESCE(MAX(id), 0) + 1 FROM {t}), false)")
            got = pg.execute(f"SELECT COUNT(*) AS n FROM {t}").fetchone()["n"]
            expected = source.count(t)
            if got != expected or n != expected:
                raise RuntimeError(f"{t}: MySQL has {expected} rows, copied {n}, "
                                   f"Postgres has {got} — rolled back")
            copied[t] = got
            out(f"  {t:<24} {got} rows")
    for t, k in nul_fixes.items():
        out(f"  note: removed NUL characters from {k} value(s) in {t}")
    return copied


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="show row counts; write nothing")
    ap.add_argument("--replace", action="store_true",
                    help="empty the Postgres tables first (re-running a failed copy)")
    args = ap.parse_args(argv)

    import database as db
    source = MySQLSource()
    pg = db._connect()
    info = pg.info
    print(f"MySQL → PostgreSQL ({info.user}@{info.host}/{info.dbname})")
    copied = migrate(source, pg, replace=args.replace, check=args.check)
    if not args.check:
        print(f"Done: {sum(copied.values())} rows in {len(copied)} tables. "
              f"Start the bot and check /status and /risk.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
