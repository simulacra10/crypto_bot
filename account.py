"""
One database, one trading account.

Positions, the spec sleeve, halts, /risk settings and the trades table that
feeds Kelly sizing and the circuit breakers are stored without saying which
account they belong to. Run paper and then live on the same database and the
simulated cost basis, spec exits (a spec take-profit sells without asking)
and paper results would drive real trades.

So the database records the account it belongs to — the exchange and the
mode, e.g. "binanceus:paper" — the first time the bot starts on it, and
refuses to start with any other. Use a separate database per account:
    PG_DATABASE=crypto_bot_paper   then   bash deploy/setup_postgres.sh

A database that already holds trading history from before this check has no
record of its account: the bot refuses it until you confirm which account
the history belongs to (with the bot stopped):
    venv/bin/python account.py bind        # it's the account .env selects now
"""
from __future__ import annotations

import logging

import config
import database as db

logger = logging.getLogger(__name__)

STATE_KEY = "trading_account"


def current() -> str:
    """The account .env selects: exchange and mode."""
    return f"{config.EXCHANGE}:{config.MODE}"


def check() -> str | None:
    """Why the bot must not start on this database, or None (then it's bound
    to the current account, recording it on a fresh database)."""
    want = current()
    have = db.get_state(STATE_KEY)
    if have == want:
        return None
    if have is not None:
        return (f"this database belongs to the {have} account, and .env now selects "
                f"{want}. Positions, spec exits and trade history would carry across. "
                f"Use a separate database for {want} (set PG_DATABASE, then run "
                f"bash deploy/setup_postgres.sh), or switch .env back.")
    if db.has_trading_history():
        return (f"this database has trading history from before accounts were recorded, "
                f"so it can't tell whether it belongs to {want}. If it does, stop the bot "
                f"and run: venv/bin/python account.py bind. Otherwise use a separate "
                f"database for {want} (set PG_DATABASE, then bash deploy/setup_postgres.sh).")
    db.set_state(STATE_KEY, want)
    logger.info("Database bound to the %s account", want)
    return None


def bind() -> str:
    """Record that this database's history belongs to the current account."""
    want = current()
    db.set_state(STATE_KEY, want)
    return want


if __name__ == "__main__":
    import sys
    if len(sys.argv) >= 2 and sys.argv[1] == "bind":
        db.init()
        prev = db.get_state(STATE_KEY)
        if prev and prev != current() and "--force" not in sys.argv:
            print(f"This database belongs to {prev}. Rebinding it to {current()} carries "
                  f"its positions and history across; add --force if that's what you want.")
            sys.exit(1)
        print(f"Database bound to {bind()}.")
    else:
        print(__doc__)
