"""
One database, one trading account.

Positions, the spec sleeve, halts, /risk settings, the order journal and the
trades table that feeds Kelly sizing and the circuit breakers are stored
without saying which account they belong to. Run paper and then live on the
same database — or live on one Binance.US account, then on another — and one
account's cost basis, spec exits (a spec take-profit sells without asking)
and history would drive the other's trades.

So the database records the account it belongs to the first time the bot
starts on it, and refuses to start with any other:
  - the exchange and the mode, e.g. "binanceus:live";
  - for testnet and live, the exchange account itself: its user id when the
    exchange reports one (a new API key for the same account is fine), else
    a fingerprint of the API key (then a new key needs `account.py bind`).
Use a separate database per account:
    PG_DATABASE=crypto_bot_live   then   bash deploy/setup_postgres.sh

A database that already holds trading history from before this check has no
record of its account: the bot refuses it until you confirm which account
the history belongs to (with the bot stopped):
    venv/bin/python account.py bind        # it's the account .env selects now
"""
from __future__ import annotations

import hashlib
import logging

import config
import database as db

logger = logging.getLogger(__name__)

STATE_KEY = "trading_account"         # exchange:mode
ID_KEY = "trading_account_id"         # uid:<n> or key:<fingerprint> (testnet / live)

USE_SEPARATE = ("Use a separate database for it (set PG_DATABASE in .env, then run "
                "bash deploy/setup_postgres.sh)")


def current() -> str:
    """The account .env selects: exchange and mode."""
    return f"{config.EXCHANGE}:{config.MODE}"


def identity(exchange) -> str | None:
    """The exchange account the API key belongs to (None in paper mode):
    its user id when the account endpoint reports one, else a fingerprint
    of the API key. Raises if the account can't be read."""
    if config.PAPER:
        return None
    info = (exchange.fetch_balance() or {}).get("info") or {}
    uid = info.get("uid") or info.get("userId")
    if uid:
        return f"uid:{uid}"
    key = (config.BINANCE_API_KEY or "").encode()
    return "key:" + hashlib.sha256(key).hexdigest()[:16]


def check(exchange=None) -> str | None:
    """Why the bot must not start on this database, or None (then it's bound
    to the current account, recording it on a fresh database)."""
    want = current()
    have = db.get_state(STATE_KEY)
    if have is not None and have != want:
        return (f"this database belongs to the {have} account, and .env now selects "
                f"{want}. Positions, spec exits and trade history would carry across. "
                f"{USE_SEPARATE}, or switch .env back.")
    if have is None and db.has_trading_history():
        return (f"this database has trading history from before accounts were recorded, "
                f"so it can't tell whether it belongs to {want}. If it does, stop the bot "
                f"and run: venv/bin/python account.py bind. Otherwise: {USE_SEPARATE}.")
    ident = identity(exchange) if exchange is not None else None
    have_id = db.get_state(ID_KEY)
    if ident and have_id and have_id != ident:
        if have_id.startswith("key:") and ident.startswith("key:"):
            return (f"this database was bound with a different {config.EXCHANGE_NAME} API "
                    f"key. If it's a new key for the same account, stop the bot and run: "
                    f"venv/bin/python account.py bind --force. If it's another account: "
                    f"{USE_SEPARATE}.")
        return (f"this database belongs to another {config.EXCHANGE_NAME} account "
                f"({have_id}; the API key in .env is for {ident}). Positions, spec exits "
                f"and trade history would carry across. {USE_SEPARATE}, or put back that "
                f"account's key.")
    if ident and not have_id and have is not None and db.has_trading_history():
        # bound before exchange accounts were recorded, with history: whose?
        # The key in .env may not be the account that history came from.
        return (f"this database was bound to {have} before exchange accounts were "
                f"recorded, and it has trading history. It can't tell whether that "
                f"history is from the {config.EXCHANGE_NAME} account of the API key in "
                f".env ({ident}). If it is, stop the bot and run: venv/bin/python "
                f"account.py bind. If not: {USE_SEPARATE}.")
    if have is None:
        db.set_state(STATE_KEY, want)
        logger.info("Database bound to the %s account", want)
    if ident and not have_id:
        db.set_state(ID_KEY, ident)    # a new database, or an old one with no history
        logger.info("Database bound to %s account %s", config.EXCHANGE_NAME, ident)
    return None


def bind(exchange=None) -> str:
    """Record that this database's history belongs to the current account."""
    want = current()
    db.set_state(STATE_KEY, want)
    ident = identity(exchange) if exchange is not None else None
    if ident:
        db.set_state(ID_KEY, ident)
    else:
        db.clear_state(ID_KEY)
    return want + (f" ({ident})" if ident else "")


if __name__ == "__main__":
    import sys
    if len(sys.argv) >= 2 and sys.argv[1] == "bind":
        import market_data as md
        db.init()
        ex = md.get_exchange()
        prev, prev_id = db.get_state(STATE_KEY), db.get_state(ID_KEY)
        ident = identity(ex)
        if ((prev and prev != current()) or (prev_id and ident and prev_id != ident)) \
                and "--force" not in sys.argv:
            print(f"This database belongs to {prev} {prev_id or ''}. Rebinding it to "
                  f"{current()} {ident or ''} carries its positions and history across; "
                  f"add --force if that's what you want.")
            sys.exit(1)
        print(f"Database bound to {bind(ex)}.")
    else:
        print(__doc__)
