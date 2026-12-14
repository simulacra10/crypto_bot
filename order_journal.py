"""
The order journal, kept in the database (see executor's "Order journal and
outcomes"). One bot_state row per operation — `order_journal:<client id>` —
so concurrent orders never overwrite each other's entries, and an entry is
deleted in the same transaction that books its fill (database.atomic).

    venv/bin/python order_journal.py          # list unsettled entries
"""
from __future__ import annotations

import json

import database as db

PREFIX = "order_journal:"
LEGACY_KEY = "pending_orders"     # where ffd2a65 kept unsettled orders, as one dict


class DbJournal:
    def put(self, cid: str, entry: dict) -> None:
        db.set_state(PREFIX + cid, json.dumps(entry))

    def get(self, cid: str) -> dict | None:
        raw = db.get_state(PREFIX + cid)
        return json.loads(raw) if raw else None

    def drop(self, cid: str) -> bool:
        """Delete the entry; True if this call deleted it. Inside
        database.atomic() the row stays locked until commit, so of two
        callers settling the same order only one gets True."""
        return db.clear_state(PREFIX + cid)

    def all(self) -> dict[str, dict]:
        return {k[len(PREFIX):]: json.loads(v) for k, v in db.list_state(PREFIX).items()}

    def migrate(self) -> int:
        """Move orders the previous version (ffd2a65) left unsettled under
        LEGACY_KEY into the journal, as book "legacy": that version didn't
        record which ledger an order was for or the stop it released, so
        recovery won't settle them on its own (main._recover_legacy). One
        transaction: they're never in neither place. Returns how many."""
        raw = db.get_state(LEGACY_KEY)
        if raw is None:
            return 0
        pending = json.loads(raw) or {}
        with db.atomic():
            for cid, intent in pending.items():
                self.put(cid, {**intent, "book": "legacy"})
            db.clear_state(LEGACY_KEY)
        return len(pending)


if __name__ == "__main__":
    db.init()
    entries = DbJournal().all()
    if not entries:
        print("No unsettled orders.")
    for cid, e in entries.items():
        print(cid, json.dumps(e))
