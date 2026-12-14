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


class DbJournal:
    def put(self, cid: str, entry: dict) -> None:
        db.set_state(PREFIX + cid, json.dumps(entry))

    def drop(self, cid: str) -> bool:
        """Delete the entry; True if this call deleted it. Inside
        database.atomic() the row stays locked until commit, so of two
        callers settling the same order only one gets True."""
        return db.clear_state(PREFIX + cid)

    def all(self) -> dict[str, dict]:
        return {k[len(PREFIX):]: json.loads(v) for k, v in db.list_state(PREFIX).items()}


if __name__ == "__main__":
    db.init()
    entries = DbJournal().all()
    if not entries:
        print("No unsettled orders.")
    for cid, e in entries.items():
        print(cid, json.dumps(e))
