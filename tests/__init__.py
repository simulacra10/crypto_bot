# Unit tests run without a database (they fake the db functions they use):
# database.atomic() — one transaction — becomes a plain block here, and
# order-outcome lookups don't pause between tries. tests.test_postgres
# exercises the real transaction against PostgreSQL.
import contextlib as _contextlib

import database as _database
import executor as _executor

_executor._sleep = lambda _s: None
REAL_ATOMIC = _database.atomic          # tests.test_postgres puts it back
_database.atomic = _contextlib.nullcontext

# Every test starts with an empty order journal: an entry one test leaves
# behind (an unknown outcome, a lost stop) would otherwise keep a later
# test's /start from trading, which is what it's for.
import unittest as _unittest

_run = _unittest.TestCase.run


def _fresh_journal_run(self, *args, **kwargs):
    _executor.JOURNAL = _executor.MemoryJournal()
    return _run(self, *args, **kwargs)


_unittest.TestCase.run = _fresh_journal_run
