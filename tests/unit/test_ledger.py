"""The ledger only grows, and later edits are detectable."""

import runpy
import sqlite3
import threading
from pathlib import Path

import pytest

from sendit.adapters.ledger.sqlite import SqliteLedger
from sendit.domain.ledger import Actor, BrokenChainError, EntryType, verify_chain


@pytest.fixture
def ledger(tmp_path):
    return SqliteLedger(tmp_path / "ledger.db")


def fill(ledger, count=3):
    for n in range(count):
        ledger.append(EntryType.METRICS, {"n": n, "x": 0.1 * n}, study="s", run=f"r{n % 2}")


def test_entries_chain_and_filter(ledger):
    fill(ledger)
    ledger.append(EntryType.PEEKED, {}, study="s", run="r0", actor=Actor(name="a", kind="agent"))
    assert verify_chain(ledger.entries())
    assert [e.data.get("n") for e in ledger.entries(run="r0")] == [0, 2, None]
    assert [e.actor.kind for e in ledger.entries(types=[EntryType.PEEKED])] == ["agent"]


def test_the_database_refuses_edits(ledger):
    fill(ledger)
    raw = sqlite3.connect(ledger.path)
    with pytest.raises(sqlite3.IntegrityError, match="cannot be edited"):
        raw.execute("UPDATE entries SET data = '{}' WHERE seq = 2")
    with pytest.raises(sqlite3.IntegrityError, match="cannot be deleted"):
        raw.execute("DELETE FROM entries WHERE seq = 2")


@pytest.mark.parametrize(
    "tamper",
    ["UPDATE entries SET data = '{\"n\": 9}' WHERE seq = 2", "DELETE FROM entries WHERE seq = 2"],
)
def test_a_forced_edit_breaks_the_chain(ledger, tamper):
    fill(ledger)
    raw = sqlite3.connect(ledger.path)
    raw.executescript(f"DROP TRIGGER no_edit; DROP TRIGGER no_delete; {tamper};")
    with pytest.raises(BrokenChainError):
        verify_chain(ledger.entries())


def test_many_writers_share_one_chain(ledger):
    other = SqliteLedger(ledger.path)
    threads = [threading.Thread(target=fill, args=(db, 20)) for db in (ledger, other) * 2]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    entries = list(ledger.entries())
    assert len(entries) == 80
    verify_chain(entries)


def test_a_copy_is_complete_and_leaves_out_logs(ledger, tmp_path):
    fill(ledger)
    ledger.append_log("r0", "j", 1, "text")
    ledger.set_cursor("node", 7)
    ledger.snapshot(tmp_path / "copy.db")
    copy = SqliteLedger(tmp_path / "copy.db")
    assert verify_chain(copy.entries()) == verify_chain(ledger.entries())
    assert copy.get_cursor("node") == 7
    assert copy.read_log("r0") == [] and ledger.read_log("r0")


def test_each_claim_is_higher(ledger):
    assert ledger.claim_epoch() == 1
    assert ledger.claim_epoch() == 2
    assert ledger.claim_epoch(at_least=9) == 10


def test_the_published_message_format_is_current():
    root = Path(__file__).parents[2]
    module = runpy.run_path(str(root / "scripts/write_schema.py"))
    assert module["build"]() == (root / "agent/protocol.schema.json").read_text()
