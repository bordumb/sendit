"""The ledger's copy in the store: small, complete, and safe between coordinators."""

import pytest

from sendit.adapters.ledger.sqlite import SqliteLedger
from sendit.adapters.storage.local import LocalBlobStore
from sendit.application.copies import LedgerCopies, read_copy
from sendit.domain.ledger import BrokenChainError, EntryType, verify_chain


@pytest.fixture
def store(tmp_path):
    return LocalBlobStore(tmp_path / "store")


def ledger(tmp_path, name):
    return SqliteLedger(tmp_path / f"{name}.db")


def write(book, count, word="a"):
    for n in range(count):
        book.append(EntryType.CHECKS_RUN, {"n": n, "word": word})


def test_a_copy_is_restored_whole_and_with_the_same_hashes(tmp_path, store):
    book = ledger(tmp_path, "one")
    copies = LedgerCopies("x", book, store)
    copies.claim()
    for _ in range(3):
        write(book, 4)
        assert copies.copy() == 4
    assert copies.copy() == 0
    entries = read_copy(store, "x")
    fresh = ledger(tmp_path, "two")
    fresh.load(entries)
    assert list(fresh.entries()) == list(book.entries())
    assert verify_chain(fresh.entries()) == verify_chain(book.entries())
    with pytest.raises(ValueError, match="not empty"):
        fresh.load(entries)


def test_what_a_replaced_coordinator_writes_later_is_ignored(tmp_path, store):
    old_book = ledger(tmp_path, "old")
    old = LedgerCopies("x", old_book, store)
    first = old.claim()
    write(old_book, 5)
    old.copy()
    new_book = ledger(tmp_path, "new")
    new_book.load(read_copy(store, "x"))
    new = LedgerCopies("x", new_book, store)
    assert new.claim() > first
    write(old_book, 3, "stale")
    old.copy()
    write(new_book, 2, "fresh")
    new.copy()
    words = [entry.data["word"] for entry in read_copy(store, "x")]
    assert words == ["a"] * 5 + ["fresh"] * 2


def test_many_small_pieces_are_merged(tmp_path, store):
    book = ledger(tmp_path, "one")
    copies = LedgerCopies("x", book, store, merge_after=4)
    copies.claim()
    for _ in range(9):
        write(book, 1)
        copies.copy()
    assert len(read_copy(store, "x")) == 9


def test_a_missing_piece_is_noticed(tmp_path, store):
    book = ledger(tmp_path, "one")
    copies = LedgerCopies("x", book, store)
    copies.claim()
    for _ in range(3):
        write(book, 2)
        copies.copy()
    names = [name for name in store.list_records("ledger/x/pieces/")]
    (store.local_root / "records" / names[1]).unlink()
    assert len(read_copy(store, "x")) == 2
    path = store.local_root / "records" / names[0]
    path.write_bytes(path.read_bytes()[:-9] + b"012345678")
    with pytest.raises((BrokenChainError, OSError, EOFError, ValueError)):
        read_copy(store, "x")


def test_two_ledgers_can_share_a_store(tmp_path, store):
    for name in ("x", "y"):
        book = ledger(tmp_path, name)
        copies = LedgerCopies(name, book, store)
        copies.claim()
        write(book, 2, name)
        copies.copy()
    assert {entry.data["word"] for entry in read_copy(store, "x")} == {"x"}
