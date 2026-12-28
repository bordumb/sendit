"""Measure catalog CPU work with an existing ledger in read-only mode."""

import argparse
import hashlib
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from sendit.adapters.cli import catalog
from sendit.application import versions
from sendit.application.history import History
from sendit.domain.ledger import Entry


def main() -> None:
    """Print stable checksums for comparing two checkouts without exposing scores."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    args = parser.parse_args()
    root = args.workspace.resolve()
    uri = (root / ".sendit/ledger.db").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        entries = [
            Entry.model_validate(
                dict(r) | {"actor": json.loads(r["actor"]), "data": json.loads(r["data"])}
            )
            for r in db.execute("SELECT * FROM entries ORDER BY seq")
        ]
    counts = {"histories": 0, "versions": 0}
    read, summarize = History.read, versions.study_versions

    def counted_read(*a, **kw):
        counts["histories"] += 1
        return read(*a, **kw)

    def counted_summary(*a, **kw):
        counts["versions"] += 1
        return summarize(*a, **kw)

    with (
        patch.object(catalog, "_ledger_entries", lambda _: entries),
        patch.object(History, "read", staticmethod(counted_read)),
        patch.object(versions, "study_versions", counted_summary),
    ):
        start = time.perf_counter()
        rows = catalog.collect_catalog(root)
        markdown = catalog.render_index(rows)
        elapsed = time.perf_counter() - start
    print(
        json.dumps(
            dict(
                **counts,
                seconds=round(elapsed, 3),
                studies=len(rows),
                entries=len(entries),
                snapshot=entries[-1].hash if entries else None,
                rows=hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
                markdown=hashlib.sha256(markdown.encode()).hexdigest(),
            )
        )
    )


if __name__ == "__main__":
    main()
