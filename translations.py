"""Which subtitle files this service translated, and out of what.

A translation used to say so in its own name: `Movie.(AI).zh-TW.srt`, read back by
`sidecar_reading` (ADR 0005). The mark kept Bazarr from ever seeing the file - it indexes
`Movie.zh-TW.srt` and ignores any name with another part in it - so the name is now the plain
one every other tool writes, and what the name used to carry is kept here instead (ADR 0007).

The table answers one question, asked by path: did this service write this file, and if so, out
of which subtitle, in which language, with which model. That is strictly more than the name
could say. A name could only be recognised as the *shape* of something this service writes, so a
hand-made `Movie.(AI).zh-TW.srt` read as this service's own; a row here is written only where a
job actually saved a file.

The row can still go stale in the one direction a path lookup cannot see: a file replaced in
place by another tool keeps this service's row, because nothing here opens the file. `written_at`
is kept so a caller that cares can compare it against the file's own mtime.
"""
import sqlite3
import time

_COLUMNS = ("path", "target_lang", "source_lang", "source_path", "backend", "model", "written_at")


def _connect(db_file):
    conn = sqlite3.connect(db_file, timeout=10)
    conn.row_factory = sqlite3.Row
    # WAL, per ADR 0001, as every other connection to this file opens it.
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init(db_file):
    with _connect(db_file) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS translations (
            path TEXT PRIMARY KEY, target_lang TEXT NOT NULL, source_lang TEXT,
            source_path TEXT, backend TEXT, model TEXT, written_at REAL NOT NULL)""")


def record(db_file, *, path, target_lang, source_lang=None, source_path=None,
           backend=None, model=None, written_at=None) -> None:
    """Remember that this service wrote `path`.

    Keyed by path and written with REPLACE: translating the same video again overwrites the file,
    so the row for it says what the file now holds and not what the first run did.

    Never raises. A translation that is on disk is done, and losing the note that this service
    wrote it must not turn a finished job into a failed one.
    """
    try:
        with _connect(db_file) as conn:
            conn.execute(
                "REPLACE INTO translations (path, target_lang, source_lang, source_path, backend,"
                " model, written_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (path, target_lang, source_lang, source_path, backend, model,
                 time.time() if written_at is None else written_at))
    except Exception:
        pass


def of(db_file, paths) -> dict:
    """{path: row} for those of `paths` this service wrote, as a dict of plain dicts.

    Takes the whole list a page is about to show, because a panel asks about every sidecar beside
    one video at once and a query per file would be a query per row on the page.
    """
    paths = list(paths)
    if not paths:
        return {}
    found = {}
    try:
        with _connect(db_file) as conn:
            # Chunked: SQLite's default limit on a statement's variables is 999, and a show with
            # many episodes asks about more sidecars than that in one go.
            for start in range(0, len(paths), 500):
                batch = paths[start:start + 500]
                marks = ", ".join("?" * len(batch))
                for row in conn.execute(
                        f"SELECT {', '.join(_COLUMNS)} FROM translations WHERE path IN ({marks})",
                        batch):
                    found[row["path"]] = dict(row)
    except Exception:
        return {}
    return found


def forget(db_file, path) -> None:
    """Drop the note for a path, for a file this service no longer stands behind."""
    try:
        with _connect(db_file) as conn:
            conn.execute("DELETE FROM translations WHERE path = ?", (path,))
    except Exception:
        pass
