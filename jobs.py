"""Persistent job queue: one job per movie or episode, run one at a time.

Jobs live in SQLite next to the legacy queue, so they survive a restart. A
job that was running when the backend stopped is marked failed on startup,
never lost silently. A shift job still queued from the version that offered
Shift timing is marked failed there too: no runner takes it.
"""
import json
import sqlite3
import time
from dataclasses import dataclass, field

ACTIVE = ("queued", "running")
_ACTIVE_SQL = f"status IN {ACTIVE}"
_TRANSLATED_STATUSES = ("done", "skipped")
# The ops whose finished job produced this language's sidecar: a translate job wrote the
# `(AI).<lang>.srt`, and a convert job wrote the plain `<lang>.srt` out of a Chinese subtitle
# already beside the video. A sync job
# changed a subtitle that was already there, so it produced none.
_SIDECAR_WRITING_OPS = ("translate", "convert")
# The ops a badge reads: the ones that write or rewrite the sidecar a badge answers
# for. An op that is not real subtitle work - a benchmark run, say - says nothing
# about a title's subtitles, so it leaves every badge exactly as it was.
_BADGE_OPS = ("translate", "sync", "convert")


@dataclass(frozen=True)
class BadgeTargets:
    """What the job queue answers for a badge, as data: (video_path, target_lang) sets.

    active - a translate, sync or convert job queued or running for that title and
    language: the badge answers running, and a job for any other op is not in it.
    translated - a job that produced this language's sidecar finished for it, which
    a translate job and a convert job both do: the badge answers done, before the
    media server has rescanned the item. A badge takes this one
    value, so the two sets cannot be swapped or reach the rule apart.
    ai_written - the part of translated a translate job finished for: the sidecar it wrote, or
    found, is this service's own `(AI).<lang>.srt` rather than the plain `<lang>.srt` a convert
    job writes (ADR 0005)."""
    active: set[tuple[str, str]]
    translated: set[tuple[str, str]]
    ai_written: set[tuple[str, str]] = field(default_factory=set)

_COLUMNS = ("id", "op", "server", "item_id", "title", "video_path", "target_lang",
            "backend", "model", "overwrite", "params", "status", "progress",
            "message", "created_at", "updated_at")


def _connect(db_file):
    conn = sqlite3.connect(db_file, timeout=10)
    conn.row_factory = sqlite3.Row
    # WAL, per ADR 0001: a page reads the queue while the job runner writes to it,
    # and the mode is a property of the file, so every connection to this database
    # gets it - including the ones the legacy queue opens for itself.
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def _row(row) -> dict:
    job = dict(row)
    job["overwrite"] = bool(job["overwrite"])
    job["params"] = json.loads(job["params"] or "{}")
    return job


def init(db_file):
    now = time.time()
    with _connect(db_file) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS jobs (
            id INTEGER PRIMARY KEY, op TEXT NOT NULL, server TEXT, item_id TEXT,
            title TEXT, video_path TEXT NOT NULL, target_lang TEXT NOT NULL,
            backend TEXT, model TEXT, overwrite INTEGER NOT NULL DEFAULT 0,
            params TEXT, status TEXT NOT NULL, progress REAL NOT NULL DEFAULT 0,
            message TEXT, created_at REAL NOT NULL, updated_at REAL NOT NULL)""")
        conn.execute("""UPDATE jobs SET status = 'failed', message = 'Interrupted by a restart',
                        updated_at = ? WHERE status = 'running'""", (now,))
        # Shift timing is no longer a job this service can run, so a shift job still
        # queued from an earlier version ends here, next to the rule for a job that
        # was running. Finished shift rows stay as they are.
        conn.execute("""UPDATE jobs SET status = 'failed', message = 'Shift timing was removed',
                        updated_at = ? WHERE status = 'queued' AND op = 'shift'""", (now,))


def add(db_file, *, op, video_path, target_lang, title="", server=None, item_id=None,
        backend=None, model=None, overwrite=False, params=None) -> tuple[dict, bool]:
    """Queue a job. Returns (job, created); an identical job that is already
    queued or running is returned instead of a duplicate."""
    now = time.time()
    with _connect(db_file) as conn:
        params_json = json.dumps(params or {}, sort_keys=True)
        existing = conn.execute(
            f"SELECT * FROM jobs WHERE op = ? AND video_path = ? AND target_lang = ? AND {_ACTIVE_SQL}"
            " AND COALESCE(backend, '') = ? AND COALESCE(model, '') = ? AND overwrite = ? AND params = ?",
            (op, video_path, target_lang, backend or "", model or "", int(overwrite), params_json)).fetchone()
        if existing:
            return _row(existing), False
        cursor = conn.execute(
            "INSERT INTO jobs (op, server, item_id, title, video_path, target_lang, backend, model,"
            " overwrite, params, status, progress, message, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'queued', 0, '', ?, ?)",
            (op, server, item_id, title, video_path, target_lang, backend, model,
             int(overwrite), params_json, now, now))
        job = conn.execute("SELECT * FROM jobs WHERE id = ?", (cursor.lastrowid,)).fetchone()
        return _row(job), True


def claim_next(db_file, skip_backends=()) -> dict | None:
    """The oldest queued job, marked running. Jobs on a backend in
    skip_backends (e.g. Gemini at its daily limit) wait their turn."""
    with _connect(db_file) as conn:
        query, args = "SELECT * FROM jobs WHERE status = 'queued'", []
        if skip_backends:
            query += f" AND COALESCE(backend, '') NOT IN ({','.join('?' * len(skip_backends))})"
            args += list(skip_backends)
        row = conn.execute(query + " ORDER BY id LIMIT 1", args).fetchone()
        if row is None:
            return None
        conn.execute("UPDATE jobs SET status = 'running', progress = 0, message = '', updated_at = ?"
                     " WHERE id = ?", (time.time(), row["id"]))
        return _row(conn.execute("SELECT * FROM jobs WHERE id = ?", (row["id"],)).fetchone())


def update(db_file, job_id, **fields):
    fields["updated_at"] = time.time()
    names = [name for name in fields if name in _COLUMNS]
    with _connect(db_file) as conn:
        conn.execute(f"UPDATE jobs SET {', '.join(f'{n} = ?' for n in names)} WHERE id = ?",
                     [fields[n] for n in names] + [job_id])


def note_waiting(db_file, backend, note, waiting):
    """While waiting, show note on queued jobs for backend that have no
    message; once not waiting, take that note off again. Other messages are
    left alone."""
    old, new = ("", note) if waiting else (note, "")
    with _connect(db_file) as conn:
        conn.execute("UPDATE jobs SET message = ? WHERE status = 'queued' AND backend = ? AND COALESCE(message, '') = ?",
                     (new, backend, old))


def get(db_file, job_id) -> dict | None:
    with _connect(db_file) as conn:
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return _row(row) if row else None


def recent(db_file, limit=100) -> list[dict]:
    """Active jobs first (oldest first), then the latest finished ones."""
    with _connect(db_file) as conn:
        active = conn.execute(f"SELECT * FROM jobs WHERE {_ACTIVE_SQL} ORDER BY id").fetchall()
        done = conn.execute(f"SELECT * FROM jobs WHERE NOT {_ACTIVE_SQL} ORDER BY id DESC LIMIT ?",
                            (limit,)).fetchall()
        return [_row(r) for r in active] + [_row(r) for r in done]


def badge_targets(db_file) -> BadgeTargets:
    """What the job queue answers for every badge, in one read.

    One read per page request, next to the library cache, so a job that finished
    after the cache was filled still answers. A translate job that finished wrote
    its sidecar, and so did a convert job; one that skipped found a sidecar already
    there. Either way the title has that language's sidecar, even while the media
    server still lists its old view of the item. Only a job that produced the
    sidecar counts, and only one that produced it: a finished sync job changed a
    subtitle that was already there, and a failed job saved nothing. Only a job
    that works on subtitles counts as active either: a queued or running job for
    any other op leaves every badge as it was."""
    with _connect(db_file) as conn:
        rows = conn.execute("SELECT video_path, target_lang, op, status FROM jobs").fetchall()
    active, translated, ai_written = set(), set(), set()
    for r in rows:
        pair = (r["video_path"], r["target_lang"])
        if r["op"] in _BADGE_OPS and r["status"] in ACTIVE:
            active.add(pair)
        elif r["op"] in _SIDECAR_WRITING_OPS and r["status"] in _TRANSLATED_STATUSES:
            translated.add(pair)
            if r["op"] == "translate":
                ai_written.add(pair)
    return BadgeTargets(active, translated, ai_written)


def clear_finished(db_file):
    with _connect(db_file) as conn:
        conn.execute(f"DELETE FROM jobs WHERE NOT {_ACTIVE_SQL}")
