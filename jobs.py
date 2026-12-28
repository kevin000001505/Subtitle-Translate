"""Persistent job queue: one job per movie or episode, run one at a time.

Jobs live in SQLite next to the legacy queue, so they survive a restart. A
job that was running when the backend stopped is marked failed on startup,
never lost silently. A shift job still queued from the version that offered
Shift timing is marked failed there too: no runner takes it.

Every piece of work the backend does now has a row here, whoever asked for it: the library
page queueing a selection, and a translate request posted to `/translate` by Bazarr's
post-processing hook (ADR 0008). `origin` says which, so one list can show both and the
operator can tell work they started from work that arrived on its own.
"""
import json
import sqlite3
import time
from dataclasses import dataclass

ACTIVE = ("queued", "running")
_ACTIVE_SQL = f"status IN {ACTIVE}"
_TRANSLATED_STATUSES = ("done", "skipped")
# A job the operator stopped. It is a finished status, not an active one, so a cancelled job
# leaves every badge exactly as a failed one does: it saved no file (ADR 0008).
CANCELLED = "cancelled"

# Where a job came from, which is the one thing a unified list cannot work out for itself.
ORIGIN_LIBRARY = "library"      # the library page's own selection (POST /jobs)
ORIGIN_API = "api"              # a translate request posted to /translate, Bazarr's hook today
ORIGIN_SEERR = "seerr"          # a Seerr webhook, posted to /webhooks/seerr (ADR 0011)
ORIGINS = (ORIGIN_LIBRARY, ORIGIN_API, ORIGIN_SEERR)
# The ops whose finished job produced this language's sidecar: a translate job wrote it out of a
# source subtitle, and a convert job out of a Chinese subtitle already beside the video. Both
# write the same plain `<lang>.srt` (ADR 0007). A sync job changed a subtitle that was already
# there, so it produced none.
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

    There used to be a third set, `ai_written`, naming the pairs a translate job finished for,
    because a translate job wrote `(AI).<lang>.srt` and a convert job the plain `<lang>.srt` and
    a panel had to name the right one. Both write the plain name now (ADR 0007), so there is
    nothing left to tell apart."""
    active: set[tuple[str, str]]
    translated: set[tuple[str, str]]

_COLUMNS = ("id", "op", "server", "item_id", "title", "video_path", "target_lang",
            "source_lang", "origin", "backend", "model", "overwrite", "params", "status",
            "progress", "message", "cancel_requested", "created_at", "updated_at")

# The columns added after the table was first deployed. A deployment upgrades in place - the
# database file outlives any one version of this code - so each one is added to the table it
# finds rather than assumed into existence. `source_lang` is empty until the job has resolved
# its source subtitle, which is the only moment it can be known (GLOSSARY: Source language).
_ADDED_COLUMNS = (
    ("source_lang", "TEXT"),
    ("origin", f"TEXT NOT NULL DEFAULT '{ORIGIN_LIBRARY}'"),
    ("cancel_requested", "INTEGER NOT NULL DEFAULT 0"),
)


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
    job["cancel_requested"] = bool(job["cancel_requested"])
    job["params"] = json.loads(job["params"] or "{}")
    return job


# The Seerr issue a job answers, kept in its params so a rerun answers the same issue (ADR 0011).
_SEERR_ISSUE_SQL = "json_extract(params, '$.seerr_issue')"


def init(db_file) -> list[int]:
    """Make the table ready. Returns the Seerr issues whose running job this restart failed."""
    now = time.time()
    with _connect(db_file) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS jobs (
            id INTEGER PRIMARY KEY, op TEXT NOT NULL, server TEXT, item_id TEXT,
            title TEXT, video_path TEXT NOT NULL, target_lang TEXT NOT NULL,
            backend TEXT, model TEXT, overwrite INTEGER NOT NULL DEFAULT 0,
            params TEXT, status TEXT NOT NULL, progress REAL NOT NULL DEFAULT 0,
            message TEXT, created_at REAL NOT NULL, updated_at REAL NOT NULL)""")
        # The columns added after the first deployment, added to whatever table is there. The
        # CREATE above is left at the original shape on purpose: one migration path, taken by a
        # database made a minute ago and by the one in production alike, so the path the
        # deployment takes is the path every test takes.
        present = {row["name"] for row in conn.execute("PRAGMA table_info(jobs)")}
        for name, declaration in _ADDED_COLUMNS:
            if name not in present:
                conn.execute(f"ALTER TABLE jobs ADD COLUMN {name} {declaration}")
        interrupted = [row[0] for row in conn.execute(
            f"SELECT DISTINCT {_SEERR_ISSUE_SQL} FROM jobs"
            f" WHERE status = 'running' AND {_SEERR_ISSUE_SQL} IS NOT NULL")]
        conn.execute("""UPDATE jobs SET status = 'failed', message = 'Interrupted by a restart',
                        updated_at = ? WHERE status = 'running'""", (now,))
        # Shift timing is no longer a job this service can run, so a shift job still
        # queued from an earlier version ends here, next to the rule for a job that
        # was running. Finished shift rows stay as they are.
        conn.execute("""UPDATE jobs SET status = 'failed', message = 'Shift timing was removed',
                        updated_at = ? WHERE status = 'queued' AND op = 'shift'""", (now,))
    return interrupted


def add(db_file, *, op, video_path, target_lang, title="", server=None, item_id=None,
        backend=None, model=None, overwrite=False, params=None,
        origin=ORIGIN_LIBRARY) -> tuple[dict, bool]:
    """Queue a job. Returns (job, created); an identical job that is already
    queued or running is returned instead of a duplicate.

    `origin` says who asked (ORIGINS). It is deliberately no part of what makes two jobs
    identical: the library page and Bazarr's hook asking for the same title in the same language
    at the same time want one translation between them, not two runs writing the same file."""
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
            "INSERT INTO jobs (op, server, item_id, title, video_path, target_lang, origin, backend,"
            " model, overwrite, params, status, progress, message, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'queued', 0, '', ?, ?)",
            (op, server, item_id, title, video_path, target_lang, origin, backend, model,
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
    """Active jobs first (oldest first), then the latest finished ones.

    Every queued job carries its `queue_position`, 1 for the one that runs next: the runner takes
    the oldest queued job, so the position is the row's place in this same order and the view does
    not have to count rows to say "3rd of 7". It is what the queue intends, not a promise - a job
    whose backend is waiting out Gemini's daily limit is passed over, and the job behind it runs
    first (`claim_next`). A running or finished job has no position."""
    with _connect(db_file) as conn:
        active = conn.execute(f"SELECT * FROM jobs WHERE {_ACTIVE_SQL} ORDER BY id").fetchall()
        done = conn.execute(f"SELECT * FROM jobs WHERE NOT {_ACTIVE_SQL} ORDER BY id DESC LIMIT ?",
                            (limit,)).fetchall()
    rows = [_row(r) for r in active] + [_row(r) for r in done]
    waiting = 0
    for job in rows:
        if job["status"] == "queued":
            waiting += 1
            job["queue_position"] = waiting
        else:
            job["queue_position"] = None
    return rows


def remove(db_file, job_id) -> bool:
    """Drop a queued job outright. Returns whether there was one to drop.

    Only a queued job: a running job is stopped instead (`request_cancel`), because deleting its
    row would leave the runner working on a job nothing can report, and a finished job is a record
    of what happened, cleared with the rest by `clear_finished`."""
    with _connect(db_file) as conn:
        cursor = conn.execute("DELETE FROM jobs WHERE id = ? AND status = 'queued'", (job_id,))
        return cursor.rowcount > 0


def request_cancel(db_file, job_id, note="Stopping after the chunks already sent") -> bool:
    """Ask a running job to stop. Returns whether there was a running job to ask.

    The flag is the whole mechanism: nothing is killed. The runner reads it between chunks and
    gives up before it writes anything, so a cancelled translate job leaves no subtitle behind
    (ADR 0008). The note goes on the row so the view can say the stop was heard, since the job
    keeps running until the requests already in flight come back."""
    with _connect(db_file) as conn:
        cursor = conn.execute(
            "UPDATE jobs SET cancel_requested = 1, message = ?, updated_at = ?"
            " WHERE id = ? AND status = 'running'", (note, time.time(), job_id))
        return cursor.rowcount > 0


def cancel_requested(db_file, job_id) -> bool:
    """Whether this job has been asked to stop.

    Read from the database and not from a flag in memory, because the operator asks on one
    request and the runner reads it inside another task; the row is the one place both see. It is
    read once per chunk at most, against a WAL database the runner already writes progress to."""
    with _connect(db_file) as conn:
        row = conn.execute("SELECT cancel_requested FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return bool(row and row["cancel_requested"])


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
    active, translated = set(), set()
    for r in rows:
        pair = (r["video_path"], r["target_lang"])
        if r["op"] in _BADGE_OPS and r["status"] in ACTIVE:
            active.add(pair)
        elif r["op"] in _SIDECAR_WRITING_OPS and r["status"] in _TRANSLATED_STATUSES:
            translated.add(pair)
    return BadgeTargets(active, translated)


def for_seerr_issue(db_file, issue_id) -> list[dict]:
    """Every job that answers this Seerr issue, oldest first."""
    with _connect(db_file) as conn:
        return [_row(r) for r in conn.execute(
            f"SELECT * FROM jobs WHERE {_SEERR_ISSUE_SQL} = ? ORDER BY id", (issue_id,))]


def clear_finished(db_file):
    """Drop the finished jobs, except those of a Seerr issue that still has a job to run: the
    reply is worked out from all of them, and one that lost a failed episode would say all is well."""
    with _connect(db_file) as conn:
        conn.execute(f"DELETE FROM jobs WHERE NOT {_ACTIVE_SQL} AND ({_SEERR_ISSUE_SQL} IS NULL"
                     f" OR {_SEERR_ISSUE_SQL} NOT IN (SELECT {_SEERR_ISSUE_SQL} FROM jobs"
                     f" WHERE {_ACTIVE_SQL} AND {_SEERR_ISSUE_SQL} IS NOT NULL))")
