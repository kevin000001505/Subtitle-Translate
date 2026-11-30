"""Which operations a badge reads out of the job queue, and the mode the job
queue's database is opened in.

GLOSSARY: Badge, Job queue. ADR: docs/adr/0001-sqlite-over-postgres-and-celery.md.
"""
import sqlite3

import jobs
import main

from conftest import (ARRIVAL, SEVERANCE_SEASONS, badges_of,
                      jellyfin_lists_a_sidecar_for_the_movie_and_one_episode,
                      jellyfin_subtitle_stream, seasons_of, titles_with_streams)


def statuses(lib, lang="zh-TW") -> dict:
    """The library page's cards for this language: name, badge, count."""
    return badges_of(lib.client.get(f"/library/jellyfin?lang={lang}"))


def show_page(lib, show_id="s1", lang="zh-TW") -> list:
    """One show page's seasons for this language: season number, then its episodes."""
    return seasons_of(lib.client.get(f"/library/jellyfin/shows/{show_id}?lang={lang}").json())


def add_job(lib, op, video_path, item_id, title, lang="zh-TW", status=None):
    """A job in the queue for one title, queued or - with status - running."""
    job, _ = jobs.add(main.DB_FILE, op=op, video_path=str(video_path), target_lang=lang,
                      title=title, server="jellyfin", item_id=item_id)
    if status:
        jobs.update(main.DB_FILE, job["id"], status=status)
    return job


def test_a_job_for_another_op_leaves_the_library_badges_alone(library):
    """A badge reads the job queue for real subtitle work only. A queued or running
    job for any other operation - a benchmark run, say - says nothing about a title's
    subtitles, so every card answers what it would answer with no job at all: Arrival
    done from the sidecar Jellyfin lists, Severance missing."""
    titles_with_streams(library.http, "m1", jellyfin_subtitle_stream(f"{ARRIVAL}.zh-TW.srt", lang="zho"))
    add_job(library, "benchmark", library.movie / "Arrival.mkv", "m1", "Arrival")
    add_job(library, "benchmark", library.show / "S01E01.mkv", "e1", "Severance S01E01", status="running")

    cards = statuses(library)

    assert cards["Arrival"][0] == "done"
    assert cards["Severance"] == ("missing", 0, 2)


def test_a_queued_sync_job_still_shows_running(library):
    """Sync is real subtitle work: it rewrites the sidecar a badge answers for, so a
    queued sync job keeps answering running, the same as a translate job does. The
    benchmark run queued for the same title and language changes nothing."""
    titles_with_streams(library.http, "m1", jellyfin_subtitle_stream(f"{ARRIVAL}.zh-TW.srt", lang="zho"))
    add_job(library, "sync", library.movie / "Arrival.mkv", "m1", "Arrival")
    add_job(library, "benchmark", library.movie / "Arrival.mkv", "m1", "Arrival")

    assert statuses(library)["Arrival"][0] == "running"


def test_a_job_for_another_op_leaves_a_show_pages_badges_alone(library):
    """The show page answers its episode badges from the same read, so a benchmark
    run on two episodes - one queued, one running - leaves every episode exactly as
    the server's listing has it: S01E01 done from its sidecar, S01E02 missing, and
    the season 2 episode unavailable for want of a file."""
    jellyfin_lists_a_sidecar_for_the_movie_and_one_episode(library.http)
    add_job(library, "benchmark", library.show / "S01E01.mkv", "e1", "Severance S01E01", status="running")
    add_job(library, "benchmark", library.show / "S01E02.mkv", "e2", "Severance S01E02")

    assert show_page(library) == SEVERANCE_SEASONS


def test_the_job_queues_database_is_in_wal_mode(library):
    """ADR 0001: one SQLite database, with a page reading it while the job runner
    writes to it. WAL is what keeps a reader out of the writer's way, and the journal
    mode lives in the database file, so any connection to it reports the mode the
    queue opened it in."""
    library.client.get("/jobs")                      # the queue has been read and opened

    conn = sqlite3.connect(main.DB_FILE)
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_the_queue_survives_a_restart_in_wal_mode(library):
    """The queue is still what it was before WAL: a restart leaves the jobs it holds
    where they were, and the one that was running when the backend stopped is failed
    with the reason, never left running for a runner that is gone."""
    running = add_job(library, "translate", library.movie / "Arrival.mkv", "m1", "Arrival")
    add_job(library, "translate", library.show / "S01E01.mkv", "e1", "Severance S01E01")
    jobs.update(main.DB_FILE, running["id"], status="running")

    main.init_db()                                   # the backend starts again

    listed = library.client.get("/jobs").json()["jobs"]
    assert {j["title"]: (j["status"], j["message"]) for j in listed} == {
        "Arrival": ("failed", "Interrupted by a restart"),
        "Severance S01E01": ("queued", "")}
