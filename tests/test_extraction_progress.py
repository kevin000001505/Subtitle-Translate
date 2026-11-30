"""What a running translate job shows while it extracts the English subtitle from the video.

Seam (#47): the job worker plus the job record. Every test queues a job through the library
fixture, runs the worker, and reads the updates the job queue wrote. No test looks at how ffmpeg
is called."""

import jobs
import main
from test_library import queue, run_all

EXTRACTING = "Extracting the English subtitle from the video"


def job_updates(monkeypatch) -> list:
    """Every update the job worker writes to the job record, in order, as the fields it wrote."""
    seen = []
    real_update = jobs.update
    monkeypatch.setattr(main.jobs, "update",
                        lambda db, jid, **fields: (seen.append(fields), real_update(db, jid, **fields)))
    return seen


def extraction_updates(seen) -> list:
    """The job-record updates that carry the extraction phase message, in order."""
    return [fields for fields in seen if (fields.get("message") or "").startswith(EXTRACTING)]


def first_with(seen, key: str):
    """The position of the first update that wrote this field, or None when none did."""
    return next((i for i, fields in enumerate(seen) if key in fields), None)


def finished_job(library) -> tuple:
    """The queue's one job, as a viewer sees it: (status, message)."""
    job = library.client.get("/jobs").json()["jobs"][0]
    return job["status"], job["message"]


def test_extraction_says_it_is_extracting_and_how_far_it_has_got(library, make_mkv, monkeypatch):
    (library.movie / "Arrival.en.srt").unlink()
    make_mkv(library.movie / "Arrival.mkv")

    seen = job_updates(monkeypatch)
    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    reported = [fields["message"] for fields in extraction_updates(seen)]
    assert reported[0] == EXTRACTING
    assert reported[-1] == f"{EXTRACTING} (100%)"


def test_extraction_never_reports_the_progress_field(library, make_mkv, monkeypatch):
    """The job's progress keeps meaning translation only: while ffmpeg reads the video the job
    says what it is doing, but writes no progress."""
    (library.movie / "Arrival.en.srt").unlink()
    make_mkv(library.movie / "Arrival.mkv")

    seen = job_updates(monkeypatch)
    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert extraction_updates(seen), "the job wrote no extraction message"
    assert all("progress" not in fields for fields in extraction_updates(seen))
    assert first_with(seen, "progress") is not None, "translation stopped reporting progress"


def test_the_extraction_message_is_cleared_before_translation(library, make_mkv, monkeypatch):
    """From the first translated chunk on, the job shows translation progress and nothing else."""
    (library.movie / "Arrival.en.srt").unlink()
    make_mkv(library.movie / "Arrival.mkv")

    seen = job_updates(monkeypatch)
    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    cleared = next((i for i, fields in enumerate(seen) if fields.get("message") == ""), None)
    progress = first_with(seen, "progress")
    assert cleared is not None and progress is not None
    assert cleared < progress, "the job still showed the extraction phase while it translated"
    assert finished_job(library) == ("done", "Wrote Arrival.zh-TW.srt (English: extracted from the video)")


def test_a_job_that_does_not_extract_says_nothing_about_extracting(library, monkeypatch):
    """The video already has its .en.srt: no ffmpeg runs, so no phase message shows."""
    seen = job_updates(monkeypatch)
    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert extraction_updates(seen) == []
