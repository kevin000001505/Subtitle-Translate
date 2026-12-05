"""What a running translate job shows while it extracts the English subtitle from the video.

Seam (#47): the job worker plus the job record. Every test queues a job through the library
fixture, runs the worker, and reads the updates the job queue wrote. No test looks at how ffmpeg
is called."""

from conftest import (EXTRACTION_PHASE_MESSAGE, a_video_with_no_en_srt, job_updates, job_view,
                     phase_updates)
from test_library import queue, run_all


def first_with(seen, key: str):
    """The position of the first update that wrote this field, or None when none did."""
    return next((i for i, fields in enumerate(seen) if key in fields), None)


def test_extraction_says_it_is_extracting_and_how_far_it_has_got(library, make_mkv, monkeypatch):
    a_video_with_no_en_srt(library, make_mkv)

    seen = job_updates(monkeypatch)
    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    reported = [fields["message"] for fields in phase_updates(seen, EXTRACTION_PHASE_MESSAGE)]
    assert reported[0] == EXTRACTION_PHASE_MESSAGE
    assert reported[-1] == f"{EXTRACTION_PHASE_MESSAGE} (100%)"


def test_extraction_never_reports_the_progress_field(library, make_mkv, monkeypatch):
    """The job's progress keeps meaning translation only: while ffmpeg reads the video the job
    says what it is doing, but writes no progress."""
    a_video_with_no_en_srt(library, make_mkv)

    seen = job_updates(monkeypatch)
    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    extracting = phase_updates(seen, EXTRACTION_PHASE_MESSAGE)
    assert extracting, "the job wrote no extraction message"
    assert all("progress" not in fields for fields in extracting)
    assert first_with(seen, "progress") is not None, "translation stopped reporting progress"


def test_the_extraction_message_is_cleared_before_translation(library, make_mkv, monkeypatch):
    """From the first translated chunk on, the job shows translation progress and nothing else."""
    a_video_with_no_en_srt(library, make_mkv)

    seen = job_updates(monkeypatch)
    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    cleared = next((i for i, fields in enumerate(seen) if fields.get("message") == ""), None)
    progress = first_with(seen, "progress")
    assert cleared is not None and progress is not None
    assert cleared < progress, "the job still showed the extraction phase while it translated"
    assert job_view(library) == ("done", "Wrote Arrival.(AI).zh-TW.srt (English: extracted from the video)")


def test_a_job_that_does_not_extract_says_nothing_about_extracting(library, monkeypatch):
    """The video already has its .en.srt: no ffmpeg runs, so no phase message shows."""
    seen = job_updates(monkeypatch)
    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert phase_updates(seen, EXTRACTION_PHASE_MESSAGE) == []
