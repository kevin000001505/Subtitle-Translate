"""Where a translate job's English subtitle comes from, and what it leaves in the title's folder.

Seam (#47): the job worker plus the job record. Every test queues a job through the library
fixture, runs the worker, then reads back the job record and the folder's files. No test looks
at how ffmpeg is called."""

from test_library import queue, run_all


def job_view(lib) -> tuple:
    """The queue's one job, as a viewer sees it: (status, message)."""
    job = lib.client.get("/jobs").json()["jobs"][0]
    return job["status"], job["message"]


def folder_view(folder) -> list:
    """What the title's folder holds: its file names."""
    return sorted(p.name for p in folder.iterdir())


def test_a_job_extracts_the_english_from_the_video_when_there_is_no_en_srt(library, make_mkv):
    (library.movie / "Arrival.en.srt").unlink()
    make_mkv(library.movie / "Arrival.mkv")

    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert job_view(library) == ("done", "Wrote Arrival.zh-TW.srt (English: extracted from the video)")
    assert folder_view(library.movie) == ["Arrival.en.srt", "Arrival.mkv", "Arrival.zh-TW.srt"]


def test_a_job_with_an_existing_en_srt_says_it_used_it(library):
    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert job_view(library) == ("done", "Wrote Arrival.zh-TW.srt (English: existing .en.srt)")


def test_a_video_with_no_subtitle_track_fails_and_leaves_no_en_srt(library, make_mkv):
    (library.movie / "Arrival.en.srt").unlink()
    make_mkv(library.movie / "Arrival.mkv", subtitle=False)

    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert job_view(library) == ("failed", "No English subtitle (no .en.srt and none in the video)")
    assert folder_view(library.movie) == ["Arrival.mkv"]


def test_a_partial_left_by_a_killed_extraction_is_gone_after_the_next_job(library, make_mkv):
    (library.movie / "Arrival.en.srt").unlink()
    make_mkv(library.movie / "Arrival.mkv")
    # What an extraction killed mid-ffmpeg leaves: a partial, and no .en.srt.
    (library.movie / "Arrival.en.srt.partial").write_text("")

    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert job_view(library) == ("done", "Wrote Arrival.zh-TW.srt (English: extracted from the video)")
    assert folder_view(library.movie) == ["Arrival.en.srt", "Arrival.mkv", "Arrival.zh-TW.srt"]
