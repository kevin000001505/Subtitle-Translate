"""The sidecar a finished job wrote, before the media server has listed it.

Seam (#83): `GET /library/{server}` through the `library` fixture's TestClient against the Jellyfin
HTTP fake, read through `subtitles_of` and `awaiting_scan_of`, with the job queue driven as
tests/test_badge_ops.py drives it. A test names the entries a panel holds and the mark they carry,
never a function's return value.

The panel's evidence is the job queue's own record - the same `translated` set a badge answers
`done` from (jobs.badge_targets) - so a badge and a panel cannot disagree about a title whose file
the server has not rescanned. No test writes a file under the fixture's media folder: the queue's
record and the server's listing are the whole evidence, as they are for a badge.

What the panel draws - the row that says a file is waiting for the scan, and an open panel that
redraws when a job for its title finishes - has no automated seam in this repo and is covered by
QA, as #83's Seams say.
"""
import jobs
import main

from conftest import ARRIVAL, awaiting_scan_of, subtitles_of
from test_library import statuses
from test_subtitle_panel import backend_path, server_lists


def finished_job(lib, op, *, lang="zh-TW", status="done", item_id="m1", video=None, title="Arrival"):
    """A job the queue holds as finished, added the way tests/test_badge_ops.py adds one.

    status is what the queue answers for it: `done` for a job that wrote its sidecar, `skipped`
    when it found one already there, `failed` when it wrote nothing. Nothing runs: the panel reads
    the queue's record, not a job's output, exactly as a badge does."""
    video = str(video or lib.movie / "Arrival.mkv")
    job, _ = jobs.add(main.DB_FILE, op=op, video_path=video, target_lang=lang, title=title,
                      server="jellyfin", item_id=item_id)
    jobs.update(main.DB_FILE, job["id"], status=status)
    return job


def page(lib, lang="zh-TW") -> dict:
    """One library page's answer, with the job queue as it is now."""
    return lib.client.get(f"/library/jellyfin?lang={lang}").json()


def entry_of(body, name="Arrival") -> dict:
    """One card's entry out of a library page's answer."""
    return next(t for t in body["titles"] if t["name"] == name)


def panel(lib, name="Arrival", lang="zh-TW") -> list:
    """One movie card's subtitle list, as its panel lists it: (filename, path, naming, status,
    languages)."""
    return subtitles_of(entry_of(page(lib, lang), name))


def awaiting(lib, name="Arrival", lang="zh-TW") -> list:
    """The filenames of that card's entries marked as awaiting the media server's scan."""
    return awaiting_scan_of(entry_of(page(lib, lang), name))


def test_a_finished_translate_jobs_sidecar_awaits_the_scan(library):
    """Criterion 1 and 6: the queue says a translate job finished for Arrival, and Jellyfin has
    listed no `Arrival.zh-TW.srt`. The panel still names the file the job wrote - its naming, its
    one language, `matched` - and marks it as awaiting the scan, in path order beside the sidecar
    the server did list. The badge answers done on the same record, so the card and its panel say
    the same thing about the same file."""
    finished_job(library, "translate")

    assert panel(library) == [
        ("Arrival.en.srt", backend_path(library, f"{ARRIVAL}.en.srt"), ".en.srt", "matched", ["en"]),
        ("Arrival.zh-TW.srt", backend_path(library, f"{ARRIVAL}.zh-TW.srt"), ".zh-TW.srt", "matched",
         ["zh-TW"]),
    ]
    assert awaiting(library) == ["Arrival.zh-TW.srt"]
    assert statuses(library)["Arrival"][0] == "done"


def test_a_finished_convert_jobs_sidecar_awaits_the_scan(library):
    """Criterion 2: a convert job wrote the same file a translate job writes, out of a Chinese
    sidecar already beside the video, and the queue's record says the same thing about it. The
    panel marks `Arrival.zh-TW.srt` as awaiting the scan exactly as it marks the one a translate
    job wrote, because both jobs produced this title's sidecar and neither has been rescanned."""
    server_lists(library, f"{ARRIVAL}.cht.srt")
    finished_job(library, "convert")

    assert panel(library) == [
        ("Arrival.cht.srt", backend_path(library, f"{ARRIVAL}.cht.srt"), ".cht.srt", "matched",
         ["zh-TW"]),
        ("Arrival.en.srt", backend_path(library, f"{ARRIVAL}.en.srt"), ".en.srt", "matched", ["en"]),
        ("Arrival.zh-TW.srt", backend_path(library, f"{ARRIVAL}.zh-TW.srt"), ".zh-TW.srt", "matched",
         ["zh-TW"]),
    ]
    assert awaiting(library) == ["Arrival.zh-TW.srt"]


def test_a_sidecar_the_server_has_listed_carries_no_awaiting_mark(library):
    """Criterion 3: Jellyfin has scanned `Arrival.zh-TW.srt` and reports it in the item's streams,
    and the queue still holds the finished job that wrote it. The panel names the file once, as an
    ordinary sidecar with no mark, because there is nothing left to await: the server's own listing
    says it is there. The badge answers done from the listing, not from the job."""
    server_lists(library, f"{ARRIVAL}.zh-TW.srt")
    finished_job(library, "translate")

    assert panel(library) == [
        ("Arrival.en.srt", backend_path(library, f"{ARRIVAL}.en.srt"), ".en.srt", "matched", ["en"]),
        ("Arrival.zh-TW.srt", backend_path(library, f"{ARRIVAL}.zh-TW.srt"), ".zh-TW.srt", "matched",
         ["zh-TW"]),
    ]
    assert awaiting(library) == []


def test_clearing_finished_jobs_drops_the_awaiting_entry(library):
    """Criterion 4: the operator clears the finished jobs (DELETE /jobs/finished), and the queue
    holds no record of a job that wrote this title's sidecar. The entry goes with that record, and
    the badge goes with it: the panel and the card both fall back to the server's own listing, and
    Jellyfin has listed no `Arrival.zh-TW.srt`. The file reappears in the panel when the server
    lists it, and not before."""
    finished_job(library, "translate")

    library.client.delete("/jobs/finished")

    assert panel(library) == [
        ("Arrival.en.srt", backend_path(library, f"{ARRIVAL}.en.srt"), ".en.srt", "matched", ["en"]),
    ]
    assert awaiting(library) == []
    assert statuses(library)["Arrival"][0] == "missing"


def test_a_job_that_wrote_nothing_names_no_file(library):
    """Criterion 5: a translate job that failed saved no sidecar, and a convert job that failed
    wrote nothing either - a job that merely left the active set is no evidence of a file. The
    panel names only the sidecar the server listed, carries no mark, and the badge stays missing,
    so a queue full of failures never leaves a title looking translated."""
    finished_job(library, "translate", status="failed")
    finished_job(library, "convert", status="failed")

    assert panel(library) == [
        ("Arrival.en.srt", backend_path(library, f"{ARRIVAL}.en.srt"), ".en.srt", "matched", ["en"]),
    ]
    assert awaiting(library) == []
    assert statuses(library)["Arrival"][0] == "missing"


def test_a_finished_sync_job_names_no_file(library):
    """Criterion 5: a sync job rewrites the sidecar that was already there, so it produced no file
    for the panel to name - the same rule that keeps such a job's badge from answering done. The
    queue holds the finished job, and the panel still lists only what the server listed."""
    finished_job(library, "sync")

    assert panel(library) == [
        ("Arrival.en.srt", backend_path(library, f"{ARRIVAL}.en.srt"), ".en.srt", "matched", ["en"]),
    ]
    assert awaiting(library) == []
    assert statuses(library)["Arrival"][0] == "missing"


def test_a_job_that_has_not_finished_names_no_file_yet(library):
    """The panel names a file a job wrote, not a file a job means to write: this job is running,
    so nothing sits waiting for the scan. The badge answers running, as it always has, and the
    panel holds only the sidecar the server listed."""
    job, _ = jobs.add(main.DB_FILE, op="translate", video_path=str(library.movie / "Arrival.mkv"),
                      target_lang="zh-TW", title="Arrival", server="jellyfin", item_id="m1")
    jobs.update(main.DB_FILE, job["id"], status="running")

    assert panel(library) == [
        ("Arrival.en.srt", backend_path(library, f"{ARRIVAL}.en.srt"), ".en.srt", "matched", ["en"]),
    ]
    assert awaiting(library) == []
    assert statuses(library)["Arrival"][0] == "running"


def test_the_awaiting_entry_names_the_language_the_job_ran_for(library):
    """Criterion 6: this job ran for `ja`, so the file it wrote is `Arrival.ja.srt`, and only the
    page that asked for `ja` names it - matched for ja, and marked as awaiting the scan. The
    `zh-TW` page lists no such file, because no job wrote one: an entry is a fact about the job's
    language, while the rest of the list is a fact about the folder."""
    finished_job(library, "translate", lang="ja")

    assert panel(library) == [
        ("Arrival.en.srt", backend_path(library, f"{ARRIVAL}.en.srt"), ".en.srt", "matched", ["en"]),
    ]
    assert awaiting(library) == []
    assert panel(library, lang="ja") == [
        ("Arrival.en.srt", backend_path(library, f"{ARRIVAL}.en.srt"), ".en.srt", "matched", ["en"]),
        ("Arrival.ja.srt", backend_path(library, f"{ARRIVAL}.ja.srt"), ".ja.srt", "matched", ["ja"]),
    ]
    assert awaiting(library, lang="ja") == ["Arrival.ja.srt"]
