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
