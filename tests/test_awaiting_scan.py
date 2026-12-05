"""The sidecar a finished job wrote, before the media server has listed it.

Seam (#83): `GET /library/{server}` through the `library` fixture's TestClient against the Jellyfin
HTTP fake, read through `panel` and `awaiting_scan_of`, with the job queue driven as
tests/test_badge_ops.py drives it. A test names the entries a panel holds and the mark they carry,
never a function's return value.

The panel's evidence is the job queue's own record - the same `translated` set a badge answers
`done` from (jobs.badge_targets) - so a badge and a panel cannot disagree about a title whose file
the server has not rescanned. No test writes a file under the fixture's media folder: the queue's
record and the server's listing are the whole evidence, as they are for a badge.

A movie's panel is the panel that lists subtitles (#80), so every test here reads a movie card. A
show page lists each episode's own subtitle entries (#84) and none of them carries this mark yet:
the ticket that drew the mark scoped it to a movie's panel, and marking an episode row is its
follow-up. Every Arrival panel here also lists the embedded track the shared fixture gives that
item (conftest.py: ARRIVAL_EMBEDDED_TRACK), which the mark never touches.

What the panel draws - the row that carries the awaiting scan mark, and an open panel that redraws
when a job for its title finishes - has no automated seam in this repo and is covered by QA, as
#83's Seams say.
"""
import os

from conftest import (ARRIVAL, ARRIVAL_EMBEDDED_TRACK, awaiting_scan_of, backend_path, library_card)
from test_badge_ops import add_job
from test_library import statuses
from test_subtitle_panel import panel, server_lists


def finished_job(lib, op, *, lang="zh-TW", status="done", item_id="m1", video=None, title="Arrival"):
    """A job the queue holds as finished, added the way tests/test_badge_ops.py adds one.

    status is what the queue answers for it: `done` for a job that wrote its sidecar, `skipped`
    when it found one already there, `failed` when it wrote nothing. Nothing runs: the panel reads
    the queue's record, not a job's output, exactly as a badge does."""
    return add_job(lib, op, video or lib.movie / "Arrival.mkv", item_id, title, lang=lang,
                   status=status)


def awaiting(lib, name="Arrival", lang="zh-TW") -> list:
    """The names of that card's entries that carry an awaiting scan mark."""
    return awaiting_scan_of(library_card(lib, name, lang))


def test_a_finished_translate_jobs_sidecar_awaits_the_scan(library):
    """Criterion 1 and 6: the queue says a translate job finished for Arrival, and Jellyfin has
    listed no `Arrival.(AI).zh-TW.srt`. The panel still names the file the job wrote - its naming, its
    one language, `matched` - and marks it as awaiting the scan, in path order beside the sidecar
    the server did list. The badge answers done on the same record, so the card and its panel say
    the same thing about the same file."""
    finished_job(library, "translate")

    assert panel(library) == [
        ("sidecar", "Arrival.(AI).zh-TW.srt", backend_path(library, f"{ARRIVAL}.(AI).zh-TW.srt"),
         ".(AI).zh-TW.srt", "matched", ["zh-TW"]),
        ("sidecar", "Arrival.en.srt", backend_path(library, f"{ARRIVAL}.en.srt"), ".en.srt",
         "matched", ["en"]),
        ARRIVAL_EMBEDDED_TRACK,
    ]
    assert awaiting(library) == ["Arrival.(AI).zh-TW.srt"]
    assert statuses(library)["Arrival"][0] == "done"


def test_a_finished_convert_jobs_sidecar_awaits_the_scan(library):
    """Criterion 2: a convert job wrote the plain `Arrival.zh-TW.srt` out of a Chinese sidecar
    already beside the video - not the `(AI)` file a translate job writes - and the queue's record
    says so. The panel marks that file as awaiting the scan exactly as it marks the one a translate
    job wrote, because both jobs produced this title's sidecar and neither has been rescanned."""
    server_lists(library, f"{ARRIVAL}.cht.srt")
    finished_job(library, "convert")

    assert panel(library) == [
        ("sidecar", "Arrival.cht.srt", backend_path(library, f"{ARRIVAL}.cht.srt"), ".cht.srt",
         "matched", ["zh-TW"]),
        ("sidecar", "Arrival.en.srt", backend_path(library, f"{ARRIVAL}.en.srt"), ".en.srt",
         "matched", ["en"]),
        ("sidecar", "Arrival.zh-TW.srt", backend_path(library, f"{ARRIVAL}.zh-TW.srt"), ".zh-TW.srt",
         "matched", ["zh-TW"]),
        ARRIVAL_EMBEDDED_TRACK,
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
        ("sidecar", "Arrival.en.srt", backend_path(library, f"{ARRIVAL}.en.srt"), ".en.srt",
         "matched", ["en"]),
        ("sidecar", "Arrival.zh-TW.srt", backend_path(library, f"{ARRIVAL}.zh-TW.srt"), ".zh-TW.srt",
         "matched", ["zh-TW"]),
        ARRIVAL_EMBEDDED_TRACK,
    ]
    assert awaiting(library) == []


def test_a_sidecar_the_server_listed_somewhere_else_is_not_the_file_the_job_wrote(library):
    """Criterion 3 read against the badge's own rule: Jellyfin listed `Subs/Arrival.zh-TW.srt`,
    which is not the `<video>.(AI).zh-TW.srt` a translate job writes. The badge answers done from the queue for
    that one file and nothing else, so the panel holds the same two facts: the file under `Subs/`
    is listed with no naming of the video, and the file the job wrote carries the mark. Two rows
    of one name, because they are two files, and the row's title says which is which."""
    server_lists(library, f"{os.path.dirname(ARRIVAL)}/Subs/Arrival.zh-TW.srt")
    finished_job(library, "translate")

    assert panel(library) == [
        ("sidecar", "Arrival.(AI).zh-TW.srt", backend_path(library, f"{ARRIVAL}.(AI).zh-TW.srt"),
         ".(AI).zh-TW.srt", "matched", ["zh-TW"]),
        ("sidecar", "Arrival.en.srt", backend_path(library, f"{ARRIVAL}.en.srt"), ".en.srt",
         "matched", ["en"]),
        ("sidecar", "Arrival.zh-TW.srt",
         backend_path(library, f"{os.path.dirname(ARRIVAL)}/Subs/Arrival.zh-TW.srt"),
         None, "unrecognised", []),
        ARRIVAL_EMBEDDED_TRACK,
    ]
    assert awaiting(library) == ["Arrival.(AI).zh-TW.srt"]
    assert statuses(library)["Arrival"][0] == "done"


def test_clearing_finished_jobs_drops_the_awaiting_entry(library):
    """Criterion 4: the operator clears the finished jobs (DELETE /jobs/finished), and the queue
    holds no record of a job that wrote this title's sidecar. The entry goes with that record, and
    the badge goes with it: the panel and the card both fall back to the server's own listing, and
    Jellyfin has listed no `Arrival.zh-TW.srt`. The file reappears in the panel when the server
    lists it, and not before."""
    finished_job(library, "translate")

    library.client.delete("/jobs/finished")

    assert panel(library) == [
        ("sidecar", "Arrival.en.srt", backend_path(library, f"{ARRIVAL}.en.srt"), ".en.srt",
         "matched", ["en"]),
        ARRIVAL_EMBEDDED_TRACK,
    ]
    assert awaiting(library) == []
    assert statuses(library)["Arrival"][0] == "missing"


def test_a_job_that_wrote_nothing_names_no_file(library):
    """Criterion 5: a translate job that failed saved no sidecar, and a convert job that failed
    wrote nothing either - a job that merely left the active set is no evidence of a file. The
    panel lists only what the server listed, carries no mark, and the badge stays missing, so a
    queue full of failures never leaves a title looking translated."""
    finished_job(library, "translate", status="failed")
    finished_job(library, "convert", status="failed")

    assert panel(library) == [
        ("sidecar", "Arrival.en.srt", backend_path(library, f"{ARRIVAL}.en.srt"), ".en.srt",
         "matched", ["en"]),
        ARRIVAL_EMBEDDED_TRACK,
    ]
    assert awaiting(library) == []
    assert statuses(library)["Arrival"][0] == "missing"


def test_a_job_that_found_the_sidecar_already_there_still_marks_it(library):
    """Criterion 5's other side: a translate job that `skipped` wrote nothing, because the sidecar
    was already there. The queue still holds it as the record a badge answers `done` from
    (jobs._TRANSLATED_STATUSES), and the panel reads that same record, so it names the file and
    carries the mark for the same reason the badge answers done: the media server has not listed
    the file, whatever put it there."""
    finished_job(library, "translate", status="skipped")

    assert awaiting(library) == ["Arrival.(AI).zh-TW.srt"]
    assert panel(library) == [
        ("sidecar", "Arrival.(AI).zh-TW.srt", backend_path(library, f"{ARRIVAL}.(AI).zh-TW.srt"),
         ".(AI).zh-TW.srt", "matched", ["zh-TW"]),
        ("sidecar", "Arrival.en.srt", backend_path(library, f"{ARRIVAL}.en.srt"), ".en.srt",
         "matched", ["en"]),
        ARRIVAL_EMBEDDED_TRACK,
    ]
    assert statuses(library)["Arrival"][0] == "done"


def test_a_finished_sync_job_names_no_file(library):
    """Criterion 5: a sync job rewrites the sidecar that was already there, so it produced no file
    for the panel to name - the same rule that keeps such a job's badge from answering done. The
    queue holds the finished job, and the panel still lists only what the server listed."""
    finished_job(library, "sync")

    assert panel(library) == [
        ("sidecar", "Arrival.en.srt", backend_path(library, f"{ARRIVAL}.en.srt"), ".en.srt",
         "matched", ["en"]),
        ARRIVAL_EMBEDDED_TRACK,
    ]
    assert awaiting(library) == []
    assert statuses(library)["Arrival"][0] == "missing"


def test_a_job_that_has_not_finished_names_no_file_yet(library):
    """The panel names a file a job wrote, not a file a job means to write: this job is running,
    so nothing sits waiting for the scan. The badge answers running, as it always has, and the
    panel lists only what the server listed."""
    add_job(library, "translate", library.movie / "Arrival.mkv", "m1", "Arrival", status="running")

    assert panel(library) == [
        ("sidecar", "Arrival.en.srt", backend_path(library, f"{ARRIVAL}.en.srt"), ".en.srt",
         "matched", ["en"]),
        ARRIVAL_EMBEDDED_TRACK,
    ]
    assert awaiting(library) == []
    assert statuses(library)["Arrival"][0] == "running"


def test_a_job_queued_again_keeps_the_mark_of_the_one_that_finished(library):
    """A badge answers `running` for this title and language, and the panel still names the file the
    finished job wrote. Both are true at once, and each is read the way the badge reads it: a queued
    job outranks a finished one in the badge rule, and the finished job's record is still the
    evidence that a file sits there unlisted. Nothing asks a re-queued job to deny what the finished
    one wrote, and the two marks say different things: the badge about the work, the row about the
    file."""
    finished_job(library, "translate")
    add_job(library, "translate", library.movie / "Arrival.mkv", "m1", "Arrival")   # queued again

    assert statuses(library)["Arrival"][0] == "running"
    assert awaiting(library) == ["Arrival.(AI).zh-TW.srt"]


def test_the_awaiting_entry_names_the_language_the_job_ran_for(library):
    """Criterion 6: this job ran for `ja`, so the file it wrote is `Arrival.(AI).ja.srt`, and only the
    page that asked for `ja` names it - matched for ja, and marked as awaiting the scan. The
    `zh-TW` page lists no such file, because no job wrote one: an entry is a fact about the job's
    language, while the rest of the list is a fact about the folder."""
    finished_job(library, "translate", lang="ja")

    assert panel(library) == [
        ("sidecar", "Arrival.en.srt", backend_path(library, f"{ARRIVAL}.en.srt"), ".en.srt",
         "matched", ["en"]),
        ARRIVAL_EMBEDDED_TRACK,
    ]
    assert awaiting(library) == []
    assert panel(library, lang="ja") == [
        ("sidecar", "Arrival.(AI).ja.srt", backend_path(library, f"{ARRIVAL}.(AI).ja.srt"),
         ".(AI).ja.srt", "matched", ["ja"]),
        ("sidecar", "Arrival.en.srt", backend_path(library, f"{ARRIVAL}.en.srt"), ".en.srt",
         "matched", ["en"]),
        ARRIVAL_EMBEDDED_TRACK,
    ]
    assert awaiting(library, lang="ja") == ["Arrival.(AI).ja.srt"]


def test_a_title_whose_video_no_path_map_reaches_lists_what_the_server_named_and_carries_no_mark(library):
    """`Elsewhere` is the title the path map cannot reach: the badge says `unmapped` and names the
    server path. Jellyfin still reported a subtitle file for it, and that file is one this service
    can open, so the panel lists it - with no naming, because there is no video name here to read a
    naming off. It carries no mark: a job writes a sidecar beside the video, and this backend has no
    path to that video, so no job of its own wrote this title's file."""
    server_lists(library, "/data/media/Elsewhere (2020)/Elsewhere.en.srt", item_id="m2")

    assert panel(library, name="Elsewhere") == [
        ("sidecar", "Elsewhere.en.srt",
         backend_path(library, "/data/media/Elsewhere (2020)/Elsewhere.en.srt"),
         None, "unrecognised", []),
    ]
    assert awaiting(library, name="Elsewhere") == []
    assert statuses(library)["Elsewhere"][0] == "unmapped"
