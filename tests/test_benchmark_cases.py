"""Registering a benchmark test case: the snapshot a run is scored against.

A candidate (test_benchmark_candidates.py) is only material. Registering it is the
explicit operator action that reads both subtitle files: it copies the reference
subtitle, hashes the copy, and measures coverage (GLOSSARY) so a reference from a
different release is caught here rather than after it has wasted a run.

The snapshot is the point. A later Bazarr re-download or a translate job can replace
the file on disk at any time, and a score measured against one text and compared
against another is worse than no score. So the case holds the reference it was
registered with for good, and the case list says when the file on disk has moved on.

Seam: the HTTP API, with real subtitle files in the temp media folder (issue #64).
"""
import asyncio
import os

import benchmark
from conftest import (ARRIVAL, SEVERANCE_S01E01, SEVERANCE_S01E02,
                      a_request_stuck_on_the_media_folder, asgi_client, episodes_with_streams,
                      jellyfin_subtitle_stream, media_folder_is_stuck, release_and_finish,
                      request_within, run_scenario, titles_with_streams)

# A source subtitle of four paragraphs: four cues, each more than
# PARAGRAPH_GAP_MS after the one before, so every cue is a paragraph of its own
# and coverage counts in quarters.
SOURCE_SRT = """1
00:00:01,000 --> 00:00:03,000
Why are you here?

2
00:00:10,000 --> 00:00:12,000
I came to listen.

3
00:00:20,000 --> 00:00:22,000
Then listen well.

4
00:00:30,000 --> 00:00:32,000
I always do.
"""

# The human translation of the same dialogue, timed as a separately authored
# subtitle really is: near the source cues, never exactly on them.
REFERENCE_SRT = """1
00:00:01,200 --> 00:00:03,400
你為什麼在這裡?

2
00:00:09,800 --> 00:00:12,200
我來聽。

3
00:00:20,100 --> 00:00:22,300
那就好好聽。

4
00:00:30,200 --> 00:00:31,900
我一向如此。
"""

# A reference that covers the first paragraph and nothing after it: what a
# subtitle from another release looks like, and what registration must refuse.
PARTIAL_REFERENCE_SRT = """1
00:00:01,200 --> 00:00:03,400
你為什麼在這裡?
"""


# What a Bazarr re-download leaves behind: the same name, a different subtitle.
# Two cues rather than four, so a case that answered from the file instead of from
# its own snapshot could not hide it.
REPLACED_REFERENCE_SRT = """1
00:00:01,000 --> 00:00:03,000
你來這裡做什麼?

2
00:00:10,000 --> 00:00:12,000
我是來聽的。
"""


def a_pair(lib, video, item_id, server_stem, *, source=SOURCE_SRT, reference=REFERENCE_SRT,
           spelling="zh-TW", episode=False):
    """Give this title a real source and reference subtitle on disk, and tell the
    Jellyfin fake it scanned the reference.

    Both halves are needed: discovery answers from the server's listings, and
    registration opens the files those listings named. The stream claims language
    `zho`, which no alias resolves to one Chinese, so a pair found here was found
    by its path - the only thing that says which subtitle a listed sidecar is."""
    video.with_suffix(".en.srt").write_text(source, encoding="utf-8")
    reference_path = video.with_suffix(f".{spelling}.srt")
    reference_path.write_text(reference, encoding="utf-8")
    stream = jellyfin_subtitle_stream(f"{server_stem}.{spelling}.srt", lang="zho")
    (episodes_with_streams if episode else titles_with_streams)(lib.http, item_id, stream)
    return reference_path


def an_arrival_pair(lib, **kwargs):
    """The movie pair every registration test starts from: Arrival, English to
    Traditional Chinese, both files really on disk under the test media folder."""
    return a_pair(lib, lib.movie / "Arrival.mkv", "m1", ARRIVAL, **kwargs)


def register(lib, kind="movie", item_id="m1", source_lang="en", target_lang="zh-TW"):
    """Register one candidate as the operator does, by what the candidate list
    named it: its server, kind and id, and the two languages of the pair."""
    response = lib.client.post("/benchmark/cases",
                               json={"server": "jellyfin", "kind": kind, "id": item_id,
                                     "source_lang": source_lang, "target_lang": target_lang})
    assert response.status_code == 200, response.text
    return response.json()


def cases(lib) -> list[dict]:
    response = lib.client.get("/benchmark/cases")
    assert response.status_code == 200, response.text
    return response.json()["cases"]


def check(lib) -> list[dict]:
    """Ask the service to read every case's reference again and say whether it still
    matches the snapshot - the explicit action a page load must never be."""
    response = lib.client.post("/benchmark/cases/check")
    assert response.status_code == 200, response.text
    return response.json()["cases"]


def only_case(lib) -> dict:
    """The one case this test set holds, failing with what it holds instead."""
    registered = cases(lib)
    assert len(registered) == 1, f"expected one case, got {[c.get('title') for c in registered]}"
    return registered[0]


def test_registering_a_candidate_creates_a_case_holding_the_reference_and_its_hash(library):
    """Criterion 1: a case is a pair plus a copy of the reference, taken now.

    Everything the case reports comes from the registration: the two languages it
    is registered for, the naming read on each side, the coverage measured, and the
    reference itself - four cues of it - with the hash that will later say whether
    the file on disk is still that text."""
    an_arrival_pair(library)

    body = register(library)
    assert [c["title"] for c in body["created"]] == ["Arrival"]
    assert (body["server"], body["source_lang"], body["target_lang"]) == ("jellyfin", "en", "zh-TW")
    assert (body["refused"], body["skipped"]) == ([], []), "a title nobody asked about was read"

    case = only_case(library)
    assert (case["server"], case["item_id"], case["title"]) == ("jellyfin", "m1", "Arrival")
    assert (case["source_lang"], case["target_lang"]) == ("en", "zh-TW")
    assert (case["source_naming"], case["target_naming"]) == (".en.srt", ".zh-TW.srt")
    assert case["coverage"] == 1.0
    assert case["reference"]["cues"] == 4, "the case holds no copy of the reference"
    assert case["reference"]["hash"], "the case holds no hash of the reference"


def test_changing_the_reference_on_disk_does_not_change_what_the_case_holds(library):
    """Criterion 2: the case holds the reference, not a path to it.

    Bazarr re-downloads subtitles on a schedule and a translate job writes over a
    target-language sidecar, so the file a case was registered from is replaced
    sooner or later. The case was measured against the text it copied, and it goes
    on holding exactly that: a run months from now scores against the same four
    cues, not against whatever is on disk by then."""
    reference_path = an_arrival_pair(library)
    register(library)
    registered = only_case(library)

    reference_path.write_text(REPLACED_REFERENCE_SRT, encoding="utf-8")

    assert only_case(library)["reference"] == registered["reference"]
    assert only_case(library)["reference"]["cues"] == 4


def test_the_case_list_reports_a_reference_that_no_longer_matches_its_snapshot(library):
    """Criterion 3: a case says whether the file it was registered from is still that text.

    Holding the snapshot keeps old scores valid; it does not tell the operator that
    two runs months apart were measured against different material. The hash does,
    once the file is read again - and reading it is an action, never a page load,
    so the operator asks for the check and the case list then keeps the answer."""
    reference_path = an_arrival_pair(library)
    register(library)
    assert only_case(library)["reference"]["status"] == "matched"

    reference_path.write_text(REPLACED_REFERENCE_SRT, encoding="utf-8")

    assert [c["reference"]["status"] for c in check(library)] == ["changed"]
    assert only_case(library)["reference"]["status"] == "changed"


def test_a_reference_that_is_gone_from_disk_is_reported_as_missing(library):
    """Criterion 3, for the other way a reference stops matching.

    A deleted file is not a changed one: the case still holds its snapshot and can
    still be run, but nothing on disk backs it any more and the operator should
    know which of the two happened."""
    reference_path = an_arrival_pair(library)
    register(library)

    reference_path.unlink()

    assert [c["reference"]["status"] for c in check(library)] == ["missing"]
    assert only_case(library)["reference"]["cues"] == 4, "the snapshot went with the file"


def test_a_pair_below_the_coverage_threshold_is_refused_with_the_coverage_found(library):
    """Criterion 4: a reference that does not cover the dialogue is caught here.

    `PARTIAL_REFERENCE_SRT` overlaps the first of the source's four paragraphs and
    nothing after it - what a subtitle from a different release looks like. Taken as
    a case it would score every model near zero, and that symptom is
    indistinguishable from every model being bad, so it is refused.

    The refusal carries the coverage found and the threshold it fell short of,
    because "refused" on its own tells the operator nothing about whether to go
    looking for a better subtitle."""
    an_arrival_pair(library, reference=PARTIAL_REFERENCE_SRT)

    body = register(library)
    assert body["created"] == []
    assert body["refused"] == [{"id": "m1", "title": "Arrival", "reason": "coverage",
                                "coverage": 0.25}]
    assert body["threshold"] > 0.25, "a threshold this pair clears refuses nothing"
    assert cases(library) == [], "a refused pair was registered anyway"


def test_a_pair_that_clears_the_threshold_records_the_coverage_it_measured(library):
    """Criterion 4 from the other side: coverage is a number, not a verdict.

    A reference that covers three of the source's four paragraphs is material - and
    the case says so, so an operator comparing two cases can see which of them was
    measured against the better reference."""
    an_arrival_pair(library, reference=REFERENCE_SRT.rsplit("\n4\n", 1)[0] + "\n")

    assert register(library)["refused"] == []
    assert only_case(library)["coverage"] == 0.75


def test_registering_a_show_creates_one_case_per_episode_that_has_both_subtitles(library):
    """Criterion 5: one action, many comparable samples - and no silent omissions.

    Severance S01E01 has a reference beside it, S01E02 has only the source, and the
    season 2 episode has no file at all. So the show registers as one case, and the
    two episodes it could not take are named with the reason: an operator who sees
    "1 case" and nothing else cannot tell a show that is half unusable from one the
    service quietly mishandled."""
    a_pair(library, library.show / "S01E01.mkv", "e1", SEVERANCE_S01E01, episode=True)

    body = register(library, kind="show", item_id="s1")
    assert [c["title"] for c in body["created"]] == ["Severance S01E01"]
    assert [(s["title"], s["reason"]) for s in body["skipped"]] == [
        ("Severance S01E02", "no pair"), ("Severance S02E01", "no file")]

    assert [(c["item_id"], c["title"]) for c in cases(library)] == [("e1", "Severance S01E01")]


def test_registering_a_show_takes_every_episode_that_holds_a_pair(library):
    """Criterion 5 again: two episodes with both subtitles are two cases.

    Each episode holds its own dialogue, so each is its own case with its own
    snapshot - that is the whole reason a show is not registered as one case."""
    a_pair(library, library.show / "S01E01.mkv", "e1", SEVERANCE_S01E01, episode=True)
    a_pair(library, library.show / "S01E02.mkv", "e2", SEVERANCE_S01E02, episode=True)

    register(library, kind="show", item_id="s1")

    registered = cases(library)
    assert [c["title"] for c in registered] == ["Severance S01E01", "Severance S01E02"]
    assert len({c["reference"]["hash"] for c in registered}) == 1, \
        "the two episodes carry the same reference text, so they hash alike"


def remove(lib, case_id):
    return lib.client.delete(f"/benchmark/cases/{case_id}")


def test_a_case_can_be_removed(library):
    """Criterion 6: the test set stays deliberate rather than accumulating.

    A case registered from a reference that turned out to be the wrong release, or
    from a title no longer worth scoring, is taken out - and taking it out removes
    its snapshot too, since the snapshot existed only for that case."""
    an_arrival_pair(library)
    register(library)

    assert remove(library, only_case(library)["id"]).json() == {"removed": 1}
    assert cases(library) == []


def test_removing_one_case_leaves_the_others_registered(library):
    """Criterion 6: removal takes the case it was asked for and no other.

    Registering a show is one action and removing an episode of it is another, so an
    operator dropping one bad episode must not lose the rest of the show with it."""
    a_pair(library, library.show / "S01E01.mkv", "e1", SEVERANCE_S01E01, episode=True)
    a_pair(library, library.show / "S01E02.mkv", "e2", SEVERANCE_S01E02, episode=True)
    register(library, kind="show", item_id="s1")
    first, second = cases(library)

    assert remove(library, first["id"]).status_code == 200

    assert [c["id"] for c in cases(library)] == [second["id"]]


def test_removing_a_case_that_is_not_registered_is_not_found(library):
    """A case id nothing answers to is a 404, not a silent success: the tab tells the
    operator the row it was looking at is already gone."""
    assert remove(library, 404).status_code == 404


def test_the_case_list_answers_while_the_media_folder_is_stalled(media_stall, library,
                                                                 ffsubsync, monkeypatch):
    """Criterion 7, second half: no page opens a subtitle file.

    Reading the pair is what makes registration an operator action; the pages the
    Benchmark tab loads afterwards must stay free of it. So the case list answers
    out of what registration stored - snapshot hash, cue count and the verdict of
    the last check - and a hard NFS mount that waits forever cannot hold it.

    The legacy sync stuck on the folder is what proves the folder really is stalled
    while the page answers."""
    # The stall harness holds one module's own `os` checks, main.py's by default.
    # The case list is answered out of benchmark.py, so its checks are held here
    # too: a file check added to that read fails this test rather than quietly
    # putting the media folder back in front of a page.
    monkeypatch.setattr(benchmark, "os", os)
    media_stall.install(monkeypatch, module=benchmark)
    an_arrival_pair(library)
    register(library)
    media_stall.stall()

    async def scenario():
        async with asgi_client() as client:
            waiting = await a_request_stuck_on_the_media_folder(client, media_stall, library.root)

            response = await request_within(client, "GET", "/benchmark/cases")
            assert response.status_code == 200, response.text
            listed = response.json()["cases"]
            assert [(c["title"], c["reference"]["cues"]) for c in listed] == [("Arrival", 4)]
            assert not waiting.done(), "the media folder answered before the page did"

            await release_and_finish(media_stall, waiting)

    run_scenario(scenario())


def test_registration_reads_the_subtitles_in_the_media_pool(media_stall, library):
    """Criterion 7, first half: registration does open the files - off the event loop.

    A stalled media folder holds registration for as long as it takes, which is
    correct: the operator asked for it. What it must not hold is the service. So the
    read happens in the media pool (GLOSSARY) and every page keeps answering while
    registration waits, and once the folder answers the case is registered from the
    files that were there all along."""
    an_arrival_pair(library)
    media_stall.stall()

    async def scenario():
        async with asgi_client() as client:
            registering = asyncio.create_task(client.post(
                "/benchmark/cases", json={"server": "jellyfin", "kind": "movie", "id": "m1",
                                          "source_lang": "en", "target_lang": "zh-TW"}))
            assert await media_folder_is_stuck(media_stall), "registration opened no subtitle file"
            assert not registering.done(), "registration answered without reading the pair"

            listed = await request_within(client, "GET", "/benchmark/cases")
            assert listed.json()["cases"] == [], "a case was stored before the pair was read"

            [registered] = await release_and_finish(media_stall, registering)
            assert registered.status_code == 200, registered.text
            assert [c["title"] for c in registered.json()["created"]] == ["Arrival"]

    run_scenario(scenario())


# One paragraph every ten seconds: far enough apart that PARAGRAPH_GAP_MS makes
# each cue a paragraph of its own, so a generated subtitle's paragraph count is
# simply its cue count.
PARAGRAPH_SPACING_MS = 10_000


def a_timestamp(ms: int) -> str:
    seconds, ms = divmod(ms, 1000)
    minutes, seconds = divmod(seconds, 60)
    return f"{minutes // 60:02d}:{minutes % 60:02d}:{seconds:02d},{ms:03d}"


def an_srt(paragraphs: int, first: int = 0) -> str:
    """A subtitle of `paragraphs` paragraphs, starting at the `first`th slot.

    `an_srt(20)` covers the same span of time as the first twenty paragraphs of
    `an_srt(40)`, and nothing of the twenty after them."""
    cues = []
    for n in range(paragraphs):
        start = (first + n) * PARAGRAPH_SPACING_MS + 1000
        cues.append(f"{n + 1}\n{a_timestamp(start)} --> {a_timestamp(start + 2000)}\nline {n + 1}\n")
    return "\n".join(cues)


def test_coverage_is_measured_across_the_whole_source_not_only_where_the_reference_reaches(library):
    """Criterion 4: coverage asks how much of the title the reference covers.

    The source runs for forty paragraphs and the reference stops after twenty - the
    shape of a reference taken from a different cut, or of one that was only ever
    half uploaded. Half the dialogue has no human translation to score against, so
    the pair is refused and the number says half.

    This is the point coverage exists for, and it is why the sample it is measured
    over spans the source's whole runtime: a sample drawn from the region the
    reference already covers would report 1.0 here and register the case."""
    an_arrival_pair(library, source=an_srt(40), reference=an_srt(20))

    body = register(library)
    assert [(r["title"], r["coverage"]) for r in body["refused"]] == [("Arrival", 0.5)]
    assert body["created"] == []


def test_a_reference_that_only_covers_the_end_of_the_title_is_refused(library):
    """Criterion 4, for the reference that starts late rather than stopping early.

    Nothing of the first half of this title has a human translation beside it, and a
    reference that sits entirely after a paragraph has nothing to say about it. So
    the half the reference reaches is the coverage, and the pair is refused."""
    an_arrival_pair(library, source=an_srt(40), reference=an_srt(20, first=20))

    assert [r["coverage"] for r in register(library)["refused"]] == [0.5]


def test_registering_a_title_the_library_does_not_hold_is_not_found(library):
    """An id no item answers to is a 404, so the tab shows the error.

    Registration re-discovers the pair from the server's listings, which is what
    keeps a caller from naming a file; the other side of that is that a candidate
    the listings no longer hold cannot be registered at all."""
    response = library.client.post("/benchmark/cases",
                                   json={"server": "jellyfin", "kind": "movie", "id": "nope",
                                         "source_lang": "en", "target_lang": "zh-TW"})
    assert response.status_code == 404, response.text


def test_registering_against_an_unknown_server_is_not_found(library):
    """As on the library page and the candidate list: a server name nothing answers
    to is a 404, never an empty success."""
    response = library.client.post("/benchmark/cases",
                                   json={"server": "plex", "kind": "movie", "id": "m1",
                                         "source_lang": "en", "target_lang": "zh-TW"})
    assert response.status_code == 404, response.text


def test_a_pair_the_server_lists_but_the_disk_does_not_hold_is_reported(library):
    """A media server's listing is not proof the file is there.

    Jellyfin scanned this reference and has not rescanned since it was deleted, and
    discovery answers from that listing on purpose - it opens no file. Registration
    is where the file is actually opened, so this is where a listing that has moved
    on gets found out, and it is reported like any other pair that could not be
    taken rather than failing the whole registration."""
    titles_with_streams(library.http, "m1",
                        jellyfin_subtitle_stream(f"{ARRIVAL}.zh-TW.srt", lang="zho"))

    body = register(library)
    assert [(s["title"], s["reason"]) for s in body["skipped"]] == [("Arrival", "unreadable")]
    assert body["created"] == []


def test_a_corrupt_or_empty_subtitle_is_skipped_as_unreadable_without_crashing(library):
    """A corrupt or empty subtitle file on disk is reported as unreadable rather
    than raising an unhandled HTTP 500 during registration."""
    an_arrival_pair(library, source="not a valid srt file at all", reference=an_srt(4))

    body = register(library)
    assert [(s["title"], s["reason"]) for s in body["skipped"]] == [("Arrival", "unreadable")]
    assert body["created"] == []


def test_identical_source_and_target_languages_are_refused(library):
    """Comparing a language against itself is rejected at both candidates and
    registration endpoints."""
    cand = library.client.get("/benchmark/candidates",
                              params={"server": "jellyfin", "source_lang": "en", "target_lang": "en"})
    assert cand.status_code == 400
    reg = library.client.post("/benchmark/cases",
                              json={"server": "jellyfin", "kind": "movie", "id": "m1",
                                    "source_lang": "en", "target_lang": "en"})
    assert reg.status_code == 400
