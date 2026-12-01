"""Benchmark candidate discovery: which titles hold a pair a benchmark could score.

A candidate is a title or an episode with a listed sidecar (GLOSSARY) in both the
chosen source and target language. Discovery answers from the media server's
listings alone and opens no file, so the Benchmark tab answers while the media
folder is stalled - the same guarantee the library pages give.

Only the path says which subtitle a listed sidecar is: Jellyfin normalises
language tags, so every stream these tests compose carries a language tag that
disagrees with its own path. A test that passed because of a stream's Language
would be reading the one field the backend must never read.
"""
import os

import benchmark
from conftest import (ARRIVAL, JELLYFIN_ITEMS, SEVERANCE_S01E01, SEVERANCE_S01E02,
                      episodes_with_streams, item_with_media_streams, jellyfin_audio_stream,
                      a_request_stuck_on_the_media_folder, asgi_client, jellyfin_subtitle_stream,
                      jellyfin_video_stream, release_and_finish, request_within, run_scenario,
                      titles_with_streams)


def arrival_subtitles(lib, *server_paths):
    """Make this Jellyfin fake list exactly these subtitle files for Arrival, by the
    paths Jellyfin itself sees.

    Replaces the shared item's own streams, so the file under test is the only
    subtitle there. Every stream claims language `und`, which no alias recognises:
    a candidate found here was found by its path, as the glossary requires."""
    streams = [jellyfin_video_stream(f"{ARRIVAL}.mkv"), jellyfin_audio_stream(),
               *(jellyfin_subtitle_stream(path, lang="und") for path in server_paths)]
    lib.http.title_items = {"Items": [
        item_with_media_streams({**item, "MediaStreams": []}, *streams)
        if item["Id"] == "m1" else item for item in JELLYFIN_ITEMS["Items"]]}


def arrival_sidecars(lib, *spellings):
    """The same, by spelling: `arrival_sidecars(lib, "eng", "cht")` is a library whose
    Arrival carries `Arrival.eng.srt` and `Arrival.cht.srt` and no other subtitle."""
    arrival_subtitles(lib, *(f"{ARRIVAL}.{spelling}.srt" for spelling in spellings))


def ask(lib, source_lang="en", target_lang="zh-TW"):
    response = lib.client.get("/benchmark/candidates",
                              params={"server": "jellyfin", "source_lang": source_lang,
                                      "target_lang": target_lang})
    assert response.status_code == 200, response.text
    return response.json()


def names_of(body) -> list[str]:
    """The candidates an operator sees listed, by the name the tab shows."""
    return [c["name"] for c in body["candidates"]]


def only_candidate(body, name) -> dict:
    """The one candidate this library offers, failing with what was listed instead."""
    assert names_of(body) == [name]
    return body["candidates"][0]


def test_a_title_with_a_sidecar_in_both_languages_is_a_candidate(library):
    """Criterion 1: the tab lists what is usable as benchmark material.

    Jellyfin lists an `.en.srt` next to Arrival and a `.zh-TW.srt` beside it, so
    Arrival holds a human translation of the same dialogue and can be scored."""
    titles_with_streams(library.http, "m1",
                        jellyfin_subtitle_stream(f"{ARRIVAL}.zh-TW.srt", lang="zho"))

    arrival = only_candidate(ask(library), "Arrival")
    assert (arrival["kind"], arrival["id"]) == ("movie", "m1")


def test_a_title_with_only_the_source_sidecar_is_not_a_candidate(library):
    """Criterion 2: half a pair is no material.

    Asked for English to Japanese, Arrival holds the source side - Jellyfin lists
    its `.en.srt` - and nothing in the library holds a Japanese sidecar. Scoring
    needs a human translation to score against, so the tab offers nothing rather
    than a title a run could not use."""
    titles_with_streams(library.http, "m1",
                        jellyfin_subtitle_stream(f"{ARRIVAL}.zh-TW.srt", lang="zho"))

    assert names_of(ask(library, target_lang="ja")) == []


def test_a_candidate_reports_the_naming_matched_on_each_side(library):
    """Criterion 3: the tab says what it actually found, per side.

    A library filled by different tools over years spells the same language
    several ways, so a score is only trustworthy once the operator can see which
    file was read as the source and which as the reference."""
    titles_with_streams(library.http, "m1",
                        jellyfin_subtitle_stream(f"{ARRIVAL}.zh-TW.srt", lang="zho"))

    arrival = only_candidate(ask(library), "Arrival")
    assert (arrival["source"]["naming"], arrival["target"]["naming"]) == (".en.srt", ".zh-TW.srt")


def test_a_sidecar_spelt_another_way_is_matched_and_its_naming_reported(library):
    """Criterion 3, on a library that spells neither side the repo's way.

    `Arrival.eng.srt` and `Arrival.cht.srt` are the same pair as `.en.srt` and
    `.zh-TW.srt`, so the title is material; and the naming reported is the naming
    on disk, not the language that was asked for."""
    arrival_sidecars(library, "eng", "cht")

    arrival = only_candidate(ask(library), "Arrival")
    assert (arrival["source"]["naming"], arrival["target"]["naming"]) == (".eng.srt", ".cht.srt")


def test_a_spelling_that_cannot_tell_traditional_from_simplified_is_flagged_ambiguous(library):
    """Criterion 5: `.zh.srt` says Chinese and no more.

    The title is still offered - it probably is the reference wanted - but the tab
    says the naming could not be resolved, because scoring Traditional output
    against a Simplified reference looks exactly like a bad model. The source side
    is spelt `en`, which says which language it is, so only the target carries the
    warning."""
    arrival_sidecars(library, "en", "zh")

    arrival = only_candidate(ask(library), "Arrival")
    assert arrival["target"] == {"naming": ".zh.srt", "status": "ambiguous"}
    assert arrival["source"] == {"naming": ".en.srt", "status": "matched"}


def test_a_spelling_that_names_the_language_wins_over_an_ambiguous_one(library):
    """Criterion 5 again, from the other side: a library part way through a rename
    holds both `Arrival.zh.srt` and `Arrival.zh-TW.srt`.

    The naming that says Traditional is the one a run should read and the one the
    tab reports, and there is nothing to warn about: a warning the operator cannot
    act on is noise that would be learnt to ignore."""
    arrival_sidecars(library, "en", "zh", "zh-TW")

    arrival = only_candidate(ask(library), "Arrival")
    assert arrival["target"] == {"naming": ".zh-TW.srt", "status": "matched"}


def test_a_target_sidecar_no_alias_recognises_is_listed_and_marked_unrecognised(library):
    """Criterion 4: a naming the aliases do not know is reported, never swallowed.

    `Arrival.mandarin-tw.srt` is almost certainly the reference the operator means,
    and an empty list would say the library holds no material at all. So the title
    is offered with the naming found and marked unrecognised, and the operator
    decides."""
    arrival_sidecars(library, "en", "mandarin-tw")

    arrival = only_candidate(ask(library), "Arrival")
    assert arrival["target"] == {"naming": ".mandarin-tw.srt", "status": "unrecognised"}
    assert arrival["source"] == {"naming": ".en.srt", "status": "matched"}


def test_episodes_are_listed_one_by_one_rather_than_rolled_up_to_the_show(library):
    """Criterion 7: an episode is a candidate in its own right.

    A show is not one piece of material: each episode holds its own dialogue and
    its own pair, and registering a show is registering every episode that has
    both. A single "Severance" card would hide which episodes are usable and give
    a run nothing to score."""
    for episode, path in (("e1", SEVERANCE_S01E01), ("e2", SEVERANCE_S01E02)):
        episodes_with_streams(library.http, episode,
                              jellyfin_subtitle_stream(f"{path}.zh-TW.srt", lang="chi"))

    body = ask(library)
    assert names_of(body) == ["Good News", "Half Loop"]
    assert [(c["kind"], c["id"], c["show"], c["season"], c["number"]) for c in body["candidates"]] == [
        ("episode", "e1", "Severance", 1, 1),
        ("episode", "e2", "Severance", 1, 2),
    ]


def test_the_candidate_list_answers_while_the_media_folder_is_stalled(media_stall, library, monkeypatch):
    """Criterion 6: opening the Benchmark tab cannot hang on the media folder.

    Discovery answers from Jellyfin's listings, so it never asks the media pool
    (GLOSSARY) for anything and a hard NFS mount that waits forever cannot delay
    it. The legacy sync held on the folder is what proves the folder really is
    stalled while the tab answers; the tab answers the same way once it recovers.

    This is why discovery may not read a file to decide anything: a single
    existence check here would make the tab wait as long as the folder takes."""
    # The stall harness holds one module's own `os` checks, main.py's by default
    # (conftest: StalledMediaFolder.install). Discovery lives in benchmark.py, so
    # its checks are held here too: a file check added to that module fails this
    # test instead of quietly reintroducing the hang. The module needs no `os` of
    # its own today, so the attribute is seeded for the harness to replace.
    monkeypatch.setattr(benchmark, "os", os, raising=False)
    media_stall.install(monkeypatch, module=benchmark)
    titles_with_streams(library.http, "m1",
                        jellyfin_subtitle_stream(f"{ARRIVAL}.zh-TW.srt", lang="zho"))
    media_stall.stall()

    async def scenario():
        async with asgi_client() as client:
            waiting = await a_request_stuck_on_the_media_folder(client, media_stall, library.root)

            response = await request_within(
                client, "GET", "/benchmark/candidates",
                params={"server": "jellyfin", "source_lang": "en", "target_lang": "zh-TW"})
            assert response.status_code == 200, response.text
            assert names_of(response.json()) == ["Arrival"]
            assert not waiting.done(), "the media folder answered before the tab did"

            await release_and_finish(media_stall, waiting)
            recovered = await request_within(
                client, "GET", "/benchmark/candidates",
                params={"server": "jellyfin", "source_lang": "en", "target_lang": "zh-TW"})
            assert names_of(recovered.json()) == ["Arrival"]

    run_scenario(scenario())


def test_a_subtitle_not_named_after_the_video_is_not_read_as_its_naming(library):
    """Only a file named after the video is one of its namings.

    Jellyfin reports every external subtitle it found for an item, including one in
    a `Subs` folder that carries no language in its name at all. Reading `2_chinese`
    as Arrival's naming would put a naming on screen that no run could act on, so
    the file is not a naming of this video and Arrival is not offered."""
    arrival_subtitles(library, f"{ARRIVAL}.en.srt",
                      "/data/media/Movies/Arrival (2016)/Subs/2_chinese.srt")

    assert names_of(ask(library)) == []


def test_a_subtitle_that_is_not_an_srt_is_not_read_as_a_naming(library):
    """`Arrival.zh-TW.ass` is not `Arrival.zh-TW.srt`.

    This backend's pairs are `.srt` sidecars throughout, so an `.ass` next to the
    video is not one of this video's namings: reporting `.zh-TW` here would name a
    `.srt` that is not on disk."""
    arrival_subtitles(library, f"{ARRIVAL}.en.srt", f"{ARRIVAL}.zh-TW.ass")

    assert names_of(ask(library)) == []


def test_a_naming_with_more_than_the_language_in_it_is_listed_as_unrecognised(library):
    """Criterion 4, on the naming a library really does fill up with.

    Bazarr writes `.forced.`, `.hi.` and `.sdh.` beside the language, and a forced
    subtitle covers only foreign dialogue, so it is not a reference a score should
    be measured against. Resolving `forced.zh-TW` to zh-TW would quietly score
    against a tenth of the dialogue; dropping the file would say the library holds
    nothing. It is listed with the naming found, for the operator to judge."""
    arrival_sidecars(library, "en", "forced.zh-TW")

    arrival = only_candidate(ask(library), "Arrival")
    assert arrival["target"] == {"naming": ".forced.zh-TW.srt", "status": "unrecognised"}


def test_a_title_with_only_the_target_sidecar_is_not_a_candidate(library):
    """Criterion 2 from the other side: a reference alone is no pair either.

    Arrival carries only `Arrival.zh-TW.srt` here. A run translates the source and
    scores the result against the reference, so with nothing to translate there is
    nothing to compare and the title is not offered."""
    arrival_sidecars(library, "zh-TW")

    assert names_of(ask(library)) == []


def test_a_naming_in_another_case_is_the_same_naming(library):
    """`Arrival.ZH-TW.srt` is the file Jellyfin picks up and the pair an operator
    sees, so casing does not decide what language a naming says.

    The naming is still reported exactly as the file spells it: the operator is
    looking at this list to find out what their library actually contains."""
    arrival_sidecars(library, "EN", "ZH-TW")

    arrival = only_candidate(ask(library), "Arrival")
    assert arrival["source"] == {"naming": ".EN.srt", "status": "matched"}
    assert arrival["target"] == {"naming": ".ZH-TW.srt", "status": "matched"}


def test_an_unknown_server_is_not_found(library):
    """The tab asks about one media server, and a name no server answers to is a 404,
    as it is on the library page: the tab shows the error rather than an empty list
    that reads as "no material"."""
    response = library.client.get("/benchmark/candidates",
                                  params={"server": "plex", "source_lang": "en",
                                          "target_lang": "zh-TW"})
    assert response.status_code == 404, response.text


def test_an_episode_with_no_video_file_is_not_a_candidate(library):
    """An unaired episode has no file, and a benchmark scores the dialogue of a file.

    Jellyfin reports an item's subtitle streams and its location independently, so
    it can list a subtitle for an episode it has no video for. Such an episode is
    not material, and asking about it must not break the tab for the rest of the
    library."""
    episodes_with_streams(library.http, "e3",
                          jellyfin_subtitle_stream(f"{SEVERANCE_S01E01}.en.srt"),
                          jellyfin_subtitle_stream(f"{SEVERANCE_S01E01}.zh-TW.srt"))

    assert names_of(ask(library)) == []
