"""The convert op: a Chinese subtitle already beside the video becomes the `zh-TW` sidecar.

Seam (#70): the backend's HTTP endpoints through the `library` fixture. A convert job is queued
by posting to `/jobs` with `op: "convert"`, run with the suite's drain loop, and read back
through the job record, the badges and the real files under the fixture's media folder. No test
calls the mode routing or the source selection itself.

A convert source has to exist twice over: the Jellyfin fake has to have listed it (a badge and
a job's source both come from listed sidecars, GLOSSARY) and the file has to hold real bytes (a
convert job reads them). `a_chinese_sidecar` does both, and
`test_a_listed_source_that_is_not_on_disk_fails_cleanly` is what keeps the two halves from
drifting apart.

Every stream these tests compose carries a language tag, and the embedded one a stream title,
that disagrees with its own path: a convert source found here was found by its path alone, as
the glossary requires of every listed sidecar.
"""
import asyncio
import os

import pysubs2

import main

from conftest import (ARRIVAL, REQUEST_DEADLINE_SECONDS, SEVERANCE_S01E01, SEVERANCE_S01E02,
                      asgi_client, backend_answers_while, episodes_with_streams, finished_jobs,
                      folder_view, jellyfin_subtitle_stream, job_view, request_within,
                      run_scenario, titles_with_streams)
from test_library import jellyfin_title_lookups, queue, run_all, statuses


# The sample sentences the parent spec measured OpenCC 0.1.7 against, as subtitle cues: a
# Simplified pair, and the Traditional pair whose 游標 (cursor) a Simplified mode would rewrite
# to 遊標. Each pair is repeated so that every source here is long enough to be measured: a
# sidecar whose name says only "Chinese" is routed by its text, and a file holding fewer than
# main.MIN_CJK_FOR_MEASUREMENT CJK characters is refused rather than guessed at. Three
# repetitions is 60 CJK characters of Simplified text and 54 of Traditional.
SIMPLIFIED_CUES = ("我用鼠标和软件打开这个文件", "请打开这个文件") * 3
TRADITIONAL_CUES = ("我用滑鼠和軟體打開這個檔案", "游標在這裡") * 3
# What OpenCC 0.1.7 answers for those cues, measured in this container.
SIMPLIFIED_AS_S2TWP = ("我用滑鼠和軟體開啟這個檔案", "請開啟這個檔案") * 3
TRADITIONAL_AS_T2TW = TRADITIONAL_CUES

# The cue timings a source here carries, one per cue from the first, so a test can see them come
# through untouched.
CUE_TIMINGS = ((1000, 2500), (4000, 6250), (7000, 9500), (11000, 13250), (14000, 16500),
               (18000, 20250))


def srt_of(cues) -> str:
    """Those cues as an SRT file, taking a timing each from the start of CUE_TIMINGS."""
    blocks = []
    for index, (cue, (start, end)) in enumerate(zip(cues, CUE_TIMINGS[:len(cues)], strict=True),
                                                start=1):
        def stamp(ms):
            return f"00:00:{ms // 1000:02d},{ms % 1000:03d}"
        blocks.append(f"{index}\n{stamp(start)} --> {stamp(end)}\n{cue}\n")
    return "\n".join(blocks)


def cues_of(path) -> list[str]:
    """The lines of the subtitle at this path, as a viewer would read them."""
    return [line.text for line in pysubs2.load(str(path), encoding="utf-8")]


def timings_of(path) -> list[tuple[int, int]]:
    """Every cue's (start, end) in milliseconds."""
    return [(line.start, line.end) for line in pysubs2.load(str(path), encoding="utf-8")]


# Each item of the library fixture a convert test uses: the folder its video is in, the video's
# stem on disk, the stem Jellyfin itself names, and how this fake is told what it listed.
ITEMS = {
    "m1": (lambda lib: lib.movie, "Arrival", ARRIVAL, titles_with_streams),
    "e1": (lambda lib: lib.show, "S01E01", SEVERANCE_S01E01, episodes_with_streams),
    "e2": (lambda lib: lib.show, "S01E02", SEVERANCE_S01E02, episodes_with_streams),
}


def a_chinese_sidecar(lib, spelling, cues, item_id="m1", on_disk=True):
    """A Chinese subtitle beside this item's video, both ways over: told to the Jellyfin fake as
    a listed sidecar, and written under the fixture's media folder as real bytes.

    The listing carries a language tag and no useful title, so only the path says which subtitle
    this is. `on_disk=False` lists a file that is not there - a library the server scanned
    before someone deleted the file.
    """
    folder, stem, server_stem, with_streams = ITEMS[item_id]
    path = folder(lib) / f"{stem}.{spelling}.srt"
    if on_disk:
        path.write_text(srt_of(cues), encoding="utf-8")
    with_streams(lib.http, item_id, jellyfin_subtitle_stream(f"{server_stem}.{spelling}.srt", lang="eng"))
    return path


def convert(lib, item_id="m1", **body):
    """Queue a convert job for one item and run the queue dry."""
    answer = queue(lib, op="convert", items=[{"kind": "movie", "id": item_id}], **body)
    run_all()
    return answer


def test_a_convert_job_for_another_target_language_is_refused_when_queued(library):
    """Criterion 13: only `zh-TW` is built, so a convert job for any other target language is
    refused where it is asked for, the way a translate job into the source language is."""
    a_chinese_sidecar(library, "zh-CN", SIMPLIFIED_CUES)

    response = library.client.post("/jobs", json={"server": "jellyfin", "op": "convert", "lang": "ja",
                                                  "items": [{"kind": "movie", "id": "m1"}]})

    assert response.status_code == 400, response.text
    assert "zh-TW" in response.json()["detail"]
    assert library.client.get("/jobs").json()["jobs"] == []


def test_a_simplified_sidecar_is_converted_with_taiwan_vocabulary(library):
    """Criteria 1 and 9: a `.zh-CN.srt` beside the video becomes `Arrival.zh-TW.srt`, with both
    its glyphs and its mainland vocabulary rewritten - 鼠标 and 软件 come out as 滑鼠 and 軟體,
    and 打开 as 開啟 - and the finished job names the file it wrote and the conversion it
    applied."""
    a_chinese_sidecar(library, "zh-CN", SIMPLIFIED_CUES)

    convert(library)

    assert job_view(library) == (
        "done", "Wrote Arrival.zh-TW.srt from Arrival.zh-CN.srt with OpenCC s2twp, "
                "read as utf-8-sig")
    assert cues_of(library.movie / "Arrival.zh-TW.srt") == list(SIMPLIFIED_AS_S2TWP)


def test_a_traditional_sidecar_is_normalised_and_keeps_its_taiwan_wording(library):
    """Criterion 2: a `.cht.srt` is already Traditional, so only its glyphs are normalised -
    with t2tw, never a Simplified mode. Measured against OpenCC 0.1.7, s2twp rewrites the
    correct Taiwan term 游標 to 遊標 and 打開 to 開啟; t2tw leaves both alone, which is why the
    routing exists at all."""
    a_chinese_sidecar(library, "cht", TRADITIONAL_CUES)

    convert(library)

    assert job_view(library) == (
        "done", "Wrote Arrival.zh-TW.srt from Arrival.cht.srt with OpenCC t2tw, read as utf-8-sig")
    assert cues_of(library.movie / "Arrival.zh-TW.srt") == list(TRADITIONAL_AS_T2TW)
    assert "游標" in (library.movie / "Arrival.zh-TW.srt").read_text(encoding="utf-8")


def test_the_badge_runs_while_a_convert_job_is_queued_and_is_done_before_the_rescan(library):
    """Criterion 6: convert is real subtitle work - it writes the very sidecar a badge answers
    for - so a queued convert job answers running, and once it has finished the title answers
    done straight away, while Jellyfin still lists no `.zh-TW.srt` next to the video."""
    a_chinese_sidecar(library, "zh-CN", SIMPLIFIED_CUES)

    queue(library, op="convert", items=[{"kind": "movie", "id": "m1"}])
    assert statuses(library)["Arrival"][0] == "running"

    run_all()

    assert statuses(library)["Arrival"][0] == "done"
    listed = [s["Path"] for s in library.http.title_items["Items"][0]["MediaStreams"]]
    assert f"{ARRIVAL}.zh-TW.srt" not in listed, "Jellyfin listed the new sidecar itself"


def test_a_successful_conversion_asks_the_media_server_to_rescan_the_item(library):
    """Criterion 7: the conversion wrote a file next to the video, so Jellyfin is asked to
    refresh that item and lists the new sidecar without the operator's help."""
    a_chinese_sidecar(library, "zh-CN", SIMPLIFIED_CUES)

    convert(library)

    assert ("POST", "/Items/m1/Refresh") in [(c["method"], c["path"]) for c in library.http.calls]


def test_a_chinese_track_inside_the_video_is_no_convert_source_and_moves_no_badge(library):
    """Criterion 11: a subtitle inside the video file is not a listed sidecar, so it moves no
    badge and offers nothing to convert - not even one whose stream title reads "Traditional",
    which is exactly the free-text guesswork this service refuses. Arrival stays missing and
    the job fails saying there is nothing Chinese beside the video."""
    titles_with_streams(library.http, "m1",
                        jellyfin_subtitle_stream(None, lang="chi", external=False, codec="subrip",
                                                 title="Traditional"))

    assert statuses(library)["Arrival"][0] == "missing"

    convert(library)

    assert job_view(library) == ("failed", "No Chinese subtitle beside Arrival.mkv to convert")
    assert statuses(library)["Arrival"][0] == "missing"


def test_every_simplified_spelling_is_converted_with_the_simplified_mode(library):
    """Criterion 1, by spelling: `zh-cn`, `zh-hans` and `chs` all say Simplified, and the one
    alias table the project keeps says so, so each of them is read with s2twp."""
    for spelling in ("zh-CN", "zh-hans", "chs"):
        library.http.title_items = None
        main._library_cache.clear()      # this spelling is the only Chinese sidecar Jellyfin lists
        a_chinese_sidecar(library, spelling, SIMPLIFIED_CUES)
        library.client.delete("/jobs/finished")

        convert(library)

        assert job_view(library) == (
            "done", f"Wrote Arrival.zh-TW.srt from Arrival.{spelling}.srt with OpenCC s2twp, "
                     "read as utf-8-sig")
        assert cues_of(library.movie / "Arrival.zh-TW.srt") == list(SIMPLIFIED_AS_S2TWP)
        for written in (f"Arrival.{spelling}.srt", "Arrival.zh-TW.srt"):
            (library.movie / written).unlink()      # the next spelling starts from no zh-TW sidecar


def test_every_traditional_spelling_keeps_its_taiwan_wording(library):
    """Criterion 2, by spelling: `cht`, `zh-hant` and `zh-hk` all say Traditional, so each is
    normalised with t2tw and each output still reads 游標."""
    for spelling in ("cht", "zh-hant", "zh-hk"):
        library.http.title_items = None
        main._library_cache.clear()      # this spelling is the only Chinese sidecar Jellyfin lists
        a_chinese_sidecar(library, spelling, TRADITIONAL_CUES)
        library.client.delete("/jobs/finished")

        convert(library)

        assert job_view(library) == (
            "done", f"Wrote Arrival.zh-TW.srt from Arrival.{spelling}.srt with OpenCC t2tw, "
                     "read as utf-8-sig")
        assert cues_of(library.movie / "Arrival.zh-TW.srt") == list(TRADITIONAL_CUES)
        for written in (f"Arrival.{spelling}.srt", "Arrival.zh-TW.srt"):
            (library.movie / written).unlink()      # the next spelling starts from no zh-TW sidecar


def test_converting_the_same_traditional_source_twice_produces_identical_bytes(library):
    """Criterion 4: t2tw is idempotent, so re-running a job an operator is unsure about is
    harmless - the second conversion really runs, over the first one's output, and writes
    exactly the bytes the first one did."""
    a_chinese_sidecar(library, "cht", TRADITIONAL_CUES)
    convert(library, overwrite=True)
    first = (library.movie / "Arrival.zh-TW.srt").read_bytes()

    convert(library, overwrite=True)

    assert [status for status, _ in finished_jobs(library)] == ["done", "done"]
    assert (library.movie / "Arrival.zh-TW.srt").read_bytes() == first


def test_every_cue_timing_is_carried_over_unchanged(library):
    """Criterion 8: only the text of each cue is converted, so a subtitle that was in sync
    stays in sync and can be synced further afterwards."""
    a_chinese_sidecar(library, "zh-CN", SIMPLIFIED_CUES)

    convert(library)

    assert timings_of(library.movie / "Arrival.zh-TW.srt") == list(CUE_TIMINGS)


def test_the_traditional_sidecar_is_the_source_when_a_simplified_one_sits_beside_it(library):
    """Criterion 5: a library part way through a rename holds both. The Traditional one is the
    less destructive read - it is only normalised, where the Simplified one would have its
    wording rewritten - so it is the source, and the output reads its cues."""
    a_chinese_sidecar(library, "zh-CN", SIMPLIFIED_CUES)
    a_chinese_sidecar(library, "cht", TRADITIONAL_CUES)

    convert(library)

    assert job_view(library) == (
        "done", "Wrote Arrival.zh-TW.srt from Arrival.cht.srt with OpenCC t2tw, read as utf-8-sig")
    assert cues_of(library.movie / "Arrival.zh-TW.srt") == list(TRADITIONAL_CUES)


def test_a_convert_job_on_a_show_converts_every_episode_that_has_a_file(library):
    """Criterion 4: a show expands to its episodes the way every other op expands one. Both
    Severance episodes with a file are converted; the season 2 episode has none and comes back
    as unavailable."""
    a_chinese_sidecar(library, "zh-CN", SIMPLIFIED_CUES, item_id="e1")
    a_chinese_sidecar(library, "cht", TRADITIONAL_CUES, item_id="e2")

    answer = queue(library, op="convert", items=[{"kind": "show", "id": "s1"}])
    run_all()

    assert (answer["created"], answer["unavailable"]) == (2, ["Severance S02E01"])
    assert cues_of(library.show / "S01E01.zh-TW.srt") == list(SIMPLIFIED_AS_S2TWP)
    assert cues_of(library.show / "S01E02.zh-TW.srt") == list(TRADITIONAL_CUES)
    assert statuses(library)["Severance"] == ("done", 2, 2)


def test_the_finished_job_is_in_the_history_like_a_translate_or_sync_job(library):
    """Criterion 9: one record of everything done to the library, so a conversion appears in
    the history under its own op."""
    a_chinese_sidecar(library, "zh-CN", SIMPLIFIED_CUES)

    convert(library)

    history = [(os.path.basename(entry["path"]), entry["operation"])
               for entry in library.client.get("/history").json()["history"]]
    assert ("Arrival.mkv", "convert") in history


def test_no_english_subs_folder_ass_or_partial_file_is_ever_a_convert_source(library):
    """Criterion 10: convert works on the same files the rest of the service recognises. The
    `.en.srt` names English; a subtitle in a `Subs` folder, an `.ass` beside the video and a
    partial subtitle left by an interrupted run are no namings of this video at all. None of
    them is Chinese to convert, so the job fails saying so and writes nothing."""
    for path in (f"{ARRIVAL}.en.srt", f"{os.path.dirname(ARRIVAL)}/Subs/Arrival.cht.srt",
                 f"{ARRIVAL}.cht.ass", f"{ARRIVAL}.zh-TW.srt.partial"):
        titles_with_streams(library.http, "m1", jellyfin_subtitle_stream(path, lang="zho"))

    convert(library)

    assert job_view(library) == ("failed", "No Chinese subtitle beside Arrival.mkv to convert")
    assert not (library.movie / "Arrival.zh-TW.srt").exists()


def test_an_ambiguous_sidecar_holding_simplified_text_is_converted_with_taiwan_vocabulary(library):
    """Criterion 1: a `.zho.srt` says "Chinese" and no more, so the file's own text decides. This
    one holds Simplified text, and it gets both glyph and vocabulary conversion - 鼠标 and 软件
    come out as 滑鼠 and 軟體 - exactly as a sidecar spelled `.zh-CN.srt` would."""
    a_chinese_sidecar(library, "zho", SIMPLIFIED_CUES)

    convert(library)

    assert job_view(library) == (
        "done", "Wrote Arrival.zh-TW.srt from Arrival.zho.srt with OpenCC s2twp, read as utf-8-sig")
    assert cues_of(library.movie / "Arrival.zh-TW.srt") == list(SIMPLIFIED_AS_S2TWP)


def test_an_ambiguous_sidecar_holding_traditional_text_keeps_its_taiwan_wording(library):
    """Criterion 2, and the regression the whole routing exists for: a `.zho.srt` holding
    Traditional text is normalised with t2tw and nothing else. Measured against OpenCC 0.1.7,
    a Simplified mode rewrites the correct Taiwan term 游標 (cursor) to 遊標 - s2twp and s2t
    both do - so an implementation that fed every Chinese source to the Simplified mode would
    pass the test above and quietly degrade this subtitle. 游標 survives."""
    a_chinese_sidecar(library, "zho", TRADITIONAL_CUES)

    convert(library)

    assert job_view(library) == (
        "done", "Wrote Arrival.zh-TW.srt from Arrival.zho.srt with OpenCC t2tw, read as utf-8-sig")
    assert cues_of(library.movie / "Arrival.zh-TW.srt") == list(TRADITIONAL_AS_T2TW)
    assert "游標" in (library.movie / "Arrival.zh-TW.srt").read_text(encoding="utf-8")


# A Chinese sidecar short enough that the measurement cannot be trusted. 群峰 and 秘密 are
# ordinary correct Traditional spellings, yet the character-level mapping rewrites 群 to 羣, 峰 to
# 峯 and 秘 to 祕, so this Traditional file scores 3 of 7 CJK characters - over
# SIMPLIFIED_TEXT_RATIO - and a measurement with no length floor reads it as Simplified.
SHORT_TRADITIONAL_CUES = ("群峰", "秘密", "在那裡")
# The mirror: Simplified text short enough to score under the ratio (1 of 9, 们) and so read as
# Traditional, which routes it to t2tw and publishes it still Simplified.
SHORT_SIMPLIFIED_CUES = ("你好", "我们走", "是的", "不要")


# Correct Traditional text dense in Taiwanese place names, long enough to be measured: 57 CJK
# characters, 20 of them 台. The character-level mapping rewrites 台 to 臺 - a Traditional
# variant of a Traditional character - so counting it as Simplified evidence scores this file
# 0.351 and routes a Taipei station announcement to the mainland conversion. Measured in this
# container; 0.000 once 台 is excluded, and t2tw leaves every cue of it exactly as it is.
TRADITIONAL_PLACE_NAME_CUES = ("台北 台中 台南 台東 台灣", "台鐵 台電 台塑 台南 台中",
                               "台北 台南 台灣 台中 台東", "台北市 台中市 台南市",
                               "台灣高鐵 台鐵售票口", "出口在右邊 南下列車")
# The same thing for the other character the mapping misfires on: 51 CJK characters, 16 of them
# 游, which s2t and s2twp rewrite to 遊. 游泳, 上游, 下游 and 游標 are all correct Taiwan
# spellings. Scores 0.314 with 游 counted and 0.000 without, measured in this container.
TRADITIONAL_CURSOR_AND_RIVER_CUES = ("游泳池 上游 下游 游標", "游移 游牧 游離 游泳",
                                     "上游 下游 游標 游泳", "游牧民族 游泳比賽",
                                     "河的上游有魚 下游沒有", "水很深 不要下去玩")


def test_an_ambiguous_sidecar_dense_in_taiwanese_place_names_keeps_its_own_spellings(library):
    """台北, 台中 and 台灣 are the everyday Taiwan spellings, yet a character-level
    Simplified-to-Traditional mapping rewrites 台 to 臺, so a correct Traditional file dense in
    place names accumulates "Simplified" evidence and used to be measured as mainland Chinese
    and published as 臺北. 台 is not evidence of anything - it is a Traditional character s2t
    rewrites to another Traditional variant - so the file is measured as Traditional, normalised
    with t2tw, and every spelling the operator's subtitle was written with survives."""
    a_chinese_sidecar(library, "zho", TRADITIONAL_PLACE_NAME_CUES)

    convert(library)

    assert job_view(library) == (
        "done", "Wrote Arrival.zh-TW.srt from Arrival.zho.srt with OpenCC t2tw, read as utf-8-sig")
    assert cues_of(library.movie / "Arrival.zh-TW.srt") == list(TRADITIONAL_PLACE_NAME_CUES)


def test_an_ambiguous_sidecar_dense_in_the_taiwan_cursor_character_keeps_it(library):
    """The second of the two characters the mapping misfires on, and the one the Traditional
    route exists for: 游 is the correct Taiwan spelling in 游泳, 上游, 下游 and 游標, and s2twp
    rewrites it to 遊. A river documentary's subtitle is dense in it, so counting it as
    Simplified evidence measures this correct Traditional file as mainland Chinese and publishes
    遊標 and 遊牧. It is not evidence: the file is normalised with t2tw and every 游 survives."""
    a_chinese_sidecar(library, "zho", TRADITIONAL_CURSOR_AND_RIVER_CUES)

    convert(library)

    assert job_view(library) == (
        "done", "Wrote Arrival.zh-TW.srt from Arrival.zho.srt with OpenCC t2tw, read as utf-8-sig")
    assert cues_of(library.movie / "Arrival.zh-TW.srt") == list(TRADITIONAL_CURSOR_AND_RIVER_CUES)


# Ordinary correct Traditional prose that happens to be dense in other characters the
# character-level mapping rewrites to a second Traditional variant: 群, 峰, 床, 秘, 里 and 占 are
# the standard Taiwan spellings, and s2t maps them to 羣, 峯, 牀, 祕, 裏 and 佔. 58 CJK
# characters, 11 of them such a character: a share of 0.190, measured in this container. It is
# under SIMPLIFIED_TEXT_RATIO and over the 0.15 that used to be there, which is the margin that
# number exists for - 台 and 游 are the two misfires anyone has named, not the only ones.
TRADITIONAL_VARIANT_DENSE_CUES = ("山峰上的那群人還在睡床邊", "這是個秘密不能告訴任何人",
                                  "從這裡到山峰頂端還有三公里", "一群登山客占據了整個床位",
                                  "秘書說峰頂的風很大")
# Ordinary Simplified prose written mostly in characters both scripts share, which is the other
# edge of the same number: 57 CJK characters, 18 of them Simplified-only, a share of 0.316. A
# threshold raised past that would read this file as Traditional, hand it to t2tw, and publish it
# still Simplified as the operator's `zh-TW` sidecar reported `done`. Measured in this container.
SCRIPT_NEUTRAL_SIMPLIFIED_CUES = ("我们明天早上八点在那家饭店门口见面", "他说这件事情已经过去很久了",
                                  "你如果有时间就先去看看里面的东西", "外面下着雨记得关门带伞")


def test_an_ambiguous_traditional_sidecar_dense_in_other_variants_reads_as_traditional(library):
    """台 and 游 are the two misfires that have been identified, not the only ones the mapping
    has: 群, 峰, 床, 秘, 里 and 占 are ordinary correct Taiwan spellings that s2t rewrites too.
    This correct Traditional file scores 0.190 on them, so the threshold has to leave room above
    the zero a clean Traditional file scores. It is read as Traditional and normalised with
    t2tw, which leaves 占據 alone; the Simplified route would have published 佔據."""
    a_chinese_sidecar(library, "zho", TRADITIONAL_VARIANT_DENSE_CUES)

    convert(library)

    assert job_view(library) == (
        "done", "Wrote Arrival.zh-TW.srt from Arrival.zho.srt with OpenCC t2tw, read as utf-8-sig")
    assert cues_of(library.movie / "Arrival.zh-TW.srt") == list(TRADITIONAL_VARIANT_DENSE_CUES)


def test_an_ambiguous_simplified_sidecar_written_in_shared_characters_is_still_converted(library):
    """The threshold's other edge, and the failure that is silent: Simplified prose written
    mostly in characters both scripts share scores 0.316, so a threshold raised much further
    would read this file as Traditional, hand it to t2tw - which leaves Simplified text
    Simplified - and publish it as the operator's `zh-TW` sidecar with `done` beside it. It is
    measured as Simplified and converted, 门口 coming out as 門口."""
    a_chinese_sidecar(library, "zho", SCRIPT_NEUTRAL_SIMPLIFIED_CUES)

    convert(library)

    assert job_view(library) == (
        "done", "Wrote Arrival.zh-TW.srt from Arrival.zho.srt with OpenCC s2twp, read as utf-8-sig")
    written = (library.movie / "Arrival.zh-TW.srt").read_text(encoding="utf-8")
    assert "門口" in written and "門口見面" in written, written


def test_an_ambiguous_sidecar_too_short_to_measure_is_refused_rather_than_guessed(library):
    """Criterion 11 and 36: the measurement is only decisive per file, and this file is three
    cues of ordinary Traditional Chinese - 群峰, 秘密, 在那裡 - whose 群, 峰 and 秘 the
    character-level mapping rewrites anyway, so measuring it reads Simplified and s2twp would
    publish 羣峯. A name that says only "Chinese" over too little text is not guessed at: the
    job fails naming the file, writes nothing, and tells the operator to name the script in the
    filename, which is the route that decides without measuring anything."""
    a_chinese_sidecar(library, "zho", SHORT_TRADITIONAL_CUES)

    convert(library)

    status, message = job_view(library)
    assert status == "failed"
    assert message == ("Arrival.zho.srt is too short to tell Traditional from Simplified: name "
                       "the script in its filename (e.g. .zh-CN.srt or .cht.srt) and convert "
                       "it again")
    assert folder_view(library.movie) == ["Arrival.en.srt", "Arrival.mkv", "Arrival.zho.srt"]
    assert statuses(library)["Arrival"][0] == "missing"


# A Chinese sidecar holding no CJK character at all: a signs-and-songs track is mostly Latin
# text, and such a file is short of MIN_CJK_FOR_MEASUREMENT without being ambiguous at all.
NO_CJK_CUES = ("[RADIO CHATTER]", "- OK?", "1984")


def test_an_ambiguous_sidecar_with_no_chinese_characters_is_still_converted(library):
    """A `.zho.srt` holding no CJK character - a signs-and-songs track - has nothing to measure
    and nothing to get wrong: t2tw is provably a no-op on such text, so the job normalises it
    and publishes it rather than refusing a file it cannot misroute. Only a file that holds
    Chinese the measurement cannot be trusted on is refused."""
    a_chinese_sidecar(library, "zho", NO_CJK_CUES)

    convert(library)

    assert job_view(library) == (
        "done", "Wrote Arrival.zh-TW.srt from Arrival.zho.srt with OpenCC t2tw, read as utf-8-sig")
    assert cues_of(library.movie / "Arrival.zh-TW.srt") == list(NO_CJK_CUES)


def test_a_short_ambiguous_sidecar_is_never_published_still_simplified(library):
    """Criterion 25, the silent half of the same defect: four short cues of Simplified text
    score 1 of 9 CJK characters, under SIMPLIFIED_TEXT_RATIO, so a measurement with no length
    floor reads them as Traditional and t2tw leaves every one of them alone. That would publish
    a still-Simplified file as the operator's `zh-TW` sidecar and report `done`. The job refuses
    instead, so the badge keeps meaning what it meant."""
    a_chinese_sidecar(library, "zho", SHORT_SIMPLIFIED_CUES)

    convert(library)

    assert job_view(library)[0] == "failed"
    assert not (library.movie / "Arrival.zh-TW.srt").exists()
    assert statuses(library)["Arrival"][0] == "missing"


def test_two_sidecars_with_the_same_ambiguous_name_are_routed_by_their_own_text(library):
    """Criterion 3: Arrival and the first Severance episode each carry a sidecar spelled
    `.zho.srt`, so their names say exactly the same thing and only their text differs. Arrival's
    holds Simplified text and is given the vocabulary conversion; the episode's holds Traditional
    text and is only normalised, keeping its 游標. Nothing but the measured text could have told
    the two apart."""
    a_chinese_sidecar(library, "zho", SIMPLIFIED_CUES)
    a_chinese_sidecar(library, "zho", TRADITIONAL_CUES, item_id="e1")

    queue(library, op="convert", items=[{"kind": "movie", "id": "m1"},
                                        {"kind": "episode", "id": "e1", "show_id": "s1"}])
    run_all()

    assert finished_jobs(library) == [
        ("done", "Wrote Arrival.zh-TW.srt from Arrival.zho.srt with OpenCC s2twp, "
                 "read as utf-8-sig"),
        ("done", "Wrote S01E01.zh-TW.srt from S01E01.zho.srt with OpenCC t2tw, read as utf-8-sig")]
    assert cues_of(library.movie / "Arrival.zh-TW.srt") == list(SIMPLIFIED_AS_S2TWP)
    assert cues_of(library.show / "S01E01.zh-TW.srt") == list(TRADITIONAL_CUES)


def test_a_movie_whose_only_chinese_sidecar_is_ambiguous_goes_from_missing_to_done(library):
    """Criterion 5, the reported title end to end: the Chinese text is on disk under a name the
    badge rule does not accept - `.zho.srt` and nothing else - so the title badges missing, and
    one convert job writes the `.zh-TW.srt` the badge was waiting for and turns it done."""
    a_chinese_sidecar(library, "zho", SIMPLIFIED_CUES)

    assert statuses(library)["Arrival"][0] == "missing"

    convert(library)

    assert statuses(library)["Arrival"][0] == "done"
    assert cues_of(library.movie / "Arrival.zh-TW.srt") == list(SIMPLIFIED_AS_S2TWP)


def test_a_sidecar_whose_name_says_its_script_is_not_re_read_from_its_text(library):
    """The text is read only when the name says nothing. A `.cht.srt` says Traditional, so it is
    normalised with t2tw even though its text would measure as Simplified: the one alias table
    the project keeps is trusted where it speaks, and only `zh`, `chi` and `zho` fall through to
    a reading of the file."""
    a_chinese_sidecar(library, "cht", SIMPLIFIED_CUES)

    convert(library)

    assert job_view(library) == (
        "done", "Wrote Arrival.zh-TW.srt from Arrival.cht.srt with OpenCC t2tw, read as utf-8-sig")


def test_a_gb18030_source_is_converted_and_the_finished_job_names_the_encoding(library):
    """A hand-filled Chinese library holds plenty of sidecars that are not utf-8 at all, and a
    GB18030 `.zh-CN.srt` is the commonest of them. It is read with the encoding that decodes it
    and converted like any other source, and the finished job names that encoding beside the
    file and the mode - because gb18030 and big5 each decode the other's bytes into wrong
    characters without failing, so which one was used has to be visible to the operator."""
    a_chinese_sidecar(library, "zh-CN", SIMPLIFIED_CUES).write_bytes(
        srt_of(SIMPLIFIED_CUES).encode("gb18030"))

    convert(library)

    assert job_view(library) == (
        "done", "Wrote Arrival.zh-TW.srt from Arrival.zh-CN.srt with OpenCC s2twp, "
                "read as gb18030")
    assert cues_of(library.movie / "Arrival.zh-TW.srt") == list(SIMPLIFIED_AS_S2TWP)


def test_a_big5_traditional_sidecar_is_read_as_big5_and_not_as_gb18030(library):
    """Big5 is the other encoding a Taiwanese library is full of, and trying the two legacy
    encodings in a fixed order cannot find it: measured here, every byte pair Big5 uses is also
    a valid gb18030 pair, so gb18030 offered this file first decodes it into nonsense without
    failing and big5 is never reached. The sidecar's name says Traditional, which says which of
    the two it is, so Big5 is tried first: the cues come back as the Traditional text they were
    written as, 游標 and all, and the job names big5 as what it read."""
    a_chinese_sidecar(library, "cht", TRADITIONAL_CUES).write_bytes(
        srt_of(TRADITIONAL_CUES).encode("big5"))

    convert(library)

    assert job_view(library) == (
        "done", "Wrote Arrival.zh-TW.srt from Arrival.cht.srt with OpenCC t2tw, read as big5")
    assert cues_of(library.movie / "Arrival.zh-TW.srt") == list(TRADITIONAL_AS_T2TW)
    assert "游標" in (library.movie / "Arrival.zh-TW.srt").read_text(encoding="utf-8")


def test_an_ambiguous_big5_source_is_not_published_as_gb18030_mojibake(library):
    """gb18030 is tried first on a name that says only "Chinese", and it decodes Big5 bytes into
    wrong characters rather than failing: measured here, the Big5 bytes of 我用滑鼠和軟體打開這個檔案
    come out of gb18030 as иノ菲公㎝硁砰ゴ秨硂郎, which holds no NUL and which pysubs2 parses
    happily, because an SRT only needs its ASCII timing lines to parse. "It decoded" is therefore
    no evidence at all, and that reading used to be published as the operator's subtitle. A
    reading is judged by what it produced: Cyrillic и, katakana ノ and private-use characters are
    not Chinese subtitle text, so gb18030 is rejected here and big5 - the next candidate - reads
    the file as what it is."""
    a_chinese_sidecar(library, "zho", TRADITIONAL_CUES).write_bytes(
        srt_of(TRADITIONAL_CUES).encode("big5"))

    convert(library)

    assert job_view(library) == (
        "done", "Wrote Arrival.zh-TW.srt from Arrival.zho.srt with OpenCC t2tw, read as big5")
    assert cues_of(library.movie / "Arrival.zh-TW.srt") == list(TRADITIONAL_AS_T2TW)


# Simplified cues whose GB18030 bytes big5 decodes without raising: 今天 becomes 踏毞 there and
# 气 the katakana ァ, so a `.cht.srt` - a name that declares Traditional and so offers the file
# to big5 first - used to be published as that. Measured in this container.
GB18030_CUES_BIG5_MIS_DECODES = ("今天天气很好", "国家机器坏了") * 3


def test_a_gb18030_source_named_traditional_is_not_published_as_big5_mojibake(library):
    """The mirror of the test above, and the second half of the same regression: a name that says
    Traditional offers the file to big5 first, and big5 decodes these GB18030 bytes into 踏毞毞ァ竭疑
    without failing - no NUL, parses fine, published as the operator's subtitle. The katakana ァ
    is the tell: a Chinese subtitle has no reason to carry it. big5 is rejected, gb18030 reads the
    file, and the job names gb18030 as what it read. The conversion is still t2tw, because the
    name says Traditional and a name that says its script is not second-guessed from the text."""
    a_chinese_sidecar(library, "cht", GB18030_CUES_BIG5_MIS_DECODES).write_bytes(
        srt_of(GB18030_CUES_BIG5_MIS_DECODES).encode("gb18030"))

    convert(library)

    assert job_view(library) == (
        "done", "Wrote Arrival.zh-TW.srt from Arrival.cht.srt with OpenCC t2tw, read as gb18030")
    assert cues_of(library.movie / "Arrival.zh-TW.srt") == list(GB18030_CUES_BIG5_MIS_DECODES)


# A Japanese subtitle somebody mis-named as Chinese, written in EUC-JP: the file that has no
# right reading at all among the encodings a Chinese source is offered. utf-8 raises on it,
# gb18030 turns it into 93% non-Chinese characters, and big5 into 6.5% - over
# main.IMPLAUSIBLE_SCRIPT_RATIO either way. Measured in this container.
EUC_JP_CUES = ("コンピューターのマウスとソフトウェア", "ファイルをひらいてください") * 3


def test_a_source_no_encoding_reads_plausibly_fails_and_publishes_nothing(library):
    """The other half of judging a reading by what it produced: when every candidate produces
    something no Chinese subtitle would be written with, there is no reading to prefer and the
    job writes nothing. gb18030 decodes this EUC-JP file without raising and pysubs2 parses what
    it makes of it, so the old ladder would have published it; the operator gets a named failure
    and their media folder is left exactly as it was."""
    a_chinese_sidecar(library, "zh-CN", EUC_JP_CUES).write_bytes(
        srt_of(EUC_JP_CUES).encode("euc_jp"))

    convert(library)

    assert job_view(library) == (
        "failed", "Could not convert Arrival.zh-CN.srt: not readable as a subtitle in "
                  "utf-8-sig, gb18030, big5")
    assert folder_view(library.movie) == ["Arrival.en.srt", "Arrival.mkv", "Arrival.zh-CN.srt"]


def test_a_source_holding_a_nul_byte_is_refused_rather_than_published_with_it(library):
    """A NUL byte is valid utf-8 and pysubs2 carries it through a cue, so a source that holds
    one used to be published with it - a subtitle nothing can display, written into the media
    folder and reported `done`. No `.srt` holds a NUL, so text holding one is not this file read
    correctly, whatever decoded it: that reading is rejected, and a file no reading can read is
    a clean failure that writes nothing."""
    path = a_chinese_sidecar(library, "zh-CN", SIMPLIFIED_CUES)
    path.write_bytes(srt_of(SIMPLIFIED_CUES).replace("请", "请\x00").encode("utf-8"))

    convert(library)

    status, message = job_view(library)
    assert status == "failed"
    assert message.startswith("Could not convert Arrival.zh-CN.srt:"), message
    assert folder_view(library.movie) == ["Arrival.en.srt", "Arrival.mkv", "Arrival.zh-CN.srt"]


def test_a_utf_16_source_with_a_byte_order_mark_is_converted_and_named_utf_16(library):
    """A UTF-16 `.srt` with a byte order mark in front of it is a real subtitle a Windows tool
    wrote, and the mark says so outright. It is read as UTF-16 rather than offered to encodings
    that can only mangle it, so the operator's file converts like any other and the job names
    utf-16 as what it read."""
    for encoding in ("utf-16-le", "utf-16-be"):      # both byte orders, each behind its own mark
        bom = b"\xff\xfe" if encoding == "utf-16-le" else b"\xfe\xff"
        a_chinese_sidecar(library, "zh-CN", SIMPLIFIED_CUES).write_bytes(
            bom + srt_of(SIMPLIFIED_CUES).encode(encoding))
        library.client.delete("/jobs/finished")

        convert(library, overwrite=True)

        assert job_view(library) == (
            "done", "Wrote Arrival.zh-TW.srt from Arrival.zh-CN.srt with OpenCC s2twp, "
                    "read as utf-16"), encoding
        assert cues_of(library.movie / "Arrival.zh-TW.srt") == list(SIMPLIFIED_AS_S2TWP)


def no_published_subtitle_holds_nul(folder) -> bool:
    """Whether every `.zh-TW.srt` in this folder is free of NUL bytes. No `.srt` a player can
    read holds one, so a NUL in a file this job published means a mis-decoded source was
    written into the operator's media folder as their subtitle."""
    return all(b"\x00" not in path.read_bytes()
               for path in folder.iterdir() if path.name.endswith(".zh-TW.srt"))


# Cues whose UTF-16LE bytes gb18030 decodes without raising: the half of BOM-less UTF-16 that
# a fixed encoding order cannot catch. Every ASCII character of an SRT - its cue numbers and
# timestamps - becomes a byte pair ending in 0x00 there, and gb18030 has no 0x00 trail byte, so
# whatever gb18030 makes of such a file is riddled with NUL.
GB18030_DECODABLE_UTF16_CUES = ("你好世界", "你好世界")


def test_a_bom_less_utf_16_source_is_refused_instead_of_published_as_nonsense(library):
    """UTF-16LE with no byte order mark is what several Windows subtitle tools write, and it is
    the encoding that shows why "the first encoding that does not raise" is not a safe test:
    gb18030 decodes these bytes without failing, into text riddled with NUL. No `.srt` holds a
    NUL, so that reading is rejected rather than converted, and when no reading of the file
    yields a subtitle the job fails with the reason named and writes nothing - the clean failure
    an unreadable file is owed, never a guess published into the media folder."""
    a_chinese_sidecar(library, "zh-CN", GB18030_DECODABLE_UTF16_CUES).write_bytes(
        srt_of(GB18030_DECODABLE_UTF16_CUES).encode("utf-16-le"))

    convert(library)

    status, message = job_view(library)
    assert status == "failed"
    assert message.startswith("Could not convert Arrival.zh-CN.srt:"), message
    assert folder_view(library.movie) == ["Arrival.en.srt", "Arrival.mkv", "Arrival.zh-CN.srt"]
    assert no_published_subtitle_holds_nul(library.movie)


def test_a_listed_source_that_is_not_on_disk_fails_cleanly(library):
    """A source has to exist twice over: Jellyfin listed it, and the file holds real bytes. A
    library scanned before someone deleted the file has the first and not the second, and the
    job says which file it could not read instead of writing a broken sidecar."""
    a_chinese_sidecar(library, "zh-CN", SIMPLIFIED_CUES, on_disk=False)

    convert(library)

    status, message = job_view(library)
    assert status == "failed"
    assert message.startswith("Could not convert Arrival.zh-CN.srt:"), message
    assert sorted(p.name for p in library.movie.iterdir()) == ["Arrival.en.srt", "Arrival.mkv"]


def test_an_interrupted_conversion_leaves_no_zh_tw_sidecar_behind(library, monkeypatch):
    """Criterion 12: the conversion is written to a partial subtitle (GLOSSARY) and only a
    complete one is renamed into place, so a run that dies before the rename leaves no
    `zh-TW.srt` for a badge or the next job to mistake for a real subtitle. The badge still
    answers missing."""
    a_chinese_sidecar(library, "zh-CN", SIMPLIFIED_CUES)
    monkeypatch.setattr(main.os, "replace",
                        lambda *args: (_ for _ in ()).throw(OSError("the run died here")))

    convert(library)

    status, message = job_view(library)
    assert (status, message) == ("failed", "Could not convert Arrival.zh-CN.srt: the run died here")
    assert sorted(p.name for p in library.movie.iterdir()) == [
        "Arrival.en.srt", "Arrival.mkv", "Arrival.zh-CN.srt"], "a partial was left behind"
    assert statuses(library)["Arrival"][0] == "missing"


def test_a_sidecar_whose_spelling_says_its_script_beats_one_that_says_only_chinese(library):
    """A library part way through a rename holds both a `.chi.srt` and a `.zh-CN.srt`. The name
    that says which script it is wins, the same precedence a benchmark pair's sides follow, so
    the job reads the file it can convert correctly instead of refusing the title for want of a
    text reading it cannot do yet."""
    a_chinese_sidecar(library, "chi", SIMPLIFIED_CUES)
    a_chinese_sidecar(library, "zh-CN", SIMPLIFIED_CUES)

    convert(library)

    assert job_view(library) == (
        "done", "Wrote Arrival.zh-TW.srt from Arrival.zh-CN.srt with OpenCC s2twp, "
                "read as utf-8-sig")
    assert cues_of(library.movie / "Arrival.zh-TW.srt") == list(SIMPLIFIED_AS_S2TWP)


def test_an_existing_zh_tw_sidecar_is_never_its_own_convert_source(library):
    """Criterion 1: a `.zh-TW.srt` already there is the operator's own subtitle - possibly a
    translation they paid for - so converting a whole library cannot clobber it. The job is
    skipped naming that file, writes nothing, and never reads it as its own source."""
    before = a_chinese_sidecar(library, "zh-TW", TRADITIONAL_CUES).read_bytes()

    convert(library)

    assert job_view(library) == ("skipped", "Arrival.zh-TW.srt already exists")
    assert (library.movie / "Arrival.zh-TW.srt").read_bytes() == before
    assert folder_view(library.movie) == ["Arrival.en.srt", "Arrival.mkv", "Arrival.zh-TW.srt"]


def refreshes_of(lib) -> list:
    """Every item the media server was asked to rescan, in order."""
    return [c["path"] for c in lib.http.calls if c["method"] == "POST" and c["path"].endswith("/Refresh")]


def test_a_skipped_convert_job_still_asks_the_media_server_to_rescan_the_item(library):
    """Criterion 2: the `.zh-TW.srt` is there but the media server may never have listed it -
    which is exactly how a title an operator already converted keeps badging missing. A skipped
    convert job asks for the rescan for the same reason a skipped translate job does."""
    a_chinese_sidecar(library, "zh-TW", TRADITIONAL_CUES)

    convert(library)

    assert job_view(library)[0] == "skipped"
    assert refreshes_of(library) == ["/Items/m1/Refresh"]


def test_a_convert_job_queued_with_overwrite_replaces_the_existing_sidecar(library):
    """Criterion 3: the operator asked for the conversion to be redone, so the `.zh-TW.srt`
    they are unhappy with is replaced from the Chinese source that is still beside the video
    instead of the job being skipped."""
    a_chinese_sidecar(library, "zh-CN", SIMPLIFIED_CUES)
    (library.movie / "Arrival.zh-TW.srt").write_text(srt_of(("a conversion gone wrong", "x")),
                                                     encoding="utf-8")

    convert(library, overwrite=True)

    assert job_view(library) == (
        "done", "Wrote Arrival.zh-TW.srt from Arrival.zh-CN.srt with OpenCC s2twp, "
                "read as utf-8-sig")
    assert cues_of(library.movie / "Arrival.zh-TW.srt") == list(SIMPLIFIED_AS_S2TWP)


# The two cues a signs-and-songs sidecar holds, against the hundreds a full translation does.
SIGNS_CUES = SIMPLIFIED_CUES[:2]


def a_full_translation(path, cues: int = 400) -> bytes:
    """A `.zh-TW.srt` holding `cues` cues, written where a translate job would have left it:
    what the operator paid a model for. Returns its bytes, so a test can see them unchanged."""
    def stamp(index, ms):
        return f"00:{index // 60:02d}:{index % 60:02d},{ms:03d}"
    blocks = [f"{index}\n{stamp(index, 0)} --> {stamp(index, 900)}\n翻譯的第{index}句\n"
              for index in range(1, cues + 1)]
    path.write_text("\n".join(blocks), encoding="utf-8")
    return path.read_bytes()


def test_overwrite_refuses_to_replace_a_full_translation_with_a_handful_of_cues(library):
    """Criterion 14 is an option to redo a conversion, not a licence to destroy a translation.
    Arrival has a 400-cue `.zh-TW.srt` from a model and a 2-cue signs sidecar beside it, and one
    overwrite request would publish those 2 cues over the 400 and report `done`. The job refuses
    instead: it writes nothing, leaves the file byte-identical, and names both cue counts so the
    operator can see what it protected them from."""
    a_chinese_sidecar(library, "zh-CN", SIGNS_CUES)
    before = a_full_translation(library.movie / "Arrival.zh-TW.srt")

    convert(library, overwrite=True)

    assert job_view(library) == (
        "failed", "Refusing to overwrite Arrival.zh-TW.srt: it holds 400 cues and converting "
                  "Arrival.zh-CN.srt would write only 2")
    assert (library.movie / "Arrival.zh-TW.srt").read_bytes() == before
    assert folder_view(library.movie) == [
        "Arrival.en.srt", "Arrival.mkv", "Arrival.zh-CN.srt", "Arrival.zh-TW.srt"]


def test_overwrite_still_replaces_a_sidecar_the_conversion_is_only_a_little_smaller_than(library):
    """The guard protects a translation from being replaced by something that is not it, and
    nothing else: a redone conversion that comes out somewhat shorter than the file it replaces
    - 6 cues over 10, because a subtitle legitimately loses a cue or two between sources - is
    the operator's own overwrite doing exactly what they asked, and goes through."""
    a_chinese_sidecar(library, "zh-CN", SIMPLIFIED_CUES)
    a_full_translation(library.movie / "Arrival.zh-TW.srt", cues=10)

    convert(library, overwrite=True)

    assert job_view(library) == (
        "done", "Wrote Arrival.zh-TW.srt from Arrival.zh-CN.srt with OpenCC s2twp, "
                "read as utf-8-sig")
    assert cues_of(library.movie / "Arrival.zh-TW.srt") == list(SIMPLIFIED_AS_S2TWP)


def test_overwrite_repairs_an_existing_sidecar_that_cannot_be_read_at_all(library):
    """Repairing a broken `zh-TW.srt` is the canonical reason to ask for an overwrite, and the
    cue-count guard used to make it impossible: it read the existing file through the same
    ladder a source goes through, and a 0-byte sidecar is no subtitle, so the job failed - and
    blamed the source, which was perfectly readable. A file that cannot be read holds no cues to
    protect, so there is nothing for the guard to weigh and the overwrite goes through."""
    a_chinese_sidecar(library, "zh-CN", SIMPLIFIED_CUES)
    (library.movie / "Arrival.zh-TW.srt").write_bytes(b"")

    convert(library, overwrite=True)

    assert job_view(library) == (
        "done", "Wrote Arrival.zh-TW.srt from Arrival.zh-CN.srt with OpenCC s2twp, "
                "read as utf-8-sig")
    assert cues_of(library.movie / "Arrival.zh-TW.srt") == list(SIMPLIFIED_AS_S2TWP)


def test_a_translation_landing_while_the_conversion_runs_is_not_clobbered(library, monkeypatch):
    """The media folder is not this service's alone: Bazarr, the operator and another instance of
    this service all write into it. Here the `zh-TW.srt` is absent when the job starts - so no
    skip, no overwrite asked for - and a 400-cue translation lands in it while the conversion is
    running. The guard that protects a translation from being replaced by something that is not
    it has to be decided from the folder as it is when the rename happens, not from how it looked
    before the source was even chosen, or this 6-cue conversion is renamed straight over it."""
    a_chinese_sidecar(library, "zh-CN", SIMPLIFIED_CUES)
    real_convert = main._convert_subtitle
    before = None

    def convert_and_let_another_writer_in(*args, **kwargs):
        nonlocal before
        before = a_full_translation(library.movie / "Arrival.zh-TW.srt")
        return real_convert(*args, **kwargs)

    monkeypatch.setattr(main, "_convert_subtitle", convert_and_let_another_writer_in)

    convert(library)

    assert job_view(library) == (
        "failed", "Refusing to overwrite Arrival.zh-TW.srt: it holds 400 cues and converting "
                  "Arrival.zh-CN.srt would write only 6")
    assert (library.movie / "Arrival.zh-TW.srt").read_bytes() == before


def test_a_sidecar_deleted_while_the_conversion_runs_is_still_written(library, monkeypatch):
    """The converse of the race above, and the reason the guard is decided from a fresh look
    rather than from a second flag: the `zh-TW.srt` the overwrite was asked for is gone by the
    time the conversion finishes - the operator deleted it, or another writer moved it - so there
    is nothing left to protect and the conversion is published instead of the job failing over a
    file that is no longer in anyone's way."""
    a_chinese_sidecar(library, "zh-CN", SIMPLIFIED_CUES)
    a_full_translation(library.movie / "Arrival.zh-TW.srt")
    real_convert = main._convert_subtitle

    def convert_and_let_another_writer_delete_it(*args, **kwargs):
        (library.movie / "Arrival.zh-TW.srt").unlink()
        return real_convert(*args, **kwargs)

    monkeypatch.setattr(main, "_convert_subtitle", convert_and_let_another_writer_delete_it)

    convert(library, overwrite=True)

    assert job_view(library) == (
        "done", "Wrote Arrival.zh-TW.srt from Arrival.zh-CN.srt with OpenCC s2twp, "
                "read as utf-8-sig")
    assert cues_of(library.movie / "Arrival.zh-TW.srt") == list(SIMPLIFIED_AS_S2TWP)


def test_a_convert_job_on_a_title_whose_video_file_is_missing_fails(library):
    """Criterion 7: the media server lists a file that is no longer on the media folder - a
    stale scan, or a mount that came back empty. The job fails the way a translate job on the
    same title does, and writes no sidecar beside a video that is not there."""
    a_chinese_sidecar(library, "zh-CN", SIMPLIFIED_CUES)
    (library.movie / "Arrival.mkv").unlink()

    convert(library)

    assert job_view(library) == ("failed", "Video file not found")
    assert not (library.movie / "Arrival.zh-TW.srt").exists()


def test_a_source_that_cannot_be_parsed_fails_and_leaves_no_partial_behind(library):
    """Criterion 6: a corrupt Chinese sidecar is no subtitle at all, so the job says which file
    it could not convert and the title's folder is left exactly as it was - no `zh-TW.srt` for a
    badge to mistake for a real subtitle, and no partial subtitle (GLOSSARY) either."""
    a_chinese_sidecar(library, "zh-CN", SIMPLIFIED_CUES)
    (library.movie / "Arrival.zh-CN.srt").write_text("this is not a subtitle at all", encoding="utf-8")

    convert(library)

    assert job_view(library) == (
        "failed", "Could not convert Arrival.zh-CN.srt: not readable as a subtitle in "
                  "utf-8-sig, gb18030, big5")
    assert folder_view(library.movie) == ["Arrival.en.srt", "Arrival.mkv", "Arrival.zh-CN.srt"]
    assert statuses(library)["Arrival"][0] == "missing"


def test_a_file_outside_the_path_map_is_unmapped_and_a_title_with_no_file_unavailable(library):
    """Criterion 8: convert reports the two titles no op can touch exactly as every other op
    reports them. Elsewhere's file is outside the path map, so it is unmapped; the season 2
    episode has no file at all, so it is unavailable. Neither queues a job."""
    answer = queue(library, op="convert", items=[{"kind": "movie", "id": "m2"},
                                                 {"kind": "episode", "id": "e3", "show_id": "s1"}])
    run_all()

    assert (answer["created"], answer["unmapped"], answer["unavailable"]) == (
        0, ["Elsewhere"], ["Severance S02E01"])
    assert library.client.get("/jobs").json()["jobs"] == []


def test_a_convert_job_waiting_on_a_stalled_media_folder_holds_no_page(media_stall, library):
    """Criterion 9: a convert job reads and writes its subtitle in the media pool, so a hard
    mount that stops answering holds that job's thread and nothing else. The source is read
    through a file open, so the stall holds the opens only and lets the job get as far as its
    subtitle: the library page still answers its badges and the job queue still lists, on an
    event loop the job never touched."""
    a_chinese_sidecar(library, "zh-CN", SIMPLIFIED_CUES)

    async def scenario():
        async with asgi_client() as client:
            created = await request_within(client, "POST", "/jobs",
                                           json={"server": "jellyfin", "op": "convert",
                                                 "items": [{"kind": "movie", "id": "m1"}]})
            assert created.status_code == 200, created.text

            media_stall.stall(checks=False)      # let the job reach the subtitle it reads
            job = asyncio.create_task(main.run_next_job())
            await backend_answers_while(client, media_stall, job,
                                        paths=("/library/jellyfin", "/jobs", "/config"))

            media_stall.release()
            assert await asyncio.wait_for(job, REQUEST_DEADLINE_SECONDS) is True
            return (await request_within(client, "GET", "/jobs")).json()["jobs"][0]

    job = run_scenario(scenario())
    assert (job["status"], job["message"]) == (
        "done", "Wrote Arrival.zh-TW.srt from Arrival.zh-CN.srt with OpenCC s2twp, "
                "read as utf-8-sig")


# ---------- the convertible mark on the library and show pages (#75) ----------

# Only a `.zh-TW.srt` answers the badge `done`, so a title whose Chinese subtitle is spelled
# any other way badges missing and looks exactly like a title with no Chinese subtitle at all.
# The convertible mark is what tells those two apart: a movie and an episode carry the spelling
# of the convert source a job would read, a show card the count of its convertible episodes.


def library_marks(lib, lang="zh-TW") -> dict:
    """Each library card's convertible mark, as the page answers it: a movie's convert source
    spelling, a show's count of convertible episodes."""
    titles = lib.client.get(f"/library/jellyfin?lang={lang}").json()["titles"]
    return {t["name"]: t["convert_source"] if t["kind"] == "movie" else t["convertible"]
            for t in titles}


def episode_marks(lib, show_id="s1", lang="zh-TW") -> list:
    """One show page's episodes, flat: (season, number, convert source spelling)."""
    body = lib.client.get(f"/library/jellyfin/shows/{show_id}?lang={lang}").json()
    return [(s["season"], e["number"], e["convert_source"])
            for s in body["seasons"] for e in s["episodes"]]


def test_a_movie_on_the_library_page_names_its_convert_source(library):
    """Arrival's only Chinese subtitle is spelled `.zho.srt`, which the badge rule does not
    accept, so the card still badges missing - and now names `zho` as the subtitle a convert
    job would read. Elsewhere has no Chinese sidecar at all and names none, which is the
    distinction an operator facing a page of missing titles could not make before."""
    a_chinese_sidecar(library, "zho", SIMPLIFIED_CUES)

    assert library_marks(library)["Arrival"] == "zho"
    assert library_marks(library)["Elsewhere"] is None
    assert statuses(library)["Arrival"][0] == "missing"


def test_a_show_card_counts_its_convertible_episodes_beside_its_done_count(library):
    """The library page has no entry per episode - a show collapses into one card - so the card
    carries how many of its episodes a convert job could help. One Severance episode has a
    `.cht.srt` beside it and the other nothing, so the card still counts 0 of 2 done and
    counts 1 convertible."""
    a_chinese_sidecar(library, "cht", TRADITIONAL_CUES, item_id="e1")

    assert library_marks(library)["Severance"] == 1
    assert library_marks(library)["Arrival"] is None     # an episode's sidecar marks no movie
    assert statuses(library)["Severance"] == ("missing", 0, 2)


def test_each_episode_on_a_show_page_names_its_own_convert_source(library):
    """The show page does list episodes, so each one carries its own mark and the operator can
    convert part of a series without opening every episode: S01E01's `.zho.srt`, S01E02's
    `.zh-CN.srt`, and nothing for the season 2 episode that has no file."""
    a_chinese_sidecar(library, "zho", SIMPLIFIED_CUES, item_id="e1")
    a_chinese_sidecar(library, "zh-CN", SIMPLIFIED_CUES, item_id="e2")

    assert episode_marks(library) == [(1, 1, "zho"), (1, 2, "zh-CN"), (2, 1, None)]


def test_the_convertible_mark_is_empty_for_every_other_target_language(library):
    """A Chinese sidecar says nothing about whether a Japanese subtitle is wanted, so a page
    asked for `ja` marks nothing convertible - on the movie, on the show card and on every
    episode - even though the same Chinese files are listed beside them."""
    a_chinese_sidecar(library, "zho", SIMPLIFIED_CUES)
    a_chinese_sidecar(library, "cht", TRADITIONAL_CUES, item_id="e1")

    assert library_marks(library, "ja") == {"Arrival": None, "Elsewhere": None, "Severance": None}
    assert episode_marks(library, lang="ja") == [(1, 1, None), (1, 2, None), (2, 1, None)]
    assert library_marks(library) == {"Arrival": "zho", "Elsewhere": None, "Severance": 1}


def test_the_convertible_mark_asks_the_media_server_nothing_and_opens_no_file(library):
    """The mark comes out of the sidecars already in the listing the badges are answered from,
    in the same pass, so a library page keeps answering with no media-server call and no file
    system access: both sources are deleted from the media folder and both pages still name
    them, and the only call either page makes is the show page's own episode listing."""
    source = a_chinese_sidecar(library, "zho", SIMPLIFIED_CUES)
    episode_source = a_chinese_sidecar(library, "zho", SIMPLIFIED_CUES, item_id="e1")

    assert library_marks(library)["Arrival"] == "zho"        # this load fills the library cache
    lookups = jellyfin_title_lookups(library)
    source.unlink()
    episode_source.unlink()
    calls = len(library.http.calls)

    assert library_marks(library) == {"Arrival": "zho", "Elsewhere": None, "Severance": 1}
    assert len(library.http.calls) == calls

    assert episode_marks(library)[0] == (1, 1, "zho")
    assert [c["path"] for c in library.http.calls[calls:]] == ["/Shows/s1/Episodes"]
    assert jellyfin_title_lookups(library) == lookups


def test_a_chinese_track_inside_the_video_marks_no_title_convertible(library):
    """A subtitle inside the video file is no listed sidecar: there is no file to convert, and
    a stream title reading "Traditional" is exactly the free-text guesswork this service
    refuses. So Arrival badges missing and is marked convertible nowhere - not on its own card,
    and not in its show's count when the same track sits inside an episode."""
    titles_with_streams(library.http, "m1",
                        jellyfin_subtitle_stream(None, lang="chi", external=False, codec="subrip",
                                                 title="Traditional"))
    episodes_with_streams(library.http, "e1",
                          jellyfin_subtitle_stream(None, lang="zho", external=False, codec="subrip",
                                                   title="Traditional"))

    assert library_marks(library) == {"Arrival": None, "Elsewhere": None, "Severance": 0}
    assert episode_marks(library) == [(1, 1, None), (1, 2, None), (2, 1, None)]
    assert statuses(library)["Arrival"][0] == "missing"


def test_the_marked_source_is_the_file_the_convert_job_then_reads(library):
    """The mark has to agree with what a job would pick, or it sends the operator at a title
    that fails. Arrival has a `.zh-CN.srt` and an ambiguous `.zho.srt` beside it, the card names
    the one a job prefers, and the job that follows reads exactly that file and turns the title
    done."""
    a_chinese_sidecar(library, "zho", SIMPLIFIED_CUES)
    a_chinese_sidecar(library, "zh-CN", SIMPLIFIED_CUES)

    assert library_marks(library)["Arrival"] == "zh-CN"

    convert(library)

    assert job_view(library) == (
        "done", "Wrote Arrival.zh-TW.srt from Arrival.zh-CN.srt with OpenCC s2twp, "
                "read as utf-8-sig")
    assert statuses(library)["Arrival"][0] == "done"


def test_a_title_whose_chinese_sidecar_is_the_one_the_badge_wanted_is_not_marked(library):
    """The `zh-TW.srt` a convert job writes is never its own source, so the title it makes done
    is marked convertible nowhere: a mark on it would send the operator at a title whose job can
    only skip."""
    a_chinese_sidecar(library, "zh-TW", TRADITIONAL_CUES)
    a_chinese_sidecar(library, "zh-TW", TRADITIONAL_CUES, item_id="e1")

    assert library_marks(library) == {"Arrival": None, "Elsewhere": None, "Severance": 0}
    assert episode_marks(library) == [(1, 1, None), (1, 2, None), (2, 1, None)]
    assert statuses(library)["Arrival"][0] == "done"
