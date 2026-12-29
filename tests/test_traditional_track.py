"""A video that already carries Traditional Chinese has it written out instead of translated, and an
image track is never chosen (ADR 0012)."""
import pytest

import main
import translations
from conftest import a_video_with_no_en_srt, folder_view, job_view
from subtitle_files import source_langs
from test_clean import CANTONESE, SIMPLIFIED, TAIWAN, clean, put, srt
from test_library import queue, run_all

NETFLIX = ("zho", "Traditional - Netflix", srt(TAIWAN))
ENGLISH_TRACK = ("eng", "US - iTunes")


def track(index, codec="subrip", lang="eng", title=None, cues=None, **disposition):
    tags = {"language": lang}
    if title:
        tags["title"] = title
    if cues:
        tags["NUMBER_OF_FRAMES"] = str(cues)
    return {"index": index, "codec_name": codec, "tags": tags, "disposition": disposition}


def traditional(*streams):
    return [s["index"] for s in main.traditional_tracks(list(streams))]


def translate(library, **body):
    queue(library, items=[{"kind": "movie", "id": "m1"}], **body)
    run_all()


def written(library):
    return [cue.text for cue in main.pysubs2.load(str(library.movie / "Arrival.zh-TW.srt"))]


# ---------- which track ----------

@pytest.mark.parametrize("codec", ["hdmv_pgs_subtitle", "dvd_subtitle", "dvb_subtitle", "xsub"])
def test_a_text_track_is_the_source_over_a_fuller_image_track_listed_first(codec):
    picked = main.pick_subtitle_stream([track(8, codec, cues=3000), track(10, cues=1500)])
    assert (picked.stream["index"], picked.lang) == (10, "en")


def test_a_text_track_in_the_next_source_language_beats_an_english_image():
    picked = main.pick_subtitle_stream([track(8, "hdmv_pgs_subtitle"), track(9, lang="jpn")])
    assert (picked.stream["index"], picked.lang) == (9, "ja")


def test_another_language_is_not_read_as_english_because_english_is_an_image():
    assert main.pick_subtitle_stream([track(8, "hdmv_pgs_subtitle"), track(9, lang="ara")]) is None


def test_a_video_of_images_only_has_no_source():
    assert main.pick_subtitle_stream([track(8, "hdmv_pgs_subtitle", lang="ger")]) is None


def test_the_catch_me_if_you_can_remux():
    streams = [track(8, "hdmv_pgs_subtitle"), track(10, title="US - iTunes"),
               track(20, "hdmv_pgs_subtitle", "zho", "Cantonese"),
               track(21, lang="zho", title="Cantonese - iTunes"),
               track(25, lang="zho", title="Simplified - Netflix"),
               track(26, "hdmv_pgs_subtitle", "zho", "Traditional"),
               track(27, lang="zho", title="Traditional - Amazon"),
               track(28, lang="zho", title="Traditional - iTunes")]
    assert traditional(*streams) == [27, 28]
    assert main.pick_subtitle_stream(streams, source_langs("zh-TW")).stream["index"] == 10


@pytest.mark.parametrize("lang, title, counts", [
    ("zh-Hant", None, True), ("zh-TW", None, True), ("chi", "繁體中文", True), ("chi", "CHT", True),
    ("chi", None, False), ("zh-HK", None, False), ("chi", "Traditional (Hong Kong)", False),
    ("chi", "简繁双语", False), ("eng", "Traditional", False),
    ("chi", "Traditional (Forced)", False), ("chi", "Traditional Commentary", False)])
def test_what_says_traditional(lang, title, counts):
    assert bool(traditional(track(2, lang=lang, title=title))) is counts


def test_a_partial_traditional_track_is_left_out():
    assert traditional(track(2, cues=1500), track(3, lang="cht", cues=40),
                       track(4, lang="cht", forced=1)) == []


# ---------- the job ----------

def test_the_track_is_written_and_no_model_is_asked(library, make_mkv, llama):
    a_video_with_no_en_srt(library, make_mkv, tracks=[ENGLISH_TRACK, NETFLIX])
    out = str(library.movie / "Arrival.zh-TW.srt")
    translations.record(main.DB_FILE, path=out, target_lang="zh-TW")     # of a file since deleted

    translate(library)

    status, message = job_view(library)
    assert status == "done"
    assert "Wrote Arrival.zh-TW.srt" in message and "Traditional - Netflix" in message
    assert written(library) == list(TAIWAN)
    assert llama.requests == []
    assert folder_view(library.movie) == ["Arrival.mkv", "Arrival.zh-TW.srt"]
    assert translations.of(main.DB_FILE, [out]) == {}


@pytest.mark.parametrize("wrong", [SIMPLIFIED, CANTONESE])
def test_a_mislabelled_track_is_passed_over_for_the_next(library, make_mkv, llama, wrong):
    a_video_with_no_en_srt(library, make_mkv,
                           tracks=[("chi", "Traditional", srt(wrong * 2)), NETFLIX])
    translate(library)
    assert written(library) == list(TAIWAN)
    assert llama.requests == []


def test_with_only_a_mislabelled_track_the_english_is_translated(library, make_mkv, llama):
    a_video_with_no_en_srt(library, make_mkv,
                           tracks=[ENGLISH_TRACK, ("chi", "Traditional", srt(SIMPLIFIED))])
    translate(library)
    assert job_view(library) == (
        "done", "Wrote Arrival.zh-TW.srt (English: extracted from the video)")
    assert llama.requests


def test_another_target_language_is_still_translated(library, make_mkv, llama):
    a_video_with_no_en_srt(library, make_mkv, tracks=[ENGLISH_TRACK, NETFLIX])
    translate(library, lang="ko")
    assert llama.requests
    assert "Arrival.zh-TW.srt" not in folder_view(library.movie)


def test_overwriting_a_traditional_file_asks_the_model(library, make_mkv, llama):
    a_video_with_no_en_srt(library, make_mkv, tracks=[ENGLISH_TRACK, NETFLIX])
    put(library, "Arrival.zh-TW.srt", TAIWAN)
    translate(library, overwrite=True)
    assert llama.requests


def test_clean_up_uses_the_track_over_a_simplified_file_named_zh_tw(library, make_mkv, llama):
    a_video_with_no_en_srt(library, make_mkv, tracks=[ENGLISH_TRACK, NETFLIX])
    put(library, "Arrival.zh-TW.srt", SIMPLIFIED)
    clean(library)
    assert written(library) == list(TAIWAN)
    assert llama.requests == []


def test_a_job_stopped_while_extracting_saves_nothing(library, make_mkv, monkeypatch):
    a_video_with_no_en_srt(library, make_mkv, tracks=[ENGLISH_TRACK, NETFLIX])
    asked = []
    monkeypatch.setattr(main.jobs, "cancel_requested",
                        lambda *a: asked.append(a) or len(asked) > 1)
    translate(library)
    assert job_view(library)[0] == "cancelled"
    assert folder_view(library.movie) == ["Arrival.mkv"]
