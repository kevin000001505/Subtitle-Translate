"""Translating Simplified Chinese into Traditional Chinese, when a title has no English or
Japanese subtitle beside its video."""
import pytest

import main
from conftest import folder_view, job_view
from subtitle_files import source_langs, strip_source_suffix, subtitle_source_lang
from test_clean import RUSSIAN, SIMPLIFIED, TAIWAN, clean, put
from test_library import queue, run_all

# Short lines, one of them a single character, and lines both scripts write the same way.
SHORT = ("好", "谢谢", "你好", "走吧")
SHORT_TW = ("好", "謝謝", "你好", "走吧")


@pytest.fixture
def only_simplified(library, llama):
    (library.movie / "Arrival.en.srt").unlink()
    llama.answers = dict(zip(SIMPLIFIED + SHORT, TAIWAN + SHORT_TW))
    return library


def translate(library, **body):
    queue(library, items=[{"kind": "movie", "id": "m1"}], **body)
    run_all()


def written(library) -> list:
    return [cue.text for cue in main.pysubs2.load(str(library.movie / "Arrival.zh-TW.srt"))]


@pytest.mark.parametrize("name", ["zh-CN", "chs", "zh-Hans", "zh", "chi"])
@pytest.mark.parametrize("encoding", ["utf-8", "gb18030"])
def test_a_simplified_subtitle_is_translated_whatever_it_is_called(only_simplified, llama, name, encoding):
    put(only_simplified, f"Arrival.{name}.srt", SIMPLIFIED + SHORT, encoding)

    translate(only_simplified)

    assert job_view(only_simplified) == (
        "done", f"Wrote Arrival.zh-TW.srt (Simplified Chinese: existing .{name}.srt)")
    assert written(only_simplified) == list(TAIWAN + SHORT_TW), "no short line is lost"
    assert "Simplified Chinese (zh-CN) to Traditional Chinese (Taiwan) (zh-TW)" in \
        llama.requests[0]["json"]["prompt"]


def test_english_is_still_read_first(library):
    put(library, "Arrival.zh-CN.srt", SIMPLIFIED)
    translate(library)
    assert "(English: existing .en.srt)" in job_view(library)[1]


def test_a_traditional_file_named_simplified_is_no_source(only_simplified):
    put(only_simplified, "Arrival.zh-CN.srt", TAIWAN)
    translate(only_simplified)
    assert job_view(only_simplified)[0] == "failed"


def test_a_model_that_hands_the_simplified_back_is_caught(only_simplified, llama):
    llama.answers = {line: line for line in SIMPLIFIED + SHORT}
    put(only_simplified, "Arrival.zh-CN.srt", SIMPLIFIED + SHORT)
    translate(only_simplified)
    status, message = job_view(only_simplified)
    assert status == "failed" and "Simplified Chinese unchanged" in message
    assert "Arrival.zh-TW.srt" not in folder_view(only_simplified.movie)


def test_a_simplified_character_the_model_lets_through_is_converted(only_simplified, llama):
    llama.answers[SIMPLIFIED[0]] = "你到底在說什么？请說"
    put(only_simplified, "Arrival.zh-CN.srt", SIMPLIFIED)
    translate(only_simplified)
    assert written(only_simplified)[0] == "你到底在說什麼？請說"


def test_clean_up_translates_a_simplified_only_title_and_leaves_one_file(only_simplified):
    put(only_simplified, "Arrival.zh.srt", SIMPLIFIED)
    put(only_simplified, "Arrival.ru.srt", RUSSIAN)
    clean(only_simplified)
    assert folder_view(only_simplified.movie) == ["Arrival.mkv", "Arrival.zh-TW.srt"]


def test_clean_up_repairs_a_simplified_file_named_zh_tw(only_simplified):
    put(only_simplified, "Arrival.zh-TW.srt", SIMPLIFIED)
    clean(only_simplified)
    assert folder_view(only_simplified.movie) == ["Arrival.mkv", "Arrival.zh-TW.srt"]
    assert written(only_simplified) == list(TAIWAN)


def test_simplified_is_a_source_for_traditional_only():
    assert source_langs("zh-TW") == ("en", "ja", "zh-CN")
    assert source_langs("ko") == ("en", "ja")
    assert subtitle_source_lang("/m/A.CHS.srt") == "zh-CN"
    assert strip_source_suffix("/m/A.zh-Hans.srt") == "/m/A"
    assert subtitle_source_lang("/m/A.zh.srt") is None


def test_a_track_tagged_only_chinese_is_read_by_its_title():
    tracks = [{"index": 2, "tags": {"language": "chi", "title": "Traditional"}},
              {"index": 3, "tags": {"language": "chi", "title": "简体中文"}}]
    picked = main.pick_subtitle_stream(tracks, source_langs("zh-TW"))
    assert (picked.stream["index"], picked.lang, picked.tagged) == (3, "zh-CN", True)
