import pytest

from subtitle_files import (NAMING_UNRECOGNISED, ai_subtitle_path, canonical_lang, done_subtitle_paths,
                            is_source_subtitle, output_subtitle_path, partial_subtitle_path, sidecar_reading,
                            sidecar_subtitle_path)


@pytest.mark.parametrize("lang", ["zh-TW", "ja"])
def test_the_translation_of_an_english_srt_sits_next_to_the_video_with_the_ai_mark(lang):
    assert output_subtitle_path("/media/M/Movie.en.srt", lang) == f"/media/M/Movie.(AI).{lang}.srt"


@pytest.mark.parametrize("lang", ["zh-TW", "ja"])
def test_the_translation_of_an_untagged_srt_is_marked_as_ai(lang):
    assert output_subtitle_path("/media/M/Movie.srt", lang) == f"/media/M/Movie(AI).{lang}.srt"


def test_the_translation_of_a_non_srt_subtitle_keeps_its_full_name():
    assert output_subtitle_path("/media/M/Movie.ass", "ja") == "/media/M/Movie.ass.ja.srt"


@pytest.mark.parametrize("lang", ["zh-TW", "ja"])
def test_a_videos_subtitle_is_named_after_the_video(lang):
    assert sidecar_subtitle_path("/media/S/S01E01.mkv", lang) == f"/media/S/S01E01.{lang}.srt"


@pytest.mark.parametrize("lang", ["zh-TW", "ja"])
def test_a_videos_ai_translation_is_named_after_the_video_with_the_mark_as_its_own_part(lang):
    """Jellyfin lists a sidecar only when a dot follows the video's name, and shows a part it does
    not read as a language as the subtitle's title: "(AI) - Chinese (Traditional)"."""
    assert ai_subtitle_path("/media/S/S01E01.mkv", lang) == f"/media/S/S01E01.(AI).{lang}.srt"


def test_either_the_ai_translation_or_a_plain_sidecar_makes_a_video_done():
    assert done_subtitle_paths("/media/M/Movie.mkv", "zh-TW") == (
        "/media/M/Movie.(AI).zh-TW.srt", "/media/M/Movie.zh-TW.srt")


@pytest.mark.parametrize("code, canonical", [
    ("zh-tw", "zh-TW"),
    ("ZH-HANT-tw", "zh-Hant-TW"),
    ("ES-419", "es-419"),
    ("JA", "ja"),
    ("ZH-YUE-hk", "zh-yue-HK"),
    ("EN-1A2B", "en-1a2b"),
])
def test_language_codes_get_bcp47_casing(code, canonical):
    assert canonical_lang(code) == canonical


def test_an_upper_case_EN_source_gets_the_same_ai_name():
    assert output_subtitle_path("/media/M/Movie.EN.srt", "ja") == "/media/M/Movie.(AI).ja.srt"


def test_an_extraction_writes_to_a_partial_next_to_the_english_source():
    assert partial_subtitle_path("/media/M/Movie.en.srt") == "/media/M/Movie.en.srt.partial"


@pytest.mark.parametrize("path", ["/media/M/Movie.en.srt.partial", "/media/M/Movie.partial"])
def test_a_partial_is_not_a_source_subtitle(path):
    """A partial is only ever the temporary file behind a real subtitle, so no check that
    looks for English sources picks it up."""
    assert not is_source_subtitle(path)


@pytest.mark.parametrize("source, naming, langs, marker, ai", [
    ("/media/M/Movie.en.srt", ".(AI).ja.srt", ("ja",), None, True),     # the usual case
    ("/media/M/Movie.srt", None, ("ja",), None, True),                 # named no language
    ("/media/M/Movie.cht.srt", ".cht(AI).ja.srt", ("ja",), "cht", True),   # the mark hangs off the source
    ("/media/M/Movie.ass", ".ass.ja.srt", ("ja",), "ass", True),           # held in another format
])
def test_a_translation_this_service_writes_is_read_back_as_its_language_with_the_ai_mark(
        source, naming, langs, marker, ai):
    """Every name `output_subtitle_path` writes for a translation reads back as the language it
    wrote, and as this service's own.

    The AI mark is not always its own part of the name: for a source that named its language the
    job writes `Movie.cht(AI).ja.srt`, so the mark hangs off the end of the source's own part, and
    the part the mark left alone is what the file is. For a source held in another format the name
    carries no mark at all - only the format sitting before the language says who wrote the file."""
    reading = sidecar_reading("/media/M/Movie.mkv", output_subtitle_path(source, "ja"))
    assert (reading.naming, reading.status, reading.langs, reading.marker, reading.ai) == (
        naming, "matched", langs, marker, ai)


def test_a_sidecar_that_is_no_file_of_this_video_is_not_read_as_its_own_translation():
    """The reading takes a name only as far as it begins with this video's own name.

    The AI mark sits where a naming's first dot would be, so a path from another title can leave
    `(AI).ja.srt` exactly where this service's own mark sits. That is another title's file, and it
    is not claimed as one this service wrote."""
    reading = sidecar_reading("/media/A/Arrive.mkv", "/media/B/Other/(AI).ja.srt")
    assert (reading.naming, reading.status, reading.langs, reading.ai) == (
        None, NAMING_UNRECOGNISED, (), False)
