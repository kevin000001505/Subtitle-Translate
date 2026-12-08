import pytest

from subtitle_files import (NAMING_UNRECOGNISED, SOURCE_LANGS, ai_subtitle_path, canonical_lang,
                            done_subtitle_paths, existing_translation_paths, is_source_subtitle,
                            output_subtitle_path, partial_subtitle_path,
                            preferred_source_subtitles, sidecar_reading, sidecar_subtitle_path,
                            source_langs, stream_lang_spellings, strip_source_suffix,
                            subtitle_source_lang)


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


@pytest.mark.parametrize("path", ["/media/M/Movie.en.srt.partial", "/media/M/Movie.ja.srt.partial",
                                 "/media/M/Movie.partial"])
def test_a_partial_is_not_a_source_subtitle(path):
    """A partial is only ever the temporary file behind a real subtitle, so no check that
    looks for source subtitles picks it up."""
    assert not is_source_subtitle(path)


# ---------- the source languages, and which one a name is in ----------

def test_english_comes_before_japanese_in_the_source_languages():
    """The order is the preference: an English subtitle is what most titles have and what the
    models were measured on, and Japanese is what an anime title has instead."""
    assert SOURCE_LANGS == ("en", "ja")


@pytest.mark.parametrize("path, lang", [
    ("/media/M/Movie.en.srt", "en"),
    ("/media/M/Movie.EN.srt", "en"),          # a name spells the language any way
    ("/media/M/Movie.ja.srt", "ja"),
    ("/media/M/Movie.JA.srt", "ja"),
    ("/media/M/Movie.cht.srt", None),         # Chinese is a target, never a source
    ("/media/M/Movie.jpn.srt", None),         # a sidecar names a language as a LANGUAGES code
    ("/media/M/Movie.srt", None),
    ("/media/M/Movie.mkv", None),
])
def test_a_name_says_which_source_language_its_subtitle_is_in(path, lang):
    """The language and not a yes: the caller passes this straight to the model, and a prompt
    naming English over Japanese cues asks for a translation of text that is not there."""
    assert subtitle_source_lang(path) == lang
    assert is_source_subtitle(path) == (lang is not None)


@pytest.mark.parametrize("path", ["/media/M/Movie.en.srt", "/media/M/Movie.ja.srt"])
def test_a_source_subtitle_in_either_language_strips_to_the_videos_own_name(path):
    """Both strip to the same name, which is what makes two sidecars of one episode one episode."""
    assert strip_source_suffix(path) == "/media/M/Movie"


def test_stripping_a_name_that_is_no_source_subtitle_is_refused():
    with pytest.raises(ValueError):
        strip_source_suffix("/media/M/Movie.cht.srt")


@pytest.mark.parametrize("target, langs", [
    ("zh-TW", ("en", "ja")),
    ("ja", ("en",)),            # a subtitle is no source for a translation into its own language
    ("JA", ("en",)),            # however the request spelled the code
    ("en", ("ja",)),
])
def test_the_target_language_is_left_out_of_the_source_languages(target, langs):
    assert source_langs(target) == langs


@pytest.mark.parametrize("lang, spellings", [
    ("en", {"en", "eng"}),
    ("ja", {"ja", "jpn", "jp"}),
])
def test_an_embedded_tracks_language_tag_is_read_through_the_alias_table(lang, spellings):
    """A muxer writes the track's language as a two- or three-letter tag, so the tag cannot be
    compared to a LANGUAGES code directly."""
    assert set(stream_lang_spellings(lang)) == spellings


def test_a_spelling_that_only_says_chinese_names_no_source_language():
    """`chi` says "Chinese" and no more, and no source language is reached by guesswork."""
    assert "chi" not in stream_lang_spellings("zh-TW")


# ---------- one source subtitle per video ----------

def test_the_english_of_an_episode_is_preferred_to_its_japanese():
    """Both translate to the same `S01E01.(AI).zh-TW.srt`, so translating both would spend a model
    on the Japanese only to have it overwrite, or be overwritten by, the English."""
    assert preferred_source_subtitles(
        ["S01E01.ja.srt", "S01E01.en.srt", "S01E02.ja.srt", "S01E03.en.srt",
         "S01E01.mkv", "S01E01.cht.srt"]) == [
        "S01E01.en.srt", "S01E02.ja.srt", "S01E03.en.srt"]


def test_japanese_is_the_only_candidate_when_the_target_is_english():
    assert preferred_source_subtitles(["S01E01.ja.srt", "S01E01.en.srt"],
                                      source_langs("en")) == ["S01E01.ja.srt"]


def test_a_japanese_source_is_answered_by_the_same_two_files_an_english_one_is():
    """`(AI)` naming is untouched by the source language (ADR 0005): a Japanese source writes the
    same `(AI)` file, and the plain `<lang>.srt` Bazarr wrote still counts as done."""
    assert existing_translation_paths("/media/M/Movie.ja.srt", "zh-TW") == (
        "/media/M/Movie.(AI).zh-TW.srt", "/media/M/Movie.zh-TW.srt")


@pytest.mark.parametrize("lang", ["zh-TW", "ja"])
def test_the_translation_of_a_japanese_srt_sits_next_to_the_video_with_the_ai_mark(lang):
    assert output_subtitle_path("/media/M/Movie.ja.srt", lang) == f"/media/M/Movie.(AI).{lang}.srt"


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
