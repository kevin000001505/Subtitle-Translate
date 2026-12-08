"""What this service wrote, kept in a table instead of in a filename (ADR 0007).

The name of a translation used to carry an `(AI)` mark, and the panel read provenance back out of
it. Bazarr never indexed such a name, so the mark is gone and these records answer instead.
"""
import asyncio

import main
import translations
from conftest import SAMPLE_SRT


def row(path):
    """The one record this service holds for a path, or None."""
    return translations.of(main.DB_FILE, [path]).get(path)


# ---------- the table on its own ----------

def test_a_recorded_path_comes_back_with_what_was_read_and_what_wrote_it():
    """The whole point of the table: a filename says `zh-TW` and nothing else, and this says which
    subtitle was translated, which language it was in, and which model did it."""
    translations.record(main.DB_FILE, path="/media/M/Movie.zh-TW.srt", target_lang="zh-TW",
                        source_lang="ja", source_path="/media/M/Movie.ja.srt",
                        backend="llama-swap", model="translategemma-27b-i8")

    kept = row("/media/M/Movie.zh-TW.srt")
    assert (kept["target_lang"], kept["source_lang"], kept["source_path"]) == (
        "zh-TW", "ja", "/media/M/Movie.ja.srt")
    assert (kept["backend"], kept["model"]) == ("llama-swap", "translategemma-27b-i8")
    assert kept["written_at"] > 0


def test_a_path_nothing_wrote_has_no_record():
    assert row("/media/M/Movie.zh-TW.srt") is None
    assert translations.of(main.DB_FILE, []) == {}


def test_translating_the_same_file_again_replaces_its_record():
    """The file is overwritten, so one row per path: the record says what the file now holds and
    not what the first run did."""
    for model, source in (("first-model", "/media/M/Movie.en.srt"),
                          ("second-model", "/media/M/Movie.ja.srt")):
        translations.record(main.DB_FILE, path="/media/M/Movie.zh-TW.srt", target_lang="zh-TW",
                            source_lang="ja", source_path=source, model=model)

    assert len(translations.of(main.DB_FILE, ["/media/M/Movie.zh-TW.srt"])) == 1
    assert row("/media/M/Movie.zh-TW.srt")["model"] == "second-model"


def test_a_show_asks_about_more_files_than_sqlite_takes_variables_in_one_statement():
    """A season's panel asks about every sidecar beside every episode at once. SQLite's default
    limit is 999 variables per statement, so the lookup goes in batches; asking about 1200 paths
    must answer about all of them rather than raise."""
    written = [f"/media/S/S01E{n:03d}.zh-TW.srt" for n in range(600)]
    for path in written:
        translations.record(main.DB_FILE, path=path, target_lang="zh-TW")

    asked = written + [f"/media/S/S01E{n:03d}.en.srt" for n in range(600)]
    found = translations.of(main.DB_FILE, asked)
    assert len(found) == 600 and set(found) == set(written)


def test_forgetting_a_path_drops_only_that_one():
    for path in ("/media/M/A.zh-TW.srt", "/media/M/B.zh-TW.srt"):
        translations.record(main.DB_FILE, path=path, target_lang="zh-TW")

    translations.forget(main.DB_FILE, "/media/M/A.zh-TW.srt")
    assert row("/media/M/A.zh-TW.srt") is None
    assert row("/media/M/B.zh-TW.srt") is not None


def test_a_database_that_cannot_be_written_loses_the_note_and_not_the_translation():
    """A translation on disk is done. Losing the note that this service made it must never turn a
    finished job into a failed one, so every call here swallows its own errors."""
    translations.record("/does/not/exist/queue.db", path="/media/M/Movie.zh-TW.srt",
                        target_lang="zh-TW")
    assert translations.of("/does/not/exist/queue.db", ["/media/M/Movie.zh-TW.srt"]) == {}
    translations.forget("/does/not/exist/queue.db", "/media/M/Movie.zh-TW.srt")


# ---------- what a job writes into it ----------

def test_a_finished_translation_records_the_file_it_wrote(tmp_path, llama):
    """The record is written beside the file, so the service can say which Chinese subtitles in a
    library are its own without reading a single name."""
    media = tmp_path / "Movie (2020)"
    media.mkdir()
    (media / "Movie.en.srt").write_text(SAMPLE_SRT)

    outcome = asyncio.run(main.translate_single_subtitle(
        str(media / "Movie.en.srt"),
        main.Translator(backend="llama-swap", model="a-model"), "zh-TW"))

    assert outcome.ok
    written = media / "Movie.zh-TW.srt"
    assert written.exists()
    kept = row(str(written))
    assert (kept["source_path"], kept["source_lang"]) == (str(media / "Movie.en.srt"), "en")
    assert (kept["backend"], kept["model"], kept["target_lang"]) == ("llama-swap", "a-model", "zh-TW")


def test_a_japanese_source_is_recorded_as_japanese(tmp_path, llama):
    """Which language the model was asked to read is the thing a filename could never say: the
    written file is `Movie.zh-TW.srt` whichever source it came from."""
    media = tmp_path / "Movie (2020)"
    media.mkdir()
    (media / "Movie.ja.srt").write_text(SAMPLE_SRT)

    asyncio.run(main.translate_single_subtitle(
        str(media / "Movie.ja.srt"),
        main.Translator(backend="llama-swap", model="a-model"), "zh-TW", source_lang="ja"))

    assert row(str(media / "Movie.zh-TW.srt"))["source_lang"] == "ja"


def test_a_translation_that_saved_nothing_records_nothing(tmp_path, llama):
    """A job that fell over wrote no file, so there is nothing to stand behind."""
    media = tmp_path / "Movie (2020)"
    media.mkdir()
    (media / "Movie.en.srt").write_text(SAMPLE_SRT)
    llama.status_code = 500

    outcome = asyncio.run(main.translate_single_subtitle(
        str(media / "Movie.en.srt"),
        main.Translator(backend="llama-swap", model="a-model"), "zh-TW", require_all=True))

    assert not outcome.ok
    assert row(str(media / "Movie.zh-TW.srt")) is None
