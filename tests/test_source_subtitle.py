"""Which subtitle a translate job translates, in which language, and what it leaves in the
title's folder.

Seam (#47): the job worker plus the job record. Every test queues a job through the library
fixture, runs the worker, then reads back the job record and the folder's files. No test looks
at how ffmpeg is called.

The source languages (GLOSSARY) are an ordered preference, English then Japanese, and a title is
translated out of whichever of them actually sits next to its video. Nothing here detects anime:
anime is simply the case where the English sidecar is missing and the Japanese one is not.
"""

from conftest import SAMPLE_SRT, a_video_with_no_en_srt, folder_view, job_view
from test_library import queue, run_all


def a_video_with_only_a_ja_srt(library) -> None:
    """The anime case: the episode has a Japanese subtitle and no English one anywhere."""
    (library.movie / "Arrival.en.srt").unlink()
    (library.movie / "Arrival.ja.srt").write_text(SAMPLE_SRT)


def test_a_job_extracts_the_english_from_the_video_when_there_is_no_en_srt(library, make_mkv):
    a_video_with_no_en_srt(library, make_mkv)

    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert job_view(library) == ("done", "Wrote Arrival.(AI).zh-TW.srt (English: extracted from the video)")
    assert folder_view(library.movie) == ["Arrival.(AI).zh-TW.srt", "Arrival.en.srt", "Arrival.mkv"]


def test_a_job_with_an_existing_en_srt_says_it_used_it(library):
    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert job_view(library) == ("done", "Wrote Arrival.(AI).zh-TW.srt (English: existing .en.srt)")


def test_a_job_translates_a_ja_srt_when_there_is_no_english_anywhere(library):
    """The whole of the anime case: 382 of one Bazarr run's 675 subtitles were Japanese and 28
    English, so a backend that reads English only has nothing to translate for almost any anime
    title. The job reads the Japanese sidecar and names Japanese as what it read."""
    a_video_with_only_a_ja_srt(library)

    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert job_view(library) == ("done", "Wrote Arrival.(AI).zh-TW.srt (Japanese: existing .ja.srt)")
    assert folder_view(library.movie) == ["Arrival.(AI).zh-TW.srt", "Arrival.ja.srt", "Arrival.mkv"]


def test_the_model_is_told_the_source_is_japanese_for_a_ja_srt(library, llama):
    """`translategemma_prompt` builds its prompt out of `language_name(source_lang)`, so the
    language the job picked is the one thing that decides what the model is asked to do. A job
    that read Japanese and said English would be asking for a translation of text that is not
    there."""
    a_video_with_only_a_ja_srt(library)

    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    prompts = [r["json"]["prompt"] for r in llama.requests if "prompt" in r["json"]]
    assert prompts, "the model was asked nothing"
    assert all("professional Japanese (ja) to Traditional Chinese (Taiwan) (zh-TW) translator" in p
               for p in prompts)


def test_an_english_sidecar_is_preferred_to_a_japanese_one_beside_it(library, llama):
    """English first: a dual-subtitle release is translated out of the language the models were
    measured on, and the Japanese beside it is left alone."""
    (library.movie / "Arrival.ja.srt").write_text(SAMPLE_SRT)

    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert job_view(library) == ("done", "Wrote Arrival.(AI).zh-TW.srt (English: existing .en.srt)")
    assert "professional English (en)" in llama.requests[0]["json"]["prompt"]


def test_a_job_extracts_a_ja_srt_from_a_video_whose_only_track_is_japanese(library, make_mkv):
    """An anime release that ships no sidecar at all: the track is extracted as `.ja.srt`, and
    the job translates it as Japanese rather than writing an `.en.srt` of Japanese cues."""
    (library.movie / "Arrival.en.srt").unlink()
    make_mkv(library.movie / "Arrival.mkv", tracks=[("jpn", None, SAMPLE_SRT)])

    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert job_view(library) == ("done",
                                 "Wrote Arrival.(AI).zh-TW.srt (Japanese: extracted from the video)")
    assert folder_view(library.movie) == ["Arrival.(AI).zh-TW.srt", "Arrival.ja.srt", "Arrival.mkv"]


def test_a_job_writing_japanese_reads_the_english_and_not_the_japanese(library, llama):
    """`source_langs` leaves the target language out, so a job writing `ja` reads the `.en.srt`
    beside the video and not the `.ja.srt`: a subtitle is no source for a translation into its own
    language, and without this the job would ask a model to turn Japanese into Japanese.

    It takes `overwrite`, because the `.ja.srt` already next to the video is one of the files that
    make a video done for `ja` (done_subtitle_paths), so the job would otherwise be skipped."""
    (library.movie / "Arrival.ja.srt").write_text(SAMPLE_SRT)

    queue(library, lang="ja", overwrite=True, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert job_view(library) == ("done", "Wrote Arrival.(AI).ja.srt (English: existing .en.srt)")
    assert "professional English (en) to Japanese (ja) translator" in \
        llama.requests[0]["json"]["prompt"]


def test_a_video_with_no_subtitle_track_fails_and_leaves_no_source_subtitle(library, make_mkv):
    a_video_with_no_en_srt(library, make_mkv, subtitle=False)

    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert job_view(library) == ("failed",
                                 "No source subtitle (no .en.srt or .ja.srt and none in the video)")
    assert folder_view(library.movie) == ["Arrival.mkv"]


def test_a_partial_left_by_a_killed_extraction_is_gone_after_the_next_job(library, make_mkv):
    a_video_with_no_en_srt(library, make_mkv)
    # What an extraction killed mid-ffmpeg leaves: a partial, and no .en.srt.
    (library.movie / "Arrival.en.srt.partial").write_text("")

    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert job_view(library) == ("done", "Wrote Arrival.(AI).zh-TW.srt (English: extracted from the video)")
    assert folder_view(library.movie) == ["Arrival.(AI).zh-TW.srt", "Arrival.en.srt", "Arrival.mkv"]
