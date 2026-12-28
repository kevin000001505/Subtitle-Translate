import asyncio
import re

import pysubs2
from fastapi.testclient import TestClient

import main
import conftest
from conftest import SAMPLE_SRT


def translate(path, **fields):
    """Post a translation request and run the jobs it queues.

    `/translate` answers the moment the work is queued and the job worker runs it (ADR 0008), so
    a test that asserts on the files asks for the request and the queue together - which is what
    the deployed service does, where the worker is always running."""
    client = TestClient(main.app)
    response = client.post("/translate", json={"path": str(path), **fields})
    conftest.drain_jobs()
    return response


def lines(path):
    return [(s.start, s.end, s.text) for s in pysubs2.load(str(path))]


def requests_in_line_order(llama):
    """The JSON of every request the model received, ordered by the first line ID each asks to
    translate. Chunks go out in parallel (LOCAL_PARALLEL_REQUESTS), so the order they arrive in
    is not fixed. Nothing is dropped or merged: a missing, extra or repeated chunk still shows."""
    return sorted((r["json"] for r in llama.requests),
                  key=lambda request: int(re.search(r"\[(\d+)\]", conftest.chunk_lines(request))[1]))


def test_translating_a_folder_writes_zh_tw_next_to_the_english_subtitle(media, llama):
    (media / "Movie.en.srt").write_text(SAMPLE_SRT)

    translate(media)

    assert lines(media / "Movie.zh-TW.srt") == [
        (500, 1500, "zh-TW: Hello"),
        (2500, 3500, "zh-TW: Goodbye"),
    ]


def test_translating_uses_the_translategemma_model_from_env_by_default(media, llama):
    (media / "Movie.en.srt").write_text(SAMPLE_SRT)

    translate(media)

    assert [r["json"]["model"] for r in llama.requests] == ["translatemgemma"]
    assert llama.requests[0]["url"] == "http://localhost:8080/v1/completions"


def test_translating_a_single_english_subtitle_file(media, llama):
    (media / "Movie.en.srt").write_text(SAMPLE_SRT)

    translate(media / "Movie.en.srt")

    assert lines(media / "Movie.zh-TW.srt")[0] == (500, 1500, "zh-TW: Hello")


def test_an_existing_translation_is_skipped(media, llama):
    (media / "Movie.en.srt").write_text(SAMPLE_SRT)
    (media / "Movie.zh-TW.srt").write_text("keep me")

    translate(media)

    assert llama.requests == []
    assert (media / "Movie.zh-TW.srt").read_text() == "keep me"


def test_only_untranslated_episodes_of_a_series_are_translated(media, llama):
    (media / "S01E01.en.srt").write_text(SAMPLE_SRT)
    (media / "S01E01.zh-TW.srt").write_text("keep me")
    (media / "S01E02.en.srt").write_text(SAMPLE_SRT)

    translate(media)

    assert (media / "S01E01.zh-TW.srt").read_text() == "keep me"
    assert lines(media / "S01E02.zh-TW.srt")[1] == (2500, 3500, "zh-TW: Goodbye")


def test_a_failing_local_model_falls_back_to_gemini_by_default(media, llama, gemini):
    llama.status_code = 500
    (media / "Movie.en.srt").write_text(SAMPLE_SRT)

    translate(media)

    assert lines(media / "Movie.zh-TW.srt")[0] == (500, 1500, "gemini: Hello")
    assert "Translate from English to zh-TW" in gemini.prompts[0]
    assert gemini.models_used == ["gemini-2.5-flash-lite"]


def run_process_movie(path, **kwargs):
    asyncio.run(main.process_movie(str(path), **kwargs))


def test_translating_to_another_language_writes_that_language_next_to_the_video(media, llama):
    (media / "Movie.en.srt").write_text(SAMPLE_SRT)

    run_process_movie(media, target_lang="ja")

    assert (media / "Movie.ja.srt").exists()
    assert lines(media / "Movie.ja.srt") == [
        (500, 1500, "ja: Hello"),
        (2500, 3500, "ja: Goodbye"),
    ]
    assert not (media / "Movie.zh-TW.srt").exists()


def test_an_existing_translation_in_another_language_does_not_block_translating(media, llama):
    (media / "Movie.en.srt").write_text(SAMPLE_SRT)
    (media / "Movie.zh-TW.srt").write_text("keep me")

    run_process_movie(media, target_lang="ja")

    assert (media / "Movie.ja.srt").exists()
    assert (media / "Movie.zh-TW.srt").read_text() == "keep me"


def test_an_existing_translation_in_the_requested_language_is_skipped(media, llama):
    (media / "Movie.en.srt").write_text(SAMPLE_SRT)
    (media / "Movie.ja.srt").write_text("keep me")

    run_process_movie(media, target_lang="ja")

    assert llama.requests == []
    assert (media / "Movie.ja.srt").read_text() == "keep me"


def test_translating_a_single_english_subtitle_file_to_another_language(media, llama):
    (media / "Movie.en.srt").write_text(SAMPLE_SRT)

    run_process_movie(media / "Movie.en.srt", target_lang="ja")

    assert (media / "Movie.ja.srt").exists()
    assert lines(media / "Movie.ja.srt")[0] == (500, 1500, "ja: Hello")


def test_a_video_without_an_english_srt_is_extracted_and_translated_to_the_requested_language(media, llama, make_mkv):
    make_mkv(media / "S01E01.mkv")
    (media / "S01E01.zh-TW.srt").write_text("keep me")

    run_process_movie(media, target_lang="ja")

    assert (media / "S01E01.ja.srt").exists()
    assert lines(media / "S01E01.ja.srt")[0] == (500, 1500, "ja: Hello")
    # The legacy folder flow gets the same extraction as a job: the .en.srt it wrote, and
    # none of the partial the extraction wrote first.
    assert sorted(p.name for p in media.iterdir()) == ["S01E01.en.srt", "S01E01.ja.srt", "S01E01.mkv", "S01E01.zh-TW.srt"]


def test_a_chosen_gemini_model_is_asked_for_the_requested_language(media, llama, gemini):
    (media / "Movie.en.srt").write_text(SAMPLE_SRT)

    run_process_movie(media, target_lang="ja",
                      translator=main.Translator(backend="gemini", model="gemini-2.5-pro"))

    assert gemini.models_used == ["gemini-2.5-pro"]
    assert "Translate from English to ja." in gemini.prompts[0]
    assert llama.requests == []
    assert lines(media / "Movie.ja.srt")[0] == (500, 1500, "gemini: Hello")


def test_a_single_subtitle_file_already_translated_to_the_requested_language_is_skipped(media, llama):
    (media / "Movie.en.srt").write_text(SAMPLE_SRT)
    (media / "Movie.ja.srt").write_text("keep me")

    run_process_movie(media / "Movie.en.srt", target_lang="ja")

    assert llama.requests == []
    assert (media / "Movie.ja.srt").read_text() == "keep me"


def test_the_translate_endpoint_accepts_a_target_language(media, llama):
    (media / "Movie.en.srt").write_text(SAMPLE_SRT)

    translate(media, target_lang="ja")

    assert (media / "Movie.ja.srt").exists()


def test_the_translate_endpoint_rejects_a_language_code_that_is_not_a_language(media, llama):
    (media / "Movie.en.srt").write_text(SAMPLE_SRT)

    response = translate(media, target_lang="zh TW")

    assert response.status_code == 422
    assert llama.requests == []


def test_a_request_held_at_the_daily_limit_keeps_its_target_language(media, llama, monkeypatch):
    """At the limit the job waits in the queue instead of being lost, and runs as itself once
    there is room: same language, same file. It used to wait in the legacy `job_queue` table,
    where nothing could see it (ADR 0008)."""
    (media / "Movie.en.srt").write_text(SAMPLE_SRT)
    monkeypatch.setattr(main, "DAILY_LIMIT", -1)
    assert translate(media, target_lang="ja").json()["status"] == "processing_async"
    assert conftest.job_statuses() == [("queued", "Waiting for Gemini's daily limit")]
    monkeypatch.setattr(main, "DAILY_LIMIT", 9500)

    conftest.drain_jobs()

    assert (media / "Movie.ja.srt").exists()
    assert not (media / "Movie.zh-TW.srt").exists()


def test_the_same_title_held_in_two_languages_gets_both(media, llama, monkeypatch):
    (media / "Movie.en.srt").write_text(SAMPLE_SRT)
    monkeypatch.setattr(main, "DAILY_LIMIT", -1)
    translate(media, target_lang="zh-TW")
    translate(media, target_lang="ja")
    monkeypatch.setattr(main, "DAILY_LIMIT", 9500)

    conftest.drain_jobs()

    assert (media / "Movie.zh-TW.srt").exists()
    assert (media / "Movie.ja.srt").exists()


def test_jobs_queued_before_languages_were_stored_still_run_as_zh_tw(media, llama, tmp_path, monkeypatch):
    import sqlite3
    old_db = tmp_path / "old-queue.db"
    conn = sqlite3.connect(old_db)
    conn.execute("CREATE TABLE job_queue (id INTEGER PRIMARY KEY, path TEXT, status TEXT, added_at REAL)")
    conn.execute("INSERT INTO job_queue (path, status, added_at) VALUES (?, 'PENDING', 0)", (str(media),))
    conn.commit()
    conn.close()
    monkeypatch.setattr(main, "DB_FILE", str(old_db))
    main.init_db()
    (media / "Movie.en.srt").write_text(SAMPLE_SRT)

    asyncio.run(main.run_next_queued_job())

    assert (media / "Movie.zh-TW.srt").exists()


def test_a_subtitle_held_mid_job_at_the_daily_limit_keeps_its_target_language(media, llama, monkeypatch):
    (media / "Movie.en.srt").write_text(SAMPLE_SRT)
    monkeypatch.setattr(main, "DAILY_LIMIT", 0)
    translate(media, target_lang="ja")
    assert not (media / "Movie.ja.srt").exists()
    monkeypatch.setattr(main, "DAILY_LIMIT", 9500)

    conftest.drain_jobs()

    assert (media / "Movie.ja.srt").exists()


def test_an_upper_case_EN_subtitle_with_an_existing_translation_is_skipped(media, llama):
    (media / "Movie.EN.srt").write_text(SAMPLE_SRT)
    (media / "Movie.zh-TW.srt").write_text("keep me")

    translate(media)

    assert llama.requests == []
    assert sorted(p.name for p in media.iterdir()) == ["Movie.EN.srt", "Movie.zh-TW.srt"]


def test_the_translate_endpoint_rejects_an_over_long_language_code(media, llama):
    (media / "Movie.en.srt").write_text(SAMPLE_SRT)

    response = translate(media, target_lang="zh" + "-Hant" * 8)

    assert response.status_code == 422
    assert llama.requests == []


def test_gemini_is_the_default_translator_when_configured_and_keyed(media, llama, gemini, monkeypatch):
    monkeypatch.setattr(main, "TRANSLATOR_BACKEND", "gemini")
    (media / "Movie.en.srt").write_text(SAMPLE_SRT)

    translate(media)

    assert gemini.models_used == ["gemini-2.5-flash-lite"]
    assert llama.requests == []


def test_a_local_translator_without_fallback_never_calls_gemini(media, llama, gemini):
    llama.status_code = 500
    (media / "Movie.en.srt").write_text(SAMPLE_SRT)

    run_process_movie(media, translator=main.Translator(backend="llama-swap", model="qwen3"))

    assert gemini.prompts == []
    assert [r["json"]["model"] for r in llama.requests] == ["qwen3"] * 9


def test_a_language_code_in_other_letter_case_matches_the_existing_translation(media, llama):
    (media / "Movie.en.srt").write_text(SAMPLE_SRT)
    (media / "Movie.zh-TW.srt").write_text("keep me")

    translate(media, target_lang="zh-tw")

    assert llama.requests == []
    assert sorted(p.name for p in media.iterdir()) == ["Movie.en.srt", "Movie.zh-TW.srt"]


def test_a_chosen_gemini_translator_without_an_api_key_writes_nothing(media, llama):
    assert main.client is None
    (media / "Movie.en.srt").write_text(SAMPLE_SRT)

    run_process_movie(media, target_lang="ja",
                      translator=main.Translator(backend="gemini", model="gemini-2.5-pro"))

    assert not (media / "Movie.ja.srt").exists()


def test_a_gemini_default_without_an_api_key_still_translates_locally(media, llama, monkeypatch):
    assert main.client is None
    monkeypatch.setattr(main, "TRANSLATOR_BACKEND", "gemini")
    (media / "Movie.en.srt").write_text(SAMPLE_SRT)

    translate(media)

    assert [r["json"]["model"] for r in llama.requests] == ["translatemgemma"]
    assert lines(media / "Movie.zh-TW.srt")[0] == (500, 1500, "zh-TW: Hello")


def test_only_english_subtitles_in_a_folder_are_translated(media, llama):
    (media / "Movie.en.srt").write_text(SAMPLE_SRT)
    (media / "Movie.fr.srt").write_text(SAMPLE_SRT)

    translate(media)

    assert sorted(p.name for p in media.iterdir()) == ["Movie.en.srt", "Movie.fr.srt", "Movie.zh-TW.srt"]


def test_a_single_english_subtitle_path_translates_that_file_not_its_neighbour(media, llama):
    (media / "A.en.srt").write_text(SAMPLE_SRT)
    (media / "B.en.srt").write_text(SAMPLE_SRT)

    translate(media / "B.en.srt")
    translate(media / "A.en.srt")

    assert sorted(p.name for p in media.iterdir()) == ["A.en.srt", "A.zh-TW.srt", "B.en.srt", "B.zh-TW.srt"]


def test_a_video_path_uses_its_own_english_subtitle(media, llama):
    (media / "Movie.en.srt").write_text(SAMPLE_SRT)
    (media / "Movie.mkv").write_bytes(b"")

    translate(media / "Movie.mkv")

    assert (media / "Movie.zh-TW.srt").exists()


# ---------- the file that was posted is the file that is translated ----------

OTHER_SRT = """1
00:00:09,000 --> 00:00:10,000
This line belongs to episode nine.
"""


def test_a_posted_japanese_subtitle_is_translated_as_japanese(media, llama):
    """The anime case through the endpoint Bazarr posts to: the `.ja.srt` is translated where it
    is, under the same plain `<lang>.srt` name an English source would have written."""
    (media / "S01E09.ja.srt").write_text(SAMPLE_SRT)

    translate(media / "S01E09.ja.srt")

    assert lines(media / "S01E09.zh-TW.srt")[0] == (500, 1500, "zh-TW: Hello")
    assert "professional Japanese (ja) to Traditional Chinese (Taiwan) (zh-TW) translator" in \
        llama.requests[0]["json"]["prompt"]


def test_a_posted_japanese_subtitle_is_never_swapped_for_another_episodes_file(media, llama):
    """The bug this closes: a path that was not an `.en.srt` used to be dropped in favour of the
    first English subtitle in the whole season folder, so posting S01E09's Japanese translated
    S01E01's English and wrote the result as S01E01's. Bazarr posts one path per download, and
    that path is the episode it means."""
    (media / "S01E01.en.srt").write_text(OTHER_SRT)
    (media / "S01E09.ja.srt").write_text(SAMPLE_SRT)

    translate(media / "S01E09.ja.srt")

    assert sorted(p.name for p in media.iterdir()) == ["S01E01.en.srt", "S01E09.ja.srt", "S01E09.zh-TW.srt"]
    assert lines(media / "S01E09.zh-TW.srt")[0] == (500, 1500, "zh-TW: Hello")


def test_a_posted_path_in_no_source_language_is_refused_and_translates_nothing(media, llama):
    """A Chinese subtitle is not a source, and used to send the whole folder's first English
    subtitle to a model under its own name. Nothing else is translated in its place."""
    (media / "S01E01.en.srt").write_text(OTHER_SRT)
    (media / "S01E09.cht.srt").write_text(SAMPLE_SRT)

    translate(media / "S01E09.cht.srt")

    assert llama.requests == []
    assert sorted(p.name for p in media.iterdir()) == ["S01E01.en.srt", "S01E09.cht.srt"]


def test_a_folder_with_both_languages_translates_each_episode_once(media, llama):
    """One source per episode: S01E01 has both, so only its English is translated, and S01E02 has
    only Japanese, so that is what it is translated from."""
    (media / "S01E01.en.srt").write_text(SAMPLE_SRT)
    (media / "S01E01.ja.srt").write_text(SAMPLE_SRT)
    (media / "S01E02.ja.srt").write_text(SAMPLE_SRT)

    translate(media)

    assert sorted(p.name for p in media.iterdir()) == ["S01E01.en.srt", "S01E01.ja.srt", "S01E01.zh-TW.srt", "S01E02.ja.srt", "S01E02.zh-TW.srt"]
    sources = sorted("Japanese" if "Japanese" in r["json"]["prompt"] else "English"
                     for r in llama.requests)
    assert sources == ["English", "Japanese"]


def test_translategemma_is_told_the_source_is_english(media, llama):
    (media / "Movie.en.srt").write_text(SAMPLE_SRT)

    translate(media)

    assert "professional English (en) to Traditional Chinese (Taiwan) (zh-TW) translator" in \
        llama.requests[0]["json"]["prompt"]


def test_nothing_is_saved_when_no_line_was_translated(media, llama):
    llama.status_code = 500
    (media / "Movie.en.srt").write_text(SAMPLE_SRT)

    run_process_movie(media, translator=main.Translator(backend="llama-swap", model="qwen3"))

    assert not (media / "Movie.zh-TW.srt").exists()


def srt(*cues):
    """An SRT of (start_seconds, end_seconds, text) cues."""
    def ts(seconds):
        return f"00:{int(seconds) // 60:02d}:{int(seconds) % 60:02d},{round(seconds % 1 * 1000):03d}"
    return "".join(f"{n}\n{ts(a)} --> {ts(b)}\n{t}\n\n" for n, (a, b, t) in enumerate(cues, 1))


def test_a_long_conversation_with_no_pause_is_one_request(media, llama):
    # Five minutes of back-and-forth, 0.5 s between lines: one paragraph.
    (media / "Movie.en.srt").write_text(srt(*[(i * 3, i * 3 + 2.5, f"Line {i}") for i in range(100)]))

    translate(media)

    assert len(llama.requests) == 1
    assert len(lines(media / "Movie.zh-TW.srt")) == 100


def test_a_pause_between_paragraphs_starts_a_new_request(media, llama, one_request_per_paragraph):
    (media / "Movie.en.srt").write_text(srt((1, 2, "Hi."), (2.5, 3.5, "Hey."), (10, 11, "Later.")))

    translate(media)

    assert [conftest.chunk_lines(r).split() for r in requests_in_line_order(llama)] == [
        ["[0]", "Hi.", "[1]", "Hey."], ["[2]", "Later."]]


# Filling is the request shape of every model but TranslateGemma (main.sends_one_paragraph),
# so the tests about it name a chat model rather than take the TranslateGemma default.
CHAT = main.Translator("llama-swap", "qwen3-14b")


def test_short_paragraphs_travel_together_in_one_request(media, llama):
    """A chat model's chunk is filled to CHUNK_TARGET_CHARS, so the paragraphs of a whole
    scene go in one request instead of one each: a pause still ends a
    paragraph, but a paragraph of a few words no longer buys a round trip of
    its own. These three lines are 20 characters, far under the target."""
    (media / "Movie.en.srt").write_text(srt((1, 2, "Hi."), (2.5, 3.5, "Hey."), (10, 11, "Later.")))

    run_process_movie(media, translator=CHAT)

    assert [conftest.chunk_lines(r).split() for r in requests_in_line_order(llama)] == [
        ["[0]", "Hi.", "[1]", "Hey.", "[2]", "Later."]]
    assert [t for _, _, t in lines(media / "Movie.zh-TW.srt")] == [
        "zh-TW: Hi.", "zh-TW: Hey.", "zh-TW: Later."]


def test_filling_stops_at_the_target_and_the_next_paragraph_starts_a_request(media, llama, monkeypatch):
    # Eleven characters a cue ("[0] Line 0" and a newline): the `[ID] ` prefix counts, because it
    # is part of what the request carries. So the second cue takes the chunk to 22, past a target
    # of 20, and the third starts the next request.
    monkeypatch.setattr(main, "CHUNK_TARGET_CHARS", 20)
    monkeypatch.setattr(main, "CONTEXT_LINES", 0)
    (media / "Movie.en.srt").write_text(srt(*[(i * 10, i * 10 + 2, f"Line {i}") for i in range(6)]))

    run_process_movie(media, translator=CHAT)

    assert [conftest.chunk_lines(r).strip() for r in requests_in_line_order(llama)] == [
        "[0] Line 0\n[1] Line 1", "[2] Line 2\n[3] Line 3", "[4] Line 4\n[5] Line 5"]


def test_a_paragraph_is_never_split_by_the_filling(media, llama, monkeypatch):
    """Filling only ever adds whole paragraphs: an exchange that is already
    past the target is still sent in one piece (only MAX_CHUNK_CHARS cuts a
    paragraph), and the paragraph after it waits for the next request."""
    monkeypatch.setattr(main, "CHUNK_TARGET_CHARS", 10)
    monkeypatch.setattr(main, "CONTEXT_LINES", 0)
    (media / "Movie.en.srt").write_text(srt((1, 2, "Line 0"), (2.5, 3.5, "Line 1"),
                                            (4, 5, "Line 2"), (30, 31, "Line 3")))

    run_process_movie(media, translator=CHAT)

    assert [conftest.chunk_lines(r).strip() for r in requests_in_line_order(llama)] == [
        "[0] Line 0\n[1] Line 1\n[2] Line 2", "[3] Line 3"]


def test_filling_never_takes_a_chunk_over_the_maximum(media, llama, monkeypatch):
    # A target over the maximum must not win: two cues of eleven characters fit 30, a third would
    # not. Eleven, not seven, because the `[ID] ` prefix each line is sent behind is counted.
    monkeypatch.setattr(main, "CHUNK_TARGET_CHARS", 4000)
    monkeypatch.setattr(main, "MAX_CHUNK_CHARS", 30)
    monkeypatch.setattr(main, "CONTEXT_LINES", 0)
    (media / "Movie.en.srt").write_text(srt(*[(i * 10, i * 10 + 2, f"Line {i}") for i in range(5)]))

    run_process_movie(media, translator=CHAT)

    assert [conftest.chunk_lines(r).strip() for r in requests_in_line_order(llama)] == [
        "[0] Line 0\n[1] Line 1", "[2] Line 2\n[3] Line 3", "[4] Line 4"]


def test_a_paragraph_too_long_for_one_request_is_cut_at_its_longest_pause(media, llama, monkeypatch):
    monkeypatch.setattr(main, "MAX_CHUNK_CHARS", 30)
    monkeypatch.setattr(main, "CONTEXT_LINES", 0)
    # Gaps 0.5, 1.5, 0.5 s: the cut falls before line 2.
    (media / "Movie.en.srt").write_text(srt((0, 1, "Line zero"), (1.5, 2.5, "Line one"),
                                            (4, 5, "Line two"), (5.5, 6.5, "Line three")))

    translate(media)

    assert [conftest.chunk_lines(r).strip() for r in requests_in_line_order(llama)] == [
        "[0] Line zero\n[1] Line one", "[2] Line two\n[3] Line three"]


def test_translategemma_is_sent_each_paragraph_alone_with_no_context_lines(media, llama):
    """TranslateGemma's template translates everything it is given and cannot mark
    lines as context, and handed a filled chunk it puts text on the wrong cues. So it
    gets one paragraph per request, even where a chat model's chunk would carry all
    three lines, and no lines from before it."""
    (media / "Movie.en.srt").write_text(srt((1, 2, "Where is he?"), (2.5, 3.5, "Upstairs."),
                                            (10, 11, "Him?")))

    translate(media)

    assert [r["prompt"].split(":\n\n\n", 1)[1] for r in requests_in_line_order(llama)] == [
        "[0] Where is he?\n[1] Upstairs.<end_of_turn>\n<start_of_turn>model\n",
        "[2] Him?<end_of_turn>\n<start_of_turn>model\n"]
    assert [t for _, _, t in lines(media / "Movie.zh-TW.srt")] == [
        "zh-TW: Where is he?", "zh-TW: Upstairs.", "zh-TW: Him?"]


def test_only_the_last_few_lines_with_text_are_sent_as_context(media, llama, monkeypatch, one_request_per_paragraph):
    monkeypatch.setattr(main, "CONTEXT_LINES", 2)
    (media / "Movie.en.srt").write_text(srt((1, 2, "One."), (2.5, 3.5, "Two."), (4, 5, "Three."),
                                            (5.5, 6, "<i></i>"), (20, 21, "Four.")))

    run_process_movie(media, translator=CHAT)

    assert requests_in_line_order(llama)[1]["messages"][1]["content"] == (
        "PREVIOUS LINES (context only, do not translate):\n[1] Two.\n[2] Three.\n\nINPUT:\n[4] Four.")


def test_a_chat_model_gets_the_previous_lines_as_context_only(media, llama, one_request_per_paragraph):
    (media / "Movie.en.srt").write_text(srt((1, 2, "Where is he?"), (10, 11, "Him?")))

    run_process_movie(media, translator=main.Translator("llama-swap", "qwen3-14b"))

    user = requests_in_line_order(llama)[1]["messages"][1]["content"]
    assert user == "PREVIOUS LINES (context only, do not translate):\n[0] Where is he?\n\nINPUT:\n[1] Him?"


def test_gemini_gets_the_previous_lines_as_context_only(media, gemini, one_request_per_paragraph):
    (media / "Movie.en.srt").write_text(srt((1, 2, "Where is he?"), (10, 11, "Him?")))

    run_process_movie(media, translator=main.Translator("gemini", "gemini-2.5-flash-lite"))

    previous, batch = gemini.prompts[1].split("INPUT:")
    assert previous.rstrip().endswith("PREVIOUS LINES (context only, do not translate):\n[0] Where is he?")
    assert batch.strip() == "[1] Him?"
