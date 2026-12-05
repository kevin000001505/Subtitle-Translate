"""Running a benchmark: one model over one test case, read beside the reference.

A registered case (test_benchmark_cases.py) is material and a snapshot. A run is
what turns it into evidence: a fixed sample of paragraphs (GLOSSARY) is translated
by one model and stored next to the source and the human reference, so the operator
can read all three side by side.

The run goes through the job queue as an `op='benchmark'` row, so it shows progress
in the jobs panel, waits for Gemini's daily limit, and is marked rather than lost
when the backend restarts. It writes no subtitle file and moves no badge.

The prompt is the benchmark's own, identical for every model it sends to -
TranslateGemma excepted, since its chat template reads a template of its own on its
own endpoint. Production cannot do this: it builds a different prompt per backend
and neither names a source language other than English.

Seam: the HTTP API, with real subtitle files in the temp media folder, model replies
from the llama-swap and Gemini fakes, and the queue drained with run_all (issue #65).
"""
import asyncio
import os

import benchmark
import jobs
import main

from conftest import (ARRIVAL, SEVERANCE_S01E01, asgi_client, badges_of, episodes_with_streams,
                      folder_view, jellyfin_subtitle_stream, job_updates, media_folder_is_stuck,
                      release_and_finish, request_text, request_within, run_scenario,
                      titles_with_streams)
from test_benchmark_cases import register
from test_library import run_all

# A source subtitle of six paragraphs over seven cues: every gap is longer than
# PARAGRAPH_GAP_MS but the one between cues 2 and 3, which share a paragraph. A
# paragraph is therefore not a cue here, and nothing can quietly swap the two.
SOURCE_SRT = """1
00:00:01,000 --> 00:00:03,000
Why are you here?

2
00:00:10,000 --> 00:00:12,000
I came to listen.

3
00:00:13,000 --> 00:00:14,000
And I am listening.

4
00:00:20,000 --> 00:00:22,000
Then listen well.

5
00:00:30,000 --> 00:00:32,000
I always do.

6
00:00:40,000 --> 00:00:42,000
The ship is leaving.

7
00:00:50,000 --> 00:00:52,000
Then we run.
"""

# The human translation of the same dialogue, timed as a separately authored
# subtitle really is: near the source cues, never exactly on them. It stops after
# the fifth cue, so the last two paragraphs of the source have no reference cue at
# all - the region a run must not sample from, and the only reason coverage here is
# two thirds rather than all of it.
REFERENCE_SRT = """1
00:00:01,200 --> 00:00:03,400
你為什麼在這裡?

2
00:00:09,800 --> 00:00:12,200
我來聽。

3
00:00:12,900 --> 00:00:14,200
我正在聽。

4
00:00:20,100 --> 00:00:22,300
那就好好聽。

5
00:00:30,200 --> 00:00:31,900
我一向如此。
"""

# The paragraphs of SOURCE_SRT that REFERENCE_SRT covers, as the operator reads
# them: (paragraph index, source, reference). The two uncovered paragraphs are not
# here, and no run may sample them.
COVERED = [
    (0, "Why are you here?", "你為什麼在這裡?"),
    (1, "I came to listen.\nAnd I am listening.", "我來聽。\n我正在聽。"),
    (2, "Then listen well.", "那就好好聽。"),
    (3, "I always do.", "我一向如此。"),
]


def a_pair(lib, video, item_id, server_stem, listed, *, source_lang="en", target_lang="zh-TW",
           source=SOURCE_SRT, reference=REFERENCE_SRT):
    """Give this title a real source and reference subtitle on disk, and tell the
    Jellyfin fake it scanned both.

    Both halves are needed: discovery answers from the server's listings, and
    registration opens the files those listings named. Every pair a test wants is
    laid down before the first registration, because the backend reads a server's
    listing once and answers from its cache after that, as a page does."""
    video.with_suffix(f".{source_lang}.srt").write_text(source, encoding="utf-8")
    video.with_suffix(f".{target_lang}.srt").write_text(reference, encoding="utf-8")
    listed(lib.http, item_id,
           jellyfin_subtitle_stream(f"{server_stem}.{source_lang}.srt"),
           jellyfin_subtitle_stream(f"{server_stem}.{target_lang}.srt", lang="zho"))


def only_created(body) -> dict:
    """The one case that registration created, failing with the whole answer when it
    created none."""
    created = body["created"]
    assert len(created) == 1, body
    return created[0]


def a_case(lib, source_lang="en", target_lang="zh-TW", source=SOURCE_SRT, reference=REFERENCE_SRT):
    """Arrival registered as a test case, from a pair really on disk."""
    a_pair(lib, lib.movie / "Arrival.mkv", "m1", ARRIVAL, titles_with_streams,
           source_lang=source_lang, target_lang=target_lang, source=source, reference=reference)
    return only_created(register(lib, source_lang=source_lang, target_lang=target_lang))


def two_cases(lib) -> tuple[dict, dict]:
    """Arrival and Severance S01E01 registered, so a run can hold more than one case
    and one of them can be removed from under it."""
    a_pair(lib, lib.movie / "Arrival.mkv", "m1", ARRIVAL, titles_with_streams)
    a_pair(lib, lib.show / "S01E01.mkv", "e1", SEVERANCE_S01E01, episodes_with_streams)
    return (only_created(register(lib)),
            only_created(register(lib, kind="episode", item_id="e1")))


# The models a run can be given, as the Model picker names them: a local chat model,
# a local TranslateGemma build, and the metered API.
QWEN = {"backend": "llama-swap", "model": "qwen3-14b"}
TRANSLATEGEMMA = {"backend": "llama-swap", "model": "TranslateGemma-4B"}
GEMINI = {"backend": "gemini", "model": "gemini-2.5-flash-lite"}


def start_run(lib, cases, models=(QWEN,), size=None) -> int:
    """Start a run over these cases with these models, as the operator does, and
    answer with the id of the run it created."""
    body = {"cases": [c["id"] for c in cases], "models": list(models)}
    if size is not None:
        body["size"] = size
    response = lib.client.post("/benchmark/runs", json=body)
    assert response.status_code == 200, response.text
    return response.json()["run"]


def run_body(lib, run_id) -> dict:
    response = lib.client.get(f"/benchmark/runs/{run_id}")
    assert response.status_code == 200, response.text
    return response.json()


def results_of(lib, run_id) -> list[dict]:
    """Every paragraph this run holds, in the order the operator reads them."""
    return run_body(lib, run_id)["results"]


def side_by_side(lib, run_id) -> list[tuple]:
    """What the operator reads for each paragraph: its index, the source, the human
    reference, and the model's output."""
    return [(r["paragraph"], r["source"], r["reference"], r["output"])
            for r in results_of(lib, run_id)]


def test_a_run_with_one_model_stores_its_output_for_every_sampled_paragraph(library):
    """Criterion 1: the run completes through the queue and keeps what the model said
    about each paragraph it was given.

    The fake answers every `[ID]` line it is sent with the target language in front
    of it, so each paragraph's output is that paragraph's own cues and no others: the
    context lines sent with the request are answered too, and must not land here."""
    case = a_case(library)

    run = start_run(library, [case])
    run_all()

    assert [(r["paragraph"], r["output"]) for r in results_of(library, run)] == [
        (0, "zh-TW: Why are you here?"),
        (1, "zh-TW: I came to listen.\nzh-TW: And I am listening."),
        (2, "zh-TW: Then listen well."),
        (3, "zh-TW: I always do."),
    ]
    assert [(j["op"], j["status"]) for j in library.client.get("/jobs").json()["jobs"]] \
        == [("benchmark", "done")]


def test_source_reference_and_output_are_read_side_by_side_per_paragraph(library):
    """Criterion 2: a figure is not always enough, so the run keeps the three texts a
    reader needs together.

    The reference of a paragraph is whatever the human subtitle says across that
    paragraph's span, not one cue matched to one cue: paragraph 1 holds two source
    cues and its reference holds the two reference cues that overlap them. Two
    independently authored subtitles merge and split lines, so that correspondence
    is all there is."""
    case = a_case(library)

    run = start_run(library, [case])
    run_all()

    assert side_by_side(library, run) == [
        (index, source, reference, "\n".join(f"zh-TW: {line}" for line in source.splitlines()))
        for index, source, reference in COVERED]


def test_every_non_translategemma_model_receives_the_same_prompt(
        library, llama, gemini, one_request_per_paragraph):
    """Criterion 3: a gap between two models' figures has to be the models.

    Production cannot give them one prompt. It builds Gemini's inline in the
    translate flow and sends it ready-made, and assembles the local chat prompt
    inside the model client, so the two are told different things in different
    words. The benchmark assembles one prompt itself and only the sending differs
    per backend - so the text llama-swap was sent and the text Gemini was sent are
    the same, paragraph for paragraph."""
    case = a_case(library)

    run = start_run(library, [case], models=[QWEN, GEMINI], size=2)
    run_all()

    sent_to_llama = [request_text(request["json"]) for request in llama.requests]
    assert sent_to_llama == gemini.prompts
    assert len(gemini.prompts) == 2, "each model should have been sent the two sampled paragraphs"
    assert {(r["model"], r["paragraph"]) for r in results_of(library, run)} == {
        ("qwen3-14b", 0), ("qwen3-14b", 3), ("gemini-2.5-flash-lite", 0), ("gemini-2.5-flash-lite", 3)}


def test_a_translategemma_model_gets_its_own_template_on_its_own_endpoint(
        library, llama, one_request_per_paragraph):
    """Criterion 4: TranslateGemma is measured as it will actually be used.

    Its chat template reads fields outside the OpenAI format, so it is written out
    by hand and sent to /v1/completions. Handed the benchmark's prompt it would be
    measured on a prompt its template cannot read, which says nothing about the
    model. Every other model gets the benchmark's prompt on the chat endpoint, and
    neither sees the other's."""
    case = a_case(library)

    run = start_run(library, [case], models=[TRANSLATEGEMMA, QWEN], size=1)
    run_all()

    gemma, chat = llama.requests
    assert gemma["url"].endswith("/v1/completions")
    assert gemma["json"]["prompt"].startswith(
        "<start_of_turn>user\nYou are a professional English (en) to "
        "Traditional Chinese (Taiwan) (zh-TW) translator.")
    assert gemma["json"]["prompt"].endswith(
        "[0] Why are you here?<end_of_turn>\n<start_of_turn>model\n")
    assert "RULES" not in gemma["json"]["prompt"], "its template takes no instructions"
    assert chat["url"].endswith("/v1/chat/completions")
    assert "<start_of_turn>" not in request_text(chat["json"])
    # One message, and the benchmark's prompt is the whole of it: what the chat model
    # reads is the prompt and nothing a client added around it.
    assert [m["role"] for m in chat["json"]["messages"]] == ["user"]
    # Both keep the `[ID] text` line contract, so both answers are read back the
    # same way and land beside the same reference.
    assert {(r["model"], r["output"]) for r in results_of(library, run)} == {
        ("TranslateGemma-4B", "zh-TW: Why are you here?"),
        ("qwen3-14b", "zh-TW: Why are you here?")}


def test_the_prompt_names_the_cases_source_language_rather_than_english(library, llama):
    """Criterion 5: a prompt that says "English" over Japanese dialogue invalidates
    every figure the run produces.

    Production has no way to say otherwise - the local prompt hardcodes English in
    its system message and the translate flow has no source language to pass - so
    both branches are checked here: the benchmark's own prompt and TranslateGemma's
    template."""
    case = a_case(library, source_lang="ja")

    start_run(library, [case], models=[QWEN, TRANSLATEGEMMA], size=1)
    run_all()

    for request in llama.requests:
        sent = request_text(request["json"])
        assert "Japanese (ja)" in sent, sent
        assert "English" not in sent, sent
        assert "Traditional Chinese (Taiwan) (zh-TW)" in sent, sent


def paragraphs_of(lib, run_id) -> list[int]:
    """Which paragraphs of the case a run translated, in order."""
    return [r["paragraph"] for r in results_of(lib, run_id)]


def test_the_same_case_and_sample_size_pick_the_same_paragraphs(library, one_request_per_paragraph):
    """Criterion 6: re-running a comparison must change the models and nothing else.

    The four covered paragraphs are 0, 1, 2 and 3, so a sample of two is the first
    and the last of them, every time. A sample of three is a different set, which is
    the point: the size decides the material, never chance."""
    case = a_case(library)

    first = start_run(library, [case], size=2)
    run_all()
    second = start_run(library, [case], size=2)
    run_all()
    third = start_run(library, [case], size=3)
    run_all()

    assert paragraphs_of(library, first) == [0, 3]
    assert paragraphs_of(library, second) == [0, 3]
    assert paragraphs_of(library, third) == [0, 2, 3]


def test_no_sampled_paragraph_falls_outside_the_region_the_reference_covers(library):
    """Criterion 7: a paragraph the reference says nothing about is not evidence.

    The source's last two paragraphs - "The ship is leaving." and "Then we run." -
    have no reference cue at all. Sampling them would score a model against an empty
    string, which looks exactly like a model that translated nothing."""
    case = a_case(library)

    run = start_run(library, [case])
    run_all()

    rows = results_of(library, run)
    assert paragraphs_of(library, run) == [0, 1, 2, 3]
    assert all(row["reference"] for row in rows), rows
    assert [row["source"] for row in rows] == [source for _, source, _ in COVERED]


def test_the_sample_size_defaults_to_thirty_and_is_set_per_run(library, one_request_per_paragraph):
    """The default sample is 30 paragraphs; a case that holds fewer covered
    paragraphs gives all of them, and a run can ask for fewer."""
    case = a_case(library)

    whole = start_run(library, [case])
    run_all()
    small = start_run(library, [case], size=2)
    run_all()

    assert run_body(library, whole)["sample_size"] == 30
    assert len(results_of(library, whole)) == 4      # all this case has reference cover for
    assert run_body(library, small)["sample_size"] == 2
    assert len(results_of(library, small)) == 2


def test_the_run_appears_in_the_jobs_panel_with_progress(
        library, monkeypatch, one_request_per_paragraph):
    """Criterion 8: a comparison is watched from the jobs panel, not from the logs.

    A benchmark row is a job like any other - it is queued behind whatever the queue
    holds, names its case and its model, and reports how far through its sample it
    is. One row per case and model is also why a benchmark run delays translate
    jobs: one job runs at a time (ADR 0001)."""
    case = a_case(library)
    seen = job_updates(monkeypatch)

    start_run(library, [case])
    queued = library.client.get("/jobs").json()["jobs"]
    run_all()

    assert [(j["op"], j["title"], j["model"], j["status"], j["progress"]) for j in queued] == [
        ("benchmark", "Arrival", "qwen3-14b", "queued", 0)]
    reported = [fields["progress"] for fields in seen if "progress" in fields]
    assert reported[:4] == [25.0, 50.0, 75.0, 100.0], reported
    finished = library.client.get("/jobs").json()["jobs"][0]
    assert (finished["status"], finished["progress"]) == ("done", 100)
    assert finished["message"] == "4 paragraphs with qwen3-14b"


def test_a_run_leaves_the_media_folder_and_every_badge_exactly_as_they_were(library):
    """Criterion 9: benchmarking cannot pollute the library.

    It writes no subtitle file, so it cannot overwrite the reference it is scored
    against, and it is not an op a badge reads (jobs: badge_targets), so no card
    moves while it runs or after it finishes. It asks the media server for no
    rescan either: there is nothing new beside the video to find."""
    case = a_case(library)
    folder = folder_view(library.movie)
    badges = badges_of(library.client.get("/library/jellyfin?lang=zh-TW"))

    run = start_run(library, [case])
    run_all()

    assert folder_view(library.movie) == folder
    assert badges_of(library.client.get("/library/jellyfin?lang=zh-TW")) == badges
    assert [call["path"] for call in library.http.calls if call["path"].endswith("/Refresh")] == []
    assert len(results_of(library, run)) == 4, "the run did happen"


def test_a_run_interrupted_by_a_restart_keeps_what_it_finished_and_marks_the_rest(
        library, one_request_per_paragraph):
    """Criterion 10: a long comparison is not thrown away by a restart.

    Each paragraph is stored as it comes back, so the model that finished is still
    in the run after the backend starts again, and the row that was running when it
    stopped is failed with the reason rather than left running for a runner that is
    gone - the recovery the job queue already does for every op."""
    case = a_case(library)
    run = start_run(library, [case], models=[QWEN, TRANSLATEGEMMA], size=2)

    asyncio.run(main.run_next_job())        # the first model finishes
    jobs.claim_next(main.DB_FILE)           # the second is running when the backend stops
    main.init_db()                          # ... and starts again

    listed = {(j["model"], j["status"]): j["message"]
              for j in library.client.get("/jobs").json()["jobs"]}
    assert listed[("TranslateGemma-4B", "failed")] == "Interrupted by a restart"
    assert listed[("qwen3-14b", "done")] == "2 paragraphs with qwen3-14b"
    assert paragraphs_of(library, run) == [0, 3]
    assert {r["model"] for r in results_of(library, run)} == {"qwen3-14b"}


def test_a_run_including_gemini_waits_for_the_daily_limit_instead_of_failing(
        library, gemini, monkeypatch, one_request_per_paragraph):
    """Criterion 11: a comparison that includes Gemini completes later rather than
    being discarded.

    The limit is the job queue's, and it keys on the backend, not the operation: the
    Gemini row waits with the note every held-back Gemini job shows, and the local
    model's row runs on past it."""
    monkeypatch.setattr(main, "get_calls_last_24h", lambda: main.DAILY_LIMIT)
    case = a_case(library)

    run = start_run(library, [case], models=[GEMINI, QWEN], size=1)
    run_all()

    listed = {(j["model"], j["status"]): j["message"]
              for j in library.client.get("/jobs").json()["jobs"]}
    assert listed[("gemini-2.5-flash-lite", "queued")] == "Waiting for Gemini's daily limit"
    assert listed[("qwen3-14b", "done")] == "1 paragraphs with qwen3-14b"
    assert gemini.prompts == []
    assert {r["backend"] for r in results_of(library, run)} == {"llama-swap"}


def test_a_run_records_the_prompt_and_the_temperature_it_used(
        library, llama, gemini, one_request_per_paragraph):
    """The figures come from sampled output, so what the run was made with is stored
    with it: near-identical scores at this temperature are not a ranking, and a run
    from last month is only comparable against today's if both prompts are known.

    Recorded, not described: every fixed line of the prompt the run holds is a line
    the models were really sent."""
    case = a_case(library)

    run = start_run(library, [case], models=[QWEN, GEMINI], size=1)
    run_all()

    record = run_body(library, run)
    assert record["temperature"] == 0.2
    fixed = [line for line in record["prompt"].splitlines() if line and "{" not in line]
    assert len(fixed) >= 5, record["prompt"]
    for line in fixed:
        assert line in gemini.prompts[0], line
        assert line in request_text(llama.requests[0]["json"]), line
    assert llama.requests[0]["json"]["temperature"] == 0.2
    assert gemini.configs == [{"temperature": 0.2}]
    # Past runs are listed with what each holds, so one can be found again later.
    assert [(r["id"], r["sample_size"], r["paragraphs"]) for r in
            library.client.get("/benchmark/runs").json()["runs"]] == [(run, 1, 2)]


def test_a_run_over_a_case_that_is_not_registered_is_refused(library):
    """A run is started by case id, and an id nobody registered is a mistake worth
    hearing about at the request: nothing is queued and no run is opened, so the
    operator does not go looking for results that were never going to arrive."""
    a_case(library)

    response = library.client.post("/benchmark/runs",
                                   json={"cases": [99], "models": [QWEN]})

    assert response.status_code == 404
    assert library.client.get("/jobs").json()["jobs"] == []
    assert library.client.get("/benchmark/runs").json()["runs"] == []


def test_a_run_with_a_gemini_model_is_refused_while_gemini_is_not_configured(library):
    """The library fixture has no Gemini key, so a run naming a Gemini model is
    refused the way a translate job is: at the request, rather than by a row that
    fails much later for a reason the operator cannot act on."""
    case = a_case(library)

    response = library.client.post("/benchmark/runs",
                                   json={"cases": [case["id"]], "models": [GEMINI]})

    assert response.status_code == 400
    assert library.client.get("/jobs").json()["jobs"] == []


def test_a_case_removed_after_its_run_was_queued_fails_only_its_own_row(
        library, one_request_per_paragraph):
    """A case can be removed while its run is still waiting in the queue. The row
    says so and the rest of the run goes on: one missing case must not cost the
    others."""
    first, second = two_cases(library)
    run = start_run(library, [first, second], size=1)

    assert library.client.delete(f"/benchmark/cases/{first['id']}").status_code == 200
    run_all()

    assert {(j["title"], j["status"]): j["message"]
            for j in library.client.get("/jobs").json()["jobs"]}[("Arrival", "failed")] \
        == "This test case has been removed"
    assert [r["case"] for r in results_of(library, run)] == ["Severance S01E01"]


def test_a_run_whose_source_subtitle_is_gone_says_so(library):
    """Only the reference is snapshotted - the source is read from disk at run time -
    so a source subtitle that has been moved or deleted since registration is found
    out here. The row fails with the file it could not read, and nothing is stored
    against an empty source."""
    case = a_case(library)
    (library.movie / "Arrival.en.srt").unlink()

    run = start_run(library, [case])
    run_all()

    assert [(j["status"], j["message"]) for j in library.client.get("/jobs").json()["jobs"]] == [
        ("failed", "Could not read Arrival.en.srt")]
    assert results_of(library, run) == []


def test_a_run_whose_source_no_longer_meets_its_reference_says_so(library):
    """A source subtitle replaced since registration - another release, timed
    differently - can leave no paragraph the snapshot has anything to say about.

    That is reported, not stored: a run of no paragraphs reads as a model that
    translated nothing, and the two could not be told apart."""
    case = a_case(library)
    (library.movie / "Arrival.en.srt").write_text("""1
01:00:01,000 --> 01:00:03,000
Why are you here?
""", encoding="utf-8")

    run = start_run(library, [case])
    run_all()

    assert [(j["status"], j["message"]) for j in library.client.get("/jobs").json()["jobs"]] == [
        ("failed", "No paragraph of this case has a reference cue to score against")]
    assert results_of(library, run) == []


def test_a_run_reads_the_source_subtitle_in_the_media_pool(
        media_stall, library, monkeypatch, one_request_per_paragraph):
    """A run opens one file: the case's source subtitle, because only the reference
    was snapshotted.

    A stalled media folder may hold the run for as long as it takes - a job is
    allowed to wait that long. What it must not hold is the service: the read
    happens in the media pool (GLOSSARY), so every page keeps answering while the
    run waits, and once the folder answers the run finishes as usual.

    The harness holds one module's file access, and a run's read is benchmark.py's,
    so a read moved anywhere else fails this test rather than quietly putting the
    media folder back in front of the event loop."""
    monkeypatch.setattr(benchmark, "os", os)
    media_stall.install(monkeypatch, module=benchmark)
    case = a_case(library)
    run = start_run(library, [case], size=1)
    media_stall.stall()

    async def scenario():
        async with asgi_client() as client:
            working = asyncio.create_task(main.run_next_job())
            assert await media_folder_is_stuck(media_stall), "the run opened no subtitle file"
            assert not working.done(), "the run answered without reading the source"

            for path in ("/jobs", "/benchmark/cases", f"/benchmark/runs/{run}"):
                response = await request_within(client, "GET", path)
                assert response.status_code == 200, path

            await release_and_finish(media_stall, working)

    run_scenario(scenario())

    assert [(r["paragraph"], r["output"]) for r in results_of(library, run)] == [
        (0, "zh-TW: Why are you here?")]


def test_a_sampled_paragraph_is_sent_with_the_lines_before_it_as_context(
        library, llama, one_request_per_paragraph):
    """Context lines (GLOSSARY) matter more here than in a translate job: a run's
    paragraphs are scattered across the title, so without the cues just before one
    its first line is translated blind.

    They are context and not material: the reply may translate them too, as the
    fake does, and only the paragraph's own lines are kept."""
    case = a_case(library)

    run = start_run(library, [case], size=2)        # paragraphs 0 and 3
    run_all()

    first, second = (request_text(request["json"]) for request in llama.requests)
    assert "PREVIOUS LINES (context only" not in first, "nothing comes before the first paragraph"
    assert ("PREVIOUS LINES (context only, do not translate):\n"
            "[0] Why are you here?\n[1] I came to listen.\n"
            "[2] And I am listening.\n[3] Then listen well.\n") in second
    assert second.index("PREVIOUS LINES (context only") < second.index("INPUT:\n")
    assert [r["output"] for r in results_of(library, run)] == [
        "zh-TW: Why are you here?", "zh-TW: I always do."]


# ================= THE REQUEST: A FILLED CHUNK, SCORED PER PARAGRAPH =================
# A translate job fills each request's chunk with consecutive whole paragraphs up to
# PARAGRAPH_TARGET_CHARS (GLOSSARY: Chunk). A run sends that same chunk and scores
# every covered paragraph inside it on its own cues (ADR 0003), so a run measures
# whether a model holds the `[ID]` contract across a request the size a job sends.
# SOURCE_SRT is 140-odd characters all told, so its six paragraphs fill one chunk -
# which is why the tests above about one paragraph per request take the
# one_request_per_paragraph fixture, and these do not.


def inputs_of(llama) -> list[str]:
    """The INPUT block of each request a run sent, as the model was given it: one
    entry per request, so the length is how many round trips the run spent."""
    return [request_text(r["json"]).split("INPUT:\n", 1)[1].strip() for r in llama.requests]


def test_a_run_sends_the_filled_chunk_a_translate_job_would_send(library, llama):
    """A run's request is a job's request. Every paragraph of this source rides in
    one chunk, exactly as `fill_chunks` would assemble it for a translate job, so
    the model is asked to keep seven lines numbered and in order in one reply
    instead of one or two.

    That is the whole point: the `unusable` and `echoed` categories are
    length-sensitive, and a run that asked for 140 characters at a time could never
    show a model dropping a line across 2000 (ADR 0002's open consequence)."""
    case = a_case(library)

    run = start_run(library, [case])
    run_all()

    assert inputs_of(llama) == [
        "[0] Why are you here?\n[1] I came to listen.\n[2] And I am listening.\n"
        "[3] Then listen well.\n[4] I always do.\n[5] The ship is leaving.\n[6] Then we run."]
    assert [(r["paragraph"], r["output"]) for r in results_of(library, run)] == [
        (0, "zh-TW: Why are you here?"),
        (1, "zh-TW: I came to listen.\nzh-TW: And I am listening."),
        (2, "zh-TW: Then listen well."),
        (3, "zh-TW: I always do."),
    ]


def test_an_uncovered_paragraph_a_request_carries_is_sent_but_never_stored(library, llama):
    """The chunk is job-shaped, so it carries whatever paragraphs come next in the
    source - including the two this case's reference stops short of. Those are
    translated along with the rest and then dropped: a paragraph with no reference
    cue cannot be scored against anything, and ADR 0002 keeps it out of the chrF
    pair rather than scoring it against nothing.

    So the request grows to a job's size while the stored rows stay exactly the
    paragraphs that have reference cover."""
    case = a_case(library)

    run = start_run(library, [case])
    run_all()

    sent, = inputs_of(llama)
    assert "[5] The ship is leaving." in sent and "[6] Then we run." in sent
    assert paragraphs_of(library, run) == [0, 1, 2, 3], "the two uncovered paragraphs are not rows"
    assert [r["source"] for r in results_of(library, run)] == [source for _, source, _ in COVERED]


def test_a_translategemma_run_asks_for_each_covered_paragraph_alone(library, llama):
    """A translate job sends TranslateGemma one paragraph per request with no context
    lines (main.sends_one_paragraph), so a run does too. The sample is still the
    filled chunk a chat model is sent, so both are scored on the same paragraphs;
    the two uncovered paragraphs at the end would be scored against nothing, so they
    are not sent at all."""
    case = a_case(library)

    run = start_run(library, [case], models=[TRANSLATEGEMMA, QWEN])
    run_all()

    gemma = [r["json"]["prompt"].split(":\n\n\n", 1)[1].split("<end_of_turn>", 1)[0]
             for r in llama.requests if "prompt" in r["json"]]
    assert gemma == ["[0] Why are you here?", "[1] I came to listen.\n[2] And I am listening.",
                     "[3] Then listen well.", "[4] I always do."]
    rows = results_of(library, run)
    assert [(r["paragraph"], r["request"]) for r in rows if r["model"] == "TranslateGemma-4B"] == [
        (0, 0), (1, 1), (2, 2), (3, 3)]
    assert [r["paragraph"] for r in rows if r["model"] == "qwen3-14b"] == [0, 1, 2, 3]


def test_geminis_daily_limit_counts_a_runs_requests_not_the_paragraphs_it_scores(
        library, gemini, monkeypatch):
    """The daily limit counts calls, and a run spends one call per request rather than
    one per scored paragraph. One call is left here and this run needs exactly one, so
    it runs; counting the four paragraphs it goes on to store would hold it back for a
    limit it never reaches.

    LIMIT_HEADROOM is the job queue's own separate gate - it starts no Gemini job at
    all while fewer than that many calls remain - and it is lowered here so the run's
    own check is the only thing deciding."""
    monkeypatch.setattr(main, "LIMIT_HEADROOM", 0)
    monkeypatch.setattr(main, "get_calls_last_24h", lambda: main.DAILY_LIMIT - 1)
    case = a_case(library)

    run = start_run(library, [case], models=[GEMINI])
    run_all()

    assert [(j["model"], j["status"]) for j in library.client.get("/jobs").json()["jobs"]] == [
        ("gemini-2.5-flash-lite", "done")]
    assert len(gemini.prompts) == 1, "one request, not one per paragraph"
    assert paragraphs_of(library, run) == [0, 1, 2, 3]


# `size` is a ceiling on the paragraphs a run stores, not on the requests it sends. A
# chunk is indivisible, so a run fits whole chunks under that ceiling and spreads them
# across the covered region (ADR 0003). These two tests use a source built to a known
# chunk shape, because SOURCE_SRT is one chunk whatever the budget.

def long_pair(paragraphs: int = 24, chars: int = 250) -> tuple[str, str]:
    """A source of `paragraphs` one-cue paragraphs of `chars` characters each, and a
    reference covering every one of them.

    At the default PARAGRAPH_TARGET_CHARS of 2000 a chunk fills after eight of these
    paragraphs, so 24 of them are exactly three chunks of eight - the shape both tests
    below count on. Every gap is over PARAGRAPH_GAP_MS, so a cue is a paragraph here.
    """
    def stamp(ms: int) -> str:
        return f"00:{ms // 60000:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"

    def srt(offset: int, text) -> str:
        return "".join(
            f"{i + 1}\n"
            f"{stamp(i * 10000 + offset)} --> {stamp(i * 10000 + offset + 2000)}\n"
            f"{text(i)}\n\n"
            for i in range(paragraphs))
    return (srt(0, lambda i: f"Line {i} " + "a" * (chars - len(f"Line {i} "))),
            srt(100, lambda i: f"參考 {i}"))


def requests_of(lib, run_id) -> list[int]:
    """The request each stored paragraph was answered in, in reading order: one value
    per row, and the same value for every paragraph that shared a reply."""
    return [r["request"] for r in results_of(lib, run_id)]


def test_a_run_fits_whole_chunks_under_its_paragraph_budget(library, llama):
    """`size` bounds the paragraphs a run stores, as it always did. This source is three
    chunks of eight covered paragraphs; a budget of 20 pays for two of them and not for
    the third, so the run stores 16 rows and spends two requests rather than 20.

    The two it sends are the first and the last, not the first two: the spread is taken
    across the whole covered region every time it widens, because a run that sampled the
    opening of a title and stopped would say nothing about the rest of it."""
    source, reference = long_pair()
    case = a_case(library, source=source, reference=reference)

    run = start_run(library, [case], size=20)
    run_all()

    assert len(llama.requests) == 2, "two chunks, not twenty paragraphs"
    assert paragraphs_of(library, run) == list(range(0, 8)) + list(range(16, 24))
    assert requests_of(library, run) == [0] * 8 + [16] * 8
    assert len(results_of(library, run)) <= 20, "the budget is a ceiling"


def test_a_single_chunk_larger_than_the_budget_is_still_sent_whole(library, llama):
    """A chunk cannot be split, so the budget has a floor of one request: a run that
    could not afford even its first chunk would otherwise store nothing and report that
    the case has no reference cover, which is false.

    So a budget below one chunk's worth buys exactly one chunk, and the run stores more
    paragraphs than its size. That is the one case where a run's `paragraphs` count
    exceeds its `sample_size`."""
    source, reference = long_pair()
    case = a_case(library, source=source, reference=reference)

    run = start_run(library, [case], size=5)
    run_all()

    assert len(llama.requests) == 1
    assert paragraphs_of(library, run) == list(range(0, 8)), "eight stored against a budget of five"
    assert [(j["status"], j["message"]) for j in library.client.get("/jobs").json()["jobs"]] == [
        ("done", "8 paragraphs with qwen3-14b")]
