"""Reporting contract failures, echoes, and retries per model in a benchmark run.

A contract failure never contributes to a model's chrF figure: "translated badly"
and "could not follow the output contract" stay separate problems. Three categories
are classified per paragraph, named after TranslationOutcome so the two read alike:
  - unusable: reply did not carry back every visible [ID] line it was given
  - unanswered: reply was never received
  - echoed: reply returned the source untranslated

A model with some failures still reports a corpus chrF over the paragraphs it did
answer, with its contract-failure counts and retries consumed reported beside that
score.

Seam: the HTTP API through the `library` fixture, with the llama-swap and Gemini
fakes returning malformed replies, echoes, and transient errors (issue #68).
"""
import sqlite3

from fastapi.testclient import TestClient

import benchmark
import jobs
import main
import translate_gemma

from conftest import FakeResponse, request_text
from test_benchmark_runs import (GEMINI, QWEN, TRANSLATEGEMMA, a_case, results_of, run_body,
                                 start_run)
from test_benchmark_scores import PERFECT, models_of, paragraph_of
from test_library import run_all


def _patch_llama(monkeypatch, llama, handler):
    """Intercept llama-swap POSTs with handler(req_json, default_response) -> FakeResponse."""
    original = llama.post

    def patched(url, headers=None, json=None, timeout=None):
        response = original(url, headers=headers, json=json, timeout=timeout)
        return handler(json, response)

    monkeypatch.setattr(translate_gemma.requests, "post", patched)


def test_a_reply_missing_lines_is_recorded_as_unusable_and_excluded_from_chrf(
        library, llama, monkeypatch, one_request_per_paragraph):
    """Criterion 1 & 5: dropping a line (or merging / renumbering / emitting prose
    without IDs) marks the paragraph unusable with chrf=None and excludes it from
    the model's corpus chrF, while the remaining valid paragraphs still score."""
    llama.answers = PERFECT

    def drop_line_on_paragraph_1(req_json, response):
        # Paragraph 1 has cues [1] and [2]; drop [2] so the reply misses a line.
        if "INPUT:\n[1] I came to listen." in request_text(req_json):
            return FakeResponse(200, "[1] 我來聽。")
        return response

    _patch_llama(monkeypatch, llama, drop_line_on_paragraph_1)
    case = a_case(library)

    run = start_run(library, [case])
    run_all()

    bad = paragraph_of(library, run, 1)
    assert bad["status"] == "unusable"
    assert bad["chrf"] is None
    assert bad["output"] == "我來聽。", "partial output stays readable beside the failure status"

    model, = models_of(library, run)
    assert (model["paragraphs"], model["scored"], model["chrf"]) == (4, 3, 100.0)
    assert model["contract_failures"] == {"total": 1, "unusable": 1, "unanswered": 0, "echoed": 0}
    assert model["cases"][0]["scored"] == 3
    assert model["cases"][0]["chrf"] == 100.0
    assert model["cases"][0]["contract_failures"] == {
        "total": 1, "unusable": 1, "unanswered": 0, "echoed": 0}


def test_prose_without_ids_renumbered_ids_and_blank_lines_are_all_unusable(
        library, llama, monkeypatch, one_request_per_paragraph):
    """All malformed contract variants - no [ID] lines, renumbered IDs, and blank
    translations for a visible cue - classify as unusable and never enter chrF."""
    llama.answers = PERFECT

    def malform_three(req_json, response):
        sent = request_text(req_json)
        if "[0] Why are you here?" in sent and "INPUT:\n[0]" in sent:
            return FakeResponse(200, "你為什麼在這裡?")                    # no [ID]
        if "[1] I came to listen." in sent and "INPUT:\n[1]" in sent:
            return FakeResponse(200, "[1] 我來聽。\n[2] ")                  # blank cue [2]
        if "[3] Then listen well." in sent and "INPUT:\n[3]" in sent:
            return FakeResponse(200, "[1] 那就好好聽。")                    # renumbered from 1
        return response

    _patch_llama(monkeypatch, llama, malform_three)
    case = a_case(library)

    run = start_run(library, [case])
    run_all()

    statuses = [(r["paragraph"], r["status"], r["chrf"]) for r in results_of(library, run)]
    assert statuses == [
        (0, "unusable", None),
        (1, "unusable", None),
        (2, "unusable", None),
        (3, "ok", 100.0),
    ]
    model, = models_of(library, run)
    assert (model["paragraphs"], model["scored"], model["chrf"]) == (4, 1, 100.0)
    assert model["contract_failures"] == {"total": 3, "unusable": 3, "unanswered": 0, "echoed": 0}


def test_a_reply_never_received_is_recorded_as_unanswered_apart_from_unusable(
        library, llama, monkeypatch, one_request_per_paragraph):
    """Criterion 2: HTTP/transport failure (no reply received) is recorded in its
    own 'unanswered' category, distinct from 'unusable', and excluded from chrF."""
    llama.answers = PERFECT

    def fail_paragraph_2(req_json, response):
        if "INPUT:\n[3] Then listen well." in request_text(req_json):
            return FakeResponse(503, "model crashed")
        return response

    _patch_llama(monkeypatch, llama, fail_paragraph_2)
    case = a_case(library)

    run = start_run(library, [case])
    run_all()

    missed = paragraph_of(library, run, 2)
    assert missed["status"] == "unanswered"
    assert missed["chrf"] is None
    assert missed["output"] == ""
    assert missed["retries"] == 2

    model, = models_of(library, run)
    assert (model["paragraphs"], model["scored"], model["chrf"]) == (4, 3, 100.0)
    assert model["contract_failures"] == {"total": 1, "unusable": 0, "unanswered": 1, "echoed": 0}
    assert model["retries"] == 2


def test_output_echoing_the_source_untranslated_is_recorded_as_echoed_and_excluded(
        library, llama, monkeypatch, one_request_per_paragraph):
    """Criterion 3 & 4: returning the source lines untranslated is classified as
    'echoed' per paragraph, stored so the operator can read the echoed text, and
    excluded from chrF."""
    llama.answers = PERFECT

    def echo_paragraphs_0_and_1(req_json, response):
        sent = request_text(req_json)
        if "INPUT:\n[0] Why are you here?" in sent:
            return FakeResponse(200, "[0] Why are you here?")
        if "INPUT:\n[1] I came to listen." in sent:
            return FakeResponse(200, "[1] I came to listen.\n[2] And I am listening.")
        return response

    _patch_llama(monkeypatch, llama, echo_paragraphs_0_and_1)
    case = a_case(library)

    run = start_run(library, [case])
    run_all()

    p0, p1 = paragraph_of(library, run, 0), paragraph_of(library, run, 1)
    assert (p0["status"], p0["chrf"], p0["output"]) == ("echoed", None, "Why are you here?")
    assert (p1["status"], p1["chrf"], p1["output"]) == (
        "echoed", None, "I came to listen.\nAnd I am listening.")

    model, = models_of(library, run)
    assert (model["paragraphs"], model["scored"], model["chrf"]) == (4, 2, 100.0)
    assert model["contract_failures"] == {"total": 2, "unusable": 0, "unanswered": 0, "echoed": 2}


def test_all_three_categories_are_counted_separately_beside_the_score(
        library, llama, monkeypatch, one_request_per_paragraph):
    """Criterion 4 & 5: one model hitting all three failure modes on different
    paragraphs reports each count separately beside the chrF of its one valid
    paragraph, and ranks cleanly beside a healthy model."""
    llama.model_answers = {
        "qwen3-14b": PERFECT,
        "TranslateGemma-4B": PERFECT,
    }

    def break_qwen(req_json, response):
        if req_json["model"] != "qwen3-14b":
            return response
        sent = request_text(req_json)
        if "INPUT:\n[0] Why are you here?" in sent:
            return FakeResponse(200, "no markers at all")           # unusable
        if "INPUT:\n[1] I came to listen." in sent:
            return FakeResponse(500, "boom")                        # unanswered
        if "INPUT:\n[3] Then listen well." in sent:
            return FakeResponse(200, "[3] Then listen well.")       # echoed
        return response                                             # paragraph 3: ok (100.0)

    _patch_llama(monkeypatch, llama, break_qwen)
    case = a_case(library)

    run = start_run(library, [case], models=[QWEN, TRANSLATEGEMMA])
    run_all()

    by_model = {m["model"]: m for m in models_of(library, run)}
    assert by_model["TranslateGemma-4B"]["scored"] == 4
    assert by_model["TranslateGemma-4B"]["chrf"] == 100.0
    assert by_model["TranslateGemma-4B"]["contract_failures"] == {
        "total": 0, "unusable": 0, "unanswered": 0, "echoed": 0}

    qwen = by_model["qwen3-14b"]
    assert (qwen["paragraphs"], qwen["scored"], qwen["chrf"]) == (4, 1, 100.0)
    assert qwen["contract_failures"] == {"total": 3, "unusable": 1, "unanswered": 1, "echoed": 1}
    assert qwen["retries"] == 2


def test_missing_lines_takes_precedence_over_echo_on_the_same_paragraph(
        library, llama, monkeypatch, one_request_per_paragraph):
    """A reply that both drops a cue and echoes the remaining cue is 'unusable'
    first, matching translate_single_subtitle's precedence."""
    llama.answers = PERFECT

    def drop_and_echo(req_json, response):
        if "INPUT:\n[1] I came to listen." in request_text(req_json):
            return FakeResponse(200, "[1] I came to listen.")       # echoed [1], dropped [2]
        return response

    _patch_llama(monkeypatch, llama, drop_and_echo)
    case = a_case(library)

    run = start_run(library, [case])
    run_all()

    assert paragraph_of(library, run, 1)["status"] == "unusable"


def test_non_letter_cues_and_empty_styling_cues_do_not_trigger_false_failures(
        library, llama, monkeypatch, one_request_per_paragraph):
    """A lone music note ('♪') staying '♪' is not an echo, and an empty/styling-only
    cue omitted by the model is not unusable.

    Neither reaches a model any more: `main.is_translatable` keeps a cue of fewer than two letters
    out of every chunk, so the '♪' and the `<i></i>` are never asked about and can fail nothing.
    That is why one paragraph is scored here and not two - the '♪' was a paragraph of its own,
    eight seconds before the dialogue - and why 'Hello.' and 'Goodbye.' are scored as one: with the
    styling cue between them left out they sit 1.5 s apart, inside GAP_THRESHOLD_MS."""
    source = """1
00:00:01,000 --> 00:00:02,000
♪

2
00:00:10,000 --> 00:00:12,000
Hello.

3
00:00:12,500 --> 00:00:13,000
<i></i>

4
00:00:13,500 --> 00:00:15,000
Goodbye.
"""
    reference = """1
00:00:01,000 --> 00:00:02,000
♪

2
00:00:10,000 --> 00:00:15,000
你好。
再見。
"""
    llama.answers = {"♪": "♪", "Hello.": "你好。", "Goodbye.": "再見。"}

    def omit_styling_cue(req_json, response):
        if "INPUT:\n[1] Hello." in request_text(req_json):
            return FakeResponse(200, "[1] 你好。\n[3] 再見。")
        return response

    _patch_llama(monkeypatch, llama, omit_styling_cue)
    case = a_case(library, source=source, reference=reference)

    run = start_run(library, [case])
    run_all()

    rows = results_of(library, run)
    assert [(r["paragraph"], r["status"], r["chrf"]) for r in rows] == [(0, "ok", 100.0)]
    model, = models_of(library, run)
    assert model["contract_failures"] == {"total": 0, "unusable": 0, "unanswered": 0, "echoed": 0}


def test_retries_consumed_are_visible_per_model_for_llama_swap_and_gemini(
        library, llama, gemini, monkeypatch, one_request_per_paragraph):
    """Criterion 6: transient errors that recover on retry still score normally
    while reporting the exact retries consumed per model."""
    llama.answers = PERFECT
    llama_attempts = {}

    def flaky_llama(req_json, response):
        key = request_text(req_json)
        n = llama_attempts.get(key, 0) + 1
        llama_attempts[key] = n
        # Paragraph 0 fails once then succeeds (1 retry); paragraph 3 fails twice then succeeds (2 retries).
        if "INPUT:\n[0] Why are you here?" in key and n == 1:
            return FakeResponse(502, "reloading")
        if "INPUT:\n[4] I always do." in key and n <= 2:
            return FakeResponse(503, "busy")
        return response

    _patch_llama(monkeypatch, llama, flaky_llama)

    orig_gemini = gemini.generate_content
    gemini_calls = {"n": 0}

    async def flaky_gemini(model, contents, config=None):
        gemini_calls["n"] += 1
        if gemini_calls["n"] == 1:
            raise RuntimeError("transient 503")
        return await orig_gemini(model, contents, config=config)

    monkeypatch.setattr(gemini, "generate_content", flaky_gemini)
    case = a_case(library)

    run = start_run(library, [case], models=[QWEN, GEMINI], size=2)
    run_all()

    by_model = {m["model"]: m for m in models_of(library, run)}
    assert by_model["qwen3-14b"]["retries"] == 3, "1 retry on paragraph 0 + 2 retries on paragraph 3"
    assert by_model["qwen3-14b"]["scored"] == 2
    assert by_model["qwen3-14b"]["chrf"] == 100.0
    assert by_model["qwen3-14b"]["cases"][0]["retries"] == 3

    assert by_model["gemini-2.5-flash-lite"]["retries"] == 1, "1 retry on first paragraph"
    assert by_model["gemini-2.5-flash-lite"]["scored"] == 2
    assert by_model["gemini-2.5-flash-lite"]["cases"][0]["retries"] == 1


def test_a_model_with_only_contract_failures_sorts_below_scored_models(
        library, llama, one_request_per_paragraph):
    """A model with zero scored paragraphs reports chrf=None beside its failure
    counts and sorts beneath every model that produced a numeric score."""
    llama.model_answers = {"qwen3-14b": PERFECT}
    llama.failing_models.add("broken-model")
    broken = {"backend": "llama-swap", "model": "broken-model"}
    case = a_case(library)

    run = start_run(library, [case], models=[broken, QWEN], size=2)
    run_all()

    models = models_of(library, run)
    assert [(m["model"], m["chrf"], m["scored"], m["contract_failures"]["unanswered"])
            for m in models] == [
        ("qwen3-14b", 100.0, 2, 0),
        ("broken-model", None, 0, 2),
    ]


def test_a_database_from_before_contract_failure_columns_migrates_cleanly(
        library, llama, one_request_per_paragraph):
    """Existing databases created before #68 lack status and retries columns;
    init_db() adds them with safe defaults so past runs remain readable."""
    llama.answers = PERFECT
    case = a_case(library)
    run = start_run(library, [case], size=2)
    run_all()

    with sqlite3.connect(main.DB_FILE) as conn:
        conn.execute("ALTER TABLE benchmark_results DROP COLUMN status")
        conn.execute("ALTER TABLE benchmark_results DROP COLUMN retries")
    main.init_db()

    response = TestClient(main.app, raise_server_exceptions=False).get(f"/benchmark/runs/{run}")
    assert response.status_code == 200
    body = response.json()
    assert [(r["status"], r["retries"]) for r in body["results"]] == [("ok", 0), ("ok", 0)]
    model, = body["models"]
    assert (model["scored"], model["chrf"], model["retries"]) == (2, 100.0, 0)
    assert model["contract_failures"] == {"total": 0, "unusable": 0, "unanswered": 0, "echoed": 0}


# ================= CONTRACT FAILURES INSIDE A FILLED CHUNK =================
# A run's request is the filled chunk a translate job sends, and every covered
# paragraph inside it is classified on its own cues (ADR 0003). SOURCE_SRT fills one
# chunk, so these two tests send a single request and read four paragraphs off it.


def test_a_paragraph_whose_line_the_reply_dropped_fails_alone_inside_its_request(
        library, llama, monkeypatch):
    """The failure this change exists to measure. One reply carries the whole chunk,
    and it comes back missing the second line of paragraph 1 - the renumber-or-drop a
    small model makes across 40-odd lines and never across two.

    Only that paragraph is unusable with chrf=None. Its neighbours in the same reply
    keep their own status and their own figure, because `evaluate_reply` classifies
    each paragraph on the cue ids that paragraph holds. One lost line costs one
    paragraph of evidence, not the whole request."""
    llama.answers = PERFECT

    def drop_a_line_of_paragraph_1(req_json, response):
        # Paragraph 1 holds cues [1] and [2]; [2] never comes back.
        kept = [line for line in response.text.splitlines() if not line.startswith("[2] ")]
        return FakeResponse(200, "\n".join(kept))

    _patch_llama(monkeypatch, llama, drop_a_line_of_paragraph_1)
    case = a_case(library)

    run = start_run(library, [case])
    run_all()

    assert len(llama.requests) == 1, "one filled chunk, so one reply to lose a line from"
    assert [(r["paragraph"], r["status"], r["chrf"]) for r in results_of(library, run)] == [
        (0, "ok", 100.0), (1, "unusable", None), (2, "ok", 100.0), (3, "ok", 100.0)]
    model, = models_of(library, run)
    assert (model["scored"], model["chrf"]) == (3, 100.0)
    assert model["contract_failures"] == {"total": 1, "unusable": 1, "unanswered": 0, "echoed": 0}


def test_a_requests_retries_are_reported_once_however_many_paragraphs_it_carries(
        library, llama, monkeypatch):
    """A retry belongs to the request, not to a paragraph: one round trip was spent
    twice, whatever the chunk carried.

    Every row of the chunk stores the chunk's count, so a row read on its own still
    says what its answer cost, and the run's figure counts each request once instead
    of multiplying the retry by the paragraphs that rode along."""
    llama.answers = PERFECT
    attempts = {"n": 0}

    def fail_the_first_attempt(req_json, response):
        attempts["n"] += 1
        return FakeResponse(502, "reloading") if attempts["n"] == 1 else response

    _patch_llama(monkeypatch, llama, fail_the_first_attempt)
    case = a_case(library)

    run = start_run(library, [case])
    run_all()

    rows = results_of(library, run)
    assert [r["retries"] for r in rows] == [1, 1, 1, 1], "each row says what its reply cost"
    model, = models_of(library, run)
    assert model["retries"] == 1, "one request retried once, not four paragraphs retried once"
    assert model["cases"][0]["retries"] == 1


def test_a_database_from_before_the_request_column_still_counts_its_retries_once(
        library, llama, monkeypatch, one_request_per_paragraph):
    """A run stored before a request became a filled chunk has no `request` on any row,
    and its retries were per paragraph because its requests were.

    `init_db` adds the nullable column, and `_retries` counts such a row by its own
    paragraph instead of by a request it never had - so the figure the operator read
    before the migration is the figure they read after it. The retries here are
    non-zero on purpose: a legacy row with zero retries cannot tell the NULL branch
    from summing the column."""
    llama.answers = PERFECT
    attempts = {}

    def flaky(req_json, response):
        key = request_text(req_json)
        attempts[key] = attempts.get(key, 0) + 1
        return FakeResponse(503, "busy") if attempts[key] == 1 else response

    _patch_llama(monkeypatch, llama, flaky)
    case = a_case(library)
    run = start_run(library, [case], size=2)
    run_all()

    before = run_body(library, run)
    assert [(r["request"], r["retries"]) for r in before["results"]] == [(0, 1), (3, 1)]
    assert before["models"][0]["retries"] == 2, "one retry on each of two requests"

    with sqlite3.connect(main.DB_FILE) as conn:
        conn.execute("ALTER TABLE benchmark_results DROP COLUMN request")
    main.init_db()

    after = run_body(library, run)
    assert [(r["request"], r["retries"]) for r in after["results"]] == [(None, 1), (None, 1)]
    assert after["models"][0]["retries"] == 2, "still counted once per paragraph-request"
    assert after["models"][0]["chrf"] == before["models"][0]["chrf"]


def test_a_run_begun_before_requests_were_chunks_refuses_its_remaining_jobs(
        library, llama, one_request_per_paragraph):
    """A run queues one job per case and model at once, and a restart fails only the job
    that was running - so a run begun before this change and resumed after it would hold
    one model's `sample_size` paragraphs beside another model's whole chunks, and rank
    those unequal pools as one comparison.

    The second job fails instead, naming what to do. Dropping the `request` column here
    is exactly what such a run's first model left behind: rows with no request."""
    llama.answers = PERFECT
    case = a_case(library)
    run = start_run(library, [case], models=[QWEN, TRANSLATEGEMMA], size=2)

    run_all()
    with sqlite3.connect(main.DB_FILE) as conn:        # the first model's rows, pre-change
        conn.execute("UPDATE benchmark_results SET request = NULL WHERE model = 'qwen3-14b'")

    second = start_run(library, [case], models=[TRANSLATEGEMMA], size=2)
    assert benchmark.mixes_request_shapes(main.DB_FILE, run) is True
    assert benchmark.mixes_request_shapes(main.DB_FILE, second) is False

    main.init_db()                                     # the restart the rows survived
    jobs.add(main.DB_FILE, op="benchmark", video_path=case["video_path"], target_lang="zh-TW",
             backend="llama-swap", model="qwen3-14b",
             params={"run": run, "case": case["id"], "size": 2}, title=case["title"])
    run_all()

    failed = [j for j in library.client.get("/jobs").json()["jobs"] if j["status"] == "failed"]
    assert [j["message"] for j in failed] == [
        "This run was started before a request became a filled chunk; "
        "start a new run to compare models"]
