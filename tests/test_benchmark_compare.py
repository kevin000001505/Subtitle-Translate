"""Comparing several models in one benchmark run, with persistent history.

One run can name any number of models across llama-swap and Gemini. Every model
receives the identical sampled paragraphs, so a gap between two figures is a gap
between two models rather than a different slice of the subtitle. The results read
back ordered by corpus-level chrF descending, with per-case figures underneath.

Past runs persist across restarts until deleted, and deleting a run removes its
rows while leaving every other run and registered test case intact. One unreachable
model fails only its own rows: the remaining models still complete and produce a
comparison.

Seam: the HTTP API through the `library` fixture, with the queue drained by
run_all() (issue #67).
"""
import asyncio

import main

from conftest import request_text
from test_benchmark_runs import (GEMINI, QWEN, TRANSLATEGEMMA, a_case, results_of, run_body,
                                 start_run)
from test_benchmark_scores import NEAR, PERFECT, models_of, two_cases_of_unequal_size
from test_library import run_all

LLAMA3 = {"backend": "llama-swap", "model": "llama-3.3-70b"}


def _input_lines(prompt: str) -> str:
    """The INPUT paragraph lines extracted from a recorded benchmark or TranslateGemma request."""
    if "<start_of_turn>" in prompt:
        body = prompt.split(":\n\n\n", 1)[1].split("<end_of_turn>", 1)[0]
        return body.split("\n\n")[-1].strip()
    return prompt.split("INPUT:\n", 1)[1].strip()


def test_several_models_can_be_selected_for_a_single_run(
        library, llama, gemini, one_request_per_paragraph):
    """Criterion 1: one POST /benchmark/runs accepts any number of models across
    backends and queues one job per case and model, returning all of them under
    one run id."""
    arrival, severance = two_cases_of_unequal_size(library)

    response = library.client.post("/benchmark/runs", json={
        "cases": [arrival["id"], severance["id"]],
        "models": [QWEN, LLAMA3, TRANSLATEGEMMA, GEMINI],
        "size": 2,
    })
    assert response.status_code == 200, response.text
    created = response.json()
    assert created["queued"] == 8, "2 cases x 4 models = 8 jobs"

    run_all()

    models = models_of(library, created["run"])
    assert {(m["backend"], m["model"]) for m in models} == {
        ("llama-swap", "qwen3-14b"),
        ("llama-swap", "llama-3.3-70b"),
        ("llama-swap", "TranslateGemma-4B"),
        ("gemini", "gemini-2.5-flash-lite"),
    }
    assert all(m["paragraphs"] == 3 for m in models), "2 of Arrival + 1 of Severance each"


def test_every_model_in_a_run_receives_the_identical_paragraphs(
        library, llama, gemini, one_request_per_paragraph):
    """Criterion 2: every model in a run is sent the exact same sampled paragraphs,
    asserted directly from the outbound requests recorded by the fakes."""
    arrival, severance = two_cases_of_unequal_size(library)

    start_run(library, [arrival, severance], models=[QWEN, LLAMA3, TRANSLATEGEMMA, GEMINI], size=2)
    run_all()

    by_model = {}
    for req in llama.requests:
        model = req["json"]["model"]
        by_model.setdefault(model, []).append(_input_lines(request_text(req["json"])))
    by_model["gemini-2.5-flash-lite"] = [_input_lines(prompt) for prompt in gemini.prompts]

    expected = [
        "[0] Why are you here?",
        "[4] I always do.",
        "[0] The ship is leaving.",
    ]
    assert set(by_model) == {"qwen3-14b", "llama-3.3-70b", "TranslateGemma-4B",
                             "gemini-2.5-flash-lite"}
    for model, sent in by_model.items():
        assert sent == expected, f"{model} received different paragraphs: {sent}"


def test_the_results_table_orders_models_by_corpus_level_chrf_descending(library, llama):
    """Criterion 3: models come back ranked highest corpus-level chrF first, with
    per-case figures underneath, independent of request order or model name."""
    # Give the alphabetically last model the highest score and the alphabetically
    # first model the lowest, so alphabetical order cannot pass by accident.
    llama.model_answers = {
        "qwen3-14b": {**PERFECT, **NEAR},       # highest: 92.64
        "llama-3.3-70b": {                      # middle: perfect on 1 of 2 cases
            "The ship is leaving.": "船要走了。",
        },
        "TranslateGemma-4B": {},                # lowest: default English-prefixed echo
    }
    arrival, severance = two_cases_of_unequal_size(library)

    # Queue in reverse-score order to prove ranking is not insertion order either.
    run = start_run(library, [arrival, severance], models=[TRANSLATEGEMMA, LLAMA3, QWEN])
    run_all()

    models = models_of(library, run)
    assert [m["model"] for m in models] == ["qwen3-14b", "llama-3.3-70b", "TranslateGemma-4B"]
    scores = [m["chrf"] for m in models]
    assert scores == sorted(scores, reverse=True) and len(set(scores)) == 3
    # Per-case figures stay attached underneath each ranked model.
    for m in models:
        assert [c["case"] for c in m["cases"]] == ["Arrival", "Severance S01E01"]


def test_past_runs_are_listed_newest_first_and_persist_until_deleted(
        library, llama, one_request_per_paragraph):
    """Criterion 4: past runs remain listed and readable across backend restarts
    until explicitly deleted."""
    llama.answers = PERFECT
    case = a_case(library)

    first = start_run(library, [case], models=[QWEN], size=2)
    run_all()
    second = start_run(library, [case], models=[TRANSLATEGEMMA], size=3)
    run_all()

    main.init_db()  # simulate a backend restart

    listed = library.client.get("/benchmark/runs").json()["runs"]
    assert [(r["id"], r["sample_size"], r["paragraphs"]) for r in listed] == [
        (second, 3, 3), (first, 2, 2)]
    assert models_of(library, first)[0]["chrf"] == 100.0
    assert models_of(library, second)[0]["chrf"] == 100.0


def test_a_run_can_be_deleted_without_affecting_other_runs_or_cases(
        library, llama, one_request_per_paragraph):
    """Criterion 5: DELETE /benchmark/runs/{id} removes the run and its results,
    returns 404 on a missing id, and leaves other runs and test cases intact."""
    llama.answers = PERFECT
    case = a_case(library)
    first = start_run(library, [case], models=[QWEN], size=1)
    run_all()
    second = start_run(library, [case], models=[TRANSLATEGEMMA], size=2)
    run_all()

    delete_resp = library.client.delete(f"/benchmark/runs/{first}")
    assert delete_resp.status_code == 200
    assert delete_resp.json() == {"removed": first}

    assert library.client.get(f"/benchmark/runs/{first}").status_code == 404
    assert library.client.delete(f"/benchmark/runs/{first}").status_code == 404
    assert [r["id"] for r in library.client.get("/benchmark/runs").json()["runs"]] == [second]
    assert len(results_of(library, second)) == 2
    assert [c["id"] for c in library.client.get("/benchmark/cases").json()["cases"]] == [case["id"]]


def test_deleting_a_run_while_its_jobs_are_queued_leaves_no_orphan_results(library):
    """A queued job whose run was deleted fails cleanly instead of writing orphan
    rows back into benchmark_results."""
    case = a_case(library)
    run = start_run(library, [case], models=[QWEN], size=1)

    assert library.client.delete(f"/benchmark/runs/{run}").status_code == 200
    run_all()

    job, = library.client.get("/jobs").json()["jobs"]
    assert job["status"] == "failed" and "deleted" in job["message"]
    assert library.client.get(f"/benchmark/runs/{run}").status_code == 404


def test_an_unreachable_model_fails_only_its_own_rows_and_others_still_report_figures(
        library, llama):
    """Criterion 6 (spec story 33): one broken model returning errors fails only its
    own job rows; the other models still finish and report their full figures."""
    llama.model_answers = {"qwen3-14b": {**PERFECT, **NEAR}}
    llama.failing_models.add("broken-model")
    broken = {"backend": "llama-swap", "model": "broken-model"}
    arrival, severance = two_cases_of_unequal_size(library)

    run = start_run(library, [arrival, severance], models=[broken, QWEN])
    run_all()

    jobs_by_model = {}
    for j in library.client.get("/jobs").json()["jobs"]:
        jobs_by_model.setdefault(j["model"], []).append(j)

    assert [j["status"] for j in jobs_by_model["broken-model"]] == ["failed", "failed"]
    assert all("did not answer" in j["message"] for j in jobs_by_model["broken-model"])
    assert [j["status"] for j in jobs_by_model["qwen3-14b"]] == ["done", "done"]

    models = models_of(library, run)
    assert models[0]["model"] == "qwen3-14b"
    assert models[0]["chrf"] == 92.64
    assert [(c["case"], c["chrf"]) for c in models[0]["cases"]] == [
        ("Arrival", 100.0), ("Severance S01E01", 24.91)]


def test_unreachable_gemini_fails_only_its_own_row_while_daily_limit_still_waits(
        library, llama, gemini, monkeypatch):
    """Unreachable Gemini (raising an error) fails its own row while local models
    finish; separately, Gemini at its daily limit still stays queued rather than
    failing (preserving #65 criterion 11)."""
    llama.answers = PERFECT
    case = a_case(library)

    async def boom(*args, **kwargs):
        raise RuntimeError("API unavailable")

    monkeypatch.setattr(gemini, "generate_content", boom)
    run = start_run(library, [case], models=[GEMINI, QWEN], size=1)
    run_all()

    statuses = {j["model"]: j["status"] for j in library.client.get("/jobs").json()["jobs"]}
    assert statuses == {"gemini-2.5-flash-lite": "failed", "qwen3-14b": "done"}
    assert models_of(library, run)[0]["model"] == "qwen3-14b"
    assert models_of(library, run)[0]["chrf"] == 100.0

    # Now verify daily limit still holds Gemini queued rather than failing it.
    monkeypatch.setattr(main, "get_calls_last_24h", lambda: main.DAILY_LIMIT)
    start_run(library, [case], models=[GEMINI], size=1)
    asyncio.run(main.run_next_job())

    latest = library.client.get("/jobs").json()["jobs"][0]
    assert latest["model"] == "gemini-2.5-flash-lite"
    assert latest["status"] == "queued"
    assert "daily limit" in latest["message"]


def test_deleting_a_run_mid_job_stops_writing_and_leaves_no_orphan_rows(
        library, llama, monkeypatch, one_request_per_paragraph):
    """If a run is deleted while one of its jobs is mid-loop, subsequent paragraph
    writes see the deletion atomically, abort the job, and leave zero orphan rows
    in benchmark_results."""
    import sqlite3
    import translate_gemma

    case = a_case(library)
    run = start_run(library, [case], models=[QWEN], size=3)

    original = llama.post
    deleted = {"done": False}

    def delete_on_second_paragraph(url, headers=None, json=None, timeout=None):
        resp = original(url, headers=headers, json=json, timeout=timeout)
        if not deleted["done"] and len(llama.requests) == 2:
            deleted["done"] = True
            assert library.client.delete(f"/benchmark/runs/{run}").status_code == 200
        return resp

    monkeypatch.setattr(translate_gemma.requests, "post", delete_on_second_paragraph)
    run_all()

    job, = library.client.get("/jobs").json()["jobs"]
    assert job["status"] == "failed" and "deleted" in job["message"]
    with sqlite3.connect(main.DB_FILE) as conn:
        orphans = conn.execute("SELECT COUNT(*) FROM benchmark_results WHERE run_id = ?",
                               (run,)).fetchone()[0]
    assert orphans == 0


def test_gemini_benchmark_job_requeues_when_sample_exceeds_remaining_daily_budget(
        library, gemini, monkeypatch, one_request_per_paragraph):
    """When remaining budget is above LIMIT_HEADROOM so the job is claimed, but
    smaller than the number of requests the run would send, run_benchmark_job
    re-queues instead of exceeding DAILY_LIMIT.

    One request per paragraph here, so the four sampled paragraphs are four calls.
    A run normally fills each request with whole paragraphs and spends fewer calls
    than it stores rows, which is the point of counting requests (ADR 0003)."""
    monkeypatch.setattr(main, "DAILY_LIMIT", 103)
    monkeypatch.setattr(main, "LIMIT_HEADROOM", 1)
    monkeypatch.setattr(main, "get_calls_last_24h", lambda: 101)  # 2 left, > headroom, < 4 requests
    case = a_case(library)

    start_run(library, [case], models=[GEMINI], size=4)
    asyncio.run(main.run_next_job())

    job, = library.client.get("/jobs").json()["jobs"]
    assert job["status"] == "queued"
    assert "daily limit" in job["message"]
    assert gemini.prompts == []
