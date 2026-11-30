"""Scoring a benchmark run: what a finished comparison says about each model.

A run (test_benchmark_runs.py) stores what each model said about each sampled
paragraph beside the human reference for that paragraph's span. This is the figure
read off those rows: chrF, character n-grams, which needs no word tokeniser and so
discriminates a near-match from a mismatch on unsegmented Chinese and Japanese.

The headline figure for a model is CORPUS-level chrF: every scored paragraph of
every case in the run pooled into one hypothesis list and one reference list, scored
once. It is not the mean of per-paragraph scores and not the mean of per-case
scores - a case of four paragraphs and a case of one are not equal evidence.
Per-case figures are shown beside it, each a corpus score over that case alone.

The figures are computed when the run is read, from the stored per-paragraph rows,
so presenting them differently never needs a re-run.

Seam: the HTTP API through the `library` fixture, with the queue drained by
run_all(), as issue #66 agreed. chrF is computed for real - it is deterministic
given two strings, so a fake would only test the fake.
"""
import asyncio
import sqlite3

import jobs
import main
import translate_gemma

from fastapi.testclient import TestClient

from conftest import ARRIVAL, SEVERANCE_S01E01, episodes_with_streams, titles_with_streams
from test_benchmark_runs import (COVERED, QWEN, TRANSLATEGEMMA, a_case, a_pair, only_created,
                                 results_of, run_body, start_run)
from test_benchmark_cases import register
from test_library import run_all

# The reference of SOURCE_SRT, line by line. A model scripted with these answers
# REFERENCE_SRT exactly, so every paragraph of that case scores 100 - the one chrF
# figure that needs no computing to know: identical strings score 100.
PERFECT = {source: reference
           for _, sources, references in COVERED
           for source, reference in zip(sources.splitlines(), references.splitlines())}


def models_of(lib, run_id) -> list[dict]:
    """What the run says about each model it sent to."""
    return run_body(lib, run_id)["models"]


def test_a_finished_run_reports_a_corpus_level_chrf_for_each_model(library, llama):
    """Criterion 2: a run that has finished carries a figure per model, not just the
    paragraphs it collected.

    Both models here are scripted to answer with the reference text itself, so each
    one's figure is 100 - the only chrF value that is known independently of any
    implementation. A model that answered nothing like the reference could not reach
    it."""
    llama.answers = PERFECT
    case = a_case(library)

    run = start_run(library, [case], models=[QWEN, TRANSLATEGEMMA])
    run_all()

    listed = [(m["backend"], m["model"], m["paragraphs"], m["chrf"])
              for m in models_of(library, run)]
    assert listed == [("llama-swap", "TranslateGemma-4B", 4, 100.0),
                      ("llama-swap", "qwen3-14b", 4, 100.0)]


# A second case of ONE covered paragraph, against the first case's four. The
# unequal counts are the point: with four paragraphs each, pooling and a macro
# average would agree and criterion 3 would be untested.
SHORT_SOURCE = """1
00:00:01,000 --> 00:00:03,000
The ship is leaving.
"""
SHORT_REFERENCE = """1
00:00:01,100 --> 00:00:03,200
船要走了。
"""
# What the model says about that one paragraph: the right idea, the wrong word -
# a near-match rather than a hit, so this case drags the pool rather than wiping it.
NEAR = {"The ship is leaving.": "船要離開了。"}


def two_cases_of_unequal_size(lib) -> tuple[dict, dict]:
    """Arrival (four covered paragraphs) and Severance S01E01 (one), registered.

    Both pairs are on disk before the first registration, because the backend reads
    a server's listing once and answers from its cache after that."""
    a_pair(lib, lib.movie / "Arrival.mkv", "m1", ARRIVAL, titles_with_streams)
    a_pair(lib, lib.show / "S01E01.mkv", "e1", SEVERANCE_S01E01, episodes_with_streams,
           source=SHORT_SOURCE, reference=SHORT_REFERENCE)
    return (only_created(register(lib)),
            only_created(register(lib, kind="episode", item_id="e1")))


def test_the_corpus_figure_pools_paragraphs_across_cases_rather_than_averaging_them(library, llama):
    """Criterion 3: the headline figure is one chrF over every paragraph of every
    case, not a mean of the cases' own figures.

    Arrival is answered with its reference exactly (100.00 over four paragraphs);
    Severance is answered with a near-match (24.91 over one). Averaging the two
    cases would call this model 62.45 - a single short case counting as much as a
    case four times its size. Pooling the five paragraphs says 92.64.

    Both figures are worked out from the literal strings by sacrebleu alone (see the
    run's own rows), not from this code: chrF of identical strings is 100.00, and a
    corpus score over a set is not the mean of corpus scores over its parts."""
    llama.answers = {**PERFECT, **NEAR}
    arrival, severance = two_cases_of_unequal_size(library)

    run = start_run(library, [arrival, severance])
    run_all()

    model, = models_of(library, run)
    assert model["paragraphs"] == 5, "four paragraphs of Arrival and one of Severance"
    assert model["chrf"] == 92.64
    assert model["chrf"] != 62.45, "that is the average of the two cases, not a corpus score"


def test_per_case_figures_are_reported_beside_the_headline_figure(library, llama):
    """Criterion 4: the headline hides which case a model struggled with, so each
    case's own figure is reported next to it.

    A per-case figure is a corpus score over that case's paragraphs alone, which is
    why the two reported here are 100.00 and 24.91. Their mean is 62.45 - and the
    headline beside them is 92.64, so the reader can see for themselves that the
    headline is not an average of the figures above it."""
    llama.answers = {**PERFECT, **NEAR}
    arrival, severance = two_cases_of_unequal_size(library)

    run = start_run(library, [arrival, severance])
    run_all()

    model, = models_of(library, run)
    assert [(c["case_id"], c["case"], c["paragraphs"], c["chrf"]) for c in model["cases"]] == [
        (arrival["id"], "Arrival", 4, 100.0),
        (severance["id"], "Severance S01E01", 1, 24.91)]
    assert round(sum(c["chrf"] for c in model["cases"]) / len(model["cases"]), 2) == 62.45
    assert model["chrf"] == 92.64


def paragraph_of(lib, run_id, index: int) -> dict:
    """One sampled paragraph of a run, as the operator reads it."""
    found = [r for r in results_of(lib, run_id) if r["paragraph"] == index]
    assert len(found) == 1, found
    return found[0]


def test_a_paragraphs_reference_is_assembled_from_the_cues_overlapping_its_span(library, llama):
    """Criterion 5: what a paragraph is scored against is whatever the human
    subtitle says across that paragraph's time span - every reference cue that
    overlaps it, joined - never one cue matched to one cue.

    Paragraph 1 holds two source cues and two reference cues overlap it. The model
    is scripted to answer with both reference lines, so the paragraph scores 100:
    a figure taken against only the first overlapping cue could not reach it, and
    neither could one taken cue against cue."""
    llama.answers = PERFECT
    case = a_case(library)

    run = start_run(library, [case])
    run_all()

    merged = paragraph_of(library, run, 1)
    assert merged["source"] == "I came to listen.\nAnd I am listening."
    assert merged["reference"] == "我來聽。\n我正在聽。"
    assert merged["output"] == merged["reference"], "the model answered both lines"
    assert merged["chrf"] == 100.0


# A pair whose cue boundaries do not line up with the source's at all. Source
# paragraph 0 is one cue (1.0-5.0s); paragraph 1 is two (10.0-12.0 and 13.5-15.0).
MERGED_SOURCE = """1
00:00:01,000 --> 00:00:05,000
You came all this way to listen.

2
00:00:10,000 --> 00:00:12,000
I did.

3
00:00:13,500 --> 00:00:15,000
And now?
"""
# The human subtitle breaks the same dialogue in its own places: its first two cues
# both fall inside source paragraph 0 (a split), and the second of them runs on to
# 11.0s, into source paragraph 1 as well (a merge across the boundary).
MERGED_REFERENCE = """1
00:00:01,200 --> 00:00:03,000
你一路趕來

2
00:00:03,200 --> 00:00:11,000
就為了聽，我來了。

3
00:00:13,400 --> 00:00:15,200
那現在呢?
"""
# What a model really answers: one line per source cue, however the human broke it.
MERGED_ANSWERS = {"You came all this way to listen.": "你一路趕來就為了聽。",
                  "I did.": "我來了。",
                  "And now?": "那現在呢?"}


def test_a_reference_whose_cues_merge_or_split_against_the_source_still_scores(library, llama):
    """Criterion 6: two independently authored subtitles do not share cue
    boundaries, so a score must survive the reference breaking its lines elsewhere.

    Here the reference splits source paragraph 0 across two cues, and its second cue
    runs on into source paragraph 1 - so that one cue is part of both paragraphs'
    references. Neither paragraph has a cue of its own to be matched against, and
    both still score around 61: a figure, not an empty reference and not a zero.

    The scores are what sacrebleu makes of these literal strings; what this test
    pins is that the strings reach it at all."""
    llama.answers = MERGED_ANSWERS
    case = a_case(library, source=MERGED_SOURCE, reference=MERGED_REFERENCE)

    run = start_run(library, [case])
    run_all()

    split, merged = paragraph_of(library, run, 0), paragraph_of(library, run, 1)
    assert split["reference"] == "你一路趕來\n就為了聽，我來了。", "both cues inside paragraph 0"
    assert merged["reference"] == "就為了聽，我來了。\n那現在呢?", "the cue it shares with paragraph 0"
    assert (split["chrf"], merged["chrf"]) == (61.01, 60.95)
    model, = models_of(library, run)
    assert (model["paragraphs"], model["chrf"]) == (2, 60.98)


def test_the_run_records_the_temperature_it_used_rather_than_a_fixed_figure(library, llama,
                                                                           monkeypatch):
    """Criterion 7: the figures come from sampled output at the production
    temperature, so near-identical figures are not a ranking - and the recorded
    temperature is what tells the operator that.

    Recorded, not described: the production value is moved here, and the run carries
    the moved value because it is read from the same constant the request was sent
    with. A run record that wrote today's default as a literal would say 0.2 while
    the model was sampling at 0.55."""
    monkeypatch.setattr(translate_gemma, "TEMPERATURE", 0.55)
    monkeypatch.setattr(main, "TEMPERATURE", 0.55)
    llama.answers = PERFECT
    case = a_case(library)

    run = start_run(library, [case], size=1)
    run_all()

    sent = [request["json"]["temperature"] for request in llama.requests]
    assert sent == [0.55], "the model really sampled at the moved temperature"
    assert run_body(library, run)["temperature"] == sent[0]
    # The figure and what it was taken at are read together, in the list and in the run.
    listed, = library.client.get("/benchmark/runs").json()["runs"]
    assert listed["temperature"] == 0.55
    assert models_of(library, run)[0]["chrf"] == 100.0


def figures_of(lib, run_id) -> list[tuple]:
    """Every figure a run reports, headline and per-case, as a reader sees them."""
    return [(m["model"], m["paragraphs"], m["chrf"],
             [(c["case"], c["paragraphs"], c["chrf"]) for c in m["cases"]])
            for m in models_of(lib, run_id)]


def test_the_aggregates_are_computed_when_read_so_presenting_them_needs_no_new_run(library, llama):
    """Criterion 8: every figure is derived from the stored per-paragraph rows at the
    moment the run is read, never frozen while the run was going.

    Read after one of the run's four jobs, the figures describe the rows that exist:
    one model, one case, its four paragraphs. Read again after the rest of the queue,
    the same run - no new one was started and nothing was re-translated - describes
    all twenty, with Severance now pulling each model's headline down from 100.00 to
    92.64. A figure fixed when it was computed could not change without a re-run, and
    a figure needing a re-run could not have been there after one job."""
    llama.answers = {**PERFECT, **NEAR}
    arrival, severance = two_cases_of_unequal_size(library)
    run = start_run(library, [arrival, severance], models=[QWEN, TRANSLATEGEMMA])

    asyncio.run(main.run_next_job())        # the first of the run's four jobs
    part = figures_of(library, run)
    run_all()                               # the other three
    whole = figures_of(library, run)

    assert part == [("qwen3-14b", 4, 100.0, [("Arrival", 4, 100.0)])]
    assert whole == [
        ("TranslateGemma-4B", 5, 92.64,
         [("Arrival", 4, 100.0), ("Severance S01E01", 1, 24.91)]),
        ("qwen3-14b", 5, 92.64,
         [("Arrival", 4, 100.0), ("Severance S01E01", 1, 24.91)])]
    # Still one run, and reading it again says the same: a read runs nothing.
    assert [r["id"] for r in library.client.get("/benchmark/runs").json()["runs"]] == [run]
    assert figures_of(library, run) == whole


def test_a_paragraph_no_model_answered_still_reads_as_a_figure(library, llama):
    """A model can answer nothing, and the run stores the empty output it got
    (issue #65). Scoring reports that as a figure of zero rather than raising, so one
    unanswered paragraph cannot make a whole run unreadable.

    Saying WHY nothing came back - a reply missing the lines it was given, a reply
    never received, output echoing the source - is issue #68's classification, not a
    figure's job. This only has to not break."""
    llama.status_code = 500
    case = a_case(library)

    run = start_run(library, [case], size=2)
    run_all()

    assert [(r["output"], r["chrf"]) for r in results_of(library, run)] == [("", 0.0), ("", 0.0)]
    model, = models_of(library, run)
    assert (model["paragraphs"], model["chrf"]) == (2, 0.0)
    assert [c["chrf"] for c in model["cases"]] == [0.0]


def test_a_model_whose_first_case_never_ran_still_reports_its_figure(library, llama):
    """A restart can leave a model with no rows for the first case of a run and rows
    for the next one. Its figure is still reported, and in the same order every read
    uses - by backend and model - not in the order the rows happened to arrive.

    Here TranslateGemma loses Arrival to a restart, so the first case holds only
    qwen's paragraphs. A figure per model still means per model, and the model with
    one paragraph is not quietly listed as the model with five."""
    llama.answers = {**PERFECT, **NEAR}
    arrival, severance = two_cases_of_unequal_size(library)
    run = start_run(library, [arrival, severance], models=[QWEN, TRANSLATEGEMMA])

    asyncio.run(main.run_next_job())        # Arrival with qwen3-14b
    jobs.claim_next(main.DB_FILE)           # Arrival with TranslateGemma-4B, lost to a restart
    main.init_db()
    run_all()                               # both models then do Severance

    assert figures_of(library, run) == [
        ("TranslateGemma-4B", 1, 24.91, [("Severance S01E01", 1, 24.91)]),
        ("qwen3-14b", 5, 92.64,
         [("Arrival", 4, 100.0), ("Severance S01E01", 1, 24.91)])]


def test_a_run_stored_before_the_figures_existed_still_scores(library, llama):
    """The results table was created before it had a figure - issue #65 stored the
    paragraphs and #66 scores them - so a database that already holds runs has to
    gain the column rather than be left unreadable: CREATE TABLE IF NOT EXISTS would
    leave an existing table exactly as it was and every read of it would fail.

    This run is dropped back to the shape it had before the column and the backend
    restarted over it. Its headline is still 100.00, because a headline is taken over
    the stored text and never over the per-paragraph figures beside it - which, for
    paragraphs nobody ever scored, are nothing at all."""
    llama.answers = PERFECT
    case = a_case(library)
    run = start_run(library, [case], size=2)
    run_all()

    with sqlite3.connect(main.DB_FILE) as conn:     # the database as #65 left it
        conn.execute("ALTER TABLE benchmark_results DROP COLUMN chrf")
    main.init_db()                                  # ... and the backend starts again

    # Read through a client that reports a failure rather than raising it, because
    # what is being checked is that the operator gets their run and not an error page.
    response = TestClient(main.app, raise_server_exceptions=False).get(f"/benchmark/runs/{run}")
    assert response.status_code == 200, "a run stored before the column became unreadable"
    body = response.json()
    assert [r["chrf"] for r in body["results"]] == [None, None], "nothing scored these"
    model, = body["models"]
    assert (model["paragraphs"], model["chrf"]) == (2, 100.0)
    assert [c["chrf"] for c in model["cases"]] == [100.0]
