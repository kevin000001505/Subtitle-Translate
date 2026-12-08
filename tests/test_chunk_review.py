"""A short chunk put to a second model for a verdict, and the store the chunks are kept in.

Seam: `main.review_short_chunks` with its `ask` argument replaced, so a test says what the
reviewer answers and sees what was done with it; plus `main.store_chunks` against tmp_path.

Why: after CHUNK_ATTEMPTS a chunk that still falls short is usually missing one line of many
rather than mistranslated throughout, and under require_all that one line throws the whole
episode away. Asking the model that wrote the reply again is already spent - it had
CHUNK_ATTEMPTS tries - so the question goes to a different model: let the gap through, or close
it.
"""
import asyncio
import json
import os

import pysubs2
import pytest

import main


def batch_of(n, first=0):
    """`n` cues, numbered from `first`."""
    return [(first + i, pysubs2.SSAEvent(start=i * 1000, end=i * 1000 + 900, text=f"Line {i}."))
            for i in range(n)]


def answered(ids):
    return {i: f"譯{i}" for i in ids}


def review(chunks, parsed, short, answer, target="zh-TW", example=""):
    """Run the review over `short`, with the reviewer answering `answer(prompt)`.

    Returns (accepted, corrected, prompts)."""
    prompts = []

    async def ask(prompt):
        prompts.append(prompt)
        return answer(prompt) if callable(answer) else answer

    accepted, corrected = asyncio.run(main.review_short_chunks(
        chunks, parsed, short, target, "a-reviewer", example, ask=ask))
    return accepted, corrected, prompts


# ---------- the verdict ----------

def test_a_gap_the_reviewer_calls_harmless_is_let_through():
    batch = batch_of(3)
    parsed = [answered([0, 1])]

    accepted, corrected, _ = review([batch], parsed, [0], "VERDICT: ACCEPT")

    assert accepted == {0}
    assert corrected == 0
    assert 2 not in parsed[0], "accepting must not invent a translation"


def test_the_lines_the_reviewer_sends_back_close_the_gap():
    batch = batch_of(3)
    parsed = [answered([0, 1])]

    accepted, corrected, _ = review([batch], parsed, [0], "VERDICT: FIX\n[2] 補上的句子")

    assert accepted == set()
    assert corrected == 1
    assert parsed[0][2] == "補上的句子"


def test_a_reviewer_that_gives_no_verdict_leaves_the_chunk_failed():
    """An unreadable answer is no opinion. It must not pass a chunk by accident."""
    batch = batch_of(3)
    parsed = [answered([0, 1])]

    accepted, corrected, _ = review([batch], parsed, [0], "I think it is probably fine, honestly.")

    assert (accepted, corrected) == (set(), 0)
    assert 2 not in parsed[0]


def test_a_reviewer_that_says_nothing_at_all_leaves_the_chunk_failed():
    batch = batch_of(3)
    parsed = [answered([0, 1])]

    assert review([batch], parsed, [0], None)[:2] == (set(), 0)


def test_a_fix_that_is_still_short_is_not_counted_as_corrected():
    batch = batch_of(4)
    parsed = [answered([0])]

    accepted, corrected, _ = review([batch], parsed, [0], "VERDICT: FIX\n[1] 一\n[2] 二")

    assert (accepted, corrected) == (set(), 0), "three of four lines is not a closed gap"
    assert parsed[0][1] == "一" and 3 not in parsed[0], "the lines it did send are still kept"


def test_the_reviewer_may_not_touch_lines_outside_the_chunk():
    batch = batch_of(2)
    parsed = [answered([0])]

    review([batch], parsed, [0], "VERDICT: FIX\n[1] 一\n[99] 不屬於這段")

    assert set(parsed[0]) == {0, 1}


def test_a_line_already_translated_is_not_overwritten_by_the_reviewer():
    batch = batch_of(2)
    parsed = [{0: "原本的譯文"}]

    review([batch], parsed, [0], "VERDICT: FIX\n[0] 覆蓋\n[1] 一")

    assert parsed[0][0] == "原本的譯文"


def test_a_lowercase_verdict_is_read():
    batch = batch_of(2)
    parsed = [answered([0])]

    assert review([batch], parsed, [0], "verdict: accept")[0] == {0}


def test_every_short_chunk_is_asked_about_and_the_others_are_not():
    chunks = [batch_of(2), batch_of(2, 10), batch_of(2, 20)]
    parsed = [answered([0, 1]), answered([10]), answered([20])]

    _, _, prompts = review(chunks, parsed, [1, 2], "VERDICT: ACCEPT")

    assert len(prompts) == 2
    assert "[10] Line 0." in prompts[0] and "[20] Line 0." in prompts[1]


# ---------- what the reviewer is shown ----------

def test_the_prompt_names_the_missing_ids_and_what_came_back():
    batch = batch_of(3)
    parsed = [answered([0, 2])]

    _, _, prompts = review([batch], parsed, [0], "VERDICT: ACCEPT")

    assert "IDS WITH NO TRANSLATION: 1" in prompts[0]
    assert "[0] 譯0" in prompts[0] and "[2] 譯2" in prompts[0]
    assert "[1] Line 1." in prompts[0], "the source of the missing line must be there to translate"


def test_the_prompt_names_the_target_language():
    batch = batch_of(2)
    _, _, prompts = review([batch], [answered([0])], [0], "VERDICT: ACCEPT", target="ja")

    assert "ja" in prompts[0]


def test_a_chunk_with_nothing_usable_says_so_rather_than_showing_a_blank():
    batch = batch_of(2)
    _, _, prompts = review([batch], [{}], [0], "VERDICT: ACCEPT")

    assert "(nothing usable)" in prompts[0]


def test_a_complete_chunk_of_the_same_file_is_offered_as_the_example():
    chunks = [batch_of(2), batch_of(2, 10)]
    parsed = [answered([0, 1]), answered([10])]

    assert main.review_example(chunks, parsed, {1}) == "[0] Line 0.  ->  譯0\n[1] Line 1.  ->  譯1"


def test_there_is_no_example_when_no_chunk_came_back_complete():
    chunks = [batch_of(2)]

    assert main.review_example(chunks, [answered([0])], {0}) == ""


def test_the_example_is_capped_so_it_cannot_crowd_out_the_question(monkeypatch):
    monkeypatch.setattr(main, "REVIEW_EXAMPLE_LINES", 2)
    chunks = [batch_of(30), batch_of(2, 100)]
    parsed = [answered(range(30)), answered([100])]

    assert len(main.review_example(chunks, parsed, {1}).splitlines()) == 2


# ---------- the store ----------

def test_both_the_chunks_that_worked_and_the_ones_that_did_not_are_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "CHUNK_STORE_DIR", str(tmp_path))
    records = [main.chunk_record(0, batch_of(2), answered([0, 1]), "[0] 譯0\n[1] 譯1"),
               main.chunk_record(1, batch_of(2, 10), answered([10]), "[10] 譯10")]

    path = main.store_chunks("Movie.en.srt", records)

    kept = json.loads(open(path, encoding="utf-8").read())
    assert [c["status"] for c in kept["chunks"]] == ["ok", "failed"]
    assert kept["chunks"][1]["missing"] == [11]
    assert kept["chunks"][1]["source"]["11"] == "Line 1."
    assert kept["chunks"][1]["reply"] == "[10] 譯10"


def test_a_store_that_cannot_be_written_does_not_fail_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "CHUNK_STORE_DIR", str(tmp_path / "file" / "under" / "a" / "file"))
    (tmp_path / "file").write_text("not a directory")

    assert main.store_chunks("Movie.en.srt", []) is None


def test_only_the_newest_runs_are_kept(tmp_path, monkeypatch):
    """Written directly with set mtimes, because pruning is what the next store call does to
    them and three stores a millisecond apart would not say which is oldest."""
    monkeypatch.setattr(main, "CHUNK_STORE_DIR", str(tmp_path))
    monkeypatch.setattr(main, "CHUNK_STORE_KEEP", 2)
    for n, when in enumerate([100, 200, 300]):
        old = tmp_path / f"Movie{n}.en.srt.json"
        old.write_text("{}")
        os.utime(old, (when, when))

    main.store_chunks("Movie3.en.srt", [])

    assert sorted(p.name for p in tmp_path.glob("*.json")) == ["Movie2.en.srt.json",
                                                               "Movie3.en.srt.json"]


# ---------- the sizing the prefix is now counted into ----------

def test_the_id_prefix_counts_towards_the_chunk_size():
    """`[4359] ` is seven characters of the request that used to be counted as none."""
    one = [(4359, pysubs2.SSAEvent(text="Hello."))]

    assert main._chunk_chars(one) == len("[4359] Hello.") + 1


def test_a_wider_id_makes_for_a_longer_line():
    assert (main._chunk_chars([(9, pysubs2.SSAEvent(text="Hi"))])
            < main._chunk_chars([(1000, pysubs2.SSAEvent(text="Hi"))]))


# ---------- which short chunks are worth asking about ----------

def test_a_chunk_that_came_back_part_translated_is_worth_asking_about():
    assert main.worth_reviewing(batch_of(3), answered([0, 1]))


def test_a_chunk_the_model_never_answered_is_not_asked_about():
    """Nothing came back, so there is no mistake to judge - only a chunk to translate from
    scratch, which is a retry with another model and not a review of this one's work."""
    assert not main.worth_reviewing(batch_of(3), {})


def test_a_chunk_that_came_back_complete_is_not_asked_about():
    assert not main.worth_reviewing(batch_of(2), answered([0, 1]))


def test_a_whole_file_of_empty_replies_costs_no_review_requests():
    """What a llama-swap outage looks like: every chunk empty. Asking about each one would be a
    second doomed request per chunk."""
    chunks = [batch_of(2), batch_of(2, 10), batch_of(2, 20)]

    assert [n for n, b in enumerate(chunks) if main.worth_reviewing(b, {})] == []
