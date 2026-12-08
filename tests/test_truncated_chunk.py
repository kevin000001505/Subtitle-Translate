"""Finishing a chunk whose reply stopped early, instead of asking for the whole chunk again.

Seam: `main.process_single_chunk` with the generator stubbed, so a test can say what each attempt
answers and see what the next request asked for; plus one job end to end through the `llama` fake
with its first reply cut short.

Why: 86 EIGHTY-SIX S01E16's chunk 39 is 27 cues, and the model answered 21 of them and stopped,
always at the same cue. Asking the same 27 again got the same 21, so the chunk failed all three
attempts on all three runs - nine for nine - and `require_all` threw the episode away each time.
Probed on its own the same chunk answered in full one time in three, which is what a reply running
out of room under four parallel requests looks like.
"""
import asyncio

import pysubs2
import pytest

import main
from test_translate import CHAT, lines, run_process_movie, srt


def batch_of(n, first=0):
    """`n` cues, numbered from `first`."""
    return [(first + i, pysubs2.SSAEvent(start=i * 1000, end=i * 1000 + 900, text=f"Line {i}."))
            for i in range(n)]


def run(batch, answers):
    """Run one chunk against `answers` (one per attempt, a callable taking the IDs asked for).

    Returns (reply, asked), where `asked` is the list of ID lists each request carried."""
    asked = []

    async def fake_generate(batch_text, context_text, model, target_lang, previous_text="",
                            source_lang="en"):
        ids = [int(i) for i in main.re.findall(r"\[(\d+)\]", batch_text)]
        asked.append(ids)
        answer = answers[min(len(asked) - 1, len(answers) - 1)]
        return answer(ids)

    main.generate_with_llama_swap = fake_generate
    reply = asyncio.run(main.process_single_chunk(
        0, batch, "a war", 1, {"completed": 0, "report": None}, CHAT, "zh-TW"))
    return reply, asked


@pytest.fixture(autouse=True)
def restore_generator():
    real = main.generate_with_llama_swap
    yield
    main.generate_with_llama_swap = real


def full(ids):
    return "\n".join(f"[{i}] 譯{i}" for i in ids)


def stops_after(k):
    """A reply that translates the first `k` cues it was sent and stops."""
    return lambda ids: "\n".join(f"[{i}] 譯{i}" for i in ids[:k])


# ---------- what the next request asks for ----------

def test_a_chunk_answered_in_full_is_asked_once():
    reply, asked = run(batch_of(5), [full])

    assert asked == [[0, 1, 2, 3, 4]]
    assert reply == full([0, 1, 2, 3, 4])


def test_only_the_lines_left_over_are_asked_for_again():
    """The point of it: 21 of 27 arrived, so the next request carries the other 6 and not all 27."""
    reply, asked = run(batch_of(27), [stops_after(21), full])

    assert asked[0] == list(range(27))
    assert asked[1] == list(range(21, 27)), "the whole chunk was asked again"
    assert len(asked) == 2


def test_the_lines_from_every_attempt_are_in_the_reply():
    reply, _ = run(batch_of(27), [stops_after(21), full])

    assert main.parse_gemini_response(reply) == {i: f"譯{i}" for i in range(27)}


def test_a_reply_that_stops_early_twice_is_finished_on_the_third_attempt():
    reply, asked = run(batch_of(10), [stops_after(4), stops_after(3), full])

    assert [a[0] for a in asked] == [0, 4, 7]
    assert main.reply_covers(batch_of(10), reply)


def test_a_chunk_is_asked_no_more_than_CHUNK_ATTEMPTS_times():
    reply, asked = run(batch_of(10), [stops_after(2)])

    assert len(asked) == main.CHUNK_ATTEMPTS == 3
    assert main.parse_gemini_response(reply) == {i: f"譯{i}" for i in range(6)}, \
        "what did arrive is kept, for the legacy path to save"
    assert not main.reply_covers(batch_of(10), reply)


def test_the_cue_numbers_are_the_file_own_not_renumbered():
    """A re-ask carries the cues' own indices, so the caller can still place them."""
    reply, asked = run(batch_of(4, first=4357), [stops_after(2), full])

    assert asked[1] == [4359, 4360]
    assert sorted(main.parse_gemini_response(reply)) == [4357, 4358, 4359, 4360]


# ---------- nothing gathered ----------

def test_a_reply_with_no_usable_line_is_handed_back_as_it_came():
    """An unusable reply has to stay text, because the caller counts a chunk that answered nothing
    usable apart from one that never answered."""
    reply, asked = run(batch_of(3), [lambda ids: "Here is your translation!"])

    assert len(asked) == main.CHUNK_ATTEMPTS
    assert reply == "Here is your translation!"


def test_a_reply_that_never_arrives_stays_nothing():
    reply, asked = run(batch_of(3), [lambda ids: None])

    assert reply is None
    assert len(asked) == 1, "a transport failure is already retried inside the generator"


def test_lines_gathered_before_the_model_went_quiet_are_kept():
    reply, asked = run(batch_of(10), [stops_after(4), lambda ids: None])

    assert main.parse_gemini_response(reply) == {i: f"譯{i}" for i in range(4)}


# ---------- end to end ----------

def test_an_episode_whose_long_chunk_stops_early_is_saved(media, llama, monkeypatch):
    """The shape that failed S01E16 nine times: the first reply stops short, and the file is saved
    because the rest is asked for and arrives."""
    import translate_gemma

    real_post = llama.post
    cut = []

    def post(url, **kwargs):
        response = real_post(url, **kwargs)
        if not cut:
            cut.append(True)
            return type(response)(200, response.text.split("\n")[0])
        return response

    monkeypatch.setattr(translate_gemma.requests, "post", post)
    (media / "Movie.en.srt").write_text(srt(*[(i * 3, i * 3 + 2.5, f"Line {i}.") for i in range(8)]))

    run_process_movie(media, translator=CHAT)

    assert [t for _, _, t in lines(media / "Movie.(AI).zh-TW.srt")] == \
        [f"zh-TW: Line {i}." for i in range(8)]
