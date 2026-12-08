"""Asking a chunk again when the reply that arrives does not cover it.

Seam: `main.process_single_chunk` with the generator stubbed, so a test can say what each attempt
answers, plus one job end to end through the `llama` fake with its first reply cut short.

Why the retry exists: `generate_with_llama_swap` already retries three times when nothing comes
back, but a reply that arrives having translated only some of the lines it was sent returns
successfully. Under require_all one such chunk throws the whole file away - 86 EIGHTY-SIX S01E12
failed on "1 of 65 chunks", and at a 1.9% per-chunk rate a 56-chunk episode failed about two times
in three. Nothing was wrong with the chunk: asked again, it answered.
"""
import asyncio

import pysubs2
import pytest

import main
from test_translate import CHAT, lines, run_process_movie, srt


def batch_of(*texts):
    """A chunk of cues, numbered from 0 the way `translatable_cues` numbers them."""
    return [(i, pysubs2.SSAEvent(start=i * 1000, end=i * 1000 + 900, text=t))
            for i, t in enumerate(texts)]


def answered(batch, replies, translator=CHAT):
    """Run one chunk, answering the attempts with `replies` in turn; returns (reply, attempts)."""
    sent = []

    async def fake_generate(batch_text, context_text, model, target_lang, previous_text="",
                            source_lang="en"):
        sent.append(batch_text)
        return replies[min(len(sent) - 1, len(replies) - 1)]

    main.generate_with_llama_swap = fake_generate       # restored by the fixture below
    reply = asyncio.run(main.process_single_chunk(
        0, batch, "a war", 1, {"completed": 0, "report": None}, translator, "zh-TW"))
    return reply, len(sent)


@pytest.fixture(autouse=True)
def restore_generator():
    real = main.generate_with_llama_swap
    yield
    main.generate_with_llama_swap = real


FULL = "[0] 守住陣線\n[1] 我們要後撤了"
SHORT = "[0] 守住陣線"


def test_a_reply_that_covers_its_chunk_is_asked_for_once():
    reply, attempts = answered(batch_of("Hold the line.", "We are falling back."), [FULL])

    assert attempts == 1
    assert reply == FULL


def test_a_reply_missing_a_line_is_asked_again_and_the_full_one_is_kept():
    reply, attempts = answered(batch_of("Hold the line.", "We are falling back."), [SHORT, FULL])

    assert attempts == 2, "the short reply was taken as an answer"
    assert reply == FULL


def test_a_reply_with_a_line_left_empty_is_asked_again():
    """An `[ID]` with nothing after it is no translation: the aggregate check counts it as missing,
    so the retry has to read it the same way."""
    reply, attempts = answered(batch_of("Hold the line.", "We are falling back."),
                               ["[0] 守住陣線\n[1]", FULL])

    assert attempts == 2
    assert reply == FULL


def test_a_chunk_is_asked_no_more_than_CHUNK_ATTEMPTS_times():
    """A model that will not answer this chunk is not asked all afternoon, and the last reply is
    still returned: the aggregate loop decides what to do with a chunk that falls short."""
    reply, attempts = answered(batch_of("Hold the line.", "We are falling back."), [SHORT])

    assert attempts == main.CHUNK_ATTEMPTS == 3
    assert reply == SHORT


def test_a_reply_that_never_arrives_is_not_asked_again_here():
    """`generate_with_llama_swap` has already retried a transport failure three times by the time
    it returns None; retrying around it would make nine requests of a model that is down."""
    reply, attempts = answered(batch_of("Hold the line."), [None])

    assert attempts == 1
    assert reply is None


def test_an_episode_whose_first_reply_is_cut_short_is_still_saved(media, llama, monkeypatch):
    """End to end, in the shape that failed S01E12: the model stops early on one chunk, and the
    file is saved rather than thrown away over it."""
    import translate_gemma

    real_post = llama.post
    cut = []

    def post(url, **kwargs):
        response = real_post(url, **kwargs)
        if not cut:                      # the first reply stops after its first line
            cut.append(True)
            return type(response)(200, response.text.split("\n")[0])
        return response

    monkeypatch.setattr(translate_gemma.requests, "post", post)
    (media / "Movie.en.srt").write_text(srt((1, 2, "Hold the line."),
                                            (3, 4, "We are falling back.")))

    run_process_movie(media, translator=CHAT)

    assert len(llama.requests) == 2, "the cut-short chunk was not asked again"
    assert [t for _, _, t in lines(media / "Movie.(AI).zh-TW.srt")] == [
        "zh-TW: Hold the line.", "zh-TW: We are falling back."]
