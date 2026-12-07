"""How a reply's `[ID]` markers are read, and what a one-line chunk's reply may leave out.

Seam: `main.parse_gemini_response` and `main.parse_reply` on reply text, plus one job end to end
through the `llama` fake with the ID stripped off a one-cue reply.

Why both rules exist: translategemma-27b-i8 answers a chunk of one cue with the translated line and
no ID in front of it, having had only one thing to answer. Nine of the chunks that failed 86
EIGHTY-SIX S01E12-E23 were one cue answered that way, and one carried its ID in the fullwidth
brackets the model was already using for the rest of its punctuation. Either way the chunk parsed
as nothing and `require_all` threw the episode away - six episodes of twelve, every time, because a
model asked the same chunk again answers it the same way.
"""
import pysubs2

import main
from test_translate import CHAT, lines, run_process_movie, srt


def batch(*texts, first=0):
    return [(first + i, pysubs2.SSAEvent(start=i * 1000, end=i * 1000 + 900, text=t))
            for i, t in enumerate(texts)]


# ---------- the brackets an ID may be written in ----------

def test_ascii_brackets_parse():
    assert main.parse_gemini_response("[7] 守住陣線") == {7: "守住陣線"}


def test_fullwidth_brackets_parse():
    """What S01E12's chunk 11 came back as, three times out of three."""
    assert main.parse_gemini_response("【80】「來吧。」") == {80: "「來吧。」"}


def test_fullwidth_square_brackets_parse():
    assert main.parse_gemini_response("［12］守住陣線") == {12: "守住陣線"}


def test_each_line_may_choose_its_own_brackets():
    assert main.parse_gemini_response("[0] 一\n【1】二\n［2］三") == {0: "一", 1: "二", 2: "三"}


def test_an_id_in_fullwidth_brackets_ends_the_entry_before_it():
    """The lookahead that stops one entry at the next has to see a fullwidth ID too, or the first
    translation swallows every line after it."""
    assert main.parse_gemini_response("【0】一\n【1】二") == {0: "一", 1: "二"}


def test_text_that_carries_no_id_parses_as_nothing():
    assert main.parse_gemini_response("守住陣線") == {}


# ---------- a chunk of one cue ----------

def test_a_one_cue_reply_without_an_id_is_that_cue_translation():
    assert main.parse_reply(batch("Hold the line.", first=80), "守住陣線") == {80: "守住陣線"}


def test_a_one_cue_reply_with_an_id_is_read_from_the_id():
    """The ID is believed where there is one: a model that numbers its answer 80 is answering cue
    80, and the fallback must not quietly relabel it."""
    assert main.parse_reply(batch("Hold the line.", first=80), "[80] 守住陣線") == {80: "守住陣線"}


def test_a_many_cue_reply_without_ids_stays_nothing():
    """Two lines and no IDs: nothing says which is which, and a guess puts the wrong words under
    the wrong face. The chunk fails, and is asked again."""
    assert main.parse_reply(batch("Hold the line.", "We are falling back."), "守住陣線\n我們要後撤了") == {}


def test_an_empty_reply_is_not_read_as_a_translation():
    for reply in ("", "   \n ", None):
        assert main.parse_reply(batch("Hold the line.", first=3), reply) == {}, repr(reply)


def test_a_one_cue_chunk_answered_without_an_id_counts_as_covered():
    assert main.reply_covers(batch("Hold the line.", first=80), "守住陣線")


def test_a_many_cue_chunk_answered_without_ids_is_not_covered():
    assert not main.reply_covers(batch("Hold the line.", "We are falling back."), "守住陣線\n我們要後撤了")


# ---------- end to end ----------

def test_a_lone_line_answered_without_an_id_is_translated_and_saved(media, llama, monkeypatch,
                                                                    one_request_per_paragraph):
    """The shape that failed six episodes: a line a long pause from its neighbours, answered with
    the translation alone and no ID in front of it."""
    import translate_gemma

    llama.answers = {"Hold the line.": "守住陣線",
                     "We are falling back.": "我們要後撇了"}
    real_post = llama.post

    def post(url, **kwargs):
        response = real_post(url, **kwargs)
        if response.text.count("[") == 1:          # a chunk of one cue, answered bare
            return type(response)(200, response.text.split("] ", 1)[1])
        return response

    monkeypatch.setattr(translate_gemma.requests, "post", post)
    (media / "Movie.en.srt").write_text(srt((1, 2, "Hold the line."), (60, 61, "We are falling back.")))

    run_process_movie(media, translator=CHAT)

    assert [t for _, _, t in lines(media / "Movie.(AI).zh-TW.srt")] == [
        "守住陣線", "我們要後撇了"]


# ---------- what the fallback refuses ----------

def test_a_model_talking_about_its_work_is_not_taken_as_a_translation():
    """Without this the one-cue rule would write the model's own remarks into the subtitle, which
    is worse than the failure it was meant to fix."""
    for reply in ("Here is your translation, enjoy!", "no ids here",
                  "I cannot translate this line.", "<think>hmm</think>"):
        assert main.parse_reply(batch("Hold the line.", first=3), reply) == {}, reply


def test_the_english_handed_back_unchanged_is_not_taken_as_a_translation():
    assert main.parse_reply(batch("Hold the line.", first=3), "Hold the line.") == {}


def test_a_translation_keeping_a_name_from_the_source_is_taken():
    """S01E23's chunk 63, which kept "Kitty" in Latin letters: the name was in the line it was
    asked about, so the reply is still that line translated."""
    assert main.parse_reply(batch("If only it were Kitty.", first=3), "\u5982\u679c\u662fKitty\u5c31\u597d\u4e86") == \
        {3: "\u5982\u679c\u662fKitty\u5c31\u597d\u4e86"}


def test_a_latin_word_the_source_never_had_is_refused():
    """A word the model brought along itself is the model talking, not the line translated."""
    assert main.parse_reply(batch("Hold the line.", first=3), "Sure! \u5b88\u4f4f\u9663\u7dda") == {}


def test_a_reply_in_latin_letters_alone_is_refused_however_short():
    assert main.parse_reply(batch("Hold the line.", first=3), "Hold") == {}


def test_a_translation_in_japanese_is_taken_the_same_way():
    """The rule is Latin letters, not Chinese: any target language written in another script gets
    the same benefit."""
    assert main.parse_reply(batch("Hold the line.", first=3), "ラインを守れ") == {3: "ラインを守れ"}
