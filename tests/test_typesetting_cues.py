"""The cues a translate job leaves out of its requests, and what becomes of them.

Seam: a translate job through the `llama` fake, asserting on the `[ID] text` lines each request
carried and on the saved file, in the style of tests/test_translate.py; `main.is_translatable` is
asserted directly where the question is the rule itself rather than a job's behaviour.

Why the rule exists: a track that carries an episode's dialogue carries its typesetting too, and a
typeset sign animates a letter at a time, one cue per letter. The 86 EIGHTY-SIX S01E12 dialogue
track holds 4465 cues - 3500 of them a single letter, 556 empty, around 272 lines of speech.
Sent to a model those fragments broke the file two ways: they inflated a request past what the
model would answer, so a reply arrived truncated and its chunk counted as failed, and the letters
the model handed back unchanged (there being nothing to translate in "t") counted as echoed
English, which fails a whole file on its own. The episode got no subtitle at all either way.
"""
import pysubs2

import conftest
import main
from test_translate import CHAT, lines, requests_in_line_order, run_process_movie, srt, translate


def sent(llama) -> list[list[str]]:
    """The `[ID] text` lines of each request, split into words - what the model was asked to
    translate, and nothing the job kept back. In line order, not arrival order."""
    return [conftest.chunk_lines(r).split() for r in requests_in_line_order(llama)]


def cue(text):
    """One cue carrying this text, as pysubs2 reads it out of an SRT."""
    return pysubs2.SSAEvent(start=0, end=1000, text=text)


def shifted(start, end, text):
    """A saved cue: these seconds in milliseconds, under the offset the app applies to every cue
    it writes (TIME_OFFSET_MS), translated or held back alike."""
    return (round(start * 1000) + main.TIME_OFFSET_MS,
            round(end * 1000) + main.TIME_OFFSET_MS, text)


# ---------- the rule itself ----------

def test_a_line_of_speech_is_translatable():
    for text in ("Nobody is coming for us.", "Hmm.", "December 2nd, Stellar Year 2148",
                 "I'm fine.", "<i>Go.</i>"):
        assert main.is_translatable(cue(text)), text


def test_a_short_line_is_translatable_on_the_punctuation_it_carries():
    """However short, a line of speech almost always carries a mark. A cut-off line carries only a
    dash, which is why the dashes are in TRANSLATABLE_PUNCTUATION."""
    for text in ("Yes.", "What?", "Shin!", "Well\u2014", "Hey,", "But..."):
        assert main.is_translatable(cue(text)), text


def test_a_name_long_enough_to_be_a_word_is_translatable_without_punctuation():
    assert main.is_translatable(cue("Teppy"))


def test_a_typesetting_fragment_is_not_translatable():
    """A single letter under a positioning tag is one frame of a sign being drawn. `{\\an8}` is an
    override block, so the cue's visible text is the letter alone."""
    for text in ("{\\an8}t", "{\\an8}", "t", "A", "", "   ", "♪", "2148", "-", "...", "{\\an5}5"):
        assert not main.is_translatable(cue(text)), text


def test_a_short_bare_cue_is_translatable_on_its_own():
    """Read alone, a two-letter cue carrying nothing else is speech: "Hi" and "OK" are lines
    somebody says. That a song's "wa" looks identical is what `karaoke_tokens` is for."""
    for text in ("Hi", "OK", "wa"):
        assert main.is_translatable(cue(text)), text


def subs_of(*texts):
    """A file of these cues, two seconds apart, as pysubs2 holds one."""
    return [pysubs2.SSAEvent(start=i * 2000, end=i * 2000 + 1000, text=t)
            for i, t in enumerate(texts)]


def test_a_syllable_the_file_repeats_is_read_as_karaoke():
    """The opening song, typeset a syllable at a time and two layers deep, so each token comes back
    far more often than anyone says a word. KARAOKE_MIN_REPEATS of them is the test."""
    song = ["{\\an8}wa", "{\\an8}ru"] * main.KARAOKE_MIN_REPEATS
    subs = subs_of(*song, "Hold the line.")

    assert main.karaoke_tokens(subs) == {"wa", "ru"}
    assert [i for i, _ in main.translatable_cues(subs)] == [len(song)]


def test_the_same_short_line_said_twice_is_not_karaoke():
    """A short line is said once or twice; that is the whole difference from a syllable sung
    through a chorus, and it has to stay in."""
    subs = subs_of("Hi", "Hold the line.", "Hi")

    assert main.karaoke_tokens(subs) == set()
    assert len(main.translatable_cues(subs)) == 3


def test_a_repeated_name_is_too_long_to_be_read_as_karaoke():
    """KARAOKE_MAX_LETTERS keeps a name called out all episode ("Teppy") out of it, however often
    it is repeated."""
    subs = subs_of(*["Teppy"] * (main.KARAOKE_MIN_REPEATS * 2))

    assert main.karaoke_tokens(subs) == set()


def test_a_repeated_line_with_punctuation_is_not_karaoke():
    """A mark says it is speech, so repetition never counts against it."""
    subs = subs_of(*["Yes."] * (main.KARAOKE_MIN_REPEATS * 2))

    assert main.karaoke_tokens(subs) == set()


def test_a_lower_case_syllable_reads_as_karaoke_whatever_the_file_does():
    """Case is the cue-level signal. A song is written as it is sung, in lower case."""
    for text in ("wa", "ru", "chi", "ge", "ou", "sen", "kyou"):
        assert main.reads_as_syllable(text), text


def test_a_short_line_an_english_subtitle_would_write_does_not_read_as_karaoke():
    """An English subtitle gives even its shortest line a capital or a mark."""
    for text in ("Hi", "OK", "No.", "Yes", "Teppy", "running"):
        assert not main.reads_as_syllable(text), text


def test_a_syllable_repeated_only_a_few_times_is_still_dropped():
    """The case that the repetition arm alone missed. S01E12 carries two songs: one repeats each
    syllable dozens of times, the other only four, and a 104-cue request built out of the second
    came back empty from the model. Case catches it where counting could not."""
    song = ["{\\an8}chi", "{\\an8}ge"] * 2
    subs = subs_of(*song, "Hold the line.")

    assert main.karaoke_tokens(subs) == set(), "too few repeats for the counting arm"
    assert [i for i, _ in main.translatable_cues(subs)] == [len(song)]


# ---------- what a job does with them ----------

SIGN = [(10 + i * 0.1, 10.1 + i * 0.1, f"{{\\an8}}{ch}") for i, ch in enumerate("TERMINAL")]


def test_the_letters_of_a_typeset_sign_are_never_sent_to_the_model(media, llama):
    (media / "Movie.en.srt").write_text(srt((1, 2, "Hold the line."), *SIGN,
                                            (30, 31, "We are falling back.")))

    run_process_movie(media, translator=CHAT)

    assert sent(llama) == [["[0]", "Hold", "the", "line.", "[9]", "We", "are", "falling", "back."]]


def test_a_cue_the_job_held_back_is_left_out_of_the_saved_file(media, llama):
    """The sign is drawn, not spoken, and the saved file carries only what was translated.

    Keeping the English looked harmless while each letter sat under the `{\\an8}` tag that put it
    beside the sign - but SRT cannot carry an ASS override, so pysubs2 drops the tag on save and
    every letter falls to the bottom of the screen, where it flickers over the dialogue. One 86
    EIGHTY-SIX episode saved that way held 378 translated lines against 3760 loose letters, 1636 of
    them overlapping a line of speech. The typesetting is still in the video's own signs track."""
    (media / "Movie.en.srt").write_text(srt((1, 2, "Hold the line."), *SIGN))

    run_process_movie(media, translator=CHAT)

    assert lines(media / "Movie.zh-TW.srt") == [shifted(1, 2, "zh-TW: Hold the line.")]


def test_a_cue_the_model_handed_back_unchanged_still_keeps_its_place(media, llama):
    """Only a cue no request carried is dropped. A cue that was asked about and came back as the
    English it was sent is a line of speech the model did nothing with, not typesetting: it stays,
    so the line is there to read and nothing silently disappears from the episode."""
    llama.answers = {"Hold the line.": "Hold the line."}
    (media / "Movie.en.srt").write_text(srt((1, 2, "Hold the line."), *SIGN,
                                            (30, 31, "We are falling back.")))

    run_process_movie(media, translator=CHAT)

    assert lines(media / "Movie.zh-TW.srt") == [
        shifted(1, 2, "Hold the line."),
        shifted(30, 31, "zh-TW: We are falling back."),
    ]


def test_a_file_that_is_mostly_fragments_is_still_saved(media, llama):
    """The echo guard counts only the cues the job asked about. Before it did, a model handing back
    the letters it was given - the only thing it can do with "t" - made most of the file's cues
    unchanged and failed it, taking the real lines down with them."""
    llama.answers = {f"{{\\an8}}{ch}": f"{{\\an8}}{ch}" for ch in "TERMINAL"}
    (media / "Movie.en.srt").write_text(srt((1, 2, "Hold the line."), *SIGN))

    run_process_movie(media, translator=CHAT)

    assert [t for _, _, t in lines(media / "Movie.zh-TW.srt")][0] == "zh-TW: Hold the line."


def test_a_subtitle_of_nothing_but_fragments_is_not_saved(media, llama):
    """A signs-only track with no sentence in it: there is nothing to translate, no request is
    worth making, and writing the English out under the Chinese name would block every retry."""
    (media / "Movie.en.srt").write_text(srt(*SIGN))

    run_process_movie(media, translator=CHAT)

    assert llama.requests == []
    assert not (media / "Movie.zh-TW.srt").exists()


def test_a_sign_between_two_conversations_does_not_join_them(media, llama,
                                                             one_request_per_paragraph):
    """Paragraphs are runs of cues no long pause apart, and a sign drawn through a pause used to
    bridge it: the letters sat 0.1 s apart and merged two scenes into one paragraph. Grouping reads
    the dialogue's own pauses now."""
    (media / "Movie.en.srt").write_text(srt((1, 2, "Hold the line."), *SIGN,
                                            (30, 31, "We are falling back.")))

    run_process_movie(media, translator=CHAT)

    assert sent(llama) == [["[0]", "Hold", "the", "line."], ["[9]", "We", "are", "falling", "back."]]


def test_fragments_are_not_sent_as_context_either(media, llama, monkeypatch,
                                                  one_request_per_paragraph):
    """Four letters of a sign tell a model nothing about the line it is about to translate, and
    they crowd out the speech that would have."""
    monkeypatch.setattr(main, "CONTEXT_LINES", 2)
    (media / "Movie.en.srt").write_text(srt((1, 2, "One."), (2.5, 3.5, "Two."), *SIGN,
                                            (30, 31, "Three.")))

    run_process_movie(media, translator=CHAT)

    assert requests_in_line_order(llama)[-1]["messages"][1]["content"] == (
        "PREVIOUS LINES (context only, do not translate):\n[0] One.\n[1] Two.\n\n"
        "INPUT:\n[10] Three.")


def test_holding_fragments_back_shrinks_the_request(media, llama):
    """The point of the rule, in the shape that broke S01E12: a few lines of speech buried in
    hundreds of single letters go out as a request of a few lines, not of hundreds."""
    letters = [(10 + i * 0.1, 10.05 + i * 0.1, f"{{\\an8}}{'abcdefghij'[i % 10]}")
               for i in range(300)]
    (media / "Movie.en.srt").write_text(srt((1, 2, "Hold the line."), *letters,
                                            (60, 61, "We are falling back.")))

    run_process_movie(media, translator=CHAT)

    assert sent(llama) == [["[0]", "Hold", "the", "line.", "[301]", "We", "are", "falling", "back."]]
    assert len(lines(media / "Movie.zh-TW.srt")) == 2, "300 letters left out of the file too"


# ---------- a syllable the marks around it got sent anyway ----------

def test_a_syllable_that_came_back_untranslated_is_dropped():
    """`ki,` and `ki！` are what S01E23 saved 14 of: typeset romaji that reached the model because
    it was punctuated, and came back as it went because there is nothing in it to translate."""
    for text in ("ki,", "ki!", "ki，", "ki！", "wa.", "（ra）"):
        assert main.stayed_a_typeset_syllable(text), text


def test_a_line_that_came_back_translated_is_kept():
    for text in ("守住陣線", "好。", "是嗎？", "Kitty，守住陣線"):
        assert not main.stayed_a_typeset_syllable(text), text


def test_a_short_line_an_english_subtitle_capitalised_is_kept():
    """The same signal `reads_as_syllable` uses: a subtitle gives even its shortest line a capital,
    so an untranslated "OK" or "Yeah." is a line the model skipped, not typesetting."""
    for text in ("OK", "Yeah.", "No.", "Shin!", "Hi"):
        assert not main.stayed_a_typeset_syllable(text), text


def test_a_phrase_is_kept_however_short():
    for text in ("so what?", "not yet", "i do."):
        assert not main.stayed_a_typeset_syllable(text), text


def test_a_real_short_line_left_in_english_is_dropped_too():
    """What the rule costs, said plainly: a lowercase line cut mid-sentence that the model left
    untranslated is indistinguishable from a syllable and goes with it. Across every 86 EIGHTY-SIX
    file saved so far that is 0 cues against 14 of the song, because a real line comes back
    translated - but it is the trade, and it is why the test is on the reply and not the source."""
    assert main.stayed_a_typeset_syllable("to.")


def test_a_song_syllable_the_model_echoes_is_left_out_of_the_saved_file(media, llama):
    """End to end: the syllables are punctuated, so they are sent and `is_translatable` keeps them;
    the reply decides, and the dialogue around them is unaffected."""
    song = [(10 + i * 0.4, 10.3 + i * 0.4, t) for i, t in enumerate(["ki,", "ki!", "ra,", "ra!"])]
    llama.answers = {t: t for _, _, t in song}
    llama.answers["Hold the line."] = "守住陣線"
    (media / "Movie.en.srt").write_text(srt((1, 2, "Hold the line."), *song))

    run_process_movie(media, translator=CHAT)

    assert lines(media / "Movie.zh-TW.srt") == [shifted(1, 2, "守住陣線")]
