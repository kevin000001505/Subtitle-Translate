"""Which subtitle track inside a video a translate job extracts its source subtitle from, and in
which language.

Seam: `main.pick_subtitle_stream` on probed streams, plus one end-to-end read of
`main.extract_source_sub_from_mkv` against a real two-track MKV, so the choice is covered both as
the rule it is and as the file it leaves on disk. No test looks at how ffprobe or ffmpeg is called.

Why the rule exists: a Bluray remux carries a signs-and-songs track beside its dialogue, both tagged
`eng`, and the signs track is listed first. Taking the first English track gave a job the
typesetting - 86 EIGHTY-SIX S01E12 extracted 4167 cues of which 3500 were a single letter under an
`{\\an8}` tag, animating a sign a letter at a time - and a model can answer no such chunk, so the
job failed with `6 of 17 chunks had no usable translation` and the episode got no subtitle at all.
A track's Title is the only thing that separates the two: cue count does not, because the signs
track there holds nearly as many cues as the dialogue it sits beside.
"""
import asyncio

import main


SIGNS_SRT = """1
00:00:01,000 --> 00:00:02,000
{\\an8}S

2
00:00:03,000 --> 00:00:04,000
{\\an8}i
"""

DIALOGUE_SRT = """1
00:00:01,000 --> 00:00:02,000
Nobody is coming for us.

2
00:00:03,000 --> 00:00:04,000
Then we walk out on our own.
"""


def stream(index, lang="eng", title=None, cues=None):
    """One subtitle stream in the shape ffprobe answers it.

    `cues` is the `NUMBER_OF_FRAMES` tag mkvmerge writes; a track made by another muxer carries
    none, and this leaves it out the same way."""
    tags = {"language": lang} if lang else {}
    if title is not None:
        tags["title"] = title
    if cues is not None:
        tags["NUMBER_OF_FRAMES"] = str(cues)
    return {"index": index, "codec_name": "ass", "tags": tags}


def chosen(*streams, langs=("en", "ja")):
    """The index of the track a job would extract from a video carrying these streams."""
    picked = main.pick_subtitle_stream(list(streams), langs)
    return None if picked is None else picked.stream["index"]


def chosen_lang(*streams, langs=("en", "ja")):
    """The language a job would name the file it extracted from these streams."""
    picked = main.pick_subtitle_stream(list(streams), langs)
    return None if picked is None else (picked.lang, picked.tagged)


def test_the_dialogue_track_is_chosen_over_a_signs_and_songs_track_listed_first():
    """The 86 EIGHTY-SIX S01E12 remux, in the order it lists its tracks."""
    assert chosen(stream(3, title="Signs & Songs@EMBER"),
                  stream(4, title="Dialogue@Kantai")) == 4


def test_a_fuller_signs_track_still_loses_to_the_dialogue_beside_it():
    """Cue count is no test of what a track is: the signs track of that same remux holds 4167 cues
    against the dialogue's 4465, and a typesetting track that animates more signs would hold more
    than the dialogue. Only the Title decides."""
    assert chosen(stream(3, title="Signs & Songs@EMBER", cues=9000),
                  stream(4, title="Dialogue@Kantai", cues=4465)) == 4


def test_every_wording_of_a_signs_or_forced_title_loses_to_an_untitled_track():
    for title in ("Signs", "English (Signs/Songs)", "Songs", "Forced", "forced",
                  "Typesetting", "Signs & Songs@EMBER"):
        assert chosen(stream(2, title=title), stream(3)) == 3, title


def test_a_release_whose_only_english_track_is_signs_still_gets_that_track():
    """86 EIGHTY-SIX S01E01-E11 ship one "English Signs" track and nothing else. Their dates and
    place names are translated, as they were before this choice existed; refusing would take a
    working result away from every signs-only release."""
    assert chosen(stream(2, title="English Signs")) == 2


def test_the_fullest_of_two_full_english_tracks_is_chosen():
    """Dialogue beside an SDH track: both carry the episode, and the fuller one carries more of it."""
    assert chosen(stream(2, title="English SDH", cues=900),
                  stream(3, title="English", cues=1200)) == 3


def test_english_tracks_the_muxer_left_uncounted_stay_in_probe_order():
    """No `NUMBER_OF_FRAMES` tag means no cue count to go by, and the first English track is what
    this function's caller took before it read cue counts at all."""
    assert chosen(stream(2, title="English"), stream(3, title="English Commentary")) == 2


def test_a_japanese_track_is_taken_as_japanese_when_no_track_is_english():
    """The anime case: a release carrying only a Japanese track is extracted as Japanese and says
    so, rather than being written as an `.en.srt` the model would then be told was English."""
    assert chosen(stream(2, lang="jpn"), stream(3, lang="ger")) == 2
    assert chosen_lang(stream(2, lang="jpn")) == ("ja", True)


def test_a_track_in_no_source_language_is_the_fallback_and_is_not_claimed_as_tagged():
    """German only: there is no source language here, so the first track is taken as the fallback
    it has always been, named as the first preferred language and marked untagged - which is what
    puts the warning in the log instead of a quiet claim about what the cues are."""
    assert chosen(stream(2, lang="ger"), stream(3, lang="fre")) == 2
    assert chosen_lang(stream(2, lang="ger")) == ("en", False)


def test_an_untagged_track_is_the_fallback_when_no_track_names_a_source_language():
    assert chosen(stream(2, lang=None)) == 2
    assert chosen_lang(stream(2, lang=None)) == ("en", False)


def test_english_is_chosen_over_japanese_listed_first():
    """English before Japanese, whatever order the muxer wrote them in: a dual-subtitle release is
    translated out of the language the models were measured on."""
    assert chosen(stream(2, lang="jpn"), stream(3, lang="eng")) == 3
    assert chosen_lang(stream(2, lang="jpn"), stream(3, lang="eng")) == ("en", True)


def test_japanese_is_chosen_when_english_is_not_a_candidate():
    """A job writing English reads Japanese: `source_langs` leaves the target out, so the English
    track beside it is no source for it."""
    assert chosen(stream(2, lang="jpn"), stream(3, lang="eng"), langs=("ja",)) == 2


def test_the_signs_rule_applies_within_the_japanese_tracks_too():
    """The track choice is made inside the language that won, so a Japanese signs track loses to
    the Japanese dialogue beside it exactly as an English one does."""
    assert chosen(stream(2, lang="jpn", title="Signs & Songs"),
                  stream(3, lang="jpn", title="Dialogue")) == 3


def test_a_video_with_no_subtitle_track_chooses_nothing():
    assert chosen() is None


def test_extraction_writes_the_dialogue_of_a_video_that_also_carries_signs(tmp_path, make_mkv):
    """End to end: the `.en.srt` a job would translate holds the dialogue, not the typesetting."""
    video = make_mkv(tmp_path / "Episode.mkv",
                     tracks=[("eng", "Signs & Songs@EMBER", SIGNS_SRT),
                             ("eng", "Dialogue@Kantai", DIALOGUE_SRT)])

    out = asyncio.run(main.extract_source_sub_from_mkv(str(video)))

    assert out is not None, "nothing was extracted"
    assert (out.path, out.lang) == (str(tmp_path / "Episode.en.srt"), "en")
    text = open(out.path, encoding="utf-8").read()
    assert "Nobody is coming for us." in text
    assert "{\\an8}" not in text


def test_extraction_of_a_japanese_only_video_writes_a_ja_srt(tmp_path, make_mkv):
    """End to end for the anime case: the file left on disk is named `.ja.srt`, so the job that
    translates it knows to tell the model its cues are Japanese."""
    video = make_mkv(tmp_path / "Episode.mkv", tracks=[("jpn", None, DIALOGUE_SRT)])

    out = asyncio.run(main.extract_source_sub_from_mkv(str(video)))

    assert out is not None, "nothing was extracted"
    assert (out.path, out.lang, out.label) == (str(tmp_path / "Episode.ja.srt"), "ja",
                                               main.SOURCE_FROM_EXTRACTION)
    assert "Nobody is coming for us." in open(out.path, encoding="utf-8").read()
