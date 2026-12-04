"""How a library page reads the name of each subtitle file beside a title (#82).

Seam: `GET /library/{server}` through the `library` fixture and the Jellyfin HTTP fake. A
subtitle's reading is what its name says and nothing more: no file is opened, no stream's
Language tag is read, and no badge moves. Every stream these tests compose carries language
`und`, which no alias recognises, so a reading that came from a stream's tag would fail here.

The reading is display-only and sits beside the alias lookup the jobs use, which is untouched.
`test_an_ai_named_sidecar_and_a_forced_one_change_no_benchmark_candidate` and
`test_an_ai_named_sidecar_and_a_forced_one_change_no_convert_source` are what keep the two
apart: a machine translation is shown in the library, and is still never a benchmark run's
reference subtitle nor a convert job's source.
"""
import pytest

import main

from conftest import ARRIVAL
from test_benchmark_candidates import arrival_sidecars, arrival_subtitles, ask
from test_convert import library_marks


def arrival_is_listed_with(lib, *tails):
    """Make the Jellyfin fake list exactly these subtitle files next to Arrival.

    Each tail is what a file's name puts after the video's own name, spelled as a real library
    spells it: `".en"` is `Arrival.en.srt`, and `"(AI).zh-TW"` is `Arrival(AI).zh-TW.srt`, which
    carries no dot because it is not a naming of the video. Every one of these is Arrival's own
    subtitle, in the folder the video is in.
    """
    arrival_subtitles(lib, *(f"{ARRIVAL}{tail}.srt" for tail in tails))


def library_title(lib, name="Arrival", lang="zh-TW") -> dict:
    """The card this library page answers for one title, as the endpoint answers it."""
    body = lib.client.get(f"/library/jellyfin?lang={lang}").json()
    return next(title for title in body["titles"] if title["name"] == name)


def sidecar_entries(lib, name="Arrival") -> list[dict]:
    """The subtitle entries this library page carries for one title, in the order it lists them."""
    return library_title(lib, name)["subtitles"]


def the_reading_of(lib, filename) -> dict:
    """The one subtitle this library lists, read back with everything the page says about it."""
    entries = sidecar_entries(lib)
    assert [entry["filename"] for entry in entries] == [filename]
    return entries[0]


def test_a_sidecar_this_service_wrote_reads_as_its_language_with_an_ai_mark(library):
    """`Arrival(AI).zh-TW.srt` is the name a translate job writes when the subtitle it translated
    named no language. The page reads it as Traditional Chinese and marks it as this service's
    own, so a machine translation is not a wall of unrecognised rows.

    It carries no naming at all: the file does not begin with the video's name followed by a dot,
    so nothing here could name it, and the filename is what identifies it.

    The page's own status is `naming_status`, not `status`: this response names `status` the
    badge (GLOSSARY: Badge), and a card carries both."""
    arrival_is_listed_with(library, "(AI).zh-TW")

    entry = the_reading_of(library, "Arrival(AI).zh-TW.srt")
    assert (entry["naming"], entry["naming_status"], entry["langs"], entry["ai"]) == (
        None, "matched", ["zh-TW"], True)


def test_the_translation_of_a_subtitle_in_another_format_reads_as_its_language_with_an_ai_mark(library):
    """`Arrival.ass.ja.srt` is the name a translate job writes when it read the subtitle out of an
    `.ass`: the ending says which language the file is, and the part before it says which format
    it was translated from.

    Unlike `(AI)`, this file is a naming of the video, so the page shows the naming it read, and
    shows `.ass` as the marker beside the language."""
    arrival_is_listed_with(library, ".ass.ja")

    entry = the_reading_of(library, "Arrival.ass.ja.srt")
    assert (entry["naming"], entry["naming_status"], entry["langs"], entry["marker"], entry["ai"]) == (
        ".ass.ja.srt", "matched", ["ja"], "ass", True)


def test_a_naming_that_carries_a_language_beside_a_format_this_service_writes_reads_as_that_language(
        library):
    """The other shape of the same name, for a subtitle that did name its language:
    `Arrival.ass.zh-TW.srt`."""
    arrival_is_listed_with(library, ".ass.zh-TW")

    entry = the_reading_of(library, "Arrival.ass.zh-TW.srt")
    assert (entry["naming"], entry["naming_status"], entry["langs"], entry["ai"]) == (
        ".ass.zh-TW.srt", "matched", ["zh-TW"], True)


@pytest.mark.parametrize("tail, langs, marker", [
    # `Arrival.cht(AI).ja.srt` is the name a translate job writes for the translation of a
    # subtitle that did name its language: the mark is glued onto the source's own part, so the
    # part the mark left alone is the language the file is in.
    (".cht(AI).ja", ["ja"], "cht"),
    (".cht(ai).ja", ["ja"], "cht"),            # the mark spelled any way says the same thing
    (".forced(AI).zh-TW", ["zh-TW"], "forced"),
])
def test_a_naming_carrying_the_ai_mark_inside_it_reads_as_its_language_with_that_mark(library,
                                                                                      tail, langs,
                                                                                      marker):
    """Criterion: subtitles this service wrote itself stop reading as unidentifiable files.

    The `(AI)` mark is not always its own part of the naming. A translate job writes the name
    `<source>(AI).<lang>.srt`, so `Arrival.cht(AI).ja.srt` - this service's Japanese of its own
    Traditional Chinese file - carries the mark on the end of the source's part. Read that part as
    a language and the naming names two, which this page refuses; read the mark instead, and the
    naming says one language and where it came from."""
    arrival_is_listed_with(library, tail)

    entry = the_reading_of(library, f"Arrival{tail}.srt")
    assert (entry["naming"], entry["naming_status"], entry["langs"], entry["marker"], entry["ai"]) == (
        f"{tail}.srt", "matched", langs, marker, True)


def test_an_ai_named_sidecar_that_also_carries_a_marker_reads_as_both(library):
    """The two things a naming can carry beside its language, in one name.

    `Arrival(AI).ja.forced.srt` is this service's own file, later marked as covering only foreign
    dialogue. Both are said: the AI mark, and `forced` as the marker the page shows."""
    arrival_is_listed_with(library, "(AI).ja.forced")

    entry = the_reading_of(library, "Arrival(AI).ja.forced.srt")
    assert (entry["naming"], entry["naming_status"], entry["langs"], entry["marker"], entry["ai"]) == (
        None, "matched", ["ja"], "forced", True)


@pytest.mark.parametrize("tail, langs, marker, ai", [
    # An `.ass` is the only format this service writes a translation out of, so a naming built on
    # another format word is not its own: `Arrival.vtt.en.srt` reads as English and no more.
    (".vtt.en", ["en"], "vtt", False),
    # ...and the format has to sit where this service writes it, before the language it wrote:
    # `Arrival.ja.ass.srt` puts it after, so it says Japanese with an `.ass` beside it.
    (".ja.ass", ["ja"], "ass", False),
])
def test_a_naming_built_on_a_format_word_this_service_never_writes_from_claims_no_ai_mark(
        library, tail, langs, marker, ai):
    """Criterion: the panel claims no more than the name says.

    A format word is only a claim about this service's own hand where this service puts one: in
    `<format>.<lang>.srt`, the name it writes when it translates a subtitle held in that format.
    Every other naming that happens to carry a format word is shown as what it is, and nothing is
    claimed about who wrote the file."""
    arrival_is_listed_with(library, tail)

    entry = the_reading_of(library, f"Arrival{tail}.srt")
    assert (entry["naming"], entry["naming_status"], entry["langs"], entry["marker"], entry["ai"]) == (
        f"{tail}.srt", "matched", langs, marker, ai)


@pytest.mark.parametrize("tail, status, langs, marker", [
    (".forced.zh-TW", "matched", ["zh-TW"], "forced"),
    (".zh-TW.forced", "matched", ["zh-TW"], "forced"),
    (".hi.ja", "matched", ["ja"], "hi"),
    (".sdh.en", "matched", ["en"], "sdh"),
    (".forced.hi.zh-TW", "matched", ["zh-TW"], "forced.hi"),
    # A naming can stay ambiguous and still carry a marker: `zh` says Chinese and no more, which
    # is what the alias table has always answered, marker or no marker.
    (".forced.zh", "ambiguous", ["zh-TW", "zh-CN"], "forced"),
])
def test_a_naming_that_carries_a_marker_beside_its_language_reads_as_that_language(library, tail,
                                                                                   status, langs,
                                                                                   marker):
    """Criterion: a library filled by Bazarr reads as languages, not as a wall of unrecognised
    rows.

    Bazarr writes `forced`, `hi` and `sdh` on either side of the language. Exactly one part of the
    naming says which language the file is, so the page reads it as that language and shows the
    rest of the naming as free text beside it. The marker is never resolved to a language: a
    forced subtitle covers only foreign dialogue, so reading `forced` as a language would say
    something the name does not, and swallowing the file would hide a subtitle that is there."""
    arrival_is_listed_with(library, tail)

    entry = the_reading_of(library, f"Arrival{tail}.srt")
    assert (entry["naming"], entry["naming_status"], entry["langs"], entry["marker"], entry["ai"]) == (
        f"{tail}.srt", status, langs, marker, False)


@pytest.mark.parametrize("tail", [".ja.cht", ".cht.zh", ".ass.ja.cht"])
def test_a_naming_where_two_parts_each_resolve_to_a_language_stays_unrecognised(library, tail):
    """The failure this rule exists to avoid: picking one of two languages says something false.

    `.ja.cht` names Japanese and Chinese in one name. `.ass.ja.cht` puts those two beside a
    format this service writes, so reading the format first would call the file this service's own
    Japanese translation - false twice over, since it is also claiming a language. Neither is read
    past the two parts that disagree: each keeps its naming and shows no language at all."""
    arrival_is_listed_with(library, tail)

    entry = the_reading_of(library, f"Arrival{tail}.srt")
    assert (entry["naming"], entry["naming_status"], entry["langs"], entry["marker"], entry["ai"]) == (
        f"{tail}.srt", "unrecognised", [], None, False)


@pytest.mark.parametrize("tail, status, langs", [
    (".en", "matched", ["en"]),
    (".eng", "matched", ["en"]),
    (".cht", "matched", ["zh-TW"]),
    (".chs", "matched", ["zh-CN"]),
    (".zh", "ambiguous", ["zh-TW", "zh-CN"]),
    (".und", "unrecognised", []),
    # An `.ass` beside the video is not a naming of it at all: Jellyfin lists the file, and its
    # name says nothing this service can read as a language.
    (".ass", "unrecognised", []),
])
def test_the_spellings_a_library_already_holds_read_as_they_do_today(library, tail, status, langs):
    """Criterion: a naming matching none of the new shapes stays unrecognised, exactly as today.

    Nothing here reaches back into the names a library has held for years. Each of these is the
    answer `sidecar_langs` has always given, shown through the new reading."""
    arrival_sidecars(library, *(tail[1:].split(".")))

    entry = the_reading_of(library, f"Arrival{tail}.srt")
    assert (entry["naming"], entry["naming_status"], entry["langs"], entry["marker"], entry["ai"]) == (
        f"{tail}.srt", status, langs, None, False)


def test_a_sidecar_named_after_the_folder_it_is_in_stays_unrecognised(library):
    """A name that is not a naming of this video has no naming to show.

    Jellyfin lists `Arrival (2016).srt`, named after the folder rather than the file, and
    `Subs/Arrival.zh-TW.srt`, which is a naming of the video but not one beside it. Neither is
    read as a language, and neither is given a naming it does not carry: the page says what the
    name says."""
    arrival_subtitles(library, f"{ARRIVAL} (2016).srt",
                      "/data/media/Movies/Arrival (2016)/Subs/Arrival.zh-TW.srt")

    assert [(entry["filename"], entry["naming"], entry["naming_status"], entry["langs"], entry["ai"])
            for entry in sidecar_entries(library)] == [
                ("Arrival (2016).srt", None, "unrecognised", [], False),
                ("Arrival.zh-TW.srt", None, "unrecognised", [], False)]


def test_the_ai_mark_comes_from_the_name_alone_so_a_hand_made_file_is_read_the_same_way(library):
    """Criterion: a hand-made file of the same shape is read the same way, and the panel claims no
    more than the name says.

    No job has run in this library, and no job queue record mentions Arrival, so nothing here
    could know whether this service wrote the file. The mark is read out of the name, which is why
    a hand-made `Arrival(AI).zh-TW.srt` carries it too - and why the badge still answers missing
    and the convertible mark stays empty: the mark says what the name says, and moves nothing
    else."""
    arrival_is_listed_with(library, "(AI).zh-TW")

    title = library_title(library)
    assert title["subtitles"][0]["ai"] is True
    assert (title["status"], title["convert_source"]) == ("missing", None)


def test_the_reading_answers_the_same_whatever_language_the_page_asks_for(library):
    """The reading is about the name, not about the language the operator asked to translate to.

    The same library is read for `zh-TW` and for `ja`, and its subtitle entries are identical. The
    badge is the part that follows the asked language, and it stays `missing` for both: none of
    these names is the sidecar a badge answers done for."""
    arrival_is_listed_with(library, "(AI).zh-TW", ".ass.ja", ".forced.zh-CN")
    asked_for_chinese = sidecar_entries(library)

    assert library_title(library, lang="ja")["subtitles"] == asked_for_chinese
    assert (library_title(library)["status"], library_title(library, lang="ja")["status"]) == (
        "missing", "missing")


def test_the_list_is_ordered_the_same_way_whatever_order_the_server_reports_the_files(library):
    """The order is the page's, not the media server's.

    Jellyfin reports sidecars as a set, so the same library could answer its streams in another
    order tomorrow. Listing them in the opposite order changes nothing a page shows, because the
    list is ordered by path and so cannot rearrange itself between two loads."""
    arrival_is_listed_with(library, ".forced.zh-CN", "(AI).ja", ".en", ".cht")
    forward = [entry["filename"] for entry in sidecar_entries(library)]

    arrival_is_listed_with(library, ".cht", ".en", "(AI).ja", ".forced.zh-CN")
    main._library_cache.clear()
    assert [entry["filename"] for entry in sidecar_entries(library)] == forward


def test_an_ai_named_sidecar_and_a_forced_one_change_no_benchmark_candidate(library):
    """Criterion: the reading is display-only, so a machine translation can still never be matched
    as a reference subtitle by a benchmark run.

    The same library is asked twice: once holding the English and Traditional Chinese pair the
    Benchmark tab already offers, and once with this service's own Japanese translation, its own
    `.ass` translation, and a Bazarr `forced` Simplified Chinese sidecar beside them. The answer is
    identical down to the naming each side was matched by, because `benchmark` reads
    `sidecar_langs`, which this reading leaves alone."""
    arrival_sidecars(library, "en", "zh-TW")
    before = ask(library)["candidates"]
    assert [candidate["name"] for candidate in before] == ["Arrival"]

    arrival_is_listed_with(library, ".en", ".zh-TW", "(AI).ja", ".ass.zh-TW", ".forced.zh-CN")
    main._library_cache.clear()
    assert [entry["filename"] for entry in sidecar_entries(library)] == [
        "Arrival(AI).ja.srt", "Arrival.ass.zh-TW.srt", "Arrival.en.srt", "Arrival.forced.zh-CN.srt",
        "Arrival.zh-TW.srt"]
    assert ask(library)["candidates"] == before


def test_an_ai_named_sidecar_and_a_forced_one_change_no_convert_source(library):
    """The same promise on the other job: a convert job's chosen source is unchanged.

    Arrival's `.cht.srt` is what a convert job reads today. Adding this service's own
    Traditional Chinese translation, its own `.ass` translation, and a `forced` Simplified Chinese
    sidecar changes which spellings the page lists, and changes nothing the job would choose:
    `convert_source` reads the same alias lookup as before, and sees no candidate in those names."""
    arrival_sidecars(library, "en", "cht")
    before = library_marks(library)
    assert before["Arrival"] == "cht"

    arrival_is_listed_with(library, ".en", ".cht", "(AI).zh-TW", ".ass.zh-TW", ".forced.zh-CN")
    main._library_cache.clear()
    assert [entry["filename"] for entry in sidecar_entries(library)] == [
        "Arrival(AI).zh-TW.srt", "Arrival.ass.zh-TW.srt", "Arrival.cht.srt", "Arrival.en.srt",
        "Arrival.forced.zh-CN.srt"]
    assert library_marks(library) == before
