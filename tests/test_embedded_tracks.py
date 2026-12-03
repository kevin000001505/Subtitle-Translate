"""Embedded tracks: the subtitle tracks inside a video, listed in a title's subtitle list.

Seam (#81): `GET /library/{server}` through the `library` fixture's TestClient against the Jellyfin
HTTP fake, plus the Jellyfin client's own item reading in the style of tests/test_media_servers.py.
A test names what a panel lists and what it marks, never what a helper returned: the language a track
reads as is answered through the endpoint, the way a badge and a convertible mark are.

No test writes a file under the fixture's media folder for a track to be found: a track inside the
video is no file this backend can open, which is the whole difference between it and a listed sidecar
(GLOSSARY). That difference is why no badge counts a track, why a convert job never reads one, and why
a title's subtitle list has to say which of its rows this service could overwrite.

What the page draws from these entries - the embedded mark, the image-subtitle mark, the stream's own
Title - has no automated seam in this repo and is covered by QA, as #80's Seams say.

Criterion 7 is here as one before-and-after read of the same library, because the risk is the new field
itself: the same page has to answer the same badges, the same convertible marks and the same benchmark
pairs with tracks listed in it. A convert job's source choice with an embedded track present is already
named in tests/test_convert.py (`test_a_chinese_track_inside_the_video_is_no_convert_source_...`) and
is not repeated here.
"""
import main

from conftest import (ARRIVAL, JELLYFIN_ITEMS, jellyfin_audio_stream, jellyfin_subtitle_stream,
                      jellyfin_video_stream)
from test_benchmark_candidates import ask, names_of


def backend_path(lib, server_path: str) -> str:
    """The media-folder path this fixture's path map answers this Jellyfin path with."""
    return server_path.replace("/data/media", str(lib.root))


def title_has(lib, *streams, item_id="m1") -> None:
    """Make the Jellyfin fake answer this item with exactly these media streams.

    Replaces the shared item's own streams, so the tracks under test are the only subtitles the
    listing carries, whatever the shared fixture happens to put beside them."""
    items = [dict(item, MediaStreams=list(streams)) if item["Id"] == item_id else item
             for item in JELLYFIN_ITEMS["Items"]]
    lib.http.title_items = {"Items": items}


def reread(lib) -> None:
    """Drop the cached library listing, so the next page really asks Jellyfin again."""
    main._library_cache.clear()


def card_page(lib, lang="zh-TW") -> list:
    """Every library card, as the page answers it."""
    return lib.client.get(f"/library/jellyfin?lang={lang}").json()["titles"]


def card(lib, name="Arrival", lang="zh-TW") -> dict:
    """One library card, as the page answers it."""
    return [t for t in card_page(lib, lang) if t["name"] == name][0]


def panel_entries(lib, name="Arrival", lang="zh-TW") -> list:
    """One card's subtitle list, as the backend answers it: every entry, in the order a panel lists
    them."""
    return card(lib, name, lang)["subtitles"]


def test_a_movie_lists_the_subtitle_track_inside_its_video(library):
    """Criterion 2 - and criterion 1 on the client side, in tests/test_media_servers.py: Jellyfin
    reports the tracks inside a video in the same listing it reports
    the files next to it, and this backend dropped them, so an operator could not tell that a title's
    only English subtitle is a track a job could extract. The list carries it as an entry of its own,
    marked as embedded, with no path - it is no file on disk this service could read or overwrite -
    and labelled from the stream index and codec Jellyfin named it by."""
    title_has(library, jellyfin_video_stream(f"{ARRIVAL}.mkv", index=0), jellyfin_audio_stream(index=1),
              jellyfin_subtitle_stream(None, lang="eng", external=False, codec="subrip", index=2))

    assert panel_entries(library) == [
        {"embedded": True, "label": "Stream #2 (subrip)", "path": None, "naming": "eng",
         "status": "matched", "langs": ["en"], "image": False, "title": None},
    ]


def test_a_movie_lists_its_embedded_tracks_after_the_files_beside_its_video(library):
    """Criterion 2: a track inside the video joins the list after the subtitle files the server
    reported next to the video, so an operator reads first what this service could overwrite and then
    what lives inside it. A listed sidecar says it is not embedded and keeps its filename and its full
    backend path; a track says it is embedded and has neither, because it has no file."""
    title_has(library, jellyfin_video_stream(f"{ARRIVAL}.mkv", index=0), jellyfin_audio_stream(index=1),
              jellyfin_subtitle_stream(f"{ARRIVAL}.en.srt", index=4),
              jellyfin_subtitle_stream(None, lang="eng", external=False, codec="subrip", index=2),
              jellyfin_subtitle_stream(f"{ARRIVAL}.zh-TW.srt", lang="zho", index=3))

    assert panel_entries(library) == [
        {"embedded": False, "filename": "Arrival.en.srt", "path": backend_path(library, f"{ARRIVAL}.en.srt"),
         "naming": ".en.srt", "status": "matched", "langs": ["en"]},
        {"embedded": False, "filename": "Arrival.zh-TW.srt",
         "path": backend_path(library, f"{ARRIVAL}.zh-TW.srt"), "naming": ".zh-TW.srt",
         "status": "matched", "langs": ["zh-TW"]},
        {"embedded": True, "label": "Stream #2 (subrip)", "path": None, "naming": "eng",
         "status": "matched", "langs": ["en"], "image": False, "title": None},
    ]


def test_an_embedded_chi_or_zho_track_reads_as_chinese_without_saying_which_script(library):
    """Criterion 3: Jellyfin normalises a Chinese track's tag to `chi` or `zho` - the same two
    spellings a `.zho.srt` carries - so a track's tag is read through the same alias table a filename
    is read through, and answers the same thing for both spellings: both Chinese codes, marked
    ambiguous. A track whose tag says only "Chinese" is never shown as Traditional Chinese."""
    for tag in ("chi", "zho"):
        title_has(library, jellyfin_subtitle_stream(None, lang=tag, external=False, codec="subrip",
                                                    index=2))
        reread(library)

        entry, = panel_entries(library)
        assert (entry["naming"], entry["status"], entry["langs"]) == (tag, "ambiguous",
                                                                      ["zh-TW", "zh-CN"])


def test_an_image_based_track_is_marked_as_an_image_subtitle_and_still_listed(library):
    """Criterion 4: PGS in both of the spellings ffmpeg names it by, and VobSub in both of its,
    are marked as image subtitles - and every one of them is still listed, because these are the
    titles whose only English subtitle needs OCR, and a list that hid them would read as titles with
    no English subtitle at all. A text track beside them carries no such mark."""
    codecs = ("hdmv_pgs_subtitle", "pgssub", "dvb_subtitle", "dvd_subtitle", "subrip", "ass")
    title_has(library, *(jellyfin_subtitle_stream(None, lang="eng", external=False, codec=codec,
                                                  index=index)
                         for index, codec in enumerate(codecs, start=2)))

    assert [(e["label"], e["image"], e["langs"]) for e in panel_entries(library)] == [
        ("Stream #2 (hdmv_pgs_subtitle)", True, ["en"]),
        ("Stream #3 (pgssub)", True, ["en"]),
        ("Stream #4 (dvb_subtitle)", True, ["en"]),
        ("Stream #5 (dvd_subtitle)", True, ["en"]),
        ("Stream #6 (subrip)", False, ["en"]),
        ("Stream #7 (ass)", False, ["en"]),
    ]


def jellyfin_reports_no_text_flag(stream) -> dict:
    """This stream as a media server that never classified it would answer it: with no text-or-picture
    flag at all. Jellyfin carries that flag today, and an item it has never probed answers without it."""
    return {key: value for key, value in stream.items() if key != "IsTextSubtitleStream"}


def jellyfin_says_the_stream_is_no_text(stream) -> dict:
    """This stream as a media server that did classify it would answer it: the flag present and saying
    it is no text. The codec stays one this repo's list does not call a picture, so only the server's
    own reading can mark such a track - nothing here has looked inside the video."""
    return {**stream, "IsTextSubtitleStream": False}


def test_a_track_the_server_said_is_no_text_is_marked_whatever_its_codec(library):
    """Criterion 4 from the other side: the mark cannot rest on this repo's codec list alone. A track
    the server itself reports as no text is marked as an image subtitle even when its codec is one this
    list does not call a picture - the server probed the file and this backend never did - and a track
    the server called text carries no mark."""
    title_has(library, jellyfin_says_the_stream_is_no_text(
                  jellyfin_subtitle_stream(None, lang="eng", external=False, codec="subrip", index=1)),
              jellyfin_subtitle_stream(None, lang="eng", external=False, codec="ass", index=2))

    assert [(e["label"], e["image"]) for e in panel_entries(library)] == [
        ("Stream #1 (subrip)", True),
        ("Stream #2 (ass)", False),
    ]


def test_an_image_subtitle_is_marked_even_when_the_server_named_no_text_flag(library):
    """Criterion 4 again: the mark is what tells an operator why a job cannot read this title's only
    English subtitle, so it cannot rest on one field a listing happens to carry. A PGS track is marked
    when the server says it is not text, and when it says nothing at all."""
    title_has(library, jellyfin_subtitle_stream(None, lang="eng", external=False, codec="subrip",
                                                index=1),
              jellyfin_reports_no_text_flag(
                  jellyfin_subtitle_stream(None, lang="eng", external=False,
                                           codec="hdmv_pgs_subtitle", index=2)))

    assert [(e["label"], e["image"]) for e in panel_entries(library)] == [
        ("Stream #1 (subrip)", False),
        ("Stream #2 (hdmv_pgs_subtitle)", True),
    ]


def test_a_track_the_server_gave_no_index_for_is_still_listed_and_named_by_its_codec(library):
    """The index is what a track is named by, and a server that never probed an item answers no index
    for it. The track is still listed, and says which part is unknown instead of making a number up:
    two tracks the server never numbered read as two rows an operator could name a job for, not as one
    track called Stream #None."""
    title_has(library, jellyfin_subtitle_stream(None, lang="eng", external=False, codec="subrip"),
              jellyfin_subtitle_stream(None, lang="eng", external=False, codec="hdmv_pgs_subtitle"))

    assert [(e["label"], e["image"]) for e in panel_entries(library)] == [
        ("Stream #? (subrip)", False),
        ("Stream #? (hdmv_pgs_subtitle)", True),
    ]


def test_a_streams_title_is_free_text_and_resolves_no_language(library):
    """Criterion 5: a stream's Title is whatever whoever made the file typed - "Traditional", "SDH",
    "Forced" - and naming a script there is the guesswork this service refuses everywhere else. It is
    shown as the free text it is, and the language a row reads as still comes from the tag alone: a
    track titled "Traditional" with no tag reads as no language at all, and one titled "Traditional" on
    a `chi` tag reads as ambiguous Chinese with "Traditional" shown beside it."""
    title_has(library,
              jellyfin_subtitle_stream(None, lang=None, external=False, codec="subrip", index=1,
                                       title="Traditional"),
              jellyfin_subtitle_stream(None, lang="chi", external=False, codec="subrip", index=2,
                                       title="Traditional"),
              jellyfin_subtitle_stream(None, lang="eng", external=False, codec="ass", index=3,
                                       title="SDH"))

    assert [(e["label"], e["title"], e["naming"], e["status"], e["langs"])
            for e in panel_entries(library)] == [
        ("Stream #1 (subrip)", "Traditional", None, "unrecognised", []),
        ("Stream #2 (subrip)", "Traditional", "chi", "ambiguous", ["zh-TW", "zh-CN"]),
        ("Stream #3 (ass)", "SDH", "eng", "matched", ["en"]),
    ]


def test_an_embedded_track_reaches_a_title_whose_video_path_no_path_map_rule_covers(library):
    """Criterion 6: Elsewhere is the title no path map rule reaches, and it is the one an
    operator most needs to read - the video this service cannot open. Its tracks are no files, so the
    path map has nothing to say about them: they reach its list whatever the mapping answers, while
    the card itself stays unmapped and names the server path it could not map."""
    title_has(library, jellyfin_subtitle_stream(None, lang="eng", external=False,
                                                codec="hdmv_pgs_subtitle", index=1), item_id="m2")

    assert panel_entries(library, "Elsewhere") == [
        {"embedded": True, "label": "Stream #1 (hdmv_pgs_subtitle)", "path": None, "naming": "eng",
         "status": "matched", "langs": ["en"], "image": True, "title": None},
    ]
    assert card(library, "Elsewhere")["status"] == "unmapped"
    assert card(library, "Elsewhere")["server_path"] == "/data/JellyBridge/Elsewhere.mkv"


def candidate_pairs(lib) -> list:
    """What the benchmark tab offers, in its own words: each candidate with the naming it read for
    each side of the pair."""
    return [(c["name"], c["source"]["naming"], c["source"]["status"],
             c["target"]["naming"], c["target"]["status"]) for c in ask(lib)["candidates"]]


def page_marks(lib) -> tuple:
    """What every library card says about this service's own work: its badge, its convertible mark,
    and a show's count of convertible episodes."""
    return tuple((t["name"], t["status"], t["convert_source"] if t["kind"] == "movie" else t["convertible"])
                 for t in card_page(lib))


def test_embedded_tracks_move_no_badge_no_convertible_mark_and_no_benchmark_pair(library):
    """Criterion 7: a badge counts the one `<lang>.srt` this service writes, a convertible mark names
    the file a convert job would read, and a benchmark pair is two files holding the same dialogue. A
    track inside the video is no file at all, so the same library answers the same badges, the same
    marks and the same pairs with three tracks inside Arrival as it did with none, and a title whose
    only Chinese is inside its video is still no candidate."""
    sidecars = [jellyfin_video_stream(f"{ARRIVAL}.mkv", index=0), jellyfin_audio_stream(index=1),
                jellyfin_subtitle_stream(f"{ARRIVAL}.en.srt", index=2),
                jellyfin_subtitle_stream(f"{ARRIVAL}.zh-TW.srt", lang="zho", index=3)]
    title_has(library, *sidecars)

    assert [e for e in panel_entries(library) if e["embedded"]] == []
    before = (page_marks(library), candidate_pairs(library))
    assert before[0][0] == ("Arrival", "done", None)      # the `.zh-TW.srt` is already the wanted file

    title_has(library, *sidecars,
              jellyfin_subtitle_stream(None, lang="chi", external=False, codec="subrip", index=4),
              jellyfin_subtitle_stream(None, lang="eng", external=False,
                                       codec="hdmv_pgs_subtitle", index=5),
              jellyfin_subtitle_stream(None, lang="chi", external=False, codec="subrip", index=6,
                                       title="Traditional"))
    reread(library)

    assert (page_marks(library), candidate_pairs(library)) == before
    assert [(e["label"], e["status"], e["image"]) for e in panel_entries(library) if e["embedded"]] == [
        ("Stream #4 (subrip)", "ambiguous", False),
        ("Stream #5 (hdmv_pgs_subtitle)", "matched", True),
        ("Stream #6 (subrip)", "ambiguous", False),
    ]

    title_has(library, jellyfin_video_stream(f"{ARRIVAL}.mkv", index=0), jellyfin_audio_stream(index=1),
              jellyfin_subtitle_stream(f"{ARRIVAL}.en.srt", index=2),
              jellyfin_subtitle_stream(None, lang="chi", external=False, codec="subrip", index=3))
    reread(library)
    assert names_of(ask(library)) == []
    assert card(library)["status"] == "missing"
