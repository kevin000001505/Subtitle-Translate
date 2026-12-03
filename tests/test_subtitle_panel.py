"""The subtitle panel: what a title's panel lists beside a badge.

Seam (#80): `GET /library/{server}` through the `library` fixture's TestClient against the
Jellyfin HTTP fake, read through `subtitles_of`. A test names the entries a panel holds and the
marks they carry, never a function's return value or a call count: the naming is read through the
endpoint, the way the Benchmark tab reads a pair's sides through its own endpoint.

Every entry here is a listed sidecar (GLOSSARY) - a subtitle the fake reported in the item's
media streams with a path the fixture's path map reaches. No test writes a file under the
fixture's media folder for the panel to find: the listing is the whole evidence, the same
evidence the badge and the convertible mark were answered from.

What the panel draws from these entries - each filename with its path on hover, and its line that
it lists more than the badge counts - has no automated seam in this repo and is covered by QA, as
#80's Seams say. The panel itself is #79's card click, and these rows drop into it.
"""
import os

import main

from conftest import (ARRIVAL, SEVERANCE_S01E01, asgi_client, entry_of, episodes_with_streams,
                      jellyfin_subtitle_stream, request_within, run_scenario, subtitles_of,
                      titles_with_streams)
from test_convert import library_marks
from test_library import jellyfin_title_lookups, statuses


def backend_path(lib, server_path: str) -> str:
    """The media-folder path this fixture's path map answers this Jellyfin path with."""
    return server_path.replace("/data/media", str(lib.root))


def library_page(lib, lang="zh-TW") -> dict:
    """One library page's answer, with the job queue as it is now."""
    return lib.client.get(f"/library/jellyfin?lang={lang}").json()


def panel_of(body, name="Arrival") -> list:
    """One card's subtitle list, read out of a library page's answer."""
    return subtitles_of(entry_of(body, name))


def panel(lib, name="Arrival", lang="zh-TW") -> list:
    """One movie card's subtitle list, as the panel lists it: (filename, path, naming,
    naming status, languages)."""
    return panel_of(library_page(lib, lang), name)


def server_lists(lib, *server_paths, item_id="m1"):
    """Tell the Jellyfin fake it scanned these files next to this item's video.

    Only the path is given, because the backend reads no stream's Language (GLOSSARY: Listed
    sidecar): Jellyfin normalises language tags, so a stream's language says nothing."""
    titles_with_streams(lib.http, item_id, *(jellyfin_subtitle_stream(path) for path in server_paths))


def test_a_movie_panel_lists_the_sidecar_the_server_reported_beside_it(library):
    """Criterion 2: Jellyfin listed `Arrival.en.srt` next to the video, so the panel names that
    file and the full backend path behind it - the path an operator needs when a mount or a path
    map looks wrong. The Chinese track Jellyfin reported inside the video file is not a file on
    disk and is not listed: a badge counts no subtitle inside the video, and neither does the
    panel."""
    assert panel(library) == [
        ("Arrival.en.srt", backend_path(library, f"{ARRIVAL}.en.srt"), ".en.srt", "matched", ["en"]),
    ]


def test_the_panel_lists_sidecars_in_path_order_on_every_request(library):
    """Criterion 1: three cards on one page would read differently every load if the list came
    straight out of the set the backend keeps the streams in, whose order is a hash value and not
    a fact about the library. The panel's order is the backend's own - by path - and a reload that
    asks the server again answers the same list in the same order."""
    server_lists(library, f"{ARRIVAL}.zho.srt", f"{ARRIVAL}.cht.srt")

    first = panel(library)
    main._library_cache.clear()      # the next load really asks Jellyfin again
    second = panel(library)

    assert [name for name, *_ in first] == ["Arrival.cht.srt", "Arrival.en.srt", "Arrival.zho.srt"]
    assert second == first


def test_a_cht_sidecar_reads_as_traditional_chinese(library):
    """Criterion 3: `cht` is one of the spellings a Bazarr-filled library uses for Traditional
    Chinese, and the panel says which language a naming resolves to, in the Benchmark tab's words -
    the naming says one language, so it is `matched`, for `zh-TW` and no other."""
    server_lists(library, f"{ARRIVAL}.cht.srt")

    assert panel(library) == [
        ("Arrival.cht.srt", backend_path(library, f"{ARRIVAL}.cht.srt"), ".cht.srt", "matched",
         ["zh-TW"]),
        ("Arrival.en.srt", backend_path(library, f"{ARRIVAL}.en.srt"), ".en.srt", "matched", ["en"]),
    ]


def test_a_zho_sidecar_reads_as_chinese_without_saying_which_script(library):
    """Criterion 3: `zh`, `chi` and `zho` say "Chinese" and no more. The panel marks such a naming
    `ambiguous` and names both Chinese codes rather than picking one, in the same words the
    Benchmark tab uses for a `.zho.srt` side of a pair. A title whose Traditional subtitle is filed
    under this name is exactly the title a quiet guess would misdescribe."""
    server_lists(library, f"{ARRIVAL}.zho.srt")

    assert panel(library) == [
        ("Arrival.en.srt", backend_path(library, f"{ARRIVAL}.en.srt"), ".en.srt", "matched", ["en"]),
        ("Arrival.zho.srt", backend_path(library, f"{ARRIVAL}.zho.srt"), ".zho.srt", "ambiguous",
         ["zh-TW", "zh-CN"]),
    ]


def test_a_naming_no_alias_recognises_is_listed_and_marked(library):
    """Criterion 3: `tc` is a spelling this service has never seen - a hand-filled library holds
    plenty. It is still listed, with its naming shown so the operator can see what the file is
    called and rename it, and marked `unrecognised` with no languages rather than guessed at or
    quietly left off the panel, which would read as a title with no such file."""
    server_lists(library, f"{ARRIVAL}.tc.srt")

    assert panel(library) == [
        ("Arrival.en.srt", backend_path(library, f"{ARRIVAL}.en.srt"), ".en.srt", "matched", ["en"]),
        ("Arrival.tc.srt", backend_path(library, f"{ARRIVAL}.tc.srt"), ".tc.srt", "unrecognised", []),
    ]


def test_a_listed_sidecar_that_is_no_naming_of_the_video_is_listed_by_its_filename(library):
    """Criterion 4: Jellyfin listed an `.ass` beside the video and a subtitle in a `Subs/` folder,
    and both are files next to it whatever they are named after. Neither is a naming of this video,
    so each is listed by its filename with no naming, and reads as unrecognised rather than being
    dropped: the panel has to match what is on the folder, or an operator stops trusting it."""
    server_lists(library, f"{ARRIVAL}.cht.ass",
                 f"{os.path.dirname(ARRIVAL)}/Subs/Arrival.zh-TW.srt")

    assert panel(library) == [
        ("Arrival.cht.ass", backend_path(library, f"{ARRIVAL}.cht.ass"), None, "unrecognised", []),
        ("Arrival.en.srt", backend_path(library, f"{ARRIVAL}.en.srt"), ".en.srt", "matched", ["en"]),
        ("Arrival.zh-TW.srt", backend_path(library, f"{os.path.dirname(ARRIVAL)}/Subs/Arrival.zh-TW.srt"),
         None, "unrecognised", []),
    ]


def test_a_sidecar_named_after_the_video_with_no_language_in_its_name_is_listed_too(library):
    """The plainest naming a hand-filled library writes: `Arrival.srt`, the video's own name and no
    language at all. It is named after the video, and it holds no naming, so it reads as
    unrecognised with nothing to show for its naming - listed and marked, because a panel that
    left it out would say this title has no such file."""
    server_lists(library, f"{ARRIVAL}.srt")

    assert panel(library) == [
        ("Arrival.en.srt", backend_path(library, f"{ARRIVAL}.en.srt"), ".en.srt", "matched", ["en"]),
        ("Arrival.srt", backend_path(library, f"{ARRIVAL}.srt"), None, "unrecognised", []),
    ]


def test_the_list_answers_whatever_target_language_the_page_asks_for(library):
    """Criterion 5: a title's subtitles are a fact about the folder, not about the language picked
    in the toolbar. Asked for `ja`, the panel still lists the `.en.srt` a translate job would read
    and the `.cht.srt` a convert job would read, exactly as asked for `zh-TW` - and the badge that
    language decides still follows only that language's `<lang>.srt`, so `ja` and `zh-TW` stay
    missing while English reads done because its sidecar really is there.

    No job is queued here, and that is the whole of what this test can say: the one part of the
    list that is not a fact about the folder is the entry for the file a finished job wrote (#83),
    which belongs to that job's language and no other. tests/test_awaiting_scan.py answers that
    half, because it needs the job queue to hold the job."""
    server_lists(library, f"{ARRIVAL}.cht.srt")
    entries = panel(library)

    assert [panel(library, lang=lang) for lang in ("ja", "en")] == [entries, entries]
    assert [statuses(library, lang)["Arrival"][0] for lang in ("zh-TW", "ja", "en")] == [
        "missing", "missing", "done"]


def test_the_list_moves_no_badge_no_show_rollup_and_no_convertible_mark(library):
    """Criterion 6: Arrival carries an ambiguous `.zho.srt` and Severance S01E01 a `.cht.srt`, so
    every one of these titles has a panel full of subtitles and no `<lang>.srt`. The badges are
    what they were - Arrival missing, the show 0 of 2 - the show card still counts 1 convertible
    episode, and the movie card still names `zho`, which is the file the panel lists beside it."""
    server_lists(library, f"{ARRIVAL}.zho.srt")
    episodes_with_streams(library.http, "e1",
                          jellyfin_subtitle_stream(f"{SEVERANCE_S01E01}.cht.srt", lang="zho"))

    assert statuses(library) == {"Arrival": ("missing", None, None),
                                 "Elsewhere": ("unmapped", None, None),
                                 "Severance": ("missing", 0, 2)}
    assert library_marks(library) == {"Arrival": "zho", "Elsewhere": None, "Severance": 1}


def test_the_list_asks_the_media_server_nothing_and_opens_no_file_of_its_own(library):
    """Criterion 7: a reload answers the same panel after the two files it names were deleted from
    the media folder, so the list comes from the listing the page already holds and not from the
    folder; and it issues no call to Jellyfin at all - not one more lookup, not one more item -
    beyond the listing the page would have asked for anyway to answer its badges."""
    server_lists(library, f"{ARRIVAL}.zho.srt")
    panel(library)                                  # this load fills the library cache
    lookups = jellyfin_title_lookups(library)
    (library.movie / "Arrival.en.srt").unlink()
    calls = len(library.http.calls)

    assert [name for name, *_ in panel(library)] == ["Arrival.en.srt", "Arrival.zho.srt"]
    assert len(library.http.calls) == calls
    assert jellyfin_title_lookups(library) == lookups


def test_the_list_answers_while_the_media_folder_is_stalled(media_stall, library):
    """Criterion 7 from the other side: a stalled mount holds every file check and every file open
    under the media folder, and the library page still answers 200 carrying the same two entries.

    The stall is the whole difference: a panel that checked whether a file it names is really on
    the folder would answer 503 here, or wait for the mount, instead of naming it."""
    server_lists(library, f"{ARRIVAL}.zho.srt")
    entries = panel(library)
    media_stall.stall()

    async def scenario():
        async with asgi_client() as client:
            response = await request_within(client, "GET", "/library/jellyfin")
            assert response.status_code == 200, response.text
            assert panel_of(response.json()) == entries

    run_scenario(scenario())
