"""What each episode's panel holds on a show page.

Seam (#84): `GET /library/{server}/shows/{show_id}` through the `library` fixture's TestClient
against the Jellyfin HTTP fake, read through `episode_subtitles_of`, plus `GET /library/{server}`
for the rollup fields the panel's "N of M episodes" line is built from. A test names the entries a
viewer of the page sees and the marks they carry, never a function's return value or a call count.

An episode's entries are the same shape a movie's take (#80): the same kind, name, path, naming,
status and languages, read the same way off the same listing - sidecars and the embedded track
(GLOSSARY) the fake reports inside each episode's video alike. The show page already asks Jellyfin
for its episodes' media streams to answer their badges, so these entries cost no call of their own
and open no file in the media folder (GLOSSARY).

What the page draws from them - each row's episode subtitle mark (GLOSSARY), and the rows an
expanded episode shows - has no automated seam in this repo and is covered by QA, as #84's Seams
say.
"""
import os

from conftest import (SEVERANCE_EMBEDDED_TRACK, SEVERANCE_S01E01, SEVERANCE_S01E02, SEVERANCE_SEASONS,
                      asgi_client, a_request_stuck_on_the_media_folder, backend_path,
                      episode_subtitles_of, episodes_with_streams, jellyfin_subtitle_stream,
                      jellyfin_lists_a_sidecar_for_the_movie_and_one_episode, release_and_finish,
                      request_within, run_scenario)
from test_convert import library_marks
from test_library import show_page, statuses

# Severance on a page that asks for a language no sidecar beside it names: both episodes with a
# file answer `missing`, and the season 2 special has no file at all. `SEVERANCE_SEASONS` is the
# same page with a zh-TW sidecar listed next to S01E01, which is what the shared fixtures do not do.
SEVERANCE_WITHOUT_A_TARGET_SIDECAR = [(1, [(1, "missing"), (2, "missing")]), (2, [(1, "unavailable")])]


def show_body(lib, show_id="s1", lang="zh-TW") -> dict:
    return lib.client.get(f"/library/jellyfin/shows/{show_id}?lang={lang}").json()


def panels_of(lib, show_id="s1", lang="zh-TW") -> list:
    """One show page's episodes and the subtitle entries each carries:
    (season, episode number, that episode's entries)."""
    return episode_subtitles_of(show_body(lib, show_id, lang))


def server_lists(lib, *server_paths, item_id="e1"):
    """Tell the Jellyfin fake it scanned these files next to this episode's video.

    Only the path is given, because the backend reads no stream's Language (GLOSSARY: Listed
    sidecar): Jellyfin normalises language tags, so a stream's language says nothing."""
    episodes_with_streams(lib.http, item_id, *(jellyfin_subtitle_stream(path) for path in server_paths))


def test_a_show_page_carries_each_episode_subtitle_entries(library):
    """Criterion 1: the show page already lists each episode's media streams to answer its badge,
    so the same answer can name each episode's subtitle entries. Severance S01E01 and S01E02 each
    carry the `.en.srt` Jellyfin listed beside them and the track it reported inside their video,
    and the season 2 special has no file at all, so it carries no entries."""
    assert panels_of(library) == [
        (1, 1, [("sidecar", "S01E01.en.srt", backend_path(library, f"{SEVERANCE_S01E01}.en.srt"),
                 ".en.srt", "matched", ["en"]),
                SEVERANCE_EMBEDDED_TRACK]),
        (1, 2, [("sidecar", "S01E02.en.srt", backend_path(library, f"{SEVERANCE_S01E02}.en.srt"),
                 ".en.srt", "matched", ["en"]),
                SEVERANCE_EMBEDDED_TRACK]),
        (2, 1, []),
    ]


def test_an_episode_naming_reads_in_the_benchmark_tab_words(library):
    """Criterion 3: an episode row expands to the same readings a movie's panel shows. `cht` is
    Traditional Chinese and says so - `matched`, for `zh-TW` alone. `zho` says Chinese and no more,
    so it is `ambiguous` and names both Chinese codes rather than picking one, which is the reading
    a `.zho.srt` already carries on the Benchmark tab and in a convert job's source choice."""
    server_lists(library, f"{SEVERANCE_S01E01}.cht.srt", f"{SEVERANCE_S01E01}.zho.srt")

    assert panels_of(library)[0] == (1, 1, [
        ("sidecar", "S01E01.cht.srt", backend_path(library, f"{SEVERANCE_S01E01}.cht.srt"), ".cht.srt",
         "matched", ["zh-TW"]),
        ("sidecar", "S01E01.en.srt", backend_path(library, f"{SEVERANCE_S01E01}.en.srt"), ".en.srt",
         "matched", ["en"]),
        ("sidecar", "S01E01.zho.srt", backend_path(library, f"{SEVERANCE_S01E01}.zho.srt"), ".zho.srt",
         "ambiguous", ["zh-TW", "zh-CN"]),
        SEVERANCE_EMBEDDED_TRACK,
    ])


def test_an_episode_naming_no_alias_recognises_is_listed_and_marked(library):
    """Criterion 3: `tc` is a spelling this service has never seen, and a hand-filled library holds
    plenty. The episode's expanded list still names the file and marks it `unrecognised` with no
    languages, exactly as a movie's panel does - a row that left it out would say this episode has
    no such file."""
    server_lists(library, f"{SEVERANCE_S01E01}.tc.srt")

    assert panels_of(library)[0] == (1, 1, [
        ("sidecar", "S01E01.en.srt", backend_path(library, f"{SEVERANCE_S01E01}.en.srt"), ".en.srt",
         "matched", ["en"]),
        ("sidecar", "S01E01.tc.srt", backend_path(library, f"{SEVERANCE_S01E01}.tc.srt"), ".tc.srt",
         "unrecognised", []),
        SEVERANCE_EMBEDDED_TRACK,
    ])


def test_an_episode_sidecar_that_is_no_naming_of_its_video_is_listed_by_its_filename(library):
    """Criterion 3: Jellyfin listed an `.ass` beside the episode and a subtitle in a `Subs/` folder.
    Neither is a naming of that episode's video, so each is listed by its filename with no naming,
    as a movie's panel lists the same two files. An episode's list has to match its folder too, or
    an operator stops trusting it."""
    server_lists(library, f"{SEVERANCE_S01E01}.cht.ass",
                 f"{os.path.dirname(SEVERANCE_S01E01)}/Subs/S01E01.zh-TW.srt")

    assert panels_of(library)[0] == (1, 1, [
        ("sidecar", "S01E01.cht.ass", backend_path(library, f"{SEVERANCE_S01E01}.cht.ass"), None,
         "unrecognised", []),
        ("sidecar", "S01E01.en.srt", backend_path(library, f"{SEVERANCE_S01E01}.en.srt"), ".en.srt",
         "matched", ["en"]),
        ("sidecar", "S01E01.zh-TW.srt",
         backend_path(library, f"{os.path.dirname(SEVERANCE_S01E01)}/Subs/S01E01.zh-TW.srt"),
         None, "unrecognised", []),
        SEVERANCE_EMBEDDED_TRACK,
    ])


def test_the_episode_entries_come_in_the_same_order_on_every_request(library):
    """Criterion 1: the backend keeps a listing's sidecars in a set, whose order is a hash value and
    not a fact about the library, so an unsorted list reads differently in every process. The
    episode rows of a sixty-episode show would reshuffle between two loads of the same page. The
    order is the backend's own - by path - and it is the same on the next load."""
    server_lists(library, f"{SEVERANCE_S01E01}.zho.srt", f"{SEVERANCE_S01E01}.cht.srt",
                 f"{SEVERANCE_S01E01}.tc.srt")

    first = panels_of(library)
    second = panels_of(library)

    assert [name for _, name, *_ in first[0][2]] == [
        "S01E01.cht.srt", "S01E01.en.srt", "S01E01.tc.srt", "S01E01.zho.srt", "Stream #2 (subrip)"]
    assert second == first


def test_the_episode_entries_answer_whatever_target_language_the_page_asks_for(library):
    """Criterion 4 beside criterion 3: an episode's subtitles are a fact about the folder, not about
    the language picked in the toolbar. Asked for `ja`, the row still lists the `.en.srt` a translate
    job would read and the `.cht.srt` a convert job would read, exactly as asked for `zh-TW`.

    The badge that language decides is unchanged, and follows only that language's `<lang>.srt`:
    `zh-TW` and `ja` read missing with a Traditional and an ambiguous Chinese file beside them,
    because the sidecar this service writes is still not there, and `en` reads done because Jellyfin
    really did list its sidecar."""
    server_lists(library, f"{SEVERANCE_S01E01}.cht.srt", f"{SEVERANCE_S01E01}.zho.srt")
    entries = panels_of(library)

    assert [panels_of(library, lang=lang) for lang in ("ja", "en")] == [entries, entries]
    assert [show_page(library, lang=lang) for lang in ("zh-TW", "ja", "en")] == [
        SEVERANCE_WITHOUT_A_TARGET_SIDECAR, SEVERANCE_WITHOUT_A_TARGET_SIDECAR,
        [(1, [(1, "done"), (2, "done")]), (2, [(1, "unavailable")])],
    ]


def test_the_episode_entries_move_no_episode_badge_and_no_show_rollup(library):
    """Criterion 4: S01E01 has the sidecar the shared show-page fixture lists for it, and this test
    gives it a `.zho.srt` on top, so its row carries a panel full of subtitles and its badge stays
    `done` from the one file this service writes.

    The library page's show rollup is what the panel's "N of M episodes" line is built from, so
    those fields are pinned here rather than changed: still 1 done of 2 available, still `partial`,
    still 1 convertible episode. The episode badges are the ones every show-page test compares
    against."""
    jellyfin_lists_a_sidecar_for_the_movie_and_one_episode(library.http)
    server_lists(library, f"{SEVERANCE_S01E01}.zho.srt")

    assert show_page(library) == SEVERANCE_SEASONS
    assert statuses(library)["Severance"] == ("partial", 1, 2)
    assert library_marks(library)["Severance"] == 1


def jellyfin_calls(lib) -> list:
    """Every media-server request this Jellyfin fake has answered so far, in order."""
    return [(c["method"], c["path"]) for c in lib.http.calls]


def test_the_entries_come_from_the_one_listing_a_show_page_already_asks_for(library):
    """Criterion 6: one load of a show page asks Jellyfin exactly one thing - its episodes, with the
    media streams its badges are answered from. Each episode's entries are built out of that same
    answer, so the page asks for nothing besides it: no second listing, no per-episode lookup.

    The entries survive the file they name being deleted from the media folder while Jellyfin still
    lists it, which is the proof they come from the listing and not from the folder."""
    server_lists(library, f"{SEVERANCE_S01E01}.zho.srt")
    entries = panels_of(library)
    asked = jellyfin_calls(library)
    (library.show / "S01E01.en.srt").unlink()      # gone from disk; Jellyfin still lists it

    again = panels_of(library)                      # the page loaded a second time
    assert asked == [("GET", "/Shows/s1/Episodes")]
    assert jellyfin_calls(library)[len(asked):] == asked
    assert again == entries


def test_the_entries_answer_while_the_media_folder_is_stalled(media_stall, library):
    """Criterion 6 from the other side: a stalled mount holds every file check and every file open
    under the media folder, and the show page still answers 200 carrying each episode's entries. A
    page that checked a file it names, or opened one, would answer 503 here instead.

    The legacy sync stuck on the folder is the control: the folder really is stalled while the page
    answers, as the show-page stall tests establish."""
    server_lists(library, f"{SEVERANCE_S01E01}.zho.srt")
    entries = panels_of(library)
    media_stall.stall()

    async def scenario():
        async with asgi_client() as client:
            waiting = await a_request_stuck_on_the_media_folder(client, media_stall, library.root)

            response = await request_within(client, "GET", "/library/jellyfin/shows/s1")
            assert response.status_code == 200, response.text
            assert episode_subtitles_of(response.json()) == entries

            assert not waiting.done(), "the sync answered while the media folder was stalled"
            await release_and_finish(media_stall, waiting)

    run_scenario(scenario())
