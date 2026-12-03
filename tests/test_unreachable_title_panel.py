"""What the backend answers for a title this app cannot reach, so its panel has something true to say.

Seam (#85): `GET /library/{server}` and `GET /library/{server}/shows/{show_id}` through the `library`
fixture's TestClient against the Jellyfin HTTP fake. The panel's own words are pinned in
tests/test_panel_copy.py, which builds them from exactly these answers; what this file pins is that the
answers are real - a title the media server lists with no file at all, a show whose every episode has
none, and an episode whose file no path-map rule reaches still reporting the subtitle track inside it.

The shared fixture is tests/conftest.py: the path map covers `/data/media` only, so everything Jellyfin
reports under `/data/JellyBridge` is out of reach, and an item it reports with no `Path` is a title with
no file.

Three things #85 asks for are already pinned elsewhere and are not repeated here: the unmapped card and
its server path (`test_a_path_outside_the_path_map_is_reported_as_unmapped`,
`test_an_unmapped_episode_names_its_server_path_on_the_show_page`, both in tests/test_library.py), the
tracks inside the video of a title no rule reaches
(`test_an_embedded_track_reaches_a_title_whose_video_path_no_path_map_rule_covers`, in
tests/test_embedded_tracks.py), and that neither kind of unreachable title can be queued
(`test_a_show_whose_files_are_all_unmapped_is_reported_as_unmapped`, in tests/test_library.py, and
tests/test_convert.py).
"""
import main
from conftest import episodes_with_streams, jellyfin_subtitle_stream, subtitles_of


def reread(lib) -> None:
    """Drop the cached library listing, so the next page really asks Jellyfin again."""
    main._library_cache.clear()


def card_page(lib, lang: str = "zh-TW") -> list:
    """Every library card, as the page answers it."""
    return lib.client.get(f"/library/jellyfin?lang={lang}").json()["titles"]


def card(lib, name: str, lang: str = "zh-TW") -> dict:
    """One library card, as the page answers it."""
    return [t for t in card_page(lib, lang) if t["name"] == name][0]


def episodes_page(lib, show_id: str, lang: str = "zh-TW") -> list:
    """A show page's episodes, flattened to (season, number, status, server path, entries)."""
    body = lib.client.get(f"/library/jellyfin/shows/{show_id}?lang={lang}").json()
    return [(s["season"], e["number"], e["status"], e.get("server_path"), subtitles_of(e))
            for s in body["seasons"] for e in s["episodes"]]


def test_a_title_the_media_server_lists_with_no_file_at_all_still_gets_a_card(library):
    """Criterion 4's evidence: Jellyfin lists this movie in its Movies library and names no Path for it
    - the item is there, the file is not. The card is still a card, and it says which kind of
    unreachable it is: `unavailable`, with no server path to name (there is no path to add to a rule)
    and nothing of either kind to list."""
    library.http.title_items = {"Items": [
        {"Id": "m4", "Name": "Not Downloaded", "Type": "Movie", "ProductionYear": 2024,
         "ParentId": "lib-movies"}]}
    reread(library)

    title = card(library, "Not Downloaded")
    assert (title["status"], title["subtitles"]) == ("unavailable", [])
    assert "server_path" not in title


def test_a_show_page_lists_every_episode_of_a_show_that_has_no_files(library):
    """Criterion 7's evidence, for a show with no file at all: Jellyfin still lists all three episodes,
    two of them with their files gone and one virtual. The page lists each one, each saying what it is
    - `unavailable`, no path to name, nothing of either kind to list - so the show panel has a row per
    episode to explain, and not an empty list. The show's own card says the same about the whole show,
    and names no path either."""
    library.http.episode_items = {"Items": [
        {"Id": "e1", "Name": "Good News", "Type": "Episode", "SeriesId": "s1",
         "ParentIndexNumber": 1, "IndexNumber": 1, "LocationType": "FileSystem", "ParentId": "lib-shows"},
        {"Id": "e2", "Name": "Half Loop", "Type": "Episode", "SeriesId": "s1",
         "ParentIndexNumber": 1, "IndexNumber": 2, "LocationType": "FileSystem", "ParentId": "lib-shows"},
        {"Id": "e3", "Name": "Unaired", "Type": "Episode", "SeriesId": "s1",
         "ParentIndexNumber": 2, "IndexNumber": 1, "LocationType": "Virtual", "ParentId": "lib-shows"}]}
    reread(library)

    assert [(season, number, status, path, entries)
            for season, number, status, path, entries in episodes_page(library, "s1")] == [
        (1, 1, "unavailable", None, []), (1, 2, "unavailable", None, []), (2, 1, "unavailable", None, []),
    ]
    assert (card(library, "Severance")["status"], "server_path" in card(library, "Severance")) == (
        "unavailable", False)


def test_an_episode_no_path_map_rule_reaches_still_lists_the_track_inside_its_video(library):
    """Criterion 3's evidence on a show page: Jellyfin probed The Expanse's only episode - the one no
    rule reaches - and reported one Subtitle stream inside it, tagged `eng`. No rule reaches the file,
    and that unreports nothing: the page names the path this app cannot reach and lists the track
    beside it, so that episode's panel has something to show instead of having to claim the episode
    holds nothing."""
    episodes_with_streams(library.http, "e4", jellyfin_subtitle_stream(
        None, lang="eng", external=False, codec="subrip", index=2))

    season, number, status, path, entries = episodes_page(library, "s2")[0]
    assert (season, number, status) == (1, 1, "unmapped")
    assert path == "/data/JellyBridge/Discover/The Expanse (2015)/S01E01.mkv"
    assert entries == [("embedded", "Stream #2 (subrip)", None, "eng", "matched", ["en"])]
