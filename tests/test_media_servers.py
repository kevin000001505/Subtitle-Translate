import pytest

from conftest import (FakeHttp, FakeJellyfinHttp, JELLYFIN_EPISODES, JELLYFIN_ITEMS, JELLYFIN_LIBRARIES,
                      SEVERANCE_EPISODES, SEVERANCE_S01E01, episodes_with_streams, jellyfin_routes,
                      jellyfin_audio_stream, jellyfin_subtitle_stream, jellyfin_video_stream)
from media_servers import EmbeddedTrack, Jellyfin, MediaServerError, PathMap, configured_servers


def test_a_server_path_maps_to_the_backend_media_folder():
    assert PathMap("/data/media:/media").to_local("/data/media/Movies/X.mkv") == "/media/Movies/X.mkv"


def test_the_longest_matching_rule_wins():
    paths = PathMap("/data:/other,/data/media:/media")
    assert paths.to_local("/data/media/TV/a.mkv") == "/media/TV/a.mkv"


def test_a_path_no_rule_covers_maps_to_nothing():
    paths = PathMap("/data/media:/media")
    assert paths.to_local("/data/JellyBridge/a.mkv") is None
    assert paths.to_local("/data/mediaextra/a.mkv") is None


def test_a_malformed_path_map_is_refused():
    with pytest.raises(ValueError):
        PathMap("/data/media")


def jellyfin(http=None):
    return Jellyfin("http://jf:8096", "key", PathMap("/data/media:/media"), http or FakeJellyfinHttp(jellyfin_routes()))


def test_jellyfin_lists_movies_and_shows_with_backend_paths():
    titles = jellyfin().titles()

    assert [(t.id, t.kind, t.name, t.year, t.path) for t in titles] == [
        ("m1", "movie", "Arrival", 2016, "/media/Movies/Arrival (2016)/Arrival.mkv"),
        ("m2", "movie", "Elsewhere", 2020, None),
        ("s1", "show", "Severance", 2022, None),
    ]


def titles_listed_as(*items) -> list:
    """The Jellyfin client reading a title listing that answers with these items."""
    http = FakeJellyfinHttp(jellyfin_routes())
    http.title_items = {"Items": list(items)}
    return jellyfin(http).titles()


def test_jellyfin_keeps_only_external_subtitle_streams_as_sidecar_files():
    """Jellyfin answers one list holding the video's own tracks and the files next
    to it. Only a subtitle file next to the video can hold this backend's
    translation, so the client keeps the external subtitle streams as the item's
    listed sidecars and keeps the rest only as **embedded tracks** (GLOSSARY), which
    no badge counts.

    Real Jellyfin names no path for a track inside a video. The paths on the
    non-external streams here are deliberate: they keep the external flag and the
    stream type as the thing under test, instead of an empty path."""
    arrival = {**JELLYFIN_ITEMS["Items"][0], "MediaStreams": [
        jellyfin_video_stream("/data/media/Movies/Arrival (2016)/Arrival.mkv"),
        {**jellyfin_audio_stream(), "Path": "/data/media/Movies/Arrival (2016)/Arrival.mkv"},
        jellyfin_subtitle_stream("/data/media/Movies/Arrival (2016)/Arrival.zh-TW.srt",
                                 lang="zho", external=False, codec="subrip"),
        jellyfin_subtitle_stream("/data/media/Movies/Arrival (2016)/Arrival.zh-TW.srt", lang="zho"),
    ]}

    assert titles_listed_as(arrival)[0].subtitle_paths == {"/media/Movies/Arrival (2016)/Arrival.zh-TW.srt"}


def test_jellyfin_drops_a_sidecar_path_no_path_map_rule_covers():
    """A file Jellyfin can see and this backend cannot: the path map maps it to
    nothing, so it is no sidecar the badge may count."""
    arrival = {**JELLYFIN_ITEMS["Items"][0], "MediaStreams": [
        jellyfin_subtitle_stream("/data/media/Movies/Arrival (2016)/Arrival.zh-TW.srt"),
        jellyfin_subtitle_stream("/data/JellyBridge/Arrival (2016)/Arrival.zh-TW.srt"),
    ]}

    assert titles_listed_as(arrival)[0].subtitle_paths == {"/media/Movies/Arrival (2016)/Arrival.zh-TW.srt"}


def test_jellyfin_keeps_the_tracks_inside_a_video_apart_from_the_files_beside_it():
    """Criterion 1: Jellyfin answers both kinds of subtitle in one list, and the client has to keep
    them apart rather than let one read as the other. The external flag decides: the external subtitle
    stays the item's only listed sidecar - the only thing a badge may count, and the only path a path
    map is ever asked about, including the one no rule reaches, which is dropped and never kept as a
    track instead - while the subtitle streams inside the video are kept as embedded tracks named by
    the index and codec Jellyfin probed them at, with the language tag and the free-text Title it
    reported and no path at all. The video and audio tracks in the same list are no subtitles."""
    arrival = {**JELLYFIN_ITEMS["Items"][0], "MediaStreams": [
        jellyfin_video_stream("/data/media/Movies/Arrival (2016)/Arrival.mkv", index=0),
        jellyfin_audio_stream(index=1),
        jellyfin_subtitle_stream(None, lang="chi", external=False, codec="hdmv_pgs_subtitle",
                                 title="Traditional", index=2),
        jellyfin_subtitle_stream("/data/media/Movies/Arrival (2016)/Arrival.en.srt", index=3),
        jellyfin_subtitle_stream("/data/JellyBridge/Arrival (2016)/Arrival.zh-TW.srt", lang="zho",
                                 index=4),
        {**jellyfin_subtitle_stream(None, lang="eng", external=True, codec="subrip", index=5),
         "Path": None},
    ]}

    title = titles_listed_as(arrival)[0]
    assert title.subtitle_paths == {"/media/Movies/Arrival (2016)/Arrival.en.srt"}
    assert title.embedded_tracks == (
        EmbeddedTrack(index=2, codec="hdmv_pgs_subtitle", language="chi", title="Traditional",
                      image_based=True),
    )


def test_jellyfin_lists_no_sidecars_for_a_show_or_an_item_with_no_streams():
    """A show has no video of its own, and Jellyfin can list an item with no
    streams at all: both carry an empty set and an empty track list, never None.

    The movie's own listing is here for the contrast: Jellyfin reports its `.en.srt` as a file and its
    `chi` track as being inside the video, and the client keeps the two in different places."""
    titles = titles_listed_as(*JELLYFIN_ITEMS["Items"])

    assert {t.id: t.subtitle_paths for t in titles} == {
        "m1": {"/media/Movies/Arrival (2016)/Arrival.en.srt"},   # the source sidecar Jellyfin scanned
        "m2": frozenset(),                                        # Elsewhere: Jellyfin lists no streams
        "s1": frozenset(),                                        # a show carries none
    }
    assert {t.id: t.embedded_tracks for t in titles} == {
        "m1": (EmbeddedTrack(index=2, codec="subrip", language="chi", title=None, image_based=False),),
        "m2": (),
        "s1": (),
    }


def test_the_one_show_listing_carries_the_sidecars_its_episodes_badges_need():
    """A show page answers every episode's badge out of this listing, so the client
    asks for the media streams the two library listings ask for.

    Jellyfin answers a request that did not name MediaStreams with items carrying no
    streams at all: this test would then see no sidecar for any episode, and every
    episode on the page would look untranslated."""
    http = FakeJellyfinHttp(jellyfin_routes())
    episodes_with_streams(http, "e1", jellyfin_subtitle_stream(f"{SEVERANCE_S01E01}.zh-TW.srt", lang="zho"))

    paths = {e.id: e.subtitle_paths
             for e in Jellyfin("http://jf:8096", "key", PathMap("/data/media:/media"), http).episodes("s1")}

    assert paths["e1"] == {"/media/TV/Severance/S01E01.en.srt", "/media/TV/Severance/S01E01.zh-TW.srt"}
    assert paths["e2"] == {"/media/TV/Severance/S01E02.en.srt"}
    assert paths["e3"] == frozenset()


def test_jellyfin_lists_only_titles_from_movies_and_tvshows_libraries():
    """Discover (the JellyBridge placeholder library) and Collections are not
    Movies or Shows libraries, so their items are not in the library."""
    titles = jellyfin().titles()

    assert [(t.id, t.kind, t.name) for t in titles] == [
        ("m1", "movie", "Arrival"),
        ("m2", "movie", "Elsewhere"),
        ("s1", "show", "Severance"),
    ]


def test_jellyfin_leaves_out_library_items_that_are_not_movies_or_shows():
    """The shared fixture puts a movie box set in the Movies library and a show
    box set in the Shows library, the way Jellyfin does when its grouping
    settings are on. An item becomes a title only when its own Type matches the
    kind being read."""
    box_sets_in_a_title_library = [(item["Id"], item["ParentId"])
                                   for item in JELLYFIN_ITEMS["Items"]
                                   if item["Type"] == "BoxSet" and item["ParentId"] in ("lib-movies", "lib-shows")]

    assert box_sets_in_a_title_library == [("bx1", "lib-movies"), ("bx2", "lib-shows")]
    assert [t.id for t in jellyfin().titles()] == ["m1", "m2", "s1"]


def test_jellyfin_sends_its_api_key_in_the_authorization_header():
    http = FakeJellyfinHttp(jellyfin_routes())
    jellyfin(http).titles()
    headers = http.calls[0]["headers"]
    assert headers["Authorization"] == 'MediaBrowser Token="key"'
    assert "X-Emby-Token" not in headers


def test_jellyfin_episodes_are_ordered_and_missing_files_have_no_path():
    episodes = jellyfin().episodes("s1")

    assert [(e.id, e.season, e.number, e.path) for e in episodes] == [
        ("e1", 1, 1, "/media/TV/Severance/S01E01.mkv"),
        ("e2", 1, 2, "/media/TV/Severance/S01E02.mkv"),
        ("e3", 2, 1, None),
    ]


def test_jellyfin_groups_all_episodes_by_show():
    assert [e.id for e in jellyfin().episodes_by_show()["s1"]] == ["e1", "e2", "e3"]


def test_jellyfin_episode_lookup_uses_only_tvshows_libraries():
    by_show = jellyfin().episodes_by_show()

    assert {show: [e.id for e in episodes] for show, episodes in by_show.items()} == {
        "s1": ["e1", "e2", "e3"],
    }


def test_jellyfin_episode_lookups_keep_only_episodes():
    """Only Episode items become episodes.

    A show's library can hold other items with a real file - the fixture reports
    a behind-the-scenes special as a Movie - and a phantom episode would add a
    row to the show page and a job to a show queue.
    """
    assert [item["Id"] for item in SEVERANCE_EPISODES if item.get("Type")] == ["sp1"]

    assert [e.id for e in jellyfin().episodes("s1")] == ["e1", "e2", "e3"]
    assert [e.id for e in jellyfin().episodes_by_show()["s1"]] == ["e1", "e2", "e3"]


def test_jellyfin_lists_an_episode_that_reports_no_type():
    """Real Jellyfin reports Type for every /Items result. A lookup that asks for
    no type leaves the field out, and an absent Type never drops an item: the
    episode fixtures report no Type and are still listed."""
    episodes_without_a_type = [item["Id"] for item in SEVERANCE_EPISODES if "Type" not in item]

    assert episodes_without_a_type == ["e2", "e1", "e3"]
    assert [e.id for e in jellyfin().episodes("s1")] == ["e1", "e2", "e3"]


def test_a_jellyfin_server_without_movies_or_shows_libraries_lists_an_empty_library():
    other_libraries = [folder for folder in JELLYFIN_LIBRARIES
                       if folder.get("CollectionType") not in ("movies", "tvshows")]
    server = jellyfin(FakeJellyfinHttp(jellyfin_routes(libraries=other_libraries)))

    assert server.titles() == []
    assert server.episodes_by_show() == {}


def test_jellyfin_orders_titles_by_name_whatever_order_the_libraries_come_in():
    shows_first = list(reversed(JELLYFIN_LIBRARIES))
    titles = jellyfin(FakeJellyfinHttp(jellyfin_routes(libraries=shows_first))).titles()

    assert [t.name for t in titles] == ["Arrival", "Elsewhere", "Severance"]


def test_jellyfin_fetches_the_library_list_once_per_lookup():
    """Once per titles() and once per episodes_by_show(), never once per
    library or per item."""
    http = FakeJellyfinHttp(jellyfin_routes())
    server = jellyfin(http)

    def library_list_calls():
        return [c for c in http.calls if c["path"] == "/Library/VirtualFolders"]

    server.titles()
    assert len(library_list_calls()) == 1
    server.episodes_by_show()
    assert len(library_list_calls()) == 2


def _library_sharing_a_folder(kind: str) -> dict:
    """A second library of this kind whose folder sits inside the first one's.
    Jellyfin then answers both libraries' queries with the same items."""
    library_type, label, folder = (("movies", "Kids Movies", "/data/media/Movies/Kids") if kind == "movie"
                                   else ("tvshows", "Kids Shows", "/data/media/TV/Kids"))
    return {"Name": label, "CollectionType": library_type,
            "ItemId": f"lib-kids-{kind}", "Locations": [folder]}


def test_jellyfin_lists_a_title_two_movies_libraries_share_only_once():
    """Listing the shared file twice would double its badge and the count in
    the path-map warning."""
    kids = _library_sharing_a_folder("movie")
    shared = [dict(item, ParentId=kids["ItemId"]) for item in JELLYFIN_ITEMS["Items"] if item["Id"] == "m1"]
    http = FakeJellyfinHttp(jellyfin_routes(libraries=JELLYFIN_LIBRARIES + [kids]))
    http.title_items = {"Items": JELLYFIN_ITEMS["Items"] + shared}

    titles = jellyfin(http).titles()

    assert [t.id for t in titles] == ["m1", "m2", "s1"]


def test_jellyfin_counts_an_episode_two_shows_libraries_share_only_once():
    kids = _library_sharing_a_folder("show")
    shared = [dict(e, ParentId=kids["ItemId"]) for e in SEVERANCE_EPISODES]
    http = FakeJellyfinHttp(jellyfin_routes(libraries=JELLYFIN_LIBRARIES + [kids]))
    http.episode_items = {"Items": JELLYFIN_EPISODES["Items"] + shared}

    by_show = jellyfin(http).episodes_by_show()

    assert {show: [e.id for e in episodes] for show, episodes in by_show.items()} == {
        "s1": ["e1", "e2", "e3"],
    }


def test_jellyfin_poster_and_refresh():
    http = FakeJellyfinHttp(jellyfin_routes())
    server = jellyfin(http)

    assert server.poster("m1") == (b"poster-bytes", "image/png")
    server.refresh("m1")
    assert http.calls[-1]["method"] == "POST" and http.calls[-1]["path"] == "/Items/m1/Refresh"


def test_a_jellyfin_error_is_reported():
    with pytest.raises(MediaServerError):
        Jellyfin("http://jf", "bad", PathMap(""), FakeHttp({})).titles()


def test_only_a_jellyfin_url_configures_a_server():
    """PLEX_URL configures nothing: Jellyfin is the only media server."""
    assert list(configured_servers({})) == []
    assert list(configured_servers({"PLEX_URL": "http://p", "PLEX_TOKEN": "tok"})) == []
    assert list(configured_servers({"JELLYFIN_URL": "http://j"})) == ["jellyfin"]


def test_the_environment_read_ignores_a_stale_plex_url(monkeypatch):
    """An operator whose .env still sets PLEX_URL: the server list built from the
    process environment holds no server, so the backend starts and ignores it."""
    monkeypatch.setenv("PLEX_URL", "http://plex:32400")
    monkeypatch.setenv("PLEX_TOKEN", "tok")
    monkeypatch.delenv("JELLYFIN_URL", raising=False)

    assert configured_servers() == {}


def test_posters_give_up_quickly_on_a_hung_server():
    http = FakeJellyfinHttp(jellyfin_routes())
    jellyfin(http).poster("m1")
    assert http.calls[-1]["timeout"] <= 5
