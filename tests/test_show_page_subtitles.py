"""What each episode's panel holds on a show page.

Seam (#84): `GET /library/{server}/shows/{show_id}` through the `library` fixture's TestClient
against the Jellyfin HTTP fake, read through `episode_subtitles_of`, plus `GET /library/{server}`
for the rollup fields the panel's "N of M episodes" line is built from. A test names the entries a
viewer of the page sees and the marks they carry, never a function's return value or a call count.

An episode's entries are the same shape a movie's take (#80): the same filename, path, naming,
status and languages, read the same way off the same listing. The show page already asks Jellyfin
for its episodes' media streams to answer their badges, so these entries cost no call of their own
and open no file in the media folder (GLOSSARY).

What the page draws from them - the compact mark on each episode row, and the rows an expanded
episode shows - has no automated seam in this repo and is covered by QA, as #84's Seams say.
"""
from conftest import (SEVERANCE_S01E01, SEVERANCE_S01E02, episode_subtitles_of,
                      episodes_with_streams, jellyfin_subtitle_stream, subtitles_of)
from test_library import show_page


def backend_path(lib, server_path: str) -> str:
    """The media-folder path this fixture's path map answers this Jellyfin path with."""
    return server_path.replace("/data/media", str(lib.root))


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
    so the same answer can name each episode's subtitle files. Severance S01E01 and S01E02 each
    carry the `.en.srt` Jellyfin listed beside them, and the season 2 special has no file at all,
    so it carries no entries."""
    assert panels_of(library) == [
        (1, 1, [("S01E01.en.srt", backend_path(library, f"{SEVERANCE_S01E01}.en.srt"),
                 ".en.srt", "matched", ["en"])]),
        (1, 2, [("S01E02.en.srt", backend_path(library, f"{SEVERANCE_S01E02}.en.srt"),
                 ".en.srt", "matched", ["en"])]),
        (2, 1, []),
    ]
