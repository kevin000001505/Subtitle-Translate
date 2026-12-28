"""The Jellyfin library behind the backend's library interface.

Jellyfin reports file paths as its own container sees them
(e.g. /data/media/Movies/X.mkv); PathMap turns them into paths this backend
can open (/media/Movies/X.mkv). A path no rule covers maps to None, and the
item is shown as unavailable instead of being translated in the wrong place.

Jellyfin also reports the subtitle files it has scanned next to an item, in that
item's media streams. The client keeps them as the item's **listed sidecars**
(GLOSSARY), so a page can answer its badges from the listing alone.

The same listing carries the subtitle tracks inside the item's video. The client
keeps those as the item's **embedded tracks** (GLOSSARY), which no badge counts:
it keeps them for one reader, that title's subtitle entries (GLOSSARY)
(`subtitles`), and never for a badge, a convertible mark, a convert job's source
or a benchmark pair.
"""
import os
from dataclasses import dataclass, field

import requests

TIMEOUT = 15
POSTER_TIMEOUT = 3   # a hung server must not hold browser connections for long


class PathMap:
    """Comma-separated server_path:backend_path pairs, longest prefix wins."""

    def __init__(self, spec: str = ""):
        self.rules = []
        for pair in (spec or "").split(","):
            pair = pair.strip()
            if not pair:
                continue
            server, sep, local = pair.partition(":")
            if not sep or not server.strip() or not local.strip():
                raise ValueError(f"Path map entry {pair!r} must be server_path:backend_path")
            self.rules.append((server.strip().rstrip("/"), local.strip().rstrip("/")))
        self.rules.sort(key=lambda rule: len(rule[0]), reverse=True)

    def to_local(self, server_path: str | None) -> str | None:
        if not server_path:
            return None
        normalised = server_path.replace("\\", "/")
        for server, local in self.rules:
            if normalised == server or normalised.startswith(server + "/"):
                return local + normalised[len(server):]
        return None


@dataclass(frozen=True)
class EmbeddedTrack:
    """One subtitle track inside an item's video, as the media server described it.

    Jellyfin reports these in the same list it reports the files next to the video, and brings no
    path with them: there is no file here this backend can open, write or overwrite, which is why
    no badge counts one. index and codec are the only two things that say which track it is, so
    they are what a title's subtitle entries (GLOSSARY) name it by. language is the tag Jellyfin reported -
    normalised by Jellyfin itself, so `zh-TW` can come back as `chi` or `zho` - and that list is the
    only reader it ever has. title is the stream's own free text ("Traditional", "SDH"), which names
    no language. image_based is Jellyfin's own reading of whether the track is a picture rather than
    text: a picture is a subtitle this service cannot read yet.
    """
    index: int | None
    codec: str | None
    language: str | None
    title: str | None
    image_based: bool


@dataclass
class Episode:
    id: str
    season: int
    number: int
    name: str
    path: str | None          # backend path, None when missing or not mapped
    server_path: str | None = None
    subtitle_paths: frozenset[str] = frozenset()   # listed sidecars (GLOSSARY): backend paths
    embedded_tracks: tuple[EmbeddedTrack, ...] = ()   # tracks inside the video: no path to open

    @property
    def unmapped(self) -> bool:
        """The server has a file, but no path-map rule reaches it."""
        return bool(self.server_path) and not self.path


@dataclass
class Title:
    id: str
    kind: str                 # "movie" or "show"
    name: str
    year: int | None
    path: str | None = None   # movies only: backend path of the video
    server_path: str | None = None
    subtitle_paths: frozenset[str] = frozenset()   # listed sidecars (GLOSSARY): backend paths
    embedded_tracks: tuple[EmbeddedTrack, ...] = ()   # tracks inside the video: no path to open
    provider_ids: dict[str, str] = field(default_factory=dict)   # "tmdb", "tvdb", "imdb" -> id

    @property
    def unmapped(self) -> bool:
        return bool(self.server_path) and not self.path


class MediaServerError(Exception):
    pass


def _by_episode(episodes):
    return sorted(episodes, key=lambda e: (e.season, e.number))


# Jellyfin library types whose items can be translated, mapped to the title
# kind each one holds. _libraries_by_kind says why every other type is skipped.
JELLYFIN_LIBRARY_TYPES = {"movies": "movie", "tvshows": "show"}

# The item type each title kind holds. Jellyfin answers a library with items of
# other types as well: with "group movies into collections" on, the Movies
# library also returns BoxSet items, even though the request asks for
# IncludeItemTypes=Movie. The item's own Type decides what becomes a title.
JELLYFIN_TITLE_TYPES = {"movie": "Movie", "show": "Series"}

# Episode lookups follow the same rule: only an Episode is an episode.
JELLYFIN_EPISODE_TYPE = "Episode"

# MediaStream.Type, as Jellyfin reports it. Only an external stream of this type
# is a file next to the video; the video's own tracks are in the same list.
JELLYFIN_SUBTITLE_STREAM_TYPE = "Subtitle"

# The codecs Jellyfin reports for a subtitle track that is a picture rather than text: PGS in both of
# the spellings ffmpeg names it by, and VobSub / DVD subtitle. Jellyfin classifies these itself and
# reports the answer as the stream's text-or-picture flag; this list is what the mark still rests on
# when a listing carries no flag at all, so a title whose only English track needs OCR is never quietly
# listed as a track a job could read.
JELLYFIN_IMAGE_SUBTITLE_CODECS = {"hdmv_pgs_subtitle", "pgssub", "dvb_subtitle", "dvd_subtitle",
                                  "vobsub"}


def _is_image_subtitle(stream) -> bool:
    """Whether this subtitle stream is a picture rather than text: what Jellyfin says when it says
    anything, and what the codec says when it says nothing.

    Both readings are facts about the stream, so neither marks a text track as one this service cannot
    read: a stream Jellyfin called non-text needs OCR whatever its codec is spelled like, and a codec
    this list knows needs it whatever the listing carries."""
    return (stream.get("IsTextSubtitleStream") is False
            or (stream.get("Codec") or "").lower() in JELLYFIN_IMAGE_SUBTITLE_CODECS)


def _type_matches(item, expected: str) -> bool:
    """Whether Jellyfin says this item is the type being read.

    An item whose Type is absent is kept: /Items always reports Type in real
    Jellyfin, and a lookup that asks for no type leaves the field out.
    """
    actual = item.get("Type")
    return not actual or actual == expected


class Jellyfin:
    """The Jellyfin library: its titles, episodes, posters and item refreshes.

    Jellyfin authenticates with an Authorization header. The legacy
    X-Emby-Token header is deprecated and the current Jellyfin API answers 401
    for it, so the API key from JELLYFIN_API_KEY goes in Authorization.
    """
    name = "jellyfin"
    label = "Jellyfin"

    def __init__(self, url: str, api_key: str, path_map: PathMap, http=None):
        self.url = url.rstrip("/")
        self.headers = {"Authorization": f'MediaBrowser Token="{api_key}"',
                        "Accept": "application/json"}
        self.path_map = path_map
        self.http = http or requests.Session()

    def _send(self, method, path, params=None, timeout=TIMEOUT):
        """One call to Jellyfin, answered with Jellyfin's own response.

        A server that cannot be reached, or that answers 4xx/5xx, becomes
        MediaServerError naming Jellyfin, so every caller fails the same way."""
        try:
            response = self.http.request(method, f"{self.url}{path}", params=params,
                                         headers=self.headers, timeout=timeout)
        except requests.RequestException as e:
            raise MediaServerError(f"{self.label} is unreachable at {self.url} ({type(e).__name__})") from e
        if response.status_code >= 400:
            raise MediaServerError(f"{self.label} answered HTTP {response.status_code} for {path}")
        return response

    def _json(self, method, path, params=None):
        """A call answered as JSON: the form every lookup in this class reads."""
        return self._send(method, path, params).json()

    def _subtitle_paths(self, item) -> frozenset[str]:
        """The item's listed sidecars (GLOSSARY): the backend paths of the subtitle
        files Jellyfin says are next to this item's video. Empty when it lists none.

        Jellyfin reports the video's own tracks in the same list, so this reads the
        stream type and its external flag: only an external Subtitle stream is a
        file. It never reads a stream's Language, because Jellyfin normalises
        language tags (`zh-TW` can come back as `chi` or `zho`): the path is the
        only thing that says which subtitle a stream is. A path no path-map rule
        covers is dropped the way an unmapped video path is, because this backend
        cannot reach that file."""
        sidecars = [stream for stream in self._subtitle_streams(item) if stream.get("IsExternal")]
        return frozenset(filter(None, (self.path_map.to_local(stream.get("Path")) for stream in sidecars)))

    def _subtitle_streams(self, item) -> list:
        """The Subtitle streams in this item's Jellyfin listing, in the order Jellyfin listed them.

        Jellyfin reports the files next to the video and the video's own tracks in one list, so both
        readings start here and the external flag is what tells them apart: an external Subtitle
        stream is a **listed sidecar** (GLOSSARY), one that is not is an **embedded track** (GLOSSARY).
        """
        return [stream for stream in item.get("MediaStreams") or []
                if stream.get("Type") == JELLYFIN_SUBTITLE_STREAM_TYPE]

    def _embedded_tracks(self, item) -> tuple[EmbeddedTrack, ...]:
        """The item's embedded tracks (GLOSSARY): the Subtitle streams in this item's Jellyfin
        listing that are no file next to its video, in the order Jellyfin listed them. Empty when it
        lists none.

        These are what is left of the same list once the external flag has split it: a Subtitle
        stream that is no file next to the video is a track in the video itself, so it has no path
        to map and nothing to filter. Jellyfin's own text-or-picture reading decides `image_based`,
        with the stream's codec behind it when the listing names no flag: the server probed the
        stream, and a codec this repo has never seen is still classified by the thing that read it.

        The Language tag is read here and nowhere else. A track is no file, so no badge, no
        convertible mark, no convert job's source and no benchmark pair can be answered from it.
        """
        return tuple(EmbeddedTrack(
            index=stream.get("Index"),
            codec=stream.get("Codec"),
            language=stream.get("Language"),
            title=stream.get("Title"),
            image_based=_is_image_subtitle(stream),
        ) for stream in self._subtitle_streams(item) if not stream.get("IsExternal"))

    def _episode(self, item) -> Episode:
        server_path = item.get("Path") if item.get("LocationType") != "Virtual" else None
        return Episode(
            id=item["Id"],
            season=item.get("ParentIndexNumber") or 0,
            number=item.get("IndexNumber") or 0,
            name=item.get("Name", ""),
            path=self.path_map.to_local(server_path),
            server_path=server_path,
            subtitle_paths=self._subtitle_paths(item),
            embedded_tracks=self._embedded_tracks(item),
        )

    def _libraries_by_kind(self) -> dict[str, list[str]]:
        """The ids of the libraries worth reading, grouped by title kind.

        Jellyfin reports one collection type per library. Only "movies" and
        "tvshows" are used; everything else (a boxsets library, the JellyBridge
        Discover placeholder library, a library with no type) is skipped.
        Fetched once per call, never per item.

        /Library/VirtualFolders needs elevation, and Jellyfin gives every API
        key the Administrator role, so the key in JELLYFIN_API_KEY can read it.
        """
        by_kind: dict[str, list[str]] = {}
        for folder in self._json("GET", "/Library/VirtualFolders"):
            kind = JELLYFIN_LIBRARY_TYPES.get((folder.get("CollectionType") or "").lower())
            if kind and folder.get("ItemId"):
                by_kind.setdefault(kind, []).append(folder["ItemId"])
        return by_kind

    def titles(self) -> list[Title]:
        """The movies and shows this backend can translate.

        An item becomes a title only when Jellyfin reports it as the type that
        library kind holds (JELLYFIN_TITLE_TYPES), because Jellyfin also answers
        a library with the box sets its grouping settings put there.
        """
        titles: dict[str, Title] = {}   # by item id: two libraries can hold the same file
        for kind, library_ids in self._libraries_by_kind().items():
            for library_id in library_ids:
                data = self._json("GET", "/Items", params={
                    "ParentId": library_id,
                    "Recursive": "true",
                    "IncludeItemTypes": "Movie" if kind == "movie" else "Series",
                    "Fields": "Path,ProductionYear,MediaStreams,ProviderIds",
                    "SortBy": "SortName",
                    "SortOrder": "Ascending",
                })
                for item in data.get("Items", []):
                    if not _type_matches(item, JELLYFIN_TITLE_TYPES[kind]):
                        continue
                    server_path = item.get("Path") if kind == "movie" else None
                    titles.setdefault(item["Id"], Title(
                        id=item["Id"], kind=kind, name=item.get("Name", ""),
                        year=item.get("ProductionYear"),
                        path=self.path_map.to_local(server_path), server_path=server_path,
                        subtitle_paths=self._subtitle_paths(item) if kind == "movie" else frozenset(),
                        embedded_tracks=self._embedded_tracks(item) if kind == "movie" else (),
                        provider_ids={name.lower(): str(value) for name, value in
                                      (item.get("ProviderIds") or {}).items() if value},
                    ))
        return sorted(titles.values(), key=lambda t: t.name.lower())

    def episodes_by_show(self) -> dict[str, list[Episode]]:
        """Every episode of every show in the tvshows libraries."""
        by_show: dict[str, list[Episode]] = {}
        seen: set[str] = set()   # two libraries can hold the same file: count it once
        for library_id in self._libraries_by_kind().get("show", []):
            data = self._json("GET", "/Items", params={
                "ParentId": library_id,
                "Recursive": "true",
                "IncludeItemTypes": "Episode",
                "Fields": "Path,MediaStreams",
            })
            for item in data.get("Items", []):
                if not _type_matches(item, JELLYFIN_EPISODE_TYPE):
                    continue
                if item["Id"] in seen:
                    continue
                seen.add(item["Id"])
                by_show.setdefault(item.get("SeriesId", ""), []).append(self._episode(item))
        return {show: _by_episode(episodes) for show, episodes in by_show.items()}

    def episodes(self, show_id: str) -> list[Episode]:
        """The episodes of one show, as its own page lists them.

        It asks for the media streams the way the two library listings do, so the
        show page answers its episode badges out of this answer and reads no file:
        a show whose folder is on a stalled mount is as fast to open as any other.
        """
        data = self._json("GET", f"/Shows/{show_id}/Episodes", params={"Fields": "Path,MediaStreams"})
        episodes = [self._episode(item) for item in data.get("Items", [])
                    if _type_matches(item, JELLYFIN_EPISODE_TYPE)]
        return _by_episode(episodes)

    def poster(self, item_id: str):
        """The poster bytes and their content type, asked for with POSTER_TIMEOUT."""
        response = self._send("GET", f"/Items/{item_id}/Images/Primary",
                              params={"fillHeight": 450, "quality": 90}, timeout=POSTER_TIMEOUT)
        return response.content, response.headers.get("Content-Type", "image/jpeg")

    def refresh(self, item_id: str):
        """Ask Jellyfin to rescan this item, so a subtitle written next to its
        video shows up in the library."""
        self._send("POST", f"/Items/{item_id}/Refresh", params={
            "metadataRefreshMode": "Default", "imageRefreshMode": "Default",
            "replaceAllMetadata": "false", "replaceAllImages": "false",
        })


def configured_servers(env=os.environ) -> dict[str, Jellyfin]:
    """The media servers configured by their URL, keyed by name, in switcher order.

    Jellyfin is the only media server this backend knows, so an environment
    that sets no JELLYFIN_URL configures no server, whatever else it sets."""
    servers = {}
    if env.get("JELLYFIN_URL"):
        servers["jellyfin"] = Jellyfin(env["JELLYFIN_URL"], env.get("JELLYFIN_API_KEY", ""),
                                       PathMap(env.get("JELLYFIN_PATH_MAP", "")))
    return servers
