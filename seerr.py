"""Seerr on both sides: the webhook it posts here, and the reply it gets on the issue.

Seerr has no way to request a subtitle, but a user can report a Subtitle issue on a title, and
Seerr's webhook carries that report with the title's ids in it (ADR 0011). This module
knows Seerr's shapes and nothing about jobs; main.py turns an event into jobs.
"""
import re
from dataclasses import dataclass, field

import requests

TIMEOUT = 15

ISSUE_CREATED = "ISSUE_CREATED"
MEDIA_AVAILABLE = "MEDIA_AVAILABLE"
TEST_NOTIFICATION = "TEST_NOTIFICATION"
SUBTITLE_ISSUE = "SUBTITLES"


@dataclass(frozen=True)
class SeerrEvent:
    """What one webhook says, as far as this service reads it.

    `seasons` empty means the whole show; `episode` is only ever set with exactly one season."""
    type: str
    subject: str = ""
    jellyfin_id: str | None = None      # only from a Seerr that is itself connected to Jellyfin
    kind: str | None = None             # "movie" or "show"
    provider_ids: dict[str, str] = field(default_factory=dict)
    issue_id: int | None = None
    issue_type: str | None = None
    seasons: frozenset[int] = frozenset()
    episode: int | None = None


def normalise_id(item_id) -> str:
    """Jellyfin writes one id with dashes or without, depending on which API answered."""
    return str(item_id or "").replace("-", "").strip().lower()


def _numbers(text) -> list[int]:
    return [int(n) for n in re.findall(r"\d+", str(text or ""))]


# Which of Seerr's ids is asked first. TMDB is the one Seerr always has.
PROVIDERS = {"tmdb": "tmdbId", "tvdb": "tvdbId", "imdb": "imdbId"}


def matching_titles(event, titles) -> list:
    """The titles this event is about: the one with its Jellyfin id, else those that share the
    first public id any title answers to. That can be two, when a film is in the library twice.

    The kind has to agree, because TMDB numbers its movies and its shows separately."""
    if event.jellyfin_id:
        same = [t for t in titles if normalise_id(t.id) == event.jellyfin_id]
        if same:
            return same
    for provider in PROVIDERS:
        wanted = event.provider_ids.get(provider)
        same = [t for t in titles if wanted and t.kind == event.kind
                and t.provider_ids.get(provider) == wanted]
        if same:
            return same
    return []


def parse_event(payload) -> SeerrEvent:
    """Read Seerr's default JSON payload. Raises ValueError when it is not one."""
    if not isinstance(payload, dict) or not isinstance(payload.get("notification_type"), str):
        raise ValueError("no notification_type: use Seerr's default JSON payload")
    # Seerr sends null for an object the notification has nothing to say about.
    media, issue = (payload.get(k) if isinstance(payload.get(k), dict) else {} for k in ("media", "issue"))
    extra = {e.get("name"): e.get("value") for e in payload.get("extra") or [] if isinstance(e, dict)}
    seasons = _numbers(extra.get("Affected Season") or extra.get("Requested Seasons"))
    episode = _numbers(extra.get("Affected Episode"))
    issue_id = _numbers(issue.get("issue_id"))
    return SeerrEvent(
        type=payload["notification_type"], subject=str(payload.get("subject") or ""),
        jellyfin_id=normalise_id(media.get("jellyfinMediaId")) or None,
        kind={"movie": "movie", "tv": "show"}.get(media.get("media_type")),
        provider_ids={name: str(media[key]) for name, key in PROVIDERS.items() if media.get(key)},
        issue_id=issue_id[0] if issue_id else None, issue_type=issue.get("issue_type"),
        seasons=frozenset(seasons), episode=episode[0] if episode and len(seasons) == 1 else None)


class SeerrError(Exception):
    pass


class SeerrClient:
    """Answers an issue. The API key acts as Seerr's administrator, so it may answer any issue."""

    def __init__(self, url: str, api_key: str):
        self.url = url.rstrip("/")
        self.headers = {"X-Api-Key": api_key}

    def _post(self, path, body=None):
        try:
            response = requests.post(f"{self.url}/api/v1{path}", json=body, headers=self.headers,
                                     timeout=TIMEOUT)
        except requests.RequestException as e:
            raise SeerrError(f"Seerr is unreachable: {type(e).__name__}") from e
        if response.status_code >= 400:
            raise SeerrError(f"Seerr answered {response.status_code} for {path}")

    def comment(self, issue_id: int, message: str):
        self._post(f"/issue/{issue_id}/comment", {"message": message})

    def resolve(self, issue_id: int):
        self._post(f"/issue/{issue_id}/resolved")
