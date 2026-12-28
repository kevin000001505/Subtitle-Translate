"""A Seerr user asks for a translation by reporting a Subtitle issue (ADR 0011).

Payloads are Seerr's default JSON payload as it posts it. Seerr's own API is a fake at the HTTP
call `seerr.py` makes."""
import json

import pytest
import requests

import main
import seerr
from conftest import JELLYFIN_ITEMS, drain_jobs

SECRET = "a long random secret"


class FakeSeerr:
    """Seerr's API: keeps each comment, and which issues were resolved."""
    RequestException = requests.RequestException

    def __init__(self):
        self.comments, self.resolved, self.headers = [], [], []
        self.answer = 200

    def post(self, url, json=None, headers=None, timeout=None):
        if isinstance(self.answer, Exception):
            raise self.answer
        self.headers.append(headers)
        base, issue, action = url.rsplit("/", 2)
        assert base == "http://seerr:5055/api/v1/issue", url
        if self.answer == 200 and action == "comment":
            self.comments.append((int(issue), json["message"]))
        elif self.answer == 200:
            assert action == "resolved", url
            self.resolved.append(int(issue))
        return type("Response", (), {"status_code": self.answer})()


@pytest.fixture
def api(library, monkeypatch):
    fake = FakeSeerr()
    # Only this module's `requests`: the model's fake is patched on the shared one.
    monkeypatch.setattr(seerr, "requests", fake)
    monkeypatch.setattr(main, "SEERR", seerr.SeerrClient("http://seerr:5055/", "seerr-key"))
    monkeypatch.setattr(main, "SEERR_WEBHOOK_SECRET", SECRET)
    return fake


def payload(kind="ISSUE_CREATED", jellyfin_id="m1", issue_type="SUBTITLES", issue_id="7", extra=()):
    return {"notification_type": kind, "event": "", "subject": "A title", "message": "please", "image": "",
            "media": {"media_type": "movie", "tmdbId": "1", "jellyfinMediaId": jellyfin_id},
            "request": None, "comment": None,
            "issue": {"issue_id": issue_id, "issue_type": issue_type} if issue_id else None,
            "extra": [{"name": n, "value": v} for n, v in extra]}


def post(library, body, secret=SECRET):
    return library.client.post("/webhooks/seerr", json=body, headers={"Authorization": secret})


def queue(library):
    return sorted(j["title"] for j in library.client.get("/jobs").json()["jobs"])


SEASON_1 = ("Affected Season", "1")


def test_a_subtitle_issue_on_a_movie_translates_it_and_resolves_the_issue(library, api):
    assert post(library, payload()).json() == {"status": "queued", "created": 1, "already_queued": 0}
    job = library.client.get("/jobs").json()["jobs"][0]
    assert (job["origin"], job["op"], job["target_lang"], job["item_id"]) == ("seerr", "translate", "zh-TW", "m1")
    assert api.comments == []

    drain_jobs()

    assert (library.movie / "Arrival.zh-TW.srt").exists()
    [(issue, message)] = api.comments
    assert issue == 7 and "ready for Arrival" in message
    assert api.resolved == [7]
    assert api.headers[0] == {"X-Api-Key": "seerr-key"}


@pytest.mark.parametrize("extra, titles", [
    ([SEASON_1, ("Affected Episode", "2")], ["Severance S01E02"]),
    ([SEASON_1], ["Severance S01E01", "Severance S01E02"]),
    ([], ["Severance S01E01", "Severance S01E02"]),
])
def test_a_show_issue_queues_what_the_user_picked(library, api, extra, titles):
    post(library, payload(jellyfin_id="s1", extra=extra))
    assert queue(library) == titles


def test_a_season_is_answered_once_when_its_last_episode_ends(library, api):
    post(library, payload(jellyfin_id="s1", extra=[SEASON_1]))
    drain_jobs(limit=50)
    assert len(api.comments) == 1 and api.resolved == [7]


def test_a_failed_episode_leaves_the_issue_open_and_a_rerun_closes_it(library, api):
    source = library.show / "S01E02.en.srt"
    text = source.read_text()
    source.unlink()
    post(library, payload(jellyfin_id="s1", extra=[SEASON_1]))
    drain_jobs()
    assert "Could not translate Severance S01E02" in api.comments[0][1] and api.resolved == []

    source.write_text(text)
    failed = next(j for j in library.client.get("/jobs").json()["jobs"] if j["status"] == "failed")
    library.client.post(f"/jobs/{failed['id']}/rerun")
    drain_jobs()
    assert "Could not" not in api.comments[1][1] and api.resolved == [7]


def test_an_existing_subtitle_is_kept_and_the_issue_stays_open(library, api):
    existing = library.movie / "Arrival.zh-TW.srt"
    existing.write_text("mine")
    post(library, payload())
    drain_jobs()
    assert existing.read_text() == "mine"
    assert "already" in api.comments[0][1] and api.resolved == []


def test_clearing_finished_jobs_does_not_hide_a_failure_from_the_reply(library, api):
    (library.show / "S01E01.en.srt").unlink()
    post(library, payload(jellyfin_id="s1", extra=[SEASON_1]))
    main.asyncio.run(main.run_next_job())
    assert [j["title"] for j in library.client.get("/jobs").json()["jobs"]
            if j["status"] == "failed"] == ["Severance S01E01"]
    library.client.delete("/jobs/finished")
    drain_jobs()
    assert "Could not translate Severance S01E01" in api.comments[-1][1] and api.resolved == []
    library.client.delete("/jobs/finished")
    assert queue(library) == []


def test_removing_the_last_waiting_job_answers_for_the_ones_that_ran(library, api):
    post(library, payload(jellyfin_id="s1", extra=[SEASON_1]))
    main.asyncio.run(main.run_next_job())
    assert api.comments == []
    waiting = next(j for j in library.client.get("/jobs").json()["jobs"] if j["status"] == "queued")
    library.client.delete(f"/jobs/{waiting['id']}")
    assert len(api.comments) == 1


def test_a_job_cut_off_by_a_restart_names_its_issue(library, api):
    post(library, payload())
    main.jobs.claim_next(main.DB_FILE)
    assert main.init_db() == [7]
    main.report_to_seerr(7)
    assert "Could not translate Arrival" in api.comments[0][1]


@pytest.mark.parametrize("body", [
    payload(issue_type="VIDEO"), payload("ISSUE_COMMENT"), payload("ISSUE_RESOLVED"),
    payload("ISSUE_REOPENED"), payload("MEDIA_AVAILABLE", issue_id=None),
    payload("TEST_NOTIFICATION", issue_id=None)])
def test_other_notifications_queue_nothing(library, api, body):
    assert post(library, body).status_code == 200
    assert queue(library) == [] and api.comments == []


def test_an_available_request_is_translated_when_asked_for(library, api, monkeypatch):
    monkeypatch.setattr(main, "SEERR_TRANSLATE_AVAILABLE", True)
    post(library, payload("MEDIA_AVAILABLE", "s1", issue_id=None, extra=[("Requested Seasons", "1, 2")]))
    assert queue(library) == ["Severance S01E01", "Severance S01E02"]
    drain_jobs()
    assert api.comments == []


def test_a_title_added_since_the_library_was_cached_is_found(library, api):
    library.client.get("/library/jellyfin")
    main._library_cache["jellyfin"] = (main._library_cache["jellyfin"][0], [], {})
    assert post(library, payload()).json()["created"] == 1


@pytest.mark.parametrize("jellyfin_id", ["", "nope", "m2"])     # none sent, unknown, no reachable file
def test_a_title_with_no_file_is_answered(library, api, jellyfin_id):
    assert post(library, payload(jellyfin_id=jellyfin_id)).json() == {"status": "nothing_to_translate"}
    assert "Could not find a video file" in api.comments[0][1] and api.resolved == []


def test_the_id_matches_with_or_without_dashes():
    assert seerr.normalise_id("AB12-cd") == seerr.normalise_id("ab12cd")


def test_a_wrong_or_missing_secret_is_refused(library, api, monkeypatch):
    assert post(library, payload(), secret="wrong").status_code == 401
    assert library.client.post("/webhooks/seerr", json=payload()).status_code == 401
    monkeypatch.setattr(main, "SEERR_WEBHOOK_SECRET", "")
    assert post(library, payload(), secret="").status_code == 503
    assert queue(library) == []


@pytest.mark.parametrize("body", ["not json", "[]", json.dumps({"hello": 1})])
def test_a_body_that_is_not_seerrs_is_refused(library, api, body):
    response = library.client.post("/webhooks/seerr", content=body, headers={"Authorization": SECRET})
    assert response.status_code == 400


@pytest.mark.parametrize("answer", [500, requests.ConnectionError("down")])
def test_a_seerr_that_does_not_answer_costs_no_translation(library, api, answer):
    api.answer = answer
    post(library, payload())
    drain_jobs()
    assert [j["status"] for j in library.client.get("/jobs").json()["jobs"]] == ["done"]


def test_without_seerrs_api_key_it_translates_and_says_nothing(library, api, monkeypatch):
    monkeypatch.setattr(main, "SEERR", None)
    post(library, payload())
    drain_jobs()
    assert (library.movie / "Arrival.zh-TW.srt").exists() and api.comments == []


# ---------- a Seerr connected to Plex, which has no Jellyfin id to send ----------

def plex_payload(media_type="movie", extra=(), **ids):
    body = payload(jellyfin_id="", extra=extra)
    body["media"] = {"media_type": media_type, "tmdbId": "", "tvdbId": "", "imdbId": "",
                     "jellyfinMediaId": "", **ids}
    return body


@pytest.fixture
def listed_ids(library):
    """The library's titles, with the public ids Jellyfin lists for them."""
    ids = {"m1": {"Tmdb": "329865", "Imdb": "tt2543164"}, "s1": {"Tmdb": "95396", "Tvdb": "371980"}}
    library.http.title_items = {"Items": [
        {**item, "ProviderIds": ids.get(item["Id"], {})} for item in JELLYFIN_ITEMS["Items"]]}


@pytest.mark.parametrize("body, titles", [
    (plex_payload(tmdbId="329865"), ["Arrival"]),
    (plex_payload(tmdbId="1", imdbId="tt2543164"), ["Arrival"]),
    (plex_payload("tv", [SEASON_1, ("Affected Episode", "2")], tmdbId="95396"), ["Severance S01E02"]),
    (plex_payload("tv", [SEASON_1, ("Affected Episode", "2")], tvdbId="371980"), ["Severance S01E02"]),
    (plex_payload("tv", tmdbId="329865"), []),          # the movie's number, asked for as a show
    (plex_payload(), []),
])
def test_a_plex_seerr_is_matched_by_public_id(library, api, listed_ids, body, titles):
    assert post(library, body).status_code == 200
    assert queue(library) == titles
