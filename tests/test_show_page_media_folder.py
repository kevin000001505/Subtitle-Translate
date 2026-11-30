"""The show page (/library/{server}/shows/{id}) never waits for the media folder.

Its episode badges come from the media server's own listing: the one-show episode
listing asks for the media streams the two library listings ask for, so the page
opens no file. A stalled media folder cannot delay it, cannot flatten its badges,
and cannot make it answer 503 — #38 removed the last page deadline, because no
page waits for the media folder any more.

See the stalled media folder harness in conftest: the file checks and file opens
under the test library root wait on an event, and every request shares one event
loop, as uvicorn serves them in production.
"""
from conftest import (SEVERANCE_S01E01, asgi_client, episodes_with_streams, jellyfin_subtitle_stream,
                      request_within, run_scenario, seasons_of)

# The badges Jellyfin's listing gives Severance: a zh-TW sidecar next to S01E01,
# nothing next to S01E02, and no file at all for the season 2 episode. No badge
# here comes from a file under the test media folder.
SEVERANCE_SEASONS = [(1, [(1, "done"), (2, "missing")]), (2, [(1, "unavailable")])]


def jellyfin_lists_a_sidecar_for_one_episode(http):
    """Tell this Jellyfin fake it scanned a zh-TW subtitle next to Severance S01E01.

    Nothing is written under the test media folder for it, and the same listing
    answers the library page and this show page."""
    episodes_with_streams(http, "e1", jellyfin_subtitle_stream(f"{SEVERANCE_S01E01}.zh-TW.srt", lang="zho"))


def test_a_show_page_answers_with_its_badges_while_the_media_folder_is_stalled(media_stall, library):
    """Stories 6, 15, 16, 23: on a media folder that answers nothing, the show page
    answers 200 with its episode badges inside the request deadline, and the page
    header and languages (/config), the job list, the model list, a poster and a new
    job (a media-server lookup with no file check) answer with it.

    The page waits for nothing here, so the stall is the whole difference: a page
    that still checked the folder would answer 503 instead of these badges."""
    jellyfin_lists_a_sidecar_for_one_episode(library.http)
    media_stall.stall()

    async def scenario():
        async with asgi_client() as client:
            response = await request_within(client, "GET", "/library/jellyfin/shows/s1")
            assert response.status_code == 200, response.text
            assert seasons_of(response.json()) == SEVERANCE_SEASONS

            for method, path, kwargs in (("GET", "/config", {}),
                                         ("GET", "/jobs", {}),
                                         ("GET", "/models", {}),
                                         ("GET", "/poster/jellyfin/m1", {}),
                                         ("POST", "/jobs", {"json": {"server": "jellyfin", "op": "shift",
                                                                     "items": [{"kind": "movie",
                                                                                "id": "m1"}]}})):
                response = await request_within(client, method, path, **kwargs)
                assert response.status_code == 200, (method, path, response.text)

    run_scenario(scenario())


def test_a_show_page_answers_the_same_badges_while_the_media_folder_stalls_and_after(
        media_stall, library):
    """Story 24: the answer does not depend on the media folder at all. The page
    gives these badges while the folder is stalled, and the same badges once the
    folder answers again, with no restart and no changed listing."""
    jellyfin_lists_a_sidecar_for_one_episode(library.http)
    media_stall.stall()

    async def scenario():
        async with asgi_client() as client:
            stalled = await request_within(client, "GET", "/library/jellyfin/shows/s1")
            assert stalled.status_code == 200, stalled.text
            assert seasons_of(stalled.json()) == SEVERANCE_SEASONS

            media_stall.release()
            response = await request_within(client, "GET", "/library/jellyfin/shows/s1")
            assert response.status_code == 200, response.text
            assert seasons_of(response.json()) == SEVERANCE_SEASONS

    run_scenario(scenario())


def test_a_show_page_answers_502_naming_jellyfin_when_jellyfin_answers_an_error(media_stall, library):
    """Story 18 for the show page: when Jellyfin fails, the page names Jellyfin. It
    cannot answer 503 naming the media folder, because it opens no file there — the
    stall is still active when the page answers."""
    library.http.routes[("GET", "/Shows/s1/Episodes")] = 500
    media_stall.stall()

    async def scenario():
        async with asgi_client() as client:
            response = await request_within(client, "GET", "/library/jellyfin/shows/s1")
            assert response.status_code == 502, response.text
            assert "Jellyfin" in response.json()["detail"], response.json()

    run_scenario(scenario())
