"""The show page (/library/{server}/shows/{id}) never waits for the media folder.

Its episode badges come from the media server's own listing: the one-show episode
listing asks for the media streams the two library listings ask for, so the page
opens no file. A stalled media folder cannot delay it, cannot flatten its badges,
and cannot make it answer 503 — #38 removed the last page deadline, because no
page waits for the media folder any more.

See the stalled media folder harness in conftest: the file checks and file opens
under the test library root wait on an event, and every request shares one event
loop, as uvicorn serves them in production. Because the show page asks the media
folder for nothing, each test here holds a legacy request on the stalled folder
first (conftest: a_request_stuck_on_the_media_folder), so the stall is provably
live while the page answers.
"""
from conftest import (SEVERANCE_SEASONS, a_request_stuck_on_the_media_folder, asgi_client,
                      jellyfin_lists_a_sidecar_for_the_movie_and_one_episode, release_and_finish,
                      request_within, run_scenario, seasons_of)


def test_a_show_page_answers_with_its_badges_while_the_media_folder_is_stalled(media_stall, library):
    """Stories 6, 15, 16, 23: on a media folder that answers nothing, the show page
    answers 200 with its episode badges inside the request deadline, and the page
    header and languages (/config), the job list, the model list, a poster and a new
    job (a media-server lookup with no file check) answer with it.

    The legacy shift stuck on the folder is the control: the folder really is
    stalled, and it is what a page used to wait on. A page that still checked the
    folder would answer 503 here instead of these badges."""
    jellyfin_lists_a_sidecar_for_the_movie_and_one_episode(library.http)
    media_stall.stall()

    async def scenario():
        async with asgi_client() as client:
            waiting = await a_request_stuck_on_the_media_folder(client, media_stall, library.root)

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

            assert not waiting.done(), "the shift answered while the media folder was stalled"
            await release_and_finish(media_stall, waiting)

    run_scenario(scenario())


def test_a_show_page_answers_the_same_badges_while_the_media_folder_stalls_and_after_it_answers(
        media_stall, library):
    """Story 24: the answer does not depend on the media folder at all. The page
    gives these badges while the folder is stalled, and the same badges once the
    folder answers again, with no restart and no changed listing.

    The shift that answers once the folder does is the proof that the folder really
    stopped answering, and then started again."""
    jellyfin_lists_a_sidecar_for_the_movie_and_one_episode(library.http)
    media_stall.stall()

    async def scenario():
        async with asgi_client() as client:
            waiting = await a_request_stuck_on_the_media_folder(client, media_stall, library.root)

            stalled = await request_within(client, "GET", "/library/jellyfin/shows/s1")
            assert stalled.status_code == 200, stalled.text
            assert seasons_of(stalled.json()) == SEVERANCE_SEASONS

            await release_and_finish(media_stall, waiting)
            response = await request_within(client, "GET", "/library/jellyfin/shows/s1")
            assert response.status_code == 200, response.text
            assert seasons_of(response.json()) == SEVERANCE_SEASONS

    run_scenario(scenario())


def test_a_show_page_answers_502_naming_jellyfin_when_jellyfin_answers_an_error(media_stall, library):
    """Story 18 for the show page: when Jellyfin fails, the page names Jellyfin. It
    cannot answer 503 naming the media folder, because it opens no file there: the
    folder is stalled, and a legacy request is waiting on it when the page answers."""
    library.http.routes[("GET", "/Shows/s1/Episodes")] = 500
    media_stall.stall()

    async def scenario():
        async with asgi_client() as client:
            waiting = await a_request_stuck_on_the_media_folder(client, media_stall, library.root)

            response = await request_within(client, "GET", "/library/jellyfin/shows/s1")
            assert response.status_code == 502, response.text
            assert "Jellyfin" in response.json()["detail"], response.json()

            await release_and_finish(media_stall, waiting)

    run_scenario(scenario())
