"""The backend service keeps answering while the media folder stalls.

Production mounts the media folder as a hard NFS mount, so a file check on it
can wait forever and never fails by itself. These tests hold the file checks a
request makes under the test library root on an event, and drive the backend
with one async HTTP client over the ASGI app, so every request shares one event
loop as in production. See the stalled media folder harness in conftest.
"""
import asyncio
import logging

import main
from conftest import (REQUEST_DEADLINE_SECONDS, SCENARIO_DEADLINE_SECONDS, asgi_client,
                      backend_answers_while, jellyfin_lists_a_sidecar_for_the_movie_and_one_episode,
                      media_folder_is_stuck, request_within, run_scenario)


def badges_of(response) -> dict:
    """A library page's cards: name, badge, and the show's done / total count."""
    return {t["name"]: (t["status"], t.get("done"), t.get("total")) for t in response.json()["titles"]}


# What the library page answers out of Jellyfin's listing: the movie and one
# episode carry the zh-TW sidecar Jellyfin scanned, and Elsewhere's file sits
# outside the path map. No badge here comes from a file under the test media
# folder.
LIBRARY_BADGES = {"Arrival": ("done", None, None), "Elsewhere": ("unmapped", None, None),
                  "Severance": ("partial", 1, 2)}


def test_the_library_page_answers_with_its_badges_while_the_media_folder_is_stalled(media_stall, library):
    """Stories 1, 2, 3, 5 and 15: the library page reads its badges from the
    listing Jellyfin answers, so a stalled media folder neither delays it nor
    flattens its badges, and the page header and languages (/config), the job
    list, the model list and a poster answer with it.

    The page waits nothing here, so the stall is the whole difference: a page that
    still checked the folder would answer 503 instead of these badges."""
    jellyfin_lists_a_sidecar_for_the_movie_and_one_episode(library.http)
    media_stall.stall()

    async def scenario():
        async with asgi_client() as client:
            response = await request_within(client, "GET", "/library/jellyfin")
            assert response.status_code == 200, response.text
            assert badges_of(response) == LIBRARY_BADGES

            for path in ("/config", "/jobs", "/models", "/poster/jellyfin/m1"):
                response = await request_within(client, "GET", path)
                assert response.status_code == 200, path

    run_scenario(scenario())


def test_a_library_page_answers_while_a_show_page_gives_up_on_the_stalled_media_folder(media_stall, library,
                                                                                       caplog, short_media_wait):
    """Story 9 and story 12, at the line this ticket draws: on one stalled media
    folder the library page answers 200 with its badges, while the show page — the
    page that still checks the folder — gives up after the media-folder timeout and
    answers 503 naming it. A show page that gave up leaves the library page
    answering, before and after the folder starts again."""
    jellyfin_lists_a_sidecar_for_the_movie_and_one_episode(library.http)
    media_stall.stall()

    async def scenario():
        async with asgi_client() as client:
            response = await request_within(client, "GET", "/library/jellyfin")
            assert response.status_code == 200, response.text
            assert badges_of(response) == LIBRARY_BADGES

            stalled = await request_within(client, "GET", "/library/jellyfin/shows/s1",
                                           timeout=short_media_wait + REQUEST_DEADLINE_SECONDS)
            assert stalled.status_code == 503
            assert str(media_stall.root) in stalled.json()["detail"], stalled.json()

            media_stall.release()
            response = await request_within(client, "GET", "/library/jellyfin")
            assert response.status_code == 200
            assert badges_of(response) == LIBRARY_BADGES

    run_scenario(scenario())

    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert any(str(media_stall.root) in r.getMessage() for r in warnings), caplog.text


def test_a_job_that_waits_for_the_media_folder_does_not_hold_the_backend(media_stall):
    """A job's media-folder checks wait in the media folder's own threads, so a
    job stuck on the folder leaves /config, /jobs and /models answering."""
    async def scenario():
        async with asgi_client() as client:
            created = await request_within(client, "POST", "/jobs",
                                           json={"server": "jellyfin", "op": "shift",
                                                 "items": [{"kind": "movie", "id": "m1"}]})
            assert created.status_code == 200, created.text

            media_stall.stall()
            job = asyncio.create_task(main.run_next_job())
            await backend_answers_while(client, media_stall, job, paths=("/config", "/jobs", "/models"))

            media_stall.release()
            assert await asyncio.wait_for(job, REQUEST_DEADLINE_SECONDS) is True

    run_scenario(scenario())


def test_legacy_background_work_waits_for_the_media_folder_while_the_backend_answers(media_stall,
                                                                                     library):
    """/translate and /sync start work that reads the media folder for minutes.
    Those reads wait in the media folder's own threads, so a job stuck on the
    folder leaves /config, the job list, the model list and the posters
    answering, and both finish once the folder answers again."""
    sync_job = "stalled-sync"
    main.sync_jobs[sync_job] = {"status": "starting", "total": 0, "current": 0, "files": []}
    media_stall.stall()

    async def scenario():
        async with asgi_client() as client:
            working = [asyncio.create_task(main.process_movie(str(library.movie))),
                       asyncio.create_task(main.run_ffsubsync_with_progress(
                           sync_job, str(library.movie), "auto"))]
            assert await media_folder_is_stuck(media_stall), \
                "no background read reached the media folder"

            for path in ("/config", "/jobs", "/models", "/poster/jellyfin/m1"):
                response = await request_within(client, "GET", path)
                assert response.status_code == 200, path

            media_stall.release()
            for task in working:
                await asyncio.wait_for(task, SCENARIO_DEADLINE_SECONDS)

    try:
        run_scenario(scenario())
    finally:
        main.sync_jobs.pop(sync_job, None)
