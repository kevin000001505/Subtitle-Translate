"""The backend service keeps answering while the media folder stalls.

Production mounts the media folder as a hard NFS mount, so a file check on it
can wait forever and never fails by itself. These tests hold the file checks a
request makes under the test library root on an event, and drive the backend
with one async HTTP client over the ASGI app, so every request shares one event
loop as in production. See the stalled media folder harness in conftest.
"""
import asyncio
import os
import re

import main
from conftest import (REQUEST_DEADLINE_SECONDS, SCENARIO_DEADLINE_SECONDS, SEVERANCE_SEASONS,
                      a_request_stuck_on_the_media_folder, asgi_client, backend_answers_while, badges_of,
                      jellyfin_lists_a_sidecar_for_the_movie_and_one_episode, media_folder_is_stuck,
                      release_and_finish, request_within, run_scenario, seasons_of)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# What the last page deadline left behind, and the files that carried it. #38 removed
# the deadline, so every one of these names must stay out of every one of these files.
REMOVED_WITH_THE_PAGE_DEADLINE = ("MEDIA_FOLDER_TIMEOUT_SECONDS", "media_folder_or_503",
                                  "local_roots")
# The files #38 names, plus the module whose property and helper went with the
# deadline, and the glossary that now says no page waits in the media pool.
FILES_WITHOUT_THE_PAGE_DEADLINE = ("main.py", "media_servers.py", "docker-compose.yml",
                                   ".env.example", "README.md", "GLOSSARY.md")


def read(*parts) -> str:
    with open(os.path.join(ROOT, *parts)) as handle:
        return handle.read()


def glossary_entry(term) -> str:
    """One GLOSSARY.md entry as plain text: the **bold** markers go, so a test can
    read a phrase as the sentence it says."""
    for block in read("GLOSSARY.md").split("\n\n"):
        if block.startswith(f"**{term}**"):
            return block.replace("**", "")
    raise AssertionError(f"GLOSSARY.md has no **{term}** entry")


# What the library page answers out of Jellyfin's listing: the movie and one
# episode carry the zh-TW sidecar Jellyfin scanned, and Elsewhere's file sits
# outside the path map. No badge here comes from a file under the test media
# folder.
LIBRARY_BADGES = {"Arrival": ("done", None, None), "Elsewhere": ("unmapped", None, None),
                  "Severance": ("partial", 1, 2)}


def test_no_setting_or_helper_from_the_page_deadline_remains():
    """Stories 6, 15, 16, 23: no page waits for the media folder, so no page has a
    media-folder deadline, and the setting that configured that deadline goes.

    A value nothing reads is a value an operator sets for nothing. It goes from the
    code, docker-compose.yml, .env.example and the README together with the wrapper
    it configured and the two helpers only that wrapper used: the Jellyfin client's
    media-folder property, which only named that folder in a 503, and the path map's
    local-roots helper, which only that property used."""
    for name in FILES_WITHOUT_THE_PAGE_DEADLINE:
        text = read(name)
        for leftover in REMOVED_WITH_THE_PAGE_DEADLINE:
            assert leftover not in text, f"{name} still names {leftover}"
        if name.endswith(".py"):
            # A media-folder property on the media server is how that 503 named the
            # folder; no code asks the server for the folder any more.
            assert not re.search(r"\bmedia_folder\b", text), name


def test_the_glossary_says_a_badge_never_comes_from_the_media_folder():
    """Stories 6, 15, 16: a badge is answered from the media server's listings and
    the job queue, and the media pool is no longer something a page waits in.

    These two entries are what an agent or operator reads first, so they carry the
    rule the pages now follow."""
    badge = glossary_entry("Badge")
    assert "listed sidecar" in badge, badge
    assert "job queue" in badge, badge
    assert "no file in the media folder" in badge, badge

    media_pool = glossary_entry("Media pool")
    assert "503" not in media_pool, media_pool
    assert re.search(r"No page (asks|waits)", media_pool), media_pool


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


def test_both_library_pages_answer_with_their_badges_while_the_media_folder_is_stalled(
        media_stall, library):
    """Story 23 and story 24: on one stalled media folder both library pages answer
    200 with the badges Jellyfin listed for them — the library page its cards, the
    show page its episode badges — and they answer the same way again once the folder
    does. No page waits for the media folder any more, so no page answers 503 naming
    it.

    The stall is the whole difference: each of these pages used to give up on the
    folder and answer 503. The legacy shift held on the folder is what proves the
    folder is stalled while both pages answer."""
    jellyfin_lists_a_sidecar_for_the_movie_and_one_episode(library.http)
    media_stall.stall()

    async def scenario():
        async with asgi_client() as client:
            waiting = await a_request_stuck_on_the_media_folder(client, media_stall, library.root)

            response = await request_within(client, "GET", "/library/jellyfin")
            assert response.status_code == 200, response.text
            assert badges_of(response) == LIBRARY_BADGES

            show = await request_within(client, "GET", "/library/jellyfin/shows/s1")
            assert show.status_code == 200, show.text
            # The same listing evidence: Jellyfin lists a zh-TW sidecar next to
            # S01E01 and nothing next to S01E02.
            assert seasons_of(show.json()) == SEVERANCE_SEASONS

            await release_and_finish(media_stall, waiting)
            response = await request_within(client, "GET", "/library/jellyfin")
            assert response.status_code == 200
            assert badges_of(response) == LIBRARY_BADGES

    run_scenario(scenario())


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
