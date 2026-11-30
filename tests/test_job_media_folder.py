"""A job that stalls on the media folder holds only itself.

Production mounts the media folder as a hard NFS mount, so a file check on it
can wait forever and never fails by itself. A job may wait that long, but only
that job waits: the job runners make their media-folder checks in the media
folder's own threads, so the backend keeps answering, the job list still shows
the job as running, and queueing new work (a media-server lookup, no file check)
still answers. See the stalled media folder harness in conftest.
"""
import asyncio
import subprocess

import pysubs2

import main
from conftest import (MEDIA_WAIT_SECONDS, SAMPLE_SRT, REQUEST_DEADLINE_SECONDS, SCENARIO_DEADLINE_SECONDS,
                      SEVERANCE_SEASONS, asgi_client, badges_of,
                      jellyfin_lists_a_sidecar_for_the_movie_and_one_episode, media_folder_is_stuck,
                      request_within, run_scenario, seasons_of)


async def queue_job(client, **body):
    """Queue one job through the HTTP API."""
    response = await request_within(client, "POST", "/jobs", json={"server": "jellyfin", **body})
    assert response.status_code == 200, response.text
    assert response.json()["created"] == 1, response.json()


async def start_job(stalled):
    """Claim the queued job as a task on this loop, and wait until its first
    media-folder check reaches the stalled media folder."""
    task = asyncio.create_task(main.run_next_job())
    assert await media_folder_is_stuck(stalled), "the job never reached the media folder"
    return task


async def job_is_listed_as_running(client, expected):
    """The job list answers while a job is stuck, and shows it as running."""
    response = await request_within(client, "GET", "/jobs")
    assert response.status_code == 200, response.text
    assert [(j["op"], j["title"], j["status"]) for j in response.json()["jobs"]] == expected


def test_a_translate_job_that_waits_for_the_media_folder_holds_only_itself(media_stall, library):
    """Stories 14, 15: while a translate job waits on the media folder, /jobs
    answers within the deadline and lists that job as running, and /config and
    /models answer with it. When the folder answers again, the job finishes with
    its usual result."""
    media_stall.stall()

    async def scenario():
        async with asgi_client() as client:
            await queue_job(client, items=[{"kind": "movie", "id": "m1"}])
            job = await start_job(media_stall)

            await job_is_listed_as_running(client, [("translate", "Arrival", "running")])
            for path in ("/config", "/models"):
                response = await request_within(client, "GET", path)
                assert response.status_code == 200, path

            media_stall.release()
            assert await asyncio.wait_for(job, REQUEST_DEADLINE_SECONDS) is True

    run_scenario(scenario())

    # The job's usual result, read back through the job list and the file it wrote.
    finished = library.client.get("/jobs").json()["jobs"][0]
    assert (finished["status"], finished["message"]) == ("done",
                                                          "Wrote Arrival.zh-TW.srt (English: existing .en.srt)")
    assert [s.text for s in pysubs2.load(str(library.movie / "Arrival.zh-TW.srt"))] == \
        ["zh-TW: Hello", "zh-TW: Goodbye"]


def test_a_shift_job_that_waits_for_the_media_folder_holds_only_itself(media_stall, library):
    """Story 16: a shift job stuck on the media folder leaves the backend answering
    and stays visible as running. When the folder answers, it shifts the
    subtitle as it always has."""
    (library.movie / "Arrival.zh-TW.srt").write_text(SAMPLE_SRT)
    media_stall.stall()

    async def scenario():
        async with asgi_client() as client:
            await queue_job(client, op="shift", offset_ms=1000, items=[{"kind": "movie", "id": "m1"}])
            job = await start_job(media_stall)

            await job_is_listed_as_running(client, [("shift", "Arrival", "running")])

            media_stall.release()
            assert await asyncio.wait_for(job, REQUEST_DEADLINE_SECONDS) is True

    run_scenario(scenario())

    finished = library.client.get("/jobs").json()["jobs"][0]
    assert (finished["status"], finished["message"]) == ("done", "Shifted +1000 ms")
    assert [s.start for s in pysubs2.load(str(library.movie / "Arrival.zh-TW.srt"))] == [2000, 4000]


def test_a_sync_job_that_waits_for_the_media_folder_holds_only_itself(media_stall, library, monkeypatch):
    """Story 16: the same for a sync job. The ffsubsync call stands in for a real
    one, as in the sync tests."""
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
    monkeypatch.setattr(subprocess, "run", fake_run)
    (library.movie / "Arrival.zh-TW.srt").write_text(SAMPLE_SRT)
    media_stall.stall()

    async def scenario():
        async with asgi_client() as client:
            await queue_job(client, op="sync", items=[{"kind": "movie", "id": "m1"}])
            job = await start_job(media_stall)

            await job_is_listed_as_running(client, [("sync", "Arrival", "running")])

            media_stall.release()
            assert await asyncio.wait_for(job, REQUEST_DEADLINE_SECONDS) is True

    run_scenario(scenario())

    finished = library.client.get("/jobs").json()["jobs"][0]
    assert (finished["status"], finished["message"]) == ("done", "Synced against the English subtitle")
    assert calls == [["ffsubsync", str(library.movie / "Arrival.en.srt"),
                      "-i", str(library.movie / "Arrival.zh-TW.srt"),
                      "-o", str(library.movie / "Arrival.zh-TW.srt")]]


def test_queueing_a_movie_answers_while_a_job_waits_for_the_media_folder(media_stall, library):
    """Story 18: queueing a movie needs a media-server lookup and no file check,
    so it answers while file checks are stuck. Stuck file checks run in the media
    pool and cannot use up the lookup threads."""
    media_stall.stall()

    async def scenario():
        async with asgi_client() as client:
            await queue_job(client, items=[{"kind": "movie", "id": "m1"}])
            job = await start_job(media_stall)

            main._library_cache.clear()          # queueing again must look Jellyfin up
            lookups = len(library.http.calls)
            created = await request_within(client, "POST", "/jobs",
                                           json={"server": "jellyfin", "lang": "ja",
                                                 "items": [{"kind": "movie", "id": "m1"}]})
            assert created.status_code == 200, created.text
            assert created.json()["created"] == 1, created.json()
            assert len(library.http.calls) > lookups, "queueing did not look the media server up"

            # The stuck job is still stuck, and it is still the only thing that is.
            assert not job.done()
            await job_is_listed_as_running(client, [("translate", "Arrival", "running"),
                                                    ("translate", "Arrival", "queued")])

            media_stall.release()
            assert await asyncio.wait_for(job, REQUEST_DEADLINE_SECONDS) is True

    run_scenario(scenario())

    assert sorted((j["target_lang"], j["status"]) for j in library.client.get("/jobs").json()["jobs"]) == \
        [("ja", "queued"), ("zh-TW", "done")]


def test_every_media_worker_waiting_on_the_media_folder_does_not_take_the_backend_down(
        media_stall, library):
    """The media pool is shared on purpose, and a thread stuck on a hard mount
    cannot be cancelled: at most MEDIA_POOL_WORKERS of them can wait at once, and
    that must not take the backend down. A job queued for that folder still finishes
    when the folder answers again, without a restart.

    Legacy requests hold the workers here, because no page waits in this pool any
    more: with every worker stuck, the library page and the show page answer 200 with
    the badges Jellyfin listed for them, out of a cold library cache, and queueing
    still looks Jellyfin up.
    """
    jellyfin_lists_a_sidecar_for_the_movie_and_one_episode(library.http)
    media_stall.stall()

    async def scenario():
        async with asgi_client() as client:
            await queue_job(client, items=[{"kind": "movie", "id": "m1"}])

            # Each legacy shift waits on the folder as long as it takes and holds one
            # media worker: together they fill the pool.
            shifts = [asyncio.create_task(client.post("/shift",
                                                      json={"path": str(library.show), "offset_ms": 1000}))
                      for _ in range(main.MEDIA_POOL_WORKERS)]
            assert await media_folder_is_stuck(media_stall), "no shift reached the media folder"

            # With every media worker waiting on the mount, both pages answer with
            # their badges even with nothing cached, the other endpoints answer, and
            # queueing still looks Jellyfin up.
            main._library_cache.clear()
            response = await request_within(client, "GET", "/library/jellyfin")
            assert response.status_code == 200, response.text
            assert badges_of(response) == {
                "Arrival": ("running", None, None),      # the queued job's badge still wins
                "Elsewhere": ("unmapped", None, None),
                "Severance": ("partial", 1, 2)}          # one episode has its sidecar

            show = await request_within(client, "GET", "/library/jellyfin/shows/s1")
            assert show.status_code == 200, show.text
            assert seasons_of(show.json()) == SEVERANCE_SEASONS   # Jellyfin's listing, unchanged

            response = await request_within(client, "GET", "/jobs")
            assert response.status_code == 200, response.text
            created = await request_within(client, "POST", "/jobs",
                                           json={"server": "jellyfin", "lang": "ja",
                                                 "items": [{"kind": "movie", "id": "m1"}]})
            assert created.status_code == 200, created.text
            assert created.json()["created"] == 1, created.json()

            job = asyncio.create_task(main.run_next_job())
            try:
                # No media worker is free: the job waits behind the stuck shifts.
                await asyncio.wait_for(asyncio.shield(job), MEDIA_WAIT_SECONDS)
            except asyncio.TimeoutError:
                pass                               # the job is still waiting on the folder
            assert not job.done(), "the job finished while the media folder was stalled"
            await job_is_listed_as_running(client, [("translate", "Arrival", "running"),
                                                    ("translate", "Arrival", "queued")])

            media_stall.release()
            assert await asyncio.wait_for(job, REQUEST_DEADLINE_SECONDS) is True
            await asyncio.wait_for(asyncio.gather(*shifts), SCENARIO_DEADLINE_SECONDS)

    run_scenario(scenario())

    jobs_listed = library.client.get("/jobs").json()["jobs"]
    assert sorted((j["target_lang"], j["status"]) for j in jobs_listed) == [("ja", "queued"),
                                                                           ("zh-TW", "done")]
