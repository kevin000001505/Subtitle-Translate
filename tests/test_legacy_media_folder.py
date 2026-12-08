"""The legacy endpoints and the legacy queue cannot freeze the backend service.

/translate and /sync, and the legacy queue monitor, all work on the
media folder. Production mounts it as a hard NFS mount, so a file check or a
subtitle read there can wait forever and never fails by itself. They do that
work in the media folder's own threads, so a request or a queued path that is
stuck there leaves /config, /jobs, /models and the posters answering, and each
flow still finishes with its usual response once the folder answers again. No flow
has a media-folder deadline — #38 removed the last one a page had — so a legacy flow
waits as long as the folder takes.

See the stalled media folder harness in conftest.
"""
import asyncio
import json

import pysubs2

import main
from conftest import (MEDIA_WAIT_SECONDS, SAMPLE_SRT, REQUEST_DEADLINE_SECONDS, asgi_client, backend_answers_while,
                      media_folder_is_stuck, request_within, run_scenario)


def sync_progress(client, job_id) -> dict:
    """The last progress event of a legacy sync job, the way the legacy UI reads it."""
    stream = client.get(f"/sync/progress/{job_id}").text
    events = [json.loads(line[len("data: "):]) for line in stream.splitlines() if line.startswith("data: ")]
    return events[-1]


def test_a_legacy_sync_keeps_waiting_longer_than_a_page_ever_did(media_stall, library, ffsubsync):
    """Story 9: removing Shift timing leaves the legacy /sync flow exactly as it
    was, and no page deadline is a legacy request's deadline any more.

    The page deadline #38 removed waited MEDIA_FOLDER_TIMEOUT_SECONDS — 20 s in
    production, and MEDIA_WAIT_SECONDS when its fixture shortened it for a test.
    This /sync is still waiting after 2 * MEDIA_WAIT_SECONDS, longer than that page
    ever waited, and it answers with its usual body once the folder does, not with
    an error: its job then aligns the subtitle it came for."""
    target = library.movie / "Arrival.zh-TW.srt"
    target.write_text(SAMPLE_SRT)
    media_stall.stall()

    async def scenario():
        async with asgi_client() as client:
            sync = asyncio.create_task(client.post("/sync", json={"path": str(library.movie)}))
            assert await media_folder_is_stuck(media_stall), "the sync never reached the media folder"

            try:                                    # longer than any page ever waited
                await asyncio.wait_for(asyncio.shield(sync), 2 * MEDIA_WAIT_SECONDS)
                raise AssertionError("the legacy sync answered while the media folder was stalled")
            except TimeoutError:
                pass
            assert not sync.done(), "the legacy sync gave up on the media folder"

            media_stall.release()
            return await asyncio.wait_for(sync, REQUEST_DEADLINE_SECONDS)

    response = run_scenario(scenario())

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "started", body
    assert sync_progress(library.client, body["job_id"])["status"] == "done"
    assert ffsubsync == [["ffsubsync", str(library.movie / "Arrival.en.srt"),
                          "-i", str(target), "-o", str(target)]]


def test_the_backend_answers_while_the_legacy_flows_wait_for_the_media_folder(media_stall, library):
    """Story 17: /translate reads the media folder to work out what to queue, and
    the legacy queue monitor picks up a path queued at the Gemini limit. Both
    read and write the media folder for as long as they need, and only they wait:
    /config, the job list, the model list and a poster keep answering, and both
    finish when the folder answers again.

    Since ADR 0008 the request itself only lists the folder - the translating is a job
    like any other - so the test runs the queue once the request has answered, and the
    movie is translated by the runner rather than by a background task of the request.

    The queue monitor runs in the app lifespan, which the ASGI transport does not
    start, so the test drives one pass of it (`run_next_queued_job`, the function
    its loop calls each pass) as a task on the same event loop, as the job tests
    do for the job worker."""
    target = library.movie / "Arrival.zh-TW.srt"
    main.add_to_queue(str(library.show))             # queued at the Gemini limit
    media_stall.stall()

    async def scenario():
        async with asgi_client() as client:
            # The request is held on the folder listing it needs to name its jobs, so a
            # /translate stuck on the media folder shows up as a request task still pending.
            translate = asyncio.create_task(client.post("/translate", json={"path": str(library.movie)}))
            queued = asyncio.create_task(main.run_next_queued_job())

            await backend_answers_while(client, media_stall, translate)

            media_stall.release()
            response = await asyncio.wait_for(translate, REQUEST_DEADLINE_SECONDS)
            assert response.status_code == 200, response.text
            assert response.json()["status"] == "processing_async", response.json()
            await asyncio.wait_for(queued, REQUEST_DEADLINE_SECONDS)
            await asyncio.wait_for(main.run_next_job(), REQUEST_DEADLINE_SECONDS)

    run_scenario(scenario())

    assert target.read_text() != SAMPLE_SRT, "the requested movie never translated"
    assert [s.text for s in pysubs2.load(str(target))] == ["zh-TW: Hello", "zh-TW: Goodbye"]
    episode = library.show / "S01E01.zh-TW.srt"
    assert [s.text for s in pysubs2.load(str(episode))] == ["zh-TW: Hello", "zh-TW: Goodbye"]
    assert main.pop_from_queue() is None, "the queued path is still in the legacy queue"


def test_every_legacy_flow_waits_for_the_media_folder_while_the_backend_answers(media_stall, library,
                                                                                ffsubsync):
    """/sync, /translate and one pass of the legacy queue monitor all
    reach the media folder. Each of them waits there, and only it waits: the
    backend answers every other request, and after the folder answers each flow
    gives its usual answer."""
    target = library.movie / "Arrival.zh-TW.srt"
    target.write_text(SAMPLE_SRT)
    main.add_to_queue(str(library.show))
    media_stall.stall()

    async def scenario():
        async with asgi_client() as client:
            flows = {"sync": asyncio.create_task(client.post("/sync", json={"path": str(library.movie)})),
                     "translate": asyncio.create_task(client.post("/translate",
                                                                  json={"path": str(library.movie)})),
                     "legacy queue": asyncio.create_task(main.run_next_queued_job())}

            assert await media_folder_is_stuck(media_stall), "no legacy flow reached the media folder"
            response = await request_within(client, "GET", "/config")
            assert response.status_code == 200, response.text
            assert all(not flow.done() for flow in flows.values()), \
                [name for name, flow in flows.items() if flow.done()]

            media_stall.release()
            answers = {name: await asyncio.wait_for(flow, REQUEST_DEADLINE_SECONDS)
                       for name, flow in flows.items() if name != "legacy queue"}
            await asyncio.wait_for(flows["legacy queue"], REQUEST_DEADLINE_SECONDS)
            return answers

    answers = run_scenario(scenario())

    assert answers["sync"].json()["status"] == "started", answers["sync"].text
    job_id = answers["sync"].json()["job_id"]
    assert sync_progress(library.client, job_id)["status"] == "done"
    assert ["ffsubsync", str(library.movie / "Arrival.en.srt"), "-i", str(target), "-o", str(target)] \
        in ffsubsync, "the /sync flow never reached ffsubsync"
    assert answers["translate"].json()["status"] == "processing_async"
    assert [s.text for s in pysubs2.load(str(library.show / "S01E01.zh-TW.srt"))] == \
        ["zh-TW: Hello", "zh-TW: Goodbye"], "the queued path never translated"
    assert main.pop_from_queue() is None, "the queued path is still in the legacy queue"


def test_a_translate_request_waits_for_the_media_folder_when_it_reads_and_writes_the_subtitles(
        media_stall, library):
    """A translation reads the English subtitle and writes the translated one, and
    the legacy queue monitor does the same for a queued path. Both are media-folder
    file access, and neither may run on the event loop, where it would hold the
    other endpoints with it.

    `stall(checks=False)` holds the subtitle opens and leaves the folder listing
    answering, so the two flows are sitting on the subtitles. A flow that only
    listed the folder would answer here - which is why the /translate request itself
    is not the flow watched any more: since ADR 0008 it lists the folder and answers,
    and the job it queued is what reads and writes the subtitles."""
    target = library.movie / "Arrival.zh-TW.srt"
    main.add_to_queue(str(library.show))
    media_stall.stall(checks=False)

    async def scenario():
        async with asgi_client() as client:
            response = await request_within(client, "POST", "/translate",
                                            json={"path": str(library.movie)})
            assert response.json()["status"] == "processing_async", response.text
            translating = asyncio.create_task(main.run_next_job())
            queued = asyncio.create_task(main.run_next_queued_job())
            await backend_answers_while(client, media_stall, translating)
            media_stall.release()
            await asyncio.wait_for(translating, REQUEST_DEADLINE_SECONDS)
            await asyncio.wait_for(queued, REQUEST_DEADLINE_SECONDS)

    run_scenario(scenario())

    assert [s.text for s in pysubs2.load(str(target))] == ["zh-TW: Hello", "zh-TW: Goodbye"]
    episode = library.show / "S01E01.zh-TW.srt"
    assert [s.text for s in pysubs2.load(str(episode))] == ["zh-TW: Hello", "zh-TW: Goodbye"]
    assert main.pop_from_queue() is None, "the queued path is still in the legacy queue"
