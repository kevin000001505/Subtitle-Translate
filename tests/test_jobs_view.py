"""One list of every job the backend knows about, and what an operator can do to one (ADR 0008).

Three things are pinned here:

- a translation Bazarr asks for is a job like any other. It is in `GET /jobs`, it says it came
  through the API rather than from the page, and the file it names is the file it translates.
- a job can be stopped. A queued one is taken out of the queue; a running one is asked, stops
  between chunks and leaves no subtitle behind, which is the whole reason the stop is cooperative.
- a finished job can be run again, overwriting what the first run wrote.

The view itself - the words and the buttons an operator sees - is pinned at the end, through the
same seam tests/test_panel_copy.py uses: the real `frontend/app.js` run under node by
tests/frontend/jobs_check.js, with the job rows this file's own API tests say the backend answers.
"""
import asyncio
import os
import shutil
import subprocess

import pytest

import main
import translate_gemma
import conftest
from conftest import SAMPLE_SRT


def jobs_of(client) -> list:
    return client.get("/jobs").json()["jobs"]


def translate(client, path, **fields):
    return client.post("/translate", json={"path": str(path), **fields})


# ---------- a job Bazarr started is a job in the list ----------

def test_a_translation_bazarr_asked_for_is_in_the_job_list(library):
    """The gap this closes: the hook posted to /translate, the work ran in a background task, and
    the page showed nothing at all while it ran."""
    response = translate(library.client, library.movie / "Arrival.en.srt")

    assert response.json()["status"] == "processing_async", response.text
    jobs = jobs_of(library.client)
    assert [(j["op"], j["status"], j["origin"], j["target_lang"]) for j in jobs] == \
        [("translate", "queued", "api", "zh-TW")]
    assert jobs[0]["video_path"] == str(library.movie / "Arrival.mkv"), \
        "the job names the video, so it sits with the library's own rows for this title"
    assert jobs[0]["params"]["source_path"] == str(library.movie / "Arrival.en.srt")


def test_a_job_the_page_queued_says_it_came_from_the_page(library):
    library.client.post("/jobs", json={"server": "jellyfin", "items": [{"kind": "movie", "id": "m1"}]})

    assert [j["origin"] for j in jobs_of(library.client)] == ["library"]


def test_a_bazarr_job_and_a_page_job_for_one_title_translate_it_once(library, llama):
    """Two rows, one translation. They are not the same job - the page names a model and a
    request takes the default, which can differ - so neither is dropped as a duplicate of the
    other; the second to run finds the file the first wrote and skips, as any job does."""
    library.client.post("/jobs", json={"server": "jellyfin", "items": [{"kind": "movie", "id": "m1"}]})
    translate(library.client, library.movie / "Arrival.en.srt")

    asyncio.run(main.run_next_job())
    asyncio.run(main.run_next_job())

    assert sorted(j["status"] for j in jobs_of(library.client)) == ["done", "skipped"]


def test_a_posted_subtitle_with_no_video_beside_it_is_the_job_itself(media, llama):
    (media / "Movie.en.srt").write_text(SAMPLE_SRT)
    client = conftest.TestClient(main.app)

    translate(client, media / "Movie.en.srt")

    job = jobs_of(client)[0]
    assert job["video_path"] == str(media / "Movie.en.srt")


def test_a_path_that_names_nothing_to_translate_queues_nothing(media, llama):
    (media / "Movie.cht.srt").write_text(SAMPLE_SRT)
    client = conftest.TestClient(main.app)

    response = translate(client, media / "Movie.cht.srt")

    assert response.json()["status"] == "nothing_to_translate", response.text
    assert jobs_of(client) == []


def test_a_bazarr_translation_never_enters_the_legacy_queue(media, llama):
    """The legacy `job_queue` table is drained by the hourly monitor and filled by nothing: every
    request is a job now, including one that arrives while Gemini's daily limit is used up."""
    (media / "Movie.en.srt").write_text(SAMPLE_SRT)
    client = conftest.TestClient(main.app)

    translate(client, media / "Movie.en.srt")

    assert main.pop_from_queue() is None


# ---------- the source language is recorded as the job finds it ----------

def test_a_job_records_the_language_it_translated_out_of(library, llama):
    library.client.post("/jobs", json={"server": "jellyfin", "items": [{"kind": "movie", "id": "m1"}]})
    assert jobs_of(library.client)[0]["source_lang"] is None, "no source is known before the job runs"

    asyncio.run(main.run_next_job())

    job = jobs_of(library.client)[0]
    assert (job["source_lang"], job["target_lang"], job["status"]) == ("en", "zh-TW", "done")


def test_a_job_translating_a_japanese_subtitle_records_japanese(library, llama):
    (library.movie / "Arrival.en.srt").unlink()
    (library.movie / "Arrival.ja.srt").write_text(SAMPLE_SRT)

    translate(library.client, library.movie / "Arrival.ja.srt")
    asyncio.run(main.run_next_job())

    job = jobs_of(library.client)[0]
    assert (job["source_lang"], job["status"]) == ("ja", "done")
    assert (library.movie / "Arrival.zh-TW.srt").exists()


# ---------- the queue says what is waiting, and where ----------

def test_the_queue_says_what_each_waiting_job_is_waiting_behind(library):
    library.client.post("/jobs", json={"server": "jellyfin",
                                       "items": [{"kind": "movie", "id": "m1"},
                                                 {"kind": "show", "id": "s1"}]})

    positions = [(j["title"], j["queue_position"]) for j in jobs_of(library.client)]

    assert positions == [("Arrival", 1), ("Severance S01E01", 2), ("Severance S01E02", 3)]


def test_a_finished_job_has_no_place_in_the_queue(library, llama):
    library.client.post("/jobs", json={"server": "jellyfin", "items": [{"kind": "movie", "id": "m1"}]})
    asyncio.run(main.run_next_job())

    assert jobs_of(library.client)[0]["queue_position"] is None


# ---------- stopping a job ----------

def test_a_queued_job_is_taken_out_of_the_queue(library):
    library.client.post("/jobs", json={"server": "jellyfin",
                                       "items": [{"kind": "movie", "id": "m1"},
                                                 {"kind": "episode", "id": "e1", "show_id": "s1"}]})
    first = jobs_of(library.client)[0]["id"]

    response = library.client.delete(f"/jobs/{first}")

    assert response.json() == {"status": "removed"}
    assert [(j["title"], j["queue_position"]) for j in jobs_of(library.client)] == [("Severance S01E01", 1)]


def test_a_running_job_is_asked_to_stop_rather_than_killed(library):
    library.client.post("/jobs", json={"server": "jellyfin", "items": [{"kind": "movie", "id": "m1"}]})
    running = main.jobs.claim_next(main.DB_FILE)

    response = library.client.delete(f"/jobs/{running['id']}")

    assert response.json() == {"status": "stopping"}
    assert main.jobs.cancel_requested(main.DB_FILE, running["id"]) is True
    assert jobs_of(library.client)[0]["status"] == "running", "it keeps running until it reads the flag"


def test_a_running_sync_job_cannot_be_stopped_partway(library):
    library.client.post("/jobs", json={"server": "jellyfin", "op": "sync",
                                       "items": [{"kind": "movie", "id": "m1"}]})
    running = main.jobs.claim_next(main.DB_FILE)

    response = library.client.delete(f"/jobs/{running['id']}")

    assert response.status_code == 409
    assert "cannot be stopped" in response.json()["detail"]


def test_a_finished_job_has_nothing_to_stop(library, llama):
    library.client.post("/jobs", json={"server": "jellyfin", "items": [{"kind": "movie", "id": "m1"}]})
    asyncio.run(main.run_next_job())
    finished = jobs_of(library.client)[0]["id"]

    assert library.client.delete(f"/jobs/{finished}").status_code == 409


def test_stopping_a_job_that_is_not_there_is_a_404(library):
    assert library.client.delete("/jobs/404").status_code == 404


def stop_when_the_model_is_first_asked(llama, monkeypatch):
    """Press Stop at the model's first request, which is the one point in a run where "while it
    was translating" is a definite time.

    The press and the run meet through the job row's flag: `DELETE /jobs/{id}` sets it, the runner
    reads it between chunks. This sets the same flag the endpoint sets, from inside the first
    request; what the endpoint itself does to the flag is pinned above."""
    def post(url, **kwargs):
        for job in main.jobs.recent(main.DB_FILE):
            if job["status"] == "running":
                main.jobs.request_cancel(main.DB_FILE, job["id"])
        return llama.post(url, **kwargs)

    monkeypatch.setattr(translate_gemma.requests, "post", post)


def test_a_running_translate_job_stopped_midway_saves_nothing(library, llama, monkeypatch,
                                                              one_request_per_paragraph):
    """What a cancelled job leaves on disk: nothing it would not have left before it started. The
    save is one step at the very end of a run, so a run that gives up never half-writes a file -
    the next job sees the title exactly as this one found it."""
    library.client.post("/jobs", json={"server": "jellyfin", "items": [{"kind": "movie", "id": "m1"}]})
    stop_when_the_model_is_first_asked(llama, monkeypatch)

    asyncio.run(main.run_next_job())

    job = jobs_of(library.client)[0]
    assert job["status"] == "cancelled", job
    assert job["message"].startswith("Stopped after") and job["message"].endswith("nothing was saved")
    assert sorted(p.name for p in library.movie.iterdir()) == ["Arrival.en.srt", "Arrival.mkv"], \
        "a cancelled job left a file behind"


def test_a_cancelled_job_leaves_the_title_as_it_was_for_the_next_job(library, llama, monkeypatch,
                                                                     one_request_per_paragraph):
    """The point of saving nothing: the title is still missing its subtitle, so the job that runs
    next translates it instead of skipping it as already done."""
    library.client.post("/jobs", json={"server": "jellyfin", "items": [{"kind": "movie", "id": "m1"}]})
    stop_when_the_model_is_first_asked(llama, monkeypatch)
    asyncio.run(main.run_next_job())

    cancelled = jobs_of(library.client)[0]["id"]
    again = library.client.post(f"/jobs/{cancelled}/rerun").json()
    monkeypatch.setattr(translate_gemma.requests, "post", llama.post)   # nobody presses Stop this time
    asyncio.run(main.run_next_job())

    assert again["created"] is True
    assert (library.movie / "Arrival.zh-TW.srt").exists()


# ---------- running a job again ----------

def test_a_finished_job_is_queued_again_with_the_same_settings(library, llama):
    library.client.post("/jobs", json={"server": "jellyfin", "model": "qwen3-14b",
                                       "items": [{"kind": "movie", "id": "m1"}]})
    asyncio.run(main.run_next_job())
    finished = jobs_of(library.client)[0]

    body = library.client.post(f"/jobs/{finished['id']}/rerun").json()

    assert body["created"] is True
    again = body["job"]
    assert (again["op"], again["video_path"], again["target_lang"], again["model"], again["status"]) == \
        ("translate", finished["video_path"], "zh-TW", "qwen3-14b", "queued")
    assert again["params"]["rerun_of"] == finished["id"]
    assert again["origin"] == finished["origin"]


def test_a_rerun_overwrites_what_the_first_run_wrote(library, llama):
    """Without this the rerun is a no-op: the file the first run wrote is exactly what the skip
    check looks for, so the job would report `skipped` and change nothing."""
    library.client.post("/jobs", json={"server": "jellyfin", "items": [{"kind": "movie", "id": "m1"}]})
    asyncio.run(main.run_next_job())
    (library.movie / "Arrival.zh-TW.srt").write_text("stale")

    library.client.post(f"/jobs/{jobs_of(library.client)[0]['id']}/rerun")
    asyncio.run(main.run_next_job())

    assert jobs_of(library.client)[0]["status"] == "done"
    assert (library.movie / "Arrival.zh-TW.srt").read_text() != "stale"


def test_a_job_bazarr_started_can_be_run_again(library, llama):
    translate(library.client, library.movie / "Arrival.en.srt")
    asyncio.run(main.run_next_job())
    finished = jobs_of(library.client)[0]

    body = library.client.post(f"/jobs/{finished['id']}/rerun").json()

    assert body["job"]["origin"] == "api"
    assert body["job"]["params"]["source_path"] == str(library.movie / "Arrival.en.srt"), \
        "the rerun translates the file the request named, as the first run did"


def test_pressing_rerun_twice_queues_one_job(library, llama):
    library.client.post("/jobs", json={"server": "jellyfin", "items": [{"kind": "movie", "id": "m1"}]})
    asyncio.run(main.run_next_job())
    finished = jobs_of(library.client)[0]["id"]

    first = library.client.post(f"/jobs/{finished}/rerun").json()
    second = library.client.post(f"/jobs/{finished}/rerun").json()

    assert (first["created"], second["created"]) == (True, False)
    assert first["job"]["id"] == second["job"]["id"]


def test_a_job_that_is_still_queued_is_not_rerun(library):
    library.client.post("/jobs", json={"server": "jellyfin", "items": [{"kind": "movie", "id": "m1"}]})
    queued = jobs_of(library.client)[0]["id"]

    response = library.client.post(f"/jobs/{queued}/rerun")

    assert response.status_code == 409
    assert "has not finished" in response.json()["detail"]


def test_a_benchmark_job_is_not_rerun_on_its_own(library, llama, monkeypatch):
    """A benchmark job's figures belong to the run that owns them, so one job of a finished run is
    not repeated into it; the run is started again as a run."""
    main.jobs.add(main.DB_FILE, op="benchmark", video_path="/media/x.mkv", target_lang="zh-TW",
                  params={"run_id": 1})
    job = main.jobs.claim_next(main.DB_FILE)
    main.jobs.update(main.DB_FILE, job["id"], status="done")

    response = library.client.post(f"/jobs/{job['id']}/rerun")

    assert response.status_code == 409


def test_rerunning_a_job_that_is_not_there_is_a_404(library):
    assert library.client.post("/jobs/404/rerun").status_code == 404


# ---------- what the view shows (frontend/app.js under node) ----------

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECK = os.path.join(ROOT, "tests", "frontend", "jobs_check.js")


def view(scenario: str) -> list:
    """The jobs panel after one `GET /jobs`: the words and buttons in it, then the requests a
    press of one of those buttons made, each under its own `# ` heading."""
    result = subprocess.run(["node", CHECK, scenario], capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 0, result.stderr
    return result.stdout.splitlines()


def section(lines: list, name: str) -> list:
    out, inside = [], False
    for line in lines:
        if line.startswith("# "):
            if inside:
                break
            inside = line[2:].split(" ")[0] == name
            continue
        if inside:
            out.append(line)
    return out


def words(lines: list) -> list:
    return [line[len("text "):] for line in lines if line.startswith("text ")]


def buttons(lines: list) -> list:
    return [line[len("button "):].split(" title=")[0] for line in lines if line.startswith("button ")]


@needs_node
def test_the_view_lists_every_job_whoever_started_it():
    shown = words(section(view("mixed-queue"), "jobs"))

    assert "Arrival" in shown and "S01E09.mkv" in shown
    assert "Library" in shown and "API" in shown


@needs_node
def test_the_view_names_both_languages_once_the_source_is_known():
    shown = words(section(view("mixed-queue"), "jobs"))

    assert "Translate en → zh-TW with translatemgemma" in shown
    assert "Translate to zh-TW with translatemgemma" in shown, \
        "a job that has not found its source yet says only where it is going"


@needs_node
def test_the_view_says_where_a_waiting_job_is_in_the_queue():
    assert "1st in the queue" in words(section(view("mixed-queue"), "jobs"))


@needs_node
def test_the_view_offers_the_one_action_each_job_has():
    assert buttons(section(view("mixed-queue"), "jobs")) == \
        ["Stop disabled=false", "Remove disabled=false", "Rerun disabled=false", "Rerun disabled=false"]


@needs_node
def test_a_running_job_that_cannot_be_stopped_offers_nothing():
    assert buttons(section(view("a-running-sync-job"), "jobs")) == []


@needs_node
def test_a_job_already_stopping_says_so_and_cannot_be_asked_twice():
    assert buttons(section(view("a-job-already-stopping"), "jobs")) == ["Stopping… disabled=true"]


@needs_node
def test_pressing_stop_asks_the_backend_to_stop_that_job():
    sent = section(view("stop-a-running-job"), "sent")

    assert sent[0] == "DELETE /jobs/7"
    assert "GET /jobs" in sent, "the list is read again, so the row says what happened"


@needs_node
def test_pressing_remove_takes_that_job_out_of_the_queue():
    assert section(view("remove-a-queued-job"), "sent")[0] == "DELETE /jobs/8"


@needs_node
def test_pressing_rerun_queues_the_same_job_again():
    lines = view("rerun-a-finished-job")

    assert section(lines, "sent")[0] == "POST /jobs/6/rerun"
    assert "# toast Queued again as job 11" in lines
