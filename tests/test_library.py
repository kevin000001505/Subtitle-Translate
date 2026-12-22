import asyncio

import pysubs2
from fastapi.testclient import TestClient

import jobs
import main
from media_servers import configured_servers

from conftest import (ARRIVAL, chunk_lines, JELLYFIN_EPISODES, SAMPLE_SRT, SEVERANCE_S01E01,
                      SEVERANCE_S01E02, badges_of, episodes_with_streams, jellyfin_subtitle_stream,
                      seasons_of, titles_with_streams)


def statuses(lib, lang="zh-TW"):
    """The library page's cards for this language: name, badge, count."""
    return badges_of(lib.client.get(f"/library/jellyfin?lang={lang}"))


def show_page(lib, show_id="s1", lang="zh-TW") -> list:
    """One show page's seasons for this language: season number, then its episodes."""
    return seasons_of(lib.client.get(f"/library/jellyfin/shows/{show_id}?lang={lang}").json())


def episode_badges(lib, show_id="s1", lang="zh-TW") -> list:
    """One show page's episodes, flat: (season, number, badge)."""
    return [(season, number, status)
            for season, episodes in show_page(lib, show_id, lang) for number, status in episodes]


def queue(lib, **body):
    return lib.client.post("/jobs", json={"server": "jellyfin", **body}).json()


def jellyfin_title_lookups(lib) -> int:
    """How many title and episode listings this Jellyfin fake has answered so far."""
    return len([c for c in lib.http.calls if c["method"] == "GET" and c["path"] == "/Items"])


def run_all():
    while asyncio.run(main.run_next_job()):
        pass


def test_the_library_lists_posters_and_subtitle_status(library):
    titles = library.client.get("/library/jellyfin").json()["titles"]

    assert [(t["name"], t["kind"], t["year"], t["poster"]) for t in titles] == [
        ("Arrival", "movie", 2016, "/poster/jellyfin/m1"),
        ("Elsewhere", "movie", 2020, "/poster/jellyfin/m2"),
        ("Severance", "show", 2022, "/poster/jellyfin/s1"),
    ]
    assert statuses(library) == {"Arrival": ("missing", None, None),
                                 "Elsewhere": ("unmapped", None, None),
                                 "Severance": ("missing", 0, 2)}


def test_the_path_map_warning_counts_only_files_in_movies_and_shows_libraries(library, caplog):
    """Only Elsewhere is a Movies-library file the path map misses. The
    placeholder files in the Discover library are not in the library at all."""
    library.client.get("/library/jellyfin")

    assert "1 file(s) are outside JELLYFIN_PATH_MAP" in caplog.text
    assert "Elsewhere.mkv" in caplog.text
    assert "/data/JellyBridge/Discover" not in caplog.text


def test_a_box_set_inside_a_movies_or_shows_library_is_not_listed_as_a_title(library, caplog):
    """With "group movies into collections" on, Jellyfin answers the Movies
    library with BoxSet items even though the request asks for
    IncludeItemTypes=Movie, and the Shows library the same way. A box set is not
    a title: it has no subtitle to translate, and its path is a folder in
    Jellyfin's config, so listing it would add a false "unmapped" card and a
    false file in the path-map warning."""
    titles = library.client.get("/library/jellyfin").json()["titles"]

    assert [(t["id"], t["name"]) for t in titles] == [
        ("m1", "Arrival"), ("m2", "Elsewhere"), ("s1", "Severance")]
    assert "Collection" not in caplog.text
    assert "1 file(s) are outside JELLYFIN_PATH_MAP" in caplog.text


def test_badges_follow_the_sidecars_in_the_servers_listing_and_the_language(library):
    """The badge follows the language the viewer picked: Jellyfin lists a zh-TW
    sidecar for the movie and for one episode, and no ja one."""
    titles_with_streams(library.http, "m1", jellyfin_subtitle_stream(f"{ARRIVAL}.zh-TW.srt", lang="zho"))
    episodes_with_streams(library.http, "e1", jellyfin_subtitle_stream(f"{SEVERANCE_S01E01}.zh-TW.srt", lang="zho"))

    assert statuses(library)["Arrival"][0] == "done"
    assert statuses(library)["Severance"] == ("partial", 1, 2)
    assert statuses(library, "ja")["Arrival"][0] == "missing"


def test_a_title_whose_only_sidecar_is_this_services_ai_translation_is_done(library):
    """ADR 0005: a translate job writes `<video>.<lang>.srt`, and once Jellyfin lists that file
    the title is done, just as it is for a plain `<video>.<lang>.srt`."""
    titles_with_streams(library.http, "m1", jellyfin_subtitle_stream(f"{ARRIVAL}.zh-TW.srt", lang="zh-tw"))
    episodes_with_streams(library.http, "e1",
                          jellyfin_subtitle_stream(f"{SEVERANCE_S01E01}.zh-TW.srt", lang="zh-tw"))

    assert statuses(library)["Arrival"][0] == "done"
    assert statuses(library)["Severance"] == ("partial", 1, 2)
    assert statuses(library, "ja")["Arrival"][0] == "missing"


def episodes_outside_the_path_map():
    """The Severance episodes, their files moved outside JELLYFIN_PATH_MAP."""
    return {"Items": [dict(e, Path=e["Path"].replace("/data/media", "/data/JellyBridge"))
                      for e in JELLYFIN_EPISODES["Items"] if "Path" in e]}


def test_a_show_card_counts_its_episodes_and_prefers_running(library):
    """A queued episode makes the show card running, and the card still counts
    only its available episodes: S01E01 has its sidecar, S01E02 is queued, the
    virtual episode is not counted at all."""
    episodes_with_streams(library.http, "e1", jellyfin_subtitle_stream(f"{SEVERANCE_S01E01}.zh-TW.srt", lang="zho"))
    queue(library, items=[{"kind": "episode", "id": "e2", "show_id": "s1"}])

    assert statuses(library)["Severance"] == ("running", 1, 2)


def test_a_show_card_is_done_when_every_available_episode_is_done(library):
    """The episode with no file is not available, so it keeps the count at 2 of 2."""
    episodes_with_streams(library.http, "e1", jellyfin_subtitle_stream(f"{SEVERANCE_S01E01}.zh-TW.srt", lang="zho"))
    episodes_with_streams(library.http, "e2", jellyfin_subtitle_stream(f"{SEVERANCE_S01E02}.zh-TW.srt", lang="chi"))

    assert statuses(library)["Severance"] == ("done", 2, 2)


def test_a_show_card_names_a_server_path_when_it_is_unmapped(library):
    """Every Severance episode sits outside the path map: the card is unmapped
    and names one episode's server path, as the movie card does."""
    library.http.episode_items = episodes_outside_the_path_map()

    titles = {t["name"]: t for t in library.client.get("/library/jellyfin").json()["titles"]}

    assert titles["Severance"]["status"] == "unmapped"
    assert titles["Severance"]["server_path"] == "/data/JellyBridge/TV/Severance/S01E01.mkv"


def test_a_show_whose_episodes_have_no_files_is_unavailable(library):
    """Only a virtual episode is left in the Shows library: no episode is
    available, so the card is unavailable and counts nothing."""
    library.http.episode_items = {"Items": [
        {"Id": "e3", "Name": "Unaired", "Type": "Episode", "SeriesId": "s1",
         "ParentIndexNumber": 2, "IndexNumber": 1, "LocationType": "Virtual",
         "ParentId": "lib-shows"}]}

    assert statuses(library)["Severance"] == ("unavailable", 0, 0)


def test_a_movie_shows_done_when_jellyfin_lists_its_sidecar(library):
    """No file check: the badge comes from the external subtitle file Jellyfin
    reported with the title. Nothing in this test wrote one.

    Jellyfin normalises language tags - it labels this zh-TW sidecar `zho` - so
    the stream's path is the evidence, never its Language field."""
    titles_with_streams(library.http, "m1", jellyfin_subtitle_stream(f"{ARRIVAL}.zh-TW.srt", lang="zho"))

    assert statuses(library)["Arrival"][0] == "done"


def test_an_episode_sidecar_counts_on_its_show_card(library):
    """One episode of two has the sidecar Jellyfin listed for it: the card is
    partial and counts 1 of 2, as it did when the count came from file checks.

    Jellyfin labels the sidecar `zho` here: the count follows the path, not the
    language tag."""
    episodes_with_streams(library.http, "e1", jellyfin_subtitle_stream(f"{SEVERANCE_S01E01}.zh-TW.srt", lang="zho"))

    assert statuses(library)["Severance"] == ("partial", 1, 2)


def test_a_subtitle_track_inside_the_video_does_not_make_a_movie_done(library):
    """A subtitle inside the video file is not a sidecar this backend wrote.

    The `Arrival.zh-TW.srt` file is on the media folder here, and Jellyfin lists
    the same subtitle as a track inside the video with no file of its own: a badge
    that read the folder would say done, and a badge that reads the listing says
    missing."""
    (library.movie / "Arrival.zh-TW.srt").write_text(SAMPLE_SRT)
    titles_with_streams(library.http, "m1", jellyfin_subtitle_stream(f"{ARRIVAL}.zh-TW.srt",
                                                                     lang="chi", external=False, codec="subrip"))

    assert statuses(library)["Arrival"][0] == "missing"


def test_the_source_language_sidecar_is_not_the_chosen_language(library):
    """Jellyfin lists the `.en.srt` this backend translates from, like any other
    sidecar. It never answers a zh-TW badge.

    The en badge is the evidence that this listing really carries that file: with
    nothing listed, every language answers missing, and the zh-TW assertion alone
    would pass for the wrong reason."""
    assert badges_of(library.client.get("/library/jellyfin?lang=en"))["Arrival"][0] == "done"
    assert statuses(library)["Arrival"][0] == "missing"


def test_a_sidecar_for_another_language_does_not_count_for_the_chosen_one(library):
    """The Japanese sidecar makes the ja badge done and leaves the zh-TW badge
    missing: the match is against the sidecar of the chosen language."""
    titles_with_streams(library.http, "m1", jellyfin_subtitle_stream(f"{ARRIVAL}.ja.srt", lang="jpn"))

    assert statuses(library, "ja")["Arrival"][0] == "done"
    assert statuses(library)["Arrival"][0] == "missing"


def test_an_external_subtitle_stream_no_path_map_rule_covers_does_not_count(library):
    """Jellyfin lists a zh-TW sidecar under a path this backend cannot open. The
    path map maps it to nothing, so it is not this movie's sidecar."""
    titles_with_streams(library.http, "m1", jellyfin_subtitle_stream(
        "/data/JellyBridge/Movies/Arrival (2016)/Arrival.zh-TW.srt", lang="zho"))

    assert statuses(library)["Arrival"][0] == "missing"


def test_a_subtitle_another_tool_left_next_to_the_video_shows_done_once_jellyfin_lists_it(library):
    """No job of this backend's wrote the Korean sidecar; Jellyfin scanned it. The
    badge says done without looking at the folder, so nobody translates it twice.

    The file is not under the test media folder at all: only the server's listing
    says it is there."""
    assert not (library.movie / "Arrival.ko.srt").exists()
    titles_with_streams(library.http, "m1", jellyfin_subtitle_stream(f"{ARRIVAL}.ko.srt", lang="kor"))

    assert statuses(library, "ko")["Arrival"][0] == "done"


def test_a_finished_translate_job_marks_the_movie_done_before_jellyfin_rescans(library):
    """The job finished, and Jellyfin has not rescanned the movie: its listing still
    names no zh-TW sidecar. The job queue's own record makes the badge done, so the
    viewer is not told to translate a movie they just translated."""
    assert statuses(library)["Arrival"][0] == "missing"      # Jellyfin lists no zh-TW stream

    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert statuses(library)["Arrival"][0] == "done"


def test_a_translate_job_that_skipped_an_existing_sidecar_marks_the_movie_done(library):
    """The sidecar was already on the media folder, so the job skipped and changed
    nothing - and Jellyfin never listed that file either. The viewer has the
    subtitle, so the badge says done whichever way the file got there."""
    (library.movie / "Arrival.zh-TW.srt").write_text("keep me")

    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert library.client.get("/jobs").json()["jobs"][0]["status"] == "skipped"
    assert statuses(library)["Arrival"][0] == "done"


def test_a_finished_translate_job_counts_on_the_show_card_and_the_show_page(library):
    """The episode's job finished, and Jellyfin has not rescanned it: neither listing
    names a zh-TW sidecar for that episode. The sidecar the job wrote is removed from
    the media folder, so nothing but the job queue can answer done. Both pages answer
    from it: the card counts 1 of 2 episodes done, and the show page reads that episode
    done. Clearing the finished jobs ends the record, and both pages answer missing
    again."""
    queue(library, items=[{"kind": "episode", "id": "e1", "show_id": "s1"}])
    run_all()
    (library.show / "S01E01.zh-TW.srt").unlink()      # nothing but the job queue can answer done

    assert statuses(library)["Severance"] == ("partial", 1, 2)
    assert episode_badges(library) == [(1, 1, "done"), (1, 2, "missing"), (2, 1, "unavailable")]

    library.client.delete("/jobs/finished")

    assert statuses(library)["Severance"] == ("missing", 0, 2)
    assert episode_badges(library) == [(1, 1, "missing"), (1, 2, "missing"), (2, 1, "unavailable")]


def test_a_queued_or_running_job_shows_running_ahead_of_a_finished_one(library):
    """The movie is translated for zh-TW, and a second job for the same title and
    language is queued on another model: the badge says running, not done. On the
    show, the finished episode still counts as done while a queued episode keeps the
    card running. The two language badges answer separately: the queued ja job makes
    the movie running for ja, and leaves the show - whose finished and queued jobs
    are all zh-TW - missing for ja."""
    queue(library, items=[{"kind": "movie", "id": "m1"}, {"kind": "episode", "id": "e1", "show_id": "s1"}])
    run_all()
    queue(library, model="qwen3-14b", items=[{"kind": "movie", "id": "m1"}])
    queue(library, items=[{"kind": "episode", "id": "e2", "show_id": "s1"}])
    queue(library, lang="ja", items=[{"kind": "movie", "id": "m1"}])

    assert statuses(library)["Arrival"][0] == "running"
    assert statuses(library)["Severance"] == ("running", 1, 2)
    assert episode_badges(library) == [(1, 1, "done"), (1, 2, "running"), (2, 1, "unavailable")]
    assert statuses(library, "ja")["Arrival"][0] == "running"
    assert statuses(library, "ja")["Severance"] == ("missing", 0, 2)


def test_a_finished_shift_job_stays_in_the_job_list_and_marks_no_badge_done(library):
    """Stories 4, 10: the queue no longer runs shift jobs, but the shift jobs a user
    already finished stay in the job list until the user clears finished jobs, and
    they are still not translations: the badge stays missing."""
    (library.movie / "Arrival.zh-TW.srt").write_text(SAMPLE_SRT)      # what that job acted on
    job, _ = jobs.add(main.DB_FILE, op="shift", video_path=str(library.movie / "Arrival.mkv"),
                      target_lang="zh-TW", title="Arrival", server="jellyfin", item_id="m1",
                      params={"offset_ms": 1000})
    jobs.update(main.DB_FILE, job["id"], status="done", progress=100, message="Shifted +1000 ms")

    listed = library.client.get("/jobs").json()["jobs"]
    assert [(j["op"], j["title"], j["status"], j["message"]) for j in listed] == \
        [("shift", "Arrival", "done", "Shifted +1000 ms")]
    assert statuses(library)["Arrival"][0] == "missing"


def test_only_translate_jobs_mark_a_badge_done(library, ffsubsync):
    """A finished sync job acts on the same video and language as a translate job
    would, and it did not translate anything. The sidecar is on the media folder,
    but the library page reads the listing, which names no ja sidecar, and this job
    is not a translation: the badge stays missing."""
    (library.movie / "Arrival.ja.srt").write_text(SAMPLE_SRT)

    queue(library, op="sync", lang="ja", items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert [j["status"] for j in library.client.get("/jobs").json()["jobs"]] == ["done"]
    assert statuses(library, "ja")["Arrival"][0] == "missing"


def test_a_failed_translate_job_does_not_mark_the_movie_done(library):
    """The job is a translate job, and it finished, but it failed: no sidecar was
    saved, so the movie is not translated. A badge that read every job that left the
    active set would answer done and hide the movie from the viewer until somebody
    clears the finished jobs."""
    (library.movie / "Arrival.mkv").unlink()      # no video to translate, so the job fails
    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert library.client.get("/jobs").json()["jobs"][0]["status"] == "failed"
    assert statuses(library)["Arrival"][0] == "missing"


def test_a_job_finished_after_the_first_load_shows_done_on_a_repeat_load(library):
    """The listings are cached for LIBRARY_TTL_SECONDS, and a cached listing must not
    hide a translation that finished after it was filled: the job queue's record is
    read per request, next to the cache, so the repeat load answers done and asks
    Jellyfin for nothing new."""
    assert statuses(library)["Arrival"][0] == "missing"       # this load fills the library cache
    lookups = jellyfin_title_lookups(library)

    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert statuses(library)["Arrival"][0] == "done"
    assert jellyfin_title_lookups(library) == lookups


def test_the_badge_falls_back_to_jellyfin_once_the_finished_jobs_are_cleared(library):
    """The job queue's record carries the badge only until Jellyfin has rescanned,
    which the refresh after the job asked for. Once the finished jobs are cleared, the
    listing decides again: missing while Jellyfin names no zh-TW sidecar for the
    movie, done once it names one."""
    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()
    assert statuses(library)["Arrival"][0] == "done"          # the job queue's record

    library.client.delete("/jobs/finished")
    assert statuses(library)["Arrival"][0] == "missing"       # Jellyfin still lists none

    titles_with_streams(library.http, "m1", jellyfin_subtitle_stream(f"{ARRIVAL}.zh-TW.srt", lang="zho"))
    assert badges_of(library.client.get("/library/jellyfin?refresh=true"))["Arrival"][0] == "done"


def test_switching_the_language_changes_the_badges_without_a_new_server_lookup(library):
    """The listings carry the subtitle paths, and the library cache holds them with
    the rest of the listing: a language switch re-answers the badges out of the
    cache and asks Jellyfin nothing new."""
    titles_with_streams(library.http, "m1", jellyfin_subtitle_stream(f"{ARRIVAL}.zh-TW.srt", lang="zho"))
    assert statuses(library)["Arrival"][0] == "done"

    calls = len(library.http.calls)
    assert statuses(library, "ja")["Arrival"][0] == "missing"
    assert len(library.http.calls) == calls


def test_the_library_page_answers_502_naming_jellyfin_when_jellyfin_answers_an_error(library):
    """An unreachable Jellyfin is still a Jellyfin error: the page names the media
    server, and never the media folder, because it reads no file."""
    library.http.routes[("GET", "/Library/VirtualFolders")] = 500

    response = library.client.get("/library/jellyfin")

    assert response.status_code == 502
    assert "Jellyfin" in response.json()["detail"]


def test_posters_come_through_the_backend_without_the_key(library):
    response = library.client.get("/poster/jellyfin/m1")

    assert response.content == b"poster-bytes"
    assert "secret-key" not in library.client.get("/library/jellyfin").text


def test_an_unconfigured_server_is_reported(library):
    assert library.client.get("/library/plex").status_code == 404


def test_a_stale_plex_url_configures_no_server(monkeypatch):
    """An operator whose .env still sets PLEX_URL gets a backend that starts
    normally and ignores it: /config lists no server, and /library/plex answers
    404 like any server that was never configured."""
    monkeypatch.setattr(main, "SERVERS",
                        configured_servers({"PLEX_URL": "http://plex:32400", "PLEX_TOKEN": "tok"}))
    client = TestClient(main.app)

    assert client.get("/config").json()["servers"] == []
    assert client.get("/library/plex").status_code == 404


def test_queued_movie_is_translated_and_refreshed_in_the_server(library):
    assert queue(library, items=[{"kind": "movie", "id": "m1"}])["created"] == 1
    assert statuses(library)["Arrival"][0] == "running"

    run_all()

    assert (library.movie / "Arrival.zh-TW.srt").exists()
    job = library.client.get("/jobs").json()["jobs"][0]
    assert (job["status"], job["progress"], job["title"]) == ("done", 100, "Arrival")
    assert ("POST", "/Items/m1/Refresh") in [(c["method"], c["path"]) for c in library.http.calls]


def test_a_translate_job_skips_a_title_that_already_has_its_translation(library, llama):
    """The written file counts as done (ADR 0007): a second translate job for the title writes
    nothing and leaves the translation it found as it was."""
    (library.movie / "Arrival.zh-TW.srt").write_text("keep me")

    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    job = library.client.get("/jobs").json()["jobs"][0]
    assert (job["status"], job["message"]) == ("skipped", "Arrival.zh-TW.srt already exists")
    assert (library.movie / "Arrival.zh-TW.srt").read_text() == "keep me"


def test_a_translate_job_that_skipped_still_refreshes_the_item_in_jellyfin(library):
    """The sidecar was already on the media folder, so the job wrote nothing. Jellyfin
    has never seen that file, so the item still needs the refresh a done job asks
    for - otherwise the badge would have nothing to fall back to once the finished
    jobs are cleared."""
    (library.movie / "Arrival.zh-TW.srt").write_text("keep me")

    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert library.client.get("/jobs").json()["jobs"][0]["status"] == "skipped"
    assert ("POST", "/Items/m1/Refresh") in [(c["method"], c["path"]) for c in library.http.calls]


def test_a_job_that_wrote_nothing_asks_jellyfin_for_no_rescan(library, ffsubsync):
    """No zh-TW sidecar exists, so the sync job skips and changes nothing: the item
    needs no rescan. A translate job that skips is the other case - there a sidecar
    really is on the media folder, and Jellyfin may never have listed it."""
    queue(library, op="sync", items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert library.client.get("/jobs").json()["jobs"][0]["status"] == "skipped"
    assert not ffsubsync, "a sync job that skipped still aligned something"
    assert ("POST", "/Items/m1/Refresh") not in [(c["method"], c["path"]) for c in library.http.calls]


def test_the_same_movie_is_not_queued_twice(library):
    queue(library, items=[{"kind": "movie", "id": "m1"}])

    assert queue(library, items=[{"kind": "movie", "id": "m1"}]) == \
        {"created": 0, "already_queued": 1, "unavailable": [], "unmapped": []}


def test_a_show_expands_to_one_job_per_episode_with_a_file(library):
    result = queue(library, lang="ja", items=[{"kind": "show", "id": "s1"}])

    assert result == {"created": 2, "already_queued": 0, "unavailable": ["Severance S02E01"], "unmapped": []}
    run_all()
    assert (library.show / "S01E01.ja.srt").exists() and (library.show / "S01E02.ja.srt").exists()


def test_a_single_episode_can_be_queued(library):
    queue(library, items=[{"kind": "episode", "id": "e2", "show_id": "s1"}])
    run_all()

    assert [p.name for p in sorted(library.show.glob("*.zh-TW.srt"))] == ["S01E02.zh-TW.srt"]


def test_an_existing_subtitle_is_skipped_unless_overwrite(library, llama):
    """There is one file now, so overwrite overwrites it (ADR 0007). Under ADR 0005 a job wrote
    its own `(AI)` file and left a plain `zh-TW.srt` from another tool untouched; that distinction
    is gone with the second name, and overwrite means what it says."""
    (library.movie / "Arrival.zh-TW.srt").write_text("keep me")
    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()
    assert (library.movie / "Arrival.zh-TW.srt").read_text() == "keep me"
    assert library.client.get("/jobs").json()["jobs"][0]["status"] == "skipped"

    queue(library, overwrite=True, items=[{"kind": "movie", "id": "m1"}])
    run_all()
    assert "zh-TW: Hello" in (library.movie / "Arrival.zh-TW.srt").read_text()


def test_the_chosen_model_translates_with_no_gemini_fallback(library, llama, gemini):
    llama.status_code = 500
    queue(library, model="qwen3-14b", items=[{"kind": "movie", "id": "m1"}])
    run_all()

    job = library.client.get("/jobs").json()["jobs"][0]
    assert job["status"] == "failed" and "qwen3-14b" in job["message"]
    assert {r["json"]["model"] for r in llama.requests} == {"qwen3-14b"}
    assert gemini.prompts == []


def test_a_failed_job_does_not_stop_the_next(library):
    (library.movie / "Arrival.mkv").unlink()
    queue(library, items=[{"kind": "movie", "id": "m1"}, {"kind": "episode", "id": "e1", "show_id": "s1"}])
    run_all()

    assert [j["status"] for j in library.client.get("/jobs").json()["jobs"]] == ["done", "failed"]


def test_gemini_jobs_wait_while_the_daily_limit_is_used(library, gemini, monkeypatch):
    monkeypatch.setattr(main, "get_calls_last_24h", lambda: main.DAILY_LIMIT)
    queue(library, backend="gemini", model="gemini-2.5-flash-lite", items=[{"kind": "movie", "id": "m1"}])
    queue(library, items=[{"kind": "episode", "id": "e1", "show_id": "s1"}])

    run_all()

    assert {j["title"]: j["status"] for j in library.client.get("/jobs").json()["jobs"]} == {
        "Arrival": "queued", "Severance S01E01": "done"}


def test_a_job_running_at_restart_is_marked_failed(library):
    queue(library, items=[{"kind": "movie", "id": "m1"}])
    jobs.claim_next(main.DB_FILE)

    jobs.init(main.DB_FILE)

    job = library.client.get("/jobs").json()["jobs"][0]
    assert (job["status"], job["message"]) == ("failed", "Interrupted by a restart")


def test_a_shift_job_queued_before_the_upgrade_is_marked_failed_when_the_queue_starts(library):
    """Story 3: a shift job queued before Shift timing was removed cannot run - the
    job runner table has no runner for it. It never reaches the worker: the job queue
    marks every queued shift job failed when it starts, so the translate job queued
    behind them runs as usual."""
    # No request can queue a shift job any more. The only way to get one is the row
    # an earlier version wrote, for a movie and for an episode, each with the item id
    # that version queued it under.
    for path, title, lang, item_id in ((library.movie / "Arrival.mkv", "Arrival", "zh-TW", "m1"),
                                       (library.show / "S01E01.mkv", "Severance S01E01", "ko", "e1")):
        jobs.add(main.DB_FILE, op="shift", video_path=str(path), target_lang=lang,
                 title=title, server="jellyfin", item_id=item_id, params={"offset_ms": 1000})
    queue(library, items=[{"kind": "movie", "id": "m1"}])

    jobs.init(main.DB_FILE)          # the job queue starts

    assert sorted((j["op"], j["title"], j["status"], j["message"])
                  for j in library.client.get("/jobs").json()["jobs"]) == [
        ("shift", "Arrival", "failed", "Shift timing was removed"),
        ("shift", "Severance S01E01", "failed", "Shift timing was removed"),
        ("translate", "Arrival", "queued", "")]

    run_all()

    finished = {(j["op"], j["title"]): (j["status"], j["message"])
                for j in library.client.get("/jobs").json()["jobs"]}
    assert finished[("translate", "Arrival")] == ("done",
                                                   "Wrote Arrival.zh-TW.srt (English: existing .en.srt)")
    assert finished[("shift", "Arrival")] == ("failed", "Shift timing was removed")
    assert finished[("shift", "Severance S01E01")] == ("failed", "Shift timing was removed")
    assert [s.text for s in pysubs2.load(str(library.movie / "Arrival.zh-TW.srt"))] == \
        ["zh-TW: Hello", "zh-TW: Goodbye"]


def test_sync_jobs_act_on_the_chosen_language(library, ffsubsync):
    """Each sync job acts on the language the request named: the ja job aligns the
    ja sidecar, and the ko job finds no ko sidecar to align and says so."""
    (library.movie / "Arrival.ja.srt").write_text(SAMPLE_SRT)

    queue(library, op="sync", lang="ja", items=[{"kind": "movie", "id": "m1"}])
    queue(library, op="sync", lang="ko", items=[{"kind": "movie", "id": "m1"}])
    run_all()

    ja, en = str(library.movie / "Arrival.ja.srt"), str(library.movie / "Arrival.en.srt")
    assert ffsubsync == [["ffsubsync", en, "-i", ja, "-o", ja]]
    assert [(j["target_lang"], j["status"], j["message"]) for j in library.client.get("/jobs").json()["jobs"]] \
        == [("ko", "skipped", "No Arrival.ko.srt to sync"),
            ("ja", "done", "Synced against the English subtitle")]


def test_models_list_llama_swap_and_gemini(library, monkeypatch, gemini):
    monkeypatch.setattr(main, "list_models", lambda: [{"id": "qwen3-14b", "name": "qwen3-14b", "loaded": True}])

    body = library.client.get("/models").json()

    assert body["local"] == [{"backend": "llama-swap", "id": "qwen3-14b", "name": "qwen3-14b", "loaded": True}]
    assert body["gemini"]["id"] == "gemini-2.5-flash-lite" and body["local_error"] is None


def test_models_report_an_unreachable_llama_swap(library, monkeypatch):
    import requests

    def down():
        raise requests.ConnectionError("refused")
    monkeypatch.setattr(main, "list_models", down)

    body = library.client.get("/models").json()

    error = body["local_error"]
    assert body["local"] == [] and body["gemini"] is None
    assert "http://localhost:8080/v1/models" in error and "ConnectionError" in error


def test_models_name_the_http_status_when_llama_swap_answers_the_wrong_path(library, monkeypatch):
    import requests

    def wrong_path():
        response = requests.Response()
        response.status_code = 404
        raise requests.HTTPError("404 page not found", response=response)
    monkeypatch.setattr(main, "list_models", wrong_path)

    body = library.client.get("/models").json()

    error = body["local_error"]
    assert body["local"] == [] and "HTTP 404" in error and "/v1/models" in error


def test_config_lists_servers_and_languages(library):
    body = library.client.get("/config").json()

    assert body["servers"] == [{"name": "jellyfin", "label": "Jellyfin"}]
    assert [l["code"] for l in body["languages"]] == ["zh-TW", "zh-CN", "ja", "ko", "en"]
    assert body["default_lang"] == "zh-TW"


def test_show_page_lists_seasons_and_their_episode_badges(library):
    """The show page groups its episodes by season, each carrying its own badge.

    Jellyfin lists the zh-TW sidecar next to S01E02 and nothing next to S01E01, and
    the season 2 episode has no file at all: the same answer this page gave when
    its badges came from file checks, with no file written under the test media
    folder for it."""
    episodes_with_streams(library.http, "e2",
                          jellyfin_subtitle_stream(f"{SEVERANCE_S01E02}.zh-TW.srt", lang="zho"))

    assert show_page(library) == [(1, [(1, "missing"), (2, "done")]), (2, [(1, "unavailable")])]


def test_an_episode_sidecar_in_the_show_page_listing_shows_done(library):
    """Story 6, 15, 16: the show page reads its episode badges from the media
    server's listing, the way the library page does.

    Jellyfin lists a zh-TW sidecar next to S01E01 and nothing next to S01E02, and
    no file under the test media folder says anything about either episode: E01 is
    done, E02 is missing. Jellyfin labels the sidecar `zho`, so the badge follows
    the stream's path, never its Language field."""
    episodes_with_streams(library.http, "e1",
                          jellyfin_subtitle_stream(f"{SEVERANCE_S01E01}.zh-TW.srt", lang="zho"))
    assert not (library.show / "S01E01.zh-TW.srt").exists()

    assert episode_badges(library) == [(1, 1, "done"), (1, 2, "missing"), (2, 1, "unavailable")]


def test_a_sidecar_for_another_language_does_not_count_on_the_show_page(library):
    """The Japanese sidecar makes the ja badge done and leaves the zh-TW badge
    missing: the show page matches the sidecar of the chosen language, the same way
    a library card does."""
    episodes_with_streams(library.http, "e1", jellyfin_subtitle_stream(f"{SEVERANCE_S01E01}.ja.srt", lang="jpn"))

    assert episode_badges(library)[0] == (1, 1, "missing")
    assert episode_badges(library, lang="ja")[0] == (1, 1, "done")


def test_the_source_sidecar_is_not_the_chosen_language_on_the_show_page(library):
    """Jellyfin lists each episode's `.en.srt` — the file this backend translates
    from — like any other sidecar. It never answers a zh-TW badge.

    The en badges are the evidence that this listing really carries those files:
    with nothing listed every language answers missing, and the zh-TW assertion
    alone would pass for the wrong reason."""
    assert episode_badges(library, lang="en") == [(1, 1, "done"), (1, 2, "done"), (2, 1, "unavailable")]
    assert episode_badges(library) == [(1, 1, "missing"), (1, 2, "missing"), (2, 1, "unavailable")]


def test_a_subtitle_track_inside_the_video_does_not_make_an_episode_done_on_the_show_page(library):
    """A subtitle inside the video file is not a sidecar this backend wrote.

    The zh-TW file sits on the test media folder, and Jellyfin lists the same
    subtitle as a track inside the episode's video: a badge that read the folder
    would say done, and a badge that reads the listing says missing."""
    (library.show / "S01E01.zh-TW.srt").write_text(SAMPLE_SRT)
    episodes_with_streams(library.http, "e1",
                          jellyfin_subtitle_stream(f"{SEVERANCE_S01E01}.zh-TW.srt", lang="chi",
                                                   external=False, codec="subrip"))

    assert episode_badges(library)[0] == (1, 1, "missing")


def test_an_episode_sidecar_no_path_map_rule_covers_does_not_count_on_the_show_page(library):
    """Jellyfin lists a zh-TW sidecar under a path this backend cannot open, so it
    is not this episode's sidecar, whatever the folder holds there."""
    episodes_with_streams(library.http, "e1",
                          jellyfin_subtitle_stream("/data/JellyBridge/TV/Severance/S01E01.zh-TW.srt", lang="zho"))

    assert episode_badges(library)[0] == (1, 1, "missing")


def test_a_queued_episode_shows_running_on_the_show_page(library):
    """A job in the queue still answers running, whatever the listing says about
    sidecars: it is the work a viewer has already asked for."""
    assert queue(library, items=[{"kind": "episode", "id": "e1", "show_id": "s1"}])["created"] == 1

    assert episode_badges(library)[0] == (1, 1, "running")


def test_an_unmapped_episode_names_its_server_path_on_the_show_page(library):
    """The Expanse's only episode sits in the Discover library, so no path-map rule
    reaches its file. The page still lists the episode, says unmapped, and names the
    path Jellyfin gave it — the hint an operator needs to fix the path map."""
    episode = library.client.get("/library/jellyfin/shows/s2").json()["seasons"][0]["episodes"][0]

    assert (episode["status"], episode["server_path"]) == (
        "unmapped", "/data/JellyBridge/Discover/The Expanse (2015)/S01E01.mkv")


def test_a_show_page_names_jellyfin_when_jellyfin_has_no_such_show(library):
    """Story 18 for the show page: a show id Jellyfin does not have is a Jellyfin
    error, so the page names Jellyfin, not the media folder.

    The fake answers a one-show listing only for a show its episode items name, so
    it still expresses "no such show", and this page cannot answer an empty season
    list for a id nobody asked Jellyfin about."""
    response = library.client.get("/library/jellyfin/shows/s9")

    assert response.status_code == 502, response.text
    assert "Jellyfin" in response.json()["detail"], response.json()


def test_a_special_in_a_shows_library_is_not_listed_as_an_episode(library):
    """The Shows library holds a behind-the-scenes special with a real file. It
    is not an episode, so it never reaches the show page or a queued show."""
    seasons = library.client.get("/library/jellyfin/shows/s1").json()["seasons"]
    library.client.post("/jobs", json={"server": "jellyfin", "items": [{"kind": "show", "id": "s1"}]})

    assert [(s["season"], [e["id"] for e in s["episodes"]]) for s in seasons] == [
        (1, ["e1", "e2"]), (2, ["e3"])]
    assert [j["title"] for j in library.client.get("/jobs").json()["jobs"]] == [
        "Severance S01E01", "Severance S01E02"]


# ---- review / QA fixes ----

def test_translating_to_the_source_language_is_refused(library):
    response = library.client.post("/jobs", json={"server": "jellyfin", "lang": "en", "overwrite": True,
                                                  "items": [{"kind": "movie", "id": "m1"}]})

    assert response.status_code == 400
    assert (library.movie / "Arrival.en.srt").read_text() == SAMPLE_SRT


def test_jobs_only_accept_the_offered_languages(library):
    response = library.client.post("/jobs", json={"server": "jellyfin", "lang": "xx",
                                                  "items": [{"kind": "movie", "id": "m1"}]})
    assert response.status_code == 422


def test_an_empty_model_is_refused(library):
    response = library.client.post("/jobs", json={"server": "jellyfin", "model": "",
                                                  "items": [{"kind": "movie", "id": "m1"}]})
    assert response.status_code == 422


def test_a_path_outside_the_path_map_is_reported_as_unmapped(library):
    titles = {t["name"]: t for t in library.client.get("/library/jellyfin").json()["titles"]}

    assert titles["Elsewhere"]["status"] == "unmapped"
    assert titles["Elsewhere"]["server_path"] == "/data/JellyBridge/Elsewhere.mkv"


def test_a_failed_refresh_is_logged_and_shown(library):
    import logging
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    logging.getLogger("SubtitleAPI").addHandler(handler)
    library.http.routes[("POST", "/Items/m1/Refresh")] = 500
    try:
        queue(library, items=[{"kind": "movie", "id": "m1"}])
        run_all()
    finally:
        logging.getLogger("SubtitleAPI").removeHandler(handler)

    job = library.client.get("/jobs").json()["jobs"][0]
    assert job["status"] == "done" and "refresh failed" in job["message"]
    assert any("refresh failed" in r.getMessage() for r in records)


def test_a_partly_failed_translation_fails_and_writes_nothing(library, llama, monkeypatch, one_request_per_paragraph):
    original = llama.post
    calls = {"n": 0}

    def flaky(url, headers=None, json=None, timeout=None):
        calls["n"] += 1
        if "Goodbye" in chunk_lines(json):
            llama.status_code = 500
            try:
                return original(url, headers=headers, json=json, timeout=timeout)
            finally:
                llama.status_code = 200
        return original(url, headers=headers, json=json, timeout=timeout)
    import translate_gemma
    monkeypatch.setattr(translate_gemma.requests, "post", flaky)
    two_chunks = SAMPLE_SRT.replace("00:00:03,000 --> 00:00:04,000", "00:00:30,000 --> 00:00:31,000")
    (library.movie / "Arrival.en.srt").write_text(two_chunks)

    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    job = library.client.get("/jobs").json()["jobs"][0]
    assert job["status"] == "failed" and "1 of 2" in job["message"]
    assert not (library.movie / "Arrival.zh-TW.srt").exists()


def test_a_request_with_different_settings_is_not_dropped_as_a_duplicate(library):
    """Two jobs for one title and language are different work when their settings
    differ: a sync job aligned against the audio is not the queued sync job aligned
    against the English subtitle. Only an identical queued job counts as a duplicate."""
    assert queue(library, op="sync", priority="srt", items=[{"kind": "movie", "id": "m1"}])["created"] == 1
    assert queue(library, op="sync", priority="audio", items=[{"kind": "movie", "id": "m1"}])["created"] == 1
    assert queue(library, op="sync", priority="audio", items=[{"kind": "movie", "id": "m1"}])["already_queued"] == 1


def test_a_gemini_job_over_the_daily_limit_waits_instead_of_failing(library, gemini, monkeypatch):
    over_the_limit(monkeypatch)

    queue(library, backend="gemini", model="gemini-2.5-flash-lite", items=[{"kind": "movie", "id": "m1"}])
    asyncio.run(main.run_next_job())

    job = library.client.get("/jobs").json()["jobs"][0]
    assert job["status"] == "queued" and "daily limit" in job["message"]
    assert gemini.prompts == []
    assert asyncio.run(main.run_next_job()) is False      # it waits instead of being claimed again


def test_an_episode_without_its_show_is_refused(library):
    response = library.client.post("/jobs", json={"server": "jellyfin", "items": [{"kind": "episode", "id": "e1"}]})
    assert response.status_code == 422


def test_a_shift_job_request_is_refused(library):
    """Story 6: Shift timing is no longer a job the queue can run. A stale client
    that still asks for one learns it at the request, the same way it learns any
    other op the API does not know, and nothing is queued."""
    response = library.client.post("/jobs", json={"server": "jellyfin", "op": "shift",
                                                  "offset_ms": 1000,
                                                  "items": [{"kind": "movie", "id": "m1"}]})

    assert response.status_code == 422
    assert library.client.get("/jobs").json()["jobs"] == []


def test_the_legacy_shift_endpoint_is_gone(library):
    """Story 7: a script that still calls POST /shift fails clearly. The endpoint is
    not there any more, so it answers 404 - not an error body, and not the answer it
    used to give - and it changes no subtitle."""
    target = library.movie / "Arrival.zh-TW.srt"
    target.write_text(SAMPLE_SRT)

    response = library.client.post("/shift", json={"path": str(target), "offset_ms": 1000})

    assert response.status_code == 404
    assert [s.start for s in pysubs2.load(str(target))] == [1000, 3000]


def test_an_unreachable_server_while_queueing_is_a_502(library):
    library.http.routes[("GET", "/Shows/zz/Episodes")] = 500
    response = library.client.post("/jobs", json={"server": "jellyfin", "items": [{"kind": "show", "id": "zz"}]})
    assert response.status_code == 502


def test_progress_is_reported_while_translating(library, monkeypatch, one_request_per_paragraph):
    seen = []
    real_update = jobs.update
    monkeypatch.setattr(main.jobs, "update", lambda db, jid, **f: (seen.append(f.get("progress")), real_update(db, jid, **f)))
    two_chunks = SAMPLE_SRT.replace("00:00:03,000 --> 00:00:04,000", "00:00:30,000 --> 00:00:31,000")
    (library.movie / "Arrival.en.srt").write_text(two_chunks)

    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert 50.0 in seen


def over_the_limit(monkeypatch):
    """Enough headroom for the worker to start a Gemini job, too little for the file.

    The paragraphs are left one per request (CHUNK_TARGET_CHARS = 0): filling
    would send these one-cue paragraphs as a single chunk, well under the limit."""
    monkeypatch.setattr(main, "get_calls_last_24h", lambda: main.DAILY_LIMIT - 101)
    monkeypatch.setattr(main, "CHUNK_TARGET_CHARS", 0)
    monkeypatch.setattr(main, "get_smart_chunks", lambda subs, source_lang="en": [[(i, s)] for i, s in enumerate(subs)] * 60)


def test_library_jobs_never_enter_the_legacy_queue(library, gemini, monkeypatch):
    over_the_limit(monkeypatch)
    queue(library, backend="gemini", model="g", items=[{"kind": "movie", "id": "m1"}])
    asyncio.run(main.run_next_job())
    assert "daily limit" in library.client.get("/jobs").json()["jobs"][0]["message"]

    assert main.pop_from_queue() is None


def test_finished_jobs_can_be_cleared(library):
    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()
    queue(library, items=[{"kind": "episode", "id": "e1", "show_id": "s1"}])

    library.client.delete("/jobs/finished")

    assert [j["title"] for j in library.client.get("/jobs").json()["jobs"]] == ["Severance S01E01"]


def test_a_missing_poster_is_a_404(library):
    assert library.client.get("/poster/jellyfin/nope").status_code == 404


def test_the_library_can_be_refreshed_from_the_server(library):
    library.client.get("/library/jellyfin")
    calls = len(library.http.calls)
    library.client.get("/library/jellyfin")
    assert len(library.http.calls) == calls
    library.client.get("/library/jellyfin?refresh=true")
    assert len(library.http.calls) > calls


def test_gemini_jobs_need_a_key(library):
    response = library.client.post("/jobs", json={"server": "jellyfin", "backend": "gemini", "model": "g",
                                                  "items": [{"kind": "movie", "id": "m1"}]})
    assert response.status_code == 400


def test_no_response_carries_the_server_key(library, gemini, monkeypatch):
    monkeypatch.setattr(main, "list_models", lambda: [])
    for path in ("/config", "/models", "/library/jellyfin", "/library/jellyfin/shows/s1", "/poster/jellyfin/m1", "/jobs"):
        response = library.client.get(path)
        assert "secret-key" not in response.text and "secret-key" not in str(response.headers), path


def test_a_queued_gemini_job_whose_key_disappeared_says_so(library, gemini, monkeypatch):
    queue(library, backend="gemini", model="g", items=[{"kind": "movie", "id": "m1"}])
    monkeypatch.setattr(main, "client", None)
    run_all()

    job = library.client.get("/jobs").json()["jobs"][0]
    assert job["status"] == "failed" and "GEMINI_API_KEY" in job["message"]


def test_replies_without_any_usable_line_are_reported_as_unusable(library, llama, monkeypatch):
    llama_post = llama.post

    def no_ids(url, headers=None, json=None, timeout=None):
        response = llama_post(url, headers=headers, json=json, timeout=timeout)
        response._content = "Sorry, I cannot help with that."
        return response
    import translate_gemma
    monkeypatch.setattr(translate_gemma.requests, "post", no_ids)
    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    job = library.client.get("/jobs").json()["jobs"][0]
    assert job["status"] == "failed" and "1 of 1" in job["message"] and "no usable" in job["message"]
    assert not (library.movie / "Arrival.zh-TW.srt").exists()


def test_a_chunk_whose_reply_has_no_usable_line_fails_the_job(library, llama, monkeypatch, one_request_per_paragraph):
    import translate_gemma
    original = llama.post

    def garble_second(url, headers=None, json=None, timeout=None):
        response = original(url, headers=headers, json=json, timeout=timeout)
        if "Goodbye" in chunk_lines(json):
            response._content = "Here is your translation, enjoy!"
        return response
    monkeypatch.setattr(translate_gemma.requests, "post", garble_second)
    two_chunks = SAMPLE_SRT.replace("00:00:03,000 --> 00:00:04,000", "00:00:30,000 --> 00:00:31,000")
    (library.movie / "Arrival.en.srt").write_text(two_chunks)

    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    job = library.client.get("/jobs").json()["jobs"][0]
    assert job["status"] == "failed" and "1 of 2" in job["message"]
    assert not (library.movie / "Arrival.zh-TW.srt").exists()


def test_the_worker_refuses_a_job_that_would_overwrite_the_source(library):
    jobs.add(main.DB_FILE, op="translate", video_path=str(library.movie / "Arrival.mkv"), target_lang="en",
             title="Arrival", backend="llama-swap", model="m", overwrite=True)
    run_all()

    assert library.client.get("/jobs").json()["jobs"][0]["status"] == "failed"
    assert (library.movie / "Arrival.en.srt").read_text() == SAMPLE_SRT


def test_a_different_model_or_overwrite_is_a_new_job(library):
    assert queue(library, model="a", items=[{"kind": "movie", "id": "m1"}])["created"] == 1
    assert queue(library, model="b", items=[{"kind": "movie", "id": "m1"}])["created"] == 1
    assert queue(library, model="b", overwrite=True, items=[{"kind": "movie", "id": "m1"}])["created"] == 1
    assert queue(library, model="b", overwrite=True, items=[{"kind": "movie", "id": "m1"}])["already_queued"] == 1


def test_a_show_whose_files_are_all_unmapped_is_reported_as_unmapped(library):
    from conftest import JELLYFIN_EPISODES
    bridged = {"Items": [dict(e, Path=e["Path"].replace("/data/media", "/data/JellyBridge"))
                         for e in JELLYFIN_EPISODES["Items"] if "Path" in e]}
    library.http.routes[("GET", "/Shows/s1/Episodes")] = bridged
    library.http.episode_items = bridged

    titles = {t["name"]: t for t in library.client.get("/library/jellyfin").json()["titles"]}
    result = queue(library, items=[{"kind": "show", "id": "s1"}])

    assert titles["Severance"]["status"] == "unmapped"
    assert result["unmapped"] == ["Severance S01E01", "Severance S01E02"]


def reply_with(monkeypatch, llama, rewrite):
    """rewrite sees a whole reply, so no context lines are sent: each reply
    holds only its own chunk's lines."""
    import translate_gemma
    monkeypatch.setattr(main, "CONTEXT_LINES", 0)
    original = llama.post

    def patched(url, headers=None, json=None, timeout=None):
        response = original(url, headers=headers, json=json, timeout=timeout)
        response._content = rewrite(response._content)
        return response
    monkeypatch.setattr(translate_gemma.requests, "post", patched)


def test_a_reply_that_merges_lines_has_the_missing_line_asked_for_again(library, llama, monkeypatch):
    """A merged reply used to fail the job, because a line of the chunk had no translation.

    The lines a chunk is still missing are asked for again now (`process_single_chunk`), and a
    merge is missing a line like any other short reply, so the job finishes instead of failing.
    What that costs is in the first cue: it keeps whatever came back for it, which in a real merge
    is both speakers' words, and the second line is then translated again on its own. The reply
    that merges and the reply that stops early look the same from outside - some IDs absent - so
    nothing here can tell them apart, and a redundant first line is the better of the two against
    throwing a whole episode away."""
    reply_with(monkeypatch, llama, lambda text: text.splitlines()[0] + " (and the rest)")
    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    import pysubs2
    assert library.client.get("/jobs").json()["jobs"][0]["status"] == "done"
    saved = [s.text for s in pysubs2.load(str(library.movie / "Arrival.zh-TW.srt"))]
    assert saved == ["zh-TW: Hello (and the rest)", "zh-TW: Goodbye (and the rest)"], \
        "every cue has a translation of its own line"


def test_a_reply_numbered_from_one_fails_the_job(library, llama, monkeypatch):
    import re
    reply_with(monkeypatch, llama, lambda text: re.sub(r"\[(\d+)\]", lambda m: f"[{int(m.group(1)) + 1}]", text))
    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert library.client.get("/jobs").json()["jobs"][0]["status"] == "failed"
    assert not (library.movie / "Arrival.zh-TW.srt").exists()


def test_a_reply_with_ids_from_outside_the_chunk_never_overwrites_other_lines(media, llama, monkeypatch, one_request_per_paragraph):
    # Two chunks (a gap over 2 s): chunk 1's reply, applied last, also claims chunk 0's line.
    reply_with(monkeypatch, llama, lambda text: text + "\n[0] hijacked" if "[1]" in text else text)
    two_chunks = SAMPLE_SRT.replace("00:00:03,000 --> 00:00:04,000", "00:00:30,000 --> 00:00:31,000")
    (media / "Movie.en.srt").write_text(two_chunks)

    asyncio.run(main.process_movie(str(media)))

    import pysubs2
    assert [s.text for s in pysubs2.load(str(media / "Movie.zh-TW.srt"))] == ["zh-TW: Hello", "zh-TW: Goodbye"]


def test_a_subtitle_with_an_empty_cue_translates(library, llama, monkeypatch):
    reply_with(monkeypatch, llama, lambda text: text.replace("[1] zh-TW: ", "[1] "))   # echoes the empty cue as "[1] "
    with_empty = """1
00:00:01,000 --> 00:00:02,000
Hello

2
00:00:02,500 --> 00:00:03,000


3
00:00:03,500 --> 00:00:04,000
Goodbye
"""
    (library.movie / "Arrival.en.srt").write_text(with_empty)
    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert library.client.get("/jobs").json()["jobs"][0]["status"] == "done"


def test_the_model_list_does_not_wait_for_media_server_lookups(library, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    busy = ThreadPoolExecutor(max_workers=1)
    busy.shutdown()                       # any lookup sent here fails at once
    monkeypatch.setattr(main, "LOOKUP_POOL", busy)
    monkeypatch.setattr(main, "list_models", lambda: [{"id": "m", "name": "m", "loaded": False}])

    assert library.client.get("/models").json()["local"][0]["id"] == "m"


def test_a_mostly_unanswered_job_names_the_model(library, llama, monkeypatch, one_request_per_paragraph):
    import translate_gemma
    original = llama.post

    def answer_first_only(url, headers=None, json=None, timeout=None):
        if "Goodbye" in chunk_lines(json):
            llama.status_code = 500
            try:
                return original(url, headers=headers, json=json, timeout=timeout)
            finally:
                llama.status_code = 200
        return original(url, headers=headers, json=json, timeout=timeout)
    monkeypatch.setattr(translate_gemma.requests, "post", answer_first_only)
    two_chunks = SAMPLE_SRT.replace("00:00:03,000 --> 00:00:04,000", "00:00:30,000 --> 00:00:31,000")
    (library.movie / "Arrival.en.srt").write_text(two_chunks)

    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert "did not answer 1 of 2" in library.client.get("/jobs").json()["jobs"][0]["message"]


def test_a_bad_language_in_a_library_url_is_a_422(library):
    assert library.client.get("/library/jellyfin?lang=1").status_code == 422
    assert library.client.get("/library/jellyfin/shows/s1?lang=x1").status_code == 422


def test_a_model_that_never_answers_is_named_as_unreachable(library, llama):
    llama.status_code = 500
    queue(library, model="qwen3-14b", items=[{"kind": "movie", "id": "m1"}])
    run_all()

    message = library.client.get("/jobs").json()["jobs"][0]["message"]
    assert "did not answer" in message and "qwen3-14b" in message


THREE_CUES_WITH_EMPTY = """1
00:00:01,000 --> 00:00:02,000
Alpha

2
00:00:02,500 --> 00:00:03,000


3
00:00:03,500 --> 00:00:04,000
Bravo
"""


def test_a_blank_translation_of_a_real_line_fails_the_job(library, llama, monkeypatch):
    reply_with(monkeypatch, llama, lambda text: text.replace("zh-TW: Goodbye", ""))
    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert library.client.get("/jobs").json()["jobs"][0]["status"] == "failed"
    assert not (library.movie / "Arrival.zh-TW.srt").exists()


def test_a_reply_that_leaves_out_empty_cues_still_translates(library, llama, monkeypatch):
    import re
    reply_with(monkeypatch, llama, lambda text: re.sub(r"\[1\] zh-TW: \n?", "", text))
    (library.movie / "Arrival.en.srt").write_text(THREE_CUES_WITH_EMPTY)
    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    import pysubs2
    assert library.client.get("/jobs").json()["jobs"][0]["status"] == "done"
    assert [s.text for s in pysubs2.load(str(library.movie / "Arrival.zh-TW.srt"))] == \
        ["zh-TW: Alpha", "zh-TW: Bravo"], "the empty cue is in no chunk, so it is in no saved file"


def test_unanswered_and_unusable_chunks_are_both_reported(library, llama, monkeypatch, one_request_per_paragraph):
    import translate_gemma
    original = llama.post
    three = "".join(f"{i + 1}\n00:{i:02d}:00,000 --> 00:{i:02d}:01,000\nLine {i}\n\n" for i in range(3))
    (library.movie / "Arrival.en.srt").write_text(three)

    def mixed(url, headers=None, json=None, timeout=None):
        batch = chunk_lines(json)
        if "Line 1" in batch:
            llama.status_code = 500
            try:
                return original(url, headers=headers, json=json, timeout=timeout)
            finally:
                llama.status_code = 200
        response = original(url, headers=headers, json=json, timeout=timeout)
        if "Line 2" in batch:
            response._content = "no ids here"
        return response
    monkeypatch.setattr(translate_gemma.requests, "post", mixed)
    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    message = library.client.get("/jobs").json()["jobs"][0]["message"]
    assert "did not answer 1 of 3" in message and "1 of 3 chunks came back" in message


def test_gemini_jobs_held_back_by_the_limit_say_why(library, gemini, monkeypatch):
    monkeypatch.setattr(main, "get_calls_last_24h", lambda: main.DAILY_LIMIT)
    queue(library, backend="gemini", model="g", items=[{"kind": "movie", "id": "m1"}])
    asyncio.run(main.run_next_job())

    job = library.client.get("/jobs").json()["jobs"][0]
    assert job["status"] == "queued" and "daily limit" in job["message"]


def test_a_styling_only_cue_may_be_left_out(library, llama, monkeypatch):
    import re
    reply_with(monkeypatch, llama, lambda text: re.sub(r"\[1\][^\n]*\n?", "", text))
    (library.movie / "Arrival.en.srt").write_text(THREE_CUES_WITH_EMPTY.replace("\n\n\n3", "\n<i></i>\n\n3"))
    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert library.client.get("/jobs").json()["jobs"][0]["status"] == "done"


def test_a_model_that_echoes_the_english_fails_the_job(library, llama, monkeypatch):
    reply_with(monkeypatch, llama, lambda text: text.replace("zh-TW: ", ""))
    (library.movie / "Arrival.zh-TW.srt").write_text("good translation")
    queue(library, overwrite=True, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    job = library.client.get("/jobs").json()["jobs"][0]
    assert job["status"] == "failed" and "English unchanged" in job["message"]
    assert (library.movie / "Arrival.zh-TW.srt").read_text() == "good translation"


def test_an_empty_cue_is_in_no_chunk_and_gives_no_negative_count(library, llama, monkeypatch, one_request_per_paragraph):
    """An empty cue is in no chunk at all (`main.is_translatable`), so this file's one real line is
    its one request and the counts the message is built from stay coherent.

    What this guards is a negative count. The empty cue used to be a chunk of its own, and a chunk
    holding nothing translatable that went unanswered could print "-1" in the job's message. No such
    chunk is made now, so the case cannot arise rather than being handled. An unanswered chunk
    counted beside an unusable one is `test_unanswered_and_unusable_chunks_are_both_reported`."""
    import translate_gemma
    original = llama.post
    blank_then_line = "1\n00:00:01,000 --> 00:00:02,000\n\n\n2\n00:00:30,000 --> 00:00:31,000\nHello\n"
    (library.movie / "Arrival.en.srt").write_text(blank_then_line)

    def unusable(url, headers=None, json=None, timeout=None):
        assert "Hello" in chunk_lines(json), "the empty cue was sent as a request of its own"
        response = original(url, headers=headers, json=json, timeout=timeout)
        response._content = "no ids"
        return response
    monkeypatch.setattr(translate_gemma.requests, "post", unusable)
    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    message = library.client.get("/jobs").json()["jobs"][0]["message"]
    assert "-1" not in message and "1 of 1 chunks came back with missing" in message
    assert "did not answer" not in message          # every chunk was answered, just not usably


def test_the_waiting_note_clears_when_the_limit_does(library, gemini, monkeypatch):
    used = {"calls": main.DAILY_LIMIT}
    monkeypatch.setattr(main, "get_calls_last_24h", lambda: used["calls"])
    queue(library, backend="gemini", model="g", items=[{"kind": "movie", "id": "m1"}])
    asyncio.run(main.run_next_job())
    assert "daily limit" in library.client.get("/jobs").json()["jobs"][0]["message"]

    used["calls"] = 0
    monkeypatch.setattr(main.jobs, "claim_next", lambda db, skip=(): None)   # still behind other work
    asyncio.run(main.run_next_job())

    assert library.client.get("/jobs").json()["jobs"][0]["message"] == ""


def test_the_waiting_note_never_replaces_another_message(library):
    job, _ = jobs.add(main.DB_FILE, op="translate", video_path="/v.mkv", target_lang="ja", backend="gemini", model="g")
    jobs.update(main.DB_FILE, job["id"], message="Interrupted by a restart")

    jobs.note_waiting(main.DB_FILE, "gemini", "Waiting for Gemini's daily limit", True)
    jobs.note_waiting(main.DB_FILE, "gemini", "Waiting for Gemini's daily limit", False)

    assert jobs.get(main.DB_FILE, job["id"])["message"] == "Interrupted by a restart"


def test_a_lone_cue_that_stays_the_same_in_translation_is_fine(library, llama, monkeypatch):
    # A short line that reads the same in Chinese is a chunk of its own here, and one unchanged cue
    # is not an echoed file.
    reply_with(monkeypatch, llama, lambda text: text.replace("zh-TW: OK", "OK"))
    (library.movie / "Arrival.en.srt").write_text(
        "1\n00:00:01,000 --> 00:00:02,000\nHello\n\n2\n00:00:30,000 --> 00:00:31,000\nOK\n")
    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    import pysubs2
    assert library.client.get("/jobs").json()["jobs"][0]["status"] == "done"
    assert [s.text for s in pysubs2.load(str(library.movie / "Arrival.zh-TW.srt"))] == ["zh-TW: Hello", "OK"]


def test_a_music_note_cue_is_left_out_of_the_saved_file(library, llama):
    """A cue with no letters in it is in no chunk, and so in no saved file.

    It costs the file its music marks, which is the price of the rule that drops typesetting: in
    the 86 EIGHTY-SIX S01E12 dialogue track 1282 of the 4152 held-back cues carry no ASS override
    tag at all and are still single letters of a sign, so nothing in a cue's text separates a mark
    worth keeping from a fragment that would flicker over the dialogue."""
    (library.movie / "Arrival.en.srt").write_text(
        "1\n00:00:01,000 --> 00:00:02,000\nHello\n\n2\n00:00:30,000 --> 00:00:31,000\n♪\n")
    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    import pysubs2
    assert library.client.get("/jobs").json()["jobs"][0]["status"] == "done"
    assert [s.text for s in pysubs2.load(str(library.movie / "Arrival.zh-TW.srt"))] == ["zh-TW: Hello"]


def test_a_file_with_no_visible_text_is_not_reported_as_echoed(library):
    (library.movie / "Arrival.en.srt").write_text("1\n00:00:01,000 --> 00:00:02,000\n<i></i>\n")
    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert "unchanged" not in library.client.get("/jobs").json()["jobs"][0]["message"]


def test_a_model_that_echoes_most_of_the_file_fails_the_job(library, llama, monkeypatch, one_request_per_paragraph):
    many = "".join(f"{i + 1}\n00:{i:02d}:00,000 --> 00:{i:02d}:01,000\nLine {i}\n\n" for i in range(20))
    (library.movie / "Arrival.en.srt").write_text(many)
    reply_with(monkeypatch, llama, lambda text: text if "Line 0" in text else text.replace("zh-TW: ", ""))
    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    job = library.client.get("/jobs").json()["jobs"][0]
    assert job["status"] == "failed" and "unchanged" in job["message"]
    assert not (library.movie / "Arrival.zh-TW.srt").exists()


def test_a_file_with_a_small_majority_echoed_still_fails(library, llama, monkeypatch, one_request_per_paragraph):
    many = "".join(f"{i + 1}\n00:{i:02d}:00,000 --> 00:{i:02d}:01,000\nLine {i}\n\n" for i in range(20))
    (library.movie / "Arrival.en.srt").write_text(many)
    keep = {f"Line {i}" for i in range(9)}          # 9 translated, 11 echoed
    reply_with(monkeypatch, llama,
               lambda text: text if any(k + "\n" in text + "\n" for k in keep) else text.replace("zh-TW: ", ""))
    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert "unchanged" in library.client.get("/jobs").json()["jobs"][0]["message"]


def test_a_short_mostly_music_file_translates(library, llama, monkeypatch):
    (library.movie / "Arrival.en.srt").write_text(
        "1\n00:00:01,000 --> 00:00:02,000\n♪\n\n2\n00:00:10,000 --> 00:00:11,000\n♪\n\n"
        "3\n00:00:20,000 --> 00:00:21,000\nHi\n")
    reply_with(monkeypatch, llama, lambda text: text.replace("zh-TW: ♪", "♪"))
    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert library.client.get("/jobs").json()["jobs"][0]["status"] == "done"


def test_failed_chunks_are_reported_ahead_of_an_echo(library, llama, monkeypatch, one_request_per_paragraph):
    many = "".join(f"{i + 1}\n00:{i:02d}:00,000 --> 00:{i:02d}:01,000\nLine {i}\n\n" for i in range(6))
    (library.movie / "Arrival.en.srt").write_text(many)
    reply_with(monkeypatch, llama,
               lambda text: "no ids" if "Line 0" in text else text.replace("zh-TW: ", ""))
    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    message = library.client.get("/jobs").json()["jobs"][0]["message"]
    assert "1 of 6 chunks came back" in message


def test_a_file_with_exactly_half_unchanged_translates(library, llama, monkeypatch, one_request_per_paragraph):
    many = "".join(f"{i + 1}\n00:{i:02d}:00,000 --> 00:{i:02d}:01,000\nLine {i}\n\n" for i in range(6))
    (library.movie / "Arrival.en.srt").write_text(many)
    reply_with(monkeypatch, llama,
               lambda text: text.replace("zh-TW: ", "") if any(f"Line {i}" in text for i in (0, 1, 2)) else text)
    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert library.client.get("/jobs").json()["jobs"][0]["status"] == "done"
