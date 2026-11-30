"""OpenSubtitles as the English source of a translate job, and the fallback to extraction.

Seam (#47): the job worker plus the job record, and the fake OpenSubtitles at HTTP. Every test
queues a job through the library fixture, runs the worker, then reads the job record, the files in
the title's folder, and what the fake was asked for. No test looks at how the HTTP client is
called, or at how ffmpeg is called."""

import logging
import re
import stat

import jobs
import pysubs2
import main
from conftest import opensubtitles_result
from test_library import queue, run_all

SEARCHING = "Searching OpenSubtitles for an English subtitle"
EXTRACTING = "Extracting the English subtitle from the video"

# The filters every OpenSubtitles search this backend makes carries.
SEARCH_FILTERS = {"languages": "en", "ai_translated": "exclude", "machine_translated": "exclude"}


def job_view(lib) -> tuple:
    """The queue's newest finished job, as a viewer sees it: (status, message).

    The queue lists the job it finished last first, so a test that runs two jobs reads
    `finished_jobs` instead."""
    job = lib.client.get("/jobs").json()["jobs"][0]
    return job["status"], job["message"]


def folder_view(folder) -> list:
    """What the title's folder holds: its file names."""
    return sorted(p.name for p in folder.iterdir())


def subtitle_texts(folder, name) -> list:
    """The lines of a subtitle file in the title's folder, as they read on screen."""
    return [cue.text for cue in pysubs2.load(str(folder / name))]


def job_updates(monkeypatch) -> list:
    """Every update the job worker writes to the job record, in order, as the fields it wrote."""
    seen = []
    real_update = jobs.update
    monkeypatch.setattr(main.jobs, "update",
                        lambda db, jid, **fields: (seen.append(fields), real_update(db, jid, **fields)))
    return seen


def messages_of(seen) -> list:
    """The messages a running job showed, in order."""
    return [fields["message"] for fields in seen if "message" in fields]


def filters_of(search) -> dict:
    """The language and translation filters one recorded search carried."""
    return {key: search.get(key) for key in SEARCH_FILTERS}


def a_large_video_with_no_en_srt(library, make_mkv) -> None:
    """A real video of at least 128 KB - so OpenSubtitles can hash it - and no `.en.srt` next to it."""
    (library.movie / "Arrival.en.srt").unlink()
    make_mkv(library.movie / "Arrival.mkv", large=True)


def a_second_title_with_no_en_srt(library, make_mkv) -> None:
    """Another title a job can run on, so a test can watch one process run two jobs."""
    (library.show / "S01E01.en.srt").unlink()
    make_mkv(library.show / "S01E01.mkv", large=True)


def warnings_about(caplog, needle) -> list:
    """What the backend warned about: the warning records that mention `needle`."""
    return [record.getMessage() for record in caplog.records
            if record.levelno >= logging.WARNING and needle in record.getMessage()]


def finished_jobs(lib) -> list:
    """Every job the queue finished, as a viewer sees it: (status, message), in a fixed order.

    The queue itself lists the job it finished last first, so the pairs are sorted here: a test that
    cares about which job ran first reads the messages, not this list's order."""
    return sorted((job["status"], job["message"]) for job in lib.client.get("/jobs").json()["jobs"])


def test_a_job_downloads_the_subtitle_made_for_this_exact_file(library, make_mkv, opensubtitles):
    a_large_video_with_no_en_srt(library, make_mkv)

    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert job_view(library) == ("done", "Wrote Arrival.zh-TW.srt (English: OpenSubtitles hash match)")
    assert subtitle_texts(library.movie, "Arrival.en.srt") == ["Downloaded hello", "Downloaded goodbye"]
    assert folder_view(library.movie) == ["Arrival.en.srt", "Arrival.mkv", "Arrival.zh-TW.srt"]

    # The downloaded file belongs to the title like every other saved subtitle: the video's owner,
    # and the mode this backend gives every subtitle it saves.
    en, video = library.movie / "Arrival.en.srt", library.movie / "Arrival.mkv"
    assert (en.stat().st_uid, en.stat().st_gid) == (video.stat().st_uid, video.stat().st_gid)
    assert stat.S_IMODE(en.stat().st_mode) == 0o644


def test_a_hash_match_needs_no_extraction_and_leaves_no_partial(library, make_mkv, opensubtitles, monkeypatch):
    a_large_video_with_no_en_srt(library, make_mkv)

    seen = job_updates(monkeypatch)
    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert [m for m in messages_of(seen) if m.startswith(EXTRACTING)] == [], "the job extracted anyway"
    assert ".partial" not in "".join(folder_view(library.movie))
    assert opensubtitles.downloaded == [101]


def test_the_job_searches_opensubtitles_for_this_exact_file_in_english(library, make_mkv, opensubtitles):
    a_large_video_with_no_en_srt(library, make_mkv)

    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    search = opensubtitles.searches[0]
    assert re.fullmatch(r"[0-9a-f]{16}", search.get("moviehash", "")), "no file-hash search was made"
    assert search["languages"] == "en"
    assert "query" not in search, "the hash search also asked for a title match"


def test_a_job_says_it_is_searching_opensubtitles(library, make_mkv, opensubtitles, monkeypatch):
    a_large_video_with_no_en_srt(library, make_mkv)

    seen = job_updates(monkeypatch)
    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    messages = messages_of(seen)
    assert SEARCHING in messages
    cleared = next((i for i, m in enumerate(messages) if m == ""), None)
    progress = next((i for i, fields in enumerate(seen) if "progress" in fields), None)
    assert cleared is not None and progress is not None
    assert cleared < progress, "the job still showed the search while it translated"


def test_a_job_uses_the_best_match_for_its_title_when_nothing_was_made_for_this_file(library, make_mkv,
                                                                                      opensubtitles):
    a_large_video_with_no_en_srt(library, make_mkv)
    opensubtitles.title_match_only()

    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert job_view(library) == ("done", "Wrote Arrival.zh-TW.srt (English: OpenSubtitles title match)")
    assert subtitle_texts(library.movie, "Arrival.en.srt") == ["Downloaded hello", "Downloaded goodbye"]
    assert folder_view(library.movie) == ["Arrival.en.srt", "Arrival.mkv", "Arrival.zh-TW.srt"]
    assert opensubtitles.title_searches[0].get("query") == "Arrival", "no title search with the file name"


def test_a_show_episode_is_searched_by_its_episode_file_name(library, make_mkv, opensubtitles):
    """The episode name is what OpenSubtitles reads the show and SxxEyy out of, so a job sends it
    unchanged."""
    (library.show / "S01E01.en.srt").unlink()
    make_mkv(library.show / "S01E01.mkv", large=True)
    opensubtitles.title_match_only()

    queue(library, items=[{"kind": "episode", "id": "e1", "show_id": "s1"}])
    run_all()

    assert opensubtitles.title_searches[0].get("query") == "S01E01"
    assert job_view(library) == ("done", "Wrote S01E01.zh-TW.srt (English: OpenSubtitles title match)")


def test_the_hash_match_with_the_most_downloads_is_the_one_used(library, make_mkv, opensubtitles):
    a_large_video_with_no_en_srt(library, make_mkv)
    opensubtitles.hash_results = [opensubtitles_result(file_id=101, download_count=3),
                                  opensubtitles_result(file_id=202, download_count=900)]

    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert opensubtitles.downloaded == [202]


def it_fell_back_to_extraction(library) -> None:
    """What every OpenSubtitles failure looks like to the user: the job still finished by
    extracting, the folder holds a real `.en.srt`, and no partial is left behind."""
    assert job_view(library) == ("done", "Wrote Arrival.zh-TW.srt (English: extracted from the video)")
    assert subtitle_texts(library.movie, "Arrival.en.srt") == ["Hello", "Goodbye"]
    assert folder_view(library.movie) == ["Arrival.en.srt", "Arrival.mkv", "Arrival.zh-TW.srt"]


def test_a_job_extracts_when_opensubtitles_has_no_results(library, make_mkv, opensubtitles):
    a_large_video_with_no_en_srt(library, make_mkv)
    opensubtitles.no_results()

    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    it_fell_back_to_extraction(library)


def test_a_job_extracts_when_the_download_quota_is_used_up(library, make_mkv, opensubtitles):
    a_large_video_with_no_en_srt(library, make_mkv)
    opensubtitles.quota_error()

    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    it_fell_back_to_extraction(library)
    assert opensubtitles.downloaded == [101], "the job did not even try the download it had a match for"


def test_a_job_extracts_when_opensubtitles_is_unreachable(library, make_mkv, opensubtitles):
    a_large_video_with_no_en_srt(library, make_mkv)
    opensubtitles.network_error()

    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    it_fell_back_to_extraction(library)


def test_a_job_extracts_when_the_downloaded_file_holds_no_subtitle(library, make_mkv, opensubtitles):
    a_large_video_with_no_en_srt(library, make_mkv)
    opensubtitles.empty_file()

    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    it_fell_back_to_extraction(library)


def test_a_job_without_an_api_key_skips_opensubtitles_and_says_nothing(library, make_mkv, opensubtitles,
                                                                       monkeypatch, caplog):
    """Not configuring OpenSubtitles at all is not a problem to warn about: the job extracts, as it
    did before OpenSubtitles was in this backend."""
    a_large_video_with_no_en_srt(library, make_mkv)
    monkeypatch.setattr(main, "OPENSUBTITLES_API_KEY", "")

    seen = job_updates(monkeypatch)
    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    it_fell_back_to_extraction(library)
    assert opensubtitles.searches == []
    assert [m for m in messages_of(seen) if m.startswith(SEARCHING)] == [], "the job said it searched nothing"
    assert warnings_about(caplog, "OPENSUBTITLES") == []


def test_an_api_key_with_no_username_or_password_extracts_every_job_and_warns_once(library, make_mkv,
                                                                                    opensubtitles,
                                                                                    monkeypatch, caplog):
    """A download needs a login token, so an API key alone cannot get one: the step steps aside and
    the reason is said once for the whole process, not once per job."""
    a_large_video_with_no_en_srt(library, make_mkv)
    a_second_title_with_no_en_srt(library, make_mkv)
    monkeypatch.setattr(main, "OPENSUBTITLES_USERNAME", "")
    monkeypatch.setattr(main, "OPENSUBTITLES_PASSWORD", "")

    seen = job_updates(monkeypatch)
    queue(library, items=[{"kind": "movie", "id": "m1"}, {"kind": "episode", "id": "e1", "show_id": "s1"}])
    run_all()

    assert finished_jobs(library) == [
        ("done", "Wrote Arrival.zh-TW.srt (English: extracted from the video)"),
        ("done", "Wrote S01E01.zh-TW.srt (English: extracted from the video)"),
    ]
    assert subtitle_texts(library.movie, "Arrival.en.srt") == ["Hello", "Goodbye"]
    assert subtitle_texts(library.show, "S01E01.en.srt") == ["Hello", "Goodbye"]
    assert opensubtitles.searches == [] and opensubtitles.logins == []
    assert [m for m in messages_of(seen) if m.startswith(SEARCHING)] == [], "the job said it searched nothing"
    assert len(warnings_about(caplog, "OPENSUBTITLES_USERNAME")) == 1, "every job warned about the same thing"


def test_a_job_logs_in_again_when_the_api_refuses_its_login_token(library, make_mkv, opensubtitles):
    """A token that expired since the last job is fetched again, once, and the download goes through."""
    a_large_video_with_no_en_srt(library, make_mkv)
    opensubtitles.token_expired()

    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert job_view(library) == ("done", "Wrote Arrival.zh-TW.srt (English: OpenSubtitles hash match)")
    assert subtitle_texts(library.movie, "Arrival.en.srt") == ["Downloaded hello", "Downloaded goodbye"]
    assert opensubtitles.logins == [{"username": "test-user", "password": "test-password"}] * 2
    assert opensubtitles.downloaded == [101, 101], "the refused request was not tried again"


def test_a_job_extracts_when_the_api_refuses_the_new_token_too(library, make_mkv, opensubtitles):
    """A second refusal ends the search: the job extracts, and no job keeps asking for a login."""
    a_large_video_with_no_en_srt(library, make_mkv)
    a_second_title_with_no_en_srt(library, make_mkv)
    opensubtitles.token_expired(refusals=99)

    queue(library, items=[{"kind": "movie", "id": "m1"}, {"kind": "episode", "id": "e1", "show_id": "s1"}])
    run_all()

    assert finished_jobs(library) == [
        ("done", "Wrote Arrival.zh-TW.srt (English: extracted from the video)"),
        ("done", "Wrote S01E01.zh-TW.srt (English: extracted from the video)"),
    ]
    assert subtitle_texts(library.movie, "Arrival.en.srt") == ["Hello", "Goodbye"]
    assert ".partial" not in "".join(folder_view(library.movie)), "the refused download left a partial"
    assert opensubtitles.downloaded == [101, 101, 101, 101], "a job kept asking for a download"
    # Two logins for the first job (the download, then the one after the refusal), then one for the
    # second job, which reuses the token it was given and logs in again once after its own refusal:
    # a job logs in again at most once.
    assert opensubtitles.logins == [{"username": "test-user", "password": "test-password"}] * 3


def test_a_video_too_small_to_hash_is_matched_by_title_with_no_hash_search(library, make_mkv, opensubtitles):
    """OpenSubtitles cannot hash a file under 128 KB, and that never holds up a job: the title
    search is the only search it makes."""
    (library.movie / "Arrival.en.srt").unlink()
    make_mkv(library.movie / "Arrival.mkv")
    opensubtitles.title_match_only()

    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert job_view(library) == ("done", "Wrote Arrival.zh-TW.srt (English: OpenSubtitles title match)")
    assert opensubtitles.hash_searches == [], "a file under 128 KB was searched by hash"
    assert subtitle_texts(library.movie, "Arrival.en.srt") == ["Downloaded hello", "Downloaded goodbye"]


def test_a_job_with_an_existing_en_srt_never_asks_opensubtitles(library, opensubtitles, monkeypatch):
    seen = job_updates(monkeypatch)
    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert opensubtitles.searches == []
    assert messages_of(seen) == ["Wrote Arrival.zh-TW.srt (English: existing .en.srt)"]


def test_a_video_with_no_english_source_anywhere_fails(library, make_mkv, opensubtitles):
    (library.movie / "Arrival.en.srt").unlink()
    make_mkv(library.movie / "Arrival.mkv", subtitle=False, large=True)
    opensubtitles.no_results()

    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert job_view(library) == ("failed", "No English subtitle (no .en.srt and none in the video)")
    assert folder_view(library.movie) == ["Arrival.mkv"]


def test_a_partial_left_by_a_killed_download_is_gone_after_the_next_job(library, make_mkv, opensubtitles):
    a_large_video_with_no_en_srt(library, make_mkv)
    # What a download killed mid-fetch leaves: a partial, and no .en.srt.
    (library.movie / "Arrival.en.srt.partial").write_text("")

    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert job_view(library) == ("done", "Wrote Arrival.zh-TW.srt (English: OpenSubtitles hash match)")
    assert folder_view(library.movie) == ["Arrival.en.srt", "Arrival.mkv", "Arrival.zh-TW.srt"]


def test_one_login_serves_every_job_of_one_run(library, make_mkv, opensubtitles):
    """The login token is kept, so a batch of jobs logs in once."""
    a_large_video_with_no_en_srt(library, make_mkv)
    (library.show / "S01E01.en.srt").unlink()
    make_mkv(library.show / "S01E01.mkv", large=True)

    queue(library, items=[{"kind": "movie", "id": "m1"}, {"kind": "episode", "id": "e1", "show_id": "s1"}])
    run_all()

    finished = library.client.get("/jobs").json()["jobs"]
    assert len(finished) == 2
    assert all(job["message"].endswith("(English: OpenSubtitles hash match)") for job in finished)
    assert opensubtitles.logins == [{"username": "test-user", "password": "test-password"}]


def test_a_hash_match_beats_a_more_downloaded_subtitle_not_made_for_this_file(library, make_mkv,
                                                                              opensubtitles):
    a_large_video_with_no_en_srt(library, make_mkv)
    opensubtitles.hash_results = [opensubtitles_result(file_id=101, download_count=900, moviehash_match=False),
                                  opensubtitles_result(file_id=202, download_count=3)]

    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert opensubtitles.downloaded == [202], "the job took a subtitle made for another release"
    assert opensubtitles.title_searches == [], "the job searched by title although it had a hash match"
    assert job_view(library) == ("done", "Wrote Arrival.zh-TW.srt (English: OpenSubtitles hash match)")


def test_the_title_match_with_the_most_downloads_is_the_one_used(library, make_mkv, opensubtitles):
    a_large_video_with_no_en_srt(library, make_mkv)
    opensubtitles.title_match_only(opensubtitles_result(file_id=101, download_count=4, moviehash_match=False),
                                   opensubtitles_result(file_id=202, download_count=1500, moviehash_match=False),
                                   opensubtitles_result(file_id=303, download_count=9, moviehash_match=False))

    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert opensubtitles.downloaded == [202]
    assert job_view(library) == ("done", "Wrote Arrival.zh-TW.srt (English: OpenSubtitles title match)")


def test_every_search_asks_for_english_and_no_machine_or_ai_translation(library, make_mkv, opensubtitles):
    a_large_video_with_no_en_srt(library, make_mkv)
    # A hash search with no hash match is what makes a job search by title too, so this test
    # checks the filters on both searches.
    opensubtitles.hash_results = [opensubtitles_result(file_id=101, moviehash_match=False)]
    opensubtitles.title_results = [opensubtitles_result(file_id=202, moviehash_match=False)]

    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert len(opensubtitles.searches) == 2
    assert [filters_of(search) for search in opensubtitles.searches] == [SEARCH_FILTERS, SEARCH_FILTERS]


def test_a_subtitle_not_made_for_this_file_is_not_a_hash_match(library, make_mkv, opensubtitles):
    a_large_video_with_no_en_srt(library, make_mkv)
    # A search by this file's hash answers with subtitles made for other releases, and the title
    # search has nothing either, so the job has no OpenSubtitles source to take.
    opensubtitles.hash_results = [opensubtitles_result(file_id=101, download_count=900, moviehash_match=False),
                                  opensubtitles_result(file_id=202, download_count=3, moviehash_match=False)]
    opensubtitles.title_results = []

    queue(library, items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert job_view(library) == ("done", "Wrote Arrival.zh-TW.srt (English: extracted from the video)")
    assert opensubtitles.downloaded == []
    assert subtitle_texts(library.movie, "Arrival.en.srt") == ["Hello", "Goodbye"]
