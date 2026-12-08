# Every translation is a job in one queue, and a job can be stopped and run again

Follows ADR 0007, which moves provenance out of the file name and into the `translations` table.
This change is built on that branch: a translation is written under the plain
`<video>.<lang>.srt`, and a job that is stopped writes no file and so records no row in
`translations` either.

## What was wrong

This service had two ways to be asked for a translation, and only one of them was visible.

The library page posts `/jobs`, which writes a row in the `jobs` table; the runner takes one row
at a time, reports progress into it, and the page lists what is running, waiting and finished.

Bazarr's post-processing hook posts `/translate`, which ran `process_movie` in a FastAPI
background task. No row, no progress, no record. A translation Bazarr started could not be seen
while it ran, could not be told apart from one the operator started, could not be stopped, and
left nothing to run again if it failed. The hook was wired up on 2026-12-08 and immediately
became the busiest caller the service has: Bazarr fires it once per downloaded English or
Japanese subtitle, across the whole library.

Two more things were missing from the jobs that *were* visible. A job said which language it was
translating into and not which language it was translating out of, which since ADR 0006 is a real
question - most anime here is translated out of Japanese and most live action out of English. And
a job could not be stopped: a job queued by a misclick ran, and a running job that was clearly
going wrong ran to the end.

## The decision

**One queue.** `/translate` queues ordinary jobs through `jobs.add` and answers. The runner, the
records, the progress and the list are the same ones the library page's jobs use. `translate_targets`
reads the three shapes of path the endpoint has always taken - a folder, a source subtitle, a
video - and turns each into one job per file.

The answer keeps its shape: `{"status": "processing_async"}` the moment the jobs are queued. The
hook reads it out of a `curl` in Bazarr's log with a 30-second timeout, and it never waited for
the translation itself. A path that names nothing to translate now says `nothing_to_translate`
rather than claiming work is under way.

**A job says where it came from.** `jobs.origin` is `library` for the page's own queueing and
`api` for a `/translate` request. It is not part of what makes two jobs duplicates of each other:
the question "who asked" must not change what gets written.

**A job that names a file translates that file.** A request that names a subtitle records it in
`params["source_path"]`, and `video_path` holds the video beside it where there is one. So a
Bazarr job sits with the library page's own rows for that title, and still translates the file
Bazarr named - not the `.en.srt` next door that a fresh source lookup would have preferred.

**A job records its source language.** `jobs.source_lang` is empty when the row is written and
filled in as the job resolves its source subtitle, because that is the first moment it is known:
a job that extracts or downloads one learns it minutes after it was queued. The view shows
`ja → zh-TW` once it is there and `to zh-TW` before.

**A job can be stopped.** A queued job is deleted outright. A running job is *asked*: `DELETE
/jobs/{id}` sets `cancel_requested` on the row, and the run reads that flag between chunks and
gives up. Nothing is killed and no task is cancelled from outside.

**A finished job can be run again.** `POST /jobs/{id}/rerun` queues the same work with the same
settings and `overwrite` set, because the file the first run wrote is exactly what the second
run's skip check looks for.

## What a cancelled job leaves on disk

Nothing it would not have left before it started.

A translation is saved in one step at the very end of a run: every chunk is asked for, the
replies are parsed together, and `subs.save` writes the file once. The stop is read between
chunks and once more after the last reply and before any of that parsing, so a stopped run never
reaches the save. There is no half-written subtitle, and the next job finds the title exactly as
this one found it - which is the point, because a `<video>.<lang>.srt` that exists is what makes
every later job skip.

What a cancelled job may leave is a **source subtitle** it fetched before it was stopped: an
`.en.srt` or `.ja.srt` extracted from the video or downloaded from OpenSubtitles. That is the
same thing a failed job leaves, it is a real subtitle in its own right, and the next attempt
reads it instead of fetching it again.

The chunks already translated are thrown away with the rest. That is the price of a stop that
cannot leave half a file behind, and it is the right side of the trade: an operator stops a job
because they do not want what it is making.

Only a translate job can be stopped while it is running. A sync job is an `ffsubsync` subprocess
and a convert job writes its file in one step; neither has a point partway through where stopping
leaves anything true to say, so `DELETE` on a running job of those ops is refused with 409 rather
than accepted and ignored.

## The legacy `job_queue` table

There is an older queue in `main.py:init_db`: a `job_queue` table, filled when a translation hit
Gemini's daily limit, drained by an hourly `queue_monitor` that calls `process_movie`.

It is now unreachable except as a drain. `add_to_queue` is called only from
`translate_single_subtitle` under `queue_on_limit`, which only `process_movie` passes, and
`process_movie` is called only from `run_next_queued_job`. `/translate` was the last caller from
outside that circle. Production's `job_queue` held 0 rows when this was written.

It is kept rather than deleted, because it is the one thing that can still finish work a previous
version accepted, and deleting it is a change of its own with its own tests to rewrite. The job
queue already does what it was for, and does it better: a job that reaches the daily limit goes
back to `queued` with "Waiting for Gemini's daily limit" on it, where the operator can see it,
stop it, or let it run when the limit resets.

Removing the legacy path - `job_queue`, `add_to_queue`, `pop_from_queue`, `mark_done_in_queue`,
`queue_monitor`, `run_next_queued_job`, `process_movie` and the `queue_on_limit` argument - is a
follow-up, not part of this change.

## Consequences

- `/translate` no longer translates inside the request. A caller that posted and then looked for
  the file in the same breath will not find it; it is queued, and the worker writes it. The tests
  that did this now run the queue, which is what the deployed service does.
- `/translate` no longer answers `queued_limit_reached`. At the daily limit the job waits in the
  job queue with a message instead of in a table nothing could see.
- A `jobs` row can hold a subtitle path in `video_path`, for a source subtitle with no video
  beside it. Nothing reads that as a video: a badge matches on the video path the media server
  reported, so such a row answers no badge, and a Bazarr job for a title whose video *is* there
  does move its badge, because that row names the video.
- `cancelled` is a new job status. It is a finished status, so it is cleared with the others,
  and it marks no badge and no **awaiting scan mark**: a cancelled job saved nothing.
- Three columns are added to the `jobs` table in place (`source_lang`, `origin`,
  `cancel_requested`). Rows written before this change read as origin `library`, which is where
  all of them came from.
