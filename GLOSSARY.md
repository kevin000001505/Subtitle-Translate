# Subtitle Translate

A self-hosted service that fetches subtitles from media servers and translates them with AI models. A web UI (frontend) talks to an API (backend) that manages a queue of translation jobs.

## Language

**Subtitle Translate**:
The service as a whole: the frontend and backend containers, the job queue and the
media-server integrations.
_Avoid_: ai-subtitle, AI Subtitle, the translator

**Model picker**:
The control that names the model a translate job runs on, offering what llama-swap
serves plus Gemini when it is configured.
_Avoid_: llm-manager, LLM manager, model manager, model list

**Frontend service**:
The nginx container that serves the web UI and proxies `/api/` requests to the backend.
_Avoid_: UI server, web server

**Backend service**:
The FastAPI container that runs translation jobs and serves the `/api/` endpoints.
_Avoid_: API server, worker

**Web root**:
The directory nginx serves the UI from. It is a bind mount of the repo's `frontend/` folder, so the files live on the host.
_Avoid_: static folder, document root

**Stale bind mount**:
A failure mode where a running container stays bound to a host directory that a redeploy replaced with a fresh copy, so the container serves the old (now empty or obsolete) directory while the host looks correct.
_Avoid_: broken mount, wrong path

**Job queue**:
The persisted set of jobs the backend processes, one at a time, stored in `queue_data/` on the host. Every piece of work this service does is a row in it, whoever asked for it: a selection queued from the library page, and a translation posted to `/translate`, which Bazarr's post-processing hook does once per subtitle it downloads (ADR 0008). A job is `queued`, then `running`, and then finished as `done`, `skipped`, `failed` or **cancelled**; a job that reached Gemini's daily limit goes back to `queued` with that as its message and is passed over until there is room. A queued job carries its **queue position** and every job its **job origin**; a translate job carries the **source language** it read as soon as it knows it.
_Avoid_: task list, backlog

**Job origin**:
Which way a job was asked for, as the API field `origin`: `library` for a selection queued from the library page (`POST /jobs`), `api` for a translation posted to `/translate`, `seerr` for one a Seerr webhook asked for (ADR 0011). It exists because one list shows them all and the two read the same otherwise, and because `api` is how a translation Bazarr started is told from one the operator started. It names the way in and not the caller: nothing checks who posted, so a second tool posting to `/translate` would also read `api`. It is deliberately no part of what makes two jobs duplicates of each other — who asked must not change what gets written — so the page and the hook asking for the same title in the same language leave two rows, of which the second **skips** the file the first wrote.
_Avoid_: source (which is the **source language**), requester, caller, trigger

**Queue position**:
Where a waiting job sits in the queue, as the API field `queue_position`: 1 for the job that runs next, counted over the queued jobs in the order the runner takes them (oldest first). A running or finished job has none. It is what the queue intends rather than a promise: a job whose backend is waiting out Gemini's daily limit is passed over, and the job behind it runs first.
_Avoid_: rank, priority (nothing here is a priority), place in line

**Cancelled job**:
A job the operator stopped, and the finished status `cancelled` it carries. A queued job is removed outright, and nothing is left of it. A running **translate job** is asked rather than killed: `DELETE /jobs/{id}` sets a flag on its row, and the run reads that flag between **chunks** and gives up. It leaves no subtitle behind — a translation is saved in one step at the end of a run, so a stopped run never reaches the save — and it marks no **badge** and no **awaiting scan mark**, exactly as a failed job marks none. It may leave the **source subtitle** it extracted or downloaded before it was stopped, which is a real subtitle the next attempt reads instead of fetching again. The chunks it had already translated are thrown away with the rest (ADR 0008). Only a running translate job can be stopped partway: a sync job is a subprocess and a **convert job** writes its file in one step, so stopping one is refused rather than accepted and ignored.
_Avoid_: killed, aborted, interrupted (which is what a restart does to a running job), paused

**Rerun**:
Queueing a finished job again with the same settings (`POST /jobs/{id}/rerun`): same title, language, backend, model and options, with `overwrite` set, because the file the first run wrote is exactly what the second run's skip check looks for. The new row says which job it repeats (`params.rerun_of`), which is also what keeps two presses of the button from queueing two jobs. A **benchmark run**'s job is not rerun on its own: its figures belong to the run that owns them, and a run is started again as a run.
_Avoid_: retry (which is what a **chunk** gets inside one run), repeat, requeue

**Media folder**:
The folder the backend opens media files from: `/media` in the container, the local side of the path maps. It is the file system, not the media server's index; see **Media library**.
_Avoid_: media drive, media share

**Media pool**:
The threads the backend uses to open media-folder files, separate from the lookup, model and poster pools. Only these threads can be held by a stalled **media folder**: one check holds one of the pool's `MEDIA_POOL_WORKERS` threads until the folder answers, and the lookup, model and poster pools and the event loop stay free. Only a job, a legacy request (`/translate`, `/sync`), or an explicit operator action that reads subtitle files — registering a **test case**, or checking a **reference subtitle** against its snapshot — waits here, and it waits as long as the folder takes, in a thread no page depends on. No page asks the media pool for anything, because a **badge** comes from **listed sidecars**, never from a file check, and a **benchmark run**'s candidate and case lists answer from the media server's listings and from stored data.
_Avoid_: media thread, worker pool

**Media library**:
A library that the media server indexes: a Jellyfin virtual folder. Only a library of type movies or tvshows feeds the library page and the episode lookup. Jellyfin skips every other library: a boxsets library, a library with no type, and a placeholder library such as JellyBridge Discover. Jellyfin also skips the items its grouping settings put inside a movies or tvshows library: a BoxSet item (a box set) is not a title, so it is never listed and never counted as unmapped.
_Avoid_: collection, shelf

**Listed sidecar**:
A subtitle file a media server reported next to an item's video file, in that item's media streams: a Subtitle stream outside the video, with a path a path map rule translates. A **badge** counts these and counts no subtitle inside the video file. No **badge**, **convertible mark**, **convert job** source choice or **benchmark run** candidate reads a listed sidecar's Language: Jellyfin normalises language tags (`zh-TW` can come back as `chi` or `zho`), so only the path says which subtitle a file beside the video is. An **embedded track** is the only thing whose media-server language tag this backend reads, and only to show it: what a **translate job**'s own extraction reads inside the video is no part of this.
_Avoid_: media-side subtitle (for the file itself), Jellyfin subtitle, embedded subtitle

**Embedded track**:
A subtitle track inside an item's video file. The media server reports it in that item's media streams, in the one list it also reports the **listed sidecars** in, and the external flag is what tells the two apart: an external Subtitle stream is a file next to the video, this is not. It has no path, so no path map rule is ever asked about it and there is nothing to open, overwrite or write. No **badge** counts one, no **convertible mark** names one, no **convert job** reads one as its source and no **benchmark run**'s candidate list pairs one as either side. A title's **subtitle entries** (`subtitles`) list these after its **listed sidecars**: marked as embedded, with no path, and named by the stream index and codec the media server probed it at. Their language tags are read through the same alias table a listed sidecar's naming is read through, which is why a `chi` or `zho` track reads as Chinese without saying which script. A track the media server calls a picture rather than text, or whose codec is one of the picture codecs (PGS, DVB, DVD, VobSub), is listed and marked as an image subtitle, because an operator looking for the titles whose only English subtitle needs OCR has to see them rather than read them as titles with no English subtitle. A track's Title is the free text whoever made the file typed and names no language.
_Avoid_: embedded subtitle, internal subtitle, soft subtitle, subtitle stream; for a track never **listed sidecar** or sidecar — those name the file beside the video

**Badge**:
The one mark a title carries on a library page or a show page; the API names this field `status`. `done` when a **listed sidecar** for the chosen language exists — the plain `<video>.<lang>.srt`, whoever wrote it (ADR 0007) — or when the **job queue** holds a translate job or a **convert job** that finished for that title and language — the media server has not listed the sidecar that job wrote yet. `running` when the **job queue** holds a queued or running translate, sync or convert job for that title and language, `missing` when the title has a reachable file and neither is true, `unmapped` when the media server reports a file no path map rule reaches, and `unavailable` when the title has no file at all. Only a job that produced that language's sidecar answers done — a translate job or a **convert job**: a finished sync job changed a subtitle that was already there, and a failed job saved nothing. Only a job that works on a title's subtitles answers running: a queued or running job for any other operation leaves the badge exactly as it was, so a **benchmark run** cannot make a title look as though it is being translated. The library pages and a show page answer their badges from the media server's listings and the job queue, and open no file in the **media folder**. A show carries its own badge, rolled up from its episodes': `running` when any episode is running, otherwise `done` when every available episode is done, `partial` when some are, `missing` when none are, and `unmapped` or `unavailable` when no episode is available. An episode is available when it has a file a job could use.
_Avoid_: status icon, marker, translation state

**Convert job**:
The job that writes a title's `zh-TW` sidecar from a Chinese subtitle already next to its video, so text the operator already has becomes the one file a **badge** answers `done` for. It reads one of the item's **listed sidecars** — the Chinese one its name names, a spelling that says which script it is beating one that says only "Chinese", and a Traditional source beating a Simplified one because it is the less destructive read — and writes `<video>.zh-TW.srt` through a **partial subtitle**, converted cue by cue with OpenCC and with every cue timing carried over untouched. It reports `done` naming the file it wrote, the source it read, the conversion applied and the encoding the source was read as — utf-8 first, a UTF-16 byte order mark read for what it says, and the two legacy Chinese encodings ordered by the script the sidecar's name declares, since each of them decodes the other's bytes into wrong characters without failing; a reading is judged by what it produced and not by having produced anything, so one that yields a NUL character, text no Chinese subtitle would be written with, or no subtitle at all is rejected and a file no encoding reads plausibly is refused rather than guessed at; `skipped` when a `zh-TW` sidecar is already there and no overwrite was asked for; and `failed`, having written nothing, when the video is gone, no Chinese sidecar sits beside it, no encoding reads the source as a subtitle, the source holds too little Chinese for its script to be measured, or a sidecar already in the way, read as the rename is about to happen, holds cues the conversion would replace with a fraction of their count. It runs no model, asks OpenSubtitles nothing, needs no **source subtitle**, counts no subtitle inside the video file, and never guesses which conversion to apply: a name that says only "Chinese" is routed by measuring the file's own text, and a file too short to measure is refused rather than routed. Only `zh-TW` is written, and a convert job for any other target language is refused.
_Avoid_: conversion job, OpenCC job, convert translation, transcode

**Clean job**:
The job that leaves a title only its Traditional Chinese (Mandarin) subtitle files (ADR 0009). It checks every subtitle file beside the video by what its text says, never by its name: counting characters places the clear ones, and a **language checker** is asked about the rest. Simplified, Hong Kong and every other language - the **source subtitle** included - are moved to `queue_data/removed_subtitles`. It removes nothing until the title has a full Traditional subtitle on disk: a title without one gets a **translate job** and a second clean job behind it. A file nobody could place is kept and named in the job's message. It changes no **embedded track**.
_Avoid_: filter, purge, delete job

**Language checker**:
What a **clean job** asks about a subtitle its own rules cannot place, chosen under Settings: a chat model on llama-swap, or Jev, TypeSafe's cloud decision model. It is sent a sample of the lines and names one of four kinds; an unsure or unreadable answer counts as no answer.
_Avoid_: classifier, detector, language guess

**Convertible mark**:
What a library page or a show page says beside a title's **badge** about the conversion it could have: the spelling of the **listed sidecar** a **convert job** would read, or nothing when the title has none; a show card carries a count of its convertible episodes instead, because the library page lists no episode of its own to carry one each. This is what tells a title whose Chinese subtitle is spelled `.zho.srt` from a title with no Chinese subtitle at all, since both badge `missing`. It is read from the same **listed sidecars** the badges were answered from, so it asks the media server nothing of its own and opens no file in the **media folder**, and it is empty for every target language but `zh-TW`, because a Chinese sidecar says nothing about whether a Japanese or Korean subtitle is wanted. It is not a **badge** value: the badge vocabulary is unchanged by it.
_Avoid_: convertible badge, convertible status, convert flag

**Subtitle entries**:
The subtitles one title or one episode has, as a page answers them: every **listed sidecar** the media
server reported beside that item's video, then every **embedded track** inside that video, each with
the naming this service reads its language off — a listed sidecar's own name, or the language tag the
media server reported for a track — what that naming says about the language, and the languages it can
name. A file that names no language is still one of these, named by its filename alone. They answer
from the listings and never from a file check, and they do not depend on the page's chosen language:
what a title has and what its **badge** says for the
language on the toolbar are different claims, and can disagree in the same row. Each entry that is a
**listed sidecar** carries that file's **subtitle reading**; an **embedded track** carries the same
three status words for the tag the media server reported, and carries no **naming marker** and no
**AI mark**, because it has no name to read. The API names an entry's own status `naming_status`,
because `status` names the **badge**, and one row carries both.
_Avoid_: subtitle list, subtitle files, sidecar list (the API's field for these is `subtitles`)

**Episode subtitle mark**:
What an episode's row on a show page says about what that episode holds: how many of its **subtitle
entries** it has, and the languages their namings can name. It is not a **badge**: a badge names the
page's chosen language and this names the files, so one row can read `missing` and still name two
Chinese languages. A row whose badge is `unmapped` carries no mark: no path map rule reaches that
episode's file, so nothing the page read says what that file holds. Its **title panel** names the path
and the setting instead, and lists whatever **subtitle entries** the media server did report for that
episode — an **embedded track** needs no path map rule, so a row with no mark can still hold tracks.
_Avoid_: compact mark, subtitle count, subtitle badge

**Title panel**:
What one click on one library card opens: that title's **badge** and its **subtitle entries** — every
**listed sidecar** first, then every **embedded track** — and, for a title this service cannot reach,
why: the path the media server reported, or that it reported no path at all, and the path map variable a
rule would have to cover. A movie's panel carries its badge in its head, beside its **convertible mark**
when it has one; a show panel carries a badge in each episode row and the show's own count of its
episodes instead. Like the **convertible mark**, it answers beside a **badge** and from the same evidence
that badge was answered from — the media server's listings, and the **job queue** record a `done` badge
reads — so it asks the media server nothing of its own and opens no file in the **media folder**. It is
not a **badge** value: it adds no new mark to a title and changes no badge, so a title whose only Chinese
subtitle is an **embedded track** still badges `missing`. A movie's panel says that in its own words —
`The badge counts only the <lang>.srt this app writes` — because a `missing` badge beside a Chinese
subtitle the panel just listed reads as a bug otherwise. The panel is where an operator reads those words
and copies the path out of them; a toast flashes for four seconds and cannot be copied from, so it
explains no title. Reading a reason is not selecting a title: an unreachable title's panel explains it
with every checkbox in it disabled.
_Avoid_: modal, subtitle dialog, details view

**Subtitle reading**:
What a page says about one **listed sidecar**'s name, in that file's entry of its title's **subtitle entries**: the naming it read, whether that naming resolves to one language (`matched`), to two Chinese codes it cannot tell apart (`ambiguous`), or to no language at all (`unrecognised`), the **naming marker** it carries beside its language, and whether this service wrote the file — its **AI mark**, which alone among these does not come from the name (ADR 0007) but from the service's own `translations` table, merged in by path. The API names the reading's own status `naming_status`, because `status` names the **badge**. The rest is read out of the name alone, from the same **listed sidecars** the **badge** was answered from, so it asks the media server nothing of its own and opens no file in the **media folder**. It is display only: no **badge**, **convertible mark**, **benchmark run** candidate or **convert job** source reads it, and the alias lookup those jobs read is unchanged by it. A show card carries no readings, because the media server named no video beside it to name a subtitle after; each of its episodes carries its own.
_Avoid_: subtitle status, subtitle language, language guess

**AI mark**:
What a **subtitle reading** carries when this service wrote the **listed sidecar** itself: its path is in the service's `translations` table, which a translate job writes a row into beside saving the file, holding the subtitle it read, that subtitle's **source language**, and the backend and model that did the work (ADR 0007). It is not read out of the name: a translation is written as the plain `<video>.<lang>.srt` every other tool writes, so nothing in a name distinguishes one, and the mark now claims the thing itself rather than a name shaped like it. Until ADR 0007 the name carried `(AI)` and the reading was read off it, which meant a hand-made `Movie.(AI).zh-TW.srt` carried the mark too; such files still exist in libraries, read for their language and claimed by nobody.
_Avoid_: machine translation flag, bot badge, AI badge

**Naming marker**:
What a naming carries beside its language, shown as the free text it is and never resolved to a language: what Bazarr writes (`forced`, `hi`, `sdh`), and the subtitle format sitting before the language in `Movie.ass.ja.srt`. A **subtitle reading** shows one only where exactly one part of the naming names a language, and shows none where the reading recognises no language at all. An **embedded track** carries none: its naming is a tag the media server reported, not a name.
_Avoid_: tag, flag, note; always "naming marker", never "marker" where a **badge** could be meant

**Awaiting scan mark**:
The mark on one subtitle row of a title's panel that says the file is there and the media server has
not listed it yet: the `<lang>.srt` a **translate job** or a **convert job** finished writing for
that title and language. It answers from the same **job queue** record a **badge** answers `done`
from, so a badge and a panel cannot disagree about a title the server has not rescanned; clearing
the finished jobs from the queue drops the mark, and the file shows in the panel again only once the
server lists it. Only a job that produced that language's sidecar carries one — the same rule a
**badge** reads done from: a finished sync job marks nothing, because it changed a subtitle that was
already there, and a failed job marks nothing, because it saved nothing. Only a movie's panel carries
one: an episode row lists its own **subtitle entries** and carries no mark of its own, whatever its
**badge** answers from that same record. It is not a **badge** value and not a reading of a naming:
a marked row names its file, its naming and its language exactly as an unmarked row does.
_Avoid_: pending scan, waiting for Jellyfin, unsynced subtitle, ghost entry, stale entry

**Paragraph**:
A run of subtitle cues with no pause longer than `PARAGRAPH_GAP_MS` between them: one exchange of dialogue. A paragraph is never split across requests, so a conversation is translated whole; only a paragraph longer than `PARAGRAPH_MAX_CHARS` is cut, at its longest pause. It is the unit a **chunk** is built from, and the unit a **benchmark run** samples and scores — a run sends the filled **chunk** a **translate job** sends and scores each covered paragraph inside it on its own cues (ADR 0003), so what one round trip asks for is a chunk while what a figure is recorded over is a paragraph. **Coverage** is per paragraph for the same reason: a paragraph is the largest unit a **reference subtitle** cue can be said to cover (ADR 0002).
_Avoid_: batch, block

**Chunk**:
The cues of one request: consecutive whole **paragraphs**, filled to `PARAGRAPH_TARGET_CHARS` characters of the **source subtitle** and never over `PARAGRAPH_MAX_CHARS`. Most paragraphs are a line or two, so a chunk usually carries several of them — one round trip, one prompt preamble and (with Gemini) one of the day's calls for a whole scene rather than for each exchange. A **translate job**'s progress, its failure counts and its daily-limit check are all per chunk. `PARAGRAPH_TARGET_CHARS=0` puts one paragraph in each chunk. TranslateGemma is the exception: its chunk is always one paragraph, sent with no **context lines** (ADR 0004).

A **benchmark run** sends the same chunk a **translate job** would, and scores each **paragraph** in it that the **reference subtitle** covers (ADR 0003) — which is how a run sees whether a model holds the `[ID]` contract across a chunk's 40-odd lines rather than across one exchange. So a run's progress and its daily-limit check are per chunk as a job's are, while its stored rows and every figure it reports stay per paragraph. A paragraph the chunk carries that no reference cue overlaps is translated with the rest and then dropped: it cannot be scored against anything (ADR 0002). For TranslateGemma the sampled chunk is the same, but each covered paragraph in it is sent as a request of its own and an uncovered one is not sent (ADR 0004).
_Avoid_: batch, block, window

**Context lines**:
The `CONTEXT_LINES` cues of the **source subtitle** just before a **chunk**, sent with it so its first line is not translated blind. They are always the source's own cues, never earlier translations, so every chunk's request can run at the same time. Whatever the model returns for them is dropped. TranslateGemma is sent none: its template cannot mark them as context (ADR 0004).
_Avoid_: lead-in, history

**Source language**:
One of the languages this service translates out of, in the order a translate job prefers them: English, then Japanese (`subtitle_files.SOURCE_LANGS`). English comes first because it is the language most titles have a subtitle in and the one the models were measured on; Japanese is there because almost every anime title has a Japanese subtitle and no English one at all — 382 Japanese against 28 English over one 18-series Bazarr run — so an anime library has nothing to translate until Japanese counts as a source. Nothing detects anime: a title is translated out of whichever source language actually sits next to its video, which is the same rule for a live-action show that only has a Japanese subtitle. The target language is always left out of the list (`subtitle_files.source_langs`), because a subtitle is no source for a translation into its own language: a job writing `ja` reads English only. A **convert job**, which reads Chinese, has no source language: it is not a translation.

A translation into Traditional Chinese has a third source language, Simplified Chinese, read when the title has neither an English nor a Japanese sidecar (ADR 0010). Which file is Simplified is decided by its text, because `.zh.srt` does not say; a **convert job** is still the way to change the characters without a model.

A job records the source language it actually read (`jobs.source_lang`), which is how the **job queue** can show `ja → zh-TW` beside a title. The field is empty when the row is written and filled in when the job has found its **source subtitle**: for a job that extracts or downloads one, that is minutes after it was queued, so an empty field means "not known yet" and never "English".
_Avoid_: input language, original language, English source

**Source subtitle**:
The subtitle a translation reads from, in whatever **source language** it is written in, and where it came from.

A job writing `zh-TW` first looks for a Traditional Chinese text track inside the video, and when there is one writes it out and translates nothing (ADR 0012). An image track is never extracted.

A **translate job** looks its own up in one step, in this order: a sidecar already next to the video in a source language, English before Japanese (`.en.srt`, then `.ja.srt`), then a **hash match** downloaded from OpenSubtitles, then the best **title match** from OpenSubtitles, then extraction from the video. Every sidecar is read before the network is, because a file already on disk is certain, costs nothing and is timed to this exact release where an OpenSubtitles title match may not be. Only this video's own sidecars are ever read: an episode with no source of its own fails rather than being translated from its neighbour's subtitle under its own name. OpenSubtitles is searched for English only, so a Japanese source is always a file the library already holds or a track inside the video.

A finished job's message names the language it read and then the file: `Wrote <file> (English: existing .en.srt)`, `(Japanese: existing .ja.srt)`, `(English: OpenSubtitles hash match)`, `(English: OpenSubtitles title match)`, or `(Japanese: extracted from the video)`. The language reaches the model too: the prompt is built out of it (`translate_gemma.translategemma_prompt`), so a Japanese job asks for a Japanese-to-Chinese translation and not an English one.

A **benchmark run**'s source subtitle is the one its **test case** names, in whatever language that case was registered for, and needs no lookup.
_Avoid_: source file, input subtitle, original subtitle, English source

**Hash match**:
A subtitle OpenSubtitles says was made for this exact video file. The job hashes the file — its size plus its first and last 64 KB — searches that hash with `languages=en`, and takes a result whose `moviehash_match` is true. Its timing fits this release, so a job takes it before any **title match**. A file under 128 KB has no hash, so a job can only look for a title match for it.
_Avoid_: moviehash, exact match (on its own)

**Title match**:
The English subtitle OpenSubtitles has for the same title, but not for this exact file. A job takes one only when its search by file hash found no hash match. It searches the video's file name without its extension, with `languages=en`, and takes the result the most people downloaded, then that result's first file. OpenSubtitles reads the title, the year and the SxxEyy out of the name itself. A title match may not fit this release's timing, which is why a finished job names it.
_Avoid_: fuzzy match, wrong-language subtitle

**OpenSubtitles account**:
The three settings a download needs: an API key, a username and a password. With no API key OpenSubtitles is not configured and a job says nothing about it. With an API key and no username and password a job still skips OpenSubtitles — a download needs a login token — and the backend logs that reason once for the process, not once per job. The login token is kept for the life of the process and fetched again when OpenSubtitles refuses it: one retry, and a second refusal falls back to extraction.
_Avoid_: OpenSubtitles credentials, API key alone

**Search phase**:
What a translate job's message says while it asks OpenSubtitles for its **source subtitle**: `Searching OpenSubtitles for an English subtitle`. It says English because OpenSubtitles is searched for English only. One phase covers both searches: the search by file hash, and the title search when it finds no hash match. A job writes no `progress` number while it searches. A job that already has a sidecar in a **source language**, or that has no OpenSubtitles account, says nothing about searching.
_Avoid_: searching status, OpenSubtitles status

**Partial subtitle**:
The temporary file a run writes before it becomes the subtitle it is named for: `<video>.en.srt.partial` or `<video>.ja.srt.partial` for a **source subtitle** an extraction or an OpenSubtitles download fetches — named for the **source language** of the track that was chosen — and `<video>.zh-TW.srt.partial` for the sidecar a **convert job** writes. Only a complete result is renamed, so a failed or killed run leaves no empty source subtitle that the next job would mistake for a real one, and no empty `.zh-TW.srt` that a **badge** would answer `done` for. A leftover partial is removed by the run that failed or by the next attempt, and nothing reads it as a subtitle: no file check, no media server listing, and no **convert job** looking for a source.
_Avoid_: temp file, half-written subtitle

**Extraction phase**:
What a translate job's message says while ffmpeg reads the video for its **source subtitle**: `Extracting the source subtitle from the video`, then the same with `(NN%)` as ffmpeg reports how far it has read. Which track is read is decided by **source language**, English before Japanese, and the file it writes is named for the language of the track it took. A job writes no `progress` number while it extracts, so a progress number always means translation. The message is cleared when the lookup ends. A video that names no duration gets no percentage.
_Avoid_: extracting status, ffmpeg progress


**Benchmark run**:
One comparison of chosen models over chosen test cases, at a single fixed sample of
paragraphs.
_Avoid_: evaluation, experiment, test run

**Test case**:
A registered title or episode together with the source and target language it is
registered for, and a snapshot of its reference subtitle.
_Avoid_: test pair, fixture, sample

**Reference subtitle**:
The target-language subtitle a benchmark run scores against, copied and hashed when
its test case is registered. It is never a subtitle this service wrote.
_Avoid_: ground truth, gold subtitle, target subtitle

**Coverage**:
The share of a **test case**'s source paragraphs that have an overlapping
**reference subtitle** cue, over an evenly spaced sample of the title's whole
runtime; a pair below the threshold is refused at registration. Sampling the whole
runtime, rather than only where the reference reaches, is what makes a reference
taken from another release visible instead of scoring every model near zero.
_Avoid_: overlap, alignment score, match rate

**Contract failure**:
A model reply that does not carry back the lines it was given (`unusable`), a reply
never received (`unanswered`), or output that returns the source untranslated
(`echoed`). Counted and reported beside a model's score, never folded into it.
_Avoid_: parse error, bad output, malformed response


## Planned language: library index

This term names a concept that is designed but not yet built. Unlike the entries
above, nothing here describes how the service behaves today.

**Library index**:
The stored copy of a media server's listings that the pages read, refreshed on a
schedule, so opening a page never waits on the media server.
_Avoid_: library cache, Jellyfin cache, snapshot

## Relationships

- A **benchmark run** scores many models against many **test cases**
- A **benchmark run** asks for one **chunk** per request and records a figure per **paragraph** inside it
- A **test case** pairs one **source subtitle** with one **reference subtitle**
- A **translate job** reads one **source subtitle**, in the first **source language** that title actually has a subtitle in
- Registering a show creates one **test case** per episode that has both subtitles
- A **benchmark run** writes no subtitle file, so it never produces a **listed sidecar**
- A **convert job** reads one of a title's **listed sidecars** and writes the one sidecar a **badge** answers `done` for
- A **convertible mark** names the **listed sidecar** a **convert job** would read, for a title whose **badge** still says `missing`
- A **badge** and an **awaiting scan mark** answer a title from the same **job queue** record, so neither goes stale while the media server has not rescanned it
- A **subtitle reading** says what one **listed sidecar**'s name says, and moves no **badge**, **convertible mark**, **benchmark run** candidate or **convert job** source
- A **title panel** lists its title's **subtitle entries**, and each entry that is a **listed sidecar** carries that file's **subtitle reading**
- A **title panel**'s **subtitle entries** are the files beside its video first — its **listed sidecars**, and the file an **awaiting scan mark** names — and then its **embedded tracks**, and listing an **embedded track** changes no **badge**
- An **episode subtitle mark** counts one episode's **subtitle entries** and the languages their namings name
- The **job queue** holds every job whoever asked for it, and each job's **job origin** says which way it was asked for
- A waiting job's **queue position** is its place in the **job queue**, and only a queued job has one
- A **cancelled job** saved nothing, so it leaves every **badge** and every **awaiting scan mark** as it was
- A **rerun** is one finished job queued again, overwriting what that job wrote
