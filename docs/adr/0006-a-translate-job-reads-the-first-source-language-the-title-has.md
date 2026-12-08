# A translate job reads the first **source language** the title actually has, rather than detecting anime

A translate job used to read English and nothing else: `SOURCE_LANG = "en"` in `subtitle_files.py`,
and every file-discovery step in `main.py` built around `.en.srt`. One Bazarr run over 18 anime
series on 2026-12-08 downloaded 675 subtitles — 382 Japanese, 265 Chinese, 28 English — and almost
every one of those anime titles had a Japanese subtitle and no English one. So the translator could
do nothing at all for them: there was no `.en.srt` to read, and OpenSubtitles has no English for
most of them either.

The obvious alternative was to detect anime — a Sonarr series type, a path rule, a flag on the job —
and read Japanese for those titles. That was rejected. What actually decides the question is not
what genre a title is but which subtitle is on disk, and a genre test gets that wrong both ways: a
live-action show that only ever got a Japanese subtitle would still be refused, and an anime title
that does have an English subtitle would be translated out of its Japanese for no reason.

So the source language is an **ordered preference** — English, then Japanese
(`subtitle_files.SOURCE_LANGS`) — and a job picks per video, by which sidecar exists. Anime is
precisely the case where the English sidecar is missing, so it is covered without anything knowing
what anime is.

## Consequences

- `is_source_subtitle` answers whether a path is a source at all; `subtitle_source_lang` answers
  **which** language it is in, because every caller has to pass that language on to the model. A
  job that read Japanese and told the model "English" would be asking for a translation of text
  that is not there.
- The whole preference list is read off the disk before the network is: a sidecar beside the video
  beats an OpenSubtitles download. A file on disk is certain, costs nothing and is timed to this
  exact release, where a **title match** may not be. A title with no `.en.srt` but a `.ja.srt` is
  therefore translated out of its Japanese rather than out of a downloaded English — a change for
  live-action titles too, and the intended one.
- OpenSubtitles stays English only. A Japanese source is always a file the library already holds or
  a track inside the video.
- The target language is left out of the list (`subtitle_files.source_langs`), so a job writing `ja`
  reads English only and never asks a model to turn Japanese into Japanese.
- `pick_subtitle_stream` tries the source languages in order and reports which one it found, so an
  extraction writes `<video>.ja.srt` for a Japanese track. A video that tags none of them still
  falls back to its first subtitle track, named as the first preferred language and logged as
  untagged, which is the fallback that function has always had.
- One source per video: a folder holding both `S01E01.en.srt` and `S01E01.ja.srt` is translated out
  of the English only (`subtitle_files.preferred_source_subtitles`), because `output_subtitle_path`
  sends both to the same file.
- The naming is untouched by which source language was read: a Japanese source writes the same
  file an English one does. (That file was `<video>.(AI).<lang>.srt` under ADR 0005 and is the
  plain `<video>.<lang>.srt` under ADR 0007; either way, one name for both sources.)
- Single-file mode no longer falls back to another file in the folder. It used to: a path that was
  no `.en.srt` was replaced by the first English subtitle in the whole season folder, so posting
  S01E09's subtitle translated S01E01's and wrote the result under S01E01's name. A source subtitle
  is now translated as given, a video is resolved through its own sidecars and its own embedded
  tracks, and any other path is refused with a log line rather than guessed at.
- The Bazarr-side hook (`/opt/appdata/bazarr/scripts/bazarr-translate.sh`) allows only `en` and has
  to allow `ja` before any of this reaches an anime episode in production.
