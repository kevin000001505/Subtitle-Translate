# A translation is written as `<video>.(AI).<lang>.srt`, and either that or a plain `<lang>.srt` is done

**Superseded by ADR 0007.** The mark did what it was meant to do in Jellyfin's menu, and it also
kept Bazarr from ever indexing the file - measured at 38 episodes out of 38 still listed as missing
their Chinese subtitle. Provenance moved to a table and the name went back to the plain one. What
follows is the decision as it stood.

A translate job used to write the translation of `Movie.en.srt` as `Movie.zh-TW.srt`. That name is
also what Bazarr, a download or a **convert job** writes, so in Jellyfin's subtitle menu nobody could
tell a machine translation from a human one.

A translate job now writes `Movie.(AI).zh-TW.srt`. The mark is its own dotted part because Jellyfin
lists a sidecar only when a dot follows the video's name. Checked on Jellyfin 12.4 (2026-12-05) by
putting three copies beside one movie and refreshing it:

| File | Jellyfin's subtitle menu |
|---|---|
| `Movie.zh-TW.srt` | Chinese (Traditional) - SUBRIP - External |
| `Movie.(AI).zh-TW.srt` | (AI) - Chinese (Traditional) - SUBRIP - External |
| `Movie.zh-TW.(AI).srt` | (AI) - Chinese (Traditional) - SUBRIP - External |
| `Movie(AI).zh-TW.srt` | not listed |

`.(AI).zh-TW.srt` was chosen over `.zh-TW.(AI).srt` because the existing **subtitle reading** already
reads it as `zh-TW` with the **AI mark**, and it keeps the `<lang>.srt` ending.

## Consequences

- A title is done when it has either file: `subtitle_files.done_subtitle_paths`. A translate job
  skips a title with either one unless overwrite is asked for, and a **badge** answers done for
  either one. A plain `zh-TW.srt` already in the library therefore still stops a translate job, as it
  did before.
- Overwrite writes the `(AI)` file and leaves a plain `zh-TW.srt` beside it untouched.
- A sync job aligns the `(AI)` file when there is one, otherwise the plain one.
- The **awaiting scan mark** names the `(AI)` file after a translate job and the plain file after a
  **convert job**, which still writes `<video>.zh-TW.srt`.
- Translations written before this change keep their plain names and still count as done. Nothing
  renames them.
- The translation of a source subtitle that names no language, `Movie.srt`, is still written as
  `Movie(AI).<lang>.srt`, which Jellyfin does not list. That shape is unchanged here.
