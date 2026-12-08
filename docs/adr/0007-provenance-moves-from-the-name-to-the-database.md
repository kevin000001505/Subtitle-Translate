# A translation is written as `<video>.<lang>.srt`, and which files this service wrote is kept in a table

Supersedes ADR 0005.

ADR 0005 put an **AI mark** in the name of every translation a translate job wrote, so that
Jellyfin's subtitle menu could tell a machine translation from a human one. It worked, and it had a
cost nobody measured at the time: Bazarr never sees the file.

## What the mark cost

Bazarr indexes a sidecar as `<video>.<lang>.srt`, with only its own markers - `forced`, `hi`, `sdh` -
allowed beside the language. `Movie.(AI).zh-TW.srt` matches nothing it looks for, so to Bazarr the
title has no Chinese subtitle at all. Measured against the live library on 2026-12-08:

| What is on disk beside the video | Episodes | Bazarr still lists Chinese as missing |
|---|---|---|
| only `<video>.(AI).zh-TW.srt` | 38 | **38** |
| `<video>.zh-TW.srt` | 542 | 23 |

The 38 include files two days old, which Bazarr had rescanned many times. It is not a scan delay: it
is the name.

The consequence is not cosmetic. Bazarr keeps searching every provider for a Chinese subtitle the
title already has, on a schedule, forever; and if it ever finds one it writes a second file beside
the one this service made.

## The decision

A translate job writes `<video>.<lang>.srt` - the plain name, the same one a **convert job**, Bazarr
and a download write.

What the name used to carry is kept in a `translations` table in the service's own database, keyed
by the path of the file written, holding the source subtitle and its language, the backend and model
that did the work, and when. A panel asks the table by path.

## Why a table is better than the name, and not merely different

- The name could only ever say that a file was *shaped* like one this service writes. A hand-made
  `Movie.(AI).zh-TW.srt` read as this service's own, and a test asserted that limitation rather than
  fixing it. A row is written where a job actually saved a file.
- The name carried one bit. The table carries which subtitle was read, which language it was in,
  and which model wrote it - the question "which of these did my own model translate, and how" now
  has a real answer, where before it had a filename.

## Consequences

- `done_subtitle_paths` names one file where it named two, and `existing_translation_paths` one
  where it named two. A translate job still skips a title that already has that file unless
  overwrite is asked for, so a plain `zh-TW.srt` from any source still stops a job, as under
  ADR 0005.
- Overwrite now overwrites the plain file, where it used to write the `(AI)` file and leave a plain
  one beside it untouched. A title with a human Chinese subtitle and no `(AI)` file was already
  skipped rather than overwritten, so this changes nothing unless overwrite is asked for explicitly.
- The **awaiting scan mark** names that one file whichever op wrote it, so `jobs.BadgeTargets` no
  longer carries `ai_written`.
- `sidecar_reading` no longer answers `ai`. It is left on the reading and filled by whoever builds
  the page, from the table.
- Translations written before this change keep their `(AI)` names. They are still listed, and still
  read for their language, but they no longer count as done for their title and no row describes
  them: both are fixed by renaming them to the plain name and recording them, which
  `scripts/adopt_ai_named_translations.py` does.
- `Movie(AI).<lang>.srt` - the shape written for a source subtitle naming no language, which
  Jellyfin never listed anyway - is no longer written at all. `Movie.srt` now translates to
  `Movie.<lang>.srt`.
- Jellyfin loses the "(AI)" title in its subtitle menu. That is the thing ADR 0005 bought, and it is
  given up deliberately: the service's own pages still say which files it wrote, and they can now
  say it truthfully.
