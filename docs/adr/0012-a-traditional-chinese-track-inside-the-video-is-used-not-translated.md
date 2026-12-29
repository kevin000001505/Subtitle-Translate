# A Traditional Chinese track inside the video is used, not translated

Status: accepted. Extends ADR 0006 and ADR 0010.

A remux can hold a Traditional Chinese text track that nothing here looked at: a **badge** counts files, so the title read `missing`, and a **translate job** spent a model on its English. A translate job writing `zh-TW` now looks inside the video first and writes such a track to `<video>.zh-TW.srt`. No model runs.

- **The tag or the Title has to say Traditional.** `chi` and `zho` say only "Chinese", so for those the Title decides. Cantonese and Hong Kong tracks do not count, as in a **clean job** (ADR 0009).
- **The text has the last word.** A track that reads as Simplified, Hong Kong or another language is passed over. One too short or too mixed to place is taken at its word.
- **Never a partial track.** Signs, forced and commentary tracks are left out, and so is one with under a quarter of the longest text track's cues, where the muxer counted them.
- **Two requests still translate.** One that names the subtitle to translate, as Bazarr's hook does, and an overwrite of a file that already is Traditional: that operator is asking for the model's version.
- **It is not recorded as a translation**, so no page puts the AI mark on it.

An image track (PGS, VobSub, DVB) is never chosen, here or as a **source subtitle**: ffmpeg cannot write one as text. A video whose only track in a source language is an image has no source inside it, rather than having its first text track, in some other language, read as English.
