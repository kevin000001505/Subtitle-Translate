# Simplified Chinese is the last source language, for Traditional Chinese only

Status: accepted. Extends ADR 0006.

A title whose only subtitle was Simplified Chinese could not be translated: the **source languages** were English and Japanese, and a **clean job** on such a title queued a translation that failed. Simplified Chinese is now a third one, sent to the model like any other.

- **Last in the order.** English and Japanese are read first, as before. Like every sidecar, a Simplified one is read before OpenSubtitles is searched or a track extracted.
- **For `zh-TW` only.** Translating Korean out of Chinese is not something anybody asked for.
- **Found by its text.** `.zh.srt` and `.chi.srt` do not say which Chinese they are, and a `.zh-TW.srt` can be mislabelled. A path posted to `/translate` is still read by its name.
- **Chinese has its own cue filter.** The tests that drop typesetting fragments count Latin letters, and dropped 好 and 谢谢 as fragments. A Chinese source keeps every cue holding a Chinese character.
- **Echoes are counted on the lines that had to change.** 你好 is the same in both scripts, so an unchanged line only counts against the model when it holds a Simplified-only character. One that slips through a translated line is converted with OpenCC.

A **convert job** (OpenCC, no model) stays what it was.
