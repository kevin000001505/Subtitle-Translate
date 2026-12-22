# A clean job judges the text, and removes nothing before a Traditional subtitle exists

Status: accepted

A library filled by several tools shows a viewer a dozen subtitles per title when they want one: Traditional Chinese, in Mandarin. A **clean job** removes the rest. It is the first job here that takes the operator's files away, so most of its rules are about when not to.

## The text decides, not the name

Elsewhere a **listed sidecar**'s name is the only thing that says what it is. Here it is not enough: `.zh-TW.srt` files with Simplified text in them are part of what the job exists to fix. `subtitle_language.check_by_rules` counts characters: scripts, characters that exist only in Simplified, and Cantonese against Mandarin function words. It answers only when the count is clear.

What is left goes to a **language checker**: a self-hosted chat model by default, or Jev when the operator saves a TypeSafe key. TranslateGemma cannot be one, because its template only translates. Rules come first because they are free and fast, and because every question to a second local model makes llama-swap change models.

A name can only make a file more doubtful: one named `zh-HK` is not called Taiwanese without a checker agreeing.

## When nothing is removed

- **No full Traditional subtitle on disk.** English is what a translation reads, so removing first could leave a title with nothing. The job queues a translation and a second clean job behind it. The second one queues nothing more, so a failing translation cannot loop.
- **Nobody could place the file.** It is kept and named in the message. An unreachable checker therefore costs a cleaner folder, never a subtitle.
- **The only Traditional file is partial:** named `forced`, `signs` or `songs`, or holding under a quarter of the longest `.srt`'s lines.

## Removed files are moved

They go to `queue_data/removed_subtitles`, under the folders they had, and nothing there is overwritten or expires. Text subtitles are small, and a wrong answer can be copied back.

## Embedded tracks stay

Removing a track from inside a video means rewriting the whole video file. That is a different size of risk and of work, so the job only says how many there are.
