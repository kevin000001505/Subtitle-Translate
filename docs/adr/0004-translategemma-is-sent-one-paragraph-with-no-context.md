# TranslateGemma is sent one paragraph per request, with no context lines

Every other model gets the filled **chunk** (`fill_chunks`) with the **context lines**
before it. TranslateGemma does not: a **translate job** sends it each **paragraph** as a
request of its own, and sends no context lines at all (`main.sends_one_paragraph`,
`TranslateGemmaClient._translate_request`).

## Why

TranslateGemma's chat template takes no instructions, so the context lines were
prepended to the material with nothing to mark them as context, and the model was
handed 40-odd `[ID]` lines at once. On a benchmark of five English movies with
hand-made zh-TW references (About Time, Bohemian Rhapsody, The Wolf of Wall Street,
Elemental, The Life List; 122 scored paragraphs, translategemma-27b Q6_K), the same
paragraphs were sent three ways:

| Request shape | Paragraphs on the right cues (blind review of 40) | Paragraphs with chrF < 5 | Time |
|---|---|---|---|
| Filled chunk + context lines (before this change) | 30 | 30 | 772 s |
| Filled chunk, no context lines | 29 | 28 | 746 s |
| One paragraph, no context lines | **40** | **14** | 710 s |

With a filled chunk, text from other lines of the scene landed on a paragraph's own
cues. Removing the context lines alone did not help; sending one paragraph at a time
did. One paragraph per request was no slower, because the model's time is spent
generating, not on the round trips.

## Consequences

- A **benchmark run** samples the same filled chunks for every model, so every model is
  still scored on the same paragraphs, but asks TranslateGemma for each covered
  paragraph in a chunk separately and does not send the uncovered ones
  (`main._benchmark_requests`). Its rows carry their own paragraph's index as
  `request`.
- A TranslateGemma paragraph's first line is translated without the lines before it.
  The benchmark above shows that costs less than the misplaced lines did.
- Translategemma-27b had likely seen Elemental's official zh-TW subtitles in training:
  sent one paragraph at a time it reproduced 7 of 29 Elemental paragraphs word for word.
  Leave Elemental out of any TranslateGemma comparison or fine-tuning set.
