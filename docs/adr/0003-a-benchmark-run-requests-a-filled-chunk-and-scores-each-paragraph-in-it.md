# A benchmark run requests a filled chunk and scores each paragraph in it

ADR 0002 kept the **paragraph** as the unit a **benchmark run** samples and scores, and
recorded the cost of that in its own consequences: a run never asked any model to hold
the `[ID]` contract over a request the size a **translate job** sends, so a model it
ranked well could still fail a real job in the one way chunk filling made more likely.
It named the fix and left it open — "request a filled chunk, score each paragraph inside
it". That is now taken.

A run's request is the **chunk** `main.filled_paragraphs` assembles, the same grouping
`fill_chunks` gives a translate job: consecutive whole paragraphs up to
`PARAGRAPH_TARGET_CHARS`, never over `PARAGRAPH_MAX_CHARS`. Each covered paragraph in
that chunk is then classified and scored on its own cue ids. The sampled and scored unit
is unchanged, which is 0002's decision and is not reopened here; what changed is the
round trip.

## The assembly rule

`benchmark.sample` keeps its job exactly: `size` covered paragraphs, evenly spaced over
the region the reference covers, chosen by position alone, so a repeat run still changes
the model and never the material. `benchmark.requests` then sends **production's own
chunk boundaries** — it fills the whole source's paragraph list and keeps every chunk
that holds at least one sampled paragraph.

Taking production's boundaries rather than opening a window at each sampled paragraph is
the decision inside the decision. A window that merely *measures* 2000 characters is
job-sized without being a job's request; a model that renumbers from the start of
whatever it is handed is asked the same question either way, but a model whose failure
depends on where a scene begins is not. Production's boundaries also give disjointness
for nothing: chunks partition the paragraph list, so two sampled paragraphs in one chunk
produce one request instead of two overlapping windows — which matters most on a short
case, where `sample` returns *every* covered paragraph and per-paragraph windows would
overlap many times over.

Every covered paragraph in the chunk is scored, not only the sampled one. A dropped,
merged or renumbered line anywhere in a job-sized reply is the failure being measured,
and the sampled paragraph is one of a dozen the reply had to keep straight. An uncovered
paragraph the chunk carries is still sent — the chunk has to be job-shaped or it measures
nothing — and is then dropped rather than stored: 0002's rule that no paragraph without a
reference cue reaches a chrF pair is what keeps a case near `MIN_COVERAGE` from dragging
the corpus figure down, and it is unchanged.

## What this costs, in the places a reader will trip over it

**`sample_size` counts requests now, not stored rows.** A run's `paragraphs` count is no
longer its `sample_size`: several sampled paragraphs share a chunk, and every covered
paragraph that chunk carries gets a row. The call budget is the thing `size` protects and
it is unaffected — at most one request per sampled paragraph, and in practice fewer,
since the commit that introduced filling measured a 1200-cue film as 23 chunks against
246 paragraphs. A run stores more evidence for the same number of calls. The daily-limit
check, the per-iteration guard and the progress fraction therefore all count requests
(`main.run_benchmark_job`), and the unanswered-everything message says requests too.

**Retries belong to the request.** One round trip was spent twice whatever the chunk
carried. `benchmark_results` gains a nullable `request` column — the index of the chunk's
first paragraph — and every row of a chunk stores the chunk's retry count, so a row read
on its own still says what its answer cost. `_summary` then counts each request once
rather than summing the column, which would multiply one retry by the paragraphs that
rode along. Rows with `request` NULL were a request each and are counted by their own
paragraph.

**Figures either side of this change are not taken over the same corpus.** 0002's other
half was that stored runs stay comparable, and this change does not change the unit a
figure is recorded over — a row is still one paragraph, scored against the reference cues
overlapping it — but it does change how many of them a run of a given `sample_size`
holds, and a corpus chrF pools every scored row. A run from before this change and a run
after it are both honest and are not the same measurement. The `request` column is the
discriminator: NULL on every row written while a run sent one paragraph per request. That
is the "write the unit into the run record first" that 0002 asked any future change of
unit to do, and it is per row rather than per run because a single run never mixes the
two.

## Considered options

- **Open a 2000-character window at each sampled paragraph** (rejected): job-*sized*
  requests without being job-*shaped* ones, and it needs its own disjointness rule to
  stop windows overlapping on a short case. Production already groups paragraphs into
  requests; borrowing that grouping is both more faithful and less code.
- **Send the chunk but score only the sampled paragraph in it** (rejected): this keeps a
  run's stored rows and its corpus identical to every earlier run's, which is a real
  advantage and the reason it was weighed. It was rejected because it throws away the
  evidence the change exists to collect — a model that drops lines only in the paragraphs
  the sample did not land on would look clean — and because `evaluate_reply` already
  classifies one reply against one paragraph's cue ids, so scoring the neighbours costs
  nothing but rows.
- **Sample filled chunks, so the scored unit is a chunk** (rejected in 0002, still
  rejected): the dilution, the sample that is not a sample, and the 14-times-dearer
  evidence per contract failure are all recorded there. This ADR takes none of it back.
- **Request a filled chunk, score each covered paragraph in it** (chosen).

## Consequences

A run stores more rows than before for the same `size`, and anything that reads
`paragraphs` off a run as "how big was the sample" is now wrong; `sample_size` is the
number to read.

`coverage` still takes the bare paragraph grouping, through the one
`get_smart_chunks` call `read_pair` makes at registration, for the reason 0002 gives:
measured over chunks, coverage reads near 1.0 whatever the reference is, and would wave
through the reference-from-another-release it exists to refuse. That call site is
deliberately *not* changed by this ADR, and the comment on it says so.

`PARAGRAPH_TARGET_CHARS=0` still puts one paragraph in each chunk, for a run as for a
job. That is what the `one_request_per_paragraph` fixture sets, and it is how the tests
whose subject is one paragraph per request — progress, context lines, per-paragraph
contract failures, the retry total, the daily-limit requeue — keep testing that subject
after this change.
