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

`benchmark.requests` sends **production's own chunk boundaries**. It fills the whole
source's paragraph list, keeps the chunks a reference cue reaches, and spreads the ones
it sends evenly across that covered region, chosen by position alone, so a repeat run
still changes the model and never the material.

**`size` still bounds the paragraphs a run stores**, as it always did. A chunk is
indivisible, so the budget is a ceiling the chunks fit under rather than a count to hit:
`_within_budget` widens the spread one chunk at a time and keeps the last spread that
fits. Each spread is taken over all the candidates rather than walked forward from the
first, because a run must not sample the opening of a title and stop. One floor: a run
always sends at least one request, so a case whose single chunk holds more covered
paragraphs than `size` stores more than `size` rows.

This budget is the whole reason the change is affordable, and leaving it out was a real
mistake caught in review. Without it, `size` bounds only calls: on a synthetic 1200-cue,
300-paragraph source at `PARAGRAPH_TARGET_CHARS=2000` (24 chunks), the default `size` of
30 kept every chunk and translated **1200 of 1200 cues, 46,800 characters** — the whole
film, against 4,680 characters before this change. That is the same order as the "49k
characters against 3.8k" that ADR 0002 measured when it *rejected* sampling chunks for
making every model translate the whole title, reached by a different route. With the
budget the same source gives 3 requests, 27 rows and 4,212 characters: fewer calls than
before, a corpus the size it always was, and each request job-sized at about 1,400
characters.

Taking production's boundaries rather than opening a window at each sampled paragraph is
the decision inside the decision. A window that merely *measures* 2000 characters is
job-sized without being a job's request; a model that renumbers from the start of
whatever it is handed is asked the same question either way, but a model whose failure
depends on where a scene begins is not. Production's boundaries also give disjointness
for nothing: chunks partition the paragraph list, so a chunk is either sent once or not
at all, where per-paragraph windows on a short case — every paragraph of which has
reference cover — would have overlapped many times over.

What production's boundaries do not give is a guarantee that every request is job-*sized*.
A title's last chunk, and a chunk `_fit_chunk` cut out of an over-long paragraph, are
short. A run's requests are the sizes a job's requests are, which is the point, and that
is a distribution rather than a floor.

Every covered paragraph in a chosen chunk is scored. A dropped, merged or renumbered
line anywhere in a job-sized reply is the failure being measured, and any one paragraph
is one of a dozen the reply had to keep straight. An uncovered
paragraph the chunk carries is still sent — the chunk has to be job-shaped or it measures
nothing — and is then dropped rather than stored: 0002's rule that no paragraph without a
reference cue reaches a chrF pair is what keeps a case near `MIN_COVERAGE` from dragging
the corpus figure down, and it is unchanged.

## What this costs, in the places a reader will trip over it

**A run of a given `size` now sends far fewer requests, at far fewer places in the
title.** That is the real trade. Where a run used to send `size` one-paragraph requests
scattered across the runtime, it now sends a handful of job-sized ones: 3 instead of 30
on the source measured above. Fewer places, much more evidence at each, and the same
corpus size. An operator who wants more places raises `size`. The daily-limit check, the
per-iteration guard and the progress fraction all count requests
(`main.run_benchmark_job`), and the unanswered-everything message says requests too.
`sample_size` remains a paragraph ceiling, and a run's `paragraphs` count can exceed it
only by the one over-full chunk the floor allows.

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
unit to do.

It is recorded per row rather than per run, and a single run **can** mix the two — the
first draft of this ADR claimed it could not, which was wrong. A run queues one job per
case and model at once, and a restart fails only the job that was running
(`jobs.py`: `WHERE status = 'running'`), so a run begun before this change and resumed
after it would hold `sample_size` paragraphs for its first model and the chunks of a few
requests for the others, and `_models` would rank those unequal pools as one comparison.
`benchmark.mixes_request_shapes` is therefore checked before a benchmark job writes
anything: a job that would add the second shape to such a run fails with "This run was
started before a request became a filled chunk; start a new run to compare models".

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
- **Keep every chunk a sampled paragraph falls in, with no row budget** (rejected, after
  being built and reviewed): it is what Plan A's cost estimate implied — "still <= 30
  requests, so the same call budget" — and the estimate was true about calls and silent
  about tokens. Measured, it translates the whole title at the default size. Rejected for
  the reason 0002 rejected chunk sampling.
- **Request a filled chunk, score each covered paragraph in it, under a paragraph budget**
  (chosen).

## Consequences

A run stores about as many rows as before for the same `size` and sends roughly a tenth
as many requests. `paragraphs` is still the row count and `sample_size` the ceiling they
were fitted under; the two agree less exactly than they did, because chunks are
indivisible.

A run samples far fewer places in a title than it used to. That is the cost of asking for
job-sized replies under an unchanged corpus budget, and it is the thing to revisit first
if a run's figures start looking noisy between repeats.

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
