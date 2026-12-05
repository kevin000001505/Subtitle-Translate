# A benchmark run samples paragraphs, not the filled chunks a job sends

A **translate job** fills each request with consecutive whole **paragraphs** up to
`PARAGRAPH_TARGET_CHARS` (2000 English characters by default): on a 1200-cue film,
23 requests instead of 246. A **benchmark run** does not. It samples, sends and
scores one paragraph per request — a median of about 140 characters — and it will
keep doing so. `main` passes bare `get_smart_chunks` to `benchmark.sample` and
`benchmark.read_pair` deliberately; it is not an oversight left behind by the
filling change.

The reason is **coverage**. A case is registered against a reference subtitle that
was authored independently, and `MIN_COVERAGE` admits one that overlaps as little
as 60% of the source's paragraphs. `benchmark.sample` keeps only the units a
reference cue actually overlaps, because a unit with no reference cue cannot be
scored against anything. A paragraph is the largest unit for which that filter
still means something. A filled chunk spans a dozen or more paragraphs, so a
reference cue almost anywhere inside it makes the whole chunk count as covered,
and every uncovered paragraph it carries goes to the model, comes back translated,
and lands in the chrF pair with no reference text opposite it.

That is measurable. A synthetic pair isolating this one variable — a reference
mirroring the source cue-for-cue on the paragraphs it covers, and a model that
translates every line flawlessly — scores:

| reference overlaps | `coverage()` | flawless model, paragraphs | flawless model, filled chunks |
| --- | --- | --- | --- |
| 95% of paragraphs | 0.93 | 100.0 | 99.2 |
| 75% of paragraphs | 0.73 | 100.0 | 93.4 |
| 60% of paragraphs | 0.60 | 100.0 | 87.3 |

Under paragraphs a flawless model's ceiling does not move with the case's coverage.
Under filled chunks it does, and a run pools every case into one corpus chrF, so a
case registered near the floor would pull every model's figure down by an amount
that says nothing about any model. The absolute ceilings here are an artefact of
synthetic text; the column that matters is that one of them is flat and the other
is not.

Two further findings decided it:

- **A sample of filled chunks is not a sample.** A title holds only 9 filled chunks
  at 400 cues and 25 at 1200, against `DEFAULT_SAMPLE_SIZE` of 30, so
  `_evenly_spaced` returns all of them: every model in the run would translate the
  whole title, about 13 times the text (49k characters against 3.8k in the probe).
  Lowering `DEFAULT_SAMPLE_SIZE` does not recover a sample, because the grouping
  itself caps how many units exist.
- **Evidence per contract failure gets 14 times more expensive.** A reply missing
  one `[ID]` line is classified `unusable` and scored `chrf=None`, so one dropped
  line discards its whole unit. Discarding 140 characters of evidence is cheap;
  discarding 2000 is not.

`coverage` stays paragraph-based for the same reason, and the numbers are starker
there: measured over filled chunks it reads 1.0 even when only 40% of the source's
paragraphs have a reference cue, and does not drop below 0.92 until 20%. It would
wave through exactly the reference-from-another-release that `MIN_COVERAGE` exists
to refuse.

## Considered options

- **Sample filled chunks, so a run's request matches a job's** (rejected): the
  honest version of "measure what production does", and the reason the question was
  asked. Rejected on the three findings above, not on cost.
- **Request a filled chunk, score each paragraph inside it** (not taken here; taken
  since, in ADR 0003): separates the two jobs the unit currently does — what the model is asked
  for in one round trip, and what a figure is recorded over. It would close the gap
  below without the dilution and without changing the stored unit. It is real work:
  `evaluate_reply` classifies one reply against one unit, and `add_result` writes
  one row per unit, so a chunk reply would have to be split into a row per paragraph
  with its own status while retries stayed per request.
- **Sample paragraphs** (chosen): one paragraph per request, scored against the
  reference cues overlapping it, and `DEFAULT_SAMPLE_SIZE` left at 30.

## Consequences

**A run does not measure how a model holds the `[ID]` contract over a job-sized
request, and that gap is real.** The `unusable` and `echoed` categories are
length-sensitive: a small local model that keeps 3 lines numbered and in order may
drop lines, merge two speakers or renumber from 1 across the 40-odd lines of a
2000-character chunk. A run asks no model to do that, so a model it ranks well can
still fail a real job in the one way filling made more likely. A run ranks
translation quality per exchange; it does not certify length robustness. Closing
that is the second option above, and it is a change to how a reply is scored, not a
change to the sampled unit.

**This consequence is closed by ADR 0003**, which takes that second option: a run
requests the filled chunk a job sends and scores each covered paragraph inside it.
The decision recorded here is unchanged - the sampled and scored unit is still a
paragraph, and `coverage` is still measured over paragraphs.

Stored runs stay comparable, which is the other half of the choice: every run ever
recorded took its figures over paragraphs, `benchmark_results.paragraph` holds a
paragraph index, and `benchmark_runs` records `sample_size` without a unit beside
it. Changing the unit would have silently made old and new rows incomparable while
every column kept its name. Any future change of unit has to write the unit into
the run record first. ADR 0003 does that with the `benchmark_results.request`
column, which is NULL on every row a run wrote while it sent one paragraph per
request.

The divergence was recorded in the **Paragraph** and **Chunk** glossary entries,
because the call sites read like a mistake: a reader who finds `fill_chunks` in
`translate_single_subtitle` and bare `get_smart_chunks` in the two benchmark calls
would otherwise reasonably "fix" it. Since ADR 0003 the divergence is narrower and
those entries say so: a run requests a chunk as a job does, and the one bare
`get_smart_chunks` call left is the one `read_pair` uses to measure `coverage`.
