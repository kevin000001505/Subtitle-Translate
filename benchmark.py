"""Benchmark material: the titles a benchmark run could score, and how they were found.

Candidate discovery answers from what the media server already listed - an item's
listed sidecars (GLOSSARY) - and opens no file, so the Benchmark tab can never hang
on a stalled media folder. Registration, which does read files, is a separate and
explicitly operator-driven step.
"""
import hashlib
import os
import sqlite3
import time
from pathlib import Path

import pysubs2
from sacrebleu.metrics import CHRF

from subtitle_files import (language_name, naming_status, sidecar_langs, sidecar_named, sidecar_spelling,
                            subtitle_suffix)


def candidates(titles, episodes_by_show, source_lang: str, target_lang: str) -> list[dict]:
    """Every title holding a listed sidecar in both languages, each as the tab shows it."""
    found = (_candidate(item, source_lang, target_lang, **shown)
             for _owner, item, shown in _offerable(titles, episodes_by_show))
    return [entry for entry in found if entry]


def _offerable(titles, episodes_by_show):
    """Every item the tab could offer: the title it belongs to, the item itself, and
    what the tab names it by.

    A movie is one item. Each episode of a show is its own: a show is not one piece
    of dialogue, and a rolled-up card would hide which of its episodes hold a pair."""
    for title in titles:
        if title.kind == "movie":
            yield title, title, {"kind": "movie", "name": title.name}
        else:
            for episode in episodes_by_show.get(title.id, []):
                yield title, episode, {"kind": "episode", "name": episode.name, "show": title.name,
                                       "season": episode.season, "number": episode.number}


def _candidate(item, source_lang: str, target_lang: str, **shown) -> dict | None:
    """This item as the tab shows it, or None when it holds no pair.

    An item with no video file is nobody's material, whatever the server lists
    beside it: a benchmark scores the dialogue of a file."""
    if not item.path:
        return None
    spellings = sorted(filter(None, (sidecar_spelling(item.path, path)
                                     for path in item.subtitle_paths)))
    source = _side(spellings, source_lang)
    target = _side(spellings, target_lang) or _unrecognised(spellings)
    if source is None or target is None:
        return None
    return {"id": item.id, **shown, "source": source, "target": target}


def _side(spellings: list[str], lang: str) -> dict | None:
    """One side of a pair, as the tab shows it: the naming that matched this
    language, or None when none of these sidecars can be that language.

    The naming is read back out of the spelling that matched, never assumed from
    the language asked for, because that is the whole point of reporting it. The
    status word is `subtitle_files.naming_status` - the same three words a subtitle
    reading (GLOSSARY) and a title's subtitle entries (GLOSSARY) answer with - so
    every tab and every panel describe one naming the same way."""
    matches = [(len(sidecar_langs(spelling)), spelling) for spelling in spellings
               if lang in sidecar_langs(spelling)]
    if not matches:
        return None
    # A spelling that names one language is read ahead of one that names two, so a
    # library part way through a rename is reported by the naming a run would read.
    _, spelling = min(matches)
    return {"naming": subtitle_suffix(spelling), "status": naming_status(spelling)}


def _unrecognised(spellings: list[str]) -> dict | None:
    """The first sidecar here that no alias recognises, as the target side.

    A naming the aliases do not know is far more likely to be the reference the
    operator means than a reason to say the library holds nothing: an empty list
    would have them conclude they have no benchmark material when they have plenty.
    So it is offered, named, and marked for them to judge."""
    unknown = [spelling for spelling in spellings if not sidecar_langs(spelling)]
    if not unknown:
        return None
    return {"naming": subtitle_suffix(unknown[0]), "status": naming_status(unknown[0])}


DEFAULT_SAMPLE_SIZE = 30
# A pair whose coverage falls below this is refused at registration: a reference
# from a different release scores every model near zero, and that symptom is
# indistinguishable from every model being bad.
MIN_COVERAGE = float(os.getenv("BENCHMARK_MIN_COVERAGE", "0.6"))


def selected(titles, episodes_by_show, source_lang: str, target_lang: str, *, kind: str, item_id: str):
    """What registration will read for this selection: (item, name, candidate) each.

    A show expands to every episode of it, so registering a show registers every
    episode that holds a pair - and an episode that holds only one side comes back
    with a candidate of None, to be reported rather than silently left out.

    The pair is re-discovered here, from the same listings the candidate list
    answered from, so registration takes a server, a kind and an id and never a
    file path: a caller must not be able to point registration at a file of their
    own choosing."""
    for owner, item, shown in _offerable(titles, episodes_by_show):
        if kind == "show":
            if shown["kind"] != "episode" or owner.id != item_id:
                continue
        elif shown["kind"] != kind or item.id != item_id:
            continue
        yield item, case_title(shown), _candidate(item, source_lang, target_lang, **shown)


def case_title(shown: dict) -> str:
    """What a case is called in the case list and the jobs panel.

    An episode is named by its show and its number, as a translate job names one:
    "Good News" alone says nothing about which show a score belongs to."""
    if shown["kind"] != "episode":
        return shown["name"]
    return f"{shown['show']} S{shown['season']:02d}E{shown['number']:02d}"


# ================= REGISTRATION: READING THE PAIR =================

def read_pair(video_path: str, source_naming: str, target_naming: str, paragraphs,
              size: int = DEFAULT_SAMPLE_SIZE) -> dict:
    """Open both subtitles and return the snapshot a case is made of: the
    reference's own text, its hash, and the coverage measured against the source.

    This is the one part of a benchmark that reads the media folder, so it runs in
    the media pool (GLOSSARY) on an explicit operator action and never during a
    page load. `paragraphs` is the service's paragraph grouping, passed in because
    it lives in main."""
    source = read_source(video_path, source_naming)
    data = _read_bytes(sidecar_named(video_path, target_naming))
    text = _decode(data)
    return {"text": text, "hash": _hash(data),
            "coverage": coverage(source, pysubs2.SSAFile.from_string(text), paragraphs, size)}


def read_source(video_path: str, source_naming: str):
    """The case's source subtitle, read from disk now.

    Only the reference is snapshotted at registration, so the source is the one
    thing a run has to open - in the media pool (GLOSSARY) like every other
    media-folder read in this module, and through the same bytes-then-decode step
    the snapshot was taken with, so a run reads a file the way registration read it.
    """
    return pysubs2.SSAFile.from_string(_decode(_read_bytes(sidecar_named(video_path, source_naming))))


def disk_hash(video_path: str, target_naming: str) -> str | None:
    """What the reference file hashes to now, or None when there is no such file.

    Media pool only, like read_pair: this is the explicit check an operator asks
    for, never something a page does."""
    try:
        return _hash(_read_bytes(sidecar_named(video_path, target_naming)))
    except OSError:
        return None


def _read_bytes(path: str) -> bytes:
    """Read a subtitle file. Through Path, so it is a media-folder open like every
    other read this service makes of one."""
    return Path(path).read_bytes()


def _hash(data: bytes) -> str:
    """The hash a case stores beside its snapshot, and the one the file on disk is
    checked against later: the bytes themselves, so a reference re-encoded or
    re-downloaded is seen to have changed whatever its name and timestamps say."""
    return hashlib.sha256(data).hexdigest()


def _decode(data: bytes) -> str:
    """A subtitle file as text. utf-8 is what Bazarr, OpenSubtitles and this service
    all write; a byte that is not utf-8 is replaced rather than refused, so one
    oddly encoded reference cannot fail a whole show's registration - and the cue
    count the case reports is there for the operator to notice it by."""
    return data.decode("utf-8-sig", errors="replace")


def coverage(source, reference, paragraphs, size: int = DEFAULT_SAMPLE_SIZE) -> float:
    """The share of the sampled source paragraphs that hold an overlapping reference cue.

    The sample here spans the source subtitle's WHOLE runtime: `size` paragraphs
    evenly spaced across every paragraph it holds, or all of them when it holds
    fewer. It is deliberately NOT restricted to the region the reference covers.

    A benchmark run's own sample (issue #65) is a different sample, drawn from the
    paragraphs that DO have reference cover - it has to be, since a paragraph with
    no reference cue cannot be scored. Measuring coverage over that same region
    would make coverage ~1.0 by construction and could never catch the reference
    from a different release that this number exists to catch.

    The size of the sample is not visible in the number: an evenly spaced sample
    over the whole runtime and every paragraph of that runtime agree to within one
    paragraph, whatever the pair. It is a sample because the glossary defines
    coverage over one, and because a feature-length pair is thousands of cues
    against thousands of cues."""
    sampled = _evenly_spaced(paragraphs(source), size)
    if not sampled:
        return 0.0
    covered = sum(_is_covered(reference, paragraph) for paragraph in sampled)
    return round(covered / len(sampled), 4)


def _evenly_spaced(items: list, size: int) -> list:
    """`size` of these, spread evenly from the first to the last; all of them when
    there are no more than `size`."""
    if size < 1 or not items:
        return []
    if len(items) <= size:
        return list(items)
    if size == 1:
        return [items[0]]
    step = (len(items) - 1) / (size - 1)
    return [items[round(i * step)] for i in range(size)]


def _is_covered(reference, paragraph) -> bool:
    """Whether any reference cue overlaps this paragraph's span.

    Two independently authored subtitles never share cue boundaries, so overlap -
    not equality - is what says the reference has something to say here."""
    start, end = paragraph[0][1].start, paragraph[-1][1].end
    return any(cue.start < end and cue.end > start for cue in reference)


# ================= STORAGE: THE REGISTERED TEST CASES =================

def _connect(db_file):
    conn = sqlite3.connect(db_file, timeout=10)
    conn.row_factory = sqlite3.Row
    # WAL, per ADR 0001: one SQLite file, and the mode is a property of the file,
    # so every connection to it sets the same mode the job queue does.
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init(db_file):
    _init_cases(db_file)
    _init_runs(db_file)


def _init_cases(db_file):
    with _connect(db_file) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS benchmark_cases (
            id INTEGER PRIMARY KEY, server TEXT NOT NULL, item_id TEXT NOT NULL,
            title TEXT NOT NULL, video_path TEXT NOT NULL, source_lang TEXT NOT NULL,
            target_lang TEXT NOT NULL, source_naming TEXT NOT NULL, target_naming TEXT NOT NULL,
            reference_text TEXT NOT NULL, reference_hash TEXT NOT NULL,
            reference_disk_hash TEXT, reference_checked_at REAL,
            coverage REAL NOT NULL, created_at REAL NOT NULL)""")


def add_case(db_file, *, server, item_id, title, video_path, source_lang, target_lang,
             source_naming, target_naming, reference_text, reference_hash, coverage) -> dict:
    """Store one registered case, and answer with it as the case list shows it."""
    now = time.time()
    with _connect(db_file) as conn:
        cursor = conn.execute(
            "INSERT INTO benchmark_cases (server, item_id, title, video_path, source_lang,"
            " target_lang, source_naming, target_naming, reference_text, reference_hash,"
            " reference_disk_hash, reference_checked_at, coverage, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (server, item_id, title, video_path, source_lang, target_lang, source_naming,
             target_naming, reference_text, reference_hash,
             # The file was just read and the snapshot is a copy of it, so the case
             # starts out matching the disk: a check now would say exactly this.
             reference_hash, now, coverage, now))
        return _case(conn.execute("SELECT * FROM benchmark_cases WHERE id = ?",
                                  (cursor.lastrowid,)).fetchone())


def record_check(db_file, case_id, found: str | None):
    """Store what the reference file hashed to just now - None when it is gone - so
    the case list can report a reference that no longer matches its snapshot
    without opening a file itself."""
    with _connect(db_file) as conn:
        conn.execute("UPDATE benchmark_cases SET reference_disk_hash = ?, reference_checked_at = ?"
                     " WHERE id = ?", (found, time.time(), case_id))


def cases(db_file) -> list[dict]:
    """Every registered case, oldest first, read from stored data alone.

    No file is opened here: this answers a page, and no page asks the media pool
    (GLOSSARY) for anything."""
    with _connect(db_file) as conn:
        return [_case(row) for row in
                conn.execute("SELECT * FROM benchmark_cases ORDER BY id").fetchall()]


def case(db_file, case_id) -> dict | None:
    """One registered case with the reference text it snapshotted, or None when no
    such case is registered.

    The case list leaves the snapshot's text out - a hundred episodes of subtitle is
    nobody's page - but a run needs the text itself, and it is the case's own copy
    that a run is scored against, never the file on disk. So this is the one way
    into it, and nothing outside this module reads the table."""
    with _connect(db_file) as conn:
        row = conn.execute("SELECT * FROM benchmark_cases WHERE id = ?", (case_id,)).fetchone()
        return {**_case(row), "reference_text": row["reference_text"]} if row else None


def remove(db_file, case_id) -> bool:
    """Drop this case and the snapshot it holds. False when no such case is registered.

    The snapshot goes with the case: it was a copy taken for this case alone, and a
    case nobody can reach is not something to score against."""
    with _connect(db_file) as conn:
        return conn.execute("DELETE FROM benchmark_cases WHERE id = ?", (case_id,)).rowcount > 0


def _case(row) -> dict:
    """One case as the API shows it.

    The snapshot's own text is not in here - a case list of a hundred episodes
    would carry a megabyte of subtitle nobody is reading - but its cue count is, so
    the operator can see what the case actually holds."""
    return {"id": row["id"], "server": row["server"], "item_id": row["item_id"],
            "title": row["title"], "video_path": row["video_path"],
            "source_lang": row["source_lang"], "target_lang": row["target_lang"],
            "source_naming": row["source_naming"], "target_naming": row["target_naming"],
            "coverage": row["coverage"], "created_at": row["created_at"],
            "reference": {"hash": row["reference_hash"],
                          "cues": _cue_count(row["reference_text"]),
                          "status": _reference_status(row),
                          "checked_at": row["reference_checked_at"]}}


def _reference_status(row) -> str:
    """Whether the file this case was registered from is still the text the case holds.

    matched / changed / missing is what the operator needs to know before trusting
    two runs months apart against each other. unchecked is the honest answer for a
    case whose file has not been read since - nothing here opens a file."""
    if row["reference_checked_at"] is None:
        return "unchecked"
    if not row["reference_disk_hash"]:
        return "missing"
    return "matched" if row["reference_disk_hash"] == row["reference_hash"] else "changed"


def _cue_count(text: str) -> int:
    """How many cues the snapshot holds, for the operator to recognise it by."""
    try:
        return len(pysubs2.SSAFile.from_string(text))
    except Exception:       # a report field, never a decision: an unparseable snapshot reads as none
        return 0


# ================= THE RUN: ITS SAMPLE, ITS PROMPT, ITS RESULTS =================

def _scored_paragraph(reference, index: int, paragraph) -> dict:
    """One paragraph as a run stores it: where it sits in the source, its cues, its
    own text, and whatever the reference says across its span."""
    return {"index": index, "cues": paragraph,
            "source": _cue_text(sub for _, sub in paragraph),
            "reference": _cue_text(_overlapping(reference, paragraph))}


def requests(source, reference_text: str, paragraphs, chunks,
             size: int = DEFAULT_SAMPLE_SIZE) -> list[dict]:
    """The requests this run sends: `size` paragraphs' worth of the filled chunks a
    translate job would send, evenly spaced across the region the reference covers,
    each carrying the paragraphs inside it that the reference covers and that are
    therefore scored.

    A chunk here is production's own grouping, passed in as `chunks`
    (main.filled_paragraphs) for the same reason `paragraphs` is: there is one
    notion of a request's chunk and a benchmark does not invent another. So a run
    asks a model for exactly what a job asks it for, and ADR 0002's open consequence
    - that a run never saw a model hold the `[ID]` contract over 40-odd lines - is
    closed.

    `size` still bounds the paragraphs a run stores, not the requests it sends: a
    chunk carries a dozen paragraphs, so a run of a given size now sends a handful
    of job-sized requests where it used to send `size` tiny ones. Fewer places in
    the title, more evidence at each, and the corpus a figure is taken over stays
    the size it always was - which is what keeps a run's cost and its figures
    comparable with every run before it (ADR 0003).

    A chunk is indivisible, so the budget is a ceiling the chunks have to fit under
    rather than a count to hit exactly, and a run always sends at least one request:
    when even one chunk holds more covered paragraphs than `size`, that chunk is
    still sent whole and the run stores more than `size` rows.

    Selection is by position alone, so the same case and the same size always choose
    the same chunks - a repeat run changes the model, never the material. A chunk
    with no covered paragraph is never a candidate, and an uncovered paragraph
    inside a chosen chunk is sent with it - the chunk has to be job-shaped or it
    measures nothing - and then dropped rather than stored: a paragraph with no
    reference cue cannot be scored against anything, which is ADR 0002's rule and
    the reason the scored unit stays a paragraph.

    This is NOT the coverage sample: that one spans the whole runtime on purpose
    (see coverage). `reference_text` is the case's own snapshot, never the file on
    disk, so a reference replaced since registration cannot move a score.
    """
    reference = pysubs2.SSAFile.from_string(reference_text)
    grouped = list(paragraphs(source))
    candidates, first = [], 0
    for group in chunks(grouped):
        held = range(first, first + len(group))
        first += len(group)
        scored = [index for index in held if _is_covered(reference, grouped[index])]
        if scored:
            candidates.append((held, scored, group))
    return [{"index": held[0],
             "cues": [cue for paragraph in group for cue in paragraph],
             "paragraphs": [_scored_paragraph(reference, index, grouped[index])
                            for index in scored]}
            for held, scored, group in _within_budget(candidates, size)]


def _within_budget(candidates, size: int) -> list:
    """As many evenly spaced candidate chunks as `size` stored paragraphs pays for,
    and never fewer than one.

    Chunks hold different numbers of covered paragraphs, so this grows the spread
    one chunk at a time and keeps the last one that fits rather than solving for the
    closest total: a budget, not an optimum. Each spread is `_evenly_spaced` over
    all the candidates, so widening it re-spreads across the whole covered region
    instead of walking forward from the first chunk - a run must not sample the
    opening of a title and stop.
    """
    if not candidates:
        return []
    kept = _evenly_spaced(candidates, 1)
    for count in range(2, len(candidates) + 1):
        spread = _evenly_spaced(candidates, count)
        if sum(len(scored) for _, scored, _ in spread) > size:
            break
        kept = spread
    return kept


def _overlapping(reference, paragraph):
    """The reference cues that have something to say about this paragraph: the ones
    overlapping its span, in their own order.

    Two independently authored subtitles merge and split lines, so one paragraph's
    reference is whatever the reference says across that span - never one cue
    matched to one cue."""
    start, end = paragraph[0][1].start, paragraph[-1][1].end
    return (cue for cue in reference if cue.start < end and cue.end > start)


def _cue_text(cues) -> str:
    """These cues as one piece of text, one line per cue: what the operator reads in
    a column, and what a score (issue #66) is taken over."""
    return "\n".join(cue.plaintext.strip() for cue in cues)


# The one prompt a benchmark run sends. Every model it compares is given this exact
# text - Gemini included, which production cannot do, because production builds
# Gemini's prompt inline and the local one inside the model client, and neither can
# name a source language other than English. TranslateGemma is the single exception:
# its chat template reads a template of its own (translate_gemma), on its own
# endpoint, so it is measured as it will actually be used.
#
# Both languages are named and given their code, because a model that is told only
# "Traditional Chinese" cannot tell which Chinese is wanted, and the `[ID] text`
# line contract is production's: the reply parser reads it.
PROMPT = """You translate {source_name} ({source_lang}) subtitles into {target_name} ({target_lang}).

RULES:
1. Format MUST be: [ID] Translated Text (e.g. [0] Translated line)
2. One output line per input line, each keeping its own [ID], in the same order.
3. Do not merge separate dialogue lines into one, and do not renumber them.
4. Output ONLY the translated [ID] lines: no explanations, no markdown.
5. Translate only the INPUT lines. PREVIOUS LINES are context.
{previous}
INPUT:
{batch}"""


def prompt(batch_text: str, source_lang: str, target_lang: str, previous_text: str = "") -> str:
    """The prompt for one paragraph: the `[ID] text` lines to translate, the lines
    just before them as context, and the two languages of the case.

    The source language is the case's own, which is the whole point: a prompt that
    says "English" over Japanese dialogue invalidates every figure the run produces."""
    previous = (f"\nPREVIOUS LINES (context only, do not translate):\n{previous_text}\n"
                if previous_text else "")
    return PROMPT.format(source_name=language_name(source_lang), source_lang=source_lang,
                         target_name=language_name(target_lang), target_lang=target_lang,
                         previous=previous, batch=batch_text)


def batch_text(request: dict) -> str:
    """One request's chunk as the model is given it: the `[ID] text` lines production
    sends, with the cue ids the reply is read back by.

    A chunk holds several paragraphs, so these are the lines of all of them at once -
    which is what makes a reply that renumbers or merges them visible at all."""
    return "\n".join(f"[{index}] {sub.text}" for index, sub in request["cues"])


def evaluate_reply(paragraph: dict, reply: str | None, parse) -> tuple[str, str]:
    """Classify one model's reply for one paragraph, returning (output, status).

    `status` is 'ok' when every visible cue came back with a non-empty translation
    and did not echo the source untranslated, or one of three contract-failure
    categories named after TranslationOutcome so the two read alike:
      - 'unanswered': no reply was received at all (reply is None)
      - 'unusable': reply lacked one or more visible [ID] lines it was given
      - 'echoed': reply returned the source untranslated

    Called once per covered paragraph of a request with that request's one reply:
    each paragraph is classified on the cue ids it holds, so one paragraph losing a
    line is unusable alone while its neighbours in the same reply keep their own
    status and their own figure. Everything the reply translated that this paragraph
    does not hold is dropped from `output` and never stored - the context lines, and
    the other paragraphs of the chunk.

    Per-paragraph classification is deliberately new work rather than reusing
    TranslationOutcome: that type counts chunks across a whole file and thresholds
    echo over every cue, so it cannot answer for one paragraph."""
    if reply is None:
        return "", "unanswered"
    translated = parse(reply)
    cues = paragraph["cues"]
    output = "\n".join(translated[index] for index, _ in cues if translated.get(index))
    visible = [(index, sub) for index, sub in cues if sub.plaintext.strip()]
    if not all(translated.get(index, "").strip() for index, _ in visible):
        return output, "unusable"
    word_cues = [(index, sub) for index, sub in visible if any(ch.isalpha() for ch in sub.plaintext)]
    unchanged = sum(
        translated[index].strip() in (sub.text.strip(), sub.plaintext.strip())
        for index, sub in word_cues
    )
    if word_cues and unchanged * 2 > len(word_cues):
        return output, "echoed"
    return output, "ok"


# ================= STORAGE: THE RUNS AND WHAT THEY FOUND =================

def _init_runs(db_file):
    with _connect(db_file) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS benchmark_runs (
            id INTEGER PRIMARY KEY, created_at REAL NOT NULL, sample_size INTEGER NOT NULL,
            prompt TEXT NOT NULL, temperature REAL NOT NULL)""")
        # One row per paragraph a model was given: the material, what came back, its
        # contract-failure classification, the request whose reply it was read out of,
        # retries consumed, and its own chrF when it satisfied the output contract.
        # Scores (#66), rankings (#67), and contract failure counts (#68) are read off
        # these rows, so none need a re-run.
        #
        # `request` is the index of the first paragraph of the chunk this row's reply
        # answered, so several rows share one. It is what tells a figure per request
        # from a figure per paragraph - retries are per request (ADR 0003) - and it is
        # also how a reader tells which side of that change a stored run is on: NULL
        # on every row written while a run sent one paragraph per request.
        conn.execute("""CREATE TABLE IF NOT EXISTS benchmark_results (
            id INTEGER PRIMARY KEY, run_id INTEGER NOT NULL, case_id INTEGER NOT NULL,
            backend TEXT NOT NULL, model TEXT NOT NULL, paragraph INTEGER NOT NULL,
            source_text TEXT NOT NULL, reference_text TEXT NOT NULL, output TEXT NOT NULL,
            chrf REAL, status TEXT NOT NULL DEFAULT 'ok', retries INTEGER NOT NULL DEFAULT 0,
            request INTEGER, created_at REAL NOT NULL,
            UNIQUE (run_id, case_id, backend, model, paragraph))""")
        # Migrate databases created by earlier slices (#65 had no chrf; #66/#67 had no
        # status or retries; everything before ADR 0003 had no request).
        # CREATE TABLE IF NOT EXISTS leaves existing tables untouched.
        columns = {row[1] for row in conn.execute("PRAGMA table_info(benchmark_results)")}
        if "chrf" not in columns:
            conn.execute("ALTER TABLE benchmark_results ADD COLUMN chrf REAL")
        if "status" not in columns:
            conn.execute("ALTER TABLE benchmark_results ADD COLUMN status TEXT NOT NULL DEFAULT 'ok'")
        if "retries" not in columns:
            conn.execute("ALTER TABLE benchmark_results ADD COLUMN retries INTEGER NOT NULL DEFAULT 0")
        if "request" not in columns:
            conn.execute("ALTER TABLE benchmark_results ADD COLUMN request INTEGER")


def start_run(db_file, *, sample_size: int, prompt: str, temperature: float) -> int:
    """Open a run and answer with its id.

    The prompt and the temperature are stored with the run, not read off the code
    later: a run from last month was made with the prompt and the temperature of
    last month, and comparing it against one taken today means knowing that."""
    with _connect(db_file) as conn:
        cursor = conn.execute(
            "INSERT INTO benchmark_runs (created_at, sample_size, prompt, temperature)"
            " VALUES (?, ?, ?, ?)", (time.time(), sample_size, prompt, temperature))
        return cursor.lastrowid


def add_result(db_file, *, run_id, case_id, backend, model, paragraph,
               source_text, reference_text, output, status: str = "ok", retries: int = 0,
               request: int | None = None) -> bool:
    """Store what one model said about one paragraph. Returns False without writing
    if the run has been deleted meanwhile, so deleting a run mid-job leaves no
    orphan rows behind.

    The row stays per paragraph however large the request was: one reply over a
    filled chunk writes a row for each covered paragraph it carried, each with its
    own status and its own chrF, and all of them naming the same `request` and
    carrying that request's `retries`. A row is then honest read on its own - it
    says what its own answer cost - and `_summary` counts each request once
    (ADR 0003).

    Written as each paragraph comes back rather than at the end, so a run cut short
    by a restart keeps every paragraph it had already finished. A paragraph answered
    twice replaces its own row instead of appearing twice.

    A contract failure (status != 'ok') receives chrf=None and never contributes to
    a model's headline or per-case chrF: "translated badly" and "could not follow
    the output contract" stay separate problems."""
    score = corpus_chrf([(output, reference_text)]) if status == "ok" else None
    with _connect(db_file) as conn:
        if conn.execute("SELECT 1 FROM benchmark_runs WHERE id = ?", (run_id,)).fetchone() is None:
            return False
        conn.execute(
            "INSERT OR REPLACE INTO benchmark_results (run_id, case_id, backend, model, paragraph,"
            " source_text, reference_text, output, chrf, status, retries, request, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (run_id, case_id, backend, model, paragraph, source_text, reference_text,
             output, score, status, retries, request, time.time()))
        return True


def runs(db_file) -> list[dict]:
    """Every run, newest first, with how many paragraphs it holds."""
    with _connect(db_file) as conn:
        return [_run(row) for row in conn.execute(
            "SELECT runs.*, COUNT(results.id) AS paragraphs FROM benchmark_runs runs"
            " LEFT JOIN benchmark_results results ON results.run_id = runs.id"
            " GROUP BY runs.id ORDER BY runs.id DESC").fetchall()]


def run(db_file, run_id) -> dict | None:
    """One run, what it says about each model, and every paragraph it holds - or None
    when there is no such run.

    The figures are worked out here, on every read, from the paragraphs the run
    stored: a headline chrF per model and that model's figure per case. Nothing is
    frozen while a run is going, so a run part way through reports what it has so
    far, and presenting the same run's figures another way never needs it run again.

    The paragraphs come back in reading order - case, then model, then the
    paragraph's own place in the subtitle - so source, reference and output line up
    as the operator reads down them."""
    with _connect(db_file) as conn:
        row = conn.execute("SELECT * FROM benchmark_runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            return None
        results = conn.execute(
            "SELECT results.*, cases.title AS case_title FROM benchmark_results results"
            " LEFT JOIN benchmark_cases cases ON cases.id = results.case_id"
            " WHERE run_id = ? ORDER BY results.case_id, results.backend, results.model,"
            " results.paragraph", (run_id,)).fetchall()
        return {**_run(row), "models": _models(results),
                "results": [_result(r) for r in results]}


def run_exists(db_file, run_id) -> bool:
    """Whether this run is still stored: a run can be deleted while its jobs are
    still queued, and a job for a deleted run must not write orphan rows back."""
    with _connect(db_file) as conn:
        return conn.execute("SELECT 1 FROM benchmark_runs WHERE id = ?", (run_id,)).fetchone() is not None


def mixes_request_shapes(db_file, run_id) -> bool:
    """Whether this run already holds a paragraph that was answered one-per-request,
    before a request became a filled chunk (ADR 0003).

    A run queues one job per case and model at once, and a restart fails only the
    job that was running: the rest stay queued and resume on whatever code comes
    back up. So a run begun before this change and finished after it would hold
    `sample_size` paragraphs for its first model and every covered paragraph of a
    handful of chunks for the others, and `_models` would rank those unequal pools
    against each other as though they were one comparison. A job that would add the
    second shape to such a run is failed instead of silently poisoning the run's
    figures.
    """
    with _connect(db_file) as conn:
        return conn.execute(
            "SELECT 1 FROM benchmark_results WHERE run_id = ? AND request IS NULL LIMIT 1",
            (run_id,)).fetchone() is not None


def remove_run(db_file, run_id) -> bool:
    """Forget this run and every paragraph it collected. False when no such run exists."""
    with _connect(db_file) as conn:
        conn.execute("DELETE FROM benchmark_results WHERE run_id = ?", (run_id,))
        return conn.execute("DELETE FROM benchmark_runs WHERE id = ?", (run_id,)).rowcount > 0


def _run(row) -> dict:
    """One run as it is listed or read: what it was made with, and how many
    paragraphs it holds.

    `paragraphs` counts stored rows and is not `sample_size`. `sample_size` is the
    ceiling a run's chunks had to fit under, and a chunk is indivisible, so a run
    that sent one over-full chunk holds more rows than its size (ADR 0003)."""
    record = {"id": row["id"], "created_at": row["created_at"], "sample_size": row["sample_size"],
              "prompt": row["prompt"], "temperature": row["temperature"]}
    if "paragraphs" in row.keys():
        record["paragraphs"] = row["paragraphs"]
    return record


def _result(row) -> dict:
    """One paragraph of a run, as the operator reads it: the material, the model,
    what that model made of it, its contract status, the request it was answered in,
    retries consumed, and chrF.

    `chrf` is None for a contract failure (excluded from scoring) or for a
    paragraph stored before the figures existed. `retries` is the request's, so
    paragraphs that shared a reply report the same number and the run's own figure
    counts it once. `request` is None for a paragraph stored before a run sent
    filled chunks (ADR 0003)."""
    return {"case_id": row["case_id"], "case": row["case_title"], "backend": row["backend"],
            "model": row["model"], "paragraph": row["paragraph"], "source": row["source_text"],
            "reference": row["reference_text"], "output": row["output"], "chrf": row["chrf"],
            "status": row["status"], "retries": row["retries"], "request": row["request"]}


# ================= THE FIGURES: CHRF OVER THE STORED ROWS =================

def corpus_chrf(pairs) -> float:
    """The corpus-level chrF of these (output, reference) pairs: ONE score over the
    whole set, taken by pooling every pair's character n-gram counts.

    chrF scores character n-grams, so it needs no word tokeniser and tells a
    near-match from a mismatch on unsegmented Chinese and Japanese - which is why it
    is the metric here rather than BLEU.

    This is NOT the mean of per-pair scores, and not the mean of any grouping of
    them: a case of four paragraphs and a case of one are not equal evidence, and a
    mean of chrF figures is not a chrF figure. Every number a run reports - the
    headline per model and each per-case one - is this function over a different
    subset of the same stored rows.

    `pairs` holds at least one pair. Every caller has a paragraph in hand: a run with
    no paragraph at all reports no model rather than a figure of nothing.
    """
    return round(CHRF().corpus_score([output for output, _ in pairs],
                                     [[reference for _, reference in pairs]]).score, 2)


def _models(rows) -> list[dict]:
    """Each model this run sent to, ordered by its headline corpus-level chrF
    highest first, with models having no scored paragraphs last and ties broken by
    backend and model.

    Computed here, on read, from the stored rows - never frozen into a column while
    the run was going - so the same run answers a differently presented figure
    without being run again."""
    grouped = {}
    for row in rows:
        grouped.setdefault((row["backend"], row["model"]), []).append(row)
    figures = [_model_figures(backend, model, model_rows)
               for (backend, model), model_rows in grouped.items()]
    return sorted(figures, key=lambda m: (m["chrf"] is None, -(m["chrf"] or 0.0),
                                          m["backend"], m["model"]))


def _contract_failures(rows) -> dict:
    """Per-category contract-failure counts for a set of paragraph rows."""
    unusable = sum(row["status"] == "unusable" for row in rows)
    unanswered = sum(row["status"] == "unanswered" for row in rows)
    echoed = sum(row["status"] == "echoed" for row in rows)
    return {"total": unusable + unanswered + echoed,
            "unusable": unusable, "unanswered": unanswered, "echoed": echoed}


def _summary(rows) -> dict:
    """Aggregate score, contract-failure counts, and retries over a set of rows.

    Only rows with status == 'ok' contribute to chrF: a model with some failures
    still reports a corpus chrF over the paragraphs it did answer, and a model with
    none reports chrf=None beside its failure counts.

    `paragraphs` counts rows and is no longer a run's sample_size: a request is a
    filled chunk and every covered paragraph in it is stored (ADR 0003)."""
    ok_rows = [row for row in rows if row["status"] == "ok"]
    return {
        "paragraphs": len(rows),
        "scored": len(ok_rows),
        "chrf": corpus_chrf(_scored(ok_rows)) if ok_rows else None,
        "contract_failures": _contract_failures(rows),
        "retries": _retries(rows),
    }


def _retries(rows) -> int:
    """Retries consumed over these rows, counting each request once.

    A retry is a round trip spent twice, and a round trip is a request - not a
    paragraph. Every paragraph of a filled chunk carries that chunk's count so a
    row read alone still says what its answer cost, which means summing the column
    would multiply one retry by the paragraphs that rode along. Rows written before
    a run sent filled chunks have request = None and were a request each, so they
    are counted by their own paragraph (ADR 0003)."""
    per_request = {}
    for row in rows:
        request = row["request"]
        key = (row["case_id"], request if request is not None else ("paragraph", row["paragraph"]))
        # max, not assignment: a chunk's rows carry the same count when they were
        # written in one pass, but a run resumed under a different
        # PARAGRAPH_TARGET_CHARS can leave one key's rows split between two
        # attempts, and the larger count is the one that was really spent.
        per_request[key] = max(per_request.get(key, 0), row["retries"])
    return sum(per_request.values())


def _model_figures(backend: str, model: str, rows) -> dict:
    """One model's figures: the headline over all its scored paragraphs, its
    contract-failure counts and retries beside it, and each case's own figures
    underneath.

    The headline hides which case a model struggled with, so both are reported. A
    per-case figure is a corpus score over that case's scored paragraphs alone -
    never a share of the headline, and the headline is never a mean of these."""
    by_case = {}
    for row in rows:
        by_case.setdefault((row["case_id"], row["case_title"]), []).append(row)
    return {"backend": backend, "model": model, **_summary(rows),
            "cases": [{"case_id": case_id, "case": title, **_summary(case_rows)}
                      for (case_id, title), case_rows in by_case.items()]}


def _scored(rows) -> list[tuple]:
    """The (output, reference) pairs a figure is taken over, in reading order."""
    return [(row["output"], row["reference_text"]) for row in rows]
