from fastapi import FastAPI, BackgroundTasks, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import AfterValidator, BaseModel, Field
from typing import Annotated
import uvicorn
import opencc
import os
import pysubs2
import logging
import sqlite3
import time
import asyncio
import functools
import re
import hmac
import json
import shutil
import bisect
import collections
import uuid
import subprocess
from contextlib import asynccontextmanager
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Literal
import requests
from pydantic import model_validator
import jobs
import benchmark
import seerr
import subtitle_language
import translations
from media_servers import JELLYFIN_IMAGE_SUBTITLE_CODECS, MediaServerError, configured_servers
from subtitle_fetch import OpenSubtitlesClient, OpenSubtitlesError
from translate_gemma import (DEFAULT_PARALLEL_REQUESTS, TEMPERATURE, TRANSLATE_GEMMA_MODEL,
                             TranslateGemmaClient, list_models,
                             models_url as llama_swap_models_url, uses_translategemma_prompt)
from subtitle_files import (DEFAULT_TARGET_LANG, LANGUAGES, PARTIAL_NAMINGS, SIMPLIFIED_LANG, SOURCE_LANG, SOURCE_LANGS,
                            canonical_lang, convert_source, done_subtitle_paths,
                            existing_translation_paths, is_source_subtitle, is_video_file,
                            language_name, naming_status, output_subtitle_path,
                            partial_subtitle_path, preferred_source_subtitles, sidecar_langs,
                            sidecar_named, sidecar_reading, sidecar_subtitle_path, source_langs,
                            stream_lang_spellings, strip_source_suffix, subtitle_source_lang,
                            subtitle_suffix, subtitles_beside, TEXT_SUBTITLE_SUFFIXES,
                            VIDEO_SUFFIXES)

try:
    from google import genai
except ImportError:
    genai = None

# ================= CONFIGURATION =================

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")

client = genai.Client(api_key=GEMINI_API_KEY) if (GEMINI_API_KEY and genai) else None

# TranslateGemma (local llama.cpp server)
translate_gemma_client = TranslateGemmaClient()

# Which translator to use by default: "translatemgemma" or "gemini"
TRANSLATOR_BACKEND = os.getenv("TRANSLATOR_BACKEND", "translatemgemma")

# The OpenCC conversion a convert job (GLOSSARY) applies, by the script its source is written
# in. Only the Simplified route is configurable, so a self-hoster can ask for Taiwan glyphs
# with mainland wording kept (s2tw) or Hong Kong glyphs (s2hk) instead of the default Taiwan
# phrasing. The Traditional route is always t2tw and is not a preference: measured against
# opencc-python-reimplemented 0.1.7, s2twp rewrites the correct Taiwan term 游標 (cursor) to
# 遊標, and s2t does the same, because the mapping is one-directional and misfires on
# Traditional input. t2tw leaves 游標 alone and is idempotent.
OPENCC_SIMPLIFIED_MODE = os.getenv("OPENCC_SIMPLIFIED_MODE", "s2twp")
CONVERSION_MODES = {"simplified": OPENCC_SIMPLIFIED_MODE, "traditional": "t2tw"}

# How much of a Chinese file's text a character-level Simplified-to-Traditional conversion has to
# rewrite before that file is read as Simplified, when its name says only "Chinese". A share of
# all the CJK characters is the signal and no single character is, because the signal is noisy per
# character and decisive per file. The characters in TAIWAN_VARIANT_CHARACTERS are not counted;
# measured against opencc-python-reimplemented 0.1.7 in this container with them excluded,
# Traditional text dense in Taiwanese place names scores 0.000, ordinary Traditional prose 0.000,
# Traditional prose dense in other variants the mapping rewrites (群, 峰, 床, 秘, 里, 占) 0.190,
# ordinary Simplified prose 0.477 and Simplified prose written mostly in characters both scripts
# share 0.316.
#
# 0.25 sits between those two groups with room on each side: it tolerates up to a quarter of the
# file being some further variant character nobody has identified yet - 台 and 游 are the two that
# have been - while keeping a 1.26x margin under the lowest Simplified measurement. It is not
# raised past that, because the failure on the Simplified side is the silent one: a Simplified
# file read as Traditional goes to t2tw, which leaves it Simplified, and is published as the
# operator's `zh-TW` sidecar with `done` beside it.
SIMPLIFIED_TEXT_RATIO = 0.25

# Characters a character-level Simplified-to-Traditional conversion rewrites even though they
# are already correct Traditional: s2t maps 台 to 臺 and 游 to 遊, which are Traditional variants
# of Traditional characters, not Simplified forms. 台北 and 台灣 are the everyday Taiwan spellings
# and 游標 the correct Taiwan term for a cursor, so counting these as Simplified evidence reads
# Taiwanese place names as mainland Chinese: measured in this container, a correct Traditional
# sample dense in them scores 0.193 with them counted and 0.000 without. They are excluded from
# the evidence count only - whichever mode a file is routed to still converts them normally.
TAIWAN_VARIANT_CHARACTERS = set("台游")

# How many CJK characters a file has to hold before that share is measured at all. Below it the
# job refuses to route the file rather than guess, because the false positives are reachable at
# these lengths: measured against opencc-python-reimplemented 0.1.7, a character-level conversion
# rewrites a handful of ordinary correct Traditional characters to another Traditional variant -
# 群 to 羣, 峰 to 峯, 秘 to 祕, 占 to 佔 - and only the two named in TAIWAN_VARIANT_CHARACTERS are
# excluded from the count. One such character puts a file of up to 3 CJK characters over
# SIMPLIFIED_TEXT_RATIO, two a file of up to 7, three a file of up to 11; a realistic sidecar
# holds far more text than that and routes correctly. The reverse is worse because it is silent:
# Simplified text too short to clear the ratio would be routed to t2tw, which leaves it
# Simplified, and a still-Simplified file would be published as the operator's `zh-TW` sidecar
# reported `done`.
MIN_CJK_FOR_MEASUREMENT = 50

# What a plausible Chinese subtitle is written with, as codepoint ranges: the CJK ideographs, the
# rarer blocks a personal or place name can need, the compatibility ideographs, and CJK and
# fullwidth punctuation. ASCII - every cue number, timestamp, digit and Latin name - and
# whitespace are plausible in any subtitle and are allowed separately below.
PLAUSIBLE_SUBTITLE_RANGES = ((0x4e00, 0x9fff),      # CJK Unified Ideographs
                             (0x3400, 0x4dbf),      # Extension A, for rare name characters
                             (0x20000, 0x2fa1f),    # Extension B and beyond, same reason
                             (0xf900, 0xfaff),      # CJK Compatibility Ideographs
                             (0x3000, 0x303f),      # CJK punctuation, including the ideographic space
                             (0xff00, 0xffef))      # fullwidth and halfwidth forms

# The Unicode private use area. No font agrees on what these mean, so no subtitle anyone can read
# is written with them, and a legacy codec that lands in here landed there by accident.
PRIVATE_USE_AREA = (0xe000, 0xf8ff)

# How large a share of a candidate decode's script-bearing characters - everything that is not
# ASCII and not whitespace - may fall outside PLAUSIBLE_SUBTITLE_RANGES before that decode is
# rejected as not this file read right. Legacy CJK mojibake is what this catches, and it is why
# "it decoded, holds no NUL and parses" is not enough: wrong-codec output is still CJK-shaped,
# and pysubs2 only needs an SRT's ASCII timing lines to parse it. Measured in this container
# against the samples this rule was specified from: the Big5 bytes of 我用滑鼠和軟體打開這個檔案
# read as gb18030 come out as иノ菲公㎝硁砰ゴ秨硂郎 - Cyrillic, katakana, a squared-cm symbol and
# private-use characters - and score 0.389; GB18030 Simplified read as big5 scores up to 0.25;
# EUC-JP Japanese scores 0.935 under gb18030 and 0.065 under big5. Genuine utf-8, GB18030, Big5
# and UTF-16 Chinese subtitles all score 0.000, because Chinese subtitle text is CJK, ASCII and
# punctuation and nothing else, so the threshold sits low rather than in the middle of a gap.
IMPLAUSIBLE_SCRIPT_RATIO = 0.05

# The byte order marks that say a file is UTF-16, little-endian first. A `.srt` carrying one is
# a real subtitle a Windows tool wrote, so it is read as UTF-16 and converted, rather than being
# offered to an encoding that would turn it into characters nobody can read.
UTF16_BOMS = (b"\xff\xfe", b"\xfe\xff")

# The least of an existing `zh-TW` sidecar's cues an overwrite may replace it with. An overwrite
# is asked for to redo a conversion, so a result of about the same size is what it is for; a
# result a fraction of the size means the source was not the same subtitle at all - a
# signs-and-songs track of a few cues, beside a full translation of several hundred - and
# replacing one with the other destroys work a model was paid for and leaves no copy. Below this
# share the job refuses and names both counts instead.
OVERWRITE_MIN_CUE_FRACTION = 0.5

# OpenSubtitles: the English subtitle a job can download instead of extracting. All three are
# empty by default, and without an API key the step is skipped entirely.
OPENSUBTITLES_API_KEY = os.getenv("OPENSUBTITLES_API_KEY", "")
OPENSUBTITLES_USERNAME = os.getenv("OPENSUBTITLES_USERNAME", "")
OPENSUBTITLES_PASSWORD = os.getenv("OPENSUBTITLES_PASSWORD", "")


@dataclass(frozen=True)
class Translator:
    """Which model translates a subtitle.

    backend is "llama-swap" (a local model behind the OpenAI-compatible API)
    or "gemini"; model is that backend's model id. gemini_fallback retries a
    failed local chunk on Gemini."""
    backend: str
    model: str
    gemini_fallback: bool = False


@dataclass
class TranslationOutcome:
    """What translate_single_subtitle did; truthy when the file was saved."""
    ok: bool = False
    limit: bool = False          # stopped at the Gemini daily limit
    failed_chunks: int = 0       # chunks whose reply lacked their exact [ID] lines
    unanswered_chunks: int = 0   # failed chunks the model never answered
    unusable_chunks: int = 0     # failed chunks it answered unusably
    echoed: bool = False         # most visible cues came back as the English
    cancelled: bool = False      # the operator stopped the job; nothing was saved
    completed_chunks: int = 0    # chunks that came back, counted when a run is cancelled
    reviewed_chunks: int = 0     # short chunks put to the reviewing model
    accepted_chunks: int = 0     # of those, the ones it said to let through
    corrected_chunks: int = 0    # of those, the ones it filled the gaps in
    total_chunks: int = 0
    reason: str = ""             # why nothing was attempted

    def __bool__(self):
        return self.ok


def default_translator() -> Translator:
    """The translator the app used before it could be chosen per request."""
    if TRANSLATOR_BACKEND == "gemini" and client is not None:
        return Translator(backend="gemini", model=GEMINI_MODEL)
    return Translator(backend="llama-swap", model=TRANSLATE_GEMMA_MODEL, gemini_fallback=True)

# --- PLAYBACK SYNC CONTROL ---
# Set to -1000 to show Chinese subtitles 1 second EARLIER.
# If they are still late, try -1500. If too early, try -500.
TIME_OFFSET_MS = -500 

# LIMITS
DAILY_LIMIT = 9500  
LIMIT_HEADROOM = 100   # queued Gemini work starts only while more calls than this remain
# A pause longer than this between two cues ends a paragraph: one
# exchange of dialogue, translated together in one request.
GAP_THRESHOLD_MS = int(os.getenv("PARAGRAPH_GAP_MS", "2000"))
ECHO_MIN_CUES = 3      # unchanged lines needed before a partly unchanged file counts as echoed
# What a cue's visible text needs before a model is asked to translate it. `is_translatable` says
# why there are two tests rather than one letter count.
MIN_TRANSLATABLE_LETTERS = 2
# A song is typeset a syllable at a time in romaji, one cue per syllable and two layers deep.
# Nothing in one such cue separates it from a real short line by length alone - "wa" and "Hi" are
# both two letters - so two things do: case, which `reads_as_syllable` reads off the cue, and
# repetition, which `karaoke_tokens` reads off the file for a song typeset in capitals. A syllable
# is no longer than KARAOKE_MAX_LETTERS; one repeated KARAOKE_MIN_REPEATS times is no real line.
KARAOKE_MIN_REPEATS = 8
KARAOKE_MAX_LETTERS = 4
# How many times one chunk is asked for before the job gives up on it. A reply that arrives but
# leaves some of the cues it was sent untranslated fails the whole file under require_all, and one
# such reply in 65 threw 64 good chunks away; asking again costs one request and usually answers.
CHUNK_ATTEMPTS = int(os.getenv("CHUNK_ATTEMPTS", "3"))

# A chunk that still falls short after CHUNK_ATTEMPTS is usually missing one line of many, or has
# merged two, rather than having mistranslated the lot - and under require_all that one line throws
# the whole episode away. So each short chunk goes to a second model for a verdict: either the gap
# does not matter and the chunk is let through, or the model sends back the lines that close it.
# A different model is asked on purpose: the one that produced the reply has already shown, over
# CHUNK_ATTEMPTS tries, that asking it again changes nothing.
REVIEW_MODEL = os.getenv("REVIEW_MODEL", "qwen4-35b-a3b-iqr-v4")
REVIEW_FAILED_CHUNKS = os.getenv("REVIEW_FAILED_CHUNKS", "1").lower() not in ("0", "false", "no")
# Every chunk of a run is written here, the ones that worked beside the ones that did not, so a
# failure can be read back after the job is over and so the reviewer can be shown what this file's
# own good answers look like. Only the newest CHUNK_STORE_KEEP runs are kept.
CHUNK_STORE_DIR = os.getenv("CHUNK_STORE_DIR", "/app/data/chunks")
CHUNK_STORE_KEEP = int(os.getenv("CHUNK_STORE_KEEP", "50"))
# How many lines of a chunk that worked are shown to the reviewer as this file's own example of a
# right answer. Enough to set the format and the register, not enough to crowd out the question.
REVIEW_EXAMPLE_LINES = int(os.getenv("REVIEW_EXAMPLE_LINES", "8"))
# The marks a line of speech carries that a typeset fragment does not. The dashes are here because
# a cut-off line ("Well-") is speech and carries nothing else to say so.
TRANSLATABLE_PUNCTUATION = ".?!,;:'\"\u2026\u2019\u2014\u2013"
# A paragraph longer than this (English characters) is cut at its longest
# pause, so one request fits the model's context (llama-server -c / --parallel).
MAX_CHUNK_CHARS = int(os.getenv("PARAGRAPH_MAX_CHARS", "4000"))
# How full a request's chunk is filled: consecutive paragraphs are sent
# together until the chunk holds this many English characters. Most paragraphs
# are a line or two, so one paragraph per request left a 4000-character budget
# carrying a couple of hundred characters and spent a whole round trip, a
# prompt preamble and (with Gemini) one of the day's calls on it. Raise it
# towards MAX_CHUNK_CHARS for fewer, larger requests; 0 sends one paragraph
# per request, as before.
CHUNK_TARGET_CHARS = int(os.getenv("PARAGRAPH_TARGET_CHARS", "2000"))
# English cues before a paragraph sent with it as context, so its first line
# is not translated blind. Their translations are dropped.
CONTEXT_LINES = int(os.getenv("CONTEXT_LINES", "4"))
DB_FILE = "/app/data/queue.db"

# SPEED SETTINGS
CONCURRENCY_LIMIT = 20 

# Setup
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger("SubtitleAPI")
sem = asyncio.Semaphore(CONCURRENCY_LIMIT)

# A BCP-47 style code such as "ja" or "zh-TW". It becomes part of the
# subtitle file name, so anything else (spaces, slashes, dots) is refused,
# and it is capped at the 35 characters RFC 5646 asks tags to fit in. Casing
# is normalised so "zh-tw" finds an existing "zh-TW" subtitle.
LangCode = Annotated[str, Field(pattern=r"^[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8})*$", max_length=35),
                     AfterValidator(canonical_lang)]

class SubtitleRequest(BaseModel):
    path: str
    target_lang: LangCode = DEFAULT_TARGET_LANG

class SyncRequest(BaseModel):
    path: str  # folder path
    priority: str = "auto"  # "srt", "audio", or "auto"
    target_lang: LangCode = DEFAULT_TARGET_LANG




# ================= SYNC JOB TRACKING =================

# job_id -> { status, total, current, files: [{name, status, method?, error?}], message?, synced?, failed?, finished_at? }
sync_jobs: dict = {}
SYNC_JOB_TTL_SECONDS = 3600  # drop finished jobs after 1h

def _prune_sync_jobs():
    now = time.time()
    stale = [
        jid for jid, j in sync_jobs.items()
        if j.get("finished_at") and (now - j["finished_at"]) > SYNC_JOB_TTL_SECONDS
    ]
    for jid in stale:
        sync_jobs.pop(jid, None)


def ffsubsync_command(video_path: str, target_srt: str, priority: str) -> tuple[list[str], str]:
    """The ffsubsync call that aligns target_srt in place, and its method:
    against the English subtitle ("srt") when allowed and present, otherwise
    against the video's audio. ffsubsync tells a subtitle reference by its
    extension; its old --srt flag is ambiguous in current releases."""
    en_srt = sidecar_subtitle_path(video_path, SOURCE_LANG)
    if priority in ("srt", "auto") and os.path.exists(en_srt):
        return ["ffsubsync", en_srt, "-i", target_srt, "-o", target_srt], "srt"
    return ["ffsubsync", video_path, "-i", target_srt, "-o", target_srt], "audio"


def subtitle_to_sync(video_path: str, lang: str) -> str | None:
    """The `lang` subtitle a sync job aligns: this service's own translation when there is one,
    otherwise the plain `<lang>.srt`, or None when the video has neither (done_subtitle_paths)."""
    return _first_existing(done_subtitle_paths(video_path, lang))


async def run_ffsubsync_with_progress(job_id: str, folder_path: str, priority: str,
                                     target_lang: str = DEFAULT_TARGET_LANG):
    """
    Run ffsubsync for all matching files in folder_path, updating sync_jobs[job_id]
    with per-file progress as each file completes.
    """
    job = sync_jobs[job_id]

    folder_there, video_count, files = await in_media_pool(_sync_candidates, folder_path, target_lang)
    if not folder_there:
        job["status"]      = "error"
        job["message"]     = f"Folder not found: {folder_path}"
        job["finished_at"] = time.time()
        return

    if not video_count:
        job["status"]      = "error"
        job["message"]     = "No video files (.mkv/.mp4) found in folder"
        job["finished_at"] = time.time()
        return

    if not files:
        job["status"]      = "error"
        job["message"]     = f"No {target_lang}.srt files found to sync"
        job["finished_at"] = time.time()
        return

    job["total"]   = len(files)
    job["current"] = 0
    job["files"]   = files
    job["status"]  = "running"

    synced = []
    failed = []

    for file_entry in files:
        video_file = file_entry["name"]
        file_entry["status"] = "processing"

        video_path = os.path.join(folder_path, video_file)
        target_srt = await in_media_pool(subtitle_to_sync, video_path, target_lang)
        if target_srt is None:
            file_entry["status"] = "failed"
            file_entry["error"]  = f"No {target_lang}.srt to sync"
            failed.append({"file": video_file, "error": file_entry["error"]})
            continue

        cmd, file_entry["method"] = await in_media_pool(ffsubsync_command, video_path, target_srt, priority)
        logger.info(f"SYNC: {file_entry['method']}-ref mode for {video_file}")

        try:
            result = await asyncio.to_thread(
                subprocess.run, cmd, capture_output=True, text=True, timeout=600
            )
            if result.returncode == 0:
                file_entry["status"] = "done"
                synced.append(video_file)
                logger.info(f"SYNC: Synced {video_file}")
            else:
                error_msg = (result.stderr or "unknown error")[:300]
                file_entry["status"] = "failed"
                file_entry["error"]  = error_msg
                failed.append({"file": video_file, "error": error_msg})
                logger.error(f"SYNC: Failed {video_file}: {error_msg}")
        except subprocess.TimeoutExpired:
            file_entry["status"] = "failed"
            file_entry["error"]  = "timed out"
            failed.append({"file": video_file, "error": "timed out"})
            logger.error(f"SYNC: Timeout for {video_file}")
        except FileNotFoundError:
            file_entry["status"] = "failed"
            file_entry["error"]  = "ffsubsync not installed"
            failed.append({"file": video_file, "error": "ffsubsync not installed"})
            job["status"]      = "error"
            job["message"]     = "ffsubsync is not installed"
            job["finished_at"] = time.time()
            return
        except Exception as e:
            file_entry["status"] = "failed"
            file_entry["error"]  = str(e)
            failed.append({"file": video_file, "error": str(e)})
            logger.error(f"SYNC: Error for {video_file}: {e}")

        job["current"] += 1

    job["status"]      = "done"
    job["synced"]      = synced
    job["failed"]      = failed
    job["message"]     = f"Synced {len(synced)} file(s), {len(failed)} failed"
    job["finished_at"] = time.time()
    logger.info(f"SYNC: {job['message']}")
    if synced:
        log_history(folder_path, "sync")


# ================= DATABASE & QUEUE LOGIC =================

def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS usage_log (timestamp REAL)''')
    c.execute('''CREATE TABLE IF NOT EXISTS job_queue
                 (id INTEGER PRIMARY KEY, path TEXT, status TEXT, added_at REAL)''')
    c.execute('''CREATE TABLE IF NOT EXISTS history
                 (id INTEGER PRIMARY KEY, path TEXT, operation TEXT, timestamp REAL)''')
    c.execute('''CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL)''')
    queue_columns = [row[1] for row in c.execute("PRAGMA table_info(job_queue)")]
    if "target_lang" not in queue_columns:
        c.execute(f"ALTER TABLE job_queue ADD COLUMN target_lang TEXT NOT NULL DEFAULT '{DEFAULT_TARGET_LANG}'")
    conn.commit()
    conn.close()
    interrupted_seerr_issues = jobs.init(DB_FILE)
    benchmark.init(DB_FILE)
    translations.init(DB_FILE)
    return interrupted_seerr_issues

PARALLEL_REQUESTS_KEY = "local_parallel_requests"
MAX_PARALLEL_REQUESTS = 64


def _saved_setting(key: str) -> str | None:
    conn = sqlite3.connect(DB_FILE, timeout=10)
    try:
        row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    finally:
        conn.close()
    return row[0] if row else None


def _save_setting(key: str, value: str) -> None:
    conn = sqlite3.connect(DB_FILE, timeout=10)
    try:
        conn.execute("INSERT INTO settings (key, value) VALUES (?, ?)"
                     " ON CONFLICT(key) DO UPDATE SET value = excluded.value", (key, value))
        conn.commit()
    finally:
        conn.close()


# Who a clean job (GLOSSARY) asks about a subtitle its own rules cannot place: a chat model on
# llama-swap, or Jev, TypeSafe's decision model, which needs an API key and is sent a sample of
# the subtitle's lines over the internet.
CHECKER_KEY = "language_checker"
CHECK_MODEL_KEY = "language_check_model"
TYPESAFE_API_KEY_KEY = "typesafe_api_key"
TYPESAFE_API_KEY = os.getenv("TYPESAFE_API_KEY", "")


def typesafe_api_key() -> str:
    """The key saved from the page, else the one in .env."""
    return _saved_setting(TYPESAFE_API_KEY_KEY) or TYPESAFE_API_KEY


def language_checker() -> str:
    """The checker in use. Jev without a key is no checker, so that falls back to the local model."""
    return "jev" if _saved_setting(CHECKER_KEY) == "jev" and typesafe_api_key() else "local"


def language_check_model() -> str:
    return _saved_setting(CHECK_MODEL_KEY) or REVIEW_MODEL


def saved_parallel_requests() -> int:
    """The number of requests the page last chose to send the local model at once,
    else LOCAL_PARALLEL_REQUESTS (4 when unset)."""
    saved = _saved_setting(PARALLEL_REQUESTS_KEY)
    try:
        return min(max(int(saved), 1), MAX_PARALLEL_REQUESTS) if saved else DEFAULT_PARALLEL_REQUESTS
    except ValueError:
        return DEFAULT_PARALLEL_REQUESTS


def save_parallel_requests(value: int) -> None:
    _save_setting(PARALLEL_REQUESTS_KEY, str(value))


def log_api_call():
    try:
        conn = sqlite3.connect(DB_FILE, timeout=10)
        c = conn.cursor()
        c.execute("INSERT INTO usage_log VALUES (?)", (time.time(),))
        conn.commit()
        conn.close()
    except Exception as e:
        logger.error(f"DB Log Error: {e}")

def get_calls_last_24h():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    cutoff = time.time() - (24 * 3600)
    c.execute("DELETE FROM usage_log WHERE timestamp < ?", (cutoff,))
    conn.commit()
    c.execute("SELECT COUNT(*) FROM usage_log")
    count = c.fetchone()[0]
    conn.close()
    return count

def add_to_queue(path, target_lang=DEFAULT_TARGET_LANG):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT id FROM job_queue WHERE path = ? AND target_lang = ? AND status = 'PENDING'",
              (path, target_lang))
    if c.fetchone() is None:
        c.execute("INSERT INTO job_queue (path, status, added_at, target_lang) VALUES (?, 'PENDING', ?, ?)",
                  (path, time.time(), target_lang))
        conn.commit()
        logger.info(f"QUEUE: Added {path} to queue.")
    conn.close()

def pop_from_queue():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT id, path, target_lang FROM job_queue WHERE status = 'PENDING' ORDER BY added_at ASC LIMIT 1")
    row = c.fetchone()
    if row:
        c.execute("UPDATE job_queue SET status = 'PROCESSING' WHERE id = ?", (row[0],))
        conn.commit()
        conn.close()
        return row[1], row[2]
    conn.close()
    return None

def mark_done_in_queue(path, target_lang=DEFAULT_TARGET_LANG):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("DELETE FROM job_queue WHERE path = ? AND target_lang = ?", (path, target_lang))
    conn.commit()
    conn.close()

def log_history(path: str, operation: str):
    try:
        conn = sqlite3.connect(DB_FILE, timeout=10)
        c = conn.cursor()
        c.execute("INSERT INTO history (path, operation, timestamp) VALUES (?, ?, ?)",
                  (path, operation, time.time()))
        conn.commit()
        conn.close()
    except Exception as e:
        logger.error(f"History log error: {e}")

def get_history(limit: int = 200):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT path, operation, timestamp FROM history ORDER BY timestamp DESC LIMIT ?", (limit,))
    rows = c.fetchall()
    conn.close()
    return [{"path": r[0], "operation": r[1], "timestamp": r[2]} for r in rows]

def is_translatable(sub) -> bool:
    """Whether this cue, read on its own, carries text a model can translate.

    A typeset track carries the episode's dialogue mixed into its typesetting, and the typesetting
    is what breaks a translate job: a sign is drawn a letter at a time, one cue per letter. The
    86 EIGHTY-SIX S01E12 dialogue track holds 4465 cues this way around some 400 lines of speech.
    Sent to a model they break the file twice over - they inflate a request past the reply it will
    write, so the answer arrives truncated and its chunk counts as failed, and the fragments handed
    back unchanged (there being nothing to translate in "t") count as echoed English, which fails a
    whole file on its own.

    MIN_TRANSLATABLE_LETTERS letters is the whole test here: two, not one, so a contraction ("I'm")
    is not thrown out for holding no two letters in a row, while a single letter, a lone "♪" and a
    bare number are. What this cannot see is karaoke, where every cue is a real two-letter token;
    `reads_as_syllable` and `karaoke_tokens` answer that, and `translatable_cues` applies all
    three."""
    return sum(ch.isalpha() for ch in sub.plaintext) >= MIN_TRANSLATABLE_LETTERS


def _is_bare_short(text: str) -> bool:
    """Whether this text is one bare token no longer than a syllable: no space and no punctuation
    to say it is speech, and at most KARAOKE_MAX_LETTERS letters."""
    return (" " not in text
            and not any(ch in TRANSLATABLE_PUNCTUATION for ch in text)
            and sum(ch.isalpha() for ch in text) <= KARAOKE_MAX_LETTERS)


def reads_as_syllable(text: str) -> bool:
    """Whether this text is a romaji syllable of typeset karaoke rather than a line of speech.

    Bare, no longer than a syllable, and all lower case. The case is what carries the distinction:
    an English subtitle writes even its shortest line with a capital or a mark - "Hi", "No.", "OK" -
    while a song typeset syllable by syllable is written as it is sung, in lower case. On these
    episodes this separates the two completely: of the cues it keeps, not one is a bare short token,
    and of the 652 it drops from S01E12 every one is romaji.

    The cost is a cue that really is one bare lower-case short word ("no" written without a mark),
    which stays English. That is worth it: letting one song through costs the episode its whole
    subtitle, and these files hold two of them."""
    return _is_bare_short(text) and text == text.lower()


def karaoke_tokens(subs) -> set:
    """The visible texts this file repeats so often, so short and so bare that they are a song
    typeset syllable by syllable, whatever case it was typeset in.

    `reads_as_syllable` already answers the lower-case kind, which is what these episodes carry.
    This is the second arm, for a song typeset with capitals, where only the file can tell: a
    syllable comes back KARAOKE_MIN_REPEATS times or more, while a real short line is said once or
    twice. Deliberately narrow, so a name called out all episode ("Teppy") is too long to be read
    this way and a short line said twice stays in."""
    counts = collections.Counter(sub.plaintext.strip() for sub in subs)
    return {text for text, seen in counts.items()
            if seen >= KARAOKE_MIN_REPEATS and _is_bare_short(text)}


def translatable_cues(subs, source_lang: str = SOURCE_LANG) -> list:
    """The `(index, cue)` pairs of this file a model should be asked about: the cues
    `is_translatable` keeps, less every one that reads as typeset karaoke.

    Those tests read Latin letters. In Chinese a one-character line ("好") is a whole line of
    speech, and a short one with no punctuation is how most lines are written, so a Chinese source
    keeps every cue that holds a Chinese character and puts only the rest to them."""
    if source_lang == SIMPLIFIED_LANG:
        latin = {i for i, _ in translatable_cues(subs)}
        return [(i, sub) for i, sub in enumerate(subs)
                if i in latin or _cjk_characters(sub.plaintext)]
    # `plaintext` is a regex pass over the cue's text, so each cue's is read once here rather than
    # once per test: on a typeset episode of several thousand cues that was most of the cost.
    plain = [sub.plaintext.strip() for sub in subs]
    counts = collections.Counter(plain)
    karaoke = {text for text, seen in counts.items()
               if seen >= KARAOKE_MIN_REPEATS and _is_bare_short(text)}
    return [(i, sub) for i, (sub, text) in enumerate(zip(subs, plain))
            if sum(ch.isalpha() for ch in text) >= MIN_TRANSLATABLE_LETTERS
            and not reads_as_syllable(text)
            and text not in karaoke]


# The marks a reply may carry around a syllable it did not translate: the ASCII ones the source
# had and the fullwidth ones a model writes in their place.
_SYLLABLE_MARKS = TRANSLATABLE_PUNCTUATION + "\uff0c\u3002\uff01\uff1f\uff1b\uff1a\u300c\u300d\u3001\uff08\uff09"


def stayed_a_typeset_syllable(text: str) -> bool:
    """Whether this cue came back from the model still a syllable of typeset romaji.

    `reads_as_syllable` keeps these out of the requests already, but only while nothing punctuates
    them: a song typeset `ki,` and `ki!` carries the marks of the line it was cut from. Reading
    those marks as evidence of speech is what lets `do.`, `to?` and `it?` through - real lines cut
    mid-sentence - and in 86 EIGHTY-SIX S01 there are 56 of those against 14 of the song, so the
    marks stay evidence of speech and the reply decides instead. A real line comes back in the
    target's script; there is nothing in `ki` to translate, so it comes back as it went and is
    dropped here rather than left to flicker over the dialogue."""
    core = "".join(ch for ch in text if ch not in _SYLLABLE_MARKS).strip()
    letters = sum(ch.isalpha() for ch in core)
    return (bool(core) and " " not in core and core == core.lower()
            and 0 < letters <= KARAOKE_MAX_LETTERS
            and not any(ord(ch) > 0x2fff for ch in core))


def get_smart_chunks(subs, source_lang: str = SOURCE_LANG):
    """Split the cues into paragraphs: runs of cues with no pause longer than
    GAP_THRESHOLD_MS. Each paragraph is one chunk, so a conversation is
    translated whole. Only a paragraph over MAX_CHUNK_CHARS is cut, at its
    longest pause.

    Only the cues `translatable_cues` keeps are grouped. Everything else - a typesetting fragment, an
    empty cue, a lone music note - is left out of every chunk, so no request carries it and no
    check ever expects a translation of it. Such a cue is also left out of the saved file
    (`translate_single_subtitle`), because the sign it belongs to is drawn, not spoken, and an SRT
    cannot carry the positioning that kept it out of the dialogue's way. Dropping them also
    groups the paragraphs on the dialogue's own pauses, where before a stream of letters under a
    sign bridged the gap between two conversations and merged them into one."""
    paragraphs = []
    for i, sub in translatable_cues(subs, source_lang):
        if paragraphs and sub.start - paragraphs[-1][-1][1].end <= GAP_THRESHOLD_MS:
            paragraphs[-1].append((i, sub))
        else:
            paragraphs.append([(i, sub)])
    return [piece for paragraph in paragraphs for piece in _fit_chunk(paragraph)]


def _chunk_chars(cues):
    """How long these cues are as request lines, counting what is really sent: each cue's text
    behind the `[ID] ` prefix that names it, and the newline after it.

    The prefix was left out of this count until it was noticed that a chunk of 40-odd cues with
    four-digit ids carries about 300 characters of prefix, so chunks ran that much over
    MAX_CHUNK_CHARS - and an over-long chunk is the condition a model truncates its reply on."""
    return sum(len(f"[{idx}] {sub.text}") + 1 for idx, sub in cues)


def _fit_chunk(cues):
    """Cut cues at their longest pause (the one nearest the middle on a tie)
    until every piece fits MAX_CHUNK_CHARS."""
    if len(cues) < 2 or _chunk_chars(cues) <= MAX_CHUNK_CHARS:
        return [cues]
    middle = len(cues) / 2
    cut = max(range(1, len(cues)),
              key=lambda k: (cues[k][1].start - cues[k - 1][1].end, -abs(k - middle)))
    return _fit_chunk(cues[:cut]) + _fit_chunk(cues[cut:])


def filled_paragraphs(paragraphs):
    """The same grouping as fill_chunks, but with each chunk left as the list of
    whole paragraphs it holds instead of one flat run of cues.

    This is the shape a caller needs when it has something to say about the
    paragraphs inside a chunk rather than about the chunk as a whole: a benchmark
    run sends the chunk and scores each paragraph in it separately (ADR 0003), and
    it cannot find the paragraph boundaries again once the cues are flat."""
    chunks, filled = [], 0
    for paragraph in paragraphs:
        chars = _chunk_chars(paragraph)
        if chunks and filled < CHUNK_TARGET_CHARS and filled + chars <= MAX_CHUNK_CHARS:
            chunks[-1].append(paragraph)
            filled += chars
        else:
            chunks.append([paragraph])
            filled = chars
    return chunks


def sends_one_paragraph(backend: str, model: str) -> bool:
    """Whether this model is sent each paragraph as a request of its own rather than
    a filled chunk. TranslateGemma is: handed a filled chunk of 40-odd `[ID]` lines
    it puts text on the wrong cues, and handed one paragraph it does not."""
    return backend == "llama-swap" and uses_translategemma_prompt(model)


def request_chunks(paragraphs, backend: str, model: str):
    """The cues of each request a translate job sends this model: one paragraph each
    for a model that sends_one_paragraph, otherwise fill_chunks."""
    if sends_one_paragraph(backend, model):
        return list(paragraphs)
    return fill_chunks(paragraphs)


def fill_chunks(paragraphs):
    """Group consecutive paragraphs into the chunks the requests are made of:
    a paragraph joins the chunk before it while that chunk is still under
    CHUNK_TARGET_CHARS and the two together fit MAX_CHUNK_CHARS.

    A paragraph is never split across requests and never reordered, so a
    conversation is still translated whole; the gain is that the short ones
    ride along instead of each paying for a request of its own. A chunk cut
    out of an over-long paragraph by _fit_chunk is already near the maximum,
    so nothing is appended to it."""
    return [[cue for paragraph in group for cue in paragraph]
            for group in filled_paragraphs(paragraphs)]


def context_before(subs, chunk, cues=None):
    """The `[ID] text` lines of the CONTEXT_LINES translatable cues just
    before chunk, oldest first.

    The same cues a chunk is built out of, for the same reason: four letters of a sign being drawn
    tell a model nothing about the line it is about to translate, and they crowd out the speech
    that would have.

    `cues` is `translatable_cues(subs)` when the caller already has it. A translate job asks this
    once per chunk, and working the list out again each time made the job's setup quadratic in
    the file's length: a 1500-cue movie sent one paragraph per request spent 12 seconds here,
    on the event loop, before its first request went out."""
    if cues is None:
        cues = translatable_cues(subs)
    first = chunk[0][0]
    end = bisect.bisect_left(cues, first, key=lambda pair: pair[0])
    return "\n".join(f"[{i}] {sub.text}" for i, sub in cues[max(0, end - CONTEXT_LINES):end])


# ================= MKV SUBTITLE EXTRACTION =================

def _sync_candidates(folder_path: str, target_lang: str) -> tuple[bool, int, list[dict]]:
    """What /sync could align in folder_path: whether the folder is there, how
    many video files it holds, and the work list of those that already have a
    <target_lang>.srt next to them.

    One listing of the media folder, read in the media pool."""
    if not os.path.isdir(folder_path):
        return False, 0, []
    # The same single listing the translate flow uses; /sync needs only the video names.
    _source_subtitles, video_files = _source_and_video_files(folder_path)
    files = []
    for video_file in sorted(video_files):
        if subtitle_to_sync(os.path.join(folder_path, video_file), target_lang):
            files.append({"name": video_file, "status": "pending"})
        else:
            logger.warning(f"SYNC: No {target_lang}.srt for {video_file}, skipping")
    return True, len(video_files), files


def _partial_is_a_subtitle(path: str) -> bool:
    """Whether ffmpeg's partial holds a subtitle: a file that parses with at least one cue.

    ffmpeg can exit 0 having written nothing, and an empty `.en.srt` is exactly what a job must
    never be left with: the next job would translate it instead of extracting again."""
    try:
        return bool(pysubs2.load(path))
    except Exception:
        return False


def _remove_partial_subtitle(path: str) -> None:
    """Remove `<video>.en.srt.partial` when there is one - including one a killed run left."""
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


# What a running translate job shows while ffmpeg reads the video: the phase it is in, with the
# percentage when the video's duration is known. It is cleared before translation starts, so the
# job's progress keeps meaning translation only.
PHASE_EXTRACTING = "Extracting the source subtitle from the video"

# The fields of an ffmpeg progress block. This job reads out_time_us and progress; the rest are
# only ever ffmpeg's own text when it fails.
_PROGRESS_BLOCK_FIELD = re.compile(r"[A-Za-z0-9_]+=")
_MAX_ERROR_LINES = 60


def _format_duration_us(probe: dict) -> float | None:
    """The video's duration in microseconds from ffprobe's format block, or None when it names
    none ("N/A", no duration, or no format block at all).

    ffmpeg reports its own progress as `out_time_us`, in microseconds, so the fraction needs the
    same unit."""
    try:
        duration_seconds = float(probe.get("format", {}).get("duration"))
    except (TypeError, ValueError):
        return None
    return duration_seconds * 1_000_000 if duration_seconds > 0 else None


def _run_ffmpeg_extraction(cmd: list[str], duration_us: float | None,
                           phase: Callable[[str], None]) -> tuple[int, str]:
    """Run the extraction ffmpeg in this thread, reading its progress lines as they arrive.

    ffmpeg reads the whole video, which over an NFS media folder can take tens of minutes, so the
    progress lines are what lets the job say how far it has got. Only a change of whole percent
    is reported: a slow read writes the job record about a hundred times, not once per line. With
    no duration to divide by, the percentage is unknown and only the phase shows. ffmpeg's own
    output shares the pipe with the progress lines, so a long error report cannot fill a buffer
    and stall ffmpeg while this reads.

    Returns ffmpeg's exit code and everything it printed that was not a progress-block field.
    """
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True) as process:
        reported_percent = None
        out_time_us = 0
        other_output = []

        def report(fraction: float) -> None:
            nonlocal reported_percent
            percent = int(min(max(fraction, 0.0), 1.0) * 100)
            if percent == reported_percent:
                return
            reported_percent = percent
            phase(f"{PHASE_EXTRACTING} ({percent}%)")

        try:
            for line in process.stdout:
                line = line.strip()
                if line.startswith("out_time_us="):
                    try:
                        out_time_us = int(line.split("=", 1)[1])
                    except ValueError:
                        pass                          # "N/A" before the first cue is written
                    continue
                if line.startswith("progress="):
                    if duration_us is None:
                        continue
                    # The final block means the whole file was read. out_time_us alone would stop at
                    # the last cue, which is short of the video's length.
                    report(1.0 if line == "progress=end" else out_time_us / duration_us)
                    continue
                if _PROGRESS_BLOCK_FIELD.match(line) or len(other_output) >= _MAX_ERROR_LINES:
                    continue  # a block field this job reads none of, or more error text than needed
                other_output.append(line)
        finally:
            # ffmpeg goes down before this returns or raises: a child still reading the video
            # would recreate the partial its caller removes on every failure path.
            if process.poll() is None:
                process.terminate()
            exit_code = process.wait()

    return exit_code, "\n".join(other_output)


# What a track's Title says when it carries only signs, songs or forced lines rather than the
# episode's dialogue. Fansub and Bluray remuxes name these tracks in the open ("Signs & Songs@EMBER",
# "English (Signs/Songs)", "Forced"), and the Title is the only thing that tells them apart: a
# typesetting track's cue count is no help, because one animates a sign a letter at a time and can
# hold more cues than the dialogue beside it (the 86 EIGHTY-SIX S01E12 remux holds 4167 against
# 4465). Extracting one gives a translate job 3500 cues of single letters and `{\an8}` tags with no
# sentence in them, which no model can answer and which is nobody's subtitle.
SIGNS_TITLE_RE = re.compile(r"\b(signs?|songs?|forced|typeset\w*)\b", re.IGNORECASE)


def names_signs_only(stream: dict) -> bool:
    """Whether this probed track's own Title says it carries only signs, songs or forced lines.

    The Title is free text whoever made the file typed (GLOSSARY), so this reads it as a hint and
    never as a language: a track with no Title names nothing and is read as full dialogue."""
    return bool(SIGNS_TITLE_RE.search(stream.get("tags", {}).get("title", "")))


def _stream_cue_count(stream: dict) -> int:
    """How many cues a probed track holds, as the `NUMBER_OF_FRAMES` tag mkvmerge writes counts them.

    Only a tie-breaker between two full tracks, never a test of what a track is. A file written by
    another muxer carries no such tag, and every track then counts 0, which leaves the tracks in
    probe order - the order this function's caller used before it read cue counts at all."""
    try:
        return int(stream.get("tags", {}).get("NUMBER_OF_FRAMES", 0))
    except (TypeError, ValueError):
        return 0


@dataclass(frozen=True)
class SourceTrack:
    """The embedded subtitle track (GLOSSARY) a translate job extracts, and what it holds.

    `lang` is the source language (GLOSSARY) the extracted file is named and translated as.
    `tagged` is whether the track's own language tag said so: False is the fallback track of a
    video that tags no source language at all, taken as the first preferred language because
    that is what this service did before it had a second one."""
    stream: dict
    lang: str
    tagged: bool


def _fullest_dialogue(pool: list[dict]) -> dict:
    """The track of this pool with the episode's dialogue in it: one whose Title does not say it
    is signs, songs or forced, and among several such the fullest by cue count.

    Tracks the muxer left uncounted all count 0 and so stay in probe order, which is what this
    function's caller took before it read cue counts at all."""
    candidates = [s for s in pool if not names_signs_only(s)] or pool
    return max(candidates, key=_stream_cue_count)


_SIMPLIFIED_TITLE_RE = re.compile(r"simplified|\bchs\b|\bhans\b|\u7b80|\u7c21\u9ad4", re.IGNORECASE)


def _titled_simplified(stream: dict) -> bool:
    """Whether a track tagged only "Chinese" - `chi`, which is what most muxers write - says in its
    Title that it is the Simplified one."""
    tags = stream.get("tags", {})
    return (len(sidecar_langs(tags.get("language"))) == 2
            and bool(_SIMPLIFIED_TITLE_RE.search(tags.get("title", ""))))


# What ffprobe calls a subtitle track that is a picture rather than text. ffmpeg cannot write one as
# an `.srt`, so no job may choose one.
IMAGE_SUBTITLE_CODECS = JELLYFIN_IMAGE_SUBTITLE_CODECS | {"xsub"}


def _is_image_track(stream: dict) -> bool:
    return (stream.get("codec_name") or "").lower() in IMAGE_SUBTITLE_CODECS


_TRADITIONAL_TITLE_RE = re.compile(
    r"traditional|taiwan|\bcht\b|\bhant\b|\u7e41|\u6b63\u9ad4|\u53f0\u7063|\u81fa\u7063", re.IGNORECASE)
_HONG_KONG_TITLE_RE = re.compile(
    r"cantonese|hong ?kong|\bhk\b|\byue\b|\u7cb5|\u7ca4|\u9999\u6e2f", re.IGNORECASE)


def _says_traditional(stream: dict) -> bool:
    """Whether a probed track's tag, or the Title of one tagged only "Chinese", says it is
    Traditional Chinese (Mandarin). Hong Kong is not: a clean job removes that too (ADR 0009)."""
    tags = stream.get("tags", {})
    spelling, title = tags.get("language", "").lower(), tags.get("title", "")
    if (spelling in subtitle_language.HONG_KONG_NAMINGS or _HONG_KONG_TITLE_RE.search(title)
            or _SIMPLIFIED_TITLE_RE.search(title)):
        return False
    langs = sidecar_langs(spelling)
    return langs == (DEFAULT_TARGET_LANG,) or (DEFAULT_TARGET_LANG in langs
                                               and bool(_TRADITIONAL_TITLE_RE.search(title)))


def traditional_tracks(streams: list[dict]) -> list[dict]:
    """The embedded tracks (GLOSSARY) that say they are the title's full Traditional Chinese
    subtitle, the fullest first (ADR 0012).

    Unlike a source subtitle, a partial track is never settled for: it would be published as the
    finished subtitle. So a signs, forced or commentary track is left out, and so is one the
    muxer counted far fewer cues in than the longest text track beside it."""
    text = [s for s in streams if not _is_image_track(s)]
    longest = max(map(_stream_cue_count, text), default=0)

    def full(stream: dict) -> bool:
        flags = stream.get("disposition", {})
        cues = _stream_cue_count(stream)
        return not (names_signs_only(stream) or flags.get("forced") or flags.get("comment")
                    or "commentary" in stream.get("tags", {}).get("title", "").lower()
                    or cues and cues < longest * FULL_SUBTITLE_MIN_CUE_FRACTION)

    return sorted((s for s in text if _says_traditional(s) and full(s)),
                  key=_stream_cue_count, reverse=True)


def pick_subtitle_stream(streams: list[dict],
                         langs: tuple[str, ...] = SOURCE_LANGS) -> SourceTrack | None:
    """The track a translate job extracts its source subtitle (GLOSSARY) from, or None when the
    video carries no text track a job could read.

    An image track is never chosen (IMAGE_SUBTITLE_CODECS). The source languages are tried in order - English before Japanese - so a video carrying both
    is read as English, and an anime release carrying only a Japanese track is read as Japanese
    instead of being refused. Within one language, a track whose Title does not say it is signs,
    songs or forced wins, because that is the one with the episode's dialogue in it; several such
    tracks (dialogue beside an SDH track) go by cue count, the fullest first.

    A video whose every track in a language names itself signs-only still returns one: a release
    that carries nothing else (86 EIGHTY-SIX S01E01-E11 ships one "English Signs" track) has its
    dates and place names translated, as it did before this choice existed. The caller says so in
    the log, so a file of a dozen cues is not a mystery. A video that tags none of the source
    languages falls back to its first subtitle track, named as the first preferred language, which
    is the fallback this function has always had - unless a source language is there as an image
    track: that video is tagged, so its first text track is known to be some other language."""
    image_only = False
    for lang in langs:
        spellings = stream_lang_spellings(lang)
        tagged = [s for s in streams
                  if s.get("tags", {}).get("language", "").lower() in spellings
                  or lang == SIMPLIFIED_LANG and _titled_simplified(s)]
        pool = [s for s in tagged if not _is_image_track(s)]
        if pool:
            return SourceTrack(_fullest_dialogue(pool), lang, True)
        image_only = image_only or bool(tagged)
    text = [s for s in streams if not _is_image_track(s)]
    if not text or not langs or image_only:
        return None
    return SourceTrack(_fullest_dialogue(text), langs[0], False)


def _stream_label(stream: dict) -> str:
    """A probed track as a log line names it: its index, and its own Title where it has one."""
    title = stream.get("tags", {}).get("title")
    return f"stream #{stream.get('index')}" + (f" ({title})" if title else "")


async def _probe_subtitle_streams(video_path: str) -> tuple[list[dict], float | None]:
    """The subtitle streams ffprobe finds in this video, and its duration in microseconds."""
    probe_cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_streams", "-show_format", "-select_streams", "s", video_path
    ]
    result = await asyncio.to_thread(subprocess.run, probe_cmd, capture_output=True, text=True)
    probe = json.loads(result.stdout)
    return probe.get("streams", []), _format_duration_us(probe)


async def _extract_track(video_path: str, stream: dict, partial: str, duration_us: float | None,
                         phase: Callable[[str], None]) -> bool:
    """Write this track to `partial` as an `.srt`: whether ffmpeg succeeded and left a subtitle.
    The caller removes the partial when it did not."""
    # `-f srt` is needed because ffmpeg picks the format from the output extension, and `.partial`
    # names no format it knows. `-progress pipe:1 -nostats`: ffmpeg writes its progress as
    # `key=value` lines on stdout, and drops the human-readable stats it would otherwise mix in.
    extract_cmd = [
        "ffmpeg", "-v", "quiet", "-i", video_path,
        "-map", f"0:{stream['index']}", "-f", "srt",
        "-progress", "pipe:1", "-nostats", "-y", partial
    ]
    phase(PHASE_EXTRACTING)
    exit_code, ffmpeg_output = await asyncio.to_thread(
        _run_ffmpeg_extraction, extract_cmd, duration_us, phase
    )
    if exit_code != 0:
        logger.error(f"EXTRACT: ffmpeg failed: {ffmpeg_output[-300:]}")
        return False
    if not await in_media_pool(_partial_is_a_subtitle, partial):
        logger.error(f"EXTRACT: ffmpeg wrote no subtitle to {os.path.basename(partial)}")
        return False
    return True


def _text_kind(path: str) -> str | None:
    """What the text of this subtitle is by rule (subtitle_language), or None when not known."""
    try:
        lines = subtitle_language.subtitle_lines(path)
    except OSError:
        return None
    return subtitle_language.check_by_rules("\n".join(lines)) if lines else None


async def extract_traditional_subtitle(video_path: str,
                                       on_phase: Callable[[str], None] | None = None,
                                       should_cancel: Callable[[], bool] = lambda: False
                                       ) -> str | None:
    """Write the Traditional Chinese track this video already carries to `<video>.zh-TW.srt`, and
    return how that track is named in the job's message; None when there was none to use (ADR 0012).

    The track's text has the last word: one that reads as Simplified, Hong Kong or another
    language is passed over whatever its Title says. Nothing here raises, because the caller can
    always translate instead."""
    out_srt = sidecar_subtitle_path(video_path, DEFAULT_TARGET_LANG)
    partial = partial_subtitle_path(out_srt)
    try:
        streams, duration_us = await _probe_subtitle_streams(video_path)
        for stream in traditional_tracks(streams):
            if should_cancel():
                return None
            if not await _extract_track(video_path, stream, partial, duration_us,
                                        on_phase or (lambda message: None)):
                continue
            kind = await in_media_pool(_text_kind, partial)
            if kind not in (None, subtitle_language.TRADITIONAL):
                logger.warning(f"EXTRACT: {_stream_label(stream)} of {os.path.basename(video_path)} "
                               f"says Traditional Chinese but reads as "
                               f"{subtitle_language.KIND_LABELS[kind]}")
                continue
            if should_cancel():
                return None
            await in_media_pool(os.replace, partial, out_srt)
            # This file is nobody's translation: drop what is recorded of one that had its name.
            translations.forget(DB_FILE, out_srt)
            logger.info(f"EXTRACT: Extracted -> {os.path.basename(out_srt)}")
            return _stream_label(stream)
    except Exception as e:
        logger.error(f"EXTRACT: Error reading Traditional Chinese from {video_path}: {e}")
    finally:
        await in_media_pool(_remove_partial_subtitle, partial)
    return None


async def extract_source_sub_from_mkv(mkv_path: str,
                                      on_phase: Callable[[str], None] | None = None,
                                      langs: tuple[str, ...] = SOURCE_LANGS
                                      ) -> "SourceSubtitle | None":
    """
    Extract a source subtitle (GLOSSARY) from a specific MKV file.
    Returns the SourceSubtitle it wrote - `<video>.en.srt` or `<video>.ja.srt`, and the language
    it holds - or None if failed.

    `pick_subtitle_stream` chooses the track, so a video carrying a signs-and-songs track beside its
    dialogue extracts the dialogue, and one carrying only a Japanese track extracts the Japanese
    rather than nothing. The extracted file is named for the language of the track it came from, so
    the job that translates it names that language to the model.

    ffmpeg writes to `<video>.<lang>.srt.partial`, which becomes `<video>.<lang>.srt` only when
    ffmpeg succeeded and wrote a subtitle. A partial left by a killed run is removed before
    extracting, and the partial is removed on every failure path, so no failed or interrupted
    extraction leaves a source subtitle for the next job to mistake for a real one.

    `on_phase(message)` (optional) is how a job reports this step while it runs: it is called
    with `PHASE_EXTRACTING` before ffmpeg starts, and with the percentage as ffmpeg reads. The
    legacy folder flow passes no callback, and its behaviour is unchanged.
    """

    def phase(message: str) -> None:
        if on_phase is not None:
            on_phase(message)

    if not await in_media_pool(os.path.exists, mkv_path):
        logger.error(f"MKV file not found: {mkv_path}")
        return None

    logger.info(f"EXTRACT: Probing MKV: {mkv_path}")

    # Named once the chosen track says which language it holds; until then there is no partial to
    # remove, which is what the failure path below reads this for.
    partial = None

    try:
        streams, duration_us = await _probe_subtitle_streams(mkv_path)

        track = pick_subtitle_stream(streams, langs)
        if track is None:
            logger.warning(f"EXTRACT: No text subtitle track to translate from in {mkv_path}")
            return None

        # Named only now: the file is named for the language of the track that was chosen, so the
        # partial and the subtitle it becomes carry the language a job will translate out of.
        out_srt = sidecar_subtitle_path(mkv_path, track.lang)
        partial = partial_subtitle_path(out_srt)
        await in_media_pool(_remove_partial_subtitle, partial)

        name = os.path.basename(mkv_path)
        spoken = language_name(track.lang)
        if not track.tagged:
            logger.warning(f"EXTRACT: No {' or '.join(language_name(l) for l in langs)} tag found "
                           f"in {name}, using {_stream_label(track.stream)} as {spoken}")
        elif names_signs_only(track.stream):
            logger.warning(f"EXTRACT: {name} carries no full {spoken} track; extracting "
                           f"{_stream_label(track.stream)}, so expect signs and songs only")
        else:
            logger.info(f"EXTRACT: Using {_stream_label(track.stream)} of {name} as {spoken}")

        if not await _extract_track(mkv_path, track.stream, partial, duration_us, phase):
            await in_media_pool(_remove_partial_subtitle, partial)
            return None

        await in_media_pool(os.replace, partial, out_srt)
        logger.info(f"EXTRACT: Extracted -> {os.path.basename(out_srt)}")
        return SourceSubtitle(out_srt, SOURCE_FROM_EXTRACTION, track.lang)
    except Exception as e:
        logger.error(f"EXTRACT: Error probing/extracting {mkv_path}: {e}")
        if partial is not None:
            await in_media_pool(_remove_partial_subtitle, partial)
        return None


# ================= SOURCE SUBTITLE AND ITS LABELS =================

# What a finished translate job's message says about where its source subtitle came from, so an
# off-sync translation can be traced back to the source it was translated from.
SOURCE_FROM_EXTRACTION = "extracted from the video"
SOURCE_FROM_OPENSUBTITLES_HASH = "OpenSubtitles hash match"
SOURCE_FROM_OPENSUBTITLES_TITLE = "OpenSubtitles title match"


def source_from_sidecar(lang: str) -> str:
    """The label for a source subtitle that was already next to the video: `existing .en.srt`,
    `existing .ja.srt`. It names the file, because which language a job read is the first thing
    a surprising translation is traced back through."""
    return f"existing {subtitle_suffix(lang)}"


@dataclass(frozen=True)
class SourceSubtitle:
    """The subtitle a translate job translates, where it came from, and the language it is in.

    `label` is the source part of the job's finished message, and `lang` the language named
    before it: `Wrote <file> (English: existing .en.srt)`, `Wrote <file> (Japanese: existing
    .ja.srt)`. `lang` is also what the job passes to the model, so the prompt names the language
    the cues are actually written in."""
    path: str
    label: str
    lang: str


# ================= OPENSUBTITLES ENGLISH SOURCE =================
# OpenSubtitles stays English only (OPENSUBTITLES_SEARCH_FILTERS): a Japanese source is a file
# already in the library, never one this service goes looking for, so nothing here is asked for a
# second language.

# What a running translate job shows while it asks OpenSubtitles for its source subtitle. It says
# English because OpenSubtitles is searched for English only. Like the extraction phase, it is
# cleared when the lookup ends.
PHASE_SEARCHING = "Searching OpenSubtitles for an English subtitle"

# The one OpenSubtitles client this process uses, built on first use and kept: its login token is
# reused by every later job, so a batch of jobs logs in once. The client replaces that token itself
# when the API refuses it (a 401), so no job has to log in again by itself.
_opensubtitles_client: OpenSubtitlesClient | None = None

# Whether this process has already said why it downloads nothing. The account settings are read once
# at startup and never change while the process runs, so a half-configured account is reported once,
# not once per job.
_opensubtitles_account_reported = False


def _opensubtitles_account() -> OpenSubtitlesClient | None:
    """The OpenSubtitles account this backend can download with, or None when it has none.

    A download needs a login token, so an API key with no username and password is no use here: the
    step is skipped and the job extracts, as it does when OpenSubtitles is not configured. The reason
    is logged once for the whole process, so a batch of jobs logs one line, not one per job."""
    global _opensubtitles_client, _opensubtitles_account_reported
    if not OPENSUBTITLES_API_KEY:
        return None
    if not (OPENSUBTITLES_USERNAME and OPENSUBTITLES_PASSWORD):
        if not _opensubtitles_account_reported:
            _opensubtitles_account_reported = True
            logger.warning("OPENSUBTITLES: OPENSUBTITLES_API_KEY is set with no OPENSUBTITLES_USERNAME "
                           "and OPENSUBTITLES_PASSWORD, so no subtitle is downloaded")
        return None
    if _opensubtitles_client is None:
        _opensubtitles_client = OpenSubtitlesClient(api_key=OPENSUBTITLES_API_KEY,
                                                    app_name="SubtitleTranslate", app_version="1.0")
    return _opensubtitles_client


def _most_downloaded(results: list[dict]) -> dict | None:
    """The search result the most people downloaded, or None when none has a file to download.

    How many people downloaded a subtitle is what every choice between results rests on, because it
    is the subtitle most viewers found usable."""
    candidates = [result for result in results if result.get("attributes", {}).get("files")]
    if not candidates:
        return None
    return max(candidates, key=lambda result: result["attributes"].get("download_count") or 0)


def _best_hash_match(search: dict) -> dict | None:
    """The subtitle a search says was made for this exact file: the result with `moviehash_match`
    true that the most people downloaded.

    A result that is not a hash match is a subtitle for another release of the same title, so it is
    not this file's source and is left out."""
    return _most_downloaded([result for result in search.get("data", [])
                             if result.get("attributes", {}).get("moviehash_match")])


def _title_query(video_path: str) -> str:
    """What a title search looks for: the video's file name without its extension.

    OpenSubtitles reads the title, the year and the SxxEyy out of that name itself, so a job sends
    the name as it is and adds no search words of its own."""
    return os.path.splitext(os.path.basename(video_path))[0]


def _best_title_match(search: dict) -> dict | None:
    """The English subtitle the most people downloaded among the results of a title search.

    A title match is a subtitle for the same title, not for this exact file, so it may not fit this
    release's timing: a job takes one only when no hash match exists."""
    return _most_downloaded(search.get("data", []))


# Every OpenSubtitles search this backend makes: English only, and no machine- or AI-translated
# subtitle, so the English a job translates was written by a person.
OPENSUBTITLES_SEARCH_FILTERS = {"languages": SOURCE_LANG, "ai_translated": "exclude",
                                "machine_translated": "exclude"}


def _write_subtitle_file(path: str, content: bytes) -> None:
    """Write a downloaded subtitle to its partial path."""
    with open(path, "wb") as fh:
        fh.write(content)


async def _opensubtitles_file_hash(video_path: str) -> str | None:
    """The OpenSubtitles hash of this video, read in the media pool, or None.

    None is a file OpenSubtitles cannot hash - one under 128 KB - and not a failure: such a video is
    matched by title instead, and a job never waits on it."""
    try:
        return await in_media_pool(OpenSubtitlesClient.compute_movie_hash, video_path)
    except (OSError, ValueError) as e:
        logger.info(f"OPENSUBTITLES: No file hash for {os.path.basename(video_path)}: {e}")
        return None


async def download_english_sub_from_opensubtitles(video_path: str,
                                                  on_phase: Callable[[str], None] | None = None) -> SourceSubtitle | None:
    """Take the English subtitle OpenSubtitles has for this video, or return None.

    The video's OpenSubtitles hash - its size plus its first and last 64 KB, read in the media
    pool - is searched for with `languages=en`, and the hash match the most people downloaded is
    taken. When there is no hash match - and for a file under 128 KB, which has no hash at all - a
    search is made with the video's file name as the title, and the result the most people
    downloaded is taken. Either way the subtitle is fetched to `<video>.en.srt.partial`, and becomes
    `<video>.en.srt` only when it parses as a subtitle with at least one cue. Every HTTP call runs
    in the lookup pool, so a slow API never holds the event loop.

    Returns the source and what found it - a hash match for this exact file, or a title match -
    which is where a finished job's message says its English came from.

    Every failure - no account configured, a network error, a quota error, no match in either
    search, an empty or unparseable file - returns None with the partial removed. OpenSubtitles
    never fails a job, and never leaves an `.en.srt` the next job would mistake for a real source.
    """
    client = _opensubtitles_account()
    if client is None:
        return None

    def phase(message: str) -> None:
        if on_phase is not None:
            on_phase(message)

    out_srt = sidecar_subtitle_path(video_path, SOURCE_LANG)
    partial = partial_subtitle_path(out_srt)
    phase(PHASE_SEARCHING)
    await in_media_pool(_remove_partial_subtitle, partial)

    movie_hash = await _opensubtitles_file_hash(video_path)

    try:
        match = None
        if movie_hash:
            search = await in_lookup_pool(client.search_subtitles, moviehash=movie_hash,
                                          **OPENSUBTITLES_SEARCH_FILTERS)
            match = _best_hash_match(search)
            if match is not None:
                label = SOURCE_FROM_OPENSUBTITLES_HASH
        if match is None:
            if movie_hash:
                logger.info(f"OPENSUBTITLES: No subtitle for hash {movie_hash} "
                            f"of {os.path.basename(video_path)}")
            search = await in_lookup_pool(client.search_subtitles, query=_title_query(video_path),
                                          **OPENSUBTITLES_SEARCH_FILTERS)
            match, label = _best_title_match(search), SOURCE_FROM_OPENSUBTITLES_TITLE
        if match is None:
            logger.info(f"OPENSUBTITLES: No English subtitle for {os.path.basename(video_path)} by title")
            return None

        file_id = match["attributes"]["files"][0]["file_id"]
        if not client.token:
            await in_lookup_pool(client.login, OPENSUBTITLES_USERNAME, OPENSUBTITLES_PASSWORD)
        link = await in_lookup_pool(client.download, file_id=file_id)
        # The bytes are fetched in the lookup pool and written in the media pool: a media folder
        # that answers slowly must hold no lookup thread.
        content = await in_lookup_pool(client.fetch_file, link["link"])
        await in_media_pool(_write_subtitle_file, partial, content)

        if not await in_media_pool(_partial_is_a_subtitle, partial):
            logger.warning(f"OPENSUBTITLES: {os.path.basename(video_path)}: the downloaded file "
                           f"holds no subtitle")
            await in_media_pool(_remove_partial_subtitle, partial)
            return None

        await in_media_pool(os.replace, partial, out_srt)
        try:
            await in_media_pool(_match_owner_and_mode, out_srt, video_path)
        except OSError as e:
            # The subtitle is already in the folder: a media folder that refuses chown is no reason
            # to read the whole video again.
            logger.warning(f"OPENSUBTITLES: kept {os.path.basename(out_srt)}, but could not give it "
                           f"the video's owner and mode: {e}")
        logger.info(f"OPENSUBTITLES: Downloaded {os.path.basename(out_srt)} ({label})")
        return SourceSubtitle(out_srt, label, SOURCE_LANG)
    except OpenSubtitlesError as e:
        if e.status_code == 401:
            # The client already logged in again and sent the request once more: the account itself
            # is what the API refuses, and asking for another login changes nothing.
            logger.warning("OPENSUBTITLES: OpenSubtitles refused this account's login token even "
                           "after logging in again")
        else:
            logger.warning(f"OPENSUBTITLES: {e}")
    except (requests.RequestException, OSError, ValueError, KeyError, TypeError) as e:
        logger.warning(f"OPENSUBTITLES: Could not download a subtitle for "
                       f"{os.path.basename(video_path)}: {e}")
    await in_media_pool(_remove_partial_subtitle, partial)
    return None


# ================= SOURCE SUBTITLE LOOKUP =================


def _simplified_sidecar(video_path: str) -> str | None:
    """The full Simplified Chinese `.srt` beside this video, or None.

    Its text decides, because `.zh.srt` and `.chi.srt` do not say which Chinese they are and a
    `.zh-TW.srt` can be mislabelled. The name only speaks for a file its text cannot place, and
    only when it says Simplified. Among several, the one named for it comes first."""
    try:
        paths = subtitles_beside(video_path, os.listdir(os.path.dirname(video_path) or "."))
    except OSError:
        return None
    found = []
    for path in paths:
        naming = _naming_of(video_path, path)
        if not path.lower().endswith(".srt") or PARTIAL_NAMINGS & set(naming.lower().split(".")):
            continue
        named = subtitle_source_lang(path, (SIMPLIFIED_LANG,)) is not None
        lines = subtitle_language.subtitle_lines(path)
        kind = subtitle_language.check_by_rules("\n".join(lines), naming) if lines else None
        if kind == subtitle_language.SIMPLIFIED or (kind is None and lines and named):
            found.append((not named, path))
    return min(found)[1] if found else None


async def find_source_subtitle(video_path: str,
                               on_phase: Callable[[str], None] | None = None,
                               langs: tuple[str, ...] = SOURCE_LANGS) -> SourceSubtitle | None:
    """One step for the source subtitle (GLOSSARY) a translate job needs: a sidecar already next
    to the video in one of `langs`, the subtitle OpenSubtitles has for it, or the one extracted
    from the video.

    Every sidecar beside this video is read before the network is: a file already on disk is
    certain, costs nothing and is timed to this exact release, where an OpenSubtitles title match
    may not be. So a video with no `.en.srt` but a `.ja.srt` beside it is translated out of its
    Japanese rather than out of an English subtitle downloaded for the title - which is the whole
    of the anime case, where almost no title has an English subtitle at all.

    Only this video's own sidecars are read. No step here looks at another file in the folder: an
    episode with no source of its own fails, rather than being translated from its neighbour's
    subtitle under its own name.

    Returns the source, where it came from and the language it is in, or None when the title has
    no source anywhere. `on_phase(message)` (optional) is how a running job reports the step it is
    in while this looks; a step that never ran says nothing."""
    for lang in langs:
        if lang == SIMPLIFIED_LANG:
            sidecar = await in_media_pool(_simplified_sidecar, video_path)
            if sidecar:
                label = f"existing .{_naming_of(video_path, sidecar)}.srt".replace("..", ".")
                return SourceSubtitle(sidecar, label, lang)
            continue
        sidecar = sidecar_subtitle_path(video_path, lang)
        if await in_media_pool(os.path.exists, sidecar):
            return SourceSubtitle(sidecar, source_from_sidecar(lang), lang)

    if SOURCE_LANG in langs:
        downloaded = await download_english_sub_from_opensubtitles(video_path, on_phase)
        if downloaded is not None:
            return downloaded

    return await extract_source_sub_from_mkv(video_path, on_phase, langs)


def no_source_subtitle_message(langs: tuple[str, ...] = SOURCE_LANGS) -> str:
    """Why a translate job failed when the title has no source subtitle (GLOSSARY) anywhere,
    naming the sidecars that were looked for so an operator knows what to put there."""
    sidecars = " or ".join(subtitle_suffix(lang) for lang in langs)
    return f"No source subtitle (no {sidecars} and none in the video)"


def _source_and_video_files(folder: str,
                            langs: tuple[str, ...] = SOURCE_LANGS) -> tuple[list[str], list[str]]:
    """The source subtitle (GLOSSARY) names and the video names in folder, from one media-folder
    listing read in the media pool. The only place this backend lists a media folder.

    One source subtitle per video: a folder holding both `S01E01.en.srt` and `S01E01.ja.srt` is
    translated out of the English only, because both would be written to the same `(AI)` file."""
    names = os.listdir(folder)
    return (preferred_source_subtitles(names, langs),
            [f for f in names if is_video_file(f)])


def _match_owner_and_mode(path: str, source: str) -> None:
    """Give a saved subtitle the mode and owner of the file it came from: the English subtitle a
    translation came from, or the video a download came from.

    Media-folder calls, so they wait in the media pool like the save before them."""
    os.chmod(path, 0o644)
    source_stat = os.stat(source)
    os.chown(path, source_stat.st_uid, source_stat.st_gid)


def get_progress_bar(current, total, length=20):
    percent = current / total
    filled_length = int(length * percent)
    bar = "█" * filled_length + "-" * (length - filled_length)
    return f"[{bar}] {int(percent * 100)}%"

# The brackets a model writes an ID in. A model answering in Chinese sometimes reaches for the
# fullwidth forms along with the fullwidth punctuation it is already writing - translategemma-27b-i8
# answered one 86 EIGHTY-SIX chunk with the right translation under the ID `【80】`, which an
# ASCII-only pattern read as no translation at all, failing the whole episode.
_OPEN_BRACKETS = r"[\[\u3010\uff3b]"
_CLOSE_BRACKETS = r"[\]\u3011\uff3d]"
_ID_BLOCK_RE = re.compile(
    rf'{_OPEN_BRACKETS}(\d+){_CLOSE_BRACKETS}[ \t]*(.*?)(?=(?:\r?\n)\s*{_OPEN_BRACKETS}\d+{_CLOSE_BRACKETS}|\Z)',
    re.DOTALL,
)

def parse_gemini_response(response_text):
    """
    Parse lines of the form `[ID] translated text`. Supports multi-line
    translations; stops each entry at the next `[ID]` on its own line,
    so trailing prose after the final entry is bounded by newline-breaks.
    """
    updates = {}
    for match in _ID_BLOCK_RE.finditer(response_text):
        try:
            sub_id = int(match.group(1))
        except ValueError:
            continue
        text = match.group(2).strip()
        # Drop any trailing non-translation tail on the last entry:
        # if the text contains a blank line, keep only the first block.
        if "\n\n" in text:
            text = text.split("\n\n", 1)[0].strip()
        updates[sub_id] = text
    return updates

async def _generate_with_gemini_counted(prompt, model, index, temperature=None) -> tuple[str | None, int]:
    """Ask Gemini for one chunk and return (reply_or_None, retries_used).

    `temperature` names the sampling temperature when the caller has one to hold
    to - a benchmark run records the temperature it used (issue #65), so it cannot
    leave Gemini on a default of its own while the local models run at 0.2. A
    translate job names none and gets the API's."""
    config = {"temperature": temperature} if temperature is not None else None
    for attempt in range(3):
        try:
            response = await client.aio.models.generate_content(model=model, contents=prompt,
                                                                config=config)
            log_api_call()
            return (response.text if response.text is not None else ""), attempt
        except Exception as e:
            if attempt == 2:
                logger.error(f"Failed chunk {index} (gemini): {e}")
                return None, attempt
            await asyncio.sleep((attempt + 1) * 2)


async def generate_with_gemini(prompt, model, index, temperature=None):
    reply, _ = await _generate_with_gemini_counted(prompt, model, index, temperature=temperature)
    return reply

async def generate_with_llama_swap(batch_text, context_text, model, target_lang, previous_text="",
                                   source_lang=SOURCE_LANG):
    for attempt in range(3):
        result_text = await translate_gemma_client.translate(batch_text, context_text, model, target_lang,
                                                             previous_text, source_lang)
        if result_text is not None:
            return result_text
        if attempt < 2:
            await asyncio.sleep((attempt + 1) * 2)
    return None

_LATIN_RUN_RE = re.compile(r"[A-Za-z]+")


def reads_as_translation(text: str, source: str) -> bool:
    """Whether this text could be `source` translated, rather than the model talking about it.

    Two things have to hold. It is written in another script - at least one character outside Latin
    and ASCII - which is what a translation into Chinese, Japanese, Korean or Thai is and what
    "Here is your translation, enjoy!", "no ids here" and the English handed back unchanged are
    not. And every Latin word in it is one the source line already had, so a name the translation
    keeps is fine (`Kitty，...` answering a line about Kitty) while a word the model brought along
    itself is not.

    For a target language written in Latin letters the first test is never true, which is the safe
    way round: the chunk is asked again instead of having the model's own remarks written into the
    subtitle."""
    if not text.strip():
        return False
    if not any(ord(ch) > 0x2fff for ch in text):
        return False
    had = set(_LATIN_RUN_RE.findall(source))
    return all(word in had for word in _LATIN_RUN_RE.findall(text))


def parse_reply(batch, raw_text) -> dict:
    """What this reply translated, as `{cue index: text}`, for the chunk it answers.

    A model asked about one line often answers with the line alone and no ID in front of it: there
    was only ever one thing to answer, and the format rule is the kind of instruction a model drops
    first. The reply is then that cue's translation, with nothing to guess about - and read any
    other way it is a chunk with no usable translation, which fails the whole file under
    require_all. Six 86 EIGHTY-SIX episodes failed on exactly that, each on a one-cue chunk, while
    the other 25 one-cue chunks of the same episode came back with their ID and were fine.

    `reads_as_translation` is what keeps the rule from being a licence to write anything: a reply
    with no ID that is not a translation at all leaves the chunk failed, as it was before.

    A chunk of two or more cues gets no such benefit: a reply with no IDs gives nothing to say
    which line is which, and guessing an order would put the wrong words under the wrong faces."""
    parsed = parse_gemini_response(raw_text) if raw_text else {}
    if not parsed and len(batch) == 1 and raw_text and reads_as_translation(raw_text,
                                                                            batch[0][1].plaintext):
        return {batch[0][0]: raw_text.strip()}
    return parsed


def reply_covers(batch, raw_text) -> bool:
    """Whether this reply carries a translation of every cue the chunk was sent.

    The same test the aggregate loop in `translate_single_subtitle` applies, read one chunk at a
    time so a chunk that falls short can be asked again while the others are still in flight. A
    reply that arrives is not a reply that answers: the model can stop early on a long chunk and
    return the lines it managed, which under require_all fails the whole file."""
    if not raw_text:
        return False
    parsed = parse_reply(batch, raw_text)
    return all(parsed.get(idx, "").strip() for idx, _ in batch)


def missing_ids(batch, parsed) -> list:
    """The ids of this chunk whose translation is absent or blank."""
    return [idx for idx, _ in batch if not parsed.get(idx, "").strip()]


def worth_reviewing(batch, parsed) -> bool:
    """Whether a chunk that fell short holds the kind of mistake a second model can judge: some
    of its lines came back and some did not.

    A chunk the model never answered, or answered with nothing that could be read, does not. There
    is nothing in it to accept and nothing to patch - only a whole chunk to translate from
    scratch, which is a retry with another model rather than a review of this one's work. Saying
    so here also keeps a llama-swap outage, where every chunk comes back empty, from turning each
    one into a second request just as doomed as the first."""
    return bool(parsed) and bool(missing_ids(batch, parsed))


def chunk_record(index, batch, parsed, raw_text, review=None) -> dict:
    """One chunk as the store keeps it: what was sent, what came back, what was missing, and what
    the reviewer then made of the gap.

    `parsed` is the translating model's own answer, taken before any review could add to it, so
    `status` and `missing` always say what that model actually did. `review` is what became of the
    gap afterwards, and is None for a chunk nothing was asked about. Keeping both apart matters:
    with only the first, the store said a chunk failed and never that it had been rescued."""
    gaps = missing_ids(batch, parsed)
    return {"index": index,
            "status": "failed" if gaps else "ok",
            "missing": gaps,
            "source": {str(idx): sub.text for idx, sub in batch},
            "translated": {str(idx): text for idx, text in sorted(parsed.items())},
            "reply": raw_text or "",
            "review": review}


def _prune_chunk_store():
    """Keep only the newest CHUNK_STORE_KEEP runs, so the store cannot grow without end."""
    kept = sorted((os.path.join(CHUNK_STORE_DIR, name) for name in os.listdir(CHUNK_STORE_DIR)
                   if name.endswith(".json")), key=os.path.getmtime, reverse=True)
    for old in kept[CHUNK_STORE_KEEP:]:
        try:
            os.remove(old)
        except OSError:
            pass


def store_chunks(stem: str, records: list) -> str | None:
    """Write this run's chunks to one JSON file and return its path.

    Both kinds are kept. The failed ones are the point - after a job there is otherwise nothing
    left of a chunk but a count in a log line - and the ones that worked are what the reviewing
    model is shown as this file's own example of a right answer.

    Diagnostics are never worth failing a run over, so a store that cannot be written is logged
    and skipped."""
    try:
        os.makedirs(CHUNK_STORE_DIR, exist_ok=True)
        path = os.path.join(CHUNK_STORE_DIR, f"{stem}.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"stem": stem, "written": time.time(), "chunks": records}, handle,
                      ensure_ascii=False, indent=1)
        _prune_chunk_store()
        return path
    except Exception as e:
        logger.warning(f"Could not write the chunk store for {stem}: {e}")
        return None


_VERDICT_RE = re.compile(r"\bVERDICT\s*:\s*(ACCEPT|FIX)\b", re.IGNORECASE)


def review_example(chunks, parsed_by_chunk, short: set) -> str:
    """One chunk of this same file that came back complete, shown to the reviewer as the format
    and register a right answer has here. Taking it from the file under translation rather than
    from a fixed example means the names and the register are already the ones in play."""
    for n, (batch, parsed) in enumerate(zip(chunks, parsed_by_chunk)):
        if n in short or not batch or missing_ids(batch, parsed):
            continue
        return "\n".join(f"[{idx}] {sub.text}  ->  {parsed[idx]}"
                         for idx, sub in batch[:REVIEW_EXAMPLE_LINES])
    return ""


def review_prompt(batch, parsed, target_lang: str, example: str = "") -> str:
    """What the reviewing model is asked about a chunk that fell short."""
    gaps = missing_ids(batch, parsed)
    source = "\n".join(f"[{idx}] {sub.text}" for idx, sub in batch)
    got = "\n".join(f"[{idx}] {parsed[idx].strip()}" for idx, _ in batch
                    if parsed.get(idx, "").strip())
    shown = (f"A chunk of the same file that came back correctly, for the format and register "
             f"expected:\n\n{example}\n\n" if example else "")
    return f"""Another model translated these subtitle lines into {target_lang} and did not answer for all of them. Judge what is missing.

{shown}SOURCE LINES ({len(batch)} in total):
{source}

WHAT CAME BACK:
{got or "(nothing usable)"}

IDS WITH NO TRANSLATION: {", ".join(str(idx) for idx in gaps)}

Answer in one of two ways and nothing else.

If the missing lines do not matter - a sound effect, a repeated name, an interjection, a line whose
sense its neighbour already carries - answer exactly:
VERDICT: ACCEPT

Otherwise answer with the verdict and then a {target_lang} translation of each missing id, one per
line, in exactly this form:
VERDICT: FIX
[{gaps[0] if gaps else 0}] translated text here
"""


def parse_review(batch, raw_text) -> tuple:
    """The reviewer's answer as ("accept", {}), ("fix", {id: text}), or (None, {}) when it did
    not answer in the form it was asked for - which is treated as no opinion, leaving the chunk
    failed, because a reviewer that cannot be read must not be able to pass a chunk by accident."""
    if not raw_text:
        return None, {}
    found = _VERDICT_RE.search(raw_text)
    if not found:
        return None, {}
    if found.group(1).lower() == "accept":
        return "accept", {}
    ids = {idx for idx, _ in batch}
    return "fix", {idx: text.strip() for idx, text in parse_gemini_response(raw_text).items()
                   if idx in ids and text.strip()}


async def review_short_chunks(chunks, parsed_by_chunk, short, target_lang, model=None,
                              example="", ask=None) -> dict:
    """Put every chunk that fell short to the reviewing model, filling in the gaps it closes, and
    answer with what it said about each one: {chunk index: verdict record}.

    A record is kept for every chunk asked about, including the ones the reviewer refused or
    answered unreadably, because the store writes it down and "asked and got nothing" is worth
    as much there as a rescue. `review_tally` reduces these to the two counts the outcome keeps.

    The chunks go one at a time rather than together: llama-swap serves one model at a time, so
    this is a swap away from the translating model and back, and there are a handful of chunks at
    most. `ask` is the seam a test replaces."""
    model = model or REVIEW_MODEL
    ask = ask or (lambda prompt: translate_gemma_client.send_prompt(prompt, model))
    verdicts = {}
    for n in short:
        batch, parsed = chunks[n], parsed_by_chunk[n]
        asked_about = missing_ids(batch, parsed)
        closed = []
        try:
            verdict, fixes = parse_review(batch, await ask(review_prompt(batch, parsed,
                                                                        target_lang, example)))
        except Exception as e:
            # Per chunk, not around the loop: a request that blows up must not abandon the chunks
            # after it, and - because closing a gap writes into `parsed_by_chunk` as it goes -
            # must not leave fixes applied to the file that no verdict here accounts for.
            logger.error(f"Chunk {n}: asking {model} failed ({e}); the chunk stays failed")
            verdict, fixes = "error", {}
        if verdict is None:
            verdict = "unreadable"
            logger.warning(f"Chunk {n}: {model} gave no verdict that could be read; "
                           f"the chunk stays failed")
        elif verdict == "accept":
            logger.info(f"Chunk {n}: {model} says its {len(asked_about)} missing "
                        f"lines can be left out")
        elif verdict == "fix":
            closed = sorted(idx for idx in fixes if not parsed.get(idx, "").strip())
            parsed.update({idx: fixes[idx] for idx in closed})
            if missing_ids(batch, parsed):
                logger.warning(f"Chunk {n}: {model} supplied {len(closed)} lines and the chunk is "
                               f"still short by {len(missing_ids(batch, parsed))}")
            else:
                logger.info(f"Chunk {n}: {model} supplied the {len(closed)} missing lines")
        verdicts[n] = {"model": model, "verdict": verdict, "asked_about": asked_about,
                       "closed": closed, "still_missing": missing_ids(batch, parsed)}
    return verdicts


def review_tally(verdicts) -> tuple:
    """(the chunks the reviewer said to let through, how many gaps it closed completely)."""
    accepted = {n for n, v in verdicts.items() if v["verdict"] == "accept"}
    corrected = sum(1 for v in verdicts.values()
                    if v["verdict"] == "fix" and not v["still_missing"])
    return accepted, corrected


async def process_single_chunk(index, batch, context_text, total_chunks, progress_counter, translator, target_lang,
                               previous_text="", source_lang=SOURCE_LANG, should_cancel=None):
    """Translate one chunk. `should_cancel()` is the job's stop flag, read here because this is
    where the time goes: every chunk of a long episode waits on `sem` for its turn, so a chunk
    that has not started yet is the cheapest thing in the run to give up on. A cancelled chunk
    answers nothing and the caller throws the whole run away, so what this returns in that case
    never reaches a file (ADR 0008)."""
    if should_cancel and should_cancel():
        return None
    async with sem:
        if should_cancel and should_cancel():
            return None
        async def ask(cues):
            """Ask for these cues, as one request."""
            batch_text = "\n".join([f"[{idx}] {sub.text}" for idx, sub in cues])
            previous = (f"PREVIOUS LINES (context only, do not translate):\n{previous_text}\n\n"
                        if previous_text else "")

            prompt = f"""
        CONTEXT: The movie is about: {context_text[:2000]}...
        TASK: Translate from {language_name(source_lang)} to {target_lang}.
        
        CRITICAL RULES:
        1. Format MUST be: [ID] Translated Text
        2. If the original has multiple lines (e.g., two speakers), your output MUST have multiple lines too.
        3. Do not merge separate dialogue lines into one.
        
        {previous}INPUT:
        {batch_text}
        """

            if translator.backend == "gemini":
                return await generate_with_gemini(prompt, translator.model, index)
            result_text = await generate_with_llama_swap(batch_text, context_text, translator.model, target_lang,
                                                         previous_text, source_lang)
            if result_text is None:
                if not (translator.gemini_fallback and client is not None):
                    logger.error(f"Failed chunk {index}: {translator.model} returned nothing")
                    return None
                logger.warning(f"{translator.model} failed for chunk {index}, falling back to Gemini")
                result_text = await generate_with_gemini(prompt, GEMINI_MODEL, index)
            return result_text

        # A reply that never arrives is already retried inside generate_with_llama_swap. This
        # handles the other failure: a reply that arrives having translated only some of the cues
        # it was sent, because the model stopped early. The lines it did deliver are kept and only
        # the rest are asked for again, so a long chunk is finished by a small second request
        # instead of being thrown away - and with it, under require_all, the whole episode. 86
        # EIGHTY-SIX S01E16's chunk 39 answered 21 of its 27 cues on nine attempts out of nine,
        # always stopping at the same place, so asking the same 27 again never finished it.
        have = {}
        result_text = None
        for attempt in range(1, CHUNK_ATTEMPTS + 1):
            missing = [(idx, sub) for idx, sub in batch if not have.get(idx, "").strip()]
            if not missing:
                break
            if should_cancel and should_cancel():
                # Asked for again only because the first reply was short; the job is going to be
                # thrown away either way, so it is not asked for again.
                return None
            result_text = await ask(missing)
            if result_text is None:
                break
            wanted = {idx for idx, _ in missing}
            have.update({idx: text for idx, text in parse_reply(missing, result_text).items()
                         if idx in wanted and text.strip()})
            if all(have.get(idx, "").strip() for idx, _ in batch):
                break
            if attempt < CHUNK_ATTEMPTS:
                logger.warning(f"Chunk {index} came back with {len(have)} of {len(batch)} lines "
                               f"translated (attempt {attempt} of {CHUNK_ATTEMPTS}); asking for the rest")

        # The caller parses a reply, so what it gets back is one: the lines gathered over every
        # attempt, written out as the model should have written them. With nothing gathered at all
        # the last reply is handed back untouched, so an unanswered chunk still reads as one.
        reply = "\n".join(f"[{idx}] {have[idx]}" for idx in sorted(have)) if have else result_text

        if reply:
            progress_counter['completed'] += 1
            current = progress_counter['completed']
            if progress_counter.get('report'):
                progress_counter['report'](current / total_chunks)
            if current % 10 == 0 or current == total_chunks:
                bar = get_progress_bar(current, total_chunks)
                logger.info(f"PROGRESS: {bar} ({current}/{total_chunks})")

        return reply

async def translate_single_subtitle(en_sub_path: str, translator: Translator | None = None,
                                    target_lang: str = DEFAULT_TARGET_LANG, progress=None,
                                    queue_on_limit: bool = True,
                                    require_all: bool = False,
                                    source_lang: str = SOURCE_LANG,
                                    should_cancel=None) -> TranslationOutcome:
    """
    Translate a single subtitle file to target_lang.
    Returns a TranslationOutcome, truthy when the file was saved. progress(fraction) is called
    as chunks finish. At the daily limit the file goes to the legacy queue,
    unless queue_on_limit is False (a library job waits in the job queue).
    require_all refuses to save when any chunk failed, so a retry is possible.

    `source_lang` is the language this file's cues are written in, and reaches the prompt every
    model is sent: TranslateGemma's template is built out of it (translategemma_prompt), and both
    chat branches name it. It defaults to English, so a caller translating an `.en.srt` is
    unchanged; a caller holding a source subtitle in another language must pass its language, or
    the model is told Japanese cues are English.

    `should_cancel()` lets the operator stop a run that is already going (ADR 0008). It is read
    between chunks and once more before anything is written, never in the middle of a request:
    the save is a single step at the very end, so a run that gives up before it saves leaves the
    media folder exactly as it found it - no half-written subtitle, and nothing for the next
    job's skip check to trip over. The chunks already paid for are thrown away with the rest,
    which is the price of a stop that cannot leave half a file behind.
    """
    outcome = TranslationOutcome()
    translator = translator or default_translator()
    if translator.backend == "gemini" and client is None:
        logger.error(f"Cannot translate {en_sub_path} with {translator.model}: GEMINI_API_KEY is not set")
        outcome.reason = f"{translator.model} needs Gemini, but GEMINI_API_KEY is not set"
        return outcome
    logger.info(f"START: Processing {en_sub_path}")

    try:
        if source_lang == SIMPLIFIED_LANG:
            # Often GB18030 rather than utf-8, which is the convert job's problem already solved.
            subs, _ = await in_media_pool(_load_subtitle, en_sub_path, "simplified")
        else:
            subs = await in_media_pool(pysubs2.load, en_sub_path)
    except Exception as e:
        logger.error(f"Failed to load subtitle {en_sub_path}: {e}")
        outcome.reason = f"Could not read the source subtitle {os.path.basename(en_sub_path)}"
        return outcome

    chunks = request_chunks(get_smart_chunks(subs, source_lang), translator.backend, translator.model)
    total_chunks = len(chunks)
    sent_cue_ids = {idx for batch in chunks for idx, _ in batch}
    sent = sum(len(batch) for batch in chunks)
    if sent < len(subs):
        # A typeset track is mostly fragments, so say what was left out: it is the difference
        # between a short result and a broken one, and the log is where that is read afterwards.
        logger.info(f"Skipping {len(subs) - sent} of {len(subs)} cues with nothing to translate "
                    f"(typesetting fragments, empty cues); sending {sent}")
    if not chunks:
        logger.error(f"FAILED: no cue of {en_sub_path} has text to translate; nothing saved")
        outcome.reason = (f"{os.path.basename(en_sub_path)} has no line to translate: its "
                          f"{len(subs)} cues are empty or typesetting fragments")
        return outcome


    # The daily limit counts Gemini calls, so it only binds when Gemini may be used.
    may_use_gemini = translator.backend == "gemini" or translator.gemini_fallback
    if may_use_gemini and (get_calls_last_24h() + total_chunks) > DAILY_LIMIT:
        logger.warning(f"LIMIT HIT: {en_sub_path}")
        outcome.limit = True
        if queue_on_limit:
            add_to_queue(en_sub_path, target_lang)
        return outcome

    concurrency = (CONCURRENCY_LIMIT if translator.backend == "gemini"
                   else min(CONCURRENCY_LIMIT, translate_gemma_client.parallel.limit))
    logger.info(f"Translating {total_chunks} chunks (Concurrency: {concurrency})...")
    full_text_preview = " ".join([s.text.replace("\n", " ") for s in subs[:500]])

    tasks = []
    progress_counter = {'completed': 0, 'report': progress}
    cues = translatable_cues(subs, source_lang)   # worked out once for every chunk's context, not once per chunk

    for i, batch in enumerate(chunks):
        task = process_single_chunk(i, batch, full_text_preview, total_chunks, progress_counter, translator, target_lang,
                                    context_before(subs, batch, cues), source_lang, should_cancel)
        tasks.append(task)

    results = await asyncio.gather(*tasks)

    # The stop is read once more here, and not only inside the chunks: a run whose last chunk was
    # in flight when the operator pressed stop has every reply in hand by now, and saving it would
    # make the stop a lie. Everything below this line is parsing and writing.
    if should_cancel and should_cancel():
        outcome.completed_chunks = progress_counter['completed']
        logger.info(f"CANCELLED: {en_sub_path} stopped after {outcome.completed_chunks} of "
                    f"{total_chunks} chunks; nothing saved")
        outcome.cancelled = True
        outcome.total_chunks = total_chunks
        return outcome

    # A reply may only touch its own chunk's lines. It counts as a full
    # translation only when every translatable cue it was sent gets
    # non-empty text (not merged, not blanked, not renumbered from 1); a cue
    # left out of every chunk (`translatable_cues`) is in no reply and
    # expected in none, which is why every cue of a batch counts here. Single cues may stay the same ("OK", a name), but a file where
    # every such cue, or most of them and at least ECHO_MIN_CUES, come back
    # unchanged was echoed, not translated. The legacy path still saves
    # partial chunks.
    parsed_by_chunk = [{idx: text for idx, text in parse_reply(batch, raw_text).items()
                        if idx in {i for i, _ in batch}}
                       for batch, raw_text in zip(chunks, results)]
    short = {n for n, (batch, parsed) in enumerate(zip(chunks, parsed_by_chunk))
             if missing_ids(batch, parsed)}

    # The translating model's own answer, taken before the review can add to it, so the store can
    # show what that model did and what the review made of it as two separate things.
    before_review = [dict(parsed) for parsed in parsed_by_chunk]

    # Gemini is not asked to review its own work through a local model it may not have, so this
    # is for llama-swap runs. `worth_reviewing` says which short chunks there is anything to ask
    # about.
    reviewable = sorted(n for n in short if worth_reviewing(chunks[n], parsed_by_chunk[n]))
    verdicts, accepted = {}, set()
    if reviewable and REVIEW_FAILED_CHUNKS and translator.backend == "llama-swap":
        logger.info(f"{len(reviewable)} of {total_chunks} chunks came back part-translated after "
                    f"{CHUNK_ATTEMPTS} attempts; asking {REVIEW_MODEL} whether each gap matters")
        try:
            verdicts = await review_short_chunks(
                chunks, parsed_by_chunk, reviewable, target_lang, REVIEW_MODEL,
                review_example(chunks, parsed_by_chunk, short))
        except Exception as e:
            # A last resort only: `review_short_chunks` handles a failed request per chunk, so
            # nothing here has written into `parsed_by_chunk` by the time this can fire. The
            # review is a rescue, not a step the file depends on, so the job ends exactly as it
            # would have before there was one - and the store is still written below.
            logger.error(f"The review of {len(reviewable)} short chunks failed outright ({e}); "
                         f"carrying on as though none had been asked about")
            verdicts = {}
        accepted, outcome.corrected_chunks = review_tally(verdicts)
        outcome.reviewed_chunks = len(verdicts)
        outcome.accepted_chunks = len(accepted)

    # Written after the review, so a chunk's record carries the verdict on it. Both kinds are
    # kept, whatever the verdict was, because the store is what a failure leaves behind to be
    # read afterwards.
    await asyncio.to_thread(store_chunks, os.path.basename(en_sub_path),
                            [chunk_record(n, batch, before_review[n], results[n], verdicts.get(n))
                             for n, batch in enumerate(chunks)])

    usable = []
    visible = unchanged = 0
    accepted_gaps = []
    for n, (batch, raw_text) in enumerate(zip(chunks, results)):
        parsed = parsed_by_chunk[n]
        source = {idx: sub.text.strip() for idx, sub in batch}
        if source_lang == SIMPLIFIED_LANG:
            # A line whose characters both scripts share is right when it comes back unchanged, so
            # only the lines that had to change say whether the model echoed the file.
            source = {idx: text for idx, text in source.items()
                      if subtitle_language.has_simplified(text)}
            # And a Simplified character the model let through is finished off by OpenCC.
            parsed = {idx: (opencc.OpenCC(OPENCC_SIMPLIFIED_MODE).convert(text)
                            if text.strip() != source.get(idx)
                            and subtitle_language.has_simplified(text) else text)
                      for idx, text in parsed.items()}
        usable.append(dict(parsed))
        visible += len(source)
        unchanged += sum(parsed.get(i, "").strip() == text for i, text in source.items())
        gaps = missing_ids(batch, parsed)
        if not gaps:
            continue
        if n in accepted:
            # Let through on the reviewer's word, so the cue is left out of the saved file rather
            # than kept as English: a zh-TW subtitle with an English line in it is the thing the
            # save-time drop exists to prevent, and a gap the reviewer called harmless is one.
            accepted_gaps += gaps
            continue
        outcome.failed_chunks += 1
        if raw_text:
            outcome.unusable_chunks += 1
        else:
            outcome.unanswered_chunks += 1
    outcome.total_chunks = total_chunks
    outcome.echoed = visible > 0 and (unchanged == visible or
                                      (unchanged >= ECHO_MIN_CUES and unchanged * 2 > visible))
    if require_all and (outcome.failed_chunks or outcome.echoed):
        problem = (f"{outcome.failed_chunks} of {total_chunks} chunks had no usable translation"
                   if outcome.failed_chunks else f"the model returned most of the {language_name(source_lang)} unchanged")
        logger.error(f"FAILED: {en_sub_path}: {problem}; nothing saved")
        return outcome

    # Apply translations
    success_count = 0
    for updates in usable:
        for sub_id, new_text in updates.items():
            subs[sub_id].text = new_text.strip().replace("\r", "")
            success_count += 1

    logger.info(f"Applied {success_count} translations.")
    if success_count == 0:
        # Saving would write the English text under the target name, and the
        # skip check would then block every retry.
        logger.error(f"FAILED: no line of {en_sub_path} was translated; nothing saved")
        return outcome

    # A cue no chunk carried has nothing to say in the target language: it is a letter of a sign
    # the video draws itself, or an empty styling cue. Keeping its English text looked harmless
    # while it sat under an `{\an8}` tag beside the sign, but an SRT cannot carry that tag, so on
    # save every one of them drops to the bottom of the screen and flickers over the dialogue -
    # 3760 fragments in one 86 EIGHTY-SIX episode, 1636 of them overlapping a translated line. The
    # typesetting stays available in the video's own signs track.
    held_back = [i for i in range(len(subs)) if i not in sent_cue_ids]
    still_syllables = [i for i in sorted(sent_cue_ids)
                       if stayed_a_typeset_syllable(subs[i].plaintext)]
    drop = sorted(set(held_back) | set(still_syllables) | set(accepted_gaps), reverse=True)
    if drop:
        for i in drop:
            del subs[i]
        logger.info(f"Left {len(drop)} cues out of the saved file: {len(held_back)} with nothing to "
                    f"translate, {len(still_syllables)} that came back untranslated syllables, "
                    f"{len(set(accepted_gaps))} the reviewer let through untranslated")

    # Apply timing offset to ALL subtitles so every line is shifted consistently,
    # including any lines the translation skipped or left untouched.
    if TIME_OFFSET_MS != 0:
        for sub in subs:
            sub.start = max(0, sub.start + TIME_OFFSET_MS)
            sub.end   = max(0, sub.end   + TIME_OFFSET_MS)
        logger.info(f"Applied {TIME_OFFSET_MS}ms offset to all {len(subs)} subtitles.")

    # Save
    new_path = output_subtitle_path(en_sub_path, target_lang)
    await in_media_pool(subs.save, new_path, encoding="utf-8")

    try:
        await in_media_pool(_match_owner_and_mode, new_path, en_sub_path)
    except:
        pass

    # What the name used to say, kept where it can be asked by path (ADR 0007). It goes in after
    # the save and never in front of it: the file on disk is the translation, and this is only the
    # note that this service made it. `record` swallows its own errors for the same reason.
    await asyncio.to_thread(
        translations.record, DB_FILE, path=new_path, target_lang=target_lang,
        source_lang=source_lang, source_path=en_sub_path,
        backend=translator.backend, model=translator.model)

    logger.info(f"DONE: Saved {new_path}")
    outcome.ok = True
    return outcome

def _first_existing(paths) -> str | None:
    """The first of these paths that exists, or None."""
    return next((path for path in paths if os.path.exists(path)), None)


async def process_movie(input_path: str, translator: Translator | None = None, target_lang: str = DEFAULT_TARGET_LANG):
    """
    The legacy translation flow. Handles both single files and series folders.
    - If input_path is a source subtitle (`.en.srt`, `.ja.srt`): translate that exact file
    - If input_path is a video file: translate the source subtitle of that exact video
    - If input_path is a folder: find all source subtitles, MKV and MP4 files and translate them

    Any other single path is refused: nothing else in the folder is translated under its name.

    Legacy since ADR 0008: `/translate` queues jobs now, so the only caller left is
    `run_next_queued_job`, draining rows that were already in the `job_queue` table when this
    version was deployed. Nothing writes to that table any more - `add_to_queue` is reached only
    from here, through `queue_on_limit`, which only this flow passes - so it empties and stays
    empty. It is kept rather than deleted because it is the one thing that can still finish
    work a previous version accepted; `translate_targets` is where the same three shapes of
    path are read for the job queue.
    """
    langs = source_langs(target_lang)
    if not await in_media_pool(os.path.exists, input_path):
        logger.error(f"Path not found: {input_path}")
        mark_done_in_queue(input_path, target_lang)
        return

    # Check if input is a folder (series) or file
    if await in_media_pool(os.path.isdir, input_path):
        logger.info(f"SERIES: Processing folder {input_path}")
        movie_dir = input_path

        # Find all source subtitles, MKV and MP4 files in the folder
        srt_files, video_files = await in_media_pool(_source_and_video_files, movie_dir, langs)
        if not srt_files and not video_files:
            sidecars = " or ".join(subtitle_suffix(lang) for lang in langs)
            logger.warning(f"SKIP: No {sidecars} or MKV/MP4 files found in {movie_dir}")
            mark_done_in_queue(input_path, target_lang)
            return

        logger.info(f"SERIES: Found {len(srt_files)} source subtitle(s) and "
                    f"{len(video_files)} video file(s).")

        # Process existing source subtitles — skip individual episodes already translated
        processed_bases = set()
        for srt_file in sorted(srt_files):
            base       = strip_source_suffix(srt_file, langs)
            srt_lang   = subtitle_source_lang(srt_file, langs)
            srt_path   = os.path.join(movie_dir, srt_file)
            out_path = await in_media_pool(_first_existing, existing_translation_paths(srt_path, target_lang))
            if out_path:
                logger.info(f"EPISODE: Skipping {srt_file}, {os.path.basename(out_path)} already exists.")
                processed_bases.add(base.lower())
                continue
            processed_bases.add(base.lower())
            logger.info(f"EPISODE: Translating {srt_file} from {language_name(srt_lang)}")
            success = await translate_single_subtitle(srt_path, translator, target_lang,
                                                     source_lang=srt_lang)
            if not success:
                logger.warning(f"EPISODE: Failed to translate {srt_path}")

        # Process video files whose translation doesn't exist yet
        for video_file in sorted(video_files):
            base    = os.path.splitext(video_file)[0]
            out_path = await in_media_pool(_first_existing,
                                           done_subtitle_paths(os.path.join(movie_dir, video_file), target_lang))
            if out_path:
                logger.info(f"EPISODE: Skipping {video_file}, {os.path.basename(out_path)} already exists.")
                continue
            if base.lower() in processed_bases:
                logger.info(f"EPISODE: Skipping {video_file}, its source subtitle was already processed.")
                continue
            video_path = os.path.join(movie_dir, video_file)
            if (target_lang == DEFAULT_TARGET_LANG
                    and await extract_traditional_subtitle(video_path)):
                continue
            logger.info(f"EPISODE: Extracting subtitle from {video_file}")
            extracted = await extract_source_sub_from_mkv(video_path, langs=langs)
            if extracted is None:
                logger.warning(f"EPISODE: Could not extract subtitle from {video_file}")
                continue
            success = await translate_single_subtitle(extracted.path, translator, target_lang,
                                                     source_lang=extracted.lang)
            if not success:
                logger.warning(f"EPISODE: Failed to translate {extracted.path}")

        logger.info(f"SERIES: Completed {movie_dir}")
        log_history(input_path, "translate")
        mark_done_in_queue(input_path, target_lang)
    else:
        # Single file mode — the file named is the file translated.
        #
        # Nothing here falls back to another file in the folder. It used to: a path that was no
        # `.en.srt` took the first English subtitle of the whole season folder, so posting
        # S01E09's subtitle silently translated S01E01 and wrote the result under S01E01's name.
        # A source subtitle is translated as given, a video is resolved to its own sidecar or its
        # own embedded track (find_source_subtitle), and anything else is refused.
        source_lang = subtitle_source_lang(input_path, langs)
        if source_lang is not None:
            source = SourceSubtitle(input_path, "the file that was posted", source_lang)
        elif is_video_file(input_path):
            source = await find_source_subtitle(input_path, langs=langs)
            if source is None:
                logger.warning(f"SKIP: {no_source_subtitle_message(langs)} for "
                               f"{os.path.basename(input_path)}")
                mark_done_in_queue(input_path, target_lang)
                return
        else:
            sidecars = " or ".join(subtitle_suffix(lang) for lang in langs)
            logger.warning(f"SKIP: {input_path} is neither a video nor a source subtitle "
                           f"({sidecars}); nothing was translated, and no other file in the "
                           f"folder was translated in its place")
            mark_done_in_queue(input_path, target_lang)
            return

        # Skip if the translation already exists for this specific file.
        out_path = await in_media_pool(_first_existing,
                                       existing_translation_paths(source.path, target_lang))
        if out_path:
            logger.info(f"SKIP: {out_path} already exists.")
            mark_done_in_queue(input_path, target_lang)
            return

        logger.info(f"START: Translating {os.path.basename(source.path)} from "
                    f"{language_name(source.lang)}")
        success = await translate_single_subtitle(source.path, translator, target_lang,
                                                 source_lang=source.lang)
        if success:
            log_history(input_path, "translate")
        mark_done_in_queue(input_path, target_lang)

# ================= SCHEDULER & APP =================

async def run_next_queued_job():
    """One pass of the legacy hourly queue: the oldest `job_queue` row, if the daily limit
    leaves room for it. Production's `job_queue` held no rows when ADR 0008 was written and
    nothing fills it now, so this is a drain for whatever a previous version left behind."""
    used = get_calls_last_24h()
    if (DAILY_LIMIT - used) > LIMIT_HEADROOM:
        next_job = pop_from_queue()
        if next_job:
            next_file, target_lang = next_job
            logger.info(f"MONITOR: Starting queued job: {next_file} ({target_lang})")
            await process_movie(next_file, target_lang=target_lang)

async def queue_monitor():
    while True:
        await run_next_queued_job()
        await asyncio.sleep(3600)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    interrupted_seerr_issues = init_db()
    await translate_gemma_client.parallel.set_limit(saved_parallel_requests())
    asyncio.create_task(queue_monitor())
    asyncio.create_task(job_worker())
    for issue_id in interrupted_seerr_issues:
        LOOKUP_POOL.submit(report_to_seerr, issue_id)
    yield
    # Shutdown (if needed)

app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
@dataclass(frozen=True)
class TranslateTarget:
    """One job a `/translate` request turns into: which file the job is about, and the subtitle
    the request named for it.

    `path` is the job's `video_path` - the video, where the request names or reaches one, so the
    row sits beside the rows the library page makes for that same title and a badge can answer
    from it. `source_path` is the subtitle the request named, and it is kept because a request
    that names a file means that file: Bazarr posts the subtitle it has just downloaded, and a
    job that went looking for a source of its own could pick the `.en.srt` next door over the
    `.ja.srt` that was posted. Where the subtitle has no video beside it at all, `path` is the
    subtitle itself: there is nothing else to name the work after.
    """
    path: str
    source_path: str | None
    title: str


def _target_for_source(source_path: str) -> TranslateTarget:
    """The job a posted source subtitle becomes, named after its video where it has one."""
    stem = strip_source_suffix(source_path)
    for suffix in VIDEO_SUFFIXES:
        if os.path.exists(stem + suffix):
            return TranslateTarget(stem + suffix, source_path, os.path.basename(stem + suffix))
    return TranslateTarget(source_path, source_path, os.path.basename(source_path))


def translate_targets(input_path: str, langs: tuple[str, ...]) -> list[TranslateTarget]:
    """What a `/translate` request asks for, as one target per file to translate.

    This is the file-system half of the endpoint, and the only half that touches the media
    folder, so it runs in the media pool like every other file check (GLOSSARY: Media pool).
    It answers for the three shapes `/translate` has always taken:

    - a folder: one target per episode, the source subtitle each episode has (English before
      Japanese, one per video, `preferred_source_subtitles`) and then the videos that have no
      source subtitle beside them, whose own job extracts or downloads one;
    - a source subtitle: that file, and nothing else in the folder;
    - a video: that video, whose job looks its source up the way a library job does.

    Anything else - a path that is gone, a `.txt`, a `.zh-TW.srt` - is no translation this
    service can make, and answers with no targets rather than with a guess at a neighbouring
    file.
    """
    if not os.path.exists(input_path):
        return []
    if os.path.isdir(input_path):
        names = sorted(os.listdir(input_path))
        targets = [_target_for_source(os.path.join(input_path, name))
                   for name in preferred_source_subtitles(names, langs)]
        covered = {os.path.splitext(os.path.basename(t.path))[0].lower() for t in targets}
        targets += [TranslateTarget(os.path.join(input_path, name), None, name)
                    for name in names
                    if is_video_file(name) and os.path.splitext(name)[0].lower() not in covered]
        return targets
    if is_source_subtitle(input_path, langs):
        return [_target_for_source(input_path)]
    if is_video_file(input_path):
        return [TranslateTarget(input_path, None, os.path.basename(input_path))]
    return []


@app.post("/translate")
async def trigger_translation(req: SubtitleRequest):
    """Translate what this path names, as jobs in the one job queue (ADR 0008).

    This is the endpoint Bazarr's post-processing hook posts to, and until ADR 0008 it was the
    one way to ask this service for work that left no trace an operator could see: the request
    ran `process_movie` in a background task, so a translation Bazarr started was invisible on
    the page, could not be stopped, and could not be rerun. It now queues ordinary jobs, which
    is the whole of the change: the same runner, the same records, the same list.

    The answer is unchanged in shape - `{"status": "processing_async"}` the moment the jobs are
    queued, never the finished translation - because the hook reads it out of a `curl` in
    Bazarr's log and times out after 30 seconds. A path that names nothing to translate says so
    instead of claiming work is under way.
    """
    langs = source_langs(req.target_lang)
    targets = await in_media_pool(translate_targets, req.path, langs)
    if not targets:
        logger.warning(f"TRANSLATE: nothing to translate at {req.path}")
        return {"status": "nothing_to_translate",
                "message": f"{req.path} is no folder, video or "
                           f"{' or '.join(subtitle_suffix(lang) for lang in langs)} to translate"}
    # The translator a request with no model in it has always used: whatever TRANSLATOR_BACKEND
    # names, and a local model that falls back to Gemini chunk by chunk. The fallback travels in
    # `params` because it is not a column and the runner must rebuild the same translator: a
    # library job, which names its own model, still gets no fallback it did not ask for.
    translator = default_translator()
    created = queued = 0
    for target in targets:
        params = {"gemini_fallback": translator.gemini_fallback}
        if target.source_path:
            params["source_path"] = target.source_path
        _, is_new = jobs.add(DB_FILE, op="translate", video_path=target.path,
                             target_lang=req.target_lang, title=target.title,
                             backend=translator.backend, model=translator.model, params=params,
                             origin=jobs.ORIGIN_API)
        created += is_new
        queued += not is_new
    job_wakeup.set()
    logger.info(f"TRANSLATE: queued {created} job(s) for {req.path} ({req.target_lang})")
    already = f", {queued} already queued" if queued else ""
    return {"status": "processing_async",
            "message": f"Queued {created} translation job{'' if created == 1 else 's'}{already}"}

@app.post("/sync")
async def sync_folder(req: SyncRequest, background_tasks: BackgroundTasks):
    """
    Start an async sync job. Returns a job_id immediately; poll
    GET /sync/progress/{job_id} (SSE) for live per-file progress.
    """
    if not await in_media_pool(os.path.exists, req.path):
        return {"status": "error", "message": "Path not found"}

    _prune_sync_jobs()
    job_id = str(uuid.uuid4())
    sync_jobs[job_id] = {
        "status":  "starting",
        "total":   0,
        "current": 0,
        "files":   [],
    }
    logger.info(f"SYNC: Queued job {job_id} for {req.path} (priority={req.priority})")
    background_tasks.add_task(run_ffsubsync_with_progress, job_id, req.path, req.priority, req.target_lang)
    return {"job_id": job_id, "status": "started"}


@app.get("/sync/progress/{job_id}")
async def sync_progress(job_id: str):
    """SSE endpoint — streams job state once per second until done/error."""
    async def event_gen():
        while True:
            job = sync_jobs.get(job_id)
            if job is None:
                yield f"data: {json.dumps({'status': 'error', 'message': 'Job not found'})}\n\n"
                break
            yield f"data: {json.dumps(job)}\n\n"
            if job["status"] in ("done", "error"):
                break
            await asyncio.sleep(1)

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/history")
def history_endpoint(limit: int = 200):
    return {"history": get_history(limit)}


# ================= LIBRARY JOBS =================

# The media server configured in .env (JELLYFIN_URL), in switcher order:
# at most one, because Jellyfin is the only media server this backend talks to.
SERVERS = configured_servers()

# Seerr (ADR 0011). The webhook is off without a secret; the reply on an issue is off without the
# URL and API key.
SEERR_WEBHOOK_SECRET = os.getenv("SEERR_WEBHOOK_SECRET", "")
SEERR_TRANSLATE_AVAILABLE = os.getenv("SEERR_TRANSLATE_AVAILABLE", "").strip().lower() in ("1", "true", "yes", "on")
SEERR = (seerr.SeerrClient(os.environ["SEERR_URL"], os.environ["SEERR_API_KEY"])
         if os.getenv("SEERR_URL") and os.getenv("SEERR_API_KEY") else None)
LIBRARY_TTL_SECONDS = 120
_library_cache: dict = {}   # server name -> (fetched_at, titles, episodes_by_show)
# Each title and episode carries the subtitle paths the server listed with it, so
# a language switch re-answers the badges out of this cache, with no new lookup
# and no file check.
job_wakeup = asyncio.Event()
# Lookups (media servers, llama-swap's model list) get their own threads, so
# the library stays responsive while a translation fills the default pool;
# posters get a separate pool so a slow server's posters can't starve them.
LOOKUP_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="lookup")
MODELS_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="models")
POSTER_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="poster")
# The media folder is a hard NFS mount in production: a file check on it can
# wait forever, it never fails by itself, and the thread waiting there cannot
# be cancelled. It gets its own pool, so a stuck folder cannot take the lookup,
# model and poster pools with it. A job or a legacy request waits for the folder
# as long as it takes, in a thread no other request depends on. No page waits
# here: the library pages and a show page answer their badges out of the media
# server's own listings, so a stalled media folder can hold no page.
# At most MEDIA_POOL_WORKERS checks wait there at once; the lookup, model and
# poster pools, and the event loop, stay free whatever the media folder does.
MEDIA_POOL_WORKERS = 8
MEDIA_POOL = ThreadPoolExecutor(max_workers=MEDIA_POOL_WORKERS, thread_name_prefix="media")
GEMINI_RETRY_SECONDS = 600
_gemini_blocked_until = 0.0


async def run_in(pool, fn, *args, **kwargs):
    return await asyncio.get_running_loop().run_in_executor(pool, functools.partial(fn, *args, **kwargs))


async def in_lookup_pool(fn, *args, **kwargs):
    return await run_in(LOOKUP_POOL, fn, *args, **kwargs)


async def in_media_pool(fn, *args, **kwargs):
    """Media-folder work a job or a legacy request waits for as long as the
    media folder takes.

    It runs in a thread, so a folder that answers slowly never holds the event loop
    the requests are served on. No page calls this: a badge comes from a media
    server's listings."""
    return await run_in(MEDIA_POOL, fn, *args, **kwargs)


async def run_translate_job(job, report) -> tuple[str, str]:
    """Translate one title, whoever asked for it.

    The job names one of two things in `video_path`: a video, whose source subtitle this looks
    up the way it always has, or - for a request that named a subtitle and had no video beside
    it - that subtitle. A request that named a subtitle *and* had a video records both: the
    video in `video_path`, so the row sits with the library's own rows for that title, and the
    subtitle in `params["source_path"]`, so the file the request named is the file translated
    and no neighbouring `.en.srt` is picked up in its place (ADR 0008).
    """
    global _gemini_blocked_until
    video, lang = job["video_path"], job["target_lang"]
    if lang == SOURCE_LANG:
        return "failed", "English is the source language; pick another target"
    langs = source_langs(lang)
    posted = job["params"].get("source_path")

    def stopped() -> bool:
        """Whether the operator has asked this job to stop (ADR 0008)."""
        return jobs.cancel_requested(DB_FILE, job["id"])

    if posted:
        posted_lang = subtitle_source_lang(posted, langs)
        if posted_lang is None:
            return "failed", (f"{os.path.basename(posted)} is no subtitle in "
                              f"{' or '.join(language_name(l) for l in langs)}")
        if not await in_media_pool(os.path.exists, posted):
            return "failed", f"{os.path.basename(posted)} is gone"
        done_paths = existing_translation_paths(posted, lang)
    else:
        if not await in_media_pool(os.path.exists, video):
            return "failed", "Video file not found"
        done_paths = done_subtitle_paths(video, lang)
    existing = await in_media_pool(_first_existing, done_paths)
    if existing and not job["overwrite"]:
        return "skipped", f"{os.path.basename(existing)} already exists"

    said_a_phase = False

    def phase(message: str) -> None:
        """What this job shows while it looks for its source subtitle. Only a message: the job's
        progress keeps meaning translation only."""
        nonlocal said_a_phase
        said_a_phase = True
        jobs.update(DB_FILE, job["id"], message=message)

    # The title's own Traditional Chinese beats any translation of it (ADR 0012). Not for a request
    # that named the file to translate, and not for an overwrite of a file that already is
    # Traditional: that operator has one and is asking for the model's.
    if not posted and lang == DEFAULT_TARGET_LANG and not (
            existing and await in_media_pool(_text_kind, existing)
            in (None, subtitle_language.TRADITIONAL)):
        track = await extract_traditional_subtitle(video, phase, stopped)
        if track:
            return "done", (f"Wrote {os.path.basename(sidecar_subtitle_path(video, lang))} from the "
                            f"Traditional Chinese already in the video, {track}; nothing was translated")
        if stopped():
            return jobs.CANCELLED, "Stopped before any translation was asked for; nothing was saved"

    if posted:
        source = SourceSubtitle(posted, "the file that was posted", posted_lang)
    else:
        source = await find_source_subtitle(video, phase, langs)
        if source is None:
            return "failed", no_source_subtitle_message(langs)
    if said_a_phase:
        phase("")        # the lookup is over: from here the job shows translation progress only
    # Written now and not when the job was queued: which language a title is translated out of is
    # not known until its source subtitle has been found, and for a job that extracts or
    # downloads one, that is minutes after the row appeared (GLOSSARY: Source language).
    jobs.update(DB_FILE, job["id"], source_lang=source.lang)
    if stopped():
        return jobs.CANCELLED, "Stopped before any translation was asked for; nothing was saved"
    # Named from the source and not from the video, because that is the file the save writes
    # (`output_subtitle_path`) and the two part company for a job whose source is a subtitle with
    # no video beside it at all.
    out_path = output_subtitle_path(source.path, lang)
    translator = Translator(backend=job["backend"], model=job["model"],
                            gemini_fallback=bool(job["params"].get("gemini_fallback")))
    outcome = await translate_single_subtitle(source.path, translator, lang, progress=report,
                                              queue_on_limit=False, require_all=True,
                                              source_lang=source.lang, should_cancel=stopped)
    if outcome.cancelled:
        return jobs.CANCELLED, (f"Stopped after {outcome.completed_chunks} of "
                                f"{outcome.total_chunks} chunks; nothing was saved")
    if outcome:
        reviewed = ""
        if outcome.reviewed_chunks:
            reviewed = (f"; {REVIEW_MODEL} reviewed {outcome.reviewed_chunks} short "
                        f"{'chunk' if outcome.reviewed_chunks == 1 else 'chunks'}, filled "
                        f"{outcome.corrected_chunks} and let {outcome.accepted_chunks} through")
        return "done", (f"Wrote {os.path.basename(out_path)} "
                        f"({language_name(source.lang)}: {source.label}){reviewed}")
    if outcome.limit:
        _gemini_blocked_until = time.time() + GEMINI_RETRY_SECONDS
        return "queued", "Waiting for Gemini's daily limit"
    if outcome.failed_chunks:
        problems = []
        if outcome.unanswered_chunks:
            problems.append(f"{job['model']} did not answer {outcome.unanswered_chunks} of {outcome.total_chunks} chunks")
        if outcome.unusable_chunks:
            problems.append(f"{outcome.unusable_chunks} of {outcome.total_chunks} chunks came back with missing, "
                            f"untranslated or no usable lines" + ("" if outcome.unanswered_chunks else f" from {job['model']}"))
        if outcome.reviewed_chunks:
            problems.append(f"{REVIEW_MODEL} reviewed {outcome.reviewed_chunks} of them and could "
                            f"not rescue {outcome.failed_chunks}")
        return "failed", "; ".join(problems) + "; nothing was saved, so it can be retried"
    if outcome.echoed:
        return "failed", (f"{job['model']} returned most of the "
                          f"{language_name(source.lang)} unchanged; nothing was saved, "
                          f"so it can be retried with another model")
    return "failed", outcome.reason or f"Translation with {job['model']} failed"


async def run_sync_job(job, report) -> tuple[str, str]:
    video = job["video_path"]
    target = await in_media_pool(subtitle_to_sync, video, job["target_lang"])
    if target is None:
        return "skipped", f"No {os.path.basename(sidecar_subtitle_path(video, job['target_lang']))} to sync"
    cmd, method = await in_media_pool(ffsubsync_command, video, target,
                                      job["params"].get("priority", "auto"))
    result = await asyncio.to_thread(subprocess.run, cmd, capture_output=True, text=True, timeout=1800)
    if result.returncode != 0:
        return "failed", f"ffsubsync ({method}) failed: {(result.stderr or 'unknown error')[-300:]}"
    return "done", f"Synced against the {'English subtitle' if method == 'srt' else 'audio'}"


async def run_benchmark_job(job, report) -> tuple[str, str]:
    """Translate this case's sample with one model and store what came back, one
    request at a time and one row per paragraph.

    No subtitle file is written anywhere: the output goes into the run's own rows.
    That is the whole point of a benchmark run - it cannot overwrite the reference
    it depends on, and with no file and no badge op (jobs: badge_targets) it leaves
    every badge exactly as it was.

    A request is the filled chunk a translate job would send, and every covered
    paragraph inside it is scored on its own cues (ADR 0003): the call budget is
    still one per request, and what the run gains is seeing whether the model keeps
    40-odd lines numbered and in order rather than two.

    Each request's paragraphs are stored as its reply comes back rather than all of
    them at the end, so a run cut short by a restart keeps the paragraphs it had
    already finished and only the unfinished row is marked."""
    global _gemini_blocked_until
    params = job["params"]
    if not benchmark.run_exists(DB_FILE, params["run"]):
        return "failed", "This benchmark run has been deleted"
    # A run queued before requests became filled chunks and resumed after it would
    # rank its first model over sample_size paragraphs and the rest over every
    # covered paragraph of a few chunks - unequal pools pooled into one corpus chrF
    # (ADR 0003). Fail this job rather than add the second shape to that run.
    if benchmark.mixes_request_shapes(DB_FILE, params["run"]):
        return "failed", ("This run was started before a request became a filled chunk; "
                          "start a new run to compare models")
    if job["backend"] == "gemini" and client is None:
        return "failed", f"{job['model']} needs Gemini, but GEMINI_API_KEY is not set"
    case = benchmark.case(DB_FILE, params["case"])
    if case is None:
        return "failed", "This test case has been removed"
    try:
        source = await in_media_pool(benchmark.read_source, case["video_path"], case["source_naming"])
    except Exception as e:
        logger.warning(f"BENCHMARK {case['title']}: {e}")
        source_path = sidecar_named(case["video_path"], case["source_naming"])
        return "failed", f"Could not read {os.path.basename(source_path)}"
    # get_smart_chunks AND filled_paragraphs: a run sends the chunk a translate job
    # sends, and scores each covered paragraph inside it (ADR 0003). The grouping is
    # still passed in rather than reinvented here - the paragraph and the chunk are
    # production's, and a benchmark defines neither of its own. What stays paragraph-
    # based is the sampled and scored unit (ADR 0002): a case's reference may cover as
    # few as MIN_COVERAGE of its paragraphs, so an uncovered paragraph the chunk
    # carries is translated with it and then dropped rather than scored against
    # nothing.
    # Named chunks rather than requests because `requests` is the HTTP library here.
    chunks = benchmark.requests(source, case["reference_text"], get_smart_chunks,
                                filled_paragraphs, params["size"])
    if not chunks:
        return "failed", "No paragraph of this case has a reference cue to score against"
    # One call per request, not per paragraph: a request carries several of them.
    if job["backend"] == "gemini" and (get_calls_last_24h() + len(chunks)) > DAILY_LIMIT:
        _gemini_blocked_until = time.time() + GEMINI_RETRY_SECONDS
        return "queued", "Waiting for Gemini's daily limit"
    unanswered = stored = 0
    for done, chunk in enumerate(chunks, start=1):
        if job["backend"] == "gemini" and get_calls_last_24h() >= DAILY_LIMIT:
            _gemini_blocked_until = time.time() + GEMINI_RETRY_SECONDS
            return "queued", "Waiting for Gemini's daily limit"
        for request in _benchmark_requests(job, chunk):
            reply, retries = await _benchmark_reply(job, case, source, request)
            # One reply, classified again for each paragraph it was supposed to carry: a
            # paragraph that lost a line is unusable alone, and the retries that bought
            # this reply belong to the request, so every row of it stores the same count.
            for paragraph in request["paragraphs"]:
                output, status = benchmark.evaluate_reply(paragraph, reply, parse_gemini_response)
                if status == "unanswered":
                    unanswered += 1
                stored += 1
                saved = benchmark.add_result(DB_FILE, run_id=params["run"], case_id=case["id"],
                                             backend=job["backend"], model=job["model"],
                                             paragraph=paragraph["index"],
                                             source_text=paragraph["source"],
                                             reference_text=paragraph["reference"],
                                             output=output, status=status, retries=retries,
                                             request=request["index"])
                if not saved:
                    return "failed", "This benchmark run has been deleted"
        report(done / len(chunks))
    # One unreachable model fails only its own rows: the remaining models in the run
    # still execute their jobs and produce a comparison.
    if unanswered == stored:
        return "failed", f"{job['model']} did not answer any of {len(chunks)} requests"
    return "done", f"{stored} paragraphs with {job['model']}"


def _benchmark_requests(job, chunk) -> list[dict]:
    """The requests a run sends this model for one sampled chunk: the chunk itself,
    or - for a model a translate job sends one paragraph at a time
    (sends_one_paragraph) - each covered paragraph in it as a request of its own.

    The chunk is still what is sampled, so every model in a run is scored on the same
    paragraphs; only how they are asked for follows what a translate job sends. An
    uncovered paragraph would be a request scored against nothing, so it is not sent."""
    if not sends_one_paragraph(job["backend"], job["model"]):
        return [chunk]
    return [{"index": paragraph["index"], "cues": paragraph["cues"], "paragraphs": [paragraph]}
            for paragraph in chunk["paragraphs"]]


async def _benchmark_reply(job, case, source, request) -> tuple[str | None, int]:
    """Send one request's chunk to one model and return (reply_or_None, retries_used).

    Every model is sent the benchmark's own prompt, Gemini included: what differs
    per backend is only how it is sent. Production cannot do this, which is why the
    prompt is assembled here - it builds Gemini's prompt inline and the local one
    inside the model client, and neither can name a source language other than
    English.

    TranslateGemma is the one exception, and keeps the template its chat format
    requires on its own endpoint: handed this prompt, its template could not read
    it, and it would be measured as it will never be used."""
    batch = benchmark.batch_text(request)
    previous = context_before(source, request["cues"])
    if job["backend"] == "llama-swap" and uses_translategemma_prompt(job["model"]):
        return await translate_gemma_client.translate_counted(batch, "", job["model"], case["target_lang"],
                                                              previous, case["source_lang"])
    prompt = benchmark.prompt(batch, case["source_lang"], case["target_lang"], previous)
    if job["backend"] == "gemini":
        return await _generate_with_gemini_counted(prompt, job["model"], request["index"],
                                                   temperature=TEMPERATURE)
    return await translate_gemma_client.send_prompt_counted(prompt, job["model"])


def _source_encodings(data: bytes, script: str | None) -> tuple[str, ...]:
    """The encodings to try on these bytes, in the order to try them, for a source whose name
    declares this script (ConvertSource.script, None when the name says only "Chinese").

    utf-8 comes first because it is what this service, Bazarr and OpenSubtitles write, and
    utf-8-sig reads it whether or not an editor left a byte order mark in front of it, which
    plain utf-8 would keep as a character. A UTF-16 byte order mark is read for what it says
    instead of being guessed at: such a file is a real subtitle and converts like any other.

    The two legacy encodings are ordered by the declared script, because that decides which of
    them is right far better than trying them in a fixed order can: gb18030 accepts every byte
    pair Big5 uses, so a Big5 sidecar offered to gb18030 first decodes into wrong characters
    rather than failing, and big5 would never be reached at all. A name that says Traditional is
    read as Big5 first; Simplified and a name that says only "Chinese" are read as GB18030
    first, that being the commoner file. An ambiguous name on a Big5 file can still be
    mis-decoded this way, which is why the encoding used is named in the finished job's
    message."""
    legacy = ("big5", "gb18030") if script == "traditional" else ("gb18030", "big5")
    if data[:2] in UTF16_BOMS:
        return ("utf-16", "utf-8-sig", *legacy)
    return ("utf-8-sig", *legacy)


def _reads_as_chinese_subtitle(text: str) -> bool:
    """Whether this candidate decode is plausible Chinese subtitle text, which is the only
    evidence that the encoding that produced it is the one the file was written in.

    A decode holding any private-use character is rejected outright: nothing writes a subtitle
    with characters no font agrees on, so one of them is a legacy codec that landed there by
    accident. Otherwise the share of script-bearing characters falling outside
    PLAUSIBLE_SUBTITLE_RANGES is weighed against IMPLAUSIBLE_SCRIPT_RATIO, where that comment
    records what the share measures at. A share rather than a single character, and a share of
    the script-bearing characters rather than of the whole file, because an SRT is mostly ASCII
    timing lines: measured over every character, the mojibake this rejects scores 0.082 and a
    threshold that low would reject a subtitle carrying one Japanese song title.

    The share is multiplied out rather than divided, so a decode with no script-bearing
    character at all - an all-ASCII subtitle - needs no special case and is plausible."""
    if any(PRIVATE_USE_AREA[0] <= ord(ch) <= PRIVATE_USE_AREA[1] for ch in text):
        return False
    script_bearing = [ch for ch in text if not ch.isascii() and not ch.isspace()]
    implausible = sum(1 for ch in script_bearing
                      if not any(low <= ord(ch) <= high for low, high in PLAUSIBLE_SUBTITLE_RANGES))
    return implausible <= len(script_bearing) * IMPLAUSIBLE_SCRIPT_RATIO


def _load_subtitle(source_path: str, script: str | None = None) -> tuple[pysubs2.SSAFile, str]:
    """The subtitle at source_path and the encoding that read it, tried in _source_encodings
    order for a source whose name declares this script.

    A candidate is accepted only when it yields text that holds no NUL character, that reads as
    plausible Chinese subtitle text (_reads_as_chinese_subtitle), and that pysubs2 parses as a
    subtitle. Decoding without raising is not evidence of anything: gb18030 turns almost any
    bytes into characters, so a reading is judged by what it produced, and no `.srt` holds a NUL.
    A file no candidate can read is refused rather than guessed at, naming the encodings that
    were tried, so an unreadable source fails cleanly and writes nothing - never a guess
    published into the operator's media folder as their subtitle."""
    with open(source_path, "rb") as handle:
        data = handle.read()
    candidates = _source_encodings(data, script)
    for encoding in candidates:
        try:
            text = data.decode(encoding)
        except UnicodeDecodeError:
            continue
        if "\x00" in text:
            continue                    # no `.srt` holds a NUL: this is not the file read right
        if not _reads_as_chinese_subtitle(text):
            continue                    # nor is text no Chinese subtitle would be written with
        try:
            return pysubs2.SSAFile.from_string(text), encoding
        except pysubs2.exceptions.Pysubs2Error:
            continue                    # nor is text no subtitle can be read out of
    raise ValueError(f"not readable as a subtitle in {', '.join(candidates)}")


def _cue_count(path: str) -> int:
    """How many cues the subtitle at this path holds, read the way a source is read, so a
    GB18030 sidecar is counted as well as a utf-8 one."""
    subs, _ = _load_subtitle(path)
    return len(subs)


def _cues_to_protect(path: str) -> int | None:
    """How many cues the sidecar at this path holds, or None when it holds nothing an overwrite
    could destroy: the file is not there at all, or no reading of it is a subtitle.

    The overwrite guard weighs a conversion against what it would replace, and a file nobody can
    read is not work anyone paid for - an empty, truncated or half-written `zh-TW.srt` is the
    canonical reason to ask for an overwrite in the first place. So it is reported as nothing to
    protect and the repair goes through, rather than raising and being reported as the source
    being unreadable, which it was not."""
    try:
        return _cue_count(path)
    except (OSError, ValueError, pysubs2.exceptions.Pysubs2Error):
        return None


def _convert_subtitle(source_path: str, out_path: str, mode: str, script: str | None) -> str:
    """Convert every cue of the subtitle at source_path with OpenCC and write it to out_path.
    Returns the encoding source_path was read as; script is the one its name declares, which
    orders the encodings tried on it.

    pysubs2 parses and writes it, so only the text of each cue is converted and every cue
    timing is carried over untouched. The output is always utf-8 whatever the source was, and
    out_path is a partial subtitle (GLOSSARY), whose name says no format, so the format is
    named here."""
    converter = opencc.OpenCC(mode)
    subs, encoding = _load_subtitle(source_path, script)
    for line in subs:
        line.text = converter.convert(line.text)
    subs.save(out_path, encoding="utf-8", format_="srt")
    return encoding


def _cjk_characters(text: str) -> list[str]:
    """The CJK characters of this text, which is all a script measurement reads: punctuation,
    Latin names and the digits of a cue all say nothing about which script a file is in."""
    return [ch for ch in text if "\u4e00" <= ch <= "\u9fff"]


def _reads_as_simplified(text: str) -> bool:
    """Whether this text is written in Simplified characters: whether the share of its CJK
    characters that a character-level Simplified-to-Traditional conversion would rewrite is over
    SIMPLIFIED_TEXT_RATIO.

    Each character is converted on its own, so what is measured is the glyphs the text is written
    with and not the wording it uses. The characters the mapping is known to misfire on -
    TAIWAN_VARIANT_CHARACTERS - are not counted as evidence, because they are correct Traditional
    characters and a file full of Taiwanese place names is not mainland Chinese. Traditional text
    can still score above nothing on some other variant the mapping rewrites, which is why a
    share is weighed against a threshold and no single character decides. The share is multiplied
    out rather than divided, so text holding no CJK character at all needs no special case:
    nothing is over a share of nothing, and such a file reads as Traditional, the route that only
    normalises glyphs and so cannot rewrite anyone's wording."""
    converter = opencc.OpenCC("s2t")
    cjk = _cjk_characters(text)
    rewritten = sum(1 for ch in cjk
                    if ch not in TAIWAN_VARIANT_CHARACTERS and converter.convert(ch) != ch)
    return rewritten > len(cjk) * SIMPLIFIED_TEXT_RATIO


def _measured_script(source_path: str) -> str | None:
    """Which Chinese script the subtitle at source_path is written in, measured from its own text.

    This is how a sidecar whose name says only "Chinese" - `zh`, `chi`, `zho` - is routed: the
    operator never has to open the file to know which conversion is safe, and nothing the file's
    name says is consulted here.

    None when the file holds some Chinese but too little of it for the share to mean anything -
    fewer than MIN_CJK_FOR_MEASUREMENT characters - because at those lengths the measurement is
    wrong in both directions and this job never guesses a mode.

    A file holding no CJK character at all is not such a file: there is nothing in it a mode
    could rewrite, t2tw is a no-op over it, so it reads as Traditional the way text with no
    Simplified evidence always has."""
    subs, _ = _load_subtitle(source_path)
    text = "".join(line.text for line in subs)
    if 0 < len(_cjk_characters(text)) < MIN_CJK_FOR_MEASUREMENT:
        return None
    return "simplified" if _reads_as_simplified(text) else "traditional"


async def _listed_sidecars(server_name: str, item_id: str) -> frozenset[str]:
    """The listed sidecars (GLOSSARY) the media server reported beside this item's video.

    Read out of the library the pages read, so a job's source is chosen from exactly what a
    badge was answered from, and no file is opened to find it."""
    titles, episodes_by_show = await _library(server_name)
    items = [*titles, *(e for episodes in episodes_by_show.values() for e in episodes)]
    for item in items:
        if item.id == item_id:
            return item.subtitle_paths
    return frozenset()


async def run_convert_job(job, report) -> tuple[str, str]:
    """Write this title's `zh-TW` sidecar from the Chinese subtitle already beside its video.

    No model, no OpenSubtitles lookup and no source subtitle: seconds of local text work. The
    source is chosen from the item's listed sidecars by what their names say, never from a
    stream's language tag or title. The conversion applied is chosen by the script that name says
    it is, and for a name that says only "Chinese" by measuring the file's own text, so the
    finished message names the conversion actually applied rather than the one its name implied.

    The output is written to a partial subtitle and renamed, the discipline an extraction
    follows, so an interrupted conversion leaves no `zh-TW` sidecar for a badge or the next job
    to mistake for a real subtitle. Every read, write and rename happens in the media pool.

    A `<lang>.srt` already beside the video is the operator's own subtitle - possibly a
    translation they paid a model for - so it is skipped rather than clobbered, and only an
    explicit overwrite redoes the conversion over it. That check comes before the source is
    chosen, so the skip names the file that is there whatever the title's Chinese sidecars are.
    Whatever is in the way is still checked against what would replace it: a conversion holding
    under OVERWRITE_MIN_CUE_FRACTION of the existing sidecar's cues is not that subtitle redone,
    so it is refused with both counts named and the existing file is left exactly as it was. That
    check reads the folder as it is immediately before the rename rather than trusting the look
    taken at the top of the job, because the media folder is not this service's alone: a
    translation another writer landed while the conversion ran is protected, and a sidecar
    deleted while it ran leaves nothing to protect rather than turning a success into a failure.
    A sidecar no reading can make a subtitle of holds nothing to protect either, so an overwrite
    repairs it.
    A failure writes nothing: a missing video, no Chinese sidecar at all, a source that cannot be
    parsed, a source holding too little Chinese for its script to be measured, and an overwrite
    that would shrink the sidecar away each come back with the reason named."""
    video, lang = job["video_path"], job["target_lang"]
    if not await in_media_pool(os.path.exists, video):
        return "failed", "Video file not found"
    out_path = sidecar_subtitle_path(video, lang)
    existing = await in_media_pool(os.path.exists, out_path)
    if existing and not job["overwrite"]:
        return "skipped", f"{os.path.basename(out_path)} already exists"
    source = convert_source(video, await _listed_sidecars(job["server"] or "", job["item_id"]), lang)
    if source is None:
        return "failed", f"No Chinese subtitle beside {os.path.basename(video)} to convert"
    partial = partial_subtitle_path(out_path)
    try:
        script = source.script or await in_media_pool(_measured_script, source.path)
        if script is None:
            return "failed", (f"{os.path.basename(source.path)} is too short to tell Traditional "
                              f"from Simplified: name the script in its filename "
                              f"(e.g. .zh-CN.srt or .cht.srt) and convert it again")
        mode = CONVERSION_MODES[script]
        encoding = await in_media_pool(_convert_subtitle, source.path, partial, mode,
                                       source.script)
        kept = await in_media_pool(_cues_to_protect, out_path)
        if kept is not None:
            writing = await in_media_pool(_cue_count, partial)
            if writing < kept * OVERWRITE_MIN_CUE_FRACTION:
                await in_media_pool(_remove_partial_subtitle, partial)
                return "failed", (f"Refusing to overwrite {os.path.basename(out_path)}: it holds "
                                  f"{kept} cues and converting {os.path.basename(source.path)} "
                                  f"would write only {writing}")
        await in_media_pool(os.replace, partial, out_path)
    except Exception as e:
        logger.warning(f"CONVERT {os.path.basename(source.path)}: {e}")
        await in_media_pool(_remove_partial_subtitle, partial)
        return "failed", f"Could not convert {os.path.basename(source.path)}: {e}"
    return "done", (f"Wrote {os.path.basename(out_path)} from {os.path.basename(source.path)} "
                    f"with OpenCC {mode}, read as {encoding}")


# The least of the longest sidecar's cues a Traditional one has to hold to count as the title's
# full subtitle. Low, because an .srt made from typeset anime can hold several times the dialogue.
FULL_SUBTITLE_MIN_CUE_FRACTION = 0.25


@dataclass(frozen=True)
class CheckedSubtitle:
    """One subtitle file a clean job looked at: what it is (subtitle_language.KIND_LABELS), or
    None with the reason nobody could say."""
    path: str
    kind: str | None
    cues: int = 0
    reason: str = ""

    @property
    def name(self) -> str:
        return os.path.basename(self.path)


async def _ask_checker(sample: str) -> tuple[str | None, str]:
    """What the chosen language checker says these lines are: (kind, ""), or (None, why not)."""
    if language_checker() == "jev":
        try:
            kind = await in_lookup_pool(subtitle_language.ask_jev, sample, typesafe_api_key())
        except subtitle_language.CheckerError as e:
            return None, str(e)
        return kind, "" if kind else "Jev was not sure"
    model = language_check_model()
    reply = await translate_gemma_client.send_prompt(subtitle_language.checker_prompt(sample), model)
    if reply is None:
        return None, f"{model} did not answer"
    kind = subtitle_language.parse_checker_reply(reply)
    return kind, "" if kind else f"{model} was not sure"


async def _check_subtitle(video: str, path: str) -> CheckedSubtitle:
    """What this file is really written in: its text by rule, then by the language checker."""
    if not path.lower().endswith(TEXT_SUBTITLE_SUFFIXES):
        return CheckedSubtitle(path, None, reason="a picture format, which cannot be read")
    lines = await in_media_pool(subtitle_language.subtitle_lines, path)
    if lines is None:
        return CheckedSubtitle(path, None, reason="not readable as a subtitle")
    kind = subtitle_language.check_by_rules("\n".join(lines), _naming_of(video, path))
    reason = ""
    if kind is None:
        kind, reason = await _ask_checker(subtitle_language.sample_lines(lines))
    return CheckedSubtitle(path, kind, len(lines), reason)


def _naming_of(video: str, path: str) -> str:
    """What this file's name puts between the video's name and its extension: `forced.zh-TW`."""
    return os.path.splitext(path)[0][len(os.path.splitext(video)[0]) + 1:]


def _set_aside(path: str, keep_original: bool = False) -> None:
    """Move a subtitle out of the media folder into `removed_subtitles` beside the database, under
    the same folders it had, so a file removed by mistake can be copied back.

    Nothing is ever overwritten there. keep_original copies instead, for a file the next job
    replaces in place."""
    root = os.path.join(os.path.dirname(DB_FILE), "removed_subtitles")
    base = target = os.path.join(root, path.lstrip("/"))
    copies = 1
    while os.path.exists(target):
        copies += 1
        target = f"{base}.{copies}"
    os.makedirs(os.path.dirname(target), exist_ok=True)
    # copyfile, not copy2: the media folder may be a network mount whose owners and modes mean
    # nothing here. The original goes only once the copy is complete.
    shutil.copyfile(path, target)
    if not keep_original:
        os.remove(path)


def _described(checked: list[CheckedSubtitle]) -> str:
    return ", ".join(f"{c.name} ({subtitle_language.KIND_LABELS.get(c.kind) or c.reason})"
                     for c in checked)


async def _embedded_track_note(job) -> str:
    """Says that tracks inside the video stay, because the player still lists them and an
    operator would otherwise take them for files this job missed."""
    try:
        titles, episodes = await _library(job["server"] or "")
    except HTTPException:
        return ""
    for item in [*titles, *(e for listed in episodes.values() for e in listed)]:
        if item.id == job["item_id"] and item.embedded_tracks:
            count = len(item.embedded_tracks)
            return (f"; {count} subtitle track{'' if count == 1 else 's'} inside the video "
                    f"{'is' if count == 1 else 'are'} not touched")
    return ""


async def run_clean_job(job, report) -> tuple[str, str]:
    """Leave this title only its Traditional Chinese (Mandarin) subtitle files.

    Every subtitle file beside the video is checked by what it says and not by its name. One rule
    comes before all others: nothing is removed until the title has a full Traditional subtitle
    on disk. A title without one gets a translate job first and a second clean job behind it, so
    the English a translation reads is still there when it runs; if that translation fails the
    second job finds no Traditional subtitle, removes nothing and queues nothing more.

    A file nobody could place is kept and named, never removed on a guess."""
    video = job["video_path"]
    if not await in_media_pool(os.path.exists, video):
        return "failed", "Video file not found"
    names = await in_media_pool(os.listdir, os.path.dirname(video) or ".")
    paths = subtitles_beside(video, names)
    if not paths:
        return "skipped", f"No subtitle file beside the video{await _embedded_track_note(job)}"
    checked = []
    for n, path in enumerate(paths):
        checked.append(await _check_subtitle(video, path))
        report((n + 1) / len(paths))

    traditional = [c for c in checked if c.kind == subtitle_language.TRADITIONAL]
    unsure = [c for c in checked if c.kind is None]
    unwanted = [c for c in checked if c not in traditional and c not in unsure]
    longest = max((c.cues for c in checked if c.name.lower().endswith(".srt")), default=0)
    full = [c for c in traditional
            if c.cues >= longest * FULL_SUBTITLE_MIN_CUE_FRACTION
            and not PARTIAL_NAMINGS & set(_naming_of(video, c.path).lower().split("."))]

    if not full:
        if unsure:
            return "failed", f"Nothing removed: could not tell what {_described(unsure)} is"
        if job["params"].get("after_translate"):
            return "failed", "Nothing removed: the translation left no Traditional Chinese subtitle"
        target = sidecar_subtitle_path(video, DEFAULT_TARGET_LANG)
        in_the_way = next((c for c in checked if c.path == target), None)
        if in_the_way in traditional:
            return "failed", (f"Nothing removed: {in_the_way.name} holds only {in_the_way.cues} "
                              f"lines, against {longest} in the longest subtitle here")
        if in_the_way:
            # Named zh-TW and written in something else: the translation replaces it, so keep a copy.
            await in_media_pool(_set_aside, target, keep_original=True)
        same_title = dict(video_path=video, target_lang=DEFAULT_TARGET_LANG, title=job["title"],
                          server=job["server"], item_id=job["item_id"], backend=job["backend"],
                          model=job["model"], origin=job["origin"])
        jobs.add(DB_FILE, op="translate", overwrite=bool(in_the_way), **same_title)
        jobs.add(DB_FILE, op="clean", params={"after_translate": True}, **same_title)
        return "skipped", ("No full Traditional Chinese subtitle yet: queued a translation, and "
                           "the clean-up again after it")

    removed, stuck = [], []
    for c in unwanted:
        try:
            await in_media_pool(_set_aside, c.path)
        except OSError as e:
            stuck.append(f"{c.name} ({e.strerror or e})")
        else:
            translations.forget(DB_FILE, c.path)
            removed.append(c)
    message = f"Removed {_described(removed)}" if removed else "Nothing to remove"
    message += f"; kept {', '.join(c.name for c in traditional)}"
    if unsure:
        message += f"; not sure about, so left alone: {_described(unsure)}"
    message += await _embedded_track_note(job)
    if stuck:
        return "failed", f"Could not remove {', '.join(stuck)}. {message}"
    return ("done" if removed else "skipped"), message


JOB_RUNNERS = {"translate": run_translate_job, "sync": run_sync_job,
               "benchmark": run_benchmark_job, "convert": run_convert_job,
               "clean": run_clean_job}


async def run_next_job() -> bool:
    """Run the oldest queued job to completion. Returns False when nothing
    was runnable. Gemini jobs wait while the daily limit is (nearly) used up."""
    gemini_waits = time.time() < _gemini_blocked_until or (DAILY_LIMIT - get_calls_last_24h()) <= LIMIT_HEADROOM
    skip = ("gemini",) if gemini_waits else ()
    jobs.note_waiting(DB_FILE, "gemini", "Waiting for Gemini's daily limit", gemini_waits)
    job = jobs.claim_next(DB_FILE, skip)
    if job is None:
        return False
    logger.info(f"JOB {job['id']}: {job['op']} {job['video_path']} ({job['target_lang']})")

    def report(fraction):
        jobs.update(DB_FILE, job["id"], progress=round(min(max(fraction, 0), 1) * 100, 1))

    try:
        status, message = await JOB_RUNNERS[job["op"]](job, report)
    except Exception as e:
        logger.exception(f"JOB {job['id']} crashed")
        status, message = "failed", f"Error: {e}"

    server = SERVERS.get(job["server"] or "")
    # A done job wrote a sidecar; a translate or convert job that skipped found one already on
    # the media folder. Either way the file may be new to the media server, so the item
    # needs the refresh that keeps a badge true after the queue clears its finished
    # jobs. A sync job that skipped changed nothing, so it asks for none.
    # A benchmark run writes no file at all, so it asks for no rescan either: there
    # is nothing new beside the video and no badge that could answer differently.
    # A clean job took files away, and the media server lists them until it looks again.
    wrote_a_file = job["op"] in ("translate", "sync", "convert", "clean")
    needs_rescan = wrote_a_file and (status == "done" or
                                     (status == "skipped" and job["op"] in ("translate", "convert")))
    if needs_rescan and server and job["item_id"]:
        try:
            await in_lookup_pool(server.refresh, job["item_id"])
        except Exception as e:
            logger.warning(f"JOB {job['id']}: {server.label} refresh failed for {job['item_id']}: {e}")
            message += f" (warning: {server.label} refresh failed: {e})"
    if status == "done":
        log_history(job["video_path"], job["op"])
    progress = {"done": 100, "queued": 0}.get(status, jobs.get(DB_FILE, job["id"])["progress"])
    jobs.update(DB_FILE, job["id"], status=status, message=message, progress=progress)
    if job["params"].get("seerr_issue") is not None:
        await in_lookup_pool(report_to_seerr, job["params"]["seerr_issue"])
    return True


def _answer_seerr_issue(issue_id: int, message: str, resolve: bool = False) -> None:
    """Comment on a Seerr issue. A reply that fails is logged and costs no job its result."""
    if SEERR is None:
        return
    try:
        SEERR.comment(issue_id, message)
        if resolve:
            SEERR.resolve(issue_id)
    except seerr.SeerrError as e:
        logger.warning(f"SEERR: could not answer issue {issue_id}: {e}")


def report_to_seerr(issue_id: int) -> None:
    """Tell a Seerr issue how its jobs ended, once none of them is left to run.

    The issue is resolved only when something was translated and nothing failed. A title that
    already had the subtitle stays open: the user may be reporting that very file, and only a
    person can tell. Error messages stay in the jobs list, since every user can read an issue."""
    rows = jobs.for_seerr_issue(DB_FILE, issue_id)
    if not rows or any(j["status"] in jobs.ACTIVE for j in rows):
        return
    latest = {j["video_path"]: j for j in rows}.values()     # a rerun replaces the job it repeats
    done, there, failed = ([j["title"] for j in latest if j["status"] in statuses] for statuses in
                           (("done",), ("skipped",), ("failed", jobs.CANCELLED)))
    language = language_name(rows[-1]["target_lang"])
    said = []
    if done:
        said.append(f"{language} subtitles are ready for {_titles(done)}.")
    if there:
        said.append(f"There were already {language} subtitles for {_titles(there)}, so nothing "
                    f"was changed there. If they are bad, an administrator can translate again.")
    if failed:
        said.append(f"Could not translate {_titles(failed)}. An administrator can see why in "
                    f"Subtitle Translate.")
    _answer_seerr_issue(issue_id, " ".join(said), resolve=bool(done) and not failed)


def _titles(names: list, limit: int = 5) -> str:
    more = f" and {len(names) - limit} more" if len(names) > limit else ""
    return ", ".join(names[:limit]) + more


async def job_worker():
    while True:
        try:
            if await run_next_job():
                continue
        except Exception:
            logger.exception("JOB worker error")
        job_wakeup.clear()
        try:
            await asyncio.wait_for(job_wakeup.wait(), timeout=30)
        except asyncio.TimeoutError:
            pass


def _server(name: str):
    server = SERVERS.get(name)
    if server is None:
        raise HTTPException(404, f"Media server {name!r} is not configured")
    return server


async def _library(name: str, refresh: bool = False):
    server = _server(name)
    cached = _library_cache.get(name)
    if cached and not refresh and time.time() - cached[0] < LIBRARY_TTL_SECONDS:
        return cached[1], cached[2]
    try:
        titles = await in_lookup_pool(server.titles)
        episodes = await in_lookup_pool(server.episodes_by_show)
    except MediaServerError as e:
        raise HTTPException(502, str(e))
    unmapped = [t.server_path for t in titles if t.unmapped]
    unmapped += [e.server_path for eps in episodes.values() for e in eps if e.unmapped]
    if unmapped:
        logger.warning(f"LIBRARY {name}: {len(unmapped)} file(s) are outside {name.upper()}_PATH_MAP, "
                       f"e.g. {unmapped[0]}")
    _library_cache[name] = (time.time(), titles, episodes)
    return titles, episodes


def _subtitle_status(item, lang, targets, known_sidecars) -> str:
    """done / missing / running for a movie or episode with a reachable file;
    unmapped when the server reports a path no path-map rule covers;
    unavailable when there is no file at all.

    The rule decides from data alone: the item, the chosen language, the job
    queue's record, and the sidecar subtitles known for that item. It reads no
    file system and no media server itself; the caller is where the known sidecars
    come from, and only the caller changes when their source does. A job that is
    queued or running answers running ahead of any done. A translate job that
    finished - done, or skipped because the sidecar was already there - answers
    done whatever the known sidecars say, because the media server has not rescanned
    the item the job wrote."""
    path = item.path
    if not path:
        return "unmapped" if item.unmapped else "unavailable"
    if (path, lang) in targets.active:
        return "running"
    if (path, lang) in targets.translated:
        return "done"
    return "done" if any(p in known_sidecars for p in _done_sidecars_for(item, lang)) else "missing"


def _done_sidecars_for(item, lang) -> tuple[str, ...]:
    """The sidecars that can make this item done for this language (done_subtitle_paths): the
    plain `<lang>.srt` next to its video, whoever wrote it, or none when the item has no file to
    put one next to.

    The rule and the listing answer about these same paths, so they cannot disagree:
    a listing that named other paths would answer missing for every item,
    silently."""
    return done_subtitle_paths(item.path, lang) if item.path else ()


@dataclass(frozen=True)
class Marks:
    """The marks one title carries on a page: its badge (GLOSSARY), and the spelling of the
    sidecar a convert job could read (GLOSSARY: Convertible mark).

    They travel together because a page answers both for one title in one call. Nothing carries
    them as two lists the page walks in step, so a card cannot be paired with another title's
    answer - which is what makes a further mark for the same title safe to add beside these.

    `server_path` belongs to the badge: it names the file no path map rule reaches, and only when
    that badge is `unmapped`. Every page takes that path from here instead of from the item, so a
    card needs nothing but its own marks - which is what lets a show card name one unmapped
    episode's path without reading the episode list beside the answers."""
    status: str
    convert_source: str | None
    server_path: str | None


def _marks_for(item, lang, targets) -> Marks:
    """One title's marks, from the sidecar subtitles (GLOSSARY: Listed sidecar) the media server
    listed with that very item.

    This is where both library pages take their evidence: the library page out of the listing the
    library cache holds, and a show page out of the one-show listing it just asked for. It opens
    no file and asks the media server nothing of its own. A path the server named outside the
    path map never reached the item's set of sidecars, so it cannot make the item done.

    The badge rule (_subtitle_status), the convert source and the unmapped path are read off the
    one item, so the spelling named here is the file a convert job queued for that title reads,
    and no answer can land on another title's card."""
    sidecars = item.subtitle_paths
    return Marks(_subtitle_status(item, lang, targets, sidecars),
                 _convert_source_spelling(item, lang, sidecars),
                 item.server_path if item.unmapped else None)


def _convert_source_spelling(item, lang, sidecars) -> str | None:
    """The spelling of this title's convert source (GLOSSARY: Convert job), or None when it has
    none.

    This is what tells a title whose Chinese subtitle is spelled `.zho.srt` from a title with no
    Chinese subtitle at all: both badge missing, because only a `<lang>.srt` answers done, and
    only this says which of them a conversion can help.

    The evidence is the same evidence its badge was answered from - the sidecars the media server
    listed with the item - so the mark costs no media server call of its own and opens no file.
    The source is chosen by the same rule a convert job chooses its own, so the spelling named
    here is the file that job will read.

    None for every target language but zh-TW: a Chinese sidecar says nothing about whether a
    Japanese or Korean subtitle is wanted. None too for a title with no file to convert anything
    beside.
    """
    if lang != DEFAULT_TARGET_LANG or not item.path:
        return None
    return _cached_convert_spelling(item.path, frozenset(sidecars), lang)


@functools.lru_cache(maxsize=65536)
def _cached_convert_spelling(video_path: str, sidecars: frozenset, lang: str) -> str | None:
    """`convert_source`'s spelling, remembered: it reads nothing but these names, and a library
    page asks it about every movie and every episode again on each reload, for listings the
    library cache has not changed."""
    source = convert_source(video_path, sidecars, lang)
    return source.spelling if source else None


def _convertible_rollup(episode_marks, lang) -> int | None:
    """How many of a show's episodes a convert job could help, out of the convertible marks its
    own episodes answered - the show card's own form of the convertible mark, because the library
    page has no entry per episode to carry one each.

    None, not 0, for a language convert does not write: 0 would say none of these episodes has a
    Chinese subtitle, where what is true is that nobody asked."""
    if lang != DEFAULT_TARGET_LANG:
        return None
    return len([marks for marks in episode_marks if marks.convert_source])


def _sidecar_entry(video_path: str | None, path: str, *, awaiting_scan: bool,
                   written: bool = False) -> dict:
    """One listed sidecar (GLOSSARY) - a subtitle file next to the video - as a title's panel lists it.

    It is marked as no embedded track, because there is a file behind it: the panel has to say which
    of its rows this service could overwrite and which live inside the video.

    filename is what the row shows and path is the full backend path behind it, for the row that needs
    to show where a mount or a path map went wrong. naming is None where there is no naming to show: a
    file that is not a naming of this video at all - an `.ass` beside it, a subtitle in a `Subs/`
    folder - a `<video>.srt`, which is named after the video and names no language, and an item whose
    video path no path map reaches, which has no video name to read a naming off. Such an entry is
    still listed, by its filename alone.

    naming_status, langs and marker are that file's subtitle reading (GLOSSARY): `sidecar_reading`
    in `subtitle_files` answers them out of the name alone, and they carry what the name puts beside
    its language. `ai` is not among them any more: a name says nothing about who wrote a file (ADR
    0007), so it comes in as `written` - this service's own record that it wrote this path - and the
    row now claims the thing itself rather than a name shaped like it. The three status words are the
    Benchmark tab's own, so a `.zho.srt` says the same thing in both tabs, and this field is named
    `naming_status` and not `status` because `status` names the badge (GLOSSARY: Badge) in the same
    answer.

    A naming that resolves to nothing is reported, never dropped: a title whose only Chinese file is
    spelled `.zho.srt` badges missing whatever that reading says about it. The reading is display-only:
    a job reads the alias lookup in `subtitle_files`, so what a row says here moves no badge, no
    convertible mark and no benchmark pair.

    awaiting_scan marks the entry as an awaiting scan mark (GLOSSARY): a file this service wrote that
    the media server has not listed yet (#83). It is the only difference from an ordinary entry: the
    file, its naming and its language are read the same way, because it is the same file.
    """
    reading = sidecar_reading(video_path, path)
    return {"embedded": False, "filename": os.path.basename(path), "path": path,
            "naming": reading.naming, "naming_status": reading.status,
            "langs": list(reading.langs), "marker": reading.marker, "ai": written,
            "awaiting_scan": awaiting_scan}


def _embedded_track_entry(track) -> dict:
    """One embedded track (GLOSSARY) - a subtitle track inside the video - as a title's panel lists it.

    It carries no path and is marked as embedded, because there is no file behind it: the panel has to
    say which of its rows this service could overwrite and which live inside the video, or an operator
    reads a track as a sidecar the next job would replace.

    label is the only name a track has. Jellyfin names it by the index it probed the stream at and by
    its codec and nothing else, so those are what the row shows. A server that never probed the item
    reports no index, and the row says `Stream #?` rather than inventing one: two such tracks have to
    read as two rows.

    naming is the language tag Jellyfin reported for the stream, read through the same alias table and
    the same three words a sidecar's naming is read through, so an embedded `chi` says exactly what a
    `.zho.srt` says: Chinese, and not which script. A tag no alias knows - a tag that is absent
    included - is reported as unrecognised and never guessed at.

    image is Jellyfin's own mark of a track that is a picture rather than text: such a track is a
    subtitle this service cannot read yet, and an operator looking for the titles whose only English
    subtitle needs OCR has to see it listed rather than missing.

    title is the stream's own free text ("Traditional", "SDH"), shown as what it is and read as no
    language: a track titled "Traditional" with no tag is unrecognised, exactly as it was before this
    row existed.

    It carries no naming marker and no AI mark (GLOSSARY): its naming is a tag the media server
    reported, not a name this service could have written, and no name here carries `(AI)`. It carries
    no awaiting scan mark either: that mark names a file a finished job of this service wrote, and no
    job writes a track inside a video.
    """
    label = f"Stream #{track.index}" if track.index is not None else "Stream #?"
    if track.codec:
        label += f" ({track.codec})"
    return {"embedded": True, "label": label, "path": None,
            "naming": track.language, "naming_status": naming_status(track.language),
            "langs": list(sidecar_langs(track.language)), "image": track.image_based,
            "title": track.title, "awaiting_scan": False}


def _awaiting_scan_sidecar(item, lang, targets) -> str | None:
    """The `<lang>.srt` a finished job wrote for this item (#83), or None when the panel has no
    such file to name.

    The evidence is the job queue's record - the same `translated` set a badge answers `done` from
    (jobs.badge_targets) - so a badge and a panel cannot disagree about a title whose file the
    media server has not rescanned. Clearing finished jobs (DELETE /jobs/finished) drops that
    evidence, and with it this entry: the queue says nothing about a file no job wrote.

    Only the ops that produced the sidecar answer, and only as this rule already reads them: a
    translate job and a convert job both wrote this file, a finished sync job changed a subtitle
    that was already there, and a failed job saved nothing.

    Named from the item and the language, so the entry names the file a job for this title and
    this language writes - `<video>.<lang>.srt`, whichever op wrote it (ADR 0007) - and no other
    language's file appears for a page that asked for a language no job ran for.

    None once the media server lists either file itself: the title is done, the panel's listed
    sidecars already name what makes it so, and a mark on top of that would say the server has
    not seen a file it has.
    """
    done = _done_sidecars_for(item, lang)
    if not done or any(path in item.subtitle_paths for path in done):
        return None
    if (item.path, lang) not in targets.translated:
        return None
    # One name for every op that writes this language's sidecar, so there is nothing left to
    # choose between: `targets.ai_written` used to pick the translate job's own file here.
    return done[0]


def _subtitle_entries(item, lang, targets, *, carry_awaiting_scan_mark: bool,
                      written: dict | None = None) -> list:
    """The subtitle entries (GLOSSARY) this item has, in the order a panel lists them: its listed
    sidecars by path, then its embedded tracks (GLOSSARY) in the order the server listed them.

    The same entries for both kinds of title: a movie's panel reads them off its library card, an
    episode's off its row in its show's panel. Each one names the file or the track, its backend path
    where it has one, the naming this service reads its language off, and what that naming says about
    the language. Each sidecar entry carries that file's subtitle reading (GLOSSARY), read from its own
    name: a library filled by Bazarr, and one holding this service's own translations, reads as
    languages rather than as a wall of unrecognised rows.

    Display only. The badge and the convertible mark are answered the way they were, and a job reads
    the alias lookup in `subtitle_files`, so what a row says here changes nothing a job or a benchmark
    run does. The entries come from the item the page is already answering - the same listing the badges
    and the convertible mark were answered from - so a panel asks the media server nothing of its own
    and opens no file in the media folder.

    They list more than a badge counts: a badge counts the one `<lang>.srt` this service writes, and a
    subtitle inside the video is no file at all.

    An item whose video path no path map reaches still lists what the server reported beside it, named
    by filename alone, and lists its tracks: a track needs no path map rule, and the operator who most
    needs these words is the one whose file this service cannot open.

    The server reports a title's streams in whatever order it scanned them and keeps the sidecars in a
    set, whose order is a hash value that changes between processes. The sidecars are listed by path, so
    a panel reads the same way on every request; the tracks keep the server's order, which is the only
    order a track has.

    Beside the listed sidecars sits the sidecar a finished job wrote, when the media server has not
    listed it yet, carrying an awaiting scan mark (GLOSSARY, #83). It joins the same list rather than a
    second one, so a panel holds each file once however the page came to know it.
    carry_awaiting_scan_mark says which panels may carry one: a movie's does, and no episode row
    carries one yet, because the ticket that put the mark here scoped it to a movie's panel and the
    ticket that lists an episode's own entries is a separate one (#83, #84).
    """
    paths, awaiting = _entry_paths(item, lang, targets, carry_awaiting_scan_mark)
    # One lookup for the whole panel rather than one per row: which of these files this service
    # wrote is the one thing a name can no longer answer (ADR 0007). A page listing many titles
    # passes in the answer it already asked for once, for all of them.
    if written is None:
        written = translations.of(DB_FILE, paths)
    return ([_sidecar_entry(item.path, path, awaiting_scan=path == awaiting, written=path in written)
             for path in sorted(paths)]
            + [_embedded_track_entry(track) for track in item.embedded_tracks])


def _entry_paths(item, lang, targets, carry_awaiting_scan_mark: bool) -> tuple[set, str | None]:
    """The sidecar paths `_subtitle_entries` lists for this item, and the one of them that carries
    the awaiting scan mark (None when none does)."""
    awaiting = _awaiting_scan_sidecar(item, lang, targets) if carry_awaiting_scan_mark else None
    paths = set(item.subtitle_paths)
    if awaiting:
        paths.add(awaiting)
    return paths, awaiting


def _show_rollup(episode_marks) -> dict:
    """A show card's own fields, rolled up from the marks its own episodes carry: the
    done / available count, then the badge.

    A running episode wins. A show with no available episode — no episode with a
    file a job could use — is unmapped, naming one such episode's server path, or
    unavailable. Otherwise the count decides: done when every available episode is
    translated, partial when some are, missing when none are. An episode with no
    file, and an episode with a file outside the path map, is not available.

    These marks are the whole evidence: a `unmapped` show names the path its own unmapped
    episode already named, so no episode list travels beside the answers to be read out of
    step with them."""
    statuses = [marks.status for marks in episode_marks]
    available = [status for status in statuses if status not in ("unavailable", "unmapped")]
    done = statuses.count("done")
    rollup = {"done": done, "total": len(available)}
    if "running" in statuses:
        rollup["status"] = "running"
    elif not available and "unmapped" in statuses:
        rollup["status"] = "unmapped"
        rollup["server_path"] = next(marks.server_path for marks in episode_marks
                                     if marks.status == "unmapped")
    elif not available:
        rollup["status"] = "unavailable"
    elif done == len(available):
        rollup["status"] = "done"
    else:
        rollup["status"] = "partial" if done else "missing"
    return rollup


@app.get("/config")
def config_endpoint():
    return {
        "servers": [{"name": s.name, "label": s.label} for s in SERVERS.values()],
        "languages": [{"code": code, "name": name} for code, name in LANGUAGES.items()],
        "default_lang": DEFAULT_TARGET_LANG,
        "default_model": TRANSLATE_GEMMA_MODEL,
    }


class SettingsRequest(BaseModel):
    """Only the settings a request names are changed."""
    # How many requests go to the local model at once, across every job and benchmark.
    local_parallel_requests: int | None = Field(default=None, ge=1, le=MAX_PARALLEL_REQUESTS)
    language_checker: Literal["local", "jev"] | None = None
    language_check_model: str | None = Field(default=None, min_length=1)
    # Empty forgets the saved key.
    typesafe_api_key: str | None = Field(default=None, max_length=500, pattern=r"^[!-~]*$")


def _settings() -> dict:
    """The TypeSafe key itself is never answered, only whether there is one."""
    return {"local_parallel_requests": translate_gemma_client.parallel.limit,
            "max_local_parallel_requests": MAX_PARALLEL_REQUESTS,
            "language_checker": language_checker(),
            "language_check_model": language_check_model(),
            "typesafe_api_key_set": bool(typesafe_api_key())}


@app.get("/settings")
def settings_endpoint():
    return _settings()


@app.put("/settings")
async def update_settings(req: SettingsRequest):
    """Takes effect at once, for requests already queued too: lowering it lets no new
    request start until enough of those in flight have finished."""
    if req.language_check_model and uses_translategemma_prompt(req.language_check_model):
        raise HTTPException(400, "TranslateGemma only translates; pick a chat model to check languages")
    new_key = req.typesafe_api_key
    if req.language_checker == "jev" and not (TYPESAFE_API_KEY if new_key == "" else
                                              new_key or typesafe_api_key()):
        raise HTTPException(400, "Jev needs a TypeSafe API key")
    if new_key is not None:
        _save_setting(TYPESAFE_API_KEY_KEY, new_key)
    if req.language_checker:
        _save_setting(CHECKER_KEY, req.language_checker)
    if req.language_check_model:
        _save_setting(CHECK_MODEL_KEY, req.language_check_model)
    if req.local_parallel_requests is not None:
        save_parallel_requests(req.local_parallel_requests)
        await translate_gemma_client.parallel.set_limit(req.local_parallel_requests)
        logger.info(f"SETTINGS: local model gets at most {req.local_parallel_requests} requests at once")
    return _settings()


@app.get("/models")
async def models_endpoint():
    gemini = {"backend": "gemini", "id": GEMINI_MODEL, "name": f"Gemini ({GEMINI_MODEL})"} if client else None
    try:
        local = await run_in(MODELS_POOL, list_models)
        error = None
    except (requests.RequestException, ValueError) as e:
        response = getattr(e, "response", None)
        detail = f"HTTP {response.status_code}" if response is not None else type(e).__name__
        local, error = [], f"llama-swap did not answer at {llama_swap_models_url()} ({detail})"
    return {"local": [{"backend": "llama-swap", **m} for m in local], "local_error": error, "gemini": gemini}


@app.get("/benchmark/candidates")
async def benchmark_candidates_endpoint(server: str, source_lang: LangCode, target_lang: LangCode):
    """The titles that hold a listed sidecar in both languages: what the Benchmark tab
    offers as material, with the naming matched on each side.

    It reads the media server's listings only and opens no file, so the tab cannot
    wait on a stalled media folder. Both languages are named by the caller: unlike a
    translate job, a benchmark has no source language of its own to fall back on."""
    if source_lang.lower() == target_lang.lower():
        raise HTTPException(400, "Source and target languages must be different")
    titles, episodes_by_show = await _library(server)   # _library answers 404 for an unknown server
    return {"server": server, "source_lang": source_lang, "target_lang": target_lang,
            "candidates": benchmark.candidates(titles, episodes_by_show, source_lang, target_lang)}


class CaseRequest(BaseModel):
    """What the operator registered: the candidate, by the server and id the candidate
    list named it with, and the two languages of the pair.

    No file path: registration re-discovers the pair from these four fields, so a
    caller cannot point it at a file of their choosing."""
    server: str
    kind: Literal["movie", "show", "episode"]
    id: str = Field(min_length=1)
    source_lang: LangCode
    target_lang: LangCode


@app.post("/benchmark/cases")
async def register_benchmark_cases(req: CaseRequest):
    """Register this candidate - or, for a show, every episode of it that holds a
    pair - as a benchmark test case.

    This is the explicit operator action that reads subtitle files: both are opened
    in the media pool, the reference is copied and hashed into the case, and
    coverage is measured so a reference from a different release is refused here
    rather than after it has wasted a run.

    One answer, three lists, as POST /jobs answers: a show is many candidates, so a
    pair the service would not take is reported next to the cases it did take
    rather than turned into an error that hides them."""
    if req.source_lang.lower() == req.target_lang.lower():
        raise HTTPException(400, "Source and target languages must be different")
    titles, episodes_by_show = await _library(req.server)   # _library answers 404 for an unknown server
    chosen = list(benchmark.selected(titles, episodes_by_show, req.source_lang, req.target_lang,
                                     kind=req.kind, item_id=req.id))
    if not chosen:
        raise HTTPException(404, f"{req.kind} {req.id!r} is not in the {req.server} library")
    created, refused, skipped = [], [], []
    for item, title, candidate in chosen:
        if candidate is None:
            # An unaired episode has no file and no pair either, and saying "no pair"
            # about it would send the operator looking for a subtitle that could
            # never help: the two are reported apart.
            reason = "no file" if not item.path else "no pair"
            skipped.append({"id": item.id, "title": title, "reason": reason})
            continue
        source_naming, target_naming = candidate["source"]["naming"], candidate["target"]["naming"]
        try:
            # Paragraphs, not filled chunks: coverage asks what share of the source the
            # reference has anything to say about, and measured over chunks it reads ~1.0
            # whatever the reference is (ADR 0002).
            read = await in_media_pool(benchmark.read_pair, item.path, source_naming, target_naming,
                                       get_smart_chunks)
        except (OSError, ValueError, pysubs2.exceptions.Pysubs2Error) as e:
            # The server listed a sidecar that is missing, empty, or corrupt on disk:
            # discovery opens no file, so it is found out here. One such episode must
            # not fail the rest of a show's registration.
            logger.warning(f"BENCHMARK {title}: {e}")
            skipped.append({"id": item.id, "title": title, "reason": "unreadable"})
            continue
        if read["coverage"] < benchmark.MIN_COVERAGE:
            refused.append({"id": item.id, "title": title, "reason": "coverage",
                            "coverage": read["coverage"]})
            continue
        created.append(benchmark.add_case(
            DB_FILE, server=req.server, item_id=item.id, title=title, video_path=item.path,
            source_lang=req.source_lang, target_lang=req.target_lang,
            source_naming=source_naming, target_naming=target_naming,
            reference_text=read["text"], reference_hash=read["hash"], coverage=read["coverage"]))
    return {"server": req.server, "source_lang": req.source_lang, "target_lang": req.target_lang,
            "threshold": benchmark.MIN_COVERAGE,
            "created": created, "refused": refused, "skipped": skipped}


@app.post("/benchmark/cases/check")
async def check_benchmark_references():
    """Read every case's reference file again and record whether it still matches the
    snapshot the case holds.

    An action, not a page: it opens files, so it goes through the media pool and the
    operator asks for it. The case list then reports the answer without opening
    anything, which is what keeps a stalled media folder from holding that page."""
    for case in benchmark.cases(DB_FILE):
        found = await in_media_pool(benchmark.disk_hash, case["video_path"], case["target_naming"])
        benchmark.record_check(DB_FILE, case["id"], found)
    return {"cases": benchmark.cases(DB_FILE)}


@app.get("/benchmark/cases")
def list_benchmark_cases():
    """The registered test cases, from stored data alone.

    No subtitle file is opened here: this answers a page, and a stalled media folder
    must not be able to hold one."""
    return {"cases": benchmark.cases(DB_FILE)}


@app.delete("/benchmark/cases/{case_id}")
def remove_benchmark_case(case_id: int):
    """Forget this test case and the snapshot it holds."""
    if not benchmark.remove(DB_FILE, case_id):
        raise HTTPException(404, f"No benchmark case {case_id}")
    return {"removed": case_id}


class RunModel(BaseModel):
    """One model a run sends to, as the Model picker names it: the backend that
    serves it and that backend's model id."""
    backend: Literal["llama-swap", "gemini"]
    model: str = Field(min_length=1)


class RunRequest(BaseModel):
    """What the operator asked to run: which registered cases, with which models, at
    what sample size."""
    cases: list[int] = Field(min_length=1)
    models: list[RunModel] = Field(min_length=1)
    size: int = Field(default=benchmark.DEFAULT_SAMPLE_SIZE, ge=1, le=500)


@app.post("/benchmark/runs")
async def start_benchmark_run(req: RunRequest):
    """Start a run: one job per case and model, queued behind whatever else the queue
    holds.

    The run itself is only a record - the prompt and temperature it was made with,
    and the sample size every one of its jobs reads. The work happens in the job
    queue, which is where restart recovery, progress and the jobs panel already are,
    and why a benchmark run delays translate jobs (ADR 0001: one at a time)."""
    chosen = []
    for case_id in req.cases:
        case = benchmark.case(DB_FILE, case_id)
        if case is None:
            raise HTTPException(404, f"No benchmark case {case_id}")
        chosen.append(case)
    if any(model.backend == "gemini" for model in req.models) and client is None:
        raise HTTPException(400, "Gemini is not configured (GEMINI_API_KEY is empty)")
    run_id = benchmark.start_run(DB_FILE, sample_size=req.size, prompt=benchmark.PROMPT,
                                 temperature=TEMPERATURE)
    queued = 0
    for case in chosen:
        for model in req.models:
            _, is_new = jobs.add(DB_FILE, op="benchmark", video_path=case["video_path"],
                                 target_lang=case["target_lang"], title=case["title"],
                                 server=case["server"], item_id=case["item_id"],
                                 backend=model.backend, model=model.model,
                                 params={"run": run_id, "case": case["id"], "size": req.size})
            queued += is_new
    job_wakeup.set()
    return {"run": run_id, "queued": queued, "size": req.size}


@app.get("/benchmark/runs")
def list_benchmark_runs():
    """Every run, newest first: when it was made, the sample size, the prompt and
    temperature it used, and how many paragraphs it holds."""
    return {"runs": benchmark.runs(DB_FILE)}


@app.get("/benchmark/runs/{run_id}")
def benchmark_run(run_id: int):
    """One run: what it says about each model, and every paragraph it holds.

    `models` carries each model's headline chrF - corpus-level, pooling every
    paragraph of every case in the run - with that model's per-case figures beside
    it, because the headline hides which case a model struggled with. Both are
    worked out from the stored paragraphs on every read, so presenting them
    differently never needs a new run.

    `results` carries source, reference and the model's output side by side, so the
    operator can judge quality where a figure cannot."""
    record = benchmark.run(DB_FILE, run_id)
    if record is None:
        raise HTTPException(404, f"No benchmark run {run_id}")
    return record


@app.delete("/benchmark/runs/{run_id}")
def remove_benchmark_run(run_id: int):
    """Forget this benchmark run and every paragraph it stored."""
    if not benchmark.remove_run(DB_FILE, run_id):
        raise HTTPException(404, f"No benchmark run {run_id}")
    return {"removed": run_id}


@app.get("/library/{server_name}")
async def library_endpoint(server_name: str, lang: LangCode = DEFAULT_TARGET_LANG, refresh: bool = False):
    titles, episodes_by_show = await _library(server_name, refresh)   # _library answers 404 for an unknown server
    targets = jobs.badge_targets(DB_FILE)   # per request, after the cache, so a job that finished since still answers
    # Which listed files this service wrote, asked once for every movie on the page. Asked per
    # movie it was one database connection per card, on the event loop, on every reload.
    written = translations.of(DB_FILE, {path for title in titles if title.kind == "movie"
                                        for path in _entry_paths(title, lang, targets, True)[0]})
    result = []
    for title in titles:
        entry = {"id": title.id, "kind": title.kind, "name": title.name, "year": title.year,
                 "poster": f"/poster/{server_name}/{title.id}"}
        if title.kind == "movie":
            marks = _marks_for(title, lang, targets)
            entry["status"] = marks.status
            entry["convert_source"] = marks.convert_source
            # A movie's panel carries the awaiting scan mark (#83). A show card lists no entries of
            # its own - its panel lists its episodes, and each episode row answers its badge from the
            # same job queue record the mark reads.
            entry["subtitles"] = _subtitle_entries(title, lang, targets, carry_awaiting_scan_mark=True,
                                                   written=written)
            if marks.status == "unmapped":
                entry["server_path"] = marks.server_path
        else:
            # A show's card answers from its own episodes and nothing else: each episode's marks
            # come from that episode, and the rollup reads only those marks, so it can neither
            # read another show's episode nor count one answer against another's.
            episodes = episodes_by_show.get(title.id, [])
            episode_marks = [_marks_for(e, lang, targets) for e in episodes]
            entry.update(_show_rollup(episode_marks))
            entry["convertible"] = _convertible_rollup(episode_marks, lang)
        result.append(entry)
    # Already plain JSON types, so it goes out as it is: FastAPI's own encoder walks every value of
    # a large library one by one, and that walk was half the time this page took.
    return JSONResponse({"server": server_name, "lang": lang, "titles": result})


@app.get("/library/{server_name}/shows/{show_id}")
async def show_endpoint(server_name: str, show_id: str, lang: LangCode = DEFAULT_TARGET_LANG):
    server = _server(server_name)
    try:
        episodes = await in_lookup_pool(server.episodes, show_id)
    except MediaServerError as e:
        raise HTTPException(502, str(e))
    targets = jobs.badge_targets(DB_FILE)   # per request, so a job that finished since still answers
    seasons: dict[int, list] = {}
    for e in episodes:
        marks = _marks_for(e, lang, targets)   # this episode's own marks, from this episode's listing
        seasons.setdefault(e.season, []).append({
            "id": e.id, "number": e.number, "name": e.name,
            "status": marks.status, "convert_source": marks.convert_source,
            # An episode row lists its own entries (#84) and carries no awaiting scan mark yet.
            "subtitles": _subtitle_entries(e, lang, targets, carry_awaiting_scan_mark=False),
            **({"server_path": marks.server_path} if marks.status == "unmapped" else {}),
        })
    return {"seasons": [{"season": n, "episodes": eps} for n, eps in sorted(seasons.items())]}


@app.get("/poster/{server_name}/{item_id}")
async def poster_endpoint(server_name: str, item_id: str):
    server = _server(server_name)
    try:
        content, content_type = await run_in(POSTER_POOL, server.poster, item_id)
    except MediaServerError:
        raise HTTPException(404, "No poster")
    return Response(content, media_type=content_type, headers={"Cache-Control": "max-age=86400"})


class JobItem(BaseModel):
    kind: Literal["movie", "show", "episode"]
    id: str
    show_id: str | None = None

    @model_validator(mode="after")
    def episodes_name_their_show(self):
        if self.kind == "episode" and not self.show_id:
            raise ValueError("an episode needs its show_id")
        return self


class JobRequest(BaseModel):
    server: str
    op: Literal["translate", "sync", "convert", "clean"] = "translate"
    lang: LangCode = DEFAULT_TARGET_LANG
    backend: Literal["llama-swap", "gemini"] = "llama-swap"
    model: str = Field(default=TRANSLATE_GEMMA_MODEL, min_length=1)
    overwrite: bool = False
    priority: Literal["auto", "srt", "audio"] = "auto"
    items: list[JobItem] = Field(min_length=1)

    @model_validator(mode="after")
    def offered_language(self):
        if self.lang not in LANGUAGES:
            raise ValueError(f"lang must be one of {', '.join(LANGUAGES)}")
        return self


@app.post("/jobs")
async def create_jobs(req: JobRequest):
    """Queue one job per selected movie or episode (a show expands to every
    episode that has a file)."""
    if req.op == "translate" and req.lang == SOURCE_LANG:
        raise HTTPException(400, "English is the source language; pick another target language")
    if req.op == "convert" and req.lang != DEFAULT_TARGET_LANG:
        raise HTTPException(400, f"Convert only writes {DEFAULT_TARGET_LANG}; pick it as the target language")
    if req.op == "clean" and req.lang != DEFAULT_TARGET_LANG:
        raise HTTPException(400, f"Clean up only keeps {DEFAULT_TARGET_LANG}; pick it as the target language")
    if req.op in ("translate", "clean") and req.backend == "gemini" and client is None:
        raise HTTPException(400, "Gemini is not configured (GEMINI_API_KEY is empty)")
    server = _server(req.server)
    titles, episodes_by_show = await _library(req.server)
    by_id = {t.id: t for t in titles}
    targets, unavailable, unmapped = [], [], []   # targets: (item_id, title, item)
    for item in req.items:
        if item.kind == "movie":
            title = by_id.get(item.id)
            name = title.name if title else item.id
            targets.append((item.id, name, title))
        else:
            show_id = item.id if item.kind == "show" else item.show_id
            show = by_id.get(show_id)
            try:
                episodes = episodes_by_show.get(show_id) or await in_lookup_pool(server.episodes, show_id)
            except MediaServerError as e:
                raise HTTPException(502, str(e))
            for e in episodes:
                if item.kind == "episode" and e.id != item.id:
                    continue
                label = f"{show.name if show else show_id} S{e.season:02d}E{e.number:02d}"
                targets.append((e.id, label, e))
    params = {"sync": {"priority": req.priority}}.get(req.op, {})
    created = existing = 0
    for item_id, name, target in targets:
        path = target.path if target else None
        if not path:
            (unmapped if target and target.unmapped else unavailable).append(name)
            continue
        # A clean job carries the model it would translate a title with that has no Traditional
        # subtitle, and so waits out Gemini's daily limit behind that translation.
        translating = req.op in ("translate", "clean")
        # Only the ops that write the sidecar a badge answers for have anything to overwrite,
        # and only they are asked whether they may: a sync job rewrites a subtitle in place and
        # a benchmark run writes no file at all.
        writes_the_sidecar = req.op in ("translate", "convert")
        _, is_new = jobs.add(DB_FILE, op=req.op, video_path=path, target_lang=req.lang, title=name,
                             server=req.server, item_id=item_id,
                             backend=req.backend if translating else None,
                             model=req.model if translating else None,
                             overwrite=req.overwrite and writes_the_sidecar, params=params,
                             origin=jobs.ORIGIN_LIBRARY)
        created += is_new
        existing += not is_new
    job_wakeup.set()
    return {"created": created, "already_queued": existing, "unavailable": unavailable, "unmapped": unmapped}


@app.post("/webhooks/seerr")
async def seerr_webhook(request: Request):
    """Translate what a Seerr user asked for (ADR 0011).

    A new Subtitle issue queues its movie, episode, season or show; so does a request that became
    available, when SEERR_TRANSLATE_AVAILABLE is on. Every other notification is ignored,
    including the ones this service's own replies cause."""
    if not SEERR_WEBHOOK_SECRET:
        raise HTTPException(503, "The Seerr webhook is off: SEERR_WEBHOOK_SECRET is empty")
    if not hmac.compare_digest(request.headers.get("Authorization", "").encode(),
                               SEERR_WEBHOOK_SECRET.encode()):
        raise HTTPException(401, "Wrong Authorization header")
    try:
        event = seerr.parse_event(await request.json())
    except ValueError as e:      # a body that is not JSON is a ValueError too
        raise HTTPException(400, f"Not a Seerr notification: {e}")
    if event.type == seerr.TEST_NOTIFICATION:
        return {"status": "ok"}
    asked = event.type == seerr.ISSUE_CREATED and event.issue_type == seerr.SUBTITLE_ISSUE
    if not asked and not (event.type == seerr.MEDIA_AVAILABLE and SEERR_TRANSLATE_AVAILABLE):
        return {"status": "ignored"}

    # Read afresh: the title may have reached Jellyfin a minute ago, after the cache was filled.
    server_name = next(iter(SERVERS), "jellyfin")
    titles, episodes_by_show = await _library(server_name, refresh=True)
    targets = []                                             # (title shown, movie or episode)
    for title in seerr.matching_titles(event, titles):
        if title.kind == "movie":
            targets.append((title.name, title))
        else:
            targets += [(f"{title.name} S{e.season:02d}E{e.number:02d}", e)
                        for e in episodes_by_show.get(title.id, [])
                        if (not event.seasons or e.season in event.seasons)
                        and event.episode in (None, e.number)]
    targets = [(name, target) for name, target in targets if target.path]
    if not targets:
        logger.warning(f"SEERR: nothing to translate for {event.subject!r} "
                       f"({event.kind}, Jellyfin id {event.jellyfin_id}, {event.provider_ids})")
        if asked and event.issue_id is not None:
            await in_lookup_pool(_answer_seerr_issue, event.issue_id,
                                 "Could not find a video file for this, so nothing was translated.")
        return {"status": "nothing_to_translate"}

    translator = default_translator()
    params = {"gemini_fallback": translator.gemini_fallback}
    if asked and event.issue_id is not None:
        params["seerr_issue"] = event.issue_id
    created = 0
    for name, target in targets:
        _, is_new = jobs.add(DB_FILE, op="translate", video_path=target.path,
                             target_lang=DEFAULT_TARGET_LANG, title=name, server=server_name,
                             item_id=target.id, backend=translator.backend, model=translator.model,
                             params=params, origin=jobs.ORIGIN_SEERR)
        created += is_new
    job_wakeup.set()
    logger.info(f"SEERR: queued {created} job(s) for {event.subject!r}")
    return {"status": "queued", "created": created, "already_queued": len(targets) - created}


@app.get("/jobs")
def list_jobs(limit: int = 100):
    return {"jobs": jobs.recent(DB_FILE, limit)}


@app.delete("/jobs/finished")
def clear_finished_jobs():
    jobs.clear_finished(DB_FILE)
    return {"status": "cleared"}


# The ops a rerun can repeat. A benchmark job is left out on purpose: its figures belong to the
# **benchmark run** that owns it, and repeating one job of a finished run would write new figures
# into a run whose results have already been read. A benchmark run is started again as a run.
_RERUNNABLE_OPS = ("translate", "sync", "convert", "clean")
# The ops whose rerun must overwrite: they write the sidecar their own skip check looks for, so a
# rerun that did not ask to overwrite would find the file the first run wrote and skip (ADR 0008).
_SIDECAR_WRITING_OPS = ("translate", "convert")


@app.delete("/jobs/{job_id}")
def stop_job(job_id: int, background_tasks: BackgroundTasks):
    """Take a queued job out of the queue, or ask a running one to stop (ADR 0008).

    Two different things behind one button, because to the operator they are one wish. A queued
    job has done nothing, so its row goes; a running job is asked, not killed - it stops between
    chunks and saves nothing, so there is never half a subtitle on the media folder. A job that
    has already finished is a record of what happened and is cleared with the rest.
    """
    job = jobs.get(DB_FILE, job_id)
    if job is None:
        raise HTTPException(404, "No such job")
    if job["status"] == "queued":
        jobs.remove(DB_FILE, job_id)
        if job["params"].get("seerr_issue") is not None:     # it may have been the last one waiting
            background_tasks.add_task(report_to_seerr, job["params"]["seerr_issue"])
        return {"status": "removed"}
    if job["status"] == "running":
        if job["op"] != "translate":
            # A sync job is a subprocess and a convert job writes its file in one step: neither
            # has a point partway through where stopping leaves anything true to say. Only the
            # translate runner reads the flag, so only it is offered the choice.
            raise HTTPException(409, f"A running {job['op']} job cannot be stopped; "
                                     f"it finishes or fails on its own")
        jobs.request_cancel(DB_FILE, job_id)
        return {"status": "stopping"}
    raise HTTPException(409, f"This job is {job['status']}; there is nothing to stop")


@app.post("/jobs/{job_id}/rerun")
def rerun_job(job_id: int):
    """Queue the same work again: same title, language, model and options (ADR 0008).

    A rerun overwrites. A translate or convert job writes the sidecar its own skip check looks
    for, so a rerun of a job that wrote one would find that file and skip - which is never what
    the operator pressing it means, since what they are asking for is another go at the file
    they have. `rerun_of` goes in the params, so the new row says which job it repeats and two
    presses of the same button queue one job rather than two.
    """
    job = jobs.get(DB_FILE, job_id)
    if job is None:
        raise HTTPException(404, "No such job")
    if job["status"] in jobs.ACTIVE:
        raise HTTPException(409, f"This job is {job['status']}; it has not finished yet")
    if job["op"] not in _RERUNNABLE_OPS:
        raise HTTPException(409, f"A {job['op']} job is not rerun on its own")
    params = dict(job["params"], rerun_of=job_id)
    new, created = jobs.add(DB_FILE, op=job["op"], video_path=job["video_path"],
                            target_lang=job["target_lang"], title=job["title"],
                            server=job["server"], item_id=job["item_id"], backend=job["backend"],
                            model=job["model"], overwrite=job["op"] in _SIDECAR_WRITING_OPS,
                            params=params, origin=job["origin"])
    job_wakeup.set()
    return {"job": new, "created": created}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
