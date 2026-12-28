import asyncio
import os
import pathlib
import shutil
import subprocess
import re
import threading

import httpx
import pytest


# The app reads these at import time. Clear them so the suite runs against
# the code defaults, never against a developer's shell or .env (and never
# calls the real Gemini API).
for _name in ("GEMINI_API_KEY", "GEMINI_MODEL", "TRANSLATOR_BACKEND",
              "PARAGRAPH_GAP_MS", "PARAGRAPH_MAX_CHARS", "PARAGRAPH_TARGET_CHARS", "CONTEXT_LINES",
              "LOCAL_TIMEOUT_SECONDS", "LOCAL_PARALLEL_REQUESTS",
              "TRANSLATE_GEMMA_URL", "TRANSLATE_GEMMA_MODEL", "TRANSLATE_GEMMA_API_KEY",
              "OPENSUBTITLES_API_KEY", "OPENSUBTITLES_USERNAME", "OPENSUBTITLES_PASSWORD",
              "CHUNK_ATTEMPTS", "REVIEW_MODEL", "REVIEW_FAILED_CHUNKS",
              "CHUNK_STORE_DIR", "CHUNK_STORE_KEEP", "REVIEW_EXAMPLE_LINES",
              "OPENCC_SIMPLIFIED_MODE", "SEERR_WEBHOOK_SECRET", "SEERR_URL", "SEERR_API_KEY",
              "SEERR_TRANSLATE_AVAILABLE"):
    os.environ.pop(_name, None)

import main  # noqa: E402
import requests  # noqa: E402
import subtitle_fetch  # noqa: E402
import translate_gemma  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from media_servers import JELLYFIN_IMAGE_SUBTITLE_CODECS, Jellyfin, PathMap  # noqa: E402
from subtitle_files import LANGUAGES  # noqa: E402

SAMPLE_SRT = """1
00:00:01,000 --> 00:00:02,000
Hello

2
00:00:03,000 --> 00:00:04,000
Goodbye
"""

_LINE_RE = re.compile(r"^\s*\[(\d+)\] (.*)$", re.MULTILINE)


class FakeResponse:
    def __init__(self, status_code, content=""):
        self.status_code = status_code
        self.text = content
        self._content = content

    def json(self):
        return {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "model": "test",
            "choices": [{
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": self._content},
                "text": self._content,          # /v1/completions answers here
            }],
        }


def chunk_lines(request_json):
    """The `[ID] text` lines a llama-swap request asks to translate, without
    the context lines sent before them."""
    if "prompt" in request_json:               # TranslateGemma's hand-built prompt
        text = request_json["prompt"].split(":\n\n\n", 1)[1].split("<end_of_turn>", 1)[0]
        return text.split("\n\n")[-1]
    return request_json["messages"][1]["content"].split("INPUT:", 1)[1]


# The language codes the app knows, each matched whole: neither inside a word
# ("when", "enough") nor inside a longer code ("zh" inside "zh-TW").
_LANG_CODE_RE = re.compile(r"(?<![\w-])(" + "|".join(
    re.escape(code) for code in LANGUAGES) + r")(?![\w-])")


def request_text(request_json) -> str:
    """Everything a llama-swap request asks the model to read: TranslateGemma's
    hand-built prompt up to the first sequence the request says to stop at (a
    real model writes nothing from there on), or every message of a chat request."""
    if "prompt" in request_json:               # TranslateGemma's hand-built prompt
        text = request_json["prompt"]
        for stop in request_json.get("stop", []):
            text = text.split(stop, 1)[0]
        return text
    return "\n".join(message["content"] for message in request_json["messages"])


def target_lang_of(request_json) -> str:
    """The language code a llama-swap request asks its reply to be written in:
    the last code named in the request's opening block - the text before its
    first blank line, where a prompt says what it translates into - or, when
    that block names no code, the last code named anywhere in the request.

    Read from the codes the request carries rather than by matching the
    production prompt's phrasing, so a prompt worded differently (a benchmark's
    own single prompt, or one that names a source language other than English)
    is still answered in the language it asks for. All it asks of a prompt is
    that its opening block name the target language last, as "<source> to
    <target>" and "<source> into <target>" both do. Dialogue cannot change the
    answer: the lines, and the context preview a chat prompt repeats them in,
    both come after that opening block."""
    text = request_text(request_json)
    for block in (text.split("\n\n", 1)[0], text):
        codes = _LANG_CODE_RE.findall(block)
        if codes:
            return codes[-1]
    raise AssertionError(f"this request names no language the app knows: {request_json}")


class FakeLlamaSwap:
    """Stands in for llama-swap's /v1/completions (TranslateGemma) and
    /v1/chat/completions (every other model) over HTTP.

    Answers each `[ID] text` line it was sent with `[ID] <target_lang_code>: text`,
    so a test can see which language the request asked for. Context lines are
    answered along with the chunk's own, as a real model may: the caller keeps
    only the IDs of the chunk it asked about."""

    def __init__(self, status_code=200):
        self.status_code = status_code
        self.requests = []
        self.prefix = ""   # e.g. a <think> block a reasoning model emits first
        # Source line -> the translation this model answers it with. A line nobody
        # scripted falls back to the echo above. A score is only legible when the
        # test can say what the model said: scoring the echo against a Chinese
        # reference says nothing but "not Chinese".
        self.answers = {}
        # Optional per-model overrides for multi-model comparisons: model id ->
        # {source_line: translation}, and model ids that fail as unreachable.
        self.model_answers = {}
        self.failing_models = set()

    def post(self, url, headers=None, json=None, timeout=None):
        self.requests.append({"url": url, "json": json})
        model = (json or {}).get("model")
        if self.status_code != 200 or model in self.failing_models:
            return FakeResponse(self.status_code if self.status_code != 200 else 500, "server error")
        target = target_lang_of(json)
        answers = self.model_answers.get(model, self.answers)
        reply = "\n".join(f"[{i}] {answers.get(t, f'{target}: {t}')}"
                          for i, t in _LINE_RE.findall(request_text(json)))
        return FakeResponse(200, self.prefix + reply)


class FakeGemini:
    """Stands in for google-genai's async client: client.aio.models.generate_content.

    `configs` holds the generation config of each call, which is where a caller that
    holds Gemini to a temperature puts it (a benchmark run records the temperature it
    used, so it cannot leave Gemini sampling at a default of its own). A translate
    job names none and the config is None, as the real client's default is."""

    def __init__(self):
        self.prompts = []
        self.models_used = []
        self.configs = []
        self.aio = self
        self.models = self

    async def generate_content(self, model, contents, config=None):
        self.prompts.append(contents)
        self.models_used.append(model)
        self.configs.append(config)
        body = contents.split("INPUT:", 1)[1]
        reply = "\n".join(f"[{i}] gemini: {t}" for i, t in _LINE_RE.findall(body))

        class _Resp:
            text = reply
        return _Resp()


# The subtitle this OpenSubtitles fake serves. It names itself, so a test can tell a downloaded
# source from an extracted one.
OPENSUBTITLES_SRT = """1
00:00:01,000 --> 00:00:02,000
Downloaded hello

2
00:00:03,000 --> 00:00:04,000
Downloaded goodbye
"""


def opensubtitles_result(file_id=101, download_count=50, moviehash_match=True,
                         name="Arrival (2016) 1080p.mkv"):
    """One subtitle in the shape OpenSubtitles' GET /subtitles answers with.

    `moviehash_match` is true when the subtitle was made for the exact file the search hashed.
    `download_count` is how many people took it, which is how the job picks between results."""
    return {"id": file_id, "type": "subtitle", "attributes": {
        "name": name,
        "language": "eng",
        "moviehash_match": moviehash_match,
        "download_count": download_count,
        "ai_translated": 0,
        "machine_translated": 0,
        "files": [{"file_id": file_id, "subtitle_format": "srt"}],
    }}


class OpenSubtitlesResponse:
    """A `requests.Response` in the shape `subtitle_fetch.OpenSubtitlesClient` reads: `ok`,
    `status_code`, `reason`, `json()`, `content` and `raise_for_status()`."""

    def __init__(self, status_code=200, body=None, content=b""):
        self.status_code = status_code
        self.ok = status_code < 400
        self.reason = "Not Allowed" if status_code == 429 else ""
        self._body = body
        self.content = content
        self.text = content.decode()

    def json(self):
        if self._body is None:
            raise ValueError("this answer carries no JSON body")
        return self._body

    def raise_for_status(self):
        if not self.ok:
            raise requests.HTTPError(f"{self.status_code} {self.reason}")


class FakeOpenSubtitles:
    """Stands in for the OpenSubtitles REST API v1 at the HTTP calls its client makes: POST /login,
    GET /subtitles, POST /download, and the GET of the file a download link points at.

    Installed as `subtitle_fetch.requests`, so it answers only the OpenSubtitles client and no
    other HTTP call in the test. A test asks for the answer it needs (`no_results`,
    `title_match_only`, `quota_error`, `network_error`, `empty_file`) and reads back what the job
    asked for: `hash_searches`, `title_searches`, `logins` and the `downloaded` file ids.

    The two searches a job can make are answered apart, because they can have different answers:
    `hash_results` for the search that carries this file's hash, `title_results` for the search
    that carries this video's file name."""

    def __init__(self):
        self.hash_results = [opensubtitles_result()]
        self.title_results = [opensubtitles_result()]
        self.file_text = OPENSUBTITLES_SRT
        self.link_url = "https://dl.opensubtitles.com/download/fake-subtitle"
        # 200 answers with the results above; a status code answers an error; an exception is
        # raised instead of answering at all.
        self.search_answer = 200
        self.download_answer = 200
        # How many download-link requests still answer 401 - what an expired login token looks like.
        self.download_refusals = 0
        self.searches = []
        self.logins = []
        self.downloaded = []

    # ---------- what the job asked for ----------
    @property
    def hash_searches(self) -> list:
        """The searches made with this file's hash."""
        return [s for s in self.searches if "moviehash" in s]

    @property
    def title_searches(self) -> list:
        """The searches made with this video's file name."""
        return [s for s in self.searches if "query" in s]

    # ---------- the answers a test asks for ----------
    def no_results(self):
        """No subtitle matches either search."""
        self.hash_results = self.title_results = []

    def title_match_only(self, *results):
        """Nothing was made for this exact file, but the title search has these matches."""
        self.hash_results = []
        self.title_results = list(results) or [opensubtitles_result(moviehash_match=False)]

    def quota_error(self):
        """The account's download quota is used up: the download-link request is refused."""
        self.download_answer = 429

    def network_error(self):
        """The API is unreachable."""
        self.search_answer = requests.ConnectionError("network is unreachable")

    def empty_file(self):
        """The download answers, but the file it serves holds no subtitle."""
        self.file_text = ""

    def token_expired(self, refusals: int = 1):
        """The account's login token is no longer accepted: the next `refusals` download-link
        requests answer 401, and every later one answers normally.

        One refusal is the case a client can fix by logging in again; more than one is the case it
        cannot, and must stop asking."""
        self.download_refusals = refusals

    # ---------- the `requests` module the client calls ----------
    def get(self, url, headers=None, params=None, timeout=None, **kwargs):
        path = path_of(url)
        if path.endswith("/subtitles"):
            params = dict(params or {})
            self.searches.append(params)
            if isinstance(self.search_answer, Exception):
                raise self.search_answer
            if self.search_answer != 200:
                return OpenSubtitlesResponse(self.search_answer, body={"message": "Search failed"})
            results = self.hash_results if "moviehash" in params else self.title_results
            return OpenSubtitlesResponse(200, body={
                "total_count": len(results), "total_pages": 1, "page": 1, "data": results})
        # Anything else is the file a download link pointed at.
        return OpenSubtitlesResponse(200, content=self.file_text.encode())

    def post(self, url, headers=None, json=None, data=None, files=None, timeout=None, **kwargs):
        path = path_of(url)
        if path.endswith("/login"):
            self.logins.append({"username": (json or {}).get("username"),
                                "password": (json or {}).get("password")})
            return OpenSubtitlesResponse(200, body={"token": "fake-login-token", "status": "success"})
        if path.endswith("/download"):
            self.downloaded.append((json or {}).get("file_id"))
            if self.download_refusals:
                self.download_refusals -= 1
                return OpenSubtitlesResponse(401, body={"status": "invalid_token",
                                                        "message": "Invalid token"})
            if isinstance(self.download_answer, Exception):
                raise self.download_answer
            if self.download_answer != 200:
                return OpenSubtitlesResponse(self.download_answer, body={
                    "status": "not_allowed", "message": "Download requests exceeded"})
            return OpenSubtitlesResponse(200, body={"status": "success", "link": self.link_url,
                                                    "file_name": "Arrival (2016).en.srt", "remaining": 14})
        raise AssertionError(f"unexpected OpenSubtitles POST: {path}")

    def delete(self, url, headers=None, timeout=None, **kwargs):
        return OpenSubtitlesResponse(200, body={"status": "success"})


@pytest.fixture
def opensubtitles(monkeypatch):
    """OpenSubtitles configured with an account, and its HTTP calls answered by a fake.

    The backend keeps one OpenSubtitles client and caches its login token in it, and says once per
    process why it downloads nothing, so the fixture clears both for every test: no test inherits
    another test's token, client or warning."""
    fake = FakeOpenSubtitles()
    monkeypatch.setattr(subtitle_fetch, "requests", fake)
    monkeypatch.setattr(main, "OPENSUBTITLES_API_KEY", "test-api-key")
    monkeypatch.setattr(main, "OPENSUBTITLES_USERNAME", "test-user")
    monkeypatch.setattr(main, "OPENSUBTITLES_PASSWORD", "test-password")
    monkeypatch.setattr(main, "_opensubtitles_client", None)
    monkeypatch.setattr(main, "_opensubtitles_account_reported", False)
    return fake


@pytest.fixture(autouse=True)
def isolated_app(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DB_FILE", str(tmp_path / "queue.db"))
    # A job that reached Gemini's daily limit blocks the backend for GEMINI_RETRY_SECONDS, in a
    # module global that outlives the test that set it: without this, a test that hits the limit
    # makes the next test's Gemini job wait its turn forever. The `library` fixture has always
    # cleared it; every test needs it now that a /translate request is a job too.
    monkeypatch.setattr(main, "_gemini_blocked_until", 0.0)
    main.init_db()

    async def no_sleep(_seconds):
        return None
    monkeypatch.setattr(asyncio, "sleep", no_sleep)
    yield


@pytest.fixture
def llama(monkeypatch):
    fake = FakeLlamaSwap()
    monkeypatch.setattr(translate_gemma.requests, "post", fake.post)
    return fake


@pytest.fixture
def one_request_per_paragraph(monkeypatch):
    """Each paragraph gets a request of its own (CHUNK_TARGET_CHARS = 0).

    A request's chunk is normally filled to CHUNK_TARGET_CHARS English
    characters, so the paragraphs of these fixtures - two or three cues of a
    dozen characters, pauses apart - would travel as one chunk. A test about
    what happens across several chunks takes this fixture and keeps its
    paragraphs one per request; a test about the filling itself asserts on
    main.fill_chunks instead.
    """
    monkeypatch.setattr(main, "CHUNK_TARGET_CHARS", 0)


@pytest.fixture
def gemini(monkeypatch):
    fake = FakeGemini()
    monkeypatch.setattr(main, "client", fake)
    return fake


@pytest.fixture
def ffsubsync(monkeypatch) -> list:
    """The stand-in for ffsubsync: `subprocess.run` answers success, and the list it
    returns holds every command a sync flow built.

    The sync tests assert on the command, never on a real alignment. ffsubsync is in
    the backend image and need not be on the machine that runs the tests, so no test
    may run it: a test whose flow finds a <target_lang>.srt to align takes this
    fixture. A sync flow that finds no subtitle of that language answers before it
    reaches ffsubsync, and needs no stand-in.
    """
    calls = []
    monkeypatch.setattr(subprocess, "run",
                        lambda cmd, **kw: calls.append(cmd)
                        or subprocess.CompletedProcess(cmd, 0, stdout="", stderr=""))
    return calls


@pytest.fixture
def media(tmp_path):
    folder = tmp_path / "media" / "Movie (2020)"
    folder.mkdir(parents=True)
    return folder


@pytest.fixture
def make_mkv(tmp_path):
    """Writes a tiny MKV (needs ffmpeg): with an English subtitle track, or with none
    when `subtitle=False` - the video a job can find no English source in."""
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")

    def make(path, subtitle=True, large=False, tracks=None):
        """`large=True` writes a video of at least 128 KB: the smallest file OpenSubtitles can hash.

        `tracks` writes several subtitle tracks instead of the one English track, in the order given,
        each as `(language, title, srt_text)` - a remux carries a signs-and-songs track beside its
        dialogue, and which one a job extracts is the whole question in such a file. `title` may be
        None for a track the muxer left unnamed, and `srt_text` defaults to SAMPLE_SRT; give each
        track its own text where a test has to say which one was extracted."""
        source = "testsrc=s=160x120:d=5" if large else "color=c=black:s=16x16:d=5"
        cmd = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", source]
        if tracks is None and subtitle:
            tracks = [("eng", None, SAMPLE_SRT)]
        if tracks:
            for i, track in enumerate(tracks):
                lang, title, text = (list(track) + [SAMPLE_SRT])[:3]
                srt = tmp_path / f"source{i}.srt"
                srt.write_text(text or SAMPLE_SRT)
                cmd += ["-i", str(srt)]
            cmd += ["-map", "0"] + [arg for i in range(len(tracks))
                                    for arg in ("-map", str(i + 1))]
            cmd += ["-c:v", "ffv1", "-c:s", "srt"]
            for i, track in enumerate(tracks):
                lang, title = (list(track) + [None, None])[:2]
                cmd += [f"-metadata:s:s:{i}", f"language={lang}"]
                if title:
                    cmd += [f"-metadata:s:s:{i}", f"title={title}"]
        else:
            cmd += ["-map", "0", "-c:v", "ffv1"]
        subprocess.run(cmd + ["-y", str(path)], check=True)
        if large:
            assert path.stat().st_size >= 131072, "the large video is too small to hash"
        return path
    return make



# Jellyfin classifies which subtitle codecs are pictures rather than text and answers its streams with
# that reading. The fake answers with it too, off the same codec list the backend falls back on, so a
# test can ask for a PGS track the way Jellyfin reports one.
def jellyfin_subtitle_stream(server_path, lang="eng", external=True, codec="text", title=None,
                             index=None):
    """One subtitle stream in the shape Jellyfin reports.

    Jellyfin names the stream's type, its codec, its language, whether it is a
    file next to the video, and - for such a file - the path Jellyfin itself
    sees. Language is normalised (`zh-TW` comes back as `chi` or `zho`), so no
    badge reads it: only the path says which subtitle a stream is.

    external=False is a track inside the video file. Jellyfin gives such a track
    no path of its own; a test that wants the external flag to be the thing under
    test sets one.

    index is the number Jellyfin probed this stream at. It names a track inside a
    video by that number and its codec and nothing else, so a test that wants a
    track named the way a title's subtitle entries name it sets one.

    title is the stream's free-text Title, which Jellyfin carries only when the file
    names one ("Traditional", "SDH", "Forced"). No badge and no convert source reads
    it: a test that sets one is showing that naming a script there changes nothing,
    only what a title's subtitle entries show as free text."""
    stream = {"Codec": codec, "Type": "Subtitle", "Language": lang, "IsExternal": external,
              "Path": server_path,
              "IsTextSubtitleStream": (codec or "").lower() not in JELLYFIN_IMAGE_SUBTITLE_CODECS,
              "SupportsExternalStream": True}
    if index is not None:
        stream["Index"] = index
    return stream if title is None else {**stream, "Title": title}

def jellyfin_video_stream(server_path, codec="h264", index=None):
    """The video track itself, as Jellyfin reports it in MediaStreams."""
    return _with_index({"Codec": codec, "Type": "Video", "Height": 1080, "Width": 1920,
                        "IsExternal": False, "Path": server_path}, index)


def jellyfin_audio_stream(lang="eng", codec="ac3", index=None):
    """An audio track inside the video file: Jellyfin gives it no path of its own."""
    return _with_index({"Codec": codec, "Type": "Audio", "Language": lang, "IsExternal": False,
                        "Path": None}, index)


def _with_index(stream, index):
    """This stream as Jellyfin would answer it after probing the file: numbered in the order it
    probed them. A test that names no index is asking for a stream the server never numbered."""
    return stream if index is None else {**stream, "Index": index}


def item_with_media_streams(item, *streams):
    """A copy of an item whose listing carries these media streams."""
    return {**item, "MediaStreams": [*item.get("MediaStreams", []), *streams]}


# Jellyfin's own paths for the shared items, without the `.<lang>.srt` ending:
# what the fake's items and their streams name, before the path map turns them
# into paths this backend can open.
ARRIVAL = "/data/media/Movies/Arrival (2016)/Arrival"
SEVERANCE_S01E01 = "/data/media/TV/Severance/S01E01"
SEVERANCE_S01E02 = "/data/media/TV/Severance/S01E02"

# The subtitle files Jellyfin has scanned next to each item, and the tracks
# inside its video files. The `.en.srt` sidecars are the source language this
# backend translates: Jellyfin lists them like any other sidecar.
ARRIVAL_STREAMS = [
    jellyfin_video_stream(f"{ARRIVAL}.mkv", index=0),
    jellyfin_audio_stream(index=1),
    jellyfin_subtitle_stream(None, lang="chi", external=False, codec="subrip", index=2),
    jellyfin_subtitle_stream(f"{ARRIVAL}.en.srt", index=3),
]
SEVERANCE_EPISODE_STREAMS = [
    jellyfin_video_stream(None, index=0),
    jellyfin_audio_stream(index=1),
    jellyfin_subtitle_stream(None, external=False, codec="subrip", index=2),
]


def _listing_with(current, base, item_id, streams):
    """A listing answering `current` (or `base`, when nothing was set yet), with
    these extra media streams on the item of that Id."""
    items = current["Items"] if current else base
    return {"Items": [item_with_media_streams(item, *streams) if item["Id"] == item_id else item
                      for item in items]}


def titles_with_streams(http, item_id, *streams):
    """Make this Jellyfin fake answer its title listing with these extra media
    streams on one item - the way Jellyfin answers after it scanned another file
    next to that video."""
    http.title_items = _listing_with(http.title_items, JELLYFIN_ITEMS["Items"], item_id, streams)


def episodes_with_streams(http, item_id, *streams):
    """Make this Jellyfin fake answer its all-episodes listing with these extra
    media streams on one episode."""
    http.episode_items = _listing_with(http.episode_items, JELLYFIN_EPISODES["Items"], item_id, streams)


def backend_path(lib, server_path: str) -> str:
    """The media-folder path this fixture's path map answers this Jellyfin path with.

    Every test that names a listed sidecar (GLOSSARY) by the path the backend holds it at reads it
    from here, so the fixture's one path-map rule lives in one place."""
    return server_path.replace("/data/media", str(lib.root))


def jellyfin_lists_a_sidecar_for_the_movie_and_one_episode(http):
    """Tell this Jellyfin fake it scanned a zh-TW subtitle next to Arrival and next
    to Severance S01E01. Nothing is written under the test media folder for it:
    only the server's listing says those files are there."""
    titles_with_streams(http, "m1", jellyfin_subtitle_stream(f"{ARRIVAL}.zh-TW.srt", lang="zho"))
    episodes_with_streams(http, "e1", jellyfin_subtitle_stream(f"{SEVERANCE_S01E01}.zh-TW.srt", lang="zho"))


# A show page's answer for Severance under that listing: season number, then its
# episodes' (number, badge). Jellyfin lists a zh-TW sidecar next to S01E01 and
# nothing next to S01E02, and the season 2 episode has no file. No badge here comes
# from a file under the test media folder. Every stall test that checks a show
# page's badges compares against this.
SEVERANCE_SEASONS = [(1, [(1, "done"), (2, "missing")]), (2, [(1, "unavailable")])]


# The embedded track (GLOSSARY) each shared item carries inside its video, as `subtitles_of` reads
# it. ARRIVAL_STREAMS and SEVERANCE_EPISODE_STREAMS are where these streams are declared: Jellyfin
# numbered each one 2 and probed it as subrip, tags Arrival's as `chi` - Chinese, and no script -
# and tags Severance's as `eng`. Every panel test names the track its own item lists, so a panel
# that left a track out shows up as a failing test.
ARRIVAL_EMBEDDED_TRACK = ("embedded", "Stream #2 (subrip)", None, "chi", "ambiguous",
                          ["zh-TW", "zh-CN"])
SEVERANCE_EMBEDDED_TRACK = ("embedded", "Stream #2 (subrip)", None, "eng", "matched", ["en"])


def with_requested_fields(body, params):
    """Answer an item listing with only the fields the request asked for.

    Jellyfin works this way: MediaStreams is a field, and a client that does not
    name it in Fields gets items that carry no streams at all. A fake that always
    sent them would let a client forget to ask."""
    asked = (params or {}).get("Fields") or ""
    left_out = {name for name in ("MediaStreams", "ProviderIds") if name not in asked}
    return {**body, "Items": [{key: value for key, value in item.items() if key not in left_out}
                              for item in body["Items"]]}


def path_of(url) -> str:
    """The path a media-server request names, without the scheme and the host."""
    return "/" + url.split("://", 1)[1].split("/", 1)[1]


def listing_of(items) -> dict:
    """A Jellyfin item-listing body: the items, in the order given, and their count.

    Every listing this fake answers with is built here, whatever asked for it."""
    items = list(items)
    return {"Items": items, "TotalRecordCount": len(items)}


# Jellyfin's one-show episode listing: /Shows/{seriesId}/Episodes.
_SHOW_EPISODES = re.compile(r"^/Shows/([^/]+)/Episodes$")


class FakeHttp:
    """Stands in for requests.Session against a media server: routes map
    (METHOD, path) to a JSON body, bytes, or an HTTP status code."""

    def __init__(self, routes):
        self.routes = routes
        self.calls = []

    def request(self, method, url, params=None, headers=None, timeout=None):
        path = path_of(url)
        self.calls.append({"method": method, "path": path, "params": params, "headers": headers, "timeout": timeout})
        body = self.routes.get((method, path), 404)
        if isinstance(body, dict) and "Items" in body:
            body = with_requested_fields(body, params)

        class _Resp:
            pass
        resp = _Resp()
        resp.status_code = body if isinstance(body, int) else 200
        resp.headers = {"Content-Type": "image/png"}
        resp.content = body if isinstance(body, bytes) else b""
        resp.json = lambda: body
        return resp


# Jellyfin's libraries ("virtual folders") and the items inside them.
# Jellyfin reports a library type per folder; Discover has none (it is the
# JellyBridge placeholder library) and Collections is a boxsets library.
JELLYFIN_LIBRARIES = [
    {"Name": "Movies", "CollectionType": "movies", "ItemId": "lib-movies",
     "Locations": ["/data/media/Movies"]},
    {"Name": "Shows", "CollectionType": "tvshows", "ItemId": "lib-shows",
     "Locations": ["/data/media/TV"]},
    {"Name": "Discover", "ItemId": "lib-discover", "Locations": ["/data/JellyBridge/Discover"]},
    {"Name": "Collections", "CollectionType": "boxsets", "ItemId": "lib-boxsets",
     "Locations": ["/data/media/Movies/Collections"]},
]

JELLYFIN_ITEMS = {"Items": [
    {"Id": "m1", "Name": "Arrival", "Type": "Movie", "ProductionYear": 2016,
     "Path": "/data/media/Movies/Arrival (2016)/Arrival.mkv", "ParentId": "lib-movies",
     "MediaStreams": ARRIVAL_STREAMS},
    {"Id": "m2", "Name": "Elsewhere", "Type": "Movie", "ProductionYear": 2020,
     "Path": "/data/JellyBridge/Elsewhere.mkv", "ParentId": "lib-movies"},
    {"Id": "s1", "Name": "Severance", "Type": "Series", "ProductionYear": 2022,
     "ParentId": "lib-shows"},
    # Jellyfin answers a library with its box sets too: with "group movies into
    # collections" on, the Movies library itself holds BoxSet items, even though
    # the request asks for IncludeItemTypes=Movie. A box set's path is a folder
    # in Jellyfin's own config, so no path-map rule covers it.
    {"Id": "bx1", "Name": "Along with the Gods Collection", "Type": "BoxSet",
     "ProductionYear": None, "Path": "/data/collections/Along with the Gods Collection",
     "ParentId": "lib-movies"},
    {"Id": "bx2", "Name": "Severance Collection", "Type": "BoxSet",
     "ProductionYear": None, "Path": "/data/collections/Severance Collection",
     "ParentId": "lib-shows"},
    {"Id": "d1", "Name": "Dune", "Type": "Movie", "ProductionYear": 2021,
     "Path": "/data/JellyBridge/Discover/Dune (2021)/Dune.mkv", "ParentId": "lib-discover"},
    {"Id": "c1", "Name": "Blade Runner Collection", "Type": "BoxSet",
     "ProductionYear": None, "Path": "/data/media/Movies/Blade Runner Collection",
     "ParentId": "lib-boxsets"},
], "TotalRecordCount": 5}

SEVERANCE_EPISODES = [  # in the Shows library
    {"Id": "e2", "Name": "Half Loop", "SeriesId": "s1", "ParentIndexNumber": 1, "IndexNumber": 2,
     "Path": "/data/media/TV/Severance/S01E02.mkv", "LocationType": "FileSystem", "ParentId": "lib-shows",
     "MediaStreams": [*SEVERANCE_EPISODE_STREAMS,
                      jellyfin_subtitle_stream("/data/media/TV/Severance/S01E02.en.srt")]},
    {"Id": "e1", "Name": "Good News", "SeriesId": "s1", "ParentIndexNumber": 1, "IndexNumber": 1,
     "Path": "/data/media/TV/Severance/S01E01.mkv", "LocationType": "FileSystem", "ParentId": "lib-shows",
     "MediaStreams": [*SEVERANCE_EPISODE_STREAMS,
                      jellyfin_subtitle_stream("/data/media/TV/Severance/S01E01.en.srt")]},
    {"Id": "e3", "Name": "Unaired", "SeriesId": "s1", "ParentIndexNumber": 2, "IndexNumber": 1,
     "LocationType": "Virtual", "ParentId": "lib-shows"},
    # A behind-the-scenes special, reported inside the Shows library and by the
    # show's own episode list. It has a real file, but it is not an Episode.
    {"Id": "sp1", "Name": "Severance Behind the Scenes", "Type": "Movie", "SeriesId": "s1",
     "ParentIndexNumber": 1, "IndexNumber": 99,
     "Path": "/data/media/TV/Severance/Behind the Scenes.mkv", "LocationType": "FileSystem",
     "ParentId": "lib-shows"},
]

DISCOVER_EPISODES = [  # placeholder file in the Discover library
    {"Id": "e4", "Name": "Dolor", "SeriesId": "s2", "ParentIndexNumber": 1, "IndexNumber": 1,
     "Path": "/data/JellyBridge/Discover/The Expanse (2015)/S01E01.mkv",
     "LocationType": "FileSystem", "ParentId": "lib-discover"},
]

JELLYFIN_EPISODES = {"Items": SEVERANCE_EPISODES + DISCOVER_EPISODES}


def jellyfin_routes(libraries=None):
    return {
        ("GET", "/Items"): None,  # filled per call type below
        ("GET", "/Library/VirtualFolders"): JELLYFIN_LIBRARIES if libraries is None else libraries,
        ("GET", "/Items/m1/Images/Primary"): b"poster-bytes",
        ("POST", "/Items/m1/Refresh"): b"",
        ("POST", "/Items/e1/Refresh"): b"",
    }


class FakeJellyfinHttp(FakeHttp):
    """/Library/VirtualFolders answers with the configured libraries.
    /Items answers with titles or with all episodes depending on IncludeItemTypes,
    and only with the items of the library (ParentId) the request asked about.
    /Shows/{id}/Episodes answers with those same episode items, kept to that show:
    the media streams of an episode are defined in one place, whatever listing
    asks for it, the way one show's episodes are the same files the library lists.
    A show id no episode item carries is a show this fake does not know, so that
    request stays unrouted and answers 404, as it did before #38.
    Set title_items or episode_items to change those listings."""

    title_items = None
    episode_items = None

    def __init__(self, routes):
        super().__init__(routes)
        self.show_listings = {}   # path -> the one-show body this fake built for that show

    def request(self, method, url, params=None, headers=None, timeout=None):
        path = path_of(url)
        if path == "/Items" and params:
            episodes = self.episode_items or JELLYFIN_EPISODES
            titles = self.title_items or JELLYFIN_ITEMS
            body = episodes if params.get("IncludeItemTypes") == "Episode" else titles
            parent = params.get("ParentId")
            self.routes[("GET", path)] = listing_of(item for item in body["Items"]
                                                    if not parent or item.get("ParentId") == parent)
        elif show_id := _SHOW_EPISODES.match(path):
            written = self.routes.get(("GET", path))   # what the test put in this route itself
            built = self.show_listings.get(path)       # what this fake built for this show last time
            # A test that wrote this route keeps what it wrote: setting
            # ("GET", "/Shows/zz/Episodes") to a status code is how a test makes
            # Jellyfin fail for that show. Otherwise the listing is rebuilt on every
            # call, so a test that changed an episode's streams sees them here too.
            if written is None or written is built:
                episodes = self.episode_items or JELLYFIN_EPISODES
                items = [item for item in episodes["Items"] if item.get("SeriesId") == show_id.group(1)]
                if items:
                    self.show_listings[path] = self.routes[("GET", path)] = listing_of(items)
                else:                        # not a show this fake knows: leave it unrouted
                    self.show_listings.pop(path, None)
                    self.routes.pop(("GET", path), None)
        return super().request(method, url, params, headers, timeout)


@pytest.fixture
def library(tmp_path, monkeypatch, llama):
    """The backend with a Jellyfin server and a real media folder on disk.

    The media folder is the temporary root's "lib" folder: the file checks the
    badges make run against real files, and StalledMediaFolder can hold them."""
    root = tmp_path / "lib"
    movie = root / "Movies" / "Arrival (2016)"
    show = root / "TV" / "Severance"
    movie.mkdir(parents=True)
    show.mkdir(parents=True)
    for video in (movie / "Arrival.mkv", show / "S01E01.mkv", show / "S01E02.mkv"):
        video.write_bytes(b"")
        video.with_suffix(".en.srt").write_text(SAMPLE_SRT)
    http = FakeJellyfinHttp(jellyfin_routes())
    server = Jellyfin("http://jf:8096", "secret-key", PathMap(f"/data/media:{root}"), http)
    monkeypatch.setattr(main, "SERVERS", {"jellyfin": server})
    monkeypatch.setattr(main, "_library_cache", {})
    monkeypatch.setattr(main, "_gemini_blocked_until", 0.0)

    class Library:
        pass
    lib = Library()
    lib.root, lib.movie, lib.show, lib.http, lib.client = root, movie, show, http, TestClient(main.app)
    return lib


def badges_of(response) -> dict:
    """A library page's cards, as a viewer sees them: name, badge, and a show's
    done / available count. Every test that checks badges reads the answer here."""
    return {t["name"]: (t["status"], t.get("done"), t.get("total")) for t in response.json()["titles"]}


def seasons_of(body) -> list:
    """A show page's episodes, as a viewer sees them: season, episode number, badge.

    The show page's answer is grouped by season, so every test that checks episode
    badges reads the answer here."""
    return [(s["season"], [(e["number"], e["status"]) for e in s["episodes"]])
            for s in body["seasons"]]


def reread(lib) -> None:
    """Drop the cached library listing, so the next page really asks Jellyfin again.

    Every test that changes what the Jellyfin fake lists and then reads the page again calls this,
    or its answer comes from the listing the earlier request cached."""
    main._library_cache.clear()


def library_cards(lib, lang: str = "zh-TW") -> list:
    """Every card on the library page, as the page answers it, in listing order.

    The whole answer, not just the badges `badges_of` reads out of it: a test that needs a card's
    subtitle entries (GLOSSARY), its server path or its convertible mark reads them from here."""
    return lib.client.get(f"/library/jellyfin?lang={lang}").json()["titles"]


def entry_of(body, name) -> dict:
    """One card's entry out of a library page's answer, by the title the card names.

    The card and its panel read the same entry, so a test that asks what a panel holds and a test
    that asks what a badge says start here and cannot drift apart."""
    return next(t for t in body["titles"] if t["name"] == name)


def library_card(lib, name: str = "Arrival", lang: str = "zh-TW") -> dict:
    """One library card, as the page answers it."""
    return entry_of(lib.client.get(f"/library/jellyfin?lang={lang}").json(), name)


def subtitles_of(entry) -> list:
    """One title's subtitle entries, as its panel lists them: which kind it is, its name, its path,
    its naming, its naming status, and the languages that naming can name.

    The panel's own list, in the order the backend answers it, and one shape for both kinds of
    entry. A `sidecar` is a listed sidecar (GLOSSARY): a file next to the video, named by its
    filename and carrying its full backend path. An `embedded` entry is an embedded track (GLOSSARY):
    a track inside the video, named by the label the server's stream index and codec give it and
    carrying no path at all.

    naming is None for a sidecar the backend read no naming of the video from, and the language tag
    the server reported for a track; naming_status is `matched`, `ambiguous` or `unrecognised` - the
    Benchmark tab's three words for a naming - and is named `naming_status` in the answer because
    `status` names the badge (GLOSSARY: Badge). A sidecar entry also carries that file's subtitle
    reading (GLOSSARY): its `marker` and its `ai`.

    Every test that checks what a title's panel holds reads the answer here, so a change to the
    entry shape lands in one place, and no test can name one kind of entry by accident."""
    return [("embedded" if s["embedded"] else "sidecar",
             s["label"] if s["embedded"] else s["filename"],
             s["path"], s["naming"], s["naming_status"], list(s["langs"]))
            for s in entry["subtitles"]]


def awaiting_scan_of(entry) -> list:
    """The names of this title's panel entries that carry an awaiting scan mark (GLOSSARY, #83):
    the file a finished job wrote, which the media server has not listed yet.

    The mark apart from the list, because the list itself is the whole truth about the entry - a
    marked entry is the same file, naming and language as an ordinary one, and only the mark says
    the server has not seen it yet. Every test that checks whether an entry carries the mark reads
    it here, so a panel that lists the file and a panel that marks it stay two separate assertions.
    No embedded track (GLOSSARY) carries one, and a title with no mark answers with an empty list.
    """
    return [s["filename"] for s in entry["subtitles"] if s["awaiting_scan"]]

def episode_subtitles_of(body) -> list:
    """A show page's episodes and the subtitle entries each one carries, in the page's own order:
    (season, episode number, that episode's entries as `subtitles_of` reads them).

    A show page lists episodes, not a title, so each episode's panel is read from here. It reuses
    `subtitles_of` for the entries themselves, so a movie's entries and an episode's cannot drift
    into two shapes, and a change to the entry shape lands in one place."""
    return [(s["season"], e["number"], subtitles_of(e))
            for s in body["seasons"] for e in s["episodes"]]


# ---------- the job record and the title's folder, as a viewer sees them ----------

# The messages a running translate job shows while it looks for its source subtitle (GLOSSARY:
# Search phase, Extraction phase). Every test names the phase it expects from here.
SEARCH_PHASE_MESSAGE = "Searching OpenSubtitles for an English subtitle"
EXTRACTION_PHASE_MESSAGE = "Extracting the source subtitle from the video"


def job_updates(monkeypatch) -> list:
    """Every update the job worker writes to the job record, in order, as the fields it wrote.

    The same spy as tests/test_library.py::test_progress_is_reported_while_translating."""
    seen = []
    real_update = main.jobs.update
    monkeypatch.setattr(main.jobs, "update",
                        lambda db, jid, **fields: (seen.append(fields), real_update(db, jid, **fields)))
    return seen


def messages_of(seen) -> list:
    """The messages a running job showed, in order."""
    return [fields["message"] for fields in seen if "message" in fields]


def phase_updates(seen, phase: str) -> list:
    """The job-record updates that carry this phase's message, in order."""
    return [fields for fields in seen if (fields.get("message") or "").startswith(phase)]


def queued_job_ids() -> list:
    """The ids of the jobs waiting to run, in the order the runner would take them."""
    return [job["id"] for job in main.jobs.recent(main.DB_FILE) if job["status"] == "queued"]


def drain_jobs(limit=50) -> int:
    """Run the queued jobs the way the worker would, and return how many ran.

    The job worker is a task of the app's lifespan, and a TestClient request does not start it,
    so a test that queues work runs the queue itself. It stops when the job the runner claimed is
    back in the queue: a translate job that reached Gemini's daily limit puts itself there, and
    running it again would only queue it again.
    """
    ran = 0
    for _ in range(limit):
        waiting = queued_job_ids()
        if not asyncio.run(main.run_next_job()):
            return ran
        ran += 1
        if queued_job_ids() == waiting:
            return ran
    raise AssertionError(f"the queue was still handing out jobs after {limit} of them")


def job_statuses() -> list:
    """Every job in the queue as (status, message), in the order the jobs view lists them."""
    return [(job["status"], job["message"]) for job in main.jobs.recent(main.DB_FILE)]


def job_view(lib) -> tuple:
    """The queue's newest finished job, as a viewer sees it: (status, message).

    The queue lists the job it finished last first, so a test that runs two jobs reads
    `finished_jobs` instead."""
    job = lib.client.get("/jobs").json()["jobs"][0]
    return job["status"], job["message"]


def finished_jobs(lib) -> list:
    """Every job the queue finished, as a viewer sees it: (status, message), in a fixed order.

    The queue itself lists the job it finished last first, so the pairs are sorted here: a test that
    cares about which job ran first reads the messages, not this list's order."""
    return sorted((job["status"], job["message"]) for job in lib.client.get("/jobs").json()["jobs"])


def folder_view(folder) -> list:
    """What the title's folder holds: its file names."""
    return sorted(p.name for p in folder.iterdir())


def a_video_with_no_en_srt(library, make_mkv, **mkv_options) -> None:
    """The movie with no `.en.srt` next to it: the job must look for its English source (GLOSSARY).

    `mkv_options` go to `make_mkv`, so a test names the video it needs - `large=True` for one
    OpenSubtitles can hash, `subtitle=False` for one with no English to extract."""
    (library.movie / "Arrival.en.srt").unlink()
    make_mkv(library.movie / "Arrival.mkv", **mkv_options)


def a_second_video_with_no_en_srt(library, make_mkv, **mkv_options) -> None:
    """Another title a job can run on, so a test can watch one process run two jobs."""
    (library.show / "S01E01.en.srt").unlink()
    make_mkv(library.show / "S01E01.mkv", **mkv_options)


# ---------- stalled media folder harness ----------
# Production mounts the media folder (/media) as a hard NFS mount: a file check
# on it can wait forever, it never fails by itself, and a thread that waits
# there cannot be cancelled. These helpers hold the file checks a request makes
# under a test library root until the test releases them, and drive the backend
# through one event loop, as uvicorn does.

REQUEST_DEADLINE_SECONDS = 3.0      # a test waits this long for one request
SCENARIO_DEADLINE_SECONDS = 12.0    # ... and this long for a whole scenario
# ... and this long for the media folder. The page deadline #38 removed waited this
# long in a test (20 s in production). No page waits it any more: a test uses it to
# show that a job or a legacy request outlives any wait a page ever had.
MEDIA_WAIT_SECONDS = 1.0


class StalledMediaFolder:
    """File checks and file opens under root wait on an event until the test
    releases the stall.

    install() holds the patched module's own `os` / `os.path` checks, and every
    file open (through `pathlib.Path.open`, which is how pysubs2 reads and writes
    a subtitle), for paths under root only, so nothing else in the test is
    affected. A stalled mount blocks reads and writes the same way it blocks an
    existence check, so a test that looks for "no media-folder file access on the
    event loop" has to see both. stall(checks=False) or stall(opens=False) holds
    one kind only, which lets a flow reach the phase a test means to look at.

    A test must not touch a file under root while the stall is active: its own
    file check or write would wait too.
    """

    def __init__(self, root):
        self.root = os.path.abspath(str(root))
        # A stalled mount holds a file check and a file open apart from each
        # other, so a test can stall one kind only and let a flow reach the phase
        # it means to test (a subtitle read, past the folder listing).
        self._stalled = {"check": threading.Event(), "open": threading.Event()}
        self._stuck = threading.Event()

    def stall(self, checks=True, opens=True):
        """The media folder stops answering.

        stall() holds every media-folder file access. stall(checks=False) holds
        only the opens, so a flow gets past its folder listing and is left sitting
        on the subtitle it reads or writes; stall(opens=False) holds only the
        checks.
        """
        if checks:
            self._stalled["check"].set()
        if opens:
            self._stalled["open"].set()

    def release(self):
        """The media folder answers again."""
        for event in self._stalled.values():
            event.clear()
        self._stuck.clear()

    def wait_until_stuck(self, timeout) -> bool:
        """Whether a file access is waiting on the stalled media folder."""
        return self._stuck.wait(timeout)

    def _under_root(self, path) -> bool:
        target = os.path.abspath(str(path))
        return target == self.root or target.startswith(self.root + os.sep)

    def hold(self, path, kind="check"):
        """Wait here while the media folder is stalled for that kind of access
        and path is under root."""
        if not self._under_root(path):
            return
        stalled = self._stalled[kind]
        if not stalled.is_set():
            return
        self._stuck.set()
        while stalled.is_set():
            stalled.wait(0.05)

    def install(self, monkeypatch, module=main):
        """Give module an `os` that holds the file checks under root, and hold
        file opens under root.

        Patching the real os module instead would hold pytest's own file checks
        too: building a failure report resolves paths, and each of those calls
        would then wait on the stall.
        """
        monkeypatch.setattr(module, "os", _StalledOS(self))
        monkeypatch.setattr(pathlib.Path, "open", _held_path_open(self), raising=False)


# The file checks the backend makes on the media folder.
OS_CHECKS = ("listdir", "stat")
PATH_CHECKS = ("exists", "isdir", "isfile")
_REAL_PATH_OPEN = pathlib.Path.open


def _held_path_open(stall: StalledMediaFolder):
    """A `pathlib.Path.open` that waits on the stalled media folder.

    A file open is how a subtitle is read or written, so it has to wait on the
    folder like an existence check does. A plain function is a descriptor, so
    installed as Path.open it receives the Path instance like the real one does.
    """

    def held(path, *args, **kwargs):
        stall.hold(path, "open")
        return _REAL_PATH_OPEN(path, *args, **kwargs)

    return held


class _StalledView:
    """A stand-in for os or os.path.

    The checks in held_names wait for a path under the stall's root; every other
    attribute (join, getenv, chmod, ...) is the real one.
    """

    def __init__(self, owner, held_names, stall):
        self._owner = owner
        self._held = frozenset(held_names)
        self._stall = stall

    def __getattr__(self, name):
        call = getattr(self._owner, name)
        if name not in self._held:
            return call

        def held(path, *args, **kwargs):
            self._stall.hold(path)
            return call(path, *args, **kwargs)

        return held


class _StalledOS(_StalledView):
    """The os module, and its path submodule, as a stalled media folder sees them."""

    def __init__(self, stall: StalledMediaFolder):
        super().__init__(os, OS_CHECKS, stall)
        self.path = _StalledView(os.path, PATH_CHECKS, stall)


@pytest.fixture
def media_stall(monkeypatch, library):
    """The library fixture, with the backend's media folder able to stall.

    The stall holds main.py's file checks for paths under the library root. It
    is released at teardown, so a scenario that gave up cannot hang the suite."""
    stalled = StalledMediaFolder(library.root)
    stalled.install(monkeypatch)
    yield stalled
    stalled.release()


def asgi_client(app=main.app) -> httpx.AsyncClient:
    """An async HTTP client over the ASGI app, so every request shares one event
    loop as in production.

    Not TestClient: used without `with` it gives each request its own event loop,
    so a stall would look harmless. The ASGI transport does not run the lifespan,
    so the legacy queue monitor never starts (it spins while asyncio.sleep is a
    no-op, as the autouse fixture replaces it).
    """
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://backend")


async def request_within(client, method, path, timeout=REQUEST_DEADLINE_SECONDS, **kwargs):
    """One request with a deadline, so a stalled backend fails the test instead
    of hanging it."""
    return await asyncio.wait_for(client.request(method, path, **kwargs), timeout)


async def media_folder_is_stuck(stalled: StalledMediaFolder,
                                timeout=REQUEST_DEADLINE_SECONDS) -> bool:
    """Wait in a worker thread for a file check to reach the stalled media folder.

    Waiting here would hold the event loop the test is driving, which is exactly
    the failure these tests look for.
    """
    return await asyncio.wait_for(asyncio.to_thread(stalled.wait_until_stuck, timeout), timeout)


async def a_request_stuck_on_the_media_folder(client, stalled: StalledMediaFolder, path) -> asyncio.Task:
    """Start a legacy /sync over `path`, and wait until its media-folder check is
    stuck. Returns the pending task.

    No page asks the media pool for anything (GLOSSARY: badge), so a stall test that
    looks at a page needs another request to prove the folder really is stalled while
    the page answers. The test releases the stall and awaits the task
    (release_and_finish).

    The control is there to hold the media pool, not to align subtitles. Once the
    folder answers, /sync runs a legacy sync job - the one /sync/progress follows,
    not a job in the job queue - and that job finds no <target_lang>.srt under the
    test library (conftest: library), so it answers "No zh-TW.srt files found to
    sync" and never reaches ffsubsync. No caller of this helper needs the stand-in.
    A caller that puts a <target_lang>.srt in its library takes the `ffsubsync`
    fixture.
    """
    waiting = asyncio.create_task(client.post("/sync", json={"path": str(path)}))
    assert await media_folder_is_stuck(stalled), "no request reached the stalled media folder"
    assert not waiting.done(), "the request answered while the media folder was stalled"
    return waiting


async def release_and_finish(stalled: StalledMediaFolder, *waiting: asyncio.Task) -> list:
    """Let the media folder answer again, and await every request that was stuck on it."""
    stalled.release()
    return await asyncio.wait_for(asyncio.gather(*waiting), SCENARIO_DEADLINE_SECONDS)


# The endpoints that answer without opening a media-folder file: they read
# configuration, the job queue, the model list, or a media-server poster.
ENDPOINTS_WITHOUT_A_MEDIA_FOLDER_FILE = ("/config", "/jobs", "/models", "/poster/jellyfin/m1")


async def backend_answers_while(client, stalled: StalledMediaFolder, waiting,
                                paths=ENDPOINTS_WITHOUT_A_MEDIA_FOLDER_FILE):
    """Probe the endpoints that need no media-folder file, while `waiting` is
    stuck on the stalled media folder.

    `waiting` must still be pending: a request that answered while the folder was
    stalled answered without the file it came for."""
    assert await media_folder_is_stuck(stalled), "no media-folder file access happened"
    assert not waiting.done(), "the waiting request answered while the media folder was stalled"
    for path in paths:
        response = await request_within(client, "GET", path)
        assert response.status_code == 200, path


def run_scenario(coro, deadline=SCENARIO_DEADLINE_SECONDS):
    """Run an async scenario on its own event loop, in a worker thread.

    A request that blocks the event loop never returns, so the deadline is kept
    outside that loop: the test fails when the scenario is still running past it.
    """
    outcome = {}

    def worker():
        try:
            outcome["value"] = asyncio.run(coro)
        except BaseException as exc:      # reported to the test, not swallowed
            outcome["error"] = exc

    thread = threading.Thread(target=worker, name="scenario", daemon=True)
    thread.start()
    thread.join(deadline)
    if thread.is_alive():
        raise AssertionError(
            f"the backend did not answer within {deadline} s: a request blocked the event loop")
    if "error" in outcome:
        raise outcome["error"]
    return outcome.get("value")
