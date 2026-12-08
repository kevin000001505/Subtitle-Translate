import os
import time
import asyncio
import logging
import re
import requests

from subtitle_files import SOURCE_LANG, language_name

logger = logging.getLogger("SubtitleAPI")

TRANSLATE_GEMMA_MODEL = os.getenv("TRANSLATE_GEMMA_MODEL", "translatemgemma")
TRANSLATE_GEMMA_URL = os.getenv("TRANSLATE_GEMMA_URL", "http://localhost:8080")
TRANSLATE_GEMMA_API_KEY = os.getenv("TRANSLATE_GEMMA_API_KEY", "random_key")


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)

# What every request this service sends asks of a model. A benchmark run records the
# temperature it used (issue #65) and must record this one: the figures come from
# sampled output, so two models a hair apart are not ranked by it.
TEMPERATURE = 0.2
MAX_TOKENS = 4096

# How long one request to the local model may take. A local model answers a long
# paragraph slowly, and a request waiting behind others in llama-server's slots
# counts its wait too, so this is far longer than a hosted API needs. Gemini keeps
# its own client's timeout.
LOCAL_TIMEOUT_SECONDS = float(os.getenv("LOCAL_TIMEOUT_SECONDS", "600"))
# How many requests may be in flight to the local model at once, across every job
# and benchmark. Too many at once can crash llama-server, so it starts low; the page
# changes it while the app runs (main.py keeps the choice).
DEFAULT_PARALLEL_REQUESTS = max(1, int(os.getenv("LOCAL_PARALLEL_REQUESTS", "4")))


def uses_translategemma_prompt(model: str) -> bool:
    """TranslateGemma gets its own fixed prompt (translategemma_prompt); every
    other model gets a plain chat prompt. TranslateGemma builds
    carry "translate" and "gemma" in their name, which covers the usual
    default (translatemgemma). A default that names another model, such as a
    Qwen build, gets the plain chat prompt."""
    name = model.lower()
    return "translate" in name and "gemma" in name


def translategemma_prompt(text: str, source_lang: str, target_lang: str) -> str:
    """The prompt TranslateGemma's chat template builds for one text, written
    out by hand and sent to /v1/completions. The template reads
    source_lang_code and target_lang_code from the message, fields outside
    the OpenAI format that llama-server's chat endpoint may drop. The template takes no
    instructions or context: everything in text is translated. llama-server
    adds <bos> itself."""
    source, target = language_name(source_lang), language_name(target_lang)
    return (
        "<start_of_turn>user\n"
        f"You are a professional {source} ({source_lang}) to {target} ({target_lang}) translator. "
        f"Your goal is to accurately convey the meaning and nuances of the original {source} text "
        f"while adhering to {target} grammar, vocabulary, and cultural sensitivities.\n"
        f"Produce only the {target} translation, without any additional explanations or commentary. "
        f"Please translate the following {source} text into {target}:\n\n\n"
        f"{text.strip()}<end_of_turn>\n"
        "<start_of_turn>model\n"
    )


def base_url() -> str:
    """llama-swap's OpenAI-compatible root, with any trailing /v1 removed.

    An operator who copies the URL from Open WebUI writes it with /v1 at the
    end. The requests below add /v1/models and /v1/chat/completions
    themselves, so such a base asks llama-swap for /v1/v1/models, and
    llama-swap answers 404."""
    url = TRANSLATE_GEMMA_URL.rstrip("/")
    if url.endswith("/v1"):
        url = url[: -len("/v1")].rstrip("/")
    return url


def models_url() -> str:
    """The exact URL list_models asks for. main.py names it in its error."""
    return f"{base_url()}/v1/models"


def list_models(http=requests) -> list[dict]:
    """The models llama-swap serves, from its OpenAI-compatible
    GET /v1/models (the list Open WebUI reads). Alias entries are left out so
    each model appears once. Raises requests.RequestException when llama-swap
    does not answer."""
    response = http.get(models_url(),
                        headers={"Authorization": f"Bearer {TRANSLATE_GEMMA_API_KEY}"}, timeout=5)
    response.raise_for_status()
    models = []
    for record in response.json().get("data", []):
        llamaswap = (record.get("meta") or {}).get("llamaswap") or {}
        if llamaswap.get("type") == "alias":
            continue
        models.append({
            "id": record["id"],
            "name": record.get("name") or record["id"],
            "loaded": (record.get("status") or {}).get("value") == "loaded",
        })
    return sorted(models, key=lambda m: m["name"].lower())


class RequestLimit:
    """At most `limit` requests in flight at once. The limit can change while
    requests are in flight or waiting: a lower one lets no new request start until
    enough have finished, a higher one lets waiting requests start at once."""

    def __init__(self, limit: int):
        self._limit = limit
        self._active = 0
        self._changed: asyncio.Condition | None = None
        self._loop = None

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def active(self) -> int:
        return self._active

    def _condition(self) -> asyncio.Condition:
        # Made inside the event loop that serves the requests: a condition is
        # bound to the loop it first waits in.
        loop = asyncio.get_running_loop()
        if self._changed is None or self._loop is not loop:
            self._changed, self._loop = asyncio.Condition(), loop
        return self._changed

    async def set_limit(self, limit: int) -> None:
        changed = self._condition()
        async with changed:
            self._limit = limit
            changed.notify_all()

    async def __aenter__(self):
        changed = self._condition()
        async with changed:
            await changed.wait_for(lambda: self._active < self._limit)
            self._active += 1
        return self

    async def __aexit__(self, *exc):
        changed = self._condition()
        async with changed:
            self._active -= 1
            changed.notify_all()


class TranslateGemmaClient:
    def __init__(self):
        self.base_url = base_url()
        self.api_key = TRANSLATE_GEMMA_API_KEY
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        self._last_request_time = 0.0
        self._min_interval = 0.1  # 100ms between requests to avoid overwhelming local server
        self._rate_lock = asyncio.Lock()
        self.parallel = RequestLimit(DEFAULT_PARALLEL_REQUESTS)

    def _translate_request(self, batch_text: str, context_text: str, model: str,
                           target_lang: str, previous_text: str,
                           source_lang: str) -> tuple[str, dict]:
        if uses_translategemma_prompt(model):
            # No context lines: the template has no way to mark them as context, so
            # they were translated as material and the model lost track of which
            # [ID] each line belonged to - text from them landed on the paragraph's
            # own cues. Sent one paragraph at a time (main.request_chunks), it keeps
            # every line on its own cue.
            url = f"{self.base_url}/v1/completions"
            payload = {
                "model": model,
                "prompt": translategemma_prompt(batch_text, source_lang, target_lang),
                "temperature": TEMPERATURE,
                "max_tokens": MAX_TOKENS,
                "stop": ["<end_of_turn>"],
            }
            return url, payload
        url = f"{self.base_url}/v1/chat/completions"
        instructions = (
            "CRITICAL RULES:\n"
            "1. Format MUST be: [ID] Translated Text (e.g., [0] Hello world)\n"
            "2. If the original has multiple lines, your output MUST have multiple lines too.\n"
            "3. Do not merge separate dialogue lines into one.\n"
            "4. Keep the [ID] numbers in the same order as the input.\n"
            "5. Do NOT add any extra text, explanations, or markdown formatting.\n"
            "6. Output ONLY the translated lines in [ID] format.\n"
            "7. Translate only the INPUT lines. PREVIOUS LINES are context.\n\n"
        )
        if context_text:
            instructions += f"CONTEXT: The movie is about: {context_text[:2000]}...\n\n"
        previous = (f"PREVIOUS LINES (context only, do not translate):\n{previous_text}\n\n"
                    if previous_text else "")
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": (
                    f"You translate {language_name(source_lang)} subtitles into "
                    f"{language_name(target_lang)} "
                    f"({target_lang}).\n\n{instructions}")},
                {"role": "user", "content": f"{previous}INPUT:\n{batch_text}"},
            ],
            "temperature": TEMPERATURE,
            "max_tokens": MAX_TOKENS,
            # Qwen-style models think aloud unless told not to.
            "chat_template_kwargs": {"enable_thinking": False},
        }
        return url, payload

    def _prompt_request(self, prompt: str, model: str) -> tuple[str, dict]:
        return f"{self.base_url}/v1/chat/completions", {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": TEMPERATURE,
            "max_tokens": MAX_TOKENS,
            # Qwen-style models think aloud unless told not to.
            "chat_template_kwargs": {"enable_thinking": False},
        }

    async def translate(self, batch_text: str, context_text: str = "", model: str = TRANSLATE_GEMMA_MODEL,
                        target_lang: str = "zh-TW", previous_text: str = "",
                        source_lang: str = SOURCE_LANG) -> str | None:
        """Translate batch_text (`[ID] text` lines). previous_text holds the
        `[ID] text` lines just before it, sent as context; a reply may
        translate them too, and the caller drops IDs outside the batch.

        source_lang is the language batch_text is written in, named in the
        prompt each branch builds. It defaults to SOURCE_LANG, the first source
        language (GLOSSARY: Source language), so a caller translating English
        need not name it; a caller holding a source subtitle in another language
        must pass that language, or the model is told Japanese cues are
        English."""
        reply, _ = await self.translate_counted(batch_text, context_text, model,
                                                target_lang, previous_text, source_lang)
        return reply

    async def translate_counted(self, batch_text: str, context_text: str = "",
                                model: str = TRANSLATE_GEMMA_MODEL,
                                target_lang: str = "zh-TW", previous_text: str = "",
                                source_lang: str = SOURCE_LANG) -> tuple[str | None, int]:
        """Same as translate(), also reporting how many retries were consumed."""
        url, payload = self._translate_request(batch_text, context_text, model,
                                               target_lang, previous_text, source_lang)
        return await self._post_counted(url, payload)

    async def send_prompt(self, prompt: str, model: str) -> str | None:
        """Send a ready-made prompt to a chat model and return its reply.

        A benchmark run assembles one prompt for every model it compares (issue #65)
        and needs that exact text sent; translate() builds a prompt of its own
        instead, so it cannot carry one. The prompt goes as the whole of a single
        user message, so what the model reads is the prompt and nothing else."""
        reply, _ = await self.send_prompt_counted(prompt, model)
        return reply

    async def send_prompt_counted(self, prompt: str, model: str) -> tuple[str | None, int]:
        """Same as send_prompt(), also reporting how many retries were consumed."""
        url, payload = self._prompt_request(prompt, model)
        return await self._post_counted(url, payload)

    async def _post(self, url: str, payload: dict) -> str | None:
        """Ask llama-swap once, retrying twice, and answer with the reply text or
        None. A reasoning model's <think> block is dropped."""
        reply, _ = await self._post_counted(url, payload)
        return reply

    async def _post_counted(self, url: str, payload: dict) -> tuple[str | None, int]:
        """Ask llama-swap once, retrying twice, and return (reply_or_None, retries_used).
        A reasoning model's <think> block is dropped."""
        for attempt in range(3):
            try:
                # A slot is held only while the request is out, not over the
                # back-off between attempts.
                async with self.parallel:
                    # Rate limiting — serialize the pre-call wait across coroutines
                    async with self._rate_lock:
                        elapsed = time.time() - self._last_request_time
                        if elapsed < self._min_interval:
                            await asyncio.sleep(self._min_interval - elapsed)
                        self._last_request_time = time.time()

                    response = await asyncio.to_thread(
                        requests.post, url,
                        headers=self.headers, json=payload, timeout=LOCAL_TIMEOUT_SECONDS,
                    )

                if response.status_code != 200:
                    logger.warning(f"TranslateGemma error: {response.status_code} - {response.text[:200]}")
                    if attempt == 2:
                        return None, attempt
                    await asyncio.sleep((attempt + 1) * 2)
                    continue

                choice = response.json()["choices"][0]
                content = choice["text"] if "prompt" in payload else choice["message"]["content"]
                return _THINK_RE.sub("", content).strip(), attempt

            except Exception as e:
                logger.warning(f"TranslateGemma request failed (attempt {attempt + 1}): {e}")
                if attempt == 2:
                    return None, attempt
                await asyncio.sleep((attempt + 1) * 2)
