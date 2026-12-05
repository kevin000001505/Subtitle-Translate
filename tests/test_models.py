import asyncio

import pytest
import requests

import translate_gemma
from conftest import SAMPLE_SRT
from test_translate import lines, run_process_movie
import main


def test_a_non_translategemma_model_gets_a_chat_prompt_naming_the_language(media, llama):
    (media / "Movie.en.srt").write_text(SAMPLE_SRT)

    run_process_movie(media, target_lang="ja", translator=main.Translator("llama-swap", "qwen3-14b"))

    request = llama.requests[0]["json"]
    assert request["model"] == "qwen3-14b"
    assert "Japanese (ja)" in request["messages"][0]["content"]
    assert request["messages"][1]["content"].startswith("INPUT:\n[0] Hello")
    assert request["chat_template_kwargs"] == {"enable_thinking": False}
    assert lines(media / "Movie.(AI).ja.srt")[0] == (500, 1500, "ja: Hello")


def test_a_translategemma_model_gets_its_own_prompt_with_no_instructions(media, llama):
    (media / "Movie.en.srt").write_text(SAMPLE_SRT)

    run_process_movie(media, target_lang="ja", translator=main.Translator("llama-swap", "TranslateGemma-4B"))

    request = llama.requests[0]
    prompt = request["json"]["prompt"]
    assert request["url"].endswith("/v1/completions")
    assert prompt.startswith("<start_of_turn>user\nYou are a professional English (en) to Japanese (ja) translator.")
    assert prompt.endswith("into Japanese:\n\n\n[0] Hello\n[1] Goodbye<end_of_turn>\n<start_of_turn>model\n")
    assert "RULES" not in prompt and "CONTEXT" not in prompt
    assert request["json"]["stop"] == ["<end_of_turn>"]
    assert lines(media / "Movie.(AI).ja.srt")[0] == (500, 1500, "ja: Hello")


def test_a_reasoning_models_think_block_is_dropped(media, llama):
    llama.prefix = "<think>[0] not this\n[1] nor this</think>\n"
    (media / "Movie.en.srt").write_text(SAMPLE_SRT)

    run_process_movie(media, translator=main.Translator("llama-swap", "qwen3-14b"))

    assert [t for _, _, t in lines(media / "Movie.(AI).zh-TW.srt")] == ["zh-TW: Hello", "zh-TW: Goodbye"]


class FakeModelsHttp:
    def __init__(self, body=None, error=None):
        self.body, self.error, self.calls = body, error, []

    def get(self, url, headers=None, timeout=None):
        self.calls.append({"url": url, "headers": headers})
        if self.error:
            raise self.error

        class _Resp:
            def raise_for_status(_self):
                pass

            def json(_self):
                return self.body
        return _Resp()


LLAMA_SWAP_MODELS = {"object": "list", "data": [
    {"id": "qwen3-14b", "object": "model", "owned_by": "llama-swap", "status": {"value": "unloaded"}},
    {"id": "translategemma-4b", "object": "model", "name": "TranslateGemma 4B",
     "status": {"value": "loaded"}, "meta": {"llamaswap": {"type": "model", "aliases": ["tg"]}}},
    {"id": "tg", "object": "model", "status": {"value": "loaded"},
     "meta": {"llamaswap": {"type": "alias", "modelID": "translategemma-4b"}}},
]}


def test_models_are_listed_from_llama_swap_without_aliases():
    http = FakeModelsHttp(LLAMA_SWAP_MODELS)

    models = translate_gemma.list_models(http)

    assert http.calls[0]["url"] == "http://localhost:8080/v1/models"
    assert http.calls[0]["headers"]["Authorization"] == "Bearer random_key"
    assert models == [
        {"id": "qwen3-14b", "name": "qwen3-14b", "loaded": False},
        {"id": "translategemma-4b", "name": "TranslateGemma 4B", "loaded": True},
    ]


def test_an_unreachable_llama_swap_raises():
    with pytest.raises(requests.RequestException):
        translate_gemma.list_models(FakeModelsHttp(error=requests.ConnectionError("down")))


def test_a_base_url_that_ends_in_v1_still_asks_the_models_path_once(monkeypatch):
    monkeypatch.setattr(translate_gemma, "TRANSLATE_GEMMA_URL", "http://192.168.1.163:8080/v1")
    http = FakeModelsHttp(LLAMA_SWAP_MODELS)

    translate_gemma.list_models(http)

    assert http.calls[0]["url"] == "http://192.168.1.163:8080/v1/models"


def test_a_base_url_that_ends_in_v1_still_asks_the_chat_path_once(monkeypatch, llama):
    monkeypatch.setattr(translate_gemma, "TRANSLATE_GEMMA_URL", "http://192.168.1.163:8080/v1/")
    client = translate_gemma.TranslateGemmaClient()

    asyncio.run(client.translate("[0] Hello", model="qwen3-14b"))

    assert llama.requests[0]["url"] == "http://192.168.1.163:8080/v1/chat/completions"


def test_a_default_model_that_is_not_a_translate_model_gets_the_plain_prompt(media, llama):
    (media / "Movie.en.srt").write_text(SAMPLE_SRT)
    model = "Qwen3.8-Flash-Next-IQ3_XXS-Strata"

    run_process_movie(media, target_lang="ja", translator=main.Translator("llama-swap", model))

    assert isinstance(llama.requests[0]["json"]["messages"][0]["content"], str)
    assert lines(media / "Movie.(AI).ja.srt")[0] == (500, 1500, "ja: Hello")


# ---------- the prompts a translate job sends today, byte for byte ----------
#
# Production has no source language of its own (GLOSSARY: English source), so a
# job's prompt must stay exactly as it is while the client learns to be told one.
# Both prompts below are the bytes a job sent before the source language became a
# parameter; a reply that names a different language, or a prompt that names the
# source language differently, fails here.

TRANSLATEGEMMA_PROMPT_TODAY = (
    "<start_of_turn>user\n"
    "You are a professional English (en) to Traditional Chinese (Taiwan) (zh-TW) translator. "
    "Your goal is to accurately convey the meaning and nuances of the original English text "
    "while adhering to Traditional Chinese (Taiwan) grammar, vocabulary, and cultural "
    "sensitivities.\n"
    "Produce only the Traditional Chinese (Taiwan) translation, without any additional "
    "explanations or commentary. Please translate the following English text into "
    "Traditional Chinese (Taiwan):\n\n\n"
    "[0] Hello\n[1] Goodbye<end_of_turn>\n"
    "<start_of_turn>model\n"
)

CHAT_MESSAGES_TODAY = [
    {"role": "system", "content":
        "You translate English subtitles into Traditional Chinese (Taiwan) (zh-TW).\n\n"
        "CRITICAL RULES:\n"
        "1. Format MUST be: [ID] Translated Text (e.g., [0] Hello world)\n"
        "2. If the original has multiple lines, your output MUST have multiple lines too.\n"
        "3. Do not merge separate dialogue lines into one.\n"
        "4. Keep the [ID] numbers in the same order as the input.\n"
        "5. Do NOT add any extra text, explanations, or markdown formatting.\n"
        "6. Output ONLY the translated lines in [ID] format.\n"
        "7. Translate only the INPUT lines. PREVIOUS LINES are context.\n\n"
        "CONTEXT: The movie is about: Hello Goodbye...\n\n"},
    {"role": "user", "content": "INPUT:\n[0] Hello\n[1] Goodbye"},
]


def run_all():
    while asyncio.run(main.run_next_job()):
        pass


def queue(lib, **body):
    """Queue a translate job the way the library page does."""
    return lib.client.post("/jobs", json={"server": "jellyfin", **body}).json()


def test_a_translate_job_sends_the_translategemma_prompt_it_sends_today(library, llama):
    queue(library, items=[{"kind": "movie", "id": "m1"}])

    run_all()

    assert llama.requests[0]["json"]["prompt"] == TRANSLATEGEMMA_PROMPT_TODAY


def test_a_translate_job_sends_the_chat_messages_it_sends_today(library, llama):
    queue(library, model="qwen3-14b", items=[{"kind": "movie", "id": "m1"}])

    run_all()

    assert llama.requests[0]["json"]["messages"] == CHAT_MESSAGES_TODAY


# ---------- a caller that names the source language ----------
#
# Nothing in production names one: a translate job always has an English source.
# These drive the model client the way the benchmark path will, and read the
# prompt back from the request the llama-swap fake recorded.

def test_a_caller_can_name_the_source_language_of_a_translategemma_prompt(llama):
    client = translate_gemma.TranslateGemmaClient()

    asyncio.run(client.translate("[0] Kon'nichiwa", model="TranslateGemma-4B",
                                 target_lang="zh-TW", source_lang="ja"))

    prompt = llama.requests[0]["json"]["prompt"]
    assert prompt.startswith("<start_of_turn>user\nYou are a professional Japanese (ja) to "
                             "Traditional Chinese (Taiwan) (zh-TW) translator.")
    assert "the original Japanese text" in prompt
    assert "following Japanese text" in prompt
    assert "English" not in prompt


def test_a_caller_can_name_the_source_language_of_a_chat_prompt(llama):
    client = translate_gemma.TranslateGemmaClient()

    asyncio.run(client.translate("[0] Kon'nichiwa", model="qwen3-14b",
                                 target_lang="zh-TW", source_lang="ja"))

    system = llama.requests[0]["json"]["messages"][0]["content"]
    assert system.startswith("You translate Japanese subtitles into "
                             "Traditional Chinese (Taiwan) (zh-TW).")
    assert "English" not in system


def test_the_llama_swap_fake_answers_a_prompt_worded_unlike_the_production_one(llama):
    """The fake stands in for llama-swap for every model test, and a later
    benchmark sends chat models a single prompt of its own wording. It must
    answer in the language the request asks for, not only in the language the
    production phrasing names - and a word that merely holds a language code
    ("when", "enough") is a word, not a language."""
    answer = llama.post("http://llama:8080/v1/chat/completions", json={
        "model": "qwen3-14b",
        "messages": [{"role": "user", "content":
                      "Render these Japanese (ja) subtitle lines in Traditional Chinese "
                      "(Taiwan) (zh-TW), keeping every marker.\n"
                      "[0] Kon'nichiwa\n[1] Tell me when.\n[2] That's enough."}],
    })

    assert answer.json()["choices"][0]["message"]["content"] == (
        "[0] zh-TW: Kon'nichiwa\n[1] zh-TW: Tell me when.\n[2] zh-TW: That's enough.")


def test_a_line_that_holds_a_language_code_still_gets_the_target_language(library, llama):
    """A line of dialogue can hold a word that is also a language code ("en" in
    French), and a chat prompt repeats the dialogue in its context preview.
    Neither may change the language the request is answered in."""
    (library.movie / "Arrival.en.srt").write_text(
        "1\n00:00:01,000 --> 00:00:02,000\nAllons-y, en avant!\n")

    queue(library, model="qwen3-14b", items=[{"kind": "movie", "id": "m1"}])
    run_all()

    assert [t for _, _, t in lines(library.movie / "Arrival.(AI).zh-TW.srt")] == [
        "zh-TW: Allons-y, en avant!"]


def test_the_llama_swap_fake_says_so_when_a_prompt_names_no_language(llama):
    """What a prompt must carry for the fake to answer it: the target language's
    code. A prompt that carries none is told so, rather than answered in some
    language it did not ask for."""
    with pytest.raises(AssertionError, match="names no language"):
        llama.post("http://llama:8080/v1/chat/completions", json={
            "model": "qwen3-14b",
            "messages": [{"role": "user", "content": "Translate this:\n[0] Hello"}]})
