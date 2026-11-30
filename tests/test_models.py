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
    assert lines(media / "Movie.ja.srt")[0] == (500, 1500, "ja: Hello")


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
    assert lines(media / "Movie.ja.srt")[0] == (500, 1500, "ja: Hello")


def test_a_reasoning_models_think_block_is_dropped(media, llama):
    llama.prefix = "<think>[0] not this\n[1] nor this</think>\n"
    (media / "Movie.en.srt").write_text(SAMPLE_SRT)

    run_process_movie(media, translator=main.Translator("llama-swap", "qwen3-14b"))

    assert [t for _, _, t in lines(media / "Movie.zh-TW.srt")] == ["zh-TW: Hello", "zh-TW: Goodbye"]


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
    assert lines(media / "Movie.ja.srt")[0] == (500, 1500, "ja: Hello")
