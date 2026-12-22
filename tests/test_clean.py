"""The clean op: a title is left with only its Traditional Chinese (Mandarin) subtitle files.

Driven through `POST /jobs` and the real files under the fixture's media folder. A checker - the
self-hosted model or Jev - is only asked about a file the rules cannot place, and is faked here.
"""
import os

import pytest
import requests

import main
import subtitle_language
import translate_gemma
from conftest import FakeResponse, folder_view, jellyfin_subtitle_stream, titles_with_streams
from subtitle_files import subtitles_beside
from test_library import queue, run_all

TAIWAN = ("你到底在說什麼？", "我真的不知道他們去了哪裡。", "昨天晚上我在台北車站看到她。",
          "這件事跟你沒有關係，請你離開這裡。", "我們應該打電話給警察嗎？", "不行，那樣太危險了。")
SIMPLIFIED = ("你到底在说什么？", "我真的不知道他们去了哪里。", "昨天晚上我在车站看到她。",
              "这件事跟你没有关系，请你离开这里。", "我们应该打电话给警察吗？", "不行，那样太危险了。")
CANTONESE = ("你究竟講緊乜嘢呀？", "我真係唔知佢哋去咗邊度。", "琴晚我喺車站見到佢，佢話佢冇時間。",
             "呢件事同你冇關係，唔該你離開呢度。", "我哋應唔應該打電話報警呀？", "唔得，咁樣太危險嘞。")
HONG_KONG_WRITTEN = ("我坐的士去找你。", "你先去泊車，我在這裡等他們。", *TAIWAN)
RUSSIAN = ("Я не знаю, что ты имеешь в виду.", "Мы должны уйти отсюда прямо сейчас.",
           "Где ты был вчера вечером?") * 2
ENGLISH = ("I don't know what you mean.", "We have to leave right now.",
           "Where were you last night?") * 2


def srt(cues) -> str:
    return "\n".join(f"{n}\n00:00:{n:02d},000 --> 00:00:{n:02d},900\n{cue}\n"
                     for n, cue in enumerate(cues, start=1))


def put(library, name, cues, encoding="utf-8"):
    path = library.movie / name
    path.write_bytes(srt(cues).encode(encoding))
    return path


def clean(library, **body):
    answer = queue(library, op="clean", items=[{"kind": "movie", "id": "m1"}], **body)
    run_all()
    return answer


def rows(library, op="clean"):
    """(status, message) of every job of this op, oldest first."""
    found = [j for j in library.client.get("/jobs").json()["jobs"] if j["op"] == op]
    return [(j["status"], j["message"]) for j in sorted(found, key=lambda j: j["id"])]


def set_aside(library, name) -> bytes:
    root = os.path.join(os.path.dirname(main.DB_FILE), "removed_subtitles")
    with open(os.path.join(root, str(library.movie / name).lstrip("/")), "rb") as handle:
        return handle.read()


@pytest.fixture
def checker(monkeypatch):
    """The self-hosted model's reply to every language question, and the questions it was asked."""
    class Checker:
        reply = "ANSWER: hong_kong"
    fake = Checker()
    fake.asked = []

    async def send_prompt(prompt, model):
        fake.asked.append((model, prompt))
        return fake.reply
    monkeypatch.setattr(main.translate_gemma_client, "send_prompt", send_prompt)
    return fake


def test_only_the_traditional_subtitle_is_left(library, checker):
    put(library, "Arrival.zh-TW.srt", TAIWAN)
    simplified = put(library, "Arrival.zh-CN.srt", SIMPLIFIED).read_bytes()
    put(library, "Arrival.zh-HK.srt", CANTONESE)
    put(library, "Arrival.ru.srt", RUSSIAN, "cp1251")
    put(library, "Arrival.en.srt", ENGLISH)

    clean(library)

    assert folder_view(library.movie) == ["Arrival.mkv", "Arrival.zh-TW.srt"]
    [(status, message)] = rows(library)
    assert status == "done"
    for said in ("Arrival.zh-CN.srt (Simplified Chinese)", "Arrival.ru.srt (another language)",
                 "Arrival.zh-HK.srt (Hong Kong / Cantonese)", "kept Arrival.zh-TW.srt"):
        assert said in message
    assert checker.asked == [], "every file here is one the rules can place"
    assert set_aside(library, "Arrival.zh-CN.srt") == simplified
    assert any(c["path"] == "/Items/m1/Refresh" for c in library.http.calls)


def test_a_file_is_judged_by_its_text_and_not_its_name(library):
    put(library, "Arrival.chi.srt", TAIWAN, "big5")
    put(library, "Arrival.zh-TW.srt", SIMPLIFIED)

    clean(library)

    assert folder_view(library.movie) == ["Arrival.chi.srt", "Arrival.mkv"]


def test_a_title_with_no_traditional_subtitle_is_translated_first(library, llama):
    llama.answers = {line: TAIWAN[n] * 2 for n, line in enumerate(dict.fromkeys(ENGLISH))}
    put(library, "Arrival.en.srt", ENGLISH)
    put(library, "Arrival.zh-CN.srt", SIMPLIFIED)

    clean(library)

    assert [status for status, _ in rows(library, "translate")] == ["done"]
    first, second = rows(library)
    assert "queued a translation" in first[1]
    assert second[0] == "done"
    assert folder_view(library.movie) == ["Arrival.mkv", "Arrival.zh-TW.srt"]


def test_nothing_is_removed_when_that_translation_fails(library, llama):
    llama.status_code = 500
    put(library, "Arrival.en.srt", ENGLISH)
    put(library, "Arrival.zh-CN.srt", SIMPLIFIED)
    before = folder_view(library.movie)

    clean(library)

    assert folder_view(library.movie) == before
    assert len(rows(library)) == 2, "one more clean job after the translation, and no loop"
    assert rows(library)[1][0] == "failed"


def test_a_mislabelled_zh_tw_file_is_replaced_and_a_copy_kept(library, llama):
    llama.answers = {line: TAIWAN[n] * 2 for n, line in enumerate(dict.fromkeys(ENGLISH))}
    put(library, "Arrival.en.srt", ENGLISH)
    wrong = put(library, "Arrival.zh-TW.srt", SIMPLIFIED).read_bytes()

    clean(library)

    assert folder_view(library.movie) == ["Arrival.mkv", "Arrival.zh-TW.srt"]
    assert TAIWAN[0] in (library.movie / "Arrival.zh-TW.srt").read_text(encoding="utf-8")
    assert set_aside(library, "Arrival.zh-TW.srt") == wrong


def test_the_self_hosted_model_settles_what_the_rules_cannot(library, checker):
    put(library, "Arrival.zh-TW.srt", TAIWAN)
    put(library, "Arrival.zh.srt", HONG_KONG_WRITTEN)

    clean(library)

    [(model, prompt)] = checker.asked
    assert model == main.REVIEW_MODEL and "我坐的士去找你" in prompt
    assert "Arrival.zh.srt" not in folder_view(library.movie)


@pytest.mark.parametrize("reply", [None, "ANSWER: unsure", "It might be Cantonese.",
                                   "ANSWER: hong_kong\nANSWER: traditional_mandarin"])
def test_a_file_the_checker_cannot_place_is_kept_and_named(library, checker, reply):
    checker.reply = reply
    put(library, "Arrival.zh-TW.srt", TAIWAN)
    put(library, "Arrival.zh.srt", HONG_KONG_WRITTEN)

    clean(library)

    assert folder_view(library.movie) == ["Arrival.mkv", "Arrival.zh-TW.srt", "Arrival.zh.srt"]
    assert "left alone: Arrival.zh.srt" in rows(library)[0][1]


@pytest.mark.parametrize("name, cues", [("Arrival.forced.zh-TW.srt", TAIWAN),
                                        ("Arrival.zh-TW.srt", ["".join(TAIWAN)])])
def test_a_partial_traditional_subtitle_does_not_cost_the_title_its_english(library, llama, name, cues):
    llama.status_code = 500
    put(library, name, cues)
    put(library, "Arrival.en.srt", ENGLISH)

    clean(library)

    assert "Arrival.en.srt" in folder_view(library.movie)


def test_the_message_says_embedded_tracks_stay(library):
    put(library, "Arrival.zh-TW.srt", TAIWAN)
    titles_with_streams(library.http, "m1", jellyfin_subtitle_stream(None, lang="rus", external=False))

    clean(library)

    assert "2 subtitle tracks inside the video are not touched" in rows(library)[0][1]


def test_another_videos_subtitles_are_never_claimed():
    names = ["Movie.mkv", "Movie.Extended.mkv", "Movie.ru.srt", "Movie.Extended.ru.srt",
             "Movie 2.ru.srt", "Movie.zh.srt.partial", "Movie.srt", "Movie.fr.ASS"]
    assert subtitles_beside("/m/Movie.mkv", names) == ["/m/Movie.fr.ASS", "/m/Movie.ru.srt",
                                                       "/m/Movie.srt"]
    assert subtitles_beside("/m/Movie.Extended.mkv", names) == ["/m/Movie.Extended.ru.srt"]


def test_clean_is_refused_for_another_language(library):
    response = library.client.post("/jobs", json={"server": "jellyfin", "op": "clean", "lang": "ja",
                                                  "items": [{"kind": "movie", "id": "m1"}]})
    assert response.status_code == 400


# ---------- settings ----------

def test_jev_needs_a_key_and_the_key_is_never_answered(library):
    client = library.client
    assert client.get("/settings").json()["language_checker"] == "local"
    assert client.put("/settings", json={"language_checker": "jev"}).status_code == 400

    saved = client.put("/settings", json={"language_checker": "jev", "typesafe_api_key": "ts-secret"})

    assert saved.json()["language_checker"] == "jev" and saved.json()["typesafe_api_key_set"] is True
    assert "ts-secret" not in saved.text + client.get("/settings").text
    # Forgetting the key goes back to the self-hosted model.
    forgotten = client.put("/settings", json={"typesafe_api_key": ""}).json()
    assert (forgotten["language_checker"], forgotten["typesafe_api_key_set"]) == ("local", False)
    assert forgotten["local_parallel_requests"] == translate_gemma.DEFAULT_PARALLEL_REQUESTS


def test_translategemma_cannot_be_the_checker(library):
    assert library.client.put("/settings", json={"language_check_model": "translategemma-12b"}
                              ).status_code == 400


# ---------- Jev ----------

class FakeJev:
    def __init__(self, *answers):
        self.answers, self.calls = list(answers), []

    def post(self, url, json=None, headers=None, timeout=None):
        self.calls.append({"url": url, "json": json, "headers": headers})
        status, choice, probability = self.answers.pop(0)
        response = FakeResponse(status)
        response.json = lambda: {"model": "jev-1.16.0", "answers": {"language": {
            "type": "choice", "choice": choice, "confidence": probability,
            "probabilities": {choice: probability}}}}
        return response


def test_jev_is_asked_one_choice_question_with_the_saved_key(library, monkeypatch):
    jev = FakeJev((429, "", 0), (200, "hong_kong", 0.93))
    monkeypatch.setattr(subtitle_language.ask_jev, "__defaults__", (jev, lambda _s: None))
    library.client.put("/settings", json={"language_checker": "jev", "typesafe_api_key": "ts-secret"})
    put(library, "Arrival.zh-TW.srt", TAIWAN)
    put(library, "Arrival.zh.srt", HONG_KONG_WRITTEN)

    clean(library)

    assert len(jev.calls) == 2, "a 429 is asked again"
    call = jev.calls[-1]
    assert call["url"] == "https://api.typesafe.ai/v1/systemone"
    assert call["headers"]["Authorization"] == "Bearer ts-secret"
    question = call["json"]["questions"]["language"]
    assert question["type"] == "choice" and set(question["criteria"]) == set(subtitle_language.KIND_LABELS)
    assert "Arrival.zh.srt" not in folder_view(library.movie)


def test_jev_must_be_sure_enough():
    assert subtitle_language.ask_jev("x", "k", FakeJev((200, "other", 0.55))) is None
    assert subtitle_language.ask_jev("x", "k", FakeJev((200, "other", 0.95))) == "other"


def test_a_refused_key_is_said_in_words():
    with pytest.raises(subtitle_language.CheckerError, match="refused the API key"):
        subtitle_language.ask_jev("x", "bad", FakeJev((401, "", 0)))


def test_an_unreachable_jev_is_a_checker_error():
    class Down:
        def post(self, *args, **kwargs):
            raise requests.ConnectionError("no route")
    with pytest.raises(subtitle_language.CheckerError, match="could not be reached"):
        subtitle_language.ask_jev("x", "k", Down())
