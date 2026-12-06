"""How many requests go to the local model at once, and how long one may take."""
import asyncio
import threading

import pytest
from fastapi.testclient import TestClient

import main
import translate_gemma
from conftest import FakeLlamaSwap

# conftest stubs asyncio.sleep in every test; this one yields to the loop.
_yield = asyncio.sleep


@pytest.fixture(autouse=True)
def restore_limit():
    yield
    asyncio.run(main.translate_gemma_client.parallel.set_limit(translate_gemma.DEFAULT_PARALLEL_REQUESTS))


def test_the_local_model_gets_four_requests_at_once_by_default():
    assert translate_gemma.DEFAULT_PARALLEL_REQUESTS == 4
    assert main.saved_parallel_requests() == 4
    assert TestClient(main.app).get("/settings").json()["local_parallel_requests"] == 4


def test_a_local_request_may_take_ten_minutes(monkeypatch):
    fake = FakeLlamaSwap()
    timeouts = []

    def post(url, headers=None, json=None, timeout=None):
        timeouts.append(timeout)
        return fake.post(url, headers=headers, json=json, timeout=timeout)
    monkeypatch.setattr(translate_gemma.requests, "post", post)

    asyncio.run(main.translate_gemma_client.translate("[0] Hello", model="qwen"))

    assert timeouts == [600]


def test_the_chosen_number_is_kept_across_a_restart():
    client = TestClient(main.app)
    assert client.put("/settings", json={"local_parallel_requests": 2}).json()["local_parallel_requests"] == 2
    assert main.translate_gemma_client.parallel.limit == 2
    # What startup reads back into the client after a restart.
    assert main.saved_parallel_requests() == 2


@pytest.mark.parametrize("value", [0, -1, 65])
def test_a_number_outside_1_to_64_is_refused(value):
    client = TestClient(main.app)
    assert client.put("/settings", json={"local_parallel_requests": value}).status_code == 422
    assert client.get("/settings").json()["local_parallel_requests"] == 4


def test_no_more_requests_than_chosen_are_in_flight_at_once(monkeypatch):
    fake = FakeLlamaSwap()
    lock = threading.Lock()
    in_flight = peak = 0
    release = threading.Event()

    def post(url, headers=None, json=None, timeout=None):
        nonlocal in_flight, peak
        with lock:
            in_flight += 1
            peak = max(peak, in_flight)
        release.wait(0.05)
        with lock:
            in_flight -= 1
        return fake.post(url, headers=headers, json=json, timeout=timeout)
    monkeypatch.setattr(translate_gemma.requests, "post", post)
    gemma = main.translate_gemma_client
    monkeypatch.setattr(gemma, "_min_interval", 0)

    async def run():
        await gemma.parallel.set_limit(3)
        return await asyncio.gather(*(gemma.translate(f"[{i}] Line {i}", model="qwen") for i in range(12)))

    replies = asyncio.run(run())

    assert all(replies) and len(fake.requests) == 12
    assert peak == 3


def test_raising_the_limit_lets_waiting_requests_start_at_once():
    limit = translate_gemma.RequestLimit(1)

    async def run():
        started = []
        hold = asyncio.Event()

        async def request(n):
            async with limit:
                started.append(n)
                await hold.wait()
        tasks = [asyncio.create_task(request(n)) for n in range(3)]
        for _ in range(5):
            await _yield(0)
        before = list(started)
        await limit.set_limit(3)
        for _ in range(5):
            await _yield(0)
        after = list(started)
        hold.set()
        await asyncio.gather(*tasks)
        return before, after

    before, after = asyncio.run(run())
    assert len(before) == 1 and len(after) == 3
