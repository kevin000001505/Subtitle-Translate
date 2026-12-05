import asyncio

import pysubs2

import main


def peak_in_flight(monkeypatch, translator, chunks=6, local_answers=True):
    """Send `chunks` chunks at once and return the most requests each backend
    had in flight together: {"local": n, "gemini": n}."""
    in_flight = {"local": 0, "gemini": 0}
    peak = {"local": 0, "gemini": 0}

    async def answer(kind, reply):
        in_flight[kind] += 1
        peak[kind] = max(peak[kind], in_flight[kind])
        # The autouse fixture makes asyncio.sleep return at once; this yields to
        # the loop for some passes, so the other chunks can start meanwhile.
        # Gemini takes longer, so fallbacks begun one local answer apart overlap.
        for _ in range(3 if kind == "local" else 20):
            done = asyncio.get_running_loop().create_future()
            asyncio.get_running_loop().call_soon(done.set_result, None)
            await done
        in_flight[kind] -= 1
        return reply

    async def local(batch_text, *args, **kwargs):
        return await answer("local", batch_text if local_answers else None)

    async def gemini(prompt, model, index, temperature=None):
        return await answer("gemini", f"[{index}] ok")

    monkeypatch.setattr(main, "generate_with_llama_swap", local)
    monkeypatch.setattr(main, "generate_with_gemini", gemini)
    monkeypatch.setattr(main, "client", object())

    async def run():
        progress = {"completed": 0}
        line = pysubs2.SSAEvent(start=0, end=1000, text="Hello")
        await asyncio.gather(*(main.process_single_chunk(i, [(i, line)], "", chunks, progress,
                                                         translator, "zh-TW")
                               for i in range(chunks)))

    asyncio.run(run())
    return peak


def test_a_local_model_is_sent_one_request_at_a_time(monkeypatch):
    monkeypatch.setattr(main, "LOCAL_CONCURRENCY", 1)
    peak = peak_in_flight(monkeypatch, main.Translator(backend="llama-swap", model="gemma"))
    assert peak["local"] == 1


def test_gemini_is_sent_requests_together(monkeypatch):
    monkeypatch.setattr(main, "GEMINI_CONCURRENCY", 4)
    peak = peak_in_flight(monkeypatch, main.Translator(backend="gemini", model="gemini-x"))
    assert peak["gemini"] == 4


def test_a_gemini_fallback_is_not_held_to_the_local_limit(monkeypatch):
    monkeypatch.setattr(main, "LOCAL_CONCURRENCY", 1)
    monkeypatch.setattr(main, "GEMINI_CONCURRENCY", 4)
    translator = main.Translator(backend="llama-swap", model="gemma", gemini_fallback=True)
    peak = peak_in_flight(monkeypatch, translator, local_answers=False)
    assert peak["local"] == 1 and peak["gemini"] > 1
