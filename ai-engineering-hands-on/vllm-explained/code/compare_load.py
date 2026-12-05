"""Same OpenAI-API load test against any server (vLLM :8000 or SGLang :30000).
usage: python compare_load.py PORT LABEL  -> prints + appends JSON line to compare_results.jsonl
Streams every request to measure TTFT; 64 concurrent users, the 64 cold-open prompts, 256 max tokens, greedy."""
import asyncio, json, sys, time, os
sys.path.insert(0, __file__.rsplit("/experiments/", 1)[0] + "/tools")
from cells import C
from openai import AsyncOpenAI
ns = {}; exec(C["prompts"], ns); prompts, MODEL = ns["prompts"], ns["MODEL"]
PORT, LABEL = sys.argv[1], sys.argv[2]
cl = AsyncOpenAI(base_url=f"http://localhost:{PORT}/v1", api_key="none")


async def ask(p, ignore_eos):
    t = time.time(); ttft = None; n = 0
    extra = {"ignore_eos": True, "min_tokens": 256} if ignore_eos else {}
    s = await cl.chat.completions.create(model=MODEL, max_tokens=256, temperature=0, stream=True,
                                         stream_options={"include_usage": True}, extra_body=extra,
                                         messages=[{"role": "user", "content": p}])
    async for ch in s:
        if ch.choices and ch.choices[0].delta.content and ttft is None: ttft = time.time() - t
        if ch.usage: n = ch.usage.completion_tokens
    return n, ttft, time.time() - t


async def main():
    await ask(prompts[0], False)                                  # warm-up
    res = {"label": LABEL}
    for users in [1, 8, 64]:
        for ie in [False, True]:
            t = time.time(); r = await asyncio.gather(*[ask(p, ie) for p in (prompts * 4)[:users]]); dt = time.time() - t
            n = sum(x[0] for x in r); ttfts = sorted(x[1] for x in r)
            k = f"u{users}{'_fixed256' if ie else ''}"
            res[k] = dict(tok_s=round(n / dt, 1), tokens=n, wall_s=round(dt, 2),
                          ttft_med_ms=round(1000 * ttfts[len(ttfts) // 2]), ttft_max_ms=round(1000 * ttfts[-1]))
            print(LABEL, k, res[k], flush=True)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "compare_results.jsonl"), "a") as f:
        f.write(json.dumps(res) + "\n")

asyncio.run(main())
