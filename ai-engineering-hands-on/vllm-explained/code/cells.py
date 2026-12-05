"""vLLM walkthrough notebook (free Colab T4), cell by cell: exactly what viewers see typed in Colab.
Dry-run locally with experiments/run_local.py (it applies T4-like settings: scaled memory, TRITON_ATTN).
Order + reasons: experiments/DRYRUN.md."""
C = {}

# ---------------------------------------------------------------- setup
C["gpu"] = '''!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader'''

C["install"] = '''%time !uv pip install -q --system vllm
import vllm; print("vllm", vllm.__version__)'''
# -> then Runtime > Restart session (pip replaces torch)

# ---------------------------------------------------------------- 1. the cold open: HF vs vLLM
C["prompts"] = '''MODEL = "Qwen/Qwen2.5-1.5B-Instruct"           # 1.5 B parameters, 3 GB in fp16
topics = ["black holes", "photosynthesis", "the stock market", "vaccines", "blockchains", "volcanoes",
          "the immune system", "inflation", "neural networks", "plate tectonics", "jet engines", "DNA",
          "climate change", "the internet", "electric cars", "the Roman Empire", "quantum computers",
          "earthquakes", "antibiotics", "solar panels", "GPS", "the human heart", "compound interest",
          "rainbows", "nuclear fusion", "the printing press", "coral reefs", "3D printing", "sleep",
          "the Moon landing", "batteries", "evolution", "tsunamis", "the Silk Road", "encryption",
          "gravity", "honey bees", "the French Revolution", "wind turbines", "glaciers", "microchips",
          "the placebo effect", "democracy", "ocean tides", "radar", "the Big Bang", "fermentation",
          "hurricanes", "the stomach", "airplanes", "magnets", "the water cycle", "dinosaurs",
          "lasers", "credit scores", "the eye", "recycling", "satellites", "caffeine", "bridges",
          "the periodic table", "deserts", "memory in the brain", "superconductors"]
prompts = [f"Explain {t} to a curious teenager in one paragraph." for t in topics]
import os; os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"   # use vLLM's own sampler (safe on the T4)
messages = [[{"role": "user", "content": p}] for p in prompts]
print(len(prompts), "prompts, e.g.:", prompts[0])'''

C["hf"] = '''import time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16).to("cuda")   # T4: fp16, no bf16

def hf_generate(batch):                       # greedy, up to 256 new tokens; returns tokens generated
    text = [tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False) for m in batch]
    enc = tok(text, return_tensors="pt", padding=True).to("cuda")
    out = model.generate(**enc, max_new_tokens=256, do_sample=False)
    return int((out[:, enc.input_ids.shape[1]:] != tok.pad_token_id).sum())

hf_generate(messages[:1])                     # warm-up
t = time.time(); n = sum(hf_generate([m]) for m in messages[:8]); dt = time.time() - t
hf_one = n / dt
print(f">>> transformers, one request at a time: {hf_one:6.0f} tok/s  ({n} tokens in {dt:.1f} s)")
t = time.time(); n = sum(hf_generate(messages[i:i+16]) for i in range(0, 64, 16)); dt = time.time() - t
hf_batch = n / dt
print(f">>> transformers, batches of 16:         {hf_batch:6.0f} tok/s  ({n} tokens in {dt:.1f} s)")
del model; torch.cuda.empty_cache()           # free the GPU for vLLM'''

C["vllm"] = '''from vllm import LLM, SamplingParams

llm = LLM(MODEL, dtype="half", max_model_len=4096)       # loads weights, reserves the KV cache, captures CUDA graphs
params = SamplingParams(temperature=0, max_tokens=256)    # same settings as above

t = time.time(); outs = llm.chat(messages, params, use_tqdm=False); dt = time.time() - t
n = sum(len(o.outputs[0].token_ids) for o in outs)
print(f">>> vLLM, all 64 at once: {n/dt:6.0f} tok/s  ({n} tokens in {dt:.1f} s)")
print(f">>> {n/dt/hf_one:.0f}x one-at-a-time transformers, {n/dt/hf_batch:.1f}x batched transformers")
print(outs[0].outputs[0].text[:200])'''

# ---------------------------------------------------------------- 2. what vLLM did at start-up
C["startup"] = '''%%writefile kv.py
import sys
from vllm import LLM
if __name__ == "__main__":                           # vLLM starts its engine in a child process
    LLM("Qwen/Qwen2.5-1.5B-Instruct", dtype="half",
        gpu_memory_utilization=float(sys.argv[1]),   # share of GPU memory vLLM may use (weights + KV cache + work space)
        max_model_len=int(sys.argv[2]))              # longest request (prompt + answer) it must handle'''

C["startup_run"] = '''import gc; del llm; gc.collect(); torch.cuda.empty_cache()   # one engine at a time
!for args in "1.0 32768" "0.5 32768" "1.0 4096"; do echo "--- gpu_memory_utilization, max_model_len = $args"; \\
   python kv.py $args 2>&1 | grep -oE "Model loading took.*GiB|GPU KV cache size.*|Maximum concurrency.*|Graph capturing finished.*|Extended KV cache to.*|caps this instance.*"; done'''

# ---------------------------------------------------------------- 3. the OpenAI-compatible server
C["serve"] = '''!nohup vllm serve Qwen/Qwen2.5-1.5B-Instruct --dtype half --max-model-len 4096 \\
       --enable-auto-tool-choice --tool-call-parser hermes > server.log 2>&1 & echo $! > server.pid
!until curl -sf localhost:8000/health > /dev/null; do sleep 2; kill -0 $(cat server.pid) 2>/dev/null || break; done; tail -n 2 server.log'''

C["curl"] = '''!curl -s localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{ \\
  "model": "Qwen/Qwen2.5-1.5B-Instruct", "max_tokens": 60, \\
  "messages": [{"role": "user", "content": "Write a haiku about a busy GPU."}]}' | python -m json.tool | head -n 12'''

C["client"] = '''from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")    # same client you would use for OpenAI

stream = client.chat.completions.create(model=MODEL, stream=True, max_tokens=120,
    messages=[{"role": "user", "content": "Give me three tips for writing clean Python code."}])
for chunk in stream:                                                     # tokens arrive as they are generated
    print(chunk.choices[0].delta.content or "", end="", flush=True)'''

C["load"] = '''import asyncio, time
from openai import AsyncOpenAI
aclient = AsyncOpenAI(base_url="http://localhost:8000/v1", api_key="none")

async def ask(p):                                  # one user: send a request, wait for the full answer
    t = time.time()
    r = await aclient.chat.completions.create(model=MODEL, max_tokens=256, temperature=0,
                                              messages=[{"role": "user", "content": p}])
    return r.usage.completion_tokens, time.time() - t

for users in [1, 8, 64]:                           # 1, 8, then 64 users at the same time
    t = time.time(); res = await asyncio.gather(*[ask(p) for p in prompts[:users]]); dt = time.time() - t
    n = sum(r[0] for r in res)
    print(f">>> {users:2} users: {n/dt:6.0f} tok/s in total, {n/users/max(r[1] for r in res):4.0f} tok/s each, all done in {dt:4.1f} s")'''

C["json"] = '''from pydantic import BaseModel
class City(BaseModel):
    name: str
    country: str
    population_millions: float

r = client.chat.completions.create(model=MODEL, temperature=0, max_tokens=100,
    messages=[{"role": "user", "content": "Tell me about Tokyo."}],
    response_format={"type": "json_schema",                       # the server forces this exact shape
                     "json_schema": {"name": "city", "schema": City.model_json_schema()}})
print(r.choices[0].message.content)
print(City.model_validate_json(r.choices[0].message.content))'''

C["tools"] = '''weather = {"type": "function", "function": {"name": "get_weather",
           "description": "Current weather in a city",
           "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
r = client.chat.completions.create(model=MODEL, tools=[weather], temperature=0,
    messages=[{"role": "user", "content": "Do I need an umbrella in Paris today?"}])
call = r.choices[0].message.tool_calls[0].function
print(">>> the model asks to call:", call.name, call.arguments)'''

C["race"] = '''async def race(port, users=64):         # the same test for any OpenAI-compatible server
    c = AsyncOpenAI(base_url=f"http://localhost:{port}/v1", api_key="none")
    async def one(p):                              # stream one answer of exactly 256 tokens, note the first-token time
        t = time.time(); first = None
        s = await c.chat.completions.create(model=MODEL, max_tokens=256, temperature=0, stream=True,
                extra_body={"ignore_eos": True}, messages=[{"role": "user", "content": p}])
        async for ch in s:
            if first is None and ch.choices and ch.choices[0].delta.content: first = time.time() - t
        return first
    best = (0, 0)
    for _ in range(2):                             # two rounds, keep the faster one (the first also warms up)
        t = time.time(); ttft = sorted(await asyncio.gather(*[one(p) for p in prompts[:users]])); dt = time.time() - t
        best = max(best, (users * 256 / dt, ttft[users // 2] * 1000))
    return best

tps, ttft = await race(8000)
print(f">>> vLLM:   {tps:6.0f} tok/s with 64 users, median time to first token {ttft:4.0f} ms")'''

C["bench"] = '''!vllm bench serve --model Qwen/Qwen2.5-1.5B-Instruct --dataset-name random \\
     --random-input-len 512 --random-output-len 128 --num-prompts 200 --max-concurrency 32 2>&1 | tail -n 24'''

C["stop"] = '''!kill $(cat server.pid); sleep 5; nvidia-smi --query-gpu=memory.used --format=csv,noheader'''

# ---------------------------------------------------------------- 4. the knobs, measured (offline engine)
C["knobs_setup"] = '''import gc, time, torch
from vllm import LLM, SamplingParams

def make_llm(model=MODEL, max_model_len=4096, **knobs):     # a fresh engine with some knobs changed
    return LLM(model, dtype="half", max_model_len=max_model_len, **knobs)

def free(llm):                                 # give the GPU memory back before the next engine
    llm.llm_engine.engine_core.shutdown(); del llm; gc.collect(); torch.cuda.empty_cache()

def speed(llm, prompts, **sp):                 # generate, return (tokens per second, outputs)
    t = time.time(); outs = llm.generate(prompts, SamplingParams(temperature=0, **sp), use_tqdm=False)
    return sum(len(o.outputs[0].token_ids) for o in outs) / (time.time() - t), outs'''

C["seqs"] = '''many = [f"Request {i}: explain how a car engine works, step by step." for i in range(256)]
for seqs in [8, 64, 256]:                      # how many requests may run in the same batch
    llm = make_llm(max_num_seqs=seqs)
    tps, _ = speed(llm, many, max_tokens=64, ignore_eos=True)
    print(f">>> max_num_seqs={seqs:3}: {tps:6.0f} tok/s"); free(llm)'''

C["prefix"] = '''manual = "Here is a long manual:\\n" + " The KV cache stores keys and values for every past token." * 180
questions = [manual + f"\\nQuestion {i}: summarize it in one sentence." for i in range(32)]
for on in [False, True]:                       # 32 requests that share a ~2,000-token start
    llm = make_llm(enable_prefix_caching=on)
    speed(llm, questions[:1], max_tokens=16)     # first request (stores the shared start if ON)
    t = time.time(); speed(llm, questions[1:], max_tokens=16)
    print(f">>> prefix caching {'ON ' if on else 'OFF'}: 31 requests in {time.time()-t:5.2f} s"); free(llm)'''

C["graphs"] = '''one = ["Write a short story about a robot who learns to paint."]
for eager in [True, False]:                    # eager = launch every GPU kernel from Python, one by one
    t = time.time(); llm = make_llm(enforce_eager=eager); start = time.time() - t
    tps, _ = speed(llm, one, max_tokens=256, ignore_eos=True)
    print(f">>> enforce_eager={eager!s:5}: {tps:5.1f} tok/s for one user  (start-up {start:.0f} s)"); free(llm)'''

C["spec"] = '''import inspect, textwrap
code = inspect.getsource(textwrap.TextWrapper)           # 350 lines of real Python
task = [[{"role": "user", "content": "Rename the variable `chunks` to `pieces` everywhere "
          "in this code and return the full code:\\n\\n" + code}]]
for spec in [None, {"method": "ngram", "num_speculative_tokens": 8, "prompt_lookup_max": 4}]:
    llm = make_llm(max_model_len=8192, speculative_config=spec)    # ngram = guess the next tokens by copying from the prompt
    t = time.time(); out = llm.chat(task, SamplingParams(temperature=0, max_tokens=1000), use_tqdm=False)[0].outputs[0]
    print(f">>> speculative={'ngram' if spec else 'off  '}: {len(out.token_ids)/(time.time()-t):5.1f} tok/s")
    if spec: print(">>> identical output:", out.text == plain)
    plain = out.text; free(llm)'''

C["kvdtype"] = '''for kv in ["auto", "int8_per_token_head", "fp8"]:           # 16-bit vs 8-bit KV cache
    try:
        llm = make_llm(kv_cache_dtype=kv, kv_cache_memory_bytes=4 * 2**30)
        c = llm.llm_engine.vllm_config.cache_config
        print(f">>> {kv:>19}: {c.num_gpu_blocks * c.block_size:,} tokens fit in 4 GiB"); free(llm)
    except Exception as e:
        print(f">>> {kv:>19}: {str(e)[:110]}")'''

C["awq"] = '''llm = LLM("Qwen/Qwen2.5-7B-Instruct-AWQ", dtype="half", max_model_len=4096)   # 7 B params in 4-bit: ~5.5 GB
tps, outs = speed(llm, prompts, max_tokens=256)
print(f">>> 7B model, 4-bit AWQ: {tps:.0f} tok/s for 64 prompts   (in fp16 it would need ~15 GB: more than the T4 has)")
print(outs[0].outputs[0].text[:200]); free(llm)'''

# ---------------------------------------------------------------- 5. SGLang
C["sgl_install"] = '''%time !uv venv -q --python 3.12 /content/sgl && uv pip install -q --python /content/sgl/bin/python sglang
!/content/sgl/bin/python -c "import sglang; print('sglang', sglang.__version__)"   # its own Python: no clash with vLLM'''

C["sgl_serve"] = '''!PATH=/content/sgl/bin:$PATH nohup python -m sglang.launch_server --model-path Qwen/Qwen2.5-1.5B-Instruct \\
       --dtype float16 --context-length 4096 --attention-backend triton --cuda-graph-max-bs-decode 256 \\
       --port 30000 > sglang.log 2>&1 & echo $! > sglang.pid
!until curl -sf localhost:30000/health > /dev/null; do sleep 2; kill -0 $(cat sglang.pid) 2>/dev/null || break; done
!grep -E "KV Cache is allocated|fired up" sglang.log | cut -c 23-'''

C["sgl_race"] = '''tps, ttft = await race(30000)                     # SGLang, same model, same test
print(f">>> SGLang: {tps:6.0f} tok/s with 64 users, median time to first token {ttft:4.0f} ms")
!kill $(cat sglang.pid)'''

# Recommended capture order (reasons: experiments/DRYRUN.md). Restart the session after "install".
# Optional/dropped: "kvdtype" (already in the llm-inference video), "tools" (keep only if time allows).
ORDER = ["gpu", "install",                                   # -> Runtime > Restart session
         "prompts", "hf", "vllm",                            # cold open: same model, same free GPU
         "startup", "startup_run",                           # what vLLM did at start-up (KV cache, concurrency)
         "serve", "curl", "client", "load", "json", "tools", "bench", "race", "stop",
         "knobs_setup", "seqs", "prefix", "graphs", "spec", "awq",
         "sgl_install", "sgl_serve", "sgl_race"]
