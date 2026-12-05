"""LLM inference notebook (free Colab T4), cell by cell: what viewers see typed in Colab. Dry-run locally first with assets/simulate.py."""
C = {}

C["gpu"] = '''!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
import torch, transformers
print("torch", torch.__version__, "| transformers", transformers.__version__)'''

C["setup"] = '''import time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16).to("cuda").eval()

def timed(f, repeat=1):                # run f() and return (result, seconds), waiting for the GPU;
    best = 1e9                         # with repeat > 1 keep the fastest run (the free T4's clock varies)
    for _ in range(repeat):
        torch.cuda.synchronize(); t = time.time(); out = f()
        torch.cuda.synchronize(); best = min(best, time.time() - t)
    return out, best

def random_prompt(n):                  # n random tokens: for speed, the content doesn't matter
    return torch.randint(1000, 20000, (1, n), device="cuda")

def gen(ids, n, **kw):                 # greedy generation of exactly n new tokens
    return model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=n,
                          min_new_tokens=n, do_sample=False, **kw)

gen(random_prompt(16), 8)              # warm-up
print(f"{sum(p.numel() for p in model.parameters())/1e9:.2f} B parameters, fp16 =",
      f"{torch.cuda.memory_allocated()/2**30:.2f} GiB on the GPU")'''

C["kvsize"] = '''cfg = model.config
layers, kv_heads = cfg.num_hidden_layers, cfg.num_key_value_heads
head_dim = cfg.hidden_size // cfg.num_attention_heads
per_token = 2 * layers * kv_heads * head_dim * 2     # K and V, x layers x heads x dim, x 2 bytes (fp16)
print(f"{layers} layers x {kv_heads} KV heads x {head_dim} dims -> {per_token:,} bytes per token")
with torch.no_grad(): model(random_prompt(4096), logits_to_keep=1)   # warm-up: PyTorch sets up its scratch space
print("context   formula    measured")
for n in [1024, 4096, 16384, 32768]:
    torch.cuda.empty_cache(); before = torch.cuda.memory_allocated()
    with torch.no_grad():
        cache = model(random_prompt(n), logits_to_keep=1).past_key_values   # keep only the cache
    measured = torch.cuda.memory_allocated() - before
    print(f"{n:>7,}  {per_token*n/2**20:7.1f} MiB  {measured/2**20:7.1f} MiB")
    del cache'''

C["nocache"] = '''print("prompt   with cache   without cache   speed-up")
for n in [256, 2048, 8192]:
    ids = random_prompt(n)
    _, t_cache = timed(lambda: gen(ids, 32), 3)                 # reuse stored keys/values
    _, t_none = timed(lambda: gen(ids, 32, use_cache=False))    # recompute the whole prompt every step
    print(f"{n:>6,}  {32/t_cache:7.1f} tok/s  {32/t_none:9.1f} tok/s   {t_none/t_cache:6.1f}x")'''

C["prefill"] = '''print("prompt   prefill (time to 1st token)   decode (per token)")
for n in [512, 2048, 8192, 32768]:
    with torch.no_grad():
        out, ttft = timed(lambda: model(random_prompt(n), logits_to_keep=1), 3)   # all n at once
        cache, nxt = out.past_key_values, out.logits[:, -1:].argmax(-1)
        def decode():                                            # then one token at a time
            global cache, nxt
            for _ in range(32):
                o = model(nxt, past_key_values=cache)
                cache, nxt = o.past_key_values, o.logits[:, -1:].argmax(-1)
        _, t = timed(decode, 3); per_step = t / 32
    print(f"{n:>6,}  {ttft*1000:12,.0f} ms {'':16}{per_step*1000:6.1f} ms")
    del out, cache; torch.cuda.empty_cache()'''

C["batch"] = '''tok.padding_side = "left"
question = "Explain in detail how a car engine works, step by step."
print("batch   total speed     per user    time per step")
for b in [1, 4, 16, 64, 128]:
    enc = tok([question] * b, return_tensors="pt", padding=True).to("cuda")
    _, t = timed(lambda: model.generate(**enc, max_new_tokens=128, min_new_tokens=128, do_sample=False), 2)
    print(f"{b:>5}  {b*128/t:8,.0f} tok/s  {128/t:6.1f} tok/s  {t/128*1000:7.1f} ms")'''

C["lookup"] = '''import inspect, textwrap
code = inspect.getsource(textwrap.TextWrapper)       # 350 lines of real Python (its text wrapper)
msgs = [{"role": "user", "content": "Rename the variable `chunks` to `pieces` everywhere "
         "in this code and return the full code:\\n\\n" + code}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"].cuda()

normal, t1 = timed(lambda: gen(ids, 400), 2)
lookup, t2 = timed(lambda: gen(ids, 400, prompt_lookup_num_tokens=10), 2)  # draft = copy from the prompt
print(f"normal decoding:  {400/t1:6.1f} tok/s")
print(f"prompt lookup:    {400/t2:6.1f} tok/s   ({t1/t2:.1f}x faster)")
print("identical output:", torch.equal(normal, lookup))
print(tok.decode(lookup[0, ids.shape[1]:])[:300])'''

C["static"] = '''chat = tok.apply_chat_template([{"role": "user", "content": question}], add_generation_prompt=True,
                               return_tensors="pt", return_dict=True)["input_ids"].cuda()
base, t = timed(lambda: gen(chat, 256))
print(f"dynamic cache:            {256/t:6.1f} tok/s")
for i in range(3):            # static cache = fixed-size buffers, so torch.compile can fuse the whole step
    out, t = timed(lambda: gen(chat, 256, cache_implementation="static"))
    print(f"static + compile, run {i+1}: {256/t:6.1f} tok/s  ({t:.1f} s)")
print("identical output:", torch.equal(base, out))'''

# ---- vLLM part (new runtime: Runtime > Restart session after the install) ----
C["vinstall"] = '''!pip install -q vllm
import vllm; print("vllm", vllm.__version__)'''

C["vllm"] = '''import os, gc, time, torch
os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
os.environ["VLLM_LOGGING_LEVEL"] = "ERROR"          # hide vLLM's long start-up log
from vllm import LLM, SamplingParams

def make_llm(**kw):            # same 1.5B model; a fixed 4 GiB budget for the KV cache
    return LLM("Qwen/Qwen2.5-1.5B-Instruct", dtype="float16", max_model_len=8192,
               kv_cache_memory_bytes=4 * 2**30, enforce_eager=True, **kw)

def capacity(llm):             # how many tokens fit in that KV cache
    c = llm.llm_engine.vllm_config.cache_config
    return c.num_gpu_blocks * c.block_size

def free():                    # give the GPU memory back before starting the next engine
    gc.collect(); torch.cuda.empty_cache()

import vllm; print("vllm", vllm.__version__, "ready")'''

C["prefix"] = '''manual = "Here is a long manual:\\n" + " The KV cache stores keys and values for every past token." * 270
questions = [manual + f"\\nQuestion {i}: summarize in one sentence." for i in range(64)]
short = SamplingParams(max_tokens=16, temperature=0)
for on in [False, True]:                 # 64 requests that share a ~3,000-token prefix
    llm = make_llm(enable_prefix_caching=on)
    llm.generate(questions[:1], short, use_tqdm=False)       # first request (caches the prefix if ON)
    t = time.time(); llm.generate(questions, short, use_tqdm=False)
    print(f">>> prefix caching {'ON ' if on else 'OFF'}: 64 requests in {time.time()-t:.2f} s")
    del llm; free()'''

C["kvq"] = '''ask = SamplingParams(max_tokens=40, temperature=0)
q = "A shop sells pens at 3 dollars each. How much do 17 pens cost? Answer briefly."
for kv in ["auto", "int8_per_token_head"]:        # 16-bit cache vs 8-bit cache (one scale per token and head)
    llm = make_llm(kv_cache_dtype=kv)
    answer = llm.generate([q], ask, use_tqdm=False)[0].outputs[0].text.strip()
    print(f">>> {kv:>19}: {capacity(llm):,} tokens fit in 4 GiB | {answer[:60]!r}")
    del llm; free()'''

C["fp8"] = '''try:
    llm = make_llm(kv_cache_dtype="fp8")          # 8-bit floating point: needs a newer GPU than the T4
except Exception as e:
    print(">>> fp8 KV cache:", str(e)[:120])'''
