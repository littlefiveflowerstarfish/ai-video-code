# vLLM walkthrough: local dry run of the Colab T4 notebook (2026-11-26)

Cells are in `tools/cells.py` (dict `C`, capture order in `ORDER`). Runner: `experiments/run_local.py` executes cells notebook-style in one IPython kernel. It handles `!` and `%%writefile`, and its `!` jobs run in the background the way Colab's do.

**Local numbers are for checking only. Never show or narrate them.** The logs (`log_*.txt`) contain local device names. Never show them either.

## How the local runs mimicked the T4
- **Versions.** The latest vLLM on PyPI is **0.34.0** (2026-11-16). That is the same version our earlier Colab T4 run installed. It went into a new env `~/miniforge3/envs/vllm-latest` (py3.12, `pip install vllm`, which pulls torch 2.14.0+cu130 and transformers 5.22.2). SGLang **0.5.23** (sglang-kernel 0.4.10, flashinfer 0.7.2, torch 2.14.1) went into a new env `~/miniforge3/envs/sglang`, installed with `uv pip install sglang` as its docs say. Both envs also needed conda `gcc/gxx`, because vLLM's torch.compile needs a C compiler. The sglang env also needed `cuda-nvcc` 13.0, because SGLang JIT-compiles kernels. Colab has both preinstalled. The existing envs were not touched.
- **fp16 everywhere.** The cells pass `dtype="half"` / `--dtype half` (the T4 has no bf16).
- **Attention backend.** The runner adds `attention_backend="TRITON_ATTN"` / `--attention-backend TRITON_ATTN`. That is what vLLM 0.34 picked on the T4 before ("out of TRITON_ATTN, FLEX_ATTENTION"). `VLLM_ATTENTION_BACKEND` no longer exists in 0.34. The Colab cells don't set the backend, because vLLM picks it automatically there.
- **Memory.** The runner rescales `gpu_memory_utilization` by 14.74 / (local GPU total GiB), so that 0.9 means 0.9 x a T4. The default is added when a cell leaves it out. SGLang gets `--mem-fraction-static 0.9 x that scale`. The resulting local KV cache was 345K tokens for the 1.5B model at 0.9. On the real T4 it will be somewhat lower, because there is less non-torch headroom.
- **Not mimicked: speed.** The local GPU has more than 2x the T4's memory bandwidth and does not throttle. Expect T4 throughput to be about 3-5x lower, and engine start-ups about 2-3x longer (Colab has 2 vCPUs, and torch.compile is CPU-bound). The ratios should hold roughly, as they did in llm-inference.

## Per cell
T4 time = estimated wall time on a free Colab T4, including engine start-ups.

| Cell | Local OK? | Local result (check only) | T4 time | T4 caveats |
|---|---|---|---|---|
| `gpu` | not run (never print our GPU) | – | 2 s | On Colab, "Tesla T4, 15360 MiB" is fine to show |
| `install` | ok (new env) | 305 s locally (partly cached wheels) | **~14.5 min with pip** (earlier run) | pip replaces Colab's torch 2.14.1 with 2.14.0, which needs **Runtime > Restart session**. Expect red dependency-conflict warnings. Optional: `!uv pip install --system vllm` is probably much faster, but untested on Colab; if it misbehaves, fall back to pip |
| `prompts` | ok | 64 "Explain X to a curious teenager" prompts; sets `VLLM_USE_FLASHINFER_SAMPLER=0` (as in our earlier working T4 notebook) | 0 s | – |
| `hf` | ok | one at a time **46 tok/s**; batches of 16 **~455 tok/s** | ~1.5 min | T4: expect ~25-30 and ~250-300 tok/s |
| `vllm` | ok | **3,268-3,786 tok/s**, i.e. **71-82x** one-at-a-time HF and **7-8.5x** batched HF, same model and same 256-token cap | ~2 min (start-up + compile) | Cold-open number. Say "same model, same free GPU, Nx faster", using the Colab measurement. vLLM logs "Cannot use FA version 2 ... compute capability >= 8" (T4 = 7.5) |
| `startup` + `startup_run` | ok (needed an `if __name__ == "__main__":` guard, because vLLM spawns its engine process) | 0.9/32K: **344,256 KV tokens, 10.51x** concurrency; 0.5/32K: **123,456, 3.77x**; 0.9/4K: **345,408, 84.33x**; "Model loading took 2.98 GiB"; "Graph capturing finished in 3-6 secs" | ~5-6 min (3 engines) | Concurrency = KV tokens / max_model_len; utilization changes the KV size, max_model_len changes the concurrency. The grep prints 2 "Graph capturing" lines per run (prefill + decode); either keep both or change the grep to `-m1`. Cut the waiting in the edit |
| `serve` | ok | up in 34-68 s | ~2 min | `--enable-auto-tool-choice --tool-call-parser hermes` turns on tool calls for Qwen2.5. Waits for `curl -sf /health` and stops waiting if the server dies |
| `curl` | ok | haiku: "Whirring and humming, / Threads of computation flow fast, / Silent but fierce." | 2 s | Shows the raw OpenAI-style JSON (12 lines). Don't ask the model "what is vLLM": it answered "Vector Language Model" |
| `client` | ok | streams 3 Python tips | 5 s | Good streaming visual (burst frames) |
| `load` | ok | 1 user **177**, 8 users **~1,110** (139 each), 64 users **~4,800 tok/s** (76 each) | ~15 s | Total throughput keeps growing while each user slows down only a little |
| `json` | ok | `{ "name": "Tokyo", "country": "Japan", "population_millions": 13.96 }`, parsed by pydantic | 3 s | Structured output (xgrammar backend) |
| `tools` | ok | `get_weather {"city": "Paris"}` | 2 s | Optional (quick) |
| `bench` | ok | 200 prompts, 512 in / 128 out, concurrency 32: output **2,804 tok/s**, median TTFT **244 ms**, median TPOT **8.8 ms**, P99 ITL 64 ms | ~1-1.5 min | `tail -n 24` shows the full results table |
| `race` (vLLM) | ok | 64 users x 256 tokens: **7,753-7,917 tok/s**, median TTFT **148-209 ms** | ~30 s | Best of 2 rounds (the first one warms up) |
| `stop` | ok | GPU memory back to idle | 5 s | Locally it prints one line per GPU. On Colab it prints one line |
| `knobs_setup` | ok | `make_llm(**knobs)`, `free()` (calls `engine_core.shutdown()`), `speed()` | 10 s | – |
| `seqs` | ok | 256 requests x 64 tokens: max_num_seqs 8 / 64 / 256 = **1,306 / 6,862 / 12,108 tok/s** (9x); with 128 tokens and 4/32/256: 680 / 4,962 / 17,227 | ~5-6 min (3 engines) | Cut to 64 tokens and 8/64/256 so the slow `8` run stays near 1 min on the T4 |
| `prefix` | ok | 31 requests sharing a ~2,000-token start: OFF **2.52 s**, ON **0.26 s** (~10x) | ~3-4 min | The OFF run is prefill-bound, so the T4 gap should be larger (earlier T4 run: 21x with 64 x 3,000 tokens). Note: prefix caching is ON by default in vLLM V1 |
| `graphs` | ok | one user, 256 tokens: enforce_eager **59 tok/s** vs CUDA graphs **165 tok/s** (2.8x); start-up 16 s vs 26 s | ~3 min | Clear trade-off: slower start-up, ~3x faster decode for a single user |
| `spec` | ok | rename `chunks` → `pieces` in textwrap.TextWrapper (1,000 tokens): off **153-161 tok/s**, ngram **640-659 tok/s** (**~4.1x**), **identical output: True** | ~4 min | `speculative_config={"method": "ngram", "num_speculative_tokens": 8, "prompt_lookup_max": 4}`, max_model_len 8192 |
| `awq` | ok | Qwen2.5-7B-Instruct-AWQ: "Model loading took 5.29 GiB", 117K KV tokens, **2,891-3,212 tok/s** on 64 prompts, good answer | ~5 min (5.5 GB download + start-up) | Strong point: a 7B model on a free T4 (fp16 would be ~15 GB). vLLM chose **MarlinLinearKernel**. Marlin's min capability is 75, and the vLLM wheel ships sm_75 Marlin cubins (checked with cuobjdump), so the T4 should use the same kernel |
| `kvdtype` | ok | auto **149,760**, int8_per_token_head **290,496** tokens in 4 GiB; fp8 → `ValueError: FP8 KV cache is not supported by the Triton attention backend ... requires SM89+` (also on the local sm86) | ~4 min | **Drop it.** It is already captured in the llm-inference video (same numbers). On Colab the error names "Tesla T4", which is fine |
| `sgl_install` | not run locally (local env used) | uv install 206 s locally | ~4-6 min (est.) | Separate venv `/content/sgl`, because SGLang pins torch 2.14.1 / transformers 5.19 and would break vLLM's env. Uses Colab's preinstalled `uv` |
| `sgl_serve` | ok locally | up in 32-37 s (after the first JIT build) | ~3-8 min (JIT builds on 2 CPUs) | **T4 unverified, see the SGLang verdict.** Needs nvcc (Colab has `/usr/local/cuda`) |
| `sgl_race` | ok locally | 64 users x 256: **7,825-7,892 tok/s**, TTFT **182-209 ms** (one outlier run: 6,503 / 613 ms) | ~30 s | – |

Total local runtime of the full ORDER: 745 s of cell time. Estimate on Colab: ~15 min install + ~45-55 min for the rest, most of it engine start-ups (each is cut in the edit).

## Not included, and why
- **Chunked prefill / `max_num_batched_tokens`.** It is on by default in V1 and there is no clean on/off knob. Showing an effect takes a mixed-load ITL test that is long and noisy on a T4. Explain it with an animation instead.
- **GPTQ.** Downloaded (Qwen2.5-1.5B-Instruct-GPTQ-Int4) but not needed: the 7B AWQ demo makes the stronger point.
- **Qwen3.** Not needed. Qwen2.5-1.5B is the same model as the llm-inference video, and its thinking mode would complicate the outputs.

## SGLang verdict
- **Local comparison, same GPU, same T4-like settings.** Both run Qwen2.5-1.5B in fp16 with triton attention, the same memory share, the same client and 64 users x 256 tokens:
  - vLLM: 7,753-8,037 tok/s, TTFT 137-209 ms
  - SGLang: **7,825-7,892 tok/s**, TTFT 111-209 ms
  - So they are **on par**. Honest framing: "on this small model they are neck and neck; the differences show up at scale and in features".
  - **Fairness trap:** with its defaults, SGLang sized decode CUDA graphs only up to batch 32 for this memory share, so 64 users ran without graphs at ~3,000 tok/s. `--cuda-graph-max-bs-decode 256` fixes it, and the cell passes it. If shown, explain it as a knob, not as "SGLang is slow" (`compare_results.jsonl`).
- **T4 (sm75): not provable locally.** The evidence (`sglang_t4_evidence.txt`):
  1. SGLang's Python explicitly supports sm75. It falls back to float16 and raises only below sm75.
  2. The prebuilt `sglang-kernel 0.4.10` binaries have cubins only for sm_80/86/89/90/100/120 and **no sm_75 cubin and no PTX**. Any of those AOT ops would fail on a T4 with "no kernel image is available". By contrast, vLLM 0.34's `_C` ships sm_75.
  3. Many SGLang kernels are JIT-built with nvcc for the local GPU (e.g. fused_rope), so they would be built for sm_75 on Colab.
  4. On sm75, SGLang defaults to the **flashinfer** attention backend. Its JIT build takes minutes on 2 CPUs, which is why the cell uses `--attention-backend triton`.
  - Faking sm75 locally broke flashinfer's own JIT, so it proves nothing either way.
- **Recommendation.** Do a ~10 min **SGLang probe on Colab first**, before the capture: new runtime, run `sgl_install` + `sgl_serve` + one request.
  - **If it serves:** capture `sgl_install`, `sgl_serve` and `sgl_race` at the end of the vLLM notebook (stop vLLM first; it is already stopped by then). Show vLLM vs SGLang side by side on the T4.
  - **If it fails** (most likely failure: `no kernel image is available for execution on the device`, from an sgl_kernel AOT op, or a JIT/flashinfer build error): capture the error frame (version + message, cell `sgl_serve` with `tail -n 3 sglang.log`). Then use the local parity result only as "we also ran both on a newer GPU" (no GPU name) plus a published comparison. Note that SGLang's own docs list sm75 as supported, which is worth saying either way.

## Recommended final Colab cell order (`ORDER` in cells.py)
1. `gpu`, `install` (Restart session).
2. **Cold open:** `prompts`, `hf`, `vllm`. This gives the "same model, same free GPU, Nx faster" number from one run. Use the one-at-a-time ratio for the hook and the batched ratio for honesty.
3. **What vLLM reserved:** `startup`, `startup_run`. Explains the KV cache budget, `gpu_memory_utilization` and `max_model_len`, using vLLM's own log lines.
4. **Serving:** `serve`, `curl`, `client`, `load`, `json`, (`tools`), `bench`, `race`, `stop`. This is how people actually use vLLM: OpenAI API, streaming, many users, structured output, the built-in benchmark.
5. **Knobs with measured effects:** `knobs_setup`, `seqs`, `prefix`, `graphs`, `spec`, `awq`. Each has a clear result line. Speculative decoding has an identical-output check, and AWQ shows a 7B model on a free GPU.
6. **SGLang:** `sgl_install`, `sgl_serve`, `sgl_race`, if the probe works; otherwise the error frame.

Version pins: none needed. Plain `pip install vllm` gives 0.34.0 today. If a newer vLLM is out at capture time, re-check that TRITON_ATTN is still picked on the T4 and that `int8_per_token_head` / `speculative_config` keys still exist. SGLang: `uv pip install sglang` (0.5.23 today) into the separate venv.

## Files
- `tools/cells.py`: the cells and `ORDER`.
- `experiments/run_local.py`: the local notebook runner (T4 mimic).
- `experiments/compare_load.py`, `experiments/sgl_cmp.sh`: the engine-neutral load test and the SGLang launcher used for the comparison.
- `experiments/results_local.json`, `experiments/compare_results.jsonl`: local numbers.
- `experiments/sglang_t4_evidence.txt`: the cuobjdump arch lists.
- `experiments/log_*.txt`: raw logs. They contain device names: never show them.
