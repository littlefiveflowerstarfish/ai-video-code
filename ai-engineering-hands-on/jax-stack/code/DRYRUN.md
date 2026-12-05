# Dry run of tools/cells.py (local CPU, jaxenv) — results and what to watch for on the free Colab v5e-1

Environment: jaxenv = the Colab TPU image's Python packages (Python 3.13.18, jax/jaxlib 0.11.2 CPU wheels, optax 0.2.9,
orbax-checkpoint 0.12.13, grain 0.2.19, chex 0.1.90, tensorboard 2.22.0) plus what the `install` cell adds
(flax 0.12.12, flatbuffers 25.12.19, xprof 2.24.3, absl-py 2.5.1). Runner: `experiments/run_local.py` (one IPython
shell, `!`/`%`/`%%` magics live, `### <cell> <s>s ok=` markers). Log: `experiments/log_full.txt` (local details inside:
never shown). Local timings are for checking only and are not written here.

CPU-only bypasses, applied by run_local.py only (the cells stay exactly as viewers see them):
- `versions`: the `assert d.platform == "tpu"` line is replaced by a print.
- Pallas cells: `pl.pallas_call` gets `interpret=True` (monkeypatch before `pallas_add`; CPU has no Mosaic compiler).
- `pallas_sweep`: N in (1024,) only and n=1 (interpret mode is far too slow for 4096/8192; the numbers are meaningless on CPU).
- `JAXDRY_STEPS=20` for log_full: STEPS=20 (val every 4 steps), speed card 12 + 10 steps instead of 30 + 50.
  bf16 matmuls are very slow on a CPU, so the full 2,500 steps do not fit locally; all code paths still ran.
- Convergence check (`log_converge.txt`): the real cells in bf16, the real 2,500-step schedule, loop stopped at step 500,
  val every 100 steps (results below).

## ORDER

```
install, versions,
jaxpr, sharp_bits, per_example,
stablehlo, fused_hlo, cost, jit_cache, async,
prng_pytree,
grain, model, gpt, init, optimizer, val,
speed, train, sample,
orbax, precision, profile,
pallas_add, pallas_mm, pallas_sweep,
shard_file, shard_pitfall, shard_run,
export, reload_file, reload_run, cpu_backend, chart
```
OPTIONAL: `profile_top` (run right after `profile`, only if the TensorBoard Profile tab stays blank).

**Restarts:** none, as long as `install` is the first cell of a fresh session. If anything imported flax before it,
`versions` fails its flax assert: Runtime > Restart session, then run from `versions` (do NOT re-run `install`'s pip
with jax[tpu]; never reinstall jax on Colab).
Re-running cells: `shard_pitfall` appends to shard8.py (`%%writefile -a`), so re-run `shard_file` first.
`train` re-creates the model, so `sample`/`orbax`/`profile` must come after it.

## Per cell

Legend: PASS = ran without error in log_full.txt (all 35 cells passed, 0 failed). "CPU" = what the dry run printed
(outputs only). "TPU" = what should differ / what to watch for during the capture.

### install — PASS
- CPU: no output (packages already present in jaxenv). wget fetched input.txt.
- TPU: pip prints nothing with -q, except possibly a dependency-resolver note ("ipython ... requires jedi", already
  present in the stock image): crop. ~30–60 s.
- Pitfall (verified here): Colab's stock flax 0.11.2 cannot even `from flax import nnx` on jax 0.11.2:
  `ImportError: cannot import name 'mutable_array' from 'jax._src.core'`. That is why this cell exists. Worth a line.

### versions — PASS
- CPU: jax 0.11.2, jaxlib 0.11.2, libtpu "-", flax 0.12.12, optax 0.2.9, orbax-checkpoint 0.12.13, grain 0.2.19,
  flatbuffers 25.12.19, xprof 2.24.3; device line (TPU assert bypassed).
- TPU: libtpu 0.0.50; `[TpuDevice(id=0, process_index=0, coords=(0,0,0), core_on_chip=0)]`;
  `tpu | TPU v5 lite | 1 chip`. A libtpu "transparent hugepages" UserWarning may appear: crop or one line.
  If the flax assert fires: Restart session, run from here.

### jaxpr — PASS
- CPU: `3.28224`; jaxpr `{ lambda ; a:f32[]. let b:f32[] = sin a; c:f32[] = mul b 2.0:f32[]; d:f32[] = add c a in (d,) }`;
  grad jaxpr adds `cos a ... add_any`; vmap jaxpr = same ops at `f32[4]`; `grad f(3) = -0.979985 | by hand: -0.979985`.
- TPU: identical (tracing is backend-independent).

### sharp_bits — PASS
- CPU: `1. TracerBoolConversionError`, `2. JAX arrays are immutable and do not support in-place item assignment. ...`,
  `3. x.at[0].set(1.0) -> [1. 0. 0.] | x is still [0. 0. 0.]`, `4. jnp.where works under jit: 2.0`.
- TPU: identical.

### per_example — PASS
- CPU: `per-example gradients: (8, 4)`, rows `[8 8 8 8] [6 6 6 6] [4 4 4 4]`.
- TPU: identical.

### stablehlo — PASS
- CPU: module `@jit_g`: constant/broadcast_in_dim, `stablehlo.multiply`, `stablehlo.add`, `stablehlo.tanh`,
  `stablehlo.reduce ... applies stablehlo.add` on `tensor<1024x1024xf32>`.
- TPU: identical text (StableHLO is produced before the backend: same on every chip).

### fused_hlo — PASS
- CPU: `%fused_computation` containing multiply, add, tanh, reduce; ENTRY with one `fusion(%x.1)` (named `ynn_fusion`
  on CPU); `4 math ops in -> 1 fused kernel out`. The header (FileNames etc.) is skipped by the cell.
- TPU: NEW FOOTAGE. Names differ (`%fusion`, `kind=kInput/kLoop`, TPU layouts like `{1,0:T(8,128)}`); expect 1 fusion,
  possibly 2 (if XLA:TPU splits the reduce). The last line adapts its plural. Lines are cut at 150 chars.
  Check no file path is visible (the cell starts printing at the first `%`/`ENTRY` line).

### cost — PASS
- CPU: `XLA's count : 539,099,136 FLOPs  262,144 transcendentals`; `by hand : 536,870,912 FLOPs`.
- TPU: FLOPs should be the same or very close (TPU cost model may count GELU slightly differently).

### jit_cache — PASS
- CPU: pattern first n=128 tens of ms -> repeat well under 1 ms -> n=256 tens of ms again; `compiled versions in the
  cache: 2`; `tracing! x = JitTracer(float32[3])` once, `running!` printed per call, tracing again for float32[4].
- TPU: same pattern; TPU compiles are slower (tens to hundreds of ms).

### async — PASS
- CPU: `returned after` ~0.2 ms vs `finished after` hundreds of ms.
- TPU: dispatch ~sub-ms vs a few ms (8192^3 f32 matmul at default precision ~1.1 TFLOP: ~6–10 ms).

### prng_pytree — PASS
- CPU: `[ 1.0040143 -0.9063372 -0.7481722]` twice ("same key, same numbers"), `[-2.4424558 -2.0356805 0.20554423]`
  for k2; `PyTreeDef({'b': [*, *], 'w': *})`; `doubled leaves: [[0.0, 0.0], 6.0, [[2.0, 2.0], [2.0, 2.0]]]`.
- TPU: threefry is backend-independent: same numbers expected (last digit could differ in f32 formatting). Verify.

### grain — PASS
- CPU: `1,115,394 characters, 65 different symbols`; `15681 batches | batch 0, row 0: 'marrow, bones and all,\nThat
  from his loins no hopeful branch'`; `one batch: (64, 257) | the iterator's whole state: {'next_index': 1}`.
- TPU: identical (Grain is pure host-side Python/NumPy; no JAX). Closes report §10 item 6: the state of
  shuffle -> batch -> repeat -> to_iter_dataset is just `{'next_index': 1}`.

### model, gpt — PASS (class definitions, no output)

### init — PASS
- CPU: table token embedding 24,960 / position embedding 98,304 / 6 transformer blocks 10,646,784 / final LayerNorm 768
  / output head 24,960 / total 10,795,776 = **10.80 M parameters**. `nnx.display` printed `<IPython...HTML object>`
  (no notebook front end locally).
- TPU: same numbers; `nnx.display` renders the interactive Treescope tree in Colab (good B-roll; collapse it before
  scrolling on).

### optimizer — PASS
- CPU (STEPS shrunk to 20): schedule printout. With the real STEPS=2500 the line reads
  `learning rate at step 0: 4.0e-05 | 125: 1.0e-03 | 1250: ~5e-04 | 2499: ~4e-09` (one-cycle: peak/25 start, peak at 5%).
- TPU: same.

### val — PASS
- CPU: `untrained val loss 4.617   (random guessing: ln 65 = 4.174)`. (PyTorch's untrained val was 4.370: different
  init, same idea.)
- TPU: ~4.6 (bf16 numerics, same init): compiles eval_step once (~10–20 s on TPU).
- Checked with `jax_log_compiles`: eval_step compiles once; `model.eval()`/`model.train()` toggling does NOT recompile
  train_step, and the fresh model in `train` hits the cache too (report §10 item 2 closed on CPU).

### speed — PASS
- CPU: step 0 = trace+compile+run (seconds); steady steps seconds each (bf16 on a CPU is slow); MFU ~0.1%. Meaningless
  locally: never shown.
- TPU (THE COLD-OPEN NUMBERS): `step 0` expected ~20–50 s; `steps 1-9` ~25–40 ms each; `steady` ~25–40 ms/step,
  ~0.4–0.65 M tokens/s; `compute: 71.9 MFLOP/token x ... = ~30–45 TFLOP/s`; `MFU ~15–25%`. (71.9 MFLOP/token =
  6 x 10,795,776 + 12 x 6 x 256 x 384 — printed by the cell.)

### train — PASS (20 steps on CPU; full 2,500 on TPU)
- CPU (20-step schedule): val 4.617 -> 3.337, `final train loss 3.310`; table format
  `step     0   val loss 4.617     xx s` (identical layout to the PyTorch table).
- Convergence check (real cells, bf16, the real 2,500-step schedule, first 500 steps): val 1.712 at step 500 vs
  PyTorch 1.730 (table below).
- TPU: val ~4.6 at step 0 -> ~1.5 at 2,500 (PyTorch T4 reference: 4.370 -> 1.730 -> 1.526 -> 1.505 -> 1.469 -> 1.459 at
  0/50/107/161/216/271 s). Wall ~75–100 s for 2,500 steps + 6 val passes (no compile: train_step already cached).
  The final line prints `2,500 steps x 16,384 tokens in N s`: that N is the "4.5 min on T4 vs N s on TPU" number.

### sample — PASS
- CPU: 400 characters after "ROMEO:" (gibberish after only 20 steps, as expected); next_logits compiled once.
- TPU: Shakespeare-like text after 2,500 steps. One compile (~10 s), then a few ms per token (~400 tokens: a few s).

### orbax — PASS
- CPU: `val loss  original 3.381221   restored 3.381221` (identical); `checkpoint: 39.9 MB on disk`;
  `ls ckpt` -> `_CHECKPOINT_METADATA  commit_success.txt  orbax.checkpoint  state`.
- TPU: identical floats (different value), same size (~40 MB) and layout. The harmless "Sharding info not provided"
  UserWarning is filtered by the cell.

### precision — PASS
- CPU: default / high / highest all `2.9e-04` (the CPU always computes f32 matmuls in f32).
- TPU: THE POINT OF THE CELL: default ~5e-01 (one bf16 pass; we simulated bf16 rounding of the inputs on CPU: 5.7e-01),
  high ~1e-03 or below, highest ~3e-04 (same as CPU). If default equals highest on TPU, the image changed its default
  precision: say so, don't fake it.

### profile — PASS
- CPU: `trace files: 3` (`<host>.xplane.pb`, `<host>.trace.json.gz`, `perfetto_trace.json.gz`); TensorBoard launched.
  Checked separately: TensorBoard 2.22.0 + xprof 2.24.3 lists the `profile` plugin as enabled without TensorFlow.
- TPU: `%tensorboard` should render the TensorBoard iframe with a Profile tab -> Trace Viewer (fused ops on the TPU
  timeline, 5 "train" steps) / HLO Op Profile. BLUR: the VM hostname appears in the trace file names and in the
  Profile tab's host selector. Log line "Disabling some remote capture features as tensorflow is not available" is
  harmless. Untested risk: the iframe in Colab (then run `profile_top`).

### profile_top (OPTIONAL) — PASS
- CPU: header only (CPU traces have no device op table).
- TPU: up to 8 rows `HLO op | category | ms | count` from `xprof get_top_hlo_ops` (fusion/convolution ops on top).
  Prints no hostname (the cell drops XProf's "files_used"). Record keys (name/category/total_self_time_ms/occurrences)
  read from xprof 2.24.3's source; not seen populated yet.

### pallas_add — PASS (interpret mode)
- CPU: `[ 0.  2.  4.  6.  8. 10.] | equals a + a: True`.
- TPU: same, compiled by Mosaic for real (first Mosaic compile on libtpu 0.0.50: untested risk).

### pallas_mm — PASS (interpret mode, incl. the VMEM scratch accumulator and CompilerParams)
- CPU: `Pallas vs XLA, relative error: 2.8e-03   (bf16 output rounding)`.
- TPU: ~3e-03 too (both outputs bf16).

### pallas_sweep — PASS (CPU: N=1024 only, n=1, numbers meaningless)
- TPU: 9 rows `N | kernel | TFLOP/s | % of 197 peak`. Docs' v5e reference at 8192: 128-tiles ~6%, 512/1024/1024 tiles
  ~91%, XLA ~92%. This is the "change one block size: 6% -> 91%" line (only if our run shows it). ~9 compiles.

### shard_file, shard_pitfall, shard_run — PASS
- CPU (same on Colab: the subprocess is CPU-only by design): `8 simulated CPU devices on one machine (not TPUs): the same
  code runs on a TPU slice`; `x: float32[8@data,4@model]`; 4x2 grid CPU 0..7; `y: float32[8@data,16]`;
  `XLA inserted: ROOT %all-reduce = f32[2,16]{1,0} all-reduce(%ynn_fusion)`; `psum over 8 devices: 496.0 == x.sum():
  496.0`; `pitfall: ShardingTypeError -> Use \`.at[...].get(out_sharding=)\``; `fix    : float32[8@data,4,8]`.
- TPU runtime: identical output (JAX_PLATFORMS=cpu keeps the child process off the TPU the notebook holds).
- Pitfall worth a line: since jax 0.9 meshes are Explicit by default, so an embedding lookup with batch-sharded ids
  refuses to guess the output sharding (ShardingTypeError); you state it with `.at[ids].get(out_sharding=...)` (or use
  an Auto mesh).

### export, reload_file, reload_run — PASS
- CPU: `platforms: ('tpu', 'cpu') | 1516 bytes`; 8 StableHLO lines (sine, multiply, reduce, add ...);
  `called here: [4.682942 4.682942 4.682942]`; `a fresh cpu process: [4.682942 4.682942 4.682942]`.
- TPU: same bytes/lines (exporting for two platforms works from any machine); "called here" runs the TPU lowering;
  the reload line is the CPU process. Closes report §10 item 5 (cross-process CPU reload of a tpu+cpu export works).

### cpu_backend — PASS
- CPU: `CPU backend: step 0 ~x s (compile), then ~y s/step = ~2–3k tokens/s` and the TPU line (on CPU both are CPU).
- TPU: the same train_step placed on the host CPU via `jax.default_device`. Expect several s/step (bf16 on CPU),
  ~1–3k tokens/s, and `-> NNNx the host CPU` (a few hundred x). Mechanism verified locally with two CPU devices
  (uncommitted inputs follow `jax.default_device`); the assert checks the step really ran on the CPU.
  Never show/say the host CPU model. Label: "same notebook, CPU backend".

### chart — PASS
- CPU: table of 5 rows (T4: 47,147 / 157,808 / 181,867 tokens/s from our PyTorch video; JAX CPU backend; JAX TPU) with
  `x` ratios vs 181,867, and the bar chart.
- TPU: the orange TPU bar should be ~2–4x the best T4 bar. Caption in the chart: "same model, batch and optimizer;
  different chips". Keep the "not a framework benchmark" caveat in narration/overlay.

## Convergence check (log_converge.txt)
Real cells (bf16, B=64, T=256, the real 2,500-step one-cycle schedule), loop stopped at step 500, val every 100 steps:

| step | 0 | 100 | 200 | 300 | 400 | 500 |
|---|---|---|---|---|---|---|
| val loss (JAX, CPU dry run) | 4.617 | 2.497 | 2.303 | 1.982 | 1.841 | **1.712** |
| PyTorch T4 reference | 4.370 | | | | | **1.730** |

So the Flax NNX port tracks the PyTorch run (1.712 vs 1.730 at step 500); expect ~1.45–1.5 at step 2,500 on TPU.
The sample after 500 steps is already English-shaped ("ROMEO:\nOr shaTworth it. Why, sen youbt; ... Come not me as
clocked of how he ..."). (Only the loss values are for the doc; the local wall-clock column is not.)

## Pitfalls found (worth a line in the video)
1. Stock Colab flax 0.11.2 + jax 0.11.2: `from flax import nnx` fails (`mutable_array` ImportError). Install flax 0.12.12
   first, before anything imports flax.
2. bf16 is a TPU-native format; the same bf16 step on a CPU is very slow (CPU backend cell shows it).
3. Python `if` on a traced value -> TracerBoolConversionError; arrays immutable -> `.at[].set`.
4. Every new shape = a new compile (cache size 2); fixed-shape generation window compiles once.
5. Timing without `block_until_ready` measures only dispatch.
6. TPU f32 matmul default = one bf16 pass (precision cell).
7. Explicit-sharding default: embedding gather with sharded ids -> ShardingTypeError; fix with `out_sharding`.
8. `model.eval()/train()` around an eval step does not recompile the train step (checked with jax_log_compiles).
9. Profiler file names contain the machine's hostname: blur.

## Open risks for the TPU capture
- Pallas under Mosaic on libtpu 0.0.50 (only interpret mode verified). Fallback: show pallas_add/pallas_mm correctness
  and the docs' measured v5e table as a cited, redrawn chart.
- `%tensorboard` iframe in Colab untested -> `profile_top` (headless) or download `perfetto_trace.json.gz`.
- `cpu_backend` on a TPU-default process is verified only by analogy (two CPU devices); the assert will catch a
  misplacement. Fallback: `!JAX_PLATFORMS=cpu python` a script (costs a long %%writefile cell).
- The bf16 CPU step on the TPU VM host may take ~5–20 s each: the cell runs 4 steps (budget ~1 min).
- First-step compile time and steady speed are estimates until measured; if TPU throughput is unimpressive, lead with
  the compile-once curve or the Pallas line (report §7 fallback).
- Free TPU allocation is intermittent: whole notebook ≈ 7–10 min of TPU time; keep cells' outputs logged.
- Crop: hugepages UserWarning, pip resolver note, Colab "Upgrade"/premium banners, TensorBoard host selector, any
  `/content`-external paths in tracebacks.
