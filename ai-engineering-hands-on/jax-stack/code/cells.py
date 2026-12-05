"""JAX stack walkthrough notebook (free Colab v5e-1 TPU), cell by cell: exactly what viewers see typed in Colab.
Colab TPU image: Python 3.13.18, jax/jaxlib 0.11.2, libtpu 0.0.50, flax 0.11.2 (upgraded to 0.12.12 in `install`),
optax 0.2.9, orbax-checkpoint 0.12.13, grain 0.2.19. Dry-run locally on CPU with experiments/run_local.py.
Story: what Colab gave us -> JAX core (tracing, jaxpr, transforms, sharp bits) -> the compiler (StableHLO, fused HLO,
jit cache, async dispatch) -> PRNG + pytrees -> Grain data -> the same 10.80 M char GPT as our PyTorch video in Flax NNX
-> Optax -> speed card -> train 2,500 steps -> sample -> Orbax -> precision -> profile -> Pallas -> sharding on 8 simulated
devices -> jax.export -> same step on the CPU backend -> speed chart."""
C = {}

# ---------------------------------------------------------------- 0. setup
C["install"] = '''!pip install -q flax==0.12.12 flatbuffers xprof     # Colab's flax 0.11.2 can't import nnx on jax 0.11.2
!wget -q -O input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'''

C["versions"] = '''from importlib.metadata import version, PackageNotFoundError
import jax, flax
from flax import nnx

def v(p):
    try: return version(p)
    except PackageNotFoundError: return "-"
for p in ["jax", "jaxlib", "libtpu", "flax", "optax", "orbax-checkpoint", "grain", "flatbuffers", "xprof"]:
    print(f"{p:17s} {v(p)}")
assert flax.__version__ == "0.12.12", "flax was imported before the upgrade: Runtime > Restart session, then run from here"

d = jax.devices()[0]
print(jax.devices())
print(d.platform, "|", d.device_kind, "|", jax.device_count(), "chip")
assert d.platform == "tpu", "no TPU here: Runtime > Change runtime type > v5e-1 TPU"'''

# ---------------------------------------------------------------- 1. JAX core: functions, not tensors
C["jaxpr"] = '''import jax.numpy as jnp

def f(x): return jnp.sin(x) * 2.0 + x

print(f(3.0))                                       # runs like NumPy
print(jax.make_jaxpr(f)(3.0))                       # what JAX records when it traces f with a stand-in float32
print(jax.make_jaxpr(jax.grad(f))(3.0))             # grad: a new program, the derivative 2*cos(x) + 1
print(jax.make_jaxpr(jax.vmap(f))(jnp.ones(4)))     # vmap: the same ops, on a whole batch at once
print("grad f(3) =", jax.grad(f)(3.0), "| by hand:", 2 * jnp.cos(3.0) + 1)'''

C["sharp_bits"] = '''@jax.jit
def h(x):
    if x > 0: return x                              # Python "if" on a traced value: no number to look at yet
    return -x
try: h(1.0)
except Exception as e: print("1.", type(e).__name__)

x = jnp.zeros(3)
try: x[0] = 1.0                                     # JAX arrays are immutable
except TypeError as e: print("2.", str(e).splitlines()[0][:70], "...")
print("3. x.at[0].set(1.0) ->", x.at[0].set(1.0), "| x is still", x)

print("4. jnp.where works under jit:", jax.jit(lambda x: jnp.where(x > 0, x, -x))(-2.0))'''

C["per_example"] = '''def loss(w, xi, yi): return (jnp.dot(xi, w) - yi) ** 2      # loss for ONE example

per_ex = jax.jit(jax.vmap(jax.grad(loss), in_axes=(None, 0, 0)))   # grad of one, vmapped over 8, compiled
g = per_ex(jnp.ones(4), jnp.ones((8, 4)), jnp.arange(8.))
print("per-example gradients:", g.shape)
print(g[:3])'''

# ---------------------------------------------------------------- 2. the compiler
C["stablehlo"] = '''def g(x): return jnp.tanh(x * 2.0 + 1.0).sum(axis=-1)

lowered = jax.jit(g).lower(jnp.ones((1024, 1024)))       # trace + lower: the StableHLO JAX hands to XLA
print(lowered.as_text())'''

C["fused_hlo"] = '''compiled = lowered.compile()                              # XLA optimizes it for this chip
lines = [l.split(", metadata=")[0] for l in compiled.as_text().splitlines()]
first = next(i for i, l in enumerate(lines) if l.startswith(("%", "ENTRY")))
print("\\n".join(l[:150] for l in lines[first:]))          # (header with file names skipped)
n_in = sum(op in lowered.as_text() for op in ["multiply", "add", "tanh", "reduce"])
nf = compiled.as_text().count(" fusion(")
print(f"{n_in} math ops in -> {nf} fused kernel{'s' if nf > 1 else ''} out")'''

C["cost"] = '''def mlp(x, w1, w2): return (jax.nn.gelu(x @ w1) @ w2).sum()

c = jax.jit(mlp).lower(jnp.ones((256, 512)), jnp.ones((512, 1024)), jnp.ones((1024, 512))).compile()
ca = c.cost_analysis()
ca = ca[0] if isinstance(ca, list) else ca
print(f"XLA's count : {ca['flops']:>13,.0f} FLOPs   {ca.get('transcendentals', 0):>9,.0f} transcendentals")
print(f"by hand     : {2 * (2 * 256 * 512 * 1024):>13,} FLOPs   (two matmuls, 2*m*k*n each)")'''

C["jit_cache"] = '''import time

@jax.jit
def mm(x): return (x @ x.T).sum()

for n in (128, 128, 256):
    t0 = time.perf_counter(); mm(jnp.ones((n, n))).block_until_ready()
    print(f"n={n}: {1000 * (time.perf_counter() - t0):7.2f} ms")
print("compiled versions in the cache:", mm._cache_size())   # one per input shape

@jax.jit
def p(x):
    print("  tracing!   x =", x)                   # Python print: runs only while tracing
    jax.debug.print("  running!   x = {}", x)       # debug.print: runs every call, on the device
    return x * 2
p(jnp.ones(3)); p(jnp.ones(3)); p(jnp.ones(4));'''

C["async"] = '''a = jnp.ones((8192, 8192))
mmul = jax.jit(lambda a: a @ a)
mmul(a).block_until_ready()                     # compile first

t0 = time.perf_counter(); y = mmul(a); t_dispatch = time.perf_counter() - t0   # returns at once: work is queued
y.block_until_ready(); t_done = time.perf_counter() - t0                       # now wait for the chip
print(f"returned after {t_dispatch * 1e3:8.2f} ms   (dispatch only)")
print(f"finished after {t_done * 1e3:8.2f} ms   (the real matmul time)")'''

C["prng_pytree"] = '''key = jax.random.key(0)                          # randomness is an explicit value, not hidden global state
k1, k2 = jax.random.split(key)
print(jax.random.normal(k1, (3,)))
print(jax.random.normal(k1, (3,)), "<- same key, same numbers")
print(jax.random.normal(k2, (3,)), "<- new key, new numbers")

params = {"w": jnp.ones((2, 2)), "b": [jnp.zeros(2), 3.0]}   # a pytree: nested dicts/lists of arrays
print(jax.tree.structure(params))
doubled = jax.tree.map(lambda a: a * 2, params)              # one function, applied to every leaf
print("doubled leaves:", [jnp.asarray(l).tolist() for l in jax.tree.leaves(doubled)])'''

# ---------------------------------------------------------------- 3. data, model, optimizer
C["grain"] = '''import numpy as np, grain

text = open("input.txt").read()
assert len(text) == 1_115_394, "input.txt is not tiny Shakespeare: re-run the install cell"
chars = sorted(set(text)); V = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
decode = lambda ids: "".join(chars[int(i)] for i in ids)
data = np.array([stoi[c] for c in text], np.int32); n = int(0.9 * len(data))
print(f"{len(text):,} characters, {V} different symbols")

B, T = 64, 256
class Windows:                                    # a random-access source: just __len__ + __getitem__
    def __init__(s, a): s.a = a
    def __len__(s): return len(s.a) - T - 1
    def __getitem__(s, i): return s.a[i:i + T + 1]

ds = grain.MapDataset.source(Windows(data[:n])).shuffle(seed=0).batch(B, drop_remainder=True)
print(len(ds), "batches | batch 0, row 0:", repr(decode(ds[0][0][:60])))
loader = iter(ds.repeat().to_iter_dataset())
print("one batch:", next(loader).shape, "| the iterator's whole state:", loader.get_state())'''

C["model"] = '''DT = jnp.bfloat16                                 # compute in bf16 (the TPU's native format), params stay f32

class Block(nnx.Module):
    def __init__(s, d, h, p, rngs):
        s.h = h
        s.ln1, s.ln2 = nnx.LayerNorm(d, rngs=rngs), nnx.LayerNorm(d, rngs=rngs)
        s.qkv = nnx.Linear(d, 3 * d, dtype=DT, rngs=rngs)
        s.proj = nnx.Linear(d, d, dtype=DT, rngs=rngs)
        s.fc1, s.fc2 = nnx.Linear(d, 4 * d, dtype=DT, rngs=rngs), nnx.Linear(4 * d, d, dtype=DT, rngs=rngs)
        s.drop = nnx.Dropout(p, rngs=rngs)
    def __call__(s, x):
        Bb, Tt, C = x.shape
        q, k, v = jnp.split(s.qkv(s.ln1(x)).reshape(Bb, Tt, 3 * s.h, C // s.h), 3, axis=2)
        a = jax.nn.dot_product_attention(q, k, v, is_causal=True)
        x = x + s.drop(s.proj(a.reshape(Bb, Tt, C)))
        return x + s.drop(s.fc2(jax.nn.gelu(s.fc1(s.ln2(x)))))'''

C["gpt"] = '''class GPT(nnx.Module):                          # same architecture as our PyTorch GPT
    def __init__(s, d=384, h=6, layers=6, p=0.2, *, rngs):
        s.tok, s.pos = nnx.Embed(V, d, rngs=rngs), nnx.Embed(T, d, rngs=rngs)
        s.blocks = nnx.List([Block(d, h, p, rngs) for _ in range(layers)])
        s.ln = nnx.LayerNorm(d, rngs=rngs)
        s.head = nnx.Linear(d, V, use_bias=False, dtype=DT, rngs=rngs)
    def __call__(s, idx):
        x = s.tok(idx) + s.pos(jnp.arange(idx.shape[1]))
        for b in s.blocks: x = b(x)
        return s.head(s.ln(x)).astype(jnp.float32)'''

C["init"] = '''model = GPT(rngs=nnx.Rngs(0))                     # an ordinary Python object holding its own arrays

def count(m): return sum(p.size for p in jax.tree.leaves(nnx.state(m, nnx.Param)))
for name, part in [("token embedding", model.tok), ("position embedding", model.pos),
                   ("6 transformer blocks", model.blocks), ("final LayerNorm", model.ln), ("output head", model.head)]:
    print(f"{name:22s} {count(part):>11,}")
n_params = count(model)
print(f"{'total':22s} {n_params:>11,}  = {n_params / 1e6:.2f} M parameters")
nnx.display(model)'''

C["optimizer"] = '''import optax

STEPS = 2500
sched = optax.cosine_onecycle_schedule(STEPS, peak_value=1e-3, pct_start=0.05)   # warm up 5%, then cosine down
tx = optax.chain(optax.clip_by_global_norm(1.0),                                  # a chain of gradient transforms
                 optax.adamw(sched, b1=0.9, b2=0.99, weight_decay=0.1))
opt = nnx.Optimizer(model, tx, wrt=nnx.Param)     # optimizer state for every Param in the model

def loss_fn(m, x, y):
    return optax.softmax_cross_entropy_with_integer_labels(m(x), y).mean()

@nnx.jit(donate_argnums=(0, 1))                   # the whole step -> one XLA program; reuse model/opt memory
def train_step(m, opt, x, y):
    loss, grads = nnx.value_and_grad(loss_fn)(m, x, y)
    opt.update(m, grads)                          # updates the model's arrays in place
    return loss

def nb():                                         # next batch: inputs, and targets = inputs shifted by one
    w = next(loader); return jnp.asarray(w[:, :-1]), jnp.asarray(w[:, 1:])
print("learning rate at step", " | ".join(f"{s}: {float(sched(s)):.1e}" for s in (0, STEPS // 20, STEPS // 2, STEPS - 1)))'''

C["val"] = '''vdata = data[n:]                                  # the last 10% of the text, never trained on
starts = np.random.default_rng(0).integers(0, len(vdata) - T - 1, size=(20, B))
VAL = [(jnp.asarray(np.stack([vdata[i:i + T] for i in r])), jnp.asarray(np.stack([vdata[i + 1:i + T + 1] for i in r])))
       for r in starts]                           # 20 fixed batches of 64 windows

@nnx.jit
def eval_step(m, x, y): return loss_fn(m, x, y)

def val_loss():
    model.eval()                                  # dropout off
    l = sum(float(eval_step(model, x, y)) for x, y in VAL) / len(VAL)
    model.train(); return l
print(f"untrained val loss {val_loss():.3f}   (random guessing: ln {V} = {np.log(V):.3f})")'''

# ---------------------------------------------------------------- 4. train it
C["speed"] = '''times = []
for i in range(30):
    x, y = nb(); t0 = time.perf_counter()
    train_step(model, opt, x, y).block_until_ready()          # wait for the chip, so we time the real work
    times.append(time.perf_counter() - t0)
print(f"step 0    : {times[0]:7.1f} s   trace + compile the whole step into one XLA program, then run")
print("steps 1-9 :", " ".join(f"{t * 1e3:.1f}" for t in times[1:10]), "ms")

t0 = time.perf_counter()
for _ in range(50): loss = train_step(model, opt, *nb())     # no waiting inside the loop: Python runs ahead
loss.block_until_ready(); dt = (time.perf_counter() - t0) / 50
tok_s = B * T / dt
flops = 6 * n_params + 12 * 6 * T * 384                      # training FLOPs per token: 6N + attention
print(f"steady    : {dt * 1e3:7.1f} ms/step   {tok_s:,.0f} tokens/s")
print(f"compute   : {flops / 1e6:.1f} MFLOP/token x {tok_s:,.0f} tokens/s = {tok_s * flops / 1e12:.1f} TFLOP/s")
print(f"MFU       : {tok_s * flops / 197e12:.1%} of the v5e's 197 TFLOP/s bf16 peak")'''

C["train"] = '''model = GPT(rngs=nnx.Rngs(0))                     # fresh weights + fresh optimizer: one clean 2,500-step run
opt = nnx.Optimizer(model, tx, wrt=nnx.Param)     # same shapes, so train_step is already compiled

t0 = time.perf_counter()
for step in range(STEPS + 1):
    if step % 500 == 0:
        print(f"step {step:5d}   val loss {val_loss():.3f}   {time.perf_counter() - t0:4.0f} s")
    if step < STEPS:
        loss = train_step(model, opt, *nb())
print(f"final train loss {float(loss):.3f} | {STEPS:,} steps x {B * T:,} tokens in {time.perf_counter() - t0:.0f} s")'''

C["sample"] = '''@nnx.jit
def next_logits(m, ctx): return m(ctx)[:, -1, :]          # always a (1, 256) window: compiles once

def generate(prompt, n_new, key, temp=0.8):
    ids = [stoi[c] for c in prompt]
    for _ in range(n_new):
        ctx = np.zeros((1, T), np.int32); w = ids[-T:]; ctx[0, -len(w):] = w   # left-pad to a fixed shape
        key, sk = jax.random.split(key)
        ids.append(int(jax.random.categorical(sk, next_logits(model, jnp.asarray(ctx))[0] / temp)))
    return decode(ids)

model.eval()
print(generate("ROMEO:\\n", 400, jax.random.key(42)))
model.train();'''

# ---------------------------------------------------------------- 5. checkpoint, precision, profile
C["orbax"] = '''import os, warnings
from orbax.checkpoint import v1 as ocp
warnings.filterwarnings("ignore", message="Sharding info not provided")   # harmless: one chip, nothing to shard

path = os.path.abspath("ckpt")
ocp.save(path, nnx.state(model), overwrite=True)                       # the model's state is just a pytree
abstract = nnx.state(nnx.eval_shape(lambda: GPT(rngs=nnx.Rngs(1))))   # shapes + dtypes only, no memory used
model2 = nnx.merge(nnx.graphdef(model), ocp.load(path, abstract))      # structure + restored arrays = a model

model.eval(); model2.eval(); x, y = VAL[0]
print(f"val loss  original {float(eval_step(model, x, y)):.6f}   restored {float(eval_step(model2, x, y)):.6f}")
model.train()
size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(path) for f in fs)
print(f"checkpoint: {size / 1e6:.1f} MB on disk")
!ls ckpt'''

C["precision"] = '''a = jax.random.normal(jax.random.key(1), (2048, 2048))      # float32 inputs
b = jax.random.normal(jax.random.key(2), (2048, 2048))
ref = np.asarray(a, np.float64) @ np.asarray(b, np.float64)   # the exact answer, in float64 on the host

print(f"{'precision':10s} {'bf16 passes on TPU':>18s} {'max error':>10s}")
for prec, passes in [("default", 1), ("high", 3), ("highest", 6)]:
    out = jnp.dot(a, b, precision=prec)
    print(f"{prec:10s} {passes:18d} {np.abs(np.asarray(out) - ref).max():10.1e}")'''

C["profile"] = '''for _ in range(3): train_step(model, opt, *nb())          # already compiled: warm
with jax.profiler.trace("jax-trace", create_perfetto_trace=True):
    for i in range(5):
        with jax.profiler.StepTraceAnnotation("train", step_num=i):
            loss = train_step(model, opt, *nb())
    loss.block_until_ready()
print("trace files:", sum(len(fs) for _, _, fs in os.walk("jax-trace")))
%load_ext tensorboard
%tensorboard --logdir jax-trace'''

# fallback if the TensorBoard iframe stays blank in Colab: the same trace, read headless by the XProf CLI
C["profile_top"] = '''import json, os, subprocess
sess = sorted(os.listdir("jax-trace/plugins/profile"))[-1]
res = subprocess.run(["xprof", "get_top_hlo_ops", "--logdir", "jax-trace", "--session_id", sess, "--limit", "8"],
                     capture_output=True, text=True)       # stderr = XProf's own log lines
top = json.loads(res.stdout)["top_by_time"]
print(f"{'HLO op (5 training steps)':52s} {'category':16s} {'ms':>8s} {'x':>4s}")
for r in top:
    print(f"{r['name'][-52:]:52s} {r['category'][:16]:16s} {r['total_self_time_ms']:8.2f} {r['occurrences']:4d}")'''

# ---------------------------------------------------------------- 6. Pallas: below XLA
C["pallas_add"] = '''from jax.experimental import pallas as pl            # (jax >= 0.12.1 also: from jax import pallas as pl)
from jax.experimental.pallas import tpu as pltpu

def add_kernel(x_ref, y_ref, o_ref):                 # refs point at on-chip memory: read, add, write
    o_ref[...] = x_ref[...] + y_ref[...]

a8 = jnp.arange(8 * 128, dtype=jnp.float32).reshape(8, 128)
out = pl.pallas_call(add_kernel, out_shape=jax.ShapeDtypeStruct(a8.shape, a8.dtype))(a8, a8)
print(out[0, :6], "| equals a + a:", bool(jnp.allclose(out, a8 + a8)))'''

C["pallas_mm"] = '''import functools

def mm_kernel(x_ref, y_ref, z_ref, acc_ref, *, nk):   # one program = one (bm x bn) tile of the output
    @pl.when(pl.program_id(2) == 0)
    def _(): acc_ref[...] = jnp.zeros_like(acc_ref)    # first k-step: zero the float32 accumulator
    acc_ref[...] += jnp.dot(x_ref[...], y_ref[...], preferred_element_type=jnp.float32)   # on the MXU
    @pl.when(pl.program_id(2) == nk - 1)
    def _(): z_ref[...] = acc_ref[...].astype(z_ref.dtype)   # last k-step: write the tile back to HBM

@functools.partial(jax.jit, static_argnames=["bm", "bk", "bn"])
def matmul(x, y, *, bm=128, bk=128, bn=128):
    m, k = x.shape; n = y.shape[1]
    return pl.pallas_call(functools.partial(mm_kernel, nk=k // bk),
        out_shape=jax.ShapeDtypeStruct((m, n), x.dtype),
        grid=(m // bm, n // bn, k // bk),                # the loop nest Pallas runs over tiles
        in_specs=[pl.BlockSpec((bm, bk), lambda i, j, k: (i, k)),      # which tile of x each program reads
                  pl.BlockSpec((bk, bn), lambda i, j, k: (k, j))],     # ... and of y
        out_specs=pl.BlockSpec((bm, bn), lambda i, j, k: (i, j)),
        scratch_shapes=[pltpu.VMEM((bm, bn), jnp.float32)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel", "arbitrary")))(x, y)

x = jax.random.normal(jax.random.key(1), (1024, 1024), jnp.bfloat16)
y = jax.random.normal(jax.random.key(2), (1024, 1024), jnp.bfloat16)
ref = jnp.dot(x, y, preferred_element_type=jnp.float32)
print(f"Pallas vs XLA, relative error: {float(jnp.abs(matmul(x, y) - ref).max() / jnp.abs(ref).max()):.1e}   (bf16 output rounding)")'''

C["pallas_sweep"] = '''def bench(fn, *a, n=10):
    fn(*a).block_until_ready(); t0 = time.perf_counter()     # first call compiles
    for _ in range(n): out = fn(*a)
    out.block_until_ready(); return (time.perf_counter() - t0) / n

kernels = {"Pallas, 128/128/128 tiles": functools.partial(matmul, bm=128, bk=128, bn=128),
           "Pallas, 512/1024/1024 tiles": functools.partial(matmul, bm=512, bk=1024, bn=1024),
           "XLA, x @ y": jax.jit(lambda a, b: a @ b)}
print(f"{'N':>5}  {'kernel':28s} {'TFLOP/s':>8s} {'% of 197 peak':>14s}")
for N in (1024, 4096, 8192):
    x = jax.random.normal(jax.random.key(1), (N, N), jnp.bfloat16)
    y = jax.random.normal(jax.random.key(2), (N, N), jnp.bfloat16)
    for name, fn in kernels.items():
        tf = 2 * N**3 / bench(fn, x, y) / 1e12
        print(f"{N:5d}  {name:28s} {tf:8.1f} {tf / 197:14.1%}")'''

# ---------------------------------------------------------------- 7. scale out: sharding on 8 simulated devices
C["shard_file"] = '''%%writefile shard8.py
import jax
jax.config.update("jax_num_cpu_devices", 8)          # 8 simulated devices; must come before any JAX work
import jax.numpy as jnp
print(len(jax.devices()), "simulated CPU devices on one machine (not TPUs): the same code runs on a TPU slice")

mesh = jax.make_mesh((4, 2), ("data", "model"))      # a 4 x 2 grid of devices with named axes
jax.set_mesh(mesh)
x = jax.device_put(jnp.arange(32.).reshape(8, 4), jax.P("data", "model"))
print("x:", jax.typeof(x))                           # the sharding is part of the type
jax.debug.visualize_array_sharding(x)

w = jax.device_put(jnp.ones((4, 16)), jax.P("model", None))
@jax.jit
def layer(x, w): return jnp.dot(x, w, out_sharding=jax.P("data", None))
y = layer(x, w); print("y:", jax.typeof(y))
hlo = layer.lower(x, w).compile().as_text()
ar = [l.split(", channel_id")[0].strip() for l in hlo.splitlines() if "all-reduce(" in l]
print("XLA inserted:", ar[0] if ar else "no all-reduce")     # the collective we never wrote

@jax.shard_map(out_specs=jax.P())                     # manual mode: write the per-device code yourself
def global_sum(xs): return jax.lax.psum(xs.sum(), ("data", "model"))
print("psum over 8 devices:", global_sum(x), "== x.sum():", x.sum())'''

C["shard_pitfall"] = '''%%writefile -a shard8.py

emb = jax.device_put(jnp.ones((65, 8)), jax.P())                          # a replicated embedding table
ids = jax.device_put(jnp.zeros((8, 4), jnp.int32), jax.P("data", None))   # token ids, split over "data"
try: jax.jit(lambda e, i: e[i])(emb, ids)                                # explicit mode won't guess the result's sharding
except Exception as ex: print("pitfall:", type(ex).__name__, "->", str(ex).split(" to provide")[0])
fixed = jax.jit(lambda e, i: e.at[i].get(out_sharding=jax.P("data", None, None)))(emb, ids)   # so we say it
print("fix    :", jax.typeof(fixed))'''

C["shard_run"] = '''!JAX_PLATFORMS=cpu python shard8.py'''

# ---------------------------------------------------------------- 8. ship it
C["export"] = '''from jax import export

def f2(x): return jnp.sin(x) * 2.0 + x.sum()
exp = export.export(jax.jit(f2), platforms=["tpu", "cpu"])(jax.ShapeDtypeStruct((3,), jnp.float32))
blob = exp.serialize()                             # StableHLO + metadata, as bytes
open("f2.jaxexport", "wb").write(blob)
print("platforms:", exp.platforms, "|", len(blob), "bytes")
print("\\n".join(l.strip().split(" loc(")[0][:110] for l in exp.mlir_module().splitlines() if "stablehlo." in l))
print("called here:", export.deserialize(blob).call(jnp.ones(3)))'''

C["reload_file"] = '''%%writefile reload.py
import jax, jax.numpy as jnp
from jax import export
exp = export.deserialize(open("f2.jaxexport", "rb").read())     # no Python source of f2 in this program
print("a fresh", jax.devices()[0].platform, "process:", exp.call(jnp.ones(3)))'''

C["reload_run"] = '''!JAX_PLATFORMS=cpu python reload.py'''

C["cpu_backend"] = '''cpu = jax.devices("cpu")[0]                        # every JAX process also has the host CPU as a backend
with jax.default_device(cpu):                      # same model code, same train_step: now on the CPU
    model_c = GPT(rngs=nnx.Rngs(0)); opt_c = nnx.Optimizer(model_c, tx, wrt=nnx.Param)
    ct = []
    for i in range(4):
        x, y = nb(); t0 = time.perf_counter()
        loss_c = train_step(model_c, opt_c, x, y); loss_c.block_until_ready()
        ct.append(time.perf_counter() - t0)
assert loss_c.devices() == {cpu}, "this step did not run on the CPU"
cpu_tok_s = B * T / np.median(ct[1:])
print(f"CPU backend: step 0 {ct[0]:.1f} s (compile), then {np.median(ct[1:]):.2f} s/step = {cpu_tok_s:,.0f} tokens/s")
print(f"TPU        : {dt:.3f} s/step = {tok_s:,.0f} tokens/s  ->  {tok_s / cpu_tok_s:.0f}x the host CPU")'''

C["chart"] = '''import matplotlib.pyplot as plt

runs = {"PyTorch fp32, T4 GPU": 47_147,                    # measured in our PyTorch video (free Colab T4)
        "PyTorch fp16 AMP, T4 GPU": 157_808,
        "PyTorch AMP + compile, T4 GPU": 181_867,
        "JAX, same notebook, CPU backend": cpu_tok_s,
        "JAX + XLA, bf16, TPU v5e-1": tok_s}
for k, r in runs.items():
    print(f"{k:32s} {r:>10,.0f} tokens/s   x{r / 181_867:5.2f}")

fig, ax = plt.subplots(figsize=(9, 3.4))
ax.barh(list(runs)[::-1], [r / 1e3 for r in runs.values()][::-1],
        color=["#f59e0b", "#9ca3af", "#60a5fa", "#60a5fa", "#60a5fa"])
for i, r in enumerate(list(runs.values())[::-1]):
    ax.text(r / 1e3, i, f"  {r / 1e3:,.0f}k", va="center")
ax.set_xlabel("training speed (thousand tokens/s): same model, batch and optimizer; different chips")
ax.margins(x=0.12); ax.spines[["top", "right"]].set_visible(False)
plt.show()'''

ORDER = ["install", "versions",
         "jaxpr", "sharp_bits", "per_example",
         "stablehlo", "fused_hlo", "cost", "jit_cache", "async",
         "prng_pytree",
         "grain", "model", "gpt", "init", "optimizer", "val",
         "speed", "train", "sample",
         "orbax", "precision", "profile",
         "pallas_add", "pallas_mm", "pallas_sweep",
         "shard_file", "shard_pitfall", "shard_run",
         "export", "reload_file", "reload_run", "cpu_backend", "chart"]
OPTIONAL = ["profile_top"]   # run right after "profile" only if the TensorBoard Profile tab does not render
# No Runtime > Restart needed, unless something imported flax before `install` (then: restart, run from `versions`).
