"""PyTorch stack walkthrough notebook (free Colab T4), cell by cell: exactly what viewers see typed in Colab.
Dry-run locally with experiments/run_local.py (torch 2.14.1+cu130 / triton 3.8.0 as on Colab; T4-like memory, fp16 only).
Story: build a small GPT from tensors -> make it fast (AMP + torch.compile) -> train it on Shakespeare -> look inside
(Triton kernel, attention kernels, memory, data loading) -> scale out (DDP / FSDP2 on 2 processes) -> shrink (torchao)
-> ship (torch.export -> AOTInductor .pt2, ONNX; ExecuTorch .pte after a restart)."""
C = {}

# ---------------------------------------------------------------- setup
C["gpu"] = '''!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader'''

C["install"] = '''%time !pip install -q -U "torchao==0.18.0" onnx onnxscript onnxruntime'''

C["versions"] = '''import torch, triton, torchao, os, sys
print("python ", sys.version.split()[0])
print("torch  ", torch.__version__, "| CUDA", torch.version.cuda, "| triton", triton.__version__, "| torchao", torchao.__version__)
print("GPU    ", torch.cuda.get_device_name(), "| compute capability", torch.cuda.get_device_capability())
print("CPUs   ", len(os.sched_getaffinity(0)))
print("bf16 in hardware?", torch.cuda.is_bf16_supported(including_emulation=False))'''

# ---------------------------------------------------------------- 1. tensors
C["tensors"] = '''x = torch.arange(12.).view(3, 4)          # 12 numbers in one block of memory, seen as 3 rows x 4 columns
t = x.t()                                  # transpose: no copy, just a new way of reading the same memory
print(x.stride(), t.stride(), "same memory?", x.data_ptr() == t.data_ptr())
print("t is contiguous?", t.is_contiguous())

big = torch.zeros(1).expand(1_000_000_000)   # a billion numbers...
print(big.shape, "stride", big.stride(), "->", big.untyped_storage().nbytes(), "bytes of memory")'''

C["dispatch"] = '''from torch.utils._python_dispatch import TorchDispatchMode

class ShowOps(TorchDispatchMode):           # sits in the dispatcher and prints every low-level (ATen) op
    def __torch_dispatch__(self, op, types, args=(), kwargs=None):
        print("  ", op)
        return op(*args, **(kwargs or {}))

lin = torch.nn.Linear(4, 2)
inp = torch.randn(3, 4)
with ShowOps():
    loss = torch.nn.functional.gelu(lin(inp)).pow(2).mean()'''

C["autograd"] = '''def walk(fn, depth=0):                     # the graph autograd recorded while the forward pass ran
    print("   " * depth + type(fn).__name__)
    for nxt, _ in fn.next_functions:
        if nxt is not None:
            walk(nxt, depth + 1)

walk(loss.grad_fn)
loss.backward()                              # walks that graph backwards: chain rule, op by op
print("weight.grad:", lin.weight.grad.shape)'''

# ---------------------------------------------------------------- 2. data + model
C["data"] = '''import urllib.request
url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
text = urllib.request.urlopen(url).read().decode()
chars = sorted(set(text)); V = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
decode = lambda ids: "".join(chars[i] for i in ids)
print(f"{len(text):,} characters, {V} different symbols")
print(text[:120])

DEV = "cuda"
data = torch.tensor([stoi[c] for c in text], device=DEV)   # the whole dataset lives on the GPU
n = int(0.9 * len(data)); split = {"train": data[:n], "val": data[n:]}

def batch(name, B=64, T=256):
    d = split[name]; i = torch.randint(len(d) - T - 1, (B,), device=DEV)
    pos = i[:, None] + torch.arange(T + 1, device=DEV)
    w = d[pos]
    return w[:, :-1], w[:, 1:]               # inputs, and the same text shifted by one = targets'''

C["model"] = '''import torch.nn as nn, torch.nn.functional as F

class Block(nn.Module):
    def __init__(s, d, heads, p):
        super().__init__(); s.heads, s.p = heads, p
        s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.qkv, s.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        s.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d), nn.Dropout(p))

    def forward(s, x):
        B, T, C = x.shape
        q, k, v = s.qkv(s.ln1(x)).view(B, T, 3, s.heads, C // s.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=s.p if s.training else 0.0)
        x = x + F.dropout(s.proj(a.transpose(1, 2).reshape(B, T, C)), s.p, s.training)
        return x + s.mlp(s.ln2(x))

class GPT(nn.Module):
    def __init__(s, vocab, d=384, heads=6, layers=6, T=256, p=0.2):
        super().__init__(); s.T = T
        s.tok, s.pos = nn.Embedding(vocab, d), nn.Embedding(T, d)
        s.blocks = nn.Sequential(*[Block(d, heads, p) for _ in range(layers)])
        s.ln, s.head = nn.LayerNorm(d), nn.Linear(d, vocab, bias=False)

    def forward(s, idx, targets=None):
        x = s.tok(idx) + s.pos(torch.arange(idx.shape[1], device=idx.device))
        logits = s.head(s.ln(s.blocks(x)))
        if targets is None:
            return logits
        return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1))

    @torch.no_grad()
    def generate(s, idx, n):
        for _ in range(n):
            probs = F.softmax(s(idx[:, -s.T:])[:, -1], dim=-1)
            idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
        return idx

'''

C["untrained"] = '''model = GPT(V).to(DEV)
print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters")
print(decode(model.eval().generate(torch.zeros((1, 1), dtype=torch.long, device=DEV), 80)[0].tolist()))'''

# ---------------------------------------------------------------- 3. make it fast
C["bench"] = '''import time

def bench(m, amp, steps=30, warmup=5):
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, fused=True)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    torch.cuda.reset_peak_memory_stats()
    for i in range(warmup + steps):
        if i == warmup:
            torch.cuda.synchronize(); t0 = time.perf_counter()
        x, y = batch("train")
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            loss = m(x, y)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize(); dt = (time.perf_counter() - t0) / steps
    return dict(ms=dt * 1e3, tok_s=64 * 256 / dt, GB=torch.cuda.max_memory_allocated() / 2**30)

R = {}
R["fp32"] = bench(GPT(V).to(DEV), amp=False)
R["fp16 AMP"] = bench(GPT(V).to(DEV), amp=True)
t0 = time.time()
R["AMP + compile"] = bench(torch.compile(GPT(V).to(DEV)), amp=True)
print(f"(compiling took about {time.time() - t0 - 35 * R['AMP + compile']['ms'] / 1e3:.0f} s)\\n")
for k, r in R.items():
    print(f"{k:14} {r['ms']:6.1f} ms/step  {r['tok_s']:9,.0f} tokens/s  {r['GB']:.2f} GB   x{R['fp32']['ms'] / r['ms']:.2f}")'''

C["scaler"] = '''fp16 = torch.finfo(torch.float16)
print("fp16 range:", fp16.tiny, "...", fp16.max)
g = torch.tensor(1e-8)                       # a small gradient, normal in training
print("1e-8 in fp16:", g.half().item())      # underflows to zero: the update is lost
print("1e-8 x 65536 in fp16:", (g * 65536).half().item())   # scaled up first: survives
print("GradScaler starts at", torch.amp.GradScaler("cuda").get_scale())'''

C["train"] = '''torch.manual_seed(0)
model = GPT(V).to(DEV)
fast = torch.compile(model)                  # same weights, compiled forward + backward
ITERS = 2500
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.99), weight_decay=0.1, fused=True)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=ITERS, pct_start=0.05)
scaler = torch.amp.GradScaler("cuda")

@torch.no_grad()
def val_loss(m, n=20):
    m.eval()
    with torch.autocast("cuda", dtype=torch.float16):
        l = sum(m(*batch("val")).item() for _ in range(n)) / n
    m.train(); return l

t0 = time.time()
for it in range(ITERS + 1):
    if it % 500 == 0:
        print(f"step {it:5d}   val loss {val_loss(model):.3f}   {time.time() - t0:4.0f} s")
    if it == ITERS:
        break
    x, y = batch("train")
    with torch.autocast("cuda", dtype=torch.float16):
        loss = fast(x, y)
    scaler.scale(loss).backward()
    scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
torch.save(model.state_dict(), "gpt.pt")'''

C["sample"] = '''torch.manual_seed(42)
model.eval()
with torch.autocast("cuda", dtype=torch.float16):
    out = model.generate(torch.tensor([[stoi["\\n"]]], device=DEV), 500)
print(decode(out[0].tolist()))'''

# ---------------------------------------------------------------- 4. under the hood
C["triton"] = '''from torch._inductor.utils import run_and_get_code

def f(x):                                    # three ops in eager mode = three trips through GPU memory
    return F.gelu(F.layer_norm(x, (384,))) * 2

_, (code,) = run_and_get_code(torch.compile(f), torch.randn(4096, 384, device=DEV))
kernel = code[code.index("@triton.jit"):].split("'" * 3)[0]    # the Triton kernel Inductor wrote
print(kernel)'''

C["sdpa"] = '''import warnings
from torch.nn.attention import sdpa_kernel, SDPBackend
from triton.testing import do_bench

q = k = v = torch.randn(8, 6, 2048, 64, device=DEV, dtype=torch.float16)
for b in [SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]:
    with sdpa_kernel(b), warnings.catch_warnings(record=True) as why:
        warnings.simplefilter("always")
        try:
            torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
            ms = do_bench(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True))
            print(f"{b.name:20} {ms:6.2f} ms   extra memory {(torch.cuda.max_memory_allocated() - base) / 2**20:5.0f} MB")
        except RuntimeError:
            reason = next((str(w.message) for w in why if "requires" in str(w.message) or "support" in str(w.message)), "")
            print(f"{b.name:20} not available on this GPU   {reason[:70]}")'''

C["memory"] = '''import numpy as np, matplotlib.pyplot as plt
plt.style.use("dark_background")

def step():
    x, y = batch("train")
    with torch.autocast("cuda", dtype=torch.float16):
        loss = fast(x, y)
    scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)

base = torch.cuda.memory_allocated()
torch.cuda.memory._record_memory_history(max_entries=200_000)   # record every allocation and free
for _ in range(3):
    step()
torch.cuda.synchronize()
snap = torch.cuda.memory._snapshot(); torch.cuda.memory._record_memory_history(enabled=None)
ev = [e for e in snap["device_traces"][0] if e["action"] in ("alloc", "free_completed")]
mem = (base + np.cumsum([e["size"] if e["action"] == "alloc" else -e["size"] for e in ev])) / 2**20
plt.figure(figsize=(9, 3.2)); plt.plot(mem, lw=1.5)
plt.xlabel("allocation events (3 training steps)"); plt.ylabel("GPU memory in use (MB)"); plt.show()
print(f"weights + Adam state: {base / 2**20:.0f} MB   peak during a step: {mem.max():.0f} MB")'''

C["profile"] = '''from torch.profiler import profile, ProfilerActivity

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    step(); torch.cuda.synchronize()
print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=10, max_name_column_width=48))'''

C["dataloader"] = '''import torchvision, torchvision.transforms.v2 as T
from torchvision.io import encode_jpeg, decode_jpeg
from torch.utils.data import Dataset, DataLoader

jpegs = [encode_jpeg(torch.randint(0, 256, (3, 320, 320), dtype=torch.uint8)) for _ in range(256)]   # stand-in photos
augment = T.Compose([T.RandomResizedCrop(224), T.RandomHorizontalFlip(), T.ToDtype(torch.float32, scale=True)])

class Photos(Dataset):                        # the usual image pipeline: decode + augment on the CPU, per sample
    def __len__(s):
        return 100_000
    def __getitem__(s, i):
        return augment(decode_jpeg(jpegs[i % 256]))

net = torchvision.models.resnet18().to(DEV)   # a real GPU training step to feed
sgd = torch.optim.SGD(net.parameters(), lr=0.01)
def gpu_step(x):
    with torch.autocast("cuda", dtype=torch.float16):
        net(x).float().mean().backward()
    sgd.step(); sgd.zero_grad()

x = torch.stack([Photos()[i] for i in range(64)]).to(DEV); gpu_step(x)
torch.cuda.synchronize(); t0 = time.time()
for _ in range(20):
    gpu_step(x)                               # same batch again and again: no loading at all
torch.cuda.synchronize(); print(f"GPU alone       {20 * 64 / (time.time() - t0):4.0f} images/s")

for w in [0, 2]:
    dl = iter(DataLoader(Photos(), batch_size=64, num_workers=w, pin_memory=True))
    next(dl); t0 = time.time()                # (skip worker start-up)
    for _ in range(20):
        gpu_step(next(dl).to(DEV, non_blocking=True))
    torch.cuda.synchronize(); print(f"num_workers={w}   {20 * 64 / (time.time() - t0):4.0f} images/s")'''

# ---------------------------------------------------------------- 5. scale out
C["dist_file"] = '''%%writefile dist_demo.py
import torch, torch.nn as nn, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

dist.init_process_group("gloo")                      # 2 processes on the CPU stand in for 2 GPUs
r = dist.get_rank(); torch.manual_seed(0)
def say(msg):                                        # print rank by rank, in order
    for i in range(2):
        if r == i: print(f"rank {r}: {msg}", flush=True)
        dist.barrier()

t = torch.tensor([float(r + 1)])
dist.all_reduce(t)                                   # every process ends with the sum
say(f"all_reduce(1, 2) -> {t.item()}")

ddp = DDP(nn.Linear(8, 4))                           # DDP: a full copy on each process
ddp(torch.randn(4, 8) + r).sum().backward()          # different data on each rank...
say(f"DDP gradient {[round(g, 3) for g in ddp.module.weight.grad[0, :3].tolist()]}")   # ...same averaged gradient

mesh = init_device_mesh("cpu", (2,))
net = nn.Sequential(nn.Linear(8, 64), nn.Linear(64, 4))
fully_shard(net, mesh=mesh)                          # FSDP2: each process keeps only a slice
w = net[0].weight
say(f"FSDP2 keeps {tuple(w.to_local().shape)} of {tuple(w.shape)}  {type(w).__name__} {w.placements}")
dist.destroy_process_group()'''

C["dist_run"] = '''!torchrun --nproc_per_node=2 dist_demo.py 2>&1 | grep "^rank"'''

# ---------------------------------------------------------------- 6. shrink: torchao
C["torchao"] = '''import copy, io
from torchao.quantization import quantize_, Int8WeightOnlyConfig

def size_mb(m):
    buf = io.BytesIO(); torch.save(m.state_dict(), buf); return buf.tell() / 1e6

@torch.no_grad()
def val_half(m, n=20):
    torch.manual_seed(0); return sum(m(*batch("val")).item() for _ in range(n)) / n

half = copy.deepcopy(model).half().eval()
q8 = copy.deepcopy(half)
quantize_(q8, Int8WeightOnlyConfig())                # every nn.Linear weight -> int8 + one scale per row
print(type(q8.blocks[0].qkv.weight).__name__)
print(f"fp16 : {size_mb(half):5.1f} MB   val loss {val_half(half):.3f}")
print(f"int8 : {size_mb(q8):5.1f} MB   val loss {val_half(q8):.3f}")'''

C["int4"] = '''from torchao.quantization import Int4WeightOnlyConfig
try:
    quantize_(copy.deepcopy(model).bfloat16(), Int4WeightOnlyConfig(group_size=32, int4_packing_format="tile_packed_to_4d"))
except Exception as e:
    print(type(e).__name__ + ":", str(e)[:200])'''

# ---------------------------------------------------------------- 7. ship
C["export"] = '''from torch.export import export, Dim

raw = model.float().eval()
ex = (torch.randint(0, V, (1, 256), device=DEV),)
ep = export(raw, ex, dynamic_shapes=({1: Dim("T", min=2, max=256)},))   # the whole program, as one graph
print(ep.range_constraints)
print(len(ep.graph.nodes), "nodes, for example:")
for node in [n for n in ep.graph.nodes if n.op == "call_function"][:6]:
    print("  ", node.target)'''

C["aoti"] = '''%time pkg = torch._inductor.aoti_compile_and_package(ep, package_path="gpt.pt2")
!ls -lh gpt.pt2
runner = torch._inductor.aoti_load_package("gpt.pt2")        # no Python model code needed any more
print("same output?", torch.allclose(runner(*ex), raw(*ex), atol=1e-3))
print(f"eager {do_bench(lambda: raw(*ex)):.2f} ms   vs   .pt2 {do_bench(lambda: runner(*ex)):.2f} ms per forward")'''

C["onnx"] = '''import onnxruntime as ort
cpu_model, cpu_in = copy.deepcopy(raw).cpu(), ex[0].cpu()
torch.onnx.export(cpu_model, (cpu_in,), dynamo=True).save("gpt.onnx")
!ls -lh gpt.onnx
sess = ort.InferenceSession("gpt.onnx")
out = sess.run(None, {sess.get_inputs()[0].name: cpu_in.numpy()})[0]
print("ONNX Runtime output", out.shape, " max diff vs PyTorch:", abs(out - cpu_model(cpu_in).detach().numpy()).max())'''

C["chart"] = '''fig, ax = plt.subplots(figsize=(9, 3.2))
names = list(R); vals = [R[k]["tok_s"] / 1e3 for k in names]
ax.barh(names[::-1], vals[::-1], color=["#f59e0b", "#60a5fa", "#9ca3af"])
for i, v in enumerate(vals[::-1]):
    ax.text(v, i, f"  {v:.0f}k", va="center")
ax.set_xlabel("training speed (thousand tokens / s), same GPU, same model"); plt.show()'''

# ---------------------------------------------------------------- 8. ExecuTorch (needs torch 2.15: install, restart, reload)
C["et_install"] = '''%time !pip install -q executorch==1.6.0'''
# -> Runtime > Restart session (executorch pins torch==2.15.0)

C["et_reload"] = '''import torch, urllib.request                    # fresh session: torch is now the version ExecuTorch needs
print("torch", torch.__version__)
text = urllib.request.urlopen("https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt").read().decode()
V = len(set(text))'''

C["et_load"] = '''raw = GPT(V)                                 # (the GPT class: cell above, run again)
raw.load_state_dict(torch.load("gpt.pt", map_location="cpu")); raw.eval()
print("trained weights loaded from gpt.pt")'''

C["executorch"] = '''import os
from executorch.exir import to_edge_transform_and_lower
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.runtime import Runtime

x = torch.randint(0, V, (1, 256))
prog = to_edge_transform_and_lower(torch.export.export(raw, (x,)), partitioner=[XnnpackPartitioner()]).to_executorch()
open("gpt.pte", "wb").write(prog.buffer)
print(f"gpt.pte: {os.path.getsize('gpt.pte') / 1e6:.1f} MB")

method = Runtime.get().load_program("gpt.pte").load_method("forward")   # the on-device runtime, here on the CPU
out = method.execute([x])[0]
print("max diff vs PyTorch:", (out - raw(x)).abs().max().item())'''

ORDER = ["gpu", "install", "versions",
         "tensors", "dispatch", "autograd",
         "data", "model", "untrained",
         "bench", "scaler", "train", "sample",
         "triton", "sdpa", "memory", "profile", "dataloader",
         "dist_file", "dist_run",
         "torchao", "int4",
         "export", "aoti", "onnx", "chart"]
ET_ORDER = ["et_install", "et_reload", "model", "et_load", "executorch"]   # after Runtime > Restart session
