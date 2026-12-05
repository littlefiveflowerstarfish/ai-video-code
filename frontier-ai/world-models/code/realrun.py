"""Run the notebook cells locally once and export real frames for the scenes into web/real/."""
import sys, os, json, time
os.environ.setdefault("MPLBACKEND", "Agg")
V = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.makedirs(V + "/assets/sim", exist_ok=True); os.chdir(V + "/assets/sim"); sys.path.insert(0, V + "/tools")
from cells import C
import matplotlib.pyplot as plt; plt.show = lambda *a, **k: plt.close("all")
import numpy as np
from PIL import Image
ns = {}
log = {}
for k in ["collect", "vae", "recon", "encode", "rnn"]:
    t = time.time(); exec(C[k], ns); log[k] = round(time.time() - t, 1)
torch, frames, Z, actions, vae, rnn, dev = (ns[x] for x in ["torch", "frames", "Z", "actions", "vae", "rnn", "dev"])
exec(C["dream"].split("test = 92")[0], ns); dream = ns["dream"]
R = V + "/web/real"
def save(a, path, up=4):
    a = np.asarray(a); a = (a * 255).astype(np.uint8) if a.dtype != np.uint8 else a
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(np.kron(a, np.ones((up, up, 1), np.uint8))).save(path)
F = frames.view(100, 300, 3, 64, 64)
# raw 96x96 game frames (what the car sees) for the data scene
env = ns["env"]
o96 = [ns["drive"](seed)[0] for seed in (3,)][0]
for i in range(0, 300, 30): save(o96[i], f"{R}/game/g_{i//30:02d}.png", up=3)
# recon pairs
with torch.no_grad():
    idx = list(range(0, 30000, 3750))
    x = frames[idx].to(dev).float() / 255; mu, _ = vae.encode(x); y = vae.decode(mu)
for i in range(8):
    save(x[i].permute(1, 2, 0).cpu().numpy(), f"{R}/recon/real_{i}.png"); save(y[i].permute(1, 2, 0).cpu().numpy(), f"{R}/recon/vae_{i}.png")
codes = mu.cpu().numpy().round(2).tolist()
# pick the held-out drive whose dream starts closest to reality and ends furthest from it (illustrative example)
best = None
for d in range(90, 100):
    for sd in range(4):
        torch.manual_seed(sd); im = dream(Z[d], actions[d, :140]); rl = F[d, 21:141].permute(0, 2, 3, 1).numpy() / 255
        e = np.abs(im - rl).mean((1, 2, 3)); score = e[60:].mean() - 2 * e[:15].mean()
        if best is None or score > best[0]: best = (score, d, sd)
_, D, SD = best; print("chosen drive", D, "seed", SD)
torch.manual_seed(SD)
real = F[D, 21:141].permute(0, 2, 3, 1).numpy(); im = dream(Z[D], actions[D, :140])
for i in range(120):
    save(real[i], f"{R}/dream/real_{i:03d}.png"); save(im[i], f"{R}/dream/dream_{i:03d}.png")
for i in range(21): save(F[D, i].permute(1, 2, 0).numpy(), f"{R}/dream/warm_{i:02d}.png")
err = [float(np.abs(im[i] - real[i] / 255).mean()) for i in range(120)]
# you drive in the dream
torch.manual_seed(0)
my = torch.cat([actions[96, :20], torch.tensor([[-0.8, 0.5, 0.0]] * 40 + [[0.8, 0.5, 0.0]] * 40)])
ride = dream(Z[96], my)
for i in range(80): save(ride[i], f"{R}/steer/s_{i:03d}.png")
# temperature
for temp in (0.1, 1.0, 1.6):
    torch.manual_seed(0); clip = dream(Z[97], actions[97, :100], temperature=temp)
    for i in range(80): save(clip[i], f"{R}/temp/t{temp}_{i:03d}.png")
# latent traversal: slide one of the 32 numbers (the dims that vary most across the data), decode
torch.save({"vae": vae.state_dict(), "rnn": rnn.state_dict()}, V + "/assets/sim/weights.pt")
Zf = Z.reshape(-1, 32); sd = Zf.std(0); top = sd.argsort(descending=True)[:4].tolist()
base = Z[92, 25].clone()
trav = {}
with torch.no_grad():
    for d in top:
        vals = torch.linspace(-2.5, 2.5, 11)
        zs = base.repeat(11, 1); zs[:, d] = base[d] + vals * sd[d]
        ims = vae.decode(zs.to(dev)).permute(0, 2, 3, 1).cpu().numpy()
        for j in range(11): save(ims[j], f"{R}/slide/d{d:02d}_{j:02d}.png")
        trav[int(d)] = [round(float(x), 2) for x in zs[:, d]]
meta = dict(vae_params=sum(p.numel() for p in vae.parameters()), rnn_params=sum(p.numel() for p in rnn.parameters()),
            frames=int(frames.shape[0]), drives=100, steps_per_drive=300, z=32, timings_s=log, dream_err=err,
            example_code=codes[0], slide_dims=list(trav.keys()), slide_values=trav, dream_actions=actions[D, 20:140].numpy().round(3).tolist(), dream_drive=D, dream_seed=SD)
json.dump(meta, open(f"{R}/meta.json", "w"), indent=1)
print(json.dumps({k: v for k, v in meta.items() if k not in ("dream_err", "dream_actions", "example_code")}))
print("err every 10:", [round(e, 3) for e in err[::10]])
