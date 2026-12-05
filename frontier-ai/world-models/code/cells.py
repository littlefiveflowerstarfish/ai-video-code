"""Colab cells for "World models" hands-on: a tiny Ha & Schmidhuber-style world model on CarRacing (free T4).
V = a VAE that squeezes each frame to 32 numbers, M = an LSTM that predicts the next 32 numbers from (z, action).
Then we let M "dream": no game engine, only the model, decoded back into pictures."""
C = {}

C["install"] = '''!pip -q install "gymnasium[box2d]"'''

C["collect"] = '''import gymnasium as gym, numpy as np, torch, time
import torch.nn.functional as F
torch.manual_seed(0)

env = gym.make("CarRacing-v3")

def road_x(obs):
    """Where is the grey road in the strip just ahead of the car? (None if we lost it)"""
    band = obs[55:70].astype(int)
    grey = (abs(band[..., 0] - band[..., 1]) < 12) & (band[..., 0] > 80) & (band[..., 0] < 130)
    cols = np.where(grey.any(0))[0]
    return cols.mean() if len(cols) else None

def drive(seed, steps=300):
    """A simple driver: steer toward the road, plus random wobbles so the data also has mistakes."""
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    frames, actions, wobble = [], [], 0.0
    for t in range(50 + steps):                      # the first 50 frames are the zoom-in intro
        if t % 15 == 0:
            wobble = rng.normal(0, 0.4) if rng.random() < 0.5 else 0.0
        x = road_x(obs)
        steer = np.clip((x - 48) / 12 if x is not None else 0.5, -1, 1) + wobble
        a = np.array([np.clip(steer, -1, 1), 0.35 if t % 2 == 0 else 0.0, 0.0], dtype=np.float32)
        obs, *_ = env.step(a)
        if t >= 50:
            frames.append(obs); actions.append(a)
    return np.stack(frames), np.stack(actions)

t0 = time.time()
episodes = [drive(seed) for seed in range(100)]
frames = torch.tensor(np.stack([f for f, _ in episodes]))           # (100, 300, 96, 96, 3) uint8
actions = torch.tensor(np.stack([a for _, a in episodes]))          # (100, 300, 3)
frames = F.interpolate(frames.flatten(0, 1).permute(0, 3, 1, 2).float(), size=64).byte()   # 64x64 like the paper
print(f"{len(episodes)} drives, {frames.shape[0]:,} frames in {time.time()-t0:.0f} s")'''

C["vae"] = '''import torch.nn as nn
dev = "cuda"

class VAE(nn.Module):                                # V: picture -> 32 numbers -> picture
    def __init__(s, z=32):
        super().__init__()
        s.enc = nn.Sequential(nn.Conv2d(3, 32, 4, 2), nn.ReLU(), nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
                              nn.Conv2d(64, 128, 4, 2), nn.ReLU(), nn.Conv2d(128, 256, 4, 2), nn.ReLU(), nn.Flatten())
        s.mu, s.logvar, s.fc = nn.Linear(1024, z), nn.Linear(1024, z), nn.Linear(z, 1024)
        s.dec = nn.Sequential(nn.ConvTranspose2d(1024, 128, 5, 2), nn.ReLU(), nn.ConvTranspose2d(128, 64, 5, 2), nn.ReLU(),
                              nn.ConvTranspose2d(64, 32, 6, 2), nn.ReLU(), nn.ConvTranspose2d(32, 3, 6, 2), nn.Sigmoid())
    def encode(s, x):
        h = s.enc(x); return s.mu(h), s.logvar(h)
    def decode(s, z):
        return s.dec(s.fc(z)[:, :, None, None])
    def forward(s, x):
        mu, lv = s.encode(x); z = mu + torch.randn_like(mu) * (0.5 * lv).exp()
        return s.decode(z), mu, lv

vae = VAE().to(dev); opt = torch.optim.Adam(vae.parameters(), 1e-3)
print(f"VAE: {sum(p.numel() for p in vae.parameters())/1e6:.1f}M parameters")
t0 = time.time()
for epoch in range(15):
    for idx in torch.randperm(len(frames)).split(256):
        x = frames[idx].to(dev).float() / 255
        recon, mu, lv = vae(x)
        rec = F.mse_loss(recon, x, reduction="sum") / len(x)
        kl = (-0.5 * (1 + lv - mu**2 - lv.exp()).sum(1)).clamp(min=0.5 * 32).mean()   # free bits, as in the paper
        opt.zero_grad(); (rec + kl).backward(); opt.step()
    print(f"epoch {epoch+1}: reconstruction {rec.item():.1f}  KL {kl.item():.1f}   [{time.time()-t0:.0f} s]")'''

C["recon"] = '''import matplotlib.pyplot as plt
vae.eval()
with torch.no_grad():
    x = frames[torch.arange(0, len(frames), len(frames) // 8)[:8]].to(dev).float() / 255
    mu, _ = vae.encode(x); y = vae.decode(mu)
fig, ax = plt.subplots(2, 8, figsize=(16, 4.4))
for i in range(8):
    ax[0, i].imshow(x[i].permute(1, 2, 0).cpu()); ax[1, i].imshow(y[i].permute(1, 2, 0).cpu())
    ax[0, i].axis("off"); ax[1, i].axis("off")
ax[0, 0].set_title("real frame", loc="left"); ax[1, 0].set_title("rebuilt from 32 numbers", loc="left")
plt.tight_layout(); plt.show()'''

C["encode"] = '''with torch.no_grad():
    Z = torch.cat([vae.encode(frames[i:i + 1000].to(dev).float() / 255)[0] for i in range(0, len(frames), 1000)])
Z = Z.view(100, 300, 32).cpu()
print("each drive is now", tuple(Z.shape[1:]), "numbers instead of", tuple(frames.shape[1:]), "pixels per frame")'''

C["rnn"] = '''class MDNRNN(nn.Module):                            # M: (z now, action) -> a guess about z next
    def __init__(s, z=32, a=3, h=256, k=5):
        super().__init__()
        s.k, s.z = k, z
        s.lstm = nn.LSTM(z + a, h, batch_first=True)
        s.head = nn.Linear(h, k * (2 * z + 1))       # 5 possible futures: weight, mean, spread
    def forward(s, z, a, state=None):
        out, state = s.lstm(torch.cat([z, a], -1), state)
        p = s.head(out)
        logw, mu, logsig = p[..., :s.k], p[..., s.k:s.k + s.k * s.z], p[..., s.k + s.k * s.z:]
        sh = (*p.shape[:-1], s.k, s.z)
        return logw.log_softmax(-1), mu.view(sh), logsig.view(sh).clamp(-5, 2), state

rnn = MDNRNN().to(dev); opt = torch.optim.Adam(rnn.parameters(), 1e-3)
print(f"MDN-RNN: {sum(p.numel() for p in rnn.parameters())/1e6:.2f}M parameters")
train = range(0, 90)                                 # drives 90-99 are kept for testing
t0 = time.time()
for epoch in range(300):
    for start in range(0, 300 - 33, 32):
        z = Z[list(train), start:start + 33].to(dev); a = actions[list(train), start:start + 33].to(dev)
        logw, mu, logsig, _ = rnn(z[:, :-1], a[:, :-1])
        target = z[:, 1:, None, :]
        logp = (-0.5 * ((target - mu) / logsig.exp())**2 - logsig - 0.919).sum(-1)   # log N per mixture
        loss = -(logw + logp).logsumexp(-1).mean() / 32
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(rnn.parameters(), 1.0); opt.step()
    if (epoch + 1) % 50 == 0:
        print(f"epoch {epoch+1}: loss {loss.item():.3f}   [{time.time()-t0:.0f} s]")'''

C["dream"] = '''import imageio, numpy as np
from IPython.display import Video, display

def dream(z_real, acts, warm=20, temperature=1.0):
    """Show M the first `warm` real frames, then let it imagine every next frame from the actions alone."""
    state, out = None, []
    with torch.no_grad():
        for t in range(warm):                                    # warm-up: real frames fill M's memory
            *_, state = rnn(z_real[t][None, None].to(dev), acts[t][None, None].to(dev), state)
        z = z_real[warm][None, None].to(dev)
        for a in acts[warm:]:                                    # from here on: pure imagination
            logw, mu, logsig, state = rnn(z, a[None, None].to(dev), state)
            k = torch.distributions.Categorical(logits=logw[0, 0] / temperature).sample()
            z = (mu[0, 0, k] + logsig[0, 0, k].exp() * temperature**0.5 * torch.randn(32, device=dev))[None, None]
            out.append(z[0, 0])
        return vae.decode(torch.stack(out)).permute(0, 2, 3, 1).cpu().numpy()

test = 92                                                        # a drive the model never trained on
torch.manual_seed(1)
imagined = (dream(Z[test], actions[test, :140]) * 255).astype(np.uint8)
real = frames.view(100, 300, 3, 64, 64)[test, 21:141].permute(0, 2, 3, 1).numpy()
side = np.concatenate([real, np.full((120, 64, 4, 3), 255, np.uint8), imagined], 2)
imageio.mimsave("dream.mp4", np.kron(side, np.ones((4, 4, 1), np.uint8)), fps=15)
print("left: the real game   right: the world model's dream (same steering, no game engine)")
display(Video("dream.mp4", embed=True))'''

C["steer"] = '''# Now YOU drive inside the dream: hard left, then hard right. The game engine is not running at all.
my_actions = torch.cat([actions[96, :20], torch.tensor([[-0.8, 0.5, 0.0]] * 40 + [[0.8, 0.5, 0.0]] * 40)])
torch.manual_seed(0)
ride = (dream(Z[96], my_actions) * 255).astype(np.uint8)
imageio.mimsave("my_dream.mp4", np.kron(ride, np.ones((4, 4, 1), np.uint8)), fps=15)
display(Video("my_dream.mp4", embed=True))'''

C["temperature"] = '''# Temperature = how much randomness M adds when it imagines. Same start, same actions:
fig, ax = plt.subplots(3, 8, figsize=(16, 6.4))
for row, temp in enumerate([0.1, 1.0, 1.6]):
    torch.manual_seed(0)
    clip = dream(Z[97], actions[97, :100], temperature=temp)
    for i in range(8):
        ax[row, i].imshow(clip[i * 10]); ax[row, i].axis("off")
    ax[row, 0].set_title(f"temperature {temp}", loc="left")
plt.tight_layout(); plt.show()'''
