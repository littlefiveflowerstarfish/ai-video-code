"""Tiny 2D flow matching (rectified flow) on a spiral: real learned trajectories for the FlowPaths scene.

Trains a small MLP v(x, t) to predict (x1 - x0) along straight lines x_t = (1-t) x0 + t x1 (x0 ~ noise, x1 ~ spiral),
then integrates dx/dt = v from 400 noise points with N Euler steps. Writes assets/real/toyflow.json:
  data: 600 spiral points · noise: the 400 start points · paths[k]: list of [x, y] per step (steps = 40)
  pairs: 60 random (noise, data) pairs = the straight training lines · loss: per-200-iteration losses · steps1/steps4: one- and four-step samples
Usage: .venv/bin/python assets/toyflow.py
"""
import json, math
from pathlib import Path
import torch, torch.nn as nn

torch.manual_seed(0)
OUT = Path(__file__).resolve().parent / "real" / "toyflow.json"


def spiral(n):
    t = torch.rand(n) * 3 * math.pi + 0.6
    r = t / (3 * math.pi + 0.6) * 2.2
    x = torch.stack([r * torch.cos(t), r * torch.sin(t)], 1)
    return x + 0.05 * torch.randn_like(x)


net = nn.Sequential(nn.Linear(3, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 2))
opt = torch.optim.Adam(net.parameters(), 1e-3)
losses = []
for it in range(6000):
    x1 = spiral(512); x0 = torch.randn(512, 2); t = torch.rand(512, 1)
    xt = (1 - t) * x0 + t * x1
    loss = ((net(torch.cat([xt, t], 1)) - (x1 - x0)) ** 2).mean()      # predict the velocity of the straight line
    opt.zero_grad(); loss.backward(); opt.step()
    if it % 200 == 0: losses.append(round(loss.item(), 4))


@torch.no_grad()
def sample(z, n):
    x, path = z.clone(), [z.clone()]
    for k in range(n):
        t = torch.full((len(x), 1), k / n)
        x = x + net(torch.cat([x, t], 1)) / n
        path.append(x.clone())
    return path


z = torch.randn(400, 2)
path = sample(z, 40)
r = lambda a: [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in a]
pairs_x0, pairs_x1 = torch.randn(60, 2), spiral(60)
json.dump({"data": r(spiral(600)), "noise": r(z), "paths": [r(p) for p in path],
           "pairs": [[r(pairs_x0)[i], r(pairs_x1)[i]] for i in range(60)],
           "steps1": r(sample(z, 1)[-1]), "steps4": r(sample(z, 4)[-1]), "loss": losses}, open(OUT, "w"))
print("final loss", losses[-1], "->", OUT)
