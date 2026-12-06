import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import ml_data as md

torch.set_num_threads(2)


def logit(u, eps=1e-3):
    u = np.clip(u, eps, 1 - eps)
    return np.log(u / (1 - u))


def mlp(i, o, h=128):
    return nn.Sequential(nn.Linear(i, h), nn.LeakyReLU(0.2), nn.Linear(h, h), nn.LeakyReLU(0.2), nn.Linear(h, o))


def grad_pen(D, real, fake, c):
    a = torch.rand(real.size(0), 1)
    xh = (a * real + (1 - a) * fake).requires_grad_(True)
    g = torch.autograd.grad(D(torch.cat([xh, c], 1)).sum(), xh, create_graph=True)[0]
    return ((g.norm(2, dim=1) - 1) ** 2).mean()


ap = argparse.ArgumentParser()
ap.add_argument("--data", default="dataset_v1")
ap.add_argument("--splits", nargs="+", default=["held_out", "real_test"])
ap.add_argument("--n", type=int, default=40)
ap.add_argument("--iters", type=int, default=8000)
ap.add_argument("--zdim", type=int, default=8)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="samples_cwgan.csv")
a = ap.parse_args()
torch.manual_seed(a.seed)
np.random.seed(a.seed)

df = md.load(a.data)
tr, va = df[df.split == "train"], df[df.split == "held_out"]
prep = lambda d: (torch.tensor(logit(md.to_unit(d)), dtype=torch.float32), torch.tensor(md.cond_matrix(d), dtype=torch.float32))
Xtr, Ctr = prep(tr)
Xva, Cva = prep(va)
mu_x, sd_x = Xtr.mean(0), Xtr.std(0) + 1e-6
Xtr, Xva = (Xtr - mu_x) / sd_x, (Xva - mu_x) / sd_x

G, D = mlp(a.zdim + 3, 13), mlp(13 + 3, 1)
oG = torch.optim.Adam(G.parameters(), lr=1e-4, betas=(0.5, 0.9))
oD = torch.optim.Adam(D.parameters(), lr=1e-4, betas=(0.5, 0.9))
gen = lambda c: G(torch.cat([torch.randn(c.size(0), a.zdim), c], 1))
best, best_state = 1e9, None
for it in range(1, a.iters + 1):
    for _ in range(5):
        idx = torch.randint(0, len(Xtr), (128,))
        x, c = Xtr[idx], Ctr[idx]
        with torch.no_grad():
            f = gen(c)
        loss = D(torch.cat([f, c], 1)).mean() - D(torch.cat([x, c], 1)).mean() + 10.0 * grad_pen(D, x, f, c)
        oD.zero_grad()
        loss.backward()
        oD.step()
    idx = torch.randint(0, len(Xtr), (128,))
    c = Ctr[idx]
    lg = -D(torch.cat([gen(c), c], 1)).mean()
    oG.zero_grad()
    lg.backward()
    oG.step()
    if it % 500 == 0:
        with torch.no_grad():
            gap = abs(D(torch.cat([Xva, Cva], 1)).mean() - D(torch.cat([gen(Cva), Cva], 1)).mean()).item()
        if it >= 1500 and gap < best:
            best, best_state = gap, {k: v.clone() for k, v in G.state_dict().items()}
        print(f"iter {it:5d}  held-out critic gap {gap:7.3f}  best {best:7.3f}", flush=True)
G.load_state_dict(best_state)

man = pd.read_csv(a.data + "/manifest.csv")
man = man[man.split.isin(a.splits)]
parts = []
for _, r in man.iterrows():
    c = torch.tensor(md.cond_matrix(pd.DataFrame([r])), dtype=torch.float32).repeat(a.n, 1)
    with torch.no_grad():
        z = gen(c) * sd_x + mu_x
    u = 1.0 / (1.0 + np.exp(-z.numpy()))
    shape, sp = md.from_unit(u, np.full(a.n, r.D))
    d = pd.DataFrame(shape, columns=md.SHAPE)
    d.insert(0, "ctx_id", int(r.ctx_id))
    d["A"], d["k"], d["D"], d["SP"] = r.A, r.k, r.D, sp
    parts.append(d)
pd.concat(parts).to_csv(a.out, index=False)
print(f"wrote {a.n * len(parts)} cWGAN-GP designs to {a.out}")