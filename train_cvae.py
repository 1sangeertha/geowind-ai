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


class CVAE(nn.Module):
    def __init__(self, zdim=4, h=128):
        super().__init__()
        self.zdim = zdim
        self.enc = nn.Sequential(nn.Linear(16, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        self.mu, self.lv = nn.Linear(h, zdim), nn.Linear(h, zdim)
        self.dec = nn.Sequential(nn.Linear(zdim + 3, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 13))

    def forward(self, x, c):
        e = self.enc(torch.cat([x, c], 1))
        mu, lv = self.mu(e), self.lv(e).clamp(-8, 4)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
        return self.dec(torch.cat([z, c], 1)), mu, lv


def loss_fn(m, x, c, beta):
    xr, mu, lv = m(x, c)
    rec = ((xr - x) ** 2).sum(1).mean()
    kl = (-0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1)).mean()
    return rec + beta * kl


ap = argparse.ArgumentParser()
ap.add_argument("--data", default="dataset_pilot2")
ap.add_argument("--splits", nargs="+", default=["held_out"])
ap.add_argument("--n", type=int, default=50)
ap.add_argument("--epochs", type=int, default=400)
ap.add_argument("--zdim", type=int, default=4)
ap.add_argument("--beta", type=float, default=0.1)
ap.add_argument("--patience", type=int, default=50)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="samples_cvae.csv")
a = ap.parse_args()
torch.manual_seed(a.seed)

df = md.load(a.data)
tr, va = df[df.split == "train"], df[df.split == "held_out"]
prep = lambda d: (torch.tensor(logit(md.to_unit(d)), dtype=torch.float32), torch.tensor(md.cond_matrix(d), dtype=torch.float32))
Xtr, Ctr = prep(tr)
Xva, Cva = prep(va)
mu_x, sd_x = Xtr.mean(0), Xtr.std(0) + 1e-6
Xtr, Xva = (Xtr - mu_x) / sd_x, (Xva - mu_x) / sd_x

m = CVAE(a.zdim)
opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-5)
best, wait, best_state = 1e9, 0, None
for ep in range(1, a.epochs + 1):
    m.train()
    perm = torch.randperm(len(Xtr))
    beta = a.beta * min(1.0, ep / 50)
    for i in range(0, len(perm), 256):
        idx = perm[i:i + 256]
        loss = loss_fn(m, Xtr[idx], Ctr[idx], beta)
        opt.zero_grad()
        loss.backward()
        opt.step()
    m.eval()
    with torch.no_grad():
        vl = loss_fn(m, Xva, Cva, a.beta).item()
    if vl < best:
        best, wait = vl, 0
        best_state = {k: v.clone() for k, v in m.state_dict().items()}
    else:
        wait += 1
    if ep % 25 == 0 or ep == 1:
        print(f"epoch {ep:4d}  held-out loss {vl:8.3f}  best {best:8.3f}")
    if wait >= a.patience:
        print(f"early stop at epoch {ep}")
        break
m.load_state_dict(best_state)
m.eval()

man = pd.read_csv(a.data + "/manifest.csv")
man = man[man.split.isin(a.splits)]
parts = []
for _, r in man.iterrows():
    c = torch.tensor(md.cond_matrix(pd.DataFrame([r])), dtype=torch.float32).repeat(a.n, 1)
    with torch.no_grad():
        z = m.dec(torch.cat([torch.randn(a.n, a.zdim), c], 1)) * sd_x + mu_x
    u = 1.0 / (1.0 + np.exp(-z.numpy()))
    shape, sp = md.from_unit(u, np.full(a.n, r.D))
    d = pd.DataFrame(shape, columns=md.SHAPE)
    d.insert(0, "ctx_id", int(r.ctx_id))
    d["A"], d["k"], d["D"], d["SP"] = r.A, r.k, r.D, sp
    parts.append(d)
pd.concat(parts).to_csv(a.out, index=False)
print(f"wrote {a.n * len(parts)} CVAE designs to {a.out}")