import argparse

import numpy as np
import pandas as pd
import torch
import zuko

import ml_data as md

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="flow.pt")
    ap.add_argument("--data", default="dataset_pilot2")
    ap.add_argument("--splits", nargs="+", default=["held_out"])
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--out", default="samples_flow.csv")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)

    ck = torch.load(a.ckpt, weights_only=False)
    flow = zuko.flows.NSF(features=13, context=3, transforms=ck["transforms"], hidden_features=(ck["hidden"],) * 2)
    flow.load_state_dict(ck["state"])
    flow.eval()
    man = pd.read_csv(a.data + "/manifest.csv")
    man = man[man.split.isin(a.splits)]
    parts = []
    for _, r in man.iterrows():
        c = torch.tensor(md.cond_matrix(pd.DataFrame([r])), dtype=torch.float32)
        with torch.no_grad():
            z = flow(c).sample((a.n,))[:, 0, :] * ck["sd"] + ck["mu"]
        u = 1.0 / (1.0 + np.exp(-z.numpy()))
        shape, sp = md.from_unit(u, np.full(a.n, r.D))
        d = pd.DataFrame(shape, columns=md.SHAPE)
        d.insert(0, "ctx_id", int(r.ctx_id))
        d["A"], d["k"], d["D"], d["SP"] = r.A, r.k, r.D, sp
        parts.append(d)
    pd.concat(parts).to_csv(a.out, index=False)
    print(f"wrote {sum(len(p) for p in parts)} designs for {len(parts)} contexts to {a.out}")