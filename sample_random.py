import argparse

import numpy as np
import pandas as pd

import ml_data as md

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="dataset_pilot2")
ap.add_argument("--splits", nargs="+", default=["held_out"])
ap.add_argument("--n", type=int, default=50)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="samples_random.csv")
a = ap.parse_args()

rng = np.random.default_rng(a.seed)
man = pd.read_csv(a.data + "/manifest.csv")
man = man[man.split.isin(a.splits)]
parts = []
for _, r in man.iterrows():
    shape, sp = md.from_unit(rng.random((a.n, 13)), np.full(a.n, r.D))
    d = pd.DataFrame(shape, columns=md.SHAPE)
    d.insert(0, "ctx_id", int(r.ctx_id))
    d["A"], d["k"], d["D"], d["SP"] = r.A, r.k, r.D, sp
    parts.append(d)
pd.concat(parts).to_csv(a.out, index=False)
print(f"wrote {a.n * len(parts)} random designs for {len(parts)} contexts to {a.out}")