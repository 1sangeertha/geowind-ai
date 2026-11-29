import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

import ml_data as md


def logit(u, eps=1e-3):
    u = np.clip(u, eps, 1 - eps)
    return np.log(u / (1 - u))


ap = argparse.ArgumentParser()
ap.add_argument("--data", default="dataset_pilot2")
ap.add_argument("--splits", nargs="+", default=["held_out"])
ap.add_argument("--n", type=int, default=50)
ap.add_argument("--alpha", type=float, default=1.0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="samples_cgauss.csv")
a = ap.parse_args()

df = md.load(a.data)
tr = df[df.split == "train"]
X, C = logit(md.to_unit(tr)), md.cond_matrix(tr)
model = make_pipeline(PolynomialFeatures(2), StandardScaler(), Ridge(alpha=a.alpha)).fit(C, X)
cov = np.cov((X - model.predict(C)).T) + 1e-6 * np.eye(13)
rng = np.random.default_rng(a.seed)
man = pd.read_csv(a.data + "/manifest.csv")
man = man[man.split.isin(a.splits)]
parts = []
for _, r in man.iterrows():
    mean = model.predict(md.cond_matrix(pd.DataFrame([r])))[0]
    u = 1.0 / (1.0 + np.exp(-rng.multivariate_normal(mean, cov, size=a.n)))
    shape, sp = md.from_unit(u, np.full(a.n, r.D))
    d = pd.DataFrame(shape, columns=md.SHAPE)
    d.insert(0, "ctx_id", int(r.ctx_id))
    d["A"], d["k"], d["D"], d["SP"] = r.A, r.k, r.D, sp
    parts.append(d)
pd.concat(parts).to_csv(a.out, index=False)
print(f"wrote {a.n * len(parts)} conditional-Gaussian designs to {a.out}")