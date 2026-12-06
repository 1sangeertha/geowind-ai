import argparse
import glob

import numpy as np
import pandas as pd


def pareto(F):
    keep = np.ones(len(F), bool)
    for i in range(len(F)):
        if keep[i]:
            dom = np.all(F >= F[i], axis=1) & np.any(F > F[i], axis=1)
            keep &= ~dom
    return F[keep]


def hv2d(F, ref):
    F = F[(F[:, 0] < ref[0]) & (F[:, 1] < ref[1])]
    if len(F) == 0:
        return 0.0
    F = F[np.argsort(F[:, 0])]
    hv, best = 0.0, ref[1]
    for f1, f2 in F:
        if f2 < best:
            hv += (ref[0] - f1) * (best - f2)
            best = f2
    return hv


ap = argparse.ArgumentParser()
ap.add_argument("--ref_dataset", nargs="+", default=["dataset_pilot2"])
ap.add_argument("--evaluated", required=True)
ap.add_argument("--name", default="method")
a = ap.parse_args()

ref = pd.concat([pd.read_csv(f) for d in a.ref_dataset for f in glob.glob(d + "/ctx_*.csv")])
ev = pd.read_csv(a.evaluated)
rows = []
for cid, g in ev.groupby("ctx_id"):
    fr = ref[ref.ctx_id == cid][["coe_index", "mass"]].to_numpy()
    lo, hi = fr.min(0), fr.max(0)
    span = np.where(hi - lo > 1e-9, hi - lo, 1.0)
    norm = lambda F: (F - lo) / span
    rp = np.array([1.1, 1.1])
    hv_ref = hv2d(pareto(norm(fr)), rp)
    ok = g[g.feasible]
    if len(ok) == 0:
        rows.append([cid, 0.0, 0.0, np.nan, 0])
        continue
    Fm = pareto(norm(ok[["coe_index", "mass"]].to_numpy()))
    igd = np.mean([np.min(np.linalg.norm(Fm - p, axis=1)) for p in norm(fr)])
    rows.append([cid, hv2d(Fm, rp) / hv_ref, 100 * g.feasible.mean(), igd, len(Fm)])
res = pd.DataFrame(rows, columns=["ctx_id", "hv_ratio", "feasible_%", "igd", "n_nondominated"])
res.to_csv(a.evaluated.replace("eval_", "res_"), index=False)
print(f"\n{a.name}: per context")
print(res.round(3).to_string(index=False))
print(f"\n{a.name}: mean hypervolume ratio {res.hv_ratio.mean():.3f} (1.0 = as good as NSGA-II), "
      f"mean feasibility {res['feasible_%'].mean():.0f}%, mean IGD {res.igd.mean():.3f} (lower is better)")