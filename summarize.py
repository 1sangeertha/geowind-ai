import glob
import re

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

parts = []
for f in glob.glob("res_*_s*.csv"):
    m = re.match(r"res_(.+)_s(\d+)\.csv", f)
    d = pd.read_csv(f)
    d["method"], d["seed"] = m.group(1), int(m.group(2))
    parts.append(d)
df = pd.concat(parts)
df = df[df.method != "cwgan_big"]
df["group"] = np.where(df.ctx_id >= 9000, "real sites", "held-out synthetic")
cols = ["hv_ratio", "feasible_%", "igd"]


def table(g, methods):
    t = g[g.method.isin(methods)].groupby(["method", "seed"])[cols].mean()
    out = t.groupby("method").agg(["mean", "std"]).round(3)
    out[("n_seeds", "")] = t.groupby("method").size()
    return out.reindex([m for m in methods if m in out.index])


main = ["random", "nsga_b100", "nsga_b200", "nsga_b400", "nsga_b800", "nsga_b1600",
        "cgauss", "cwgan", "cwganbig", "flow", "cvae"]
for title, g in (("ALL TEST CONTEXTS", df), ("REAL SITES ONLY", df[df.group == "real sites"]),
                 ("HELD-OUT SYNTHETIC ONLY", df[df.group == "held-out synthetic"])):
    print(f"\n=== {title}: mean over contexts, then mean/std over seeds ===")
    print(table(g, main).to_string())

abl = ["abl-full", "abl-nok", "abl-nod", "abl-onlyA", "abl-n100", "abl-n50", "abl-n25", "abl-n10"]
print("\n=== ABLATIONS (CVAE, 20 samples per context, all test contexts) ===")
print(table(df, abl).to_string())

pc = df.groupby(["method", "ctx_id"])[["hv_ratio", "igd"]].mean().reset_index()
print("\n=== paired comparisons across the 39 contexts (seed-averaged) ===")
for a, b in (("flow", "cvae"), ("cvae", "cgauss"), ("flow", "cgauss"), ("cwgan", "cvae"), ("cwganbig", "cvae"),
             ("cwganbig", "flow"), ("cvae", "nsga_b400"), ("cvae", "nsga_b800"), ("cvae", "nsga_b1600"),
             ("flow", "nsga_b1600"), ("abl-nok", "abl-full"), ("abl-nod", "abl-full"), ("abl-onlyA", "abl-full"),
             ("abl-n100", "abl-full"), ("abl-n50", "abl-full")):
    x, y = pc[pc.method == a].set_index("ctx_id"), pc[pc.method == b].set_index("ctx_id")
    if len(x) == 0 or len(y) == 0:
        continue
    idx = x.index.intersection(y.index)
    for col in ("hv_ratio", "igd"):
        diff = x.loc[idx, col] - y.loc[idx, col]
        print(f"{a} vs {b} on {col}: mean difference {diff.mean():+.3f}, Wilcoxon p = {wilcoxon(x.loc[idx, col], y.loc[idx, col]).pvalue:.4f}")

print("\n=== BREAK-EVEN (estimates; assumptions printed) ===")
EVAL_S, N_SAMPLES, CORE_S_PER_CTX = 0.31, 40, 16755 * 6 / 168
bud = np.array([100, 200, 400, 800, 1600])
hv = np.array([df[df.method == f"nsga_b{b}"].groupby("seed").hv_ratio.mean().mean() for b in bud])
for name in ("cvae", "flow"):
    target = df[df.method == name].groupby("seed").hv_ratio.mean().mean()
    need = float(np.exp(np.interp(target, hv, np.log(bud))))
    nsga_s, model_s = need * EVAL_S, N_SAMPLES * EVAL_S + 0.07
    n_train = pd.read_csv("dataset_v1/manifest.csv").query("split == 'train'").shape[0]
    one_off = n_train * CORE_S_PER_CTX
    print(f"{name}: hypervolume {target:.3f} is matched by NSGA-II at about {need:.0f} evaluations "
          f"({nsga_s / 60:.1f} min) against {model_s:.0f} s for the model per context; one-off data cost "
          f"{n_train} training contexts x {CORE_S_PER_CTX:.0f} core-s = {one_off / 3600:.1f} core-hours; "
          f"break-even after about {one_off / (nsga_s - model_s):.0f} new contexts")
print(f"(assumptions: {EVAL_S} s per physics evaluation, {N_SAMPLES} designs verified per context, "
      f"{CORE_S_PER_CTX:.0f} core-seconds per dataset context)")