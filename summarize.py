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
df["group"] = np.where(df.ctx_id >= 9000, "real sites", "held-out synthetic")

for grp, g in list(df.groupby("group")) + [("all contexts", df)]:
    t = g.groupby(["method", "seed"])[["hv_ratio", "feasible_%", "igd"]].mean()
    t = t.groupby("method").agg(["mean", "std"]).round(3)
    print(f"\n=== {grp}: mean over contexts, then mean and std over seeds ===")
    print(t.to_string())

pc = df.groupby(["method", "ctx_id"])[["hv_ratio", "igd"]].mean().reset_index()
print("\n=== paired comparisons across contexts (seed-averaged) ===")
for a, b in (("flow", "cvae"), ("cvae", "cgauss"), ("flow", "cgauss"), ("cvae", "nsga_b400"),("cwgan", "cvae"),("cwgan", "cgauss"),("cwganbig", "cvae"),("cvae","nsga_b1600"), ("cvae","nsga_b800"), ("flow","nsga_b1600"),("cwganbig","flow")):
    x, y = pc[pc.method == a].set_index("ctx_id"), pc[pc.method == b].set_index("ctx_id")
    for col in ("hv_ratio", "igd"):
        diff = x[col] - y[col]
        print(f"{a} vs {b} on {col}: mean difference {diff.mean():+.3f}, Wilcoxon p = {wilcoxon(x[col], y[col]).pvalue:.4f}")