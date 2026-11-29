import argparse
import time

import numpy as np
import pandas as pd

import blade_model as bm
import design_eval as de

ap = argparse.ArgumentParser()
ap.add_argument("--samples", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

af = bm.load_airfoils()
df = pd.read_csv(a.samples)
shape_cols = [f"c{i}" for i in range(6)] + [f"t{i}" for i in range(6)]
refs, rows, t0 = {}, [], time.time()
for _, r in df.iterrows():
    key = (round(r.A, 6), round(r.k, 6))
    if key not in refs:
        refs[key] = de.site_reference(af, r.A, r.k)
    x = np.r_[r[shape_cols].to_numpy(float), r.D, r.SP]
    try:
        e = de.evaluate_design(x, af, r.A, r.k, refs[key])
    except Exception:
        e = {"aep_gwh": np.nan, "coe_index": np.nan, "mass": np.nan, "defl": np.nan, "rating_mw": np.nan, "cf": np.nan}
    rows.append(e)
out = pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
out["feasible"] = (out.defl <= 1.01) & out.rating_mw.between(1.5 - 1e-6, 5.0 + 1e-6)
out.to_csv(a.out, index=False)
print(f"evaluated {len(out)} designs in {time.time() - t0:.0f} s; feasible: {100 * out.feasible.mean():.0f}%")