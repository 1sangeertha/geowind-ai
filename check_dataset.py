import glob
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

folder = sys.argv[1] if len(sys.argv) > 1 else "dataset_pilot2"
df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(folder + "/ctx_*.csv"))])
print("contexts:", df.ctx_id.nunique(), " designs:", len(df))
print(df.groupby("ctx_id").agg(A=("A", "first"), k=("k", "first"), D=("D", "first"), n=("coe_index", "size"),
                               best_coe=("coe_index", "min"), min_mass=("mass", "min"),
                               SP_med=("SP", "median")).round(2))
print(df[["SP", "rating_mw", "cf", "coe_index", "mass", "defl"]].describe().round(3).loc[["min", "50%", "max"]])
area = np.pi * (df.D / 2) ** 2
lo = np.maximum(160.0, 1.5e6 / area); hi = np.minimum(320.0, 5e6 / area)
at = (df.SP - lo < 0.01 * (hi - lo)) | (hi - df.SP < 0.01 * (hi - lo))
print("\nDesigns at a specific-power bound:", round(100 * at.mean()), "%")
print("Spearman correlation of specific power with site A:", round(df.SP.corr(df.A, method="spearman"), 2))
print("Spearman correlation of cost index with site A:", round(df.coe_index.corr(df.A, method="spearman"), 2))
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
sc = ax[0].scatter(df.mass, df.coe_index, c=df.A, s=10); fig.colorbar(sc, ax=ax[0], label="site A (m/s)")
ax[0].set_xlabel("Blade mass index (shape only)"); ax[0].set_ylabel("Cost-of-energy index")
sc = ax[1].scatter(df.A, df.SP, c=df.D, s=10); fig.colorbar(sc, ax=ax[1], label="rotor diameter (m)")
ax[1].set_xlabel("Site A (m/s)"); ax[1].set_ylabel("Specific power (W/m2)")
sc = ax[2].scatter(df.k, df.mass, c=df.A, s=10); ax[2].set_xlabel("Site k"); ax[2].set_ylabel("Blade mass index")
fig.tight_layout(); fig.savefig(folder + "_check.png", dpi=150); plt.show()