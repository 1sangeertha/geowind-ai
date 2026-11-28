import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/uswtdb.csv", low_memory=False)
print("columns:", list(df.columns))
print("turbines in file:", len(df))

df = df.dropna(subset=["t_cap", "t_rd", "t_hh", "p_year"])
df = df[(df.t_cap >= 1000) & (df.t_cap <= 8000) & (df.t_rd >= 50) & (df.p_year >= 2010)].copy()
df["sp"] = df.t_cap * 1000.0 / (np.pi * (df.t_rd / 2) ** 2)      # specific power, W/m2
df["hub_ratio"] = df.t_hh / df.t_rd
df["period"] = pd.cut(df.p_year, [2009, 2014, 2019, 2100], labels=["2010-14", "2015-19", "2020+"])

q = [0.05, 0.25, 0.5, 0.75, 0.95]
for per, g in df.groupby("period", observed=True):
    print(f"\n=== {per}: {len(g)} turbines ===")
    for col, lab in (("t_cap", "rated power (kW)"), ("t_rd", "rotor diameter (m)"),
                     ("sp", "specific power (W/m2)"), ("hub_ratio", "hub height / diameter")):
        v = g[col].quantile(q).round(2).tolist()
        print(f"  {lab:24s} 5/25/50/75/95%: {v}")

recent = df[df.period == "2020+"]
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
ax[0].hist(recent.t_rd, bins=30, color="#5E8C93"); ax[0].set_xlabel("Rotor diameter (m)")
ax[1].hist(recent.sp, bins=30, color="#5E8C93"); ax[1].set_xlabel("Specific power (W/m2)")
ax[2].scatter(recent.t_rd, recent.sp, s=3, alpha=.3, color="#34505F"); ax[2].set_xlabel("Rotor diameter (m)"); ax[2].set_ylabel("Specific power (W/m2)")
fig.suptitle("Installed US onshore fleet, 2020 and later")
fig.tight_layout(); fig.savefig("fleet_ranges.png", dpi=150); plt.show()