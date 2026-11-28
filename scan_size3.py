import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import blade_model as bm
import turbine_model as tm
import cost_model as cm

sites = pd.read_csv("sites.csv")
af = bm.load_airfoils()
S_GRID = np.array([0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5])
SP_GRID = np.array([120, 160, 200, 250, 300, 400, 500.0])        # W/m2
D = 2 * bm.Rtip * S_GRID
rating = SP_GRID[None, :] * (np.pi * (D / 2) ** 2)[:, None] / 1e6   # MW

fig, ax = plt.subplots(2, 3, figsize=(15, 7))
for a, (_, row) in zip(ax.ravel(), sites.iterrows()):
    A, k = row["A"], row["k"]
    ref_aep = tm.aep_scaled(bm.CHORD_REF, bm.THETA_REF, 1.0, 5.0, af, A, k)
    aep = np.full(rating.shape, np.nan)
    for i, s in enumerate(S_GRID):
        for j in range(len(SP_GRID)):
            if 1.0 <= rating[i, j] <= 7.0:
                aep[i, j] = tm.aep_scaled(bm.CHORD_REF, bm.THETA_REF, s, rating[i, j], af, A, k)
    print(f"\n{row['name']}")
    for fcr in (0.12, 0.065):
        ref = cm.cost_breakdown(5000.0, 126.0, ref_aep, fixed_charge_rate=fcr)["coe"]
        idx = np.full(rating.shape, np.nan)
        for i in range(len(D)):
            for j in range(len(SP_GRID)):
                if np.isfinite(aep[i, j]):
                    idx[i, j] = cm.cost_breakdown(1000 * rating[i, j], D[i], aep[i, j],
                                                  fixed_charge_rate=fcr)["coe"] / ref
        i, j = np.unravel_index(np.nanargmin(idx), idx.shape)
        near = np.where(idx <= 1.02 * np.nanmin(idx))
        edge = i in (0, len(D) - 1) or j in (0, len(SP_GRID) - 1)
        print(f"  FCR {fcr}: best D {D[i]:.0f} m, SP {SP_GRID[j]:.0f} W/m2, {rating[i, j]:.1f} MW, "
              f"index {idx[i, j]:.3f}{'  <-- ON GRID EDGE' if edge else ''}")
        print(f"          within 2% of best: D {D[near[0]].min():.0f} to {D[near[0]].max():.0f} m, "
              f"SP {SP_GRID[near[1]].min():.0f} to {SP_GRID[near[1]].max():.0f} W/m2")
        if fcr == 0.12:
            pc = a.pcolormesh(D, SP_GRID, idx.T, shading="nearest")
            a.plot(D[i], SP_GRID[j], "w*", markersize=15, markeredgecolor="k")
            a.set_title(row["name"], fontsize=10)
            a.set_xlabel("Rotor diameter (m)")
            a.set_ylabel("Specific power (W/m2)")
            fig.colorbar(pc, ax=a)
fig.suptitle("Cost-of-energy index vs NREL 5 MW (CSM cost, FCR 0.12); star = best")
fig.tight_layout()
fig.savefig("size_scan3.png", dpi=150)
plt.show()