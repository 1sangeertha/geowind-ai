import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import blade_model as bm
import turbine_model as tm
import cost_model as cm

sites = pd.read_csv("sites.csv")
af = bm.load_airfoils()
S_GRID = np.array([0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4])
P_GRID = np.array([2.0, 3.0, 4.0, 5.0, 6.0])
D = 2 * bm.Rtip * S_GRID

aep, ref_aep = {}, {}
for _, row in sites.iterrows():
    M = np.zeros((len(S_GRID), len(P_GRID)))
    for i, s in enumerate(S_GRID):
        for j, p in enumerate(P_GRID):
            M[i, j] = tm.aep_scaled(bm.CHORD_REF, bm.THETA_REF, s, p, af, row["A"], row["k"])
    aep[row["name"]] = M
    ref_aep[row["name"]] = tm.aep_scaled(bm.CHORD_REF, bm.THETA_REF, 1.0, 5.0, af, row["A"], row["k"])
    print("done:", row["name"])

store = {}
for nf in (0.85, 0.90, 0.95):
    print(f"\n=== net energy factor {nf} ===")
    for name, M in aep.items():
        ref = cm.cost_breakdown(5000.0, 126.0, ref_aep[name], net_factor=nf)["coe"]
        idx = np.array([[cm.cost_breakdown(1000 * P_GRID[j], D[i], M[i, j], net_factor=nf)["coe"] / ref
                         for j in range(len(P_GRID))] for i in range(len(S_GRID))])
        i, j = np.unravel_index(np.argmin(idx), idx.shape)
        sp = P_GRID[j] * 1e6 / (np.pi * (D[i] / 2) ** 2)
        cf = 100 * M[i, j] * 1e6 / (P_GRID[j] * 1e3 * 8760)
        print(f"{name:28s} best: D {D[i]:.0f} m, {P_GRID[j]:.0f} MW, specific power {sp:.0f} W/m2, "
              f"CF {cf:.0f}%, cost index {idx[i, j]:.3f}")
        if nf == 0.90:
            store[name] = (idx, i, j)

fig, ax = plt.subplots(2, 3, figsize=(15, 7))
for a, (name, (idx, i, j)) in zip(ax.ravel(), store.items()):
    pc = a.pcolormesh(D, P_GRID, idx.T, shading="nearest")
    a.plot(D[i], P_GRID[j], "w*", markersize=15, markeredgecolor="k")
    a.set_title(name, fontsize=10)
    a.set_xlabel("Rotor diameter (m)")
    a.set_ylabel("Rated power (MW)")
    fig.colorbar(pc, ax=a)
fig.suptitle("Cost-of-energy index vs NREL 5 MW (NREL CSM cost model, net factor 0.90); star = best")
fig.tight_layout()
fig.savefig("size_scan2.png", dpi=150)
plt.show()