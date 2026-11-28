import time
import numpy as np
import pandas as pd
import blade_model as bm
import design_eval as de

af = bm.load_airfoils()
row = pd.read_csv("sites.csv").iloc[3]          # Gadag
A, k = row["A"], row["k"]
ref = de.site_reference(af, A, k)
print(f"Site {row['name']}: NREL AEP {ref['aep']:.2f} GWh")

c, t = bm.fit_ctrl(bm.CHORD_REF, 6), bm.fit_ctrl(bm.THETA_REF, 6)
sp_nrel = 5e6 / (np.pi * 63.0 ** 2)
r = de.evaluate_design(np.r_[c, t, 126.0, sp_nrel], af, A, k, ref)
print("\nNREL 5 MW check (expect cost index 1.00, mass 1.00, deflection about 1.00):")
print({kk: round(v, 3) for kk, v in r.items()})

print("\nTypical recent turbine: D 130 m, 230 W/m2")
r = de.evaluate_design(np.r_[c, t, 130.0, 230.0], af, A, k, ref)
print({kk: round(v, 3) for kk, v in r.items()})

rng = np.random.default_rng(0)
t0 = time.time()
for _ in range(5):
    x = np.r_[c * rng.uniform(.8, 1.2), t, rng.uniform(100, 160), rng.uniform(180, 320)]
    de.evaluate_design(x, af, A, k, ref)
print(f"\nTime per evaluation: {(time.time() - t0) / 5:.2f} s")