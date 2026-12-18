import numpy as np
import pandas as pd

import blade_model as bm
import design_eval as de

af = bm.load_airfoils()
row = pd.read_csv("sites.csv").iloc[3]
ref = de.site_reference(af, row["A"], row["k"])
c, t = bm.fit_ctrl(bm.CHORD_REF, 6), bm.fit_ctrl(bm.THETA_REF, 6)
for scale in (1.0, 0.8):
    for flag in (False, True):
        de.SHAPE_COST = flag
        r = de.evaluate_design(np.r_[c * scale, t, 130.0, 230.0], af, row["A"], row["k"], ref)
        print(f"chord x{scale}, shape-dependent cost {flag!s:5}: cost index {r['coe_index']:.4f}, "
              f"AEP {r['aep_gwh']:.3f}, mass {r['mass']:.3f}")