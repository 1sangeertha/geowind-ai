import numpy as np
import blade_model as bm
import objectives as ob
import turbine_model as tm
import cost_model as cm
import os

D_RANGE, SP_RANGE, P_RANGE_MW = (100.0, 160.0), (160.0, 320.0), (1.5, 5.0)
SHAPE_COST = os.environ.get("GW_SHAPE_COST", "0") == "1"


def site_reference(af, A, k):
    """NREL 5 MW at one site: energy, cost of energy, and structural reference values."""
    aep = tm.aep_scaled(bm.CHORD_REF, bm.THETA_REF, 1.0, 5.0, af, A, k)
    coe = cm.cost_breakdown(5000.0, 126.0, aep)["coe"]
    return {"aep": aep, "coe": coe, "struct": ob.make_reference(af)}


def evaluate_design(x, af, A, k, ref):
    """x = 6 chord ctrl pts, 6 twist ctrl pts, rotor diameter (m), specific power (W/m2)."""
    c_ctrl, t_ctrl, D, SP = np.asarray(x[:6]), np.asarray(x[6:12]), float(x[12]), float(x[13])
    s = D / (2.0 * bm.Rtip)
    area = np.pi * (D / 2.0) ** 2
    P_kw = SP * area / 1000.0
    chord, twist = bm.spline_values(c_ctrl), bm.spline_values(t_ctrl)
    aep = tm.aep_scaled(chord, twist, s, P_kw / 1000.0, af, A, k)
    mass_shape = ob.mass_index(chord)
    coe = cm.cost_breakdown(P_kw, D, aep, blade_mass_rel=(mass_shape if SHAPE_COST else 1.0))["coe"] / ref["coe"]
    rotor = bm.build_rotor(chord, twist, af, n_sector=ob.N_SECTOR_FAST)   # shape at NREL scale
    M_root, M_st = ob.flap_moments(rotor)
    defl = ob.raw_deflection(M_st, (chord / bm.CHORD_REF) ** 4) / ref["struct"]["defl"]
    return {"aep_gwh": aep, "coe_index": coe, "mass": ob.mass_index(chord), "mass_abs": s ** 3 * ob.mass_index(chord),
            "defl": defl, "rating_mw": P_kw / 1000.0, "cf": 100 * aep * 1e6 / (P_kw * 8760.0)}