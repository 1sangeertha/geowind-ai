import numpy as np
import yaml
from wisdem.ccblade.ccblade import CCAirfoil, CCBlade

RHO, MU = 1.225, 1.81206e-5


def load_turbine(path, shear_exp=0.2):
    with open(path, encoding="utf-8") as f:
        d = yaml.safe_load(f)
    a, c = d["assembly"], d["components"]
    blade, hub, dt, ctl = c["blade"], c["hub"], c["drivetrain"], d["control"]
    os_ = blade["outer_shape"]
    z = np.array(blade["reference_axis"]["z"]["values"], float)
    chord = np.array(os_["chord"]["values"], float)
    twist = np.array(os_["twist"]["values"], float)
    assert np.allclose(os_["chord"]["grid"], os_["twist"]["grid"]) and len(z) == len(chord) == len(twist)
    twist_in_rad = np.abs(twist).max() < 3.2
    if twist_in_rad:
        twist = np.degrees(twist)
    Rhub = hub["diameter"] / 2.0
    L = float(z[-1])
    sel = slice(1, -1)                           # stations strictly inside the blade
    r, s = (Rhub + z)[sel], (z / L)[sel]

    polars = {}
    for af in d["airfoils"]:
        rs = af["polars"][0]["re_sets"][0]
        alpha = np.array(rs["cl"]["grid"], float)
        if np.abs(alpha).max() > 3.2:
            alpha = np.radians(alpha)
        polars[af["name"]] = (alpha, np.array(rs["cl"]["values"], float), np.array(rs["cd"]["values"], float),
                              np.array(rs["cm"]["values"], float), float(rs["re"]))
    pos = sorted((float(x["spanwise_position"]), x["name"]) for x in os_["airfoils"])
    afs, n_blend = [], 0
    for si in s:
        j = max(i for i in range(len(pos) - 1) if pos[i][0] <= si + 1e-12) if si < pos[-1][0] else len(pos) - 2
        (p0, n0), (p1, n1) = pos[j], pos[j + 1]
        w = 0.0 if p1 == p0 else float(np.clip((si - p0) / (p1 - p0), 0, 1))
        A0, A1 = polars[n0], polars[n1]
        if len(A0[0]) == len(A1[0]) and np.allclose(A0[0], A1[0]):
            cl, cd, cm = ((1 - w) * A0[k] + w * A1[k] for k in (1, 2, 3))
            n_blend += 1
        else:
            nm = n0 if w < 0.5 else n1
            cl, cd, cm = polars[nm][1], polars[nm][2], polars[nm][3]
        afs.append(CCAirfoil(A0[0], [A0[4]], cl, cd, cm))
    return {"name": d.get("name", path), "r": r, "chord": chord[sel], "theta": twist[sel], "af": afs,
            "Rhub": Rhub, "Rtip": Rhub + L, "B": a["number_of_blades"], "precone": hub["cone_angle"],
            "tilt": dt["outer_shape"]["uptilt"], "hub_ht": a["hub_height"], "shear": shear_exp,
            "rated_w": a["rated_power"], "cut_in": a["cut_in_wind_speed"], "cut_out": a["cut_out_wind_speed"],
            "tsr_opt": ctl["optimal_tsr"], "omega_min": ctl["min_rotor_speed"], "omega_rated": ctl["rated_rotor_speed"],
            "gearbox_eff": dt["gearbox"].get("efficiency", 1.0), "twist_in_rad": twist_in_rad, "n_blended": n_blend}


def make_rotor(T, chord=None, theta=None, n_sector=8):
    return CCBlade(T["r"], T["chord"] if chord is None else chord, T["theta"] if theta is None else theta,
                   T["af"], T["Rhub"], T["Rtip"], T["B"], RHO, MU, T["precone"], T["tilt"], 0.0,
                   T["shear"], T["hub_ht"], n_sector)