import numpy as np
import openmdao.api as om
from wisdem.nrelcsm.nrel_csm_mass_2015 import nrel_csm_2015
from wisdem.nrelcsm.nrel_csm_orig import bos_csm, opex_csm, fin_csm

NET_FACTOR = 0.90          # ASSUMED: gross to net energy (wake, electrical, availability)
HUB_RATIO = 90.0 / 126.0   # hub height / rotor diameter of the NREL 5 MW
_prob = None


def _turbine():
    global _prob
    if _prob is None:
        p = om.Problem(reports=False)
        p.model = nrel_csm_2015()
        p.setup()
        for k, v in [("blade_number", 3), ("blade_has_carbon", False), ("max_tip_speed", 80.0),
                     ("max_efficiency", 0.9), ("turbine_class", 2), ("crane", True),
                     ("main_bearing_number", 2)]:
            try:
                p[k] = v
            except Exception:
                pass
        _prob = p
    return _prob


def cost_breakdown(rating_kw, diameter_m, aep_gwh, year=2009, month=12, net_factor=NET_FACTOR,
                   fixed_charge_rate=0.12,blade_mass_rel=1.0):
    """Land-based, one turbine. Returns costs in USD (2009-era) and COE in USD/MWh. Use RELATIVE values."""
    p = _turbine()
    hub = HUB_RATIO * diameter_m
    p["machine_rating"] = rating_kw
    p["rotor_diameter"] = diameter_m
    p["tower_length"] = hub
    p.run_model()
    tcc = float(np.ravel(p["turbine_cost"])[0])
    tcc = tcc + 3.0 * float(np.ravel(p["blade_cost"])[0]) * (blade_mass_rel - 1.0)
    rna = float(np.ravel(p["rotor_mass_tcc"])[0] + np.ravel(p["nacelle_mass_tcc"])[0])
    net_kwh = aep_gwh * 1e6 * net_factor
    b = bos_csm()
    b.compute(rating_kw, diameter_m, hub, rna, tcc, turbine_number=1, sea_depth=0.0, year=year, month=month)
    o = opex_csm()
    o.compute(0.0, year, month, 1, rating_kw, net_kwh)
    f = fin_csm(fixed_charge_rate=fixed_charge_rate)
    f.compute(tcc, 1, b.bos_costs, o.avg_annual_opex, net_kwh, 0.0)
    return {"tcc": tcc, "bos": b.bos_costs, "opex": o.avg_annual_opex, "coe": f.coe * 1000.0}