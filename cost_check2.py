import os
import numpy as np
import openmdao.api as om
from wisdem.nrelcsm.nrel_csm_mass_2015 import nrel_csm_2015

prob = om.Problem(reports=False)
prob.model = nrel_csm_2015()
prob.setup()
for name, val in [("blade_number", 3), ("blade_has_carbon", False), ("max_tip_speed", 80.0),
                  ("max_efficiency", 0.9), ("turbine_class", 2), ("crane", True),
                  ("main_bearing_number", 2), ("machine_rating", 5000.0),
                  ("rotor_diameter", 126.0), ("tower_length", 90.0)]:
    try:
        prob[name] = val
    except Exception as e:
        print(f"could not set {name}: {type(e).__name__}")
prob.run_model()
print("turbine_cost_kW:", float(np.ravel(prob["turbine_cost_kW"])[0]), "(documentation example: about 709)")

import wisdem.nrelcsm.nrel_csm_orig as orig
print("\nnrel_csm_orig contains:", [n for n in dir(orig) if not n.startswith("_")])
import wisdem.landbosse as lb
print("\nlandbosse folder contains:", sorted(os.listdir(os.path.dirname(lb.__file__)))[:25])