import json
import blade_model as bm

json.dump({"chord": bm.fit_ctrl(bm.CHORD_REF, 6).tolist(),
           "twist": bm.fit_ctrl(bm.THETA_REF, 6).tolist()}, open("ref_ctrl.json", "w"))
print("saved ref_ctrl.json")