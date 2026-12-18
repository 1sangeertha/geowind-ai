import yaml

path = r"WISDEM-master\examples\02_reference_turbines\IEA-3p4-130-RWT.yaml"
with open(path, encoding="utf-8") as f:
    d = yaml.safe_load(f)
b = d["components"]["blade"]
z = b["reference_axis"]["z"]["values"]
print("blade length (reference axis z end):", z[-1])
print("airfoils along the blade:")
for a in b["outer_shape"]["airfoils"]:
    print("  ", a["name"], round(a["spanwise_position"], 4), a["configuration"], a["weight"])
dt = d["components"]["drivetrain"]
print("\ndrivetrain keys:", list(dt.keys()))
for k, v in dt.items():
    if not isinstance(v, (dict, list)):
        print("  ", k, "=", v)
    elif isinstance(v, dict):
        print("  ", k, "->", {kk: vv for kk, vv in v.items() if not isinstance(vv, (dict, list))})
print("\nairfoil names in the file:", [a["name"] for a in d["airfoils"]])
p = d["airfoils"][0]["polars"][0]["re_sets"][0]
print("polar keys:", list(p.keys()))
print("cl grid length:", len(p["cl"]["grid"]), " re:", p.get("re"))
print("number of polar sets in each airfoil:", [len(a["polars"][0]["re_sets"]) for a in d["airfoils"]])