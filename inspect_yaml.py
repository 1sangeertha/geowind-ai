import yaml

path = r"WISDEM-master\examples\02_reference_turbines\IEA-3p4-130-RWT.yaml"
with open(path, encoding="utf-8") as f:
    d = yaml.safe_load(f)

print("top-level keys:", list(d.keys()))
print("\nassembly:", d.get("assembly"))
comp = d["components"]
print("\ncomponents keys:", list(comp.keys()))
blade = comp["blade"]
obs = blade["outer_shape_bem"]
print("\nblade keys:", list(blade.keys()))
print("outer_shape_bem keys:", list(obs.keys()))
for k in ("chord", "twist"):
    g, v = obs[k]["grid"], obs[k]["values"]
    print(f"{k}: {len(g)} points, grid {g[0]:.3f} to {g[-1]:.3f}, values {v[0]:.3f} to {v[-1]:.3f}")
ap = obs["airfoil_position"]
print("airfoil_position labels:", ap["labels"])
print("airfoil_position grid:", [round(x, 3) for x in ap["grid"]])
ra = obs["reference_axis"]
print("reference axis z:", ra["z"]["values"][0], "to", ra["z"]["values"][-1])
print("\nhub:", comp.get("hub"))
print("\nnacelle drivetrain:", {k: comp["nacelle"]["drivetrain"].get(k) for k in ("uptilt", "overhang", "gear_ratio")} if "nacelle" in comp else None)
print("\ncontrol:", d.get("control"))
print("\nairfoils:", [(a.get("name"), a.get("relative_thickness"),
                     len(a["polars"][0]["re_sets"]) if a.get("polars") else 0) for a in d["airfoils"]])