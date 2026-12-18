import yaml

path = r"WISDEM-master\examples\02_reference_turbines\IEA-3p4-130-RWT.yaml"
with open(path, encoding="utf-8") as f:
    d = yaml.safe_load(f)


def walk(o, name, depth=0, maxd=4):
    pad = "  " * depth
    if isinstance(o, dict):
        print(f"{pad}{name}: dict({len(o)})")
        if depth < maxd:
            for k, v in o.items():
                walk(v, k, depth + 1, maxd)
    elif isinstance(o, list):
        head = o[:3] if o and not isinstance(o[0], (dict, list)) else ""
        print(f"{pad}{name}: list[{len(o)}] {head}")
        if o and isinstance(o[0], dict) and depth < maxd:
            walk(o[0], name + "[0]", depth + 1, maxd)
    else:
        print(f"{pad}{name}: {o!r}"[:150])


walk(d["components"]["blade"], "blade")
walk(d["components"]["hub"], "hub", 0, 2)
walk(d["control"], "control", 0, 2)
walk(d["airfoils"][0], "airfoil[0]", 0, 3)