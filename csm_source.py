import inspect
import wisdem.nrelcsm.nrel_csm_orig as o

with open("csm_source.txt", "w", encoding="utf-8") as f:
    for name in ("bos_csm", "opex_csm", "fin_csm", "aep_csm"):
        f.write("=" * 70 + "\n" + name + "\n" + "=" * 70 + "\n")
        try:
            f.write(inspect.getsource(getattr(o, name)))
        except Exception as e:
            f.write(f"could not read source: {e}")
        f.write("\n\n")
print("written csm_source.txt")