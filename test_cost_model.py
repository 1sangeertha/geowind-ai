import cost_model as cm

r = cm.cost_breakdown(5000.0, 126.0, 14.918)      # NREL 5 MW at the medium-wind site (our AEP)
print(f"NREL 5 MW: turbine {r['tcc']/1e6:.2f} M, BOS {r['bos']/1e6:.2f} M, opex {r['opex']/1e3:.0f} k/yr, "
      f"COE {r['coe']:.1f} USD/MWh (2009-era, relative use only)")
print("\nBOS share of installed cost:", f"{100 * r['bos'] / (r['bos'] + r['tcc']):.0f}%")
print("\nFixed charge rate sensitivity (NREL 5 MW):")
for fcr in (0.065, 0.09, 0.12):
    print(f"  FCR {fcr:.3f}: COE {cm.cost_breakdown(5000.0, 126.0, 14.918, fixed_charge_rate=fcr)['coe']:.1f}")
print("\nCost per kW of installed turbine + BOS, by rating (D = 126 m):")
for p in (2000, 3000, 4000, 5000, 6000):
    x = cm.cost_breakdown(float(p), 126.0, 14.918)
    print(f"  {p / 1000:.0f} MW: {(x['tcc'] + x['bos']) / p:.0f} USD/kW")