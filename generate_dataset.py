import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy.stats import qmc
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize

import blade_model as bm
import design_eval as de

DEFL_MAX = 1.01
P_MIN_MW, P_MAX_MW = 1.5, 5.0
COLS = (["ctx_id", "A", "k"] + [f"c{i}" for i in range(6)] + [f"t{i}" for i in range(6)]
        + ["D", "SP", "rating_mw", "aep_gwh", "cf", "coe_index", "mass", "defl"])


def run_context(job):
    cid, A, k, D, pop, gen, out, seed = job
    path = os.path.join(out, f"ctx_{cid:04d}.csv")
    if os.path.exists(path):
        return cid, "skipped", 0.0
    t0 = time.time()
    af = bm.load_airfoils()
    ref = de.site_reference(af, A, k)
    c, t = bm.fit_ctrl(bm.CHORD_REF, 6), bm.fit_ctrl(bm.THETA_REF, 6)
    area = np.pi * (D / 2.0) ** 2
    sp_lo = max(de.SP_RANGE[0], P_MIN_MW * 1e6 / area)
    sp_hi = min(de.SP_RANGE[1], P_MAX_MW * 1e6 / area)
    xl, xu = np.r_[0.7 * c, t - 3.0, sp_lo], np.r_[1.3 * c, t + 3.0, sp_hi]
    full = lambda x: np.r_[x[:12], D, x[12]]

    class Problem(ElementwiseProblem):
        def __init__(self):
            super().__init__(n_var=13, n_obj=2, n_ieq_constr=1, xl=xl, xu=xu)

        def _evaluate(self, x, o, *args, **kwargs):
            try:
                r = de.evaluate_design(full(x), af, A, k, ref)
                if not all(np.isfinite([r["coe_index"], r["mass"], r["defl"]])):
                    raise ValueError("bad result")
            except Exception:
                r = {"coe_index": 10.0, "mass": 10.0, "defl": 100.0}
            o["F"] = [r["coe_index"], r["mass"]]
            o["G"] = [r["defl"] - DEFL_MAX]

    X0 = qmc.scale(qmc.LatinHypercube(d=13, seed=seed).random(pop), xl, xu)
    X0[0] = np.r_[c, t, np.clip(230.0, sp_lo, sp_hi)]
    res = minimize(Problem(), NSGA2(pop_size=pop, sampling=X0), ("n_gen", gen), seed=seed, verbose=False)
    if res.X is None:
        return cid, "no feasible design", time.time() - t0
    rows = []
    for x in np.atleast_2d(res.X):
        r = de.evaluate_design(full(x), af, A, k, ref)
        rows.append([cid, A, k] + list(x[:12]) + [D, x[12], r["rating_mw"], r["aep_gwh"], r["cf"],
                                                   r["coe_index"], r["mass"], r["defl"]])
    pd.DataFrame(rows, columns=COLS).to_csv(path, index=False)
    return cid, f"{len(rows)} designs", time.time() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_contexts", type=int, default=12)
    ap.add_argument("--pop", type=int, default=30)
    ap.add_argument("--gen", type=int, default=20)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="dataset_pilot2")
    ap.add_argument("--include_real", action="store_true")
    ap.add_argument("--site_seed", type=int, default=42)
    ap.add_argument("--train_frac", type=float, default=0.8)
    args = ap.parse_args()
    print("shape-dependent blade cost:", de.SHAPE_COST, flush=True)
    os.makedirs(args.out, exist_ok=True)

    u = qmc.scale(qmc.LatinHypercube(d=3, seed=args.site_seed).random(args.n_contexts), [4.5, 1.8, 100.0], [11.5, 3.2, 160.0])
    split = np.where(np.random.default_rng(args.site_seed).random(args.n_contexts) < args.train_frac, "train", "held_out")
    ctx = [(i + 1, float(u[i, 0]), float(u[i, 1]), float(u[i, 2]), str(split[i]), "synthetic")
           for i in range(args.n_contexts)]
    if args.include_real:
        n = 9001
        for _, row in pd.read_csv("sites.csv").iterrows():
            for D in (110.0, 130.0, 150.0):
                ctx.append((n, float(row["A"]), float(row["k"]), D, "real_test", row["name"]))
                n += 1
    pd.DataFrame(ctx, columns=["ctx_id", "A", "k", "D", "split", "name"]).to_csv(
        os.path.join(args.out, "manifest.csv"), index=False)

    jobs = [(c[0], c[1], c[2], c[3], args.pop, args.gen, args.out, 1000 + c[0]) for c in ctx]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_context, j) for j in jobs]
        for n, f in enumerate(as_completed(futs), 1):
            cid, msg, dt = f.result()
            print(f"[{n}/{len(jobs)}] context {cid}: {msg} ({dt:.0f} s, elapsed {time.time() - t0:.0f} s)", flush=True)