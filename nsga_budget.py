import argparse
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
import ml_data as md

DEFL_MAX = 1.01


def run(job):
    cid, A, k, D, budgets, seed = job
    af = bm.load_airfoils()
    ref = de.site_reference(af, A, k)
    sl, sh = (float(v) for v in md.sp_bounds(D))
    xl, xu = np.r_[0.7 * md.C0, md.T0 - 3.0, sl], np.r_[1.3 * md.C0, md.T0 + 3.0, sh]

    class P(ElementwiseProblem):
        def __init__(self):
            super().__init__(n_var=13, n_obj=2, n_ieq_constr=1, xl=xl, xu=xu)

        def _evaluate(self, x, o, *args, **kwargs):
            try:
                r = de.evaluate_design(np.r_[x[:12], D, x[12]], af, A, k, ref)
                if not all(np.isfinite([r["coe_index"], r["mass"], r["defl"]])):
                    raise ValueError
            except Exception:
                r = {"coe_index": 10.0, "mass": 10.0, "defl": 100.0}
            o["F"] = [r["coe_index"], r["mass"]]
            o["G"] = [r["defl"] - DEFL_MAX]

    out = {}
    for b in budgets:
        pop = 20 if b <= 200 else 40
        res = minimize(P(), NSGA2(pop_size=pop, sampling=qmc.scale(qmc.LatinHypercube(d=13, seed=seed).random(pop), xl, xu)),
                       ("n_gen", max(2, b // pop)), seed=seed, verbose=False)
        X, F, G = res.pop.get("X"), res.pop.get("F"), res.pop.get("G")
        d = pd.DataFrame(X[:, :12], columns=md.SHAPE)
        d.insert(0, "ctx_id", cid)
        d["A"], d["k"], d["D"], d["SP"] = A, k, D, X[:, 12]
        d["coe_index"], d["mass"], d["defl"] = F[:, 0], F[:, 1], G[:, 0] + DEFL_MAX
        d["feasible"] = (G[:, 0] <= 0) & (F[:, 0] < 9.0)
        out[b] = d
    return cid, out


if __name__ == "__main__":
    import glob
    import os

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset_v1")
    ap.add_argument("--budgets", type=int, nargs="+", default=[100, 200, 400])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    run_dir = "nsga_budget_runs"
    os.makedirs(run_dir, exist_ok=True)
    man = pd.read_csv(a.data + "/manifest.csv")
    man = man[man.split.isin(["held_out", "real_test"])]
    done = lambda cid: all(os.path.exists(f"{run_dir}/s{a.seed}_b{b}_ctx{cid}.csv") for b in a.budgets)
    jobs = [(int(r.ctx_id), float(r.A), float(r.k), float(r.D), a.budgets, 7000 + a.seed * 100 + int(r.ctx_id))
            for _, r in man.iterrows() if not done(int(r.ctx_id))]
    print(f"{len(jobs)} contexts still to run", flush=True)

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(run, j) for j in jobs]
        for n, f in enumerate(as_completed(futs), 1):
            cid, out = f.result()
            for b, d in out.items():
                d.to_csv(f"{run_dir}/s{a.seed}_b{b}_ctx{cid}.csv", index=False)
            print(f"[{n}/{len(jobs)}] context {cid} (elapsed {time.time() - t0:.0f} s)", flush=True)

    for b in a.budgets:
        files = sorted(glob.glob(f"{run_dir}/s{a.seed}_b{b}_ctx*.csv"))
        pd.concat([pd.read_csv(x) for x in files]).to_csv(f"eval_nsga_b{b}_s{a.seed}.csv", index=False)
        print(f"wrote eval_nsga_b{b}_s{a.seed}.csv from {len(files)} contexts")