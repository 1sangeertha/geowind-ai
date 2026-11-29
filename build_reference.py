import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

from generate_dataset import run_context

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset_v1")
    ap.add_argument("--pop", type=int, default=60)
    ap.add_argument("--gen", type=int, default=50)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="reference_long")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    man = pd.read_csv(a.data + "/manifest.csv")
    man = man[man.split.isin(["held_out", "real_test"])]
    jobs = [(int(r.ctx_id), float(r.A), float(r.k), float(r.D), a.pop, a.gen, a.out, 5000 + int(r.ctx_id))
            for _, r in man.iterrows()]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(run_context, j) for j in jobs]
        for n, f in enumerate(as_completed(futs), 1):
            cid, msg, dt = f.result()
            print(f"[{n}/{len(jobs)}] context {cid}: {msg} ({dt:.0f} s, elapsed {time.time() - t0:.0f} s)", flush=True)