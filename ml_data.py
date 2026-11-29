import glob
import json

import numpy as np
import pandas as pd

REF = json.load(open("ref_ctrl.json"))
C0, T0 = np.array(REF["chord"]), np.array(REF["twist"])
SHAPE = [f"c{i}" for i in range(6)] + [f"t{i}" for i in range(6)]
COND = ["A", "k", "D"]
SP_MIN, SP_MAX, P_MIN, P_MAX = 160.0, 320.0, 1.5e6, 5.0e6      # same limits as the generator


def sp_bounds(D):
    area = np.pi * (np.asarray(D, dtype=float) / 2.0) ** 2
    return np.maximum(SP_MIN, P_MIN / area), np.minimum(SP_MAX, P_MAX / area)


def load(folder):
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(folder + "/ctx_*.csv"))], ignore_index=True)
    man = pd.read_csv(folder + "/manifest.csv")[["ctx_id", "split", "name"]]
    return df.merge(man, on="ctx_id")


def to_unit(df):
    """13 design numbers scaled to [0, 1]: 12 shape numbers + specific power within its feasible range."""
    lo, hi = np.r_[0.7 * C0, T0 - 3.0], np.r_[1.3 * C0, T0 + 3.0]
    u = (df[SHAPE].to_numpy() - lo) / (hi - lo)
    sl, sh = sp_bounds(df["D"])
    usp = ((df["SP"].to_numpy() - sl) / (sh - sl))[:, None]
    return np.clip(np.hstack([u, usp]), 0.0, 1.0)


def from_unit(u, D):
    lo, hi = np.r_[0.7 * C0, T0 - 3.0], np.r_[1.3 * C0, T0 + 3.0]
    sl, sh = sp_bounds(D)
    return lo + u[:, :12] * (hi - lo), sl + u[:, 12] * (sh - sl)


def cond_matrix(df):
    """Conditions (A, k, D) scaled to [0, 1] with the ranges used to generate the dataset."""
    lo, hi = np.array([4.5, 1.8, 100.0]), np.array([11.5, 3.2, 160.0])
    return (df[COND].to_numpy(float) - lo) / (hi - lo)