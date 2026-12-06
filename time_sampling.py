import time

import pandas as pd
import torch
import zuko

import ml_data as md

torch.set_num_threads(1)
ck = torch.load("flow_s0.pt", weights_only=False)
flow = zuko.flows.NSF(features=13, context=3, transforms=ck["transforms"], hidden_features=(ck["hidden"],) * 2)
flow.load_state_dict(ck["state"])
flow.eval()
man = pd.read_csv("dataset_v1/manifest.csv")
man = man[man.split.isin(["held_out", "real_test"])]
C = torch.tensor(md.cond_matrix(man), dtype=torch.float32)
with torch.no_grad():
    flow(C[:1]).sample((40,))                      # warm-up
    t = time.perf_counter()
    for i in range(len(C)):
        flow(C[i:i + 1]).sample((40,))
    dt = (time.perf_counter() - t) / len(C)
print(f"flow: {1000 * dt:.1f} ms per context for 40 designs (1 thread)")