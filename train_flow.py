import argparse

import numpy as np
import torch
import zuko

import ml_data as md

torch.set_num_threads(2)          # keep the CPU free for the dataset run


def logit(u, eps=1e-3):
    u = np.clip(u, eps, 1 - eps)
    return np.log(u / (1 - u))


def prep(df):
    return (torch.tensor(logit(md.to_unit(df)), dtype=torch.float32),
            torch.tensor(md.cond_matrix(df), dtype=torch.float32))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset_pilot2")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--transforms", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="flow.pt")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    df = md.load(a.data)
    Xtr, Ctr = prep(df[df.split == "train"])
    Xva, Cva = prep(df[df.split == "held_out"])
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xva = (Xtr - mu) / sd, (Xva - mu) / sd
    print(f"train designs: {len(Xtr)}  held-out designs: {len(Xva)}")

    flow = zuko.flows.NSF(features=13, context=3, transforms=a.transforms, hidden_features=(a.hidden,) * 2)
    opt = torch.optim.Adam(flow.parameters(), lr=a.lr, weight_decay=1e-5)
    best, wait = 1e9, 0
    for ep in range(1, a.epochs + 1):
        flow.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), 256):
            idx = perm[i:i + 256]
            loss = -flow(Ctr[idx]).log_prob(Xtr[idx]).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(flow.parameters(), 5.0)
            opt.step()
        flow.eval()
        with torch.no_grad():
            tl = -flow(Ctr).log_prob(Xtr).mean().item()
            vl = -flow(Cva).log_prob(Xva).mean().item()
        if vl < best:
            best, wait = vl, 0
            torch.save({"state": flow.state_dict(), "mu": mu, "sd": sd, "hidden": a.hidden,
                        "transforms": a.transforms, "epoch": ep, "val_nll": vl}, a.out)
        else:
            wait += 1
        if ep % 10 == 0 or ep == 1:
            print(f"epoch {ep:4d}  train NLL {tl:8.3f}  held-out NLL {vl:8.3f}  best {best:8.3f}")
        if wait >= a.patience:
            print(f"early stop at epoch {ep}")
            break
    print(f"saved best model to {a.out} (held-out NLL {best:.3f})")