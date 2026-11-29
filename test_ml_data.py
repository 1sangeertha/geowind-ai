import numpy as np
import ml_data as md

df = md.load("dataset_pilot2")
u, c = md.to_unit(df), md.cond_matrix(df)
print("designs:", u.shape, " conditions:", c.shape)
print("unit range of designs:", u.min().round(2), "to", u.max().round(2))
print("contexts per split:", df.groupby("split").ctx_id.nunique().to_dict())
shape, sp = md.from_unit(u, df["D"])
print("round-trip error:", float(np.abs(shape - df[md.SHAPE].to_numpy()).max()), float(np.abs(sp - df["SP"]).max()))