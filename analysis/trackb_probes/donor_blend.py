"""Blend donor-timing fractions into rows' points: xy += map(fv + w(fd - fv)) - map(fv) (keeps shape offsets).
usage: donor_blend.py <rows.csv> <donor.csv> <out.csv> W [MAXM]   (MAXM: cap |fd - fv| in m, default 1e9)"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "/scratch/pa2753/f1/repo_b/src")
from submission import track_csv
from speed_from_map import resample
D = Path("/scratch/pa2753/f1/data")
rows = pd.read_csv(sys.argv[1]).set_index("clip_id"); dn = pd.read_csv(sys.argv[2]).set_index("clip_id")
W = float(sys.argv[4]); MAXM = float(sys.argv[5]) if len(sys.argv) > 5 else 1e9
out = rows.copy()
for t, g in dn[dn.fd0.notna()].groupby("track"):
    m = pd.read_csv(track_csv(D, t)); f, xy = m.fraction.to_numpy(), m[["x_m", "y_m"]].to_numpy(); L = resample(D, t)[1]
    M = lambda q: np.stack([np.interp(np.mod(q, 1), f, xy[:, 0], period=1), np.interp(np.mod(q, 1), f, xy[:, 1], period=1)], -1)
    fv = g[[f"fv{i}" for i in range(6)]].to_numpy(); fd = g[[f"fd{i}" for i in range(6)]].to_numpy()
    dl = np.clip((fd - fv) * L, -MAXM, MAXM) / L
    dxy = M(fv + W * dl) - M(fv)
    ids = g.index.intersection(out.index)
    k = g.index.get_indexer(ids)
    for i in range(6):
        out.loc[ids, f"x{i+1}"] += dxy[k, i, 0]; out.loc[ids, f"y{i+1}"] += dxy[k, i, 1]
out.reset_index().to_csv(sys.argv[3], index=False, float_format="%.6f")
print("wrote", sys.argv[3])
