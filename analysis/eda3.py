"""EDA pass 3: is the telemetry path the reference map arc (rigid transform)?
Also: speed profile repeatability across clips at the same fraction (laps).

Run: .venv/bin/python -I analysis/eda3.py data/meta
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

META = Path(sys.argv[1])
tr = pd.read_csv(META / "train.csv").set_index("clip_id")
tel = pd.read_csv(META / "train_telemetry.csv")
maps = {}
for f in (META / "tracks").glob("*.csv"):
    m = pd.read_csv(f)
    maps[m.track.iloc[0]] = (m.fraction.to_numpy(), m[["x_m", "y_m"]].to_numpy())


def procrustes(P, Q, scale=False):
    """align P to Q (rows=points); return residual RMS and params"""
    mp, mq = P.mean(0), Q.mean(0)
    A, B = P - mp, Q - mq
    U, S, Vt = np.linalg.svd(A.T @ B)
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.diag([1, d])
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (A ** 2).sum() if scale else 1.0
    res = s * A @ R - B
    return np.sqrt((res ** 2).sum(1).mean()), s, d


rng = np.random.default_rng(1)
ids = rng.choice(tr.index.to_numpy(), 300, replace=False)
out = []
for cid, g in tel[tel.clip_id.isin(ids)].groupby("clip_id"):
    t = tr.loc[cid, "track"]
    fr, xy = maps[t]
    f = g.track_fraction.to_numpy()
    mx = np.interp(f, fr, xy[:, 0]); my = np.interp(f, fr, xy[:, 1])
    P = g[["x_m", "y_m"]].to_numpy(); Q = np.c_[mx, my]
    rms, s, d = procrustes(P, Q, scale=True)
    rms1, _, _ = procrustes(P, Q, scale=False)
    # heading vs map tangent
    out.append(dict(clip=cid, track=t, rms_sim=rms, rms_rigid=rms1, scale=s, reflect=d,
                    span=np.hypot(*(P[-1] - P[0]))))
o = pd.DataFrame(out)
print("telemetry xy vs map-interpolated xy at same fraction (300 clips):")
print(o[["rms_sim", "rms_rigid", "scale", "reflect", "span"]].describe().T)
print("worst tracks by rigid rms:\n", o.groupby("track").rms_rigid.median().sort_values().tail(6))

# speed profile repeatability: for each track, at fixed fraction grid, std of speed across clips
tel2 = tel.merge(tr[["track"]], left_on="clip_id", right_index=True)
tel2["fbin"] = (tel2.track_fraction * 500).astype(int)
sp = tel2.groupby(["track", "fbin"]).speed_mps.agg(["mean", "std", "count"])
sp = sp[sp["count"] >= 50]
print("\nspeed at same 0.2%-of-lap bin: median across-clip std (m/s) per track")
print((sp.groupby("track")["std"].median()).round(2).to_string())
print("relative std overall median:", (sp["std"] / sp["mean"]).median())

# distinct laps: count distinct speed traces at one fraction bin (exact duplicates = same lap)
b = tel2[(tel2.fbin == 250)]
print("\nat fraction~0.5: rows", len(b), "distinct clips", b.clip_id.nunique())
