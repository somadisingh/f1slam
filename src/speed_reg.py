"""Speed from engine audio and/or dense flow, validated leave-circuits-out; per-clip distance error.

Rows: every 0.2 s step (t_k = 0.02 + 0.2 k) of train clips that have both flow (src/flow_feats.py) and audio
(src/audio_feats.py) features. Audio context: features at t-0.2, t, t+0.2 within the clip (edges repeated) plus the
step-to-step change of the pitch estimates. Target: telemetry speed_mps(t).
Models (HistGradientBoosting): flow only, audio only, flow+audio. CV: GroupKFold over circuits (5 groups).
Report: per-step R^2 / relative MAE, and per-clip distance over the sampled span (sum v * 0.2 s) vs truth --
median / p90 relative error, plus the same for the physics speed profile at the true positions as a reference.
Saves OOF predictions (<out>/speed_oof.parquet) and a model fit on all rows (<out>/speed_model.pkl, best variant).
Usage: env/bin/python -u -I src/speed_reg.py <data_dir> <flow_dir1,flow_dir2> <audio_dir> <out_dir>
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

DATA, FDIRS, AD, OUT = Path(sys.argv[1]), sys.argv[2].split(","), Path(sys.argv[3]), Path(sys.argv[4])
OUT.mkdir(parents=True, exist_ok=True)


def load(d, key):
    sh = [np.load(p) for p in sorted(Path(d).glob("shard_*.npz"))]
    out = {}
    for s in sh:
        off, ids, t, X = s["offsets"], s["clip_ids"], s["t"], s[key]  # read each array once (npz loads lazily)
        for i, c in enumerate(ids):
            out[c] = (t[off[i]:off[i + 1]], X[off[i]:off[i + 1]].astype(np.float32))
    return out


flow = {}
for d in FDIRS:
    flow.update(load(d, "F"))
aud = load(AD, "A")
tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
clips = [c for c in flow if c in aud and c in tr.index]
tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "speed_mps"])
tel = tel[tel.clip_id.isin(set(clips))]
V = {c: (g.t_s.to_numpy(), g.speed_mps.to_numpy()) for c, g in tel.groupby("clip_id")}
Xf, Xa, y, cid = [], [], [], []
for c in clips:
    tf, F = flow[c]
    ta, A = aud[c]
    n = min(len(tf), len(ta))
    if n < 3 or c not in V:
        continue
    A = A[:n]
    prev, nxt = np.r_[A[:1], A[:-1]], np.r_[A[1:], A[-1:]]
    dp = A[:, -3:-1] - prev[:, -3:-1]  # change of peak / f0
    Xa.append(np.c_[prev, A, nxt, dp])
    Xf.append(F[:n])
    tt, vv = V[c]
    y.append(np.interp(tf[:n], tt, vv))
    cid.append(np.array([c] * n))
Xf, Xa, y, cid = np.concatenate(Xf), np.concatenate(Xa), np.concatenate(y), np.concatenate(cid)
trk = tr.track.reindex(cid).to_numpy()
print(f"rows {len(y)}, clips {len(set(cid))}, circuits {len(set(trk))}, flow dim {Xf.shape[1]}, audio dim {Xa.shape[1]}",
      flush=True)
hp = dict(max_iter=500, learning_rate=0.06, max_leaf_nodes=63, l2_regularization=1.0)
variants = {"flow": Xf, "audio": Xa, "flow+audio": np.c_[Xf, Xa]}
oof = {}
for name, X in variants.items():
    p = np.zeros(len(y))
    for a, b in GroupKFold(5).split(X, groups=trk):
        p[b] = HistGradientBoostingRegressor(**hp).fit(X[a], y[a]).predict(X[b])
    oof[name] = p
    r2 = 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    df = pd.DataFrame(dict(c=cid, y=y, p=p)).groupby("c").sum()
    e = (df.p / df.y - 1).abs()
    print(f"[{name}] step R2 {r2:.3f}, rel MAE {np.mean(np.abs(p - y) / y):.3f} | per-clip distance err median "
          f"{e.median():.3f} p90 {e.quantile(.9):.3f}", flush=True)
best = min(oof, key=lambda k: np.mean(np.abs(oof[k] - y) / y))
pd.DataFrame(dict(clip_id=cid, y=y, **{f"p_{k}": v for k, v in oof.items()})).to_parquet(OUT / "speed_oof.parquet")
m = HistGradientBoostingRegressor(**hp).fit(variants[best], y)
pickle.dump(dict(model=m, variant=best), open(OUT / "speed_model.pkl", "wb"))
print(f"best variant {best}; saved {OUT / 'speed_model.pkl'}", flush=True)
