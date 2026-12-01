"""Per-step audio speed for the geometry decoder (src/geo_match.py).

Train clips (simulation circuits): out-of-fold audio-only predictions from src/speed_reg.py (leave-circuits-out).
Test clips: an audio-only HistGradientBoosting model fitted on all train rows (same features as speed_reg).
Output <out>/speed_steps.parquet: clip_id, t (s), v (m/s).
Usage: env/bin/python -u -I src/speed_predict.py <data_dir> <audio_dir> <speed_dir> <openset_test.csv>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

DATA, AD, SD, OS = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
z = np.load(next(AD.glob("shard_*.npz")))
off, ids, T, A = z["offsets"], z["clip_ids"], z["t"], z["A"].astype(np.float32)


def feats(Ac):
    prev, nxt = np.r_[Ac[:1], Ac[:-1]], np.r_[Ac[1:], Ac[-1:]]
    return np.c_[prev, Ac, nxt, Ac[:, -3:-1] - prev[:, -3:-1]]


rows = {c: (T[off[i]:off[i + 1]], feats(A[off[i]:off[i + 1]])) for i, c in enumerate(ids) if off[i + 1] - off[i] >= 1}
oof = pd.read_parquet(SD / "speed_oof.parquet")
tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "speed_mps"])
train_ids = [c for c in rows if c in tr.index]
tel = tel[tel.clip_id.isin(set(train_ids))]
X, y = [], []
for c, g in tel.groupby("clip_id"):
    t, F = rows[c]
    X.append(F); y.append(np.interp(t, g.t_s.to_numpy(), g.speed_mps.to_numpy()))
m = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.06, max_leaf_nodes=63,
                                  l2_regularization=1.0).fit(np.concatenate(X), np.concatenate(y))
out = []
# train clips: OOF (row order in speed_oof follows each clip's steps)
for c, g in oof.groupby("clip_id", sort=False):
    t = rows[c][0][:len(g)]
    out.append(pd.DataFrame(dict(clip_id=c, t=t, v=g.p_audio.to_numpy())))
ot = pd.read_csv(OS)
for c in ot.clip_id[ot.unseen]:
    if c in rows:
        t, F = rows[c]
        out.append(pd.DataFrame(dict(clip_id=c, t=t, v=m.predict(F))))
df = pd.concat(out, ignore_index=True)
df.to_parquet(SD / "speed_steps.parquet")
print(f"speed steps: {df.clip_id.nunique()} clips, {len(df)} rows", flush=True)
