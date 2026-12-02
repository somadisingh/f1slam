"""Holdout: per-clip best lag of the audio speed (video-synced) vs telemetry speed_mps and vs xy-derived speed.
Wide xy-lag spread => truth positions are desynced from the video per clip (label noise floor for ends)."""
import numpy as np, pandas as pd
D = "/scratch/pa2753/f1/data"; R = "/scratch/pa2753/f1"
fo = pd.read_csv(f"{R}/repo/splits/folds.csv").set_index("clip_id"); ho = set(fo.index[fo.fold == -1])
z = np.load(f"{R}/preds/audio_speed/test_speed.npz", allow_pickle=True); o = z["offsets"]
A = {c: z["speed"][o[i]:o[i + 1]].astype(np.float64) for i, c in enumerate(z["clip_ids"]) if c in ho}
tel = pd.read_csv(f"{D}/train_telemetry.csv", usecols=["clip_id", "x_m", "y_m", "speed_mps"]); tel = tel[tel.clip_id.isin(A)]
SH = np.arange(-40, 41)
def best(a, b):
    n = min(len(a), len(b)); a, b = a[:n], b[:n]; c = []
    for s in SH:
        x, y = (a[s:], b[:n - s]) if s >= 0 else (a[:n + s], b[-s:])
        x = x - x.mean(); y = y - y.mean(); c.append((x * y).sum() / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-9))
    c = np.array(c); return SH[c.argmax()], c.max()
rows = []
for c, x in tel.groupby("clip_id"):
    a = A[c]; v = x.speed_mps.to_numpy(); xy = x[["x_m", "y_m"]].to_numpy()
    vx = np.r_[np.linalg.norm(np.diff(xy, axis=0), axis=1) / 0.02, 0]; vx[-1] = vx[-2]
    vx = pd.Series(vx).rolling(25, center=True, min_periods=1).mean().to_numpy()
    if np.std(v) < 2 or len(v) < 200: continue  # need speed variation to lock the lag
    la, ca = best(a, v); lx, cx = best(a, vx); lvx, _ = best(v, vx)
    rows.append(dict(clip=c, lag_sp=la, c_sp=ca, lag_xy=lx, c_xy=cx, lag_sp_xy=lvx))
d = pd.DataFrame(rows); print(len(d), "clips with speed variation")
for k in ("lag_sp", "lag_xy", "lag_sp_xy"):
    q = d[d.c_sp > 0.8][k].quantile([.05, .25, .5, .75, .95]).round(1).to_dict(); print(k, "(frames; >0 = 1st lags 2nd)", q)
print("corr c_sp>0.8 rows:", (d.c_sp > .8).sum())
