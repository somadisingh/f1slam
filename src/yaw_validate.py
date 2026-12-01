"""Validate the phase-correlation yaw signal against telemetry heading on train clips.

For each pair (mid-time t, dt = STEP/50 s): true yaw step = heading(t + dt/2) - heading(t - dt/2) (deg, unwrapped).
Fits dx_px = g * dpsi_rad + b (robust, pooled), reports correlation, implied focal length (g * 3 at 640-wide
-> f at 1920), residual noise, and per-clip total heading change error after calibration.
Usage: env/bin/python -I src/yaw_validate.py <yaw_dir> <data_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

Y, DATA = Path(sys.argv[1]), Path(sys.argv[2])
sh = [np.load(p) for p in sorted(Y.glob("shard_*.npz"))]
ids = np.concatenate([s["clip_ids"] for s in sh])
split = np.concatenate([s["split"] for s in sh])
lens = np.concatenate([np.diff(s["offsets"]) for s in sh])
t, dx, dy, rs = (np.concatenate([s[k] for s in sh]) for k in ("t", "dx", "dy", "resp"))
off = np.concatenate([[0], np.cumsum(lens)])
tr_ids = set(ids[split == 0])
tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "heading_deg", "speed_mps"])
tel = tel[tel.clip_id.isin(tr_ids)]
H = {c: (g.t_s.to_numpy(), np.unwrap(np.deg2rad(g.heading_deg.to_numpy())), g.speed_mps.to_numpy())
     for c, g in tel.groupby("clip_id")}
X, Yt, R, C, V = [], [], [], [], []
for i, c in enumerate(ids):
    if c not in H:
        continue
    tt, hh, vv = H[c]
    sl = slice(off[i], off[i + 1])
    ti = t[sl]
    dt = 0.1
    dpsi = np.interp(ti + dt / 2, tt, hh) - np.interp(ti - dt / 2, tt, hh)
    X.append(dx[sl]); Yt.append(dpsi); R.append(rs[sl]); C.append(np.full(len(ti), i)); V.append(np.interp(ti, tt, vv))
X, Yt, R, C, V = map(np.concatenate, (X, Yt, R, C, V))
print(f"train clips {len(set(C))}, pairs {len(X)}")
ok = np.isfinite(X) & (np.abs(X) < 200)
for it in range(3):
    A = np.c_[Yt[ok], np.ones(ok.sum())]
    g, b = np.linalg.lstsq(A, X[ok], rcond=None)[0]
    r = X - (g * Yt + b)
    s = 1.4826 * np.median(np.abs(r[ok]))
    ok = ok & (np.abs(r) < 4 * s)
print(f"dx = {g:.1f} * dpsi + {b:.2f}  -> implied f at 1920 = {abs(g) * 3:.0f} px (true 980); "
      f"inliers {ok.mean():.3f}; robust residual sd {s:.2f} px = {np.rad2deg(s / abs(g)):.3f} deg per 0.1 s")
print(f"corr(dx, dpsi) all {np.corrcoef(X[np.abs(X) < 200], Yt[np.abs(X) < 200])[0, 1]:.4f}, inliers "
      f"{np.corrcoef(X[ok], Yt[ok])[0, 1]:.4f}")
for lo, hi in ((0, .05), (.05, .1), (.1, .2), (.2, 1.1)):
    m = (R >= lo) & (R < hi)
    if m.any():
        print(f"  response [{lo},{hi}): n {m.sum()}, inlier rate {ok[m].mean():.3f}")
# per-clip total heading change: sum of calibrated steps vs truth
est = (X - b) / g
dfc = pd.DataFrame(dict(c=C, est=np.where(ok, est, np.nan), true=Yt))
agg = dfc.groupby("c").agg(est=("est", lambda s: np.nansum(s)), true=("true", "sum"), n_out=("est", lambda s: s.isna().sum()))
err = np.rad2deg(agg.est - agg.true)
print(f"per-clip total heading change: true |sum| median {np.rad2deg(np.median(np.abs(agg.true))):.1f} deg; "
      f"error median {np.median(np.abs(err)):.2f} deg, p90 {np.quantile(np.abs(err), .9):.2f} deg")
# speed dependence of the bias (translation parallax)
for lo, hi in ((0, 40), (40, 60), (60, 80), (80, 120)):
    m = ok & (V >= lo) & (V < hi)
    if m.any():
        print(f"  speed [{lo},{hi}) m/s: n {m.sum()}, mean residual {r[m].mean():.2f} px, sd {r[m].std():.2f}")
