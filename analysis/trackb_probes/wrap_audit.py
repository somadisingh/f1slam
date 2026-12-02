"""PLAN 12.3 audit: (1) telemetry heading sign vs map curvature sign, (2) map fraction vs arc length,
(3) DS-vs-L/n bin mismatch in drive_match (offset o*DS vs map bin o at o*L/n), per circuit."""
import sys
sys.path.insert(0, "/scratch/pa2753/f1/repo/src")
import numpy as np, pandas as pd
from pathlib import Path
from speed_from_map import curvature, resample, DS
from submission import TRACKS, track_csv
D = Path("/scratch/pa2753/f1/data")
tr = pd.read_csv(D / "train.csv")
tel = pd.read_csv(D / "train_telemetry.csv", usecols=["clip_id", "t_s", "heading_deg", "track_fraction", "speed_mps", "x_m", "y_m"])
rng = np.random.default_rng(0)
print("track  L  n  L-n*DS  max_offset_err_m  frac_vs_arc_maxdiff_m  corr(hdot, k*v)  corr(-hdot,k*v)  hd_vs_xy_heading_corr")
for t in sorted(tr.track.unique()):
    xy, L = resample(D, t); k, th = curvature(xy); n = len(k)
    m = pd.read_csv(track_csv(D, t)); mxy = m[["x_m", "y_m"]].to_numpy()
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(mxy, axis=0), axis=1))]
    fd = np.abs(m.fraction.to_numpy() - s / s[-1]).max() * L
    ids = tr[tr.track == t].clip_id.to_numpy(); ids = rng.choice(ids, min(40, len(ids)), replace=False)
    a, b, c1, c2 = [], [], [], []
    for cid, g in tel[tel.clip_id.isin(ids)].groupby("clip_id"):
        tt = g.t_s.to_numpy(); h = np.unwrap(np.deg2rad(g.heading_deg.to_numpy()))
        if len(tt) < 20: continue
        hd = np.gradient(h, tt)
        kv = np.interp((g.track_fraction.to_numpy() % 1) * L, np.arange(n) * L / n, k, period=L) * g.speed_mps.to_numpy()
        a.append(hd); b.append(kv)
        dxy = np.gradient(g[["x_m", "y_m"]].to_numpy(), axis=0)
        hxy = np.unwrap(np.arctan2(dxy[:, 1], dxy[:, 0]))
        c1.append(np.gradient(h)); c2.append(np.gradient(hxy))
    a, b = np.concatenate(a), np.concatenate(b); c1, c2 = np.concatenate(c1), np.concatenate(c2)
    ok = np.isfinite(a) & np.isfinite(b) & (np.abs(a) < 3)
    print(f"{t} {L:.0f} {n} {L - n*DS:.2f} {L - n*DS:.2f} {fd:.2f} {np.corrcoef(a[ok], b[ok])[0,1]:.3f} {np.corrcoef(-a[ok], b[ok])[0,1]:.3f} {np.corrcoef(c1, c2)[0,1]:.3f}", flush=True)
