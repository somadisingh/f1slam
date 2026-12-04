"""PLAN 13.1 pilot gate: do depth-selected far-pixel flow features (src/depth_yaw.py) help the HistGB yaw model?

Train clips: non-sim circuits (pilot_train list, from flow_train). Eval clips: the 6 sim circuits (held out).
Arms, all HGB with the drive_match hyper-parameters, trained on the same train clips:
  flow    288 flow-grid features (the current model's input)
  flow+da 288 + 11 depth features (+ the same 11 at t-0.2 and t+0.2)
  da      depth features only (with neighbours)
plus the physical arctan(u/f)/dt yaw (no training) and the production yaw (preds/drive_lagc/yaw.npz, trained on all
1,400 non-sim flow_train clips). Truth = (heading(t+0.1) - heading(t-0.1)) / 0.2 at each pair time t.
Gate (PLAN 13.1 / L1): pooled residual sd >= 30 % below production HGB, and per-circuit best-lag spread <= 0.05 s.
Usage: env/bin/python -u -I analysis/depth_yaw_eval.py <depth_dir> [train_list] [eval_list]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

R = Path("/scratch/pa2753/f1")
DD = Path(sys.argv[1])
TL = Path(sys.argv[2]) if len(sys.argv) > 2 else R / "work/depthyaw/pilot_train.txt"
EL = Path(sys.argv[3]) if len(sys.argv) > 3 else R / "work/depthyaw/pilot_eval.txt"
SIM = ["2025_hungarian", "2025_singapore", "2025_british", "2025_japanese", "2025_canadian", "2025_bahrain"]
LAGS = np.round(np.arange(-0.4, 0.401, 0.02), 2)
HP = dict(max_iter=400, learning_rate=0.08, max_leaf_nodes=63, l2_regularization=1.0)


def per_clip(z, key, keep=None):
    off, t, a, ids = z["offsets"], z["t"], z[key], z["clip_ids"]   # index the NpzFile once
    return {c: (t[off[i]:off[i + 1]].copy(), a[off[i]:off[i + 1]].copy()) for i, c in enumerate(ids)
            if keep is None or c in keep}


dz = [np.load(p) for p in sorted(DD.glob("shard_*.npz"))]
DA = {}
for z in dz:
    DA.update(per_clip(z, "D"))
want = set(DA)
ft, fg = np.load(R / "bundle/flow_train_shard_0.npz"), np.load(R / "bundle/flow_geo_shard_0.npz")
FT, FG = per_clip(ft, "F", want), per_clip(fg, "F", want)
yg = np.load(R / "preds/drive_lagc/yaw.npz")["yaw"]
fo, fgt, fids = fg["offsets"], fg["t"], fg["clip_ids"]
PROD = {c: (fgt[fo[i]:fo[i + 1]], yg[fo[i]:fo[i + 1]]) for i, c in enumerate(fids) if c in want}
trn = [c for c in TL.read_text().split() if c in DA and c in FT]
ev = [c for c in EL.read_text().split() if c in DA and c in FG]
tr = pd.read_csv(R / "data/train.csv", usecols=["clip_id", "track"]).set_index("clip_id").track
tel = pd.read_csv(R / "data/train_telemetry.csv", usecols=["clip_id", "t_s", "heading_deg"])
tel = tel[tel.clip_id.isin(set(trn) | set(ev))]
HD = {c: (g.t_s.to_numpy(), np.unwrap(np.deg2rad(g.heading_deg.to_numpy()))) for c, g in tel.groupby("clip_id")}
print(f"train clips {len(trn)}  eval clips {len(ev)}", flush=True)


def build(c, F):
    t, f = F[c]
    td, d = DA[c]
    n = min(len(t), len(td))
    t, f, d = t[:n], f[:n].astype(np.float32), d[:n]
    assert np.allclose(t, td[:n], atol=1e-3), c
    dm = np.vstack([d[:1], d[:-1]]); dp = np.vstack([d[1:], d[-1:]])
    tt, hh = HD[c]
    y = (np.interp(t + 0.1, tt, hh) - np.interp(t - 0.1, tt, hh)) / 0.2
    ok = (t > 0.15) & (t < tt[-1] - 0.15)
    return t[ok], f[ok], np.hstack([d, dm, dp])[ok], y[ok]


TR = [build(c, FT) for c in trn]
EV = {c: build(c, FG) for c in ev}
Xf = np.vstack([b[1] for b in TR]); Xd = np.vstack([b[2] for b in TR]); Y = np.concatenate([b[3] for b in TR])
ARMS = {"flow": lambda f, d: f, "flow+da": lambda f, d: np.hstack([f, d]), "da": lambda f, d: d}
PRED = {c: {} for c in ev}
for name, fx in ARMS.items():
    m = HistGradientBoostingRegressor(**HP).fit(fx(Xf, Xd), Y)
    for c, (t, f, d, y) in EV.items():
        PRED[c][name] = m.predict(fx(f, d))
    print("fit", name, flush=True)
for c, (t, f, d, y) in EV.items():
    PRED[c]["phys"] = np.nan_to_num(d[:, 8])
    pt, py = PROD[c]
    PRED[c]["prod"] = np.interp(t, pt, py)

names = ["prod", "flow", "flow+da", "da", "phys"]
rows = []
for c, (t, f, d, y) in EV.items():
    r = {"clip": c, "track": tr[c], "n": len(y)}
    for k in names:
        r[k] = np.std(PRED[c][k] - y)
        r["r_" + k] = np.corrcoef(PRED[c][k], y)[0, 1] if np.std(PRED[c][k]) > 0 else np.nan
    rows.append(r)
df = pd.DataFrame(rows)
pool = {k: np.sqrt((df[k] ** 2 * df.n).sum() / df.n.sum()) for k in names}
print("\npooled residual sd (rad/s):", "  ".join(f"{k} {v:.4f}" for k, v in pool.items()))
print("ratio vs prod:", "  ".join(f"{k} {pool[k] / pool['prod']:.3f}" for k in names))
print("median clip corr:", "  ".join(f"{k} {df['r_' + k].median():.3f}" for k in names))
print("\nper-track median residual sd:\n", df.groupby("track")[names].median().round(4).to_string(), sep="")
# gain of the physical yaw (slope of truth on phys) per track
print("\nphys gain (lstsq slope truth~phys) per track:")
for trk in SIM:
    cs = [c for c in ev if tr[c] == trk]
    p = np.concatenate([PRED[c]["phys"] for c in cs]); y = np.concatenate([EV[c][3] for c in cs])
    print(f"  {trk:16s} gain {np.dot(p, y) / np.dot(p, p):.3f}  r {np.corrcoef(p, y)[0, 1]:.3f}")
print("\nper-circuit best lag (s) vs truth:")
lag = {}
for trk in SIM:
    cs = [c for c in ev if tr[c] == trk]
    lag[trk] = {}
    for k in names:
        best, bc = 0, -9
        for L in LAGS:
            p = np.concatenate([np.interp(EV[c][0] - L, EV[c][0], PRED[c][k]) for c in cs])
            y = np.concatenate([EV[c][3] for c in cs])
            cc = np.corrcoef(p, y)[0, 1]
            if cc > bc:
                best, bc = L, cc
        lag[trk][k] = best
lg = pd.DataFrame(lag).T[names]
print(lg.to_string())
print("lag spread:", "  ".join(f"{k} {lg[k].max() - lg[k].min():.2f}" for k in names))
best = min(["flow+da", "da", "phys"], key=lambda k: pool[k])
sd_ok = pool[best] <= 0.7 * pool["prod"]
lag_ok = (lg[best].max() - lg[best].min()) <= 0.05
print(f"\nGATE best arm {best}: sd ratio {pool[best] / pool['prod']:.3f} ({'PASS' if sd_ok else 'FAIL'} <= 0.70), "
      f"lag spread {lg[best].max() - lg[best].min():.2f} s ({'PASS' if lag_ok else 'FAIL'} <= 0.05)")
print(f"flow+da vs flow (same train set): {pool['flow+da'] / pool['flow']:.3f}")
df.to_csv(DD / "pilot_eval.csv", index=False)
