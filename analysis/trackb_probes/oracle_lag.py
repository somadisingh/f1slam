"""Holdout, true ends: s_path when the interior shape is the integral of telemetry speed_mps shifted by d frames
(and smoothed), vs the integral of xy displacement. Tests whether the speed->xy gap is a fixed lag."""
import sys, glob, numpy as np, pandas as pd
sys.path.insert(0, "/scratch/pa2753/f1/repo/src")
from metric import path_error, clip_scores
D = "/scratch/pa2753/f1/data"
tr = pd.read_csv(f"{D}/train.csv").set_index("clip_id")
fo = pd.read_csv("/scratch/pa2753/f1/repo/splits/folds.csv").set_index("clip_id")
ho = set(fo.index[fo.fold == -1])
tel = pd.read_csv(f"{D}/train_telemetry.csv"); tel = tel[tel.clip_id.isin(ho)]
QS = np.array([.25, .35, .45, .55, .65, .75])
MP = {}
for f in glob.glob(f"{D}/tracks/*.csv"):
    m = pd.read_csv(f); MP[m.track.iloc[0]] = (m.fraction.to_numpy(), m[["x_m", "y_m"]].to_numpy())
def mxy(k, f):
    fr, xy = MP[k]; f = np.mod(f, 1.0)
    return np.c_[np.interp(f, fr, xy[:, 0]), np.interp(f, fr, xy[:, 1])]
VAR = ["xy"] + [f"v{d:+d}" for d in (-8, -4, 0, 2, 4, 6, 8, 12, 16)] + ["v+4_sm15"]
res = {v: [] for v in VAR}; trk = []
for c, x in tel.groupby("clip_id"):
    t = x.t_s.to_numpy(); xy = x[["x_m", "y_m"]].to_numpy(); v = x.speed_mps.to_numpy()
    T = tr.at[c, "duration_s"]; k = tr.at[c, "track"]; fs = tr.at[c, "fraction_start"]; fe = tr.at[c, "fraction_end"]
    if fe < fs: fe += 1
    six = np.c_[np.interp(QS * T, t, xy[:, 0]), np.interp(QS * T, t, xy[:, 1])]
    tl = np.linalg.norm(np.diff(six, axis=0), axis=1).sum()
    trk.append(k)
    for name in VAR:
        if name == "xy":
            Dc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        else:
            d = int(name[1:].split("_")[0]); vv = np.roll(v, -d)
            if d > 0: vv[-d:] = v[-1]
            elif d < 0: vv[:-d] = v[0]
            if "sm" in name: vv = pd.Series(vv).rolling(15, center=True, min_periods=1).mean().to_numpy()
            Dc = np.r_[0, np.cumsum(0.5 * (vv[1:] + vv[:-1]) * np.diff(t))]
        q = np.interp(QS * T, t, Dc) / Dc[-1]
        P = mxy(k, fs + (fe - fs) * q)
        res[name].append(path_error(P, six, tl))
trk = np.array(trk)
for name in VAR:
    e = np.array(res[name]); s = np.clip(1 - e / 0.2, 0, 1)
    tw = pd.Series(s).groupby(trk).mean().mean()
    print(f"{name:10s} s_path {tw:.4f}  med e_path {np.median(e):.4f}")
