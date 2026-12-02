"""Holdout s_path (track-weighted) of the audio-distance interior shape, true ends, the clip's own xy trace as map.
Map-free A/B (burst has no track maps)."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "/scratch/pa2753/f1/repo/src")
from metric import path_error
D = "/scratch/pa2753/f1/data"; R = "/scratch/pa2753/f1"
tr = pd.read_csv(f"{D}/train.csv").set_index("clip_id")
fo = pd.read_csv(f"{R}/repo/splits/folds.csv").set_index("clip_id")
ho = set(fo.index[fo.fold == -1])
tel = pd.read_csv(f"{D}/train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m", "speed_mps"]); tel = tel[tel.clip_id.isin(ho)]
QS = np.array([.25, .35, .45, .55, .65, .75])
def load(p):
    z = np.load(p, allow_pickle=True); o = z["offsets"]; s = z["speed"].astype(np.float32); ids = z["clip_ids"]
    return {c: s[o[i]:o[i + 1]] for i, c in enumerate(ids) if c in ho}
SP = {n: load(f"{R}/preds/{n}/test_speed.npz") for n in sys.argv[1:]}
res = {n: [] for n in list(SP) + ["oracle_speed_mps", "lin"]}; trk = []
for c, x in tel.groupby("clip_id"):
    if any(c not in S for S in SP.values()): continue
    t = x.t_s.to_numpy(); xy = x[["x_m", "y_m"]].to_numpy(); v = x.speed_mps.to_numpy(); T = tr.at[c, "duration_s"]
    Dx = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    six = np.c_[np.interp(QS * T, t, xy[:, 0]), np.interp(QS * T, t, xy[:, 1])]
    tl = np.linalg.norm(np.diff(six, axis=0), axis=1).sum()
    if tl < 1: continue
    L = np.interp(T, t, Dx)
    def place(q):
        d = q * L
        return np.c_[np.interp(d, Dx, xy[:, 0]), np.interp(d, Dx, xy[:, 1])]
    trk.append(tr.at[c, "track"])
    for n, S in SP.items():
        a = S[c]; ta = np.arange(len(a)) * 0.02; Da = np.r_[0, np.cumsum(a[:-1] * 0.02)]
        q = np.interp(QS * T, ta, Da) / max(np.interp(T, ta, Da), 1e-6)
        res[n].append(path_error(place(q), six, tl))
    Dv = np.r_[0, np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(t))]
    res["oracle_speed_mps"].append(path_error(place(np.interp(QS * T, t, Dv) / np.interp(T, t, Dv)), six, tl))
    res["lin"].append(path_error(place(QS), six, tl))
trk = np.array(trk); print("holdout clips", len(trk))
for n, e in res.items():
    e = np.array(e); s = np.clip(1 - e / 0.2, 0, 1)
    print(f"{n:18s} s_path {pd.Series(s).groupby(trk).mean().mean():.4f}  med e {np.median(e):.4f}")
