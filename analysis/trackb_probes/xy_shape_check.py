"""Holdout s_path (track-weighted) of the audio-distance interior shape, for several speed npz files.
Ends: true fractions, and predicted fractions from the peer's holdout rows (ho_rows_v4r0.csv)."""
import sys, glob, numpy as np, pandas as pd
sys.path.insert(0, "/scratch/pa2753/f1/repo/src")
from metric import path_error
D = "/scratch/pa2753/f1/data"; R = "/scratch/pa2753/f1"
tr = pd.read_csv(f"{D}/train.csv").set_index("clip_id")
fo = pd.read_csv(f"{R}/repo/splits/folds.csv").set_index("clip_id")
ho = set(fo.index[fo.fold == -1])
tel = pd.read_csv(f"{D}/train_telemetry.csv"); tel = tel[tel.clip_id.isin(ho)]
hr = pd.read_csv(f"{R}/preds/end_stack/ho_rows_v4r0.csv").set_index("clip_id")
fsc = "fraction_start" if "fraction_start" in hr else "fs"; fec = "fraction_end" if "fraction_end" in hr else "fe"
QS = np.array([.25, .35, .45, .55, .65, .75])
MP = {}
for f in glob.glob(f"{D}/tracks/*.csv"):
    m = pd.read_csv(f); MP[m.track.iloc[0]] = (m.fraction.to_numpy(), m[["x_m", "y_m"]].to_numpy())
def mxy(k, f):
    fr, xy = MP[k]; f = np.mod(f, 1.0)
    return np.c_[np.interp(f, fr, xy[:, 0]), np.interp(f, fr, xy[:, 1])]
def load(p):
    z = np.load(p, allow_pickle=True); o = z["offsets"]; s = z["speed"].astype(np.float32)
    return {c: s[o[i]:o[i + 1]] for i, c in enumerate(z["clip_ids"]) if c in ho}
SRC = {n: f"{R}/preds/{n}/test_speed.npz" for n in sys.argv[1:]}
SP = {n: load(p) for n, p in SRC.items() if glob.glob(p)}
TRUE = {}
for c, x in tel.groupby("clip_id"):
    t = x.t_s.to_numpy(); xy = x[["x_m", "y_m"]].to_numpy(); T = tr.at[c, "duration_s"]
    six = np.c_[np.interp(QS * T, t, xy[:, 0]), np.interp(QS * T, t, xy[:, 1])]
    TRUE[c] = (six, np.linalg.norm(np.diff(six, axis=0), axis=1).sum(), T)
common = set(TRUE)
for n in SP: common &= set(SP[n])
common = sorted(common & set(hr.index)); trk = tr.track.reindex(common).to_numpy()
print("holdout clips", len(common), "sources", list(SP))
for n, S in SP.items():
    for ends in ("true", "pred"):
        sc = []
        for c in common:
            six, tl, T = TRUE[c]; k = tr.at[c, "track"]
            if ends == "true": fs, fe = tr.at[c, "fraction_start"], tr.at[c, "fraction_end"]
            else: fs, fe = hr.at[c, fsc], hr.at[c, fec]
            if fe < fs: fe += 1
            a = S[c]; Da = np.r_[0, np.cumsum(a[:-1] * 0.02)]; ta = np.arange(len(a)) * 0.02
            q = np.interp(QS * T, ta, Da) / max(np.interp(T, ta, Da), 1e-6)
            sc.append(max(0, 1 - path_error(mxy(k, fs + (fe - fs) * q), six, tl) / 0.2))
        tw = pd.Series(sc).groupby(trk).mean()
        print(f"{n:14s} ends={ends:4s} s_path {tw.mean():.4f}  (LB-equiv x0.5x20/23 = {0.5*tw.mean()*20/23:.4f})")
