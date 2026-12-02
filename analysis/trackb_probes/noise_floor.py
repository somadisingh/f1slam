"""Ceiling of the seen-circuit metric if a predictor knew the car's smooth trajectory exactly but not the
label noise of the telemetry xy knots. Truth = raw telemetry. Prediction = truth smoothed (Savitzky-Golay /
spline over W seconds), fractions from projecting smoothed xy at t=0, T onto the map."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "/scratch/pa2753/f1/repo/src")
from metric import score
from scipy.signal import savgol_filter
D = "/scratch/pa2753/f1/data"
tr = pd.read_csv(f"{D}/train.csv").set_index("clip_id")
fo = pd.read_csv("/scratch/pa2753/f1/repo/splits/folds.csv").set_index("clip_id")
ho = fo.index[fo.fold == -1]
tel = pd.read_csv(f"{D}/train_telemetry.csv"); tel = tel[tel.clip_id.isin(ho)]
QS = np.array([.25, .35, .45, .55, .65, .75])
L = {}; MP = {}
import glob, os
for f in glob.glob(f"{D}/tracks/*.csv"):
    m = pd.read_csv(f); t = m.track.iloc[0]
    xy = m[["x_m", "y_m"]].to_numpy(); fr = m.fraction.to_numpy()
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1); L[t] = seg.sum(); MP[t] = (xy, fr)
def proj(t, p):
    xy, fr = MP[t]
    # dense
    g = np.linspace(0, 1, 40001)
    if not hasattr(proj, "c"): proj.c = {}
    if t not in proj.c:
        proj.c[t] = np.c_[np.interp(g, fr, xy[:, 0]), np.interp(g, fr, xy[:, 1])]
    G = proj.c[t]
    return g[np.argmin(((G - p) ** 2).sum(1))]
truth = {}; tp = {}; preds = {w: {} for w in (0.3, 0.5, 0.8, 1.2)}
for c, x in tel.groupby("clip_id"):
    t = x.t_s.to_numpy(); xy = x[["x_m", "y_m"]].to_numpy(); T = tr.at[c, "duration_s"]; k = tr.at[c, "track"]
    P = np.c_[np.interp(QS * T, t, xy[:, 0]), np.interp(QS * T, t, xy[:, 1])]
    tp[c] = (P, xy)
    truth[c] = dict(track=k, fraction_start=tr.at[c, "fraction_start"], fraction_end=tr.at[c, "fraction_end"])
    for w in preds:
        n = int(round(w / 0.02)) | 1
        if n >= len(t): n = (len(t) - 1) | 1
        s = np.c_[savgol_filter(xy[:, 0], n, 3, mode="interp"), savgol_filter(xy[:, 1], n, 3, mode="interp")]
        Q = np.c_[np.interp(QS * T, t, s[:, 0]), np.interp(QS * T, t, s[:, 1])]
        fs = proj(k, s[0]); fe = proj(k, s[-1])
        r = dict(track=k, fraction_start=fs, fraction_end=fe)
        for i in range(6): r[f"x{i+1}"], r[f"y{i+1}"] = Q[i]
        preds[w][c] = r
tru = pd.DataFrame.from_dict(truth, orient="index")
# raw-truth fractions as sanity (start from proj of raw xy[0])
for w, p in preds.items():
    pr = pd.DataFrame.from_dict(p, orient="index")
    s, per = score(pr, tru, L, tp)
    g = per.groupby("track")[["s_start", "s_span", "s_path", "e_start", "e_span", "e_path"]].mean().mean()
    print(f"smooth {w:.1f}s: score {s:.4f}", g.round(4).to_dict(), "med e_start %.2f e_span %.2f" % (per.e_start.median(), per.e_span.median()))
