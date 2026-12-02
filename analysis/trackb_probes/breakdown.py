"""Holdout component breakdown of a rows file + headroom (set one component perfect)."""
import sys, glob, numpy as np, pandas as pd
sys.path.insert(0, "/scratch/pa2753/f1/repo/src")
from metric import score
D = "/scratch/pa2753/f1/data"
tr = pd.read_csv(f"{D}/train.csv").set_index("clip_id")
L = {}
for f in glob.glob(f"{D}/tracks/*.csv"):
    m = pd.read_csv(f); xy = m[["x_m", "y_m"]].to_numpy()
    L[m.track.iloc[0]] = np.linalg.norm(np.diff(np.r_[xy, xy[:1]], axis=0), axis=1).sum()
pred = pd.read_csv(sys.argv[1]).set_index("clip_id")
tel = pd.read_csv(f"{D}/train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m"]); tel = tel[tel.clip_id.isin(pred.index)]
QS = np.array([.25, .35, .45, .55, .65, .75]); TP = {}
for c, x in tel.groupby("clip_id"):
    t = x.t_s.to_numpy(); T = tr.at[c, "duration_s"]
    TP[c] = (np.c_[np.interp(QS * T, t, x.x_m), np.interp(QS * T, t, x.y_m)], x[["x_m", "y_m"]].to_numpy())
f, o = score(pred, tr, L, TP)
tw = lambda s: s.groupby(o.track).mean().mean()
print(f"score {f:.4f}  ok {tw(o.ok.astype(float)):.4f}")
for k in ("e_start", "e_span", "e_path"): print(f"  {k} median {o[k].median():.3f}  p90 {o[k].quantile(.9):.3f}")
ss = np.clip(1 - o.e_start / 100, 0, 1); sp = np.clip(1 - o.e_span / 60, 0, 1); sh = np.clip(1 - o.e_path / .2, 0, 1)
print(f"  s_start {tw(ss):.4f}  s_span {tw(sp):.4f}  s_path {tw(sh):.4f}")
okf = o.ok.astype(float)
for name, a, b, c in [("start perfect", 1, sp, sh), ("span perfect", ss, 1, sh), ("path perfect", ss, sp, 1), ("ends perfect", 1, 1, sh)]:
    print(f"  {name:14s} -> {tw(okf * (0.10 + 0.25 * a + 0.15 * b + 0.50 * c)):.4f}")
print(o.groupby("track").score.mean().sort_values().round(4).to_string())
