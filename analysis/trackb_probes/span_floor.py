"""Holdout: span floor. True span = (fe-fs)*L_map. Errors of oracle estimators: sum speed_mps*dt, xy path length,
best per-track scale of each. s_span = 1 - e/60, track-weighted."""
import glob, numpy as np, pandas as pd
D = "/scratch/pa2753/f1/data"
tr = pd.read_csv(f"{D}/train.csv").set_index("clip_id")
fo = pd.read_csv("/scratch/pa2753/f1/repo/splits/folds.csv").set_index("clip_id")
L = {}
for f in glob.glob(f"{D}/tracks/*.csv"):
    m = pd.read_csv(f); xy = m[["x_m", "y_m"]].to_numpy()
    L[m.track.iloc[0]] = np.linalg.norm(np.diff(np.r_[xy, xy[:1]], axis=0), axis=1).sum()
tel = pd.read_csv(f"{D}/train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m", "speed_mps"])
rows = []
for c, x in tel.groupby("clip_id"):
    k = tr.at[c, "track"]; fs, fe = tr.at[c, "fraction_start"], tr.at[c, "fraction_end"]
    if fe < fs: fe += 1
    xy = x[["x_m", "y_m"]].to_numpy(); v = x.speed_mps.to_numpy(); t = x.t_s.to_numpy()
    rows.append(dict(clip=c, track=k, fold=fo.at[c, "fold"], span=(fe - fs) * L[k],
                     dv=np.sum(0.5 * (v[1:] + v[:-1]) * np.diff(t)), dx=np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()))
d = pd.DataFrame(rows)
tw = lambda e, g: pd.Series(np.clip(1 - e / 60, 0, 1)).groupby(g.to_numpy()).mean().mean()
h = d[d.fold == -1]; o = d[d.fold >= 0]
for col in ("dv", "dx"):
    s = (o.span / o[col]).groupby(o.track).median()  # per-track scale from train folds
    e_raw = (h[col] - h.span).abs(); e_sc = (h[col] * h.track.map(s) - h.span).abs()
    print(f"{col}: raw med |e| {e_raw.median():.2f} m s_span {tw(e_raw.to_numpy(), h.track):.4f} | per-track scaled med {e_sc.median():.2f} m s_span {tw(e_sc.to_numpy(), h.track):.4f}")
