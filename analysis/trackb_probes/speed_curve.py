"""Is the xy-displacement / speed_mps gap a function of speed (or of acceleration / yaw)? Train folds only."""
import numpy as np, pandas as pd
D = "/scratch/pa2753/f1/data"
fo = pd.read_csv("/scratch/pa2753/f1/repo/splits/folds.csv").set_index("clip_id")
tel = pd.read_csv(f"{D}/train_telemetry.csv")
tel = tel[tel.clip_id.isin(fo.index[fo.fold >= 0])]
rows = []
for c, x in tel.groupby("clip_id"):
    xy = x[["x_m", "y_m"]].to_numpy(); v = x.speed_mps.to_numpy(); h = np.unwrap(np.deg2rad(x.heading_deg.to_numpy()))
    if len(v) < 100: continue
    W = 25
    Dx = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    Dv = np.r_[0, np.cumsum(0.5 * (v[1:] + v[:-1]) * 0.02)]
    i = np.arange(W, len(v) - W, W)
    vx = (Dx[i + W] - Dx[i - W]) / (2 * W * 0.02); vv = (Dv[i + W] - Dv[i - W]) / (2 * W * 0.02)
    acc = (v[i + W] - v[i - W]) / (2 * W * 0.02); yr = np.abs(h[i + W] - h[i - W]) / (2 * W * 0.02)
    rows.append(pd.DataFrame(dict(clip=c, vx=vx, vv=vv, acc=acc, yr=yr)))
d = pd.concat(rows); d = d[d.vv > 5]
d["r"] = d.vx / d.vv
print("frames", len(d), "ratio median %.4f" % d.r.median())
for col, bins in (("vv", [0, 20, 30, 40, 50, 60, 70, 80, 100]), ("acc", [-60, -30, -15, -5, 5, 10, 20]), ("yr", [0, .05, .1, .2, .4, .8, 3])):
    g = d.groupby(pd.cut(d[col], bins), observed=True).r.agg(["median", "count"])
    print(col); print(g.round(4).to_string())
# speed-only correction quality: how much of ratio variance does a binned f(v, acc, yr) explain?
d["key"] = pd.cut(d.vv, [0, 20, 30, 40, 50, 60, 70, 80, 100]).astype(str) + pd.cut(d.acc, [-60, -30, -15, -5, 5, 10, 20]).astype(str) + pd.cut(d.yr, [0, .05, .1, .2, .4, .8, 3]).astype(str)
m = d.groupby("key").r.transform("median")
print("var ratio %.6f, resid after f(v,acc,yr) %.6f" % (d.r.var(), (d.r - m).var()))
