"""Holdout, own trace as map, true ends. Is the speed_mps -> xy shape gap a per-clip time lag?
oracle per-clip best shift d (frames) of speed_mps; distribution of d; s_path with global vs per-clip shift.
Also: ratio(f) repeatability across laps (between-lap corr of the xy/speed ratio profile on the same track)."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "/scratch/pa2753/f1/repo/src")
from metric import path_error
D = "/scratch/pa2753/f1/data"; R = "/scratch/pa2753/f1"
tr = pd.read_csv(f"{D}/train.csv").set_index("clip_id")
fo = pd.read_csv(f"{R}/repo/splits/folds.csv").set_index("clip_id")
tel = pd.read_csv(f"{D}/train_telemetry.csv")
QS = np.array([.25, .35, .45, .55, .65, .75]); SH = np.arange(-30, 31, 2)
ho = set(fo.index[fo.fold == -1])
best, sg, sb, trk = [], [], [], []
for c, x in tel[tel.clip_id.isin(ho)].groupby("clip_id"):
    t = x.t_s.to_numpy(); xy = x[["x_m", "y_m"]].to_numpy(); v = x.speed_mps.to_numpy(); T = tr.at[c, "duration_s"]
    Dx = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    six = np.c_[np.interp(QS * T, t, xy[:, 0]), np.interp(QS * T, t, xy[:, 1])]
    tl = np.linalg.norm(np.diff(six, axis=0), axis=1).sum()
    if tl < 1 or len(v) < 80: continue
    L = np.interp(T, t, Dx)
    E = []
    for d in SH:
        vv = np.roll(v, -d)
        if d > 0: vv[-d:] = v[-1]
        elif d < 0: vv[:-d] = v[0]
        Dv = np.r_[0, np.cumsum(0.5 * (vv[1:] + vv[:-1]) * np.diff(t))]
        q = np.interp(QS * T, t, Dv) / np.interp(T, t, Dv); dd = q * L
        E.append(path_error(np.c_[np.interp(dd, Dx, xy[:, 0]), np.interp(dd, Dx, xy[:, 1])], six, tl))
    E = np.array(E); best.append(SH[E.argmin()]); sg.append(E[SH == 4][0]); sb.append(E.min()); trk.append(tr.at[c, "track"])
trk = np.array(trk); f = lambda e: pd.Series(np.clip(1 - np.array(e) / .2, 0, 1)).groupby(trk).mean().mean()
print("global +4: %.4f   per-clip oracle shift: %.4f" % (f(sg), f(sb)))
b = pd.Series(best); print("best shift quantiles (frames)", b.quantile([.05, .25, .5, .75, .95]).to_dict())
print("per-track median best shift", pd.Series(best).groupby(trk).median().to_dict())
# between-lap repeatability of the ratio profile vs fraction, 3 tracks, train laps
for k in tr.track.unique()[:4]:
    ids = tr.index[(tr.track == k)]
    G = []
    for c, x in tel[tel.clip_id.isin(ids)].groupby("clip_id"):
        xy = x[["x_m", "y_m"]].to_numpy(); v = x.speed_mps.to_numpy(); fr = x.track_fraction.to_numpy()
        if len(v) < 200: continue
        W = 25; i = np.arange(W, len(v) - W, 10)
        Dx = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]; Dv = np.r_[0, np.cumsum(v[:-1] * .02)]
        r = (Dx[i + W] - Dx[i - W]) / np.maximum(Dv[i + W] - Dv[i - W], 1e-3)
        G.append(pd.DataFrame(dict(c=c, b=np.round(fr[i] * 400).astype(int), r=r)))
    G = pd.concat(G); m = G.groupby("b").r.transform("mean"); n = G.groupby("b").r.transform("count")
    G = G[n >= 5]; m = m[n >= 5]
    print(f"{k}: ratio var {G.r.var():.5f}, explained by location mean {1 - (G.r - m).var() / G.r.var():.3f}")
