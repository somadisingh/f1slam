"""xy knot noise vs smooth speed integral: is the along-track residual a function of track location (same across laps)?
Also: knot timing structure (interval between slope changes)."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/scratch/pa2753/f1/repo/src")
from speed_from_map import resample
from pathlib import Path
DATA = Path("/scratch/pa2753/f1/data")
tel = pd.read_csv(DATA / "train_telemetry.csv")
tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
fo = pd.read_csv("/scratch/pa2753/f1/repo/splits/folds.csv").set_index("clip_id")
tel["track"] = tel.clip_id.map(tr.track); tel["lap"] = tel.clip_id.map(fo.lap_id)
BIN = 5.0
out, ivals = [], []
for t, g in tel.groupby("track"):
    L = resample(DATA, t)[1]; nb = int(L // BIN)
    recs = []
    for c, x in g.groupby("clip_id"):
        tt = x.t_s.to_numpy(); xy = x[["x_m", "y_m"]].to_numpy(); v = x.speed_mps.to_numpy()
        Dd = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        Ds = np.r_[0, np.cumsum(v[:-1] * np.diff(tt))]
        A = np.c_[Ds, np.ones_like(Ds)]; coef = np.linalg.lstsq(A, Dd, rcond=None)[0]
        r = Dd - A @ coef
        # knots: slope changes of xy
        sl = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        k = np.where(np.abs(np.diff(sl)) > 1e-3)[0] + 1
        if len(k) > 2: ivals.append(np.diff(tt[k]))
        f = x.track_fraction.to_numpy() % 1
        b = np.minimum((f * nb).astype(int), nb - 1)
        recs.append(pd.DataFrame(dict(lap=x.lap.iloc[0], b=b[k], r=r[k])))
    R = pd.concat(recs)
    m = R.groupby(["lap", "b"]).r.mean().reset_index()
    laps = m.lap.unique()
    rng = np.random.default_rng(0); rng.shuffle(laps)
    h1, h2 = set(laps[::2]), set(laps[1::2])
    a = m[m.lap.isin(h1)].groupby("b").r.mean(); bb = m[m.lap.isin(h2)].groupby("b").r.mean()
    j = a.index.intersection(bb.index)
    corr = np.corrcoef(a[j], bb[j])[0, 1]
    # fraction of per-knot residual variance explained by the location mean (leave-half-out)
    mm = m[m.lap.isin(h2)].merge(a.rename("pred"), left_on="b", right_index=True)
    ve = 1 - ((mm.r - mm.pred) ** 2).mean() / (mm.r ** 2).mean()
    out.append(dict(track=t, laps=len(laps), knot_sd=R.r.std(), half_corr=corr, var_expl=ve))
    print(out[-1], flush=True)
iv = np.concatenate(ivals)
print("knot interval s: median %.3f IQR %.3f-%.3f" % (np.median(iv), np.quantile(iv, .25), np.quantile(iv, .75)))
print(pd.DataFrame(out).to_string())
