"""Is telemetry speed_mps a time-shifted / scaled version of the xy displacement speed?"""
import numpy as np, pandas as pd
tel = pd.read_csv("/scratch/pa2753/f1/data/train_telemetry.csv")
tr = pd.read_csv("/scratch/pa2753/f1/data/train.csv").set_index("clip_id")
rng = np.random.default_rng(0)
ids = rng.choice(tel.clip_id.unique(), 1500, replace=False)
LAGS = np.arange(-40, 41)  # frames of 20 ms
acc = np.zeros(len(LAGS)); n = 0; rows = []
for c, x in tel[tel.clip_id.isin(ids)].groupby("clip_id"):
    xy = x[["x_m", "y_m"]].to_numpy(); v = x.speed_mps.to_numpy()
    vd = np.r_[np.linalg.norm(np.diff(xy, axis=0), axis=1) / 0.02, np.nan]
    vd = pd.Series(vd).rolling(5, center=True, min_periods=1).mean().to_numpy()
    m = len(v) - 1
    if m < 150: continue
    err = []
    for k, l in enumerate(LAGS):
        a = v[max(0, l):m + min(0, l)]; b = vd[max(0, -l):m - max(0, l)]
        err.append(np.nanmean(np.abs(a - b)))
    err = np.array(err); acc += err; n += 1
    best = LAGS[np.argmin(err)]
    rows.append(dict(clip=c, track=tr.at[c, "track"], best=best, e0=err[LAGS == 0][0], eb=err.min(), ratio=np.nansum(vd[:m]) / v[:m].sum(),
                     uniq=len(np.unique(v)) / len(v), dv0=np.mean(np.diff(v) == 0)))
d = pd.DataFrame(rows)
print("mean |v - vdisp| by lag (frames of 20 ms):")
for l, e in zip(LAGS[::4], (acc / n)[::4]): print(f"  {l:+d}: {e:.3f}")
print("best lag per clip: median", d.best.median(), "IQR", d.best.quantile(.25), d.best.quantile(.75))
print("per track best-lag median:\n", d.groupby("track").best.median().to_string())
print("frac of frames with speed unchanged from previous frame: median %.3f" % d.dv0.median())
print("disp/speed ratio median %.4f IQR %.4f-%.4f" % (d.ratio.median(), d.ratio.quantile(.25), d.ratio.quantile(.75)))
