"""EDA pass 1: label structure, track maps, telemetry consistency.

Run: .venv/bin/python -I analysis/eda1.py data/meta
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

META = Path(sys.argv[1])
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

tr = pd.read_csv(META / "train.csv")
ss = pd.read_csv(META / "sample_submission.csv")
print("train.csv", tr.shape, "\n", tr.head(3), "\n", tr.describe().T)
print("sample_submission", ss.shape, "\n", ss.head(3))
print("sample_submission track values:", ss.track.value_counts().head())
print("unique fps/w/h/focal:", tr.fps.unique(), tr.width.unique(), tr.height.unique(), tr.focal_px.unique())
print("n_samples == duration*50+1:", np.allclose(tr.n_samples, tr.duration_s * 50 + 1))
print("clip_id overlap train/val:", len(set(tr.clip_id) & set(ss.clip_id)))

# ---- track maps
maps = {}
rows = []
for f in sorted((META / "tracks").glob("*.csv")):
    m = pd.read_csv(f)
    name = m.track.iloc[0]
    xy = m[["x_m", "y_m"]].to_numpy()
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    L = seg.sum()
    frac = m.fraction.to_numpy()
    # is fraction proportional to arc length?
    s = np.concatenate([[0], np.cumsum(seg)]) / L
    maps[name] = (frac, xy, L)
    rows.append(dict(track=name, file=f.name, n=len(m), length_m=L,
                     seg_mean=seg.mean(), seg_cv=seg.std() / seg.mean(),
                     max_abs_frac_vs_arclen=np.abs(s - frac).max(),
                     closed_gap_m=np.linalg.norm(xy[0] - xy[-1]),
                     x0=xy[0, 0], y0=xy[0, 1],
                     init_heading_deg=np.degrees(np.arctan2(xy[5, 1] - xy[0, 1], xy[5, 0] - xy[0, 0]))))
tm = pd.DataFrame(rows)
print("\nTRACK MAPS\n", tm.to_string())

# ---- per-track counts / coverage
tr["span"] = tr.fraction_end - tr.fraction_start
tr["L"] = tr.track.map({k: v[2] for k, v in maps.items()})
tr["span_m"] = tr.span * tr.L
tr["mean_speed"] = tr.span_m / tr.duration_s
g = tr.groupby("track").agg(n=("clip_id", "size"), dur=("duration_s", "mean"), span_m=("span_m", "mean"),
                            v=("mean_speed", "mean"), fs_min=("fraction_start", "min"), fe_max=("fraction_end", "max"))
g["coverage_x"] = tr.groupby("track").span.sum()
print("\nPER TRACK\n", g.to_string())
print("tracks in train not in maps:", set(tr.track) - set(maps), "maps not in train:", set(maps) - set(tr.track))
print("\nspan_m quantiles", tr.span_m.quantile([0, .05, .25, .5, .75, .95, 1]).round(1).to_dict())
print("mean speed km/h quantiles", (tr.mean_speed * 3.6).quantile([0, .05, .5, .95, 1]).round(1).to_dict())
print("duration quantiles", tr.duration_s.quantile([0, .05, .5, .95, 1]).round(2).to_dict())
print("duration granularity (unique count, sample):", tr.duration_s.nunique(), np.sort(tr.duration_s.unique())[:10])

# fraction_start coverage histogram per track (bins of 0.05)
bins = np.linspace(0, 1, 21)
cov = np.zeros((len(maps), 20))
names = sorted(maps)
for i, n in enumerate(names):
    sub = tr[tr.track == n]
    for a, b in zip(sub.fraction_start, sub.fraction_end):
        cov[i] += np.clip(np.minimum(b, bins[1:]) - np.maximum(a, bins[:-1]), 0, None) / 0.05
print("\ncoverage depth per 5% bin (clips overlapping), min per track:")
for n, c in zip(names, cov):
    print(f"  {n:28s} min {c.min():6.1f}  max {c.max():6.1f}  zero-bins {(c < 0.5).sum()}")
