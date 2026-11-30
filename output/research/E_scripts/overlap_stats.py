"""Stream E, part 2: what do overlaps look like, and what would a random clip-level
train/validation split imply for validation clips?

Uses train_groups.csv from group_recordings.py plus the pair lags recomputed here.
Model (reader-inferred, to be tested once videos are on disk): clips are windows placed
at random times in per-track source footage of total length T_k. Then the expected number
of overlapping pairs among N clips of mean length d is E ~= N^2 d / T  (pair overlap prob
~= 2d/T). Inverting gives T_k; the probability that a *validation* clip overlaps >= 1
train clip under a random split is 1 - exp(-N_train * 2d / T).

Run: .venv/bin/python -I output/research/E_scripts/overlap_stats.py data/meta output/research/E_scripts
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

META, OUT = Path(sys.argv[1]), Path(sys.argv[2])
tr = pd.read_csv(META / "train.csv")
g = pd.read_csv(OUT / "train_groups.csv")
tel = pd.read_csv(META / "train_telemetry.csv",
                  usecols=["clip_id", "t_s", "speed_mps", "track_fraction"])
tel = tel.merge(tr[["clip_id", "track"]], on="clip_id")
first = tel.groupby("clip_id").head(1).set_index("clip_id")
last = tel.groupby("clip_id").tail(1).set_index("clip_id")
maps = {f.stem: pd.read_csv(f) for f in (META / "tracks").glob("*.csv")}
laplen = {}
for k, m in maps.items():
    xy = m[["x_m", "y_m"]].to_numpy()
    laplen[k] = np.hypot(*np.diff(xy, axis=0).T).sum()

# --- overlap geometry inside linked groups -------------------------------------------
key = lambda d: list(zip(d.track, np.round(d.track_fraction * 1e6).astype(np.int64),
                         np.round(d.speed_mps * 100).astype(np.int64)))
ks = tel.assign(k=key(tel)).groupby("clip_id").k.apply(set)
TI = tr.set_index("clip_id")
multi = g[g.groupby("group_id").clip_id.transform("size") > 1]
types = {"nested": 0, "same_end": 0, "same_start": 0, "partial": 0}
ov_frac = []
for gid, d in multi.groupby("group_id"):
    ids = d.clip_id.tolist()
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = ids[i], ids[j]
            n = len(ks[a] & ks[b])
            if n == 0:
                continue
            la, lb = len(ks[a]), len(ks[b])
            ov_frac.append(n / min(la, lb))
            ra = TI.loc[a]; rb = TI.loc[b]
            if ra.fraction_end == rb.fraction_end:
                types["same_end"] += 1
            elif ra.fraction_start == rb.fraction_start:
                types["same_start"] += 1
            elif n >= 0.98 * min(la, lb):
                types["nested"] += 1
            else:
                types["partial"] += 1
print("overlap types among linked pairs:", types)
print("overlap / shorter clip quantiles:", np.quantile(ov_frac, [.1, .25, .5, .75, .9]).round(3))

# --- contiguity: does any clip start exactly where another (same track) ends? --------
res = []
for t, d in tr.groupby("track"):
    L = laplen[t]
    ends = last.loc[d.clip_id]; starts = first.loc[d.clip_id]
    fe = ends.track_fraction.to_numpy(); se = ends.speed_mps.to_numpy()
    fs = starts.track_fraction.to_numpy(); ss = starts.speed_mps.to_numpy()
    o = np.argsort(fs)
    for i in range(len(fe)):
        step = se[i] * 0.02 / L
        lo, hi = np.searchsorted(fs[o], [fe[i] + 0.3 * step, fe[i] + 1.7 * step])
        cand = o[lo:hi]
        cand = cand[np.abs(ss[cand] - se[i]) < 0.3]
        res.append(len(cand) > 0)
print("clips whose end is followed (next 50 Hz sample, speed within 0.3 m/s) by another clip's start: %.3f"
      % np.mean(res))

# --- random-window model: implied footage length and val-overlap probability ----------
vmean = tel.groupby("track").speed_mps.mean().to_dict()
rows = []
for t, d in g.groupby("track"):
    sizes = d.groupby("group_id").size()
    # edges ~ pairs inside groups (upper bound on direct overlaps; groups are small so ~exact)
    E = int((sizes * (sizes - 1) / 2).sum())
    N = len(d); dur = d.duration_s.mean()
    T = N * N * dur / max(E, 1)
    n_val_est = N * 10440 / 15240
    p_val = 1 - np.exp(-N * 2 * dur / T)
    rows.append(dict(track=t, N_train=N, mean_dur_s=round(dur, 2), pairs=E,
                     implied_footage_h=round(T / 3600, 2),
                     implied_laps=round(T * vmean[t] / laplen[t], 1),
                     p_val_overlaps_train=round(p_val, 3)))
R = pd.DataFrame(rows)
print(R.to_string(index=False))
print("weighted mean p(val clip overlaps >=1 train clip | random split):",
      round((R.p_val_overlaps_train * R.N_train).sum() / R.N_train.sum(), 3))
print("share of train clips overlapping >=1 other train clip:",
      round((g.groupby("group_id").clip_id.transform("size") > 1).mean(), 3))
R.to_csv(OUT / "overlap_model_per_track.csv", index=False)
