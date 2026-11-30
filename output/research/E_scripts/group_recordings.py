"""Reconstruct source-recording groups among training clips (stream E).

Two clips cut from the same source recording and overlapping in time share *exact*
telemetry samples (same track, same track_fraction to 1e-6, same speed to 0.01 m/s).
We link two clips when they share >= MIN_SHARED samples AND the time offset between
the shared samples is consistent (the same lag for >= 90% of them), then take
connected components (union-find). A component = a maximal chain of overlapping
clips = one contiguous stretch of one recording ("segment").

Run (CPU-light, ~1 GB RAM):
  .venv/bin/python -I output/research/E_scripts/group_recordings.py data/meta output/research/E_scripts
Outputs: train_groups.csv (clip_id, group_id, track, ...), group_summary.csv, printed report.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

META = Path(sys.argv[1])
OUT = Path(sys.argv[2])
MIN_SHARED = 25  # 0.5 s of identical 50 Hz samples

tr = pd.read_csv(META / "train.csv")
cid2i = {c: i for i, c in enumerate(tr.clip_id)}
tel = pd.read_csv(META / "train_telemetry.csv",
                  usecols=["clip_id", "t_s", "speed_mps", "track_fraction"])
tel["ci"] = tel.clip_id.map(cid2i).astype(np.int32)
tel = tel.drop(columns="clip_id")
trk_codes, trk_names = pd.factorize(tr.track)
tel["tk"] = trk_codes[tel.ci.to_numpy()].astype(np.int16)
tel["fq"] = np.round(tel.track_fraction * 1e6).astype(np.int64)
tel["sq"] = np.round(tel.speed_mps * 100).astype(np.int64)
tel["tq"] = np.round(tel.t_s * 50).astype(np.int32)  # frame index
print("samples", len(tel), "clips", tel.ci.nunique())

# key = (track, fraction, speed); keep keys occurring in >= 2 distinct clips
key = (tel.tk.to_numpy().astype(np.int64) << 50) | (tel.fq.to_numpy() << 16) | tel.sq.to_numpy()
tel["key"] = key
tel = tel.drop_duplicates(["key", "ci"])
cnt = tel.groupby("key").ci.transform("size")
sh = tel[cnt >= 2][["key", "ci", "tq"]].sort_values(["key", "ci"])
print("shared samples (rows, distinct keys):", len(sh), sh.key.nunique())
ksize = sh.groupby("key").size()
print("clips per shared key: median", ksize.median(), "max", ksize.max(),
      "\n", ksize.value_counts().sort_index().head(12).to_string())

# all pairs within each key (k is small) -> (a, b, lag)
k = sh.key.to_numpy(); c = sh.ci.to_numpy(); t = sh.tq.to_numpy()
starts = np.r_[0, np.flatnonzero(np.diff(k)) + 1, len(k)]
A, B, L = [], [], []
sizes = np.diff(starts)
for s in np.unique(sizes):
    idx = starts[:-1][sizes == s]
    for i in range(s):
        for j in range(i + 1, s):
            A.append(c[idx + i]); B.append(c[idx + j]); L.append(t[idx + j] - t[idx + i])
pairs = pd.DataFrame({"a": np.concatenate(A), "b": np.concatenate(B), "lag": np.concatenate(L)})
pc = pairs.groupby(["a", "b", "lag"]).size().rename("n").reset_index()
tot = pc.groupby(["a", "b"]).n.agg(["sum", "max"])
tot["consistency"] = tot["max"] / tot["sum"]
print("candidate pairs:", len(tot))
print("pair shared-sample count quantiles:\n", tot["sum"].quantile([.01, .05, .25, .5, .9]).to_string())
print("pairs with lag consistency <0.9:", (tot.consistency < .9).sum())
good = tot[(tot["max"] >= MIN_SHARED) & (tot.consistency >= .9)].reset_index()
weak = tot[(tot["max"] < MIN_SHARED)]
print(f"linked pairs (>= {MIN_SHARED} shared, lag-consistent):", len(good),
      "| weak/coincidental pairs dropped:", len(weak))

# union-find
par = np.arange(len(tr))
def find(x):
    while par[x] != x:
        par[x] = par[par[x]]; x = par[x]
    return x
for a, b in zip(good.a.to_numpy(), good.b.to_numpy()):
    ra, rb = find(a), find(b)
    if ra != rb:
        par[max(ra, rb)] = min(ra, rb)
root = np.array([find(i) for i in range(len(tr))])
_, gid = np.unique(root, return_inverse=True)
tr["group_id"] = gid

# sanity: no group spans two tracks
assert tr.groupby("group_id").track.nunique().max() == 1

# per-group coverage: union of fraction intervals (handle wrap across start/finish)
def interval_union_len(fs, fe):
    segs = []
    for s, e in zip(fs, fe):
        if e >= s:
            segs.append((s, e))
        else:  # wraps through the start/finish line
            segs += [(s, 1.0), (0.0, e)]
    segs.sort(); tot_len = 0; cs, ce = segs[0]
    for s, e in segs[1:]:
        if s <= ce:
            ce = max(ce, e)
        else:
            tot_len += ce - cs; cs, ce = s, e
    return tot_len + ce - cs

rows = []
for g, d in tr.groupby("group_id"):
    rows.append(dict(group_id=g, track=d.track.iloc[0], n_clips=len(d),
                     cover_frac=interval_union_len(d.fraction_start.to_numpy(), d.fraction_end.to_numpy()),
                     sum_dur=d.duration_s.sum(), wraps=(d.fraction_end < d.fraction_start).any()))
gs = pd.DataFrame(rows)
# recording time span: unique frames observed in group (by fraction union approx) -> use cover * lap
gs.to_csv(OUT / "group_summary.csv", index=False)
tr[["clip_id", "group_id", "track", "fraction_start", "fraction_end", "duration_s"]].to_csv(
    OUT / "train_groups.csv", index=False)

print("\n=== GROUPS ===")
print("n groups:", len(gs), "| singletons:", (gs.n_clips == 1).sum())
print("clips per group quantiles:", gs.n_clips.quantile([.1, .25, .5, .75, .9, .99, 1]).to_dict())
print("lap coverage per group (fraction of lap) quantiles:",
      gs.cover_frac.quantile([.1, .25, .5, .75, .9, 1]).round(3).to_dict())
print("groups covering > 1 lap-fraction 0.95:", (gs.cover_frac > .95).sum(),
      "| groups wrapping through S/F:", gs.wraps.sum())
pt = gs.groupby("track").agg(groups=("group_id", "size"), clips=("n_clips", "sum"),
                              med_clips=("n_clips", "median"), max_clips=("n_clips", "max"),
                              med_cover=("cover_frac", "median"), max_cover=("cover_frac", "max"),
                              tot_cover=("cover_frac", "sum"))
print(pt.round(3).to_string())
big = gs.sort_values("n_clips", ascending=False)
print("largest group share of all clips: %.3f; top-10 groups share %.3f" %
      (big.n_clips.iloc[0] / len(tr), big.n_clips.head(10).sum() / len(tr)))
