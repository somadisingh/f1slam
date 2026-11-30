"""Build the shared CV split: lap groups (from train.csv row order) merged with overlap groups (stream E),
then a frozen 15 % group holdout + 5 stratified group folds on the rest.

train.csv is sorted by track, then lap, then position (fraction_start increases between consecutive rows
78-91 % of the time; consecutive rows share an overlap group 27 % vs 0.04 % shuffled). A new lap starts when
the track changes or fraction_start drops by more than DROP.
Output: splits/folds.csv  (clip_id, track, lap_id, group_id, fold) fold in {0..4}, or -1 = frozen holdout.
Run: .venv/bin/python -I analysis/make_folds.py data/meta output/research/E_scripts/train_groups.csv splits
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

META, OVER, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
DROP = 0.05
tr = pd.read_csv(META / "train.csv")
ov = pd.read_csv(OVER)[["clip_id", "group_id"]].rename(columns={"group_id": "overlap_id"})
tr = tr.merge(ov, on="clip_id", how="left")

new = (tr.track != tr.track.shift()) | (tr.fraction_start < tr.fraction_start.shift() - DROP)
tr["lap_id"] = new.cumsum() - 1

# union-find over laps linked by a shared overlap group
parent = {}


def find(x):
    while parent.setdefault(x, x) != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


for _, s in tr.groupby("overlap_id").lap_id:
    laps = s.unique()
    for a in laps[1:]:
        parent[find(a)] = find(laps[0])
tr["group_id"] = tr.lap_id.map(find)
tr["group_id"] = tr.group_id.astype("category").cat.codes

sizes = tr.groupby("group_id").size()
lapsz = tr.groupby("lap_id").size()
print(f"laps: {tr.lap_id.nunique()}  clips/lap median {lapsz.median():.0f} max {lapsz.max()}  "
      f"groups after overlap merge: {tr.group_id.nunique()} (max size {sizes.max()})")
cov = tr.groupby("lap_id").apply(lambda d: (d.fraction_end.max() - d.fraction_start.min()), include_groups=False)
print("lap span covered by its clips (fraction): median", round(cov.median(), 3))

# frozen 15 % holdout by group, stratified by track
sgk = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=2026)
_, hold = next(sgk.split(tr, tr.track, tr.group_id))
tr["fold"] = 0
tr.loc[tr.index[hold], "fold"] = -1
rest = tr[tr.fold != -1]
sgk5 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=2026)
for k, (_, va) in enumerate(sgk5.split(rest, rest.track, rest.group_id)):
    tr.loc[rest.index[va], "fold"] = k
tr[["clip_id", "track", "lap_id", "group_id", "fold"]].to_csv(OUT / "folds.csv", index=False)
print(tr.fold.value_counts().sort_index().to_dict())
print("groups split across folds:", (tr.groupby("group_id").fold.nunique() > 1).sum())
print("per-track holdout share (min/max):", tr.assign(h=tr.fold == -1).groupby("track").h.mean().agg(["min", "max"]).round(3).to_dict())
