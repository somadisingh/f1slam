"""Re-score X1 from work/overlap/overlap_pairs.csv with a threshold set on NEGATIVES (different-lap train pairs),
not on the 99th percentile of noisy positives (some same-group pairs are linked only transitively and never share
frames, which pushed the first run's threshold to mad 22.6 and a 27% false-positive rate).
Usage: env/bin/python -u -I src/overlap_recalib.py <overlap_pairs.csv> <train_groups.csv> <folds.csv>
"""
import sys

import numpy as np
import pandas as pd

PAIRS, GROUPS, FOLDS = sys.argv[1:4]
r = pd.read_csv(PAIRS, usecols=["clip_a", "clip_b", "split_a", "split_b", "n_overlap", "mad", "dcorr"])
g = pd.read_csv(GROUPS).set_index("clip_id").group_id
f = pd.read_csv(FOLDS).set_index("clip_id")
tt = r[(r.split_a == 0) & (r.split_b == 0)]
same_group = g.reindex(tt.clip_a).values == g.reindex(tt.clip_b).values
same_lap = f.lap_id.reindex(tt.clip_a).values == f.lap_id.reindex(tt.clip_b).values
pos, neg = tt[same_group], tt[~same_lap]
print(f"pairs {len(r)}; train-train {len(tt)}; pos {len(pos)}; neg {len(neg)}")
print("mad histogram (pos / neg counts):")
edges = [0, .5, 1, 2, 3, 4, 5, 6, 8, 10, 15, 25, 1e9]
hp, _ = np.histogram(pos.mad, edges)
hn, _ = np.histogram(neg.mad, edges)
for lo, hi, a, b in zip(edges[:-1], edges[1:], hp, hn):
    print(f"  [{lo:>4}, {hi:>4})  pos {a:>6}  neg {b:>8}")
print("neg mad quantiles 1e-5/1e-4/1e-3/1e-2:", np.quantile(neg.mad, [1e-5, 1e-4, 1e-3, 1e-2]).round(2))
for thr in (1.0, 2.0, 3.0, 4.0, 5.0):
    for dmin in (None, 0.9):
        sel = lambda s: (s.mad <= thr) & ((s.dcorr >= dmin) if dmin else True)
        rec, fpr = sel(pos).mean(), sel(neg).mean()
        same = r[sel(r)]
        test = r.split_a.eq(1) | r.split_b.eq(1)
        tv = same[same.split_a != same.split_b]
        test_ids = set(tv.clip_a[tv.split_a == 1]) | set(tv.clip_b[tv.split_b == 1])
        ttest = same[(same.split_a == 1) & (same.split_b == 1)]
        tti = set(ttest.clip_a) | set(ttest.clip_b)
        print(f"thr mad<={thr} dcorr>={dmin}: pos recall {rec:.4f}  neg FPR {fpr:.2e} ({int(sel(neg).sum())} pairs) | "
              f"test clips w/ train partner {len(test_ids)} ({len(test_ids) / 10440:.2%}); "
              f"test-test pairs {len(ttest)}, test clips involved {len(tti)} ({len(tti) / 10440:.2%})")
# chosen operating point: mad <= 3 and dcorr >= 0.9; partner tracks and overlap lengths
thr, dmin = 3.0, 0.9
same = r[(r.mad <= thr) & (r.dcorr >= dmin)]
tv = same[same.split_a != same.split_b]
if len(tv):
    tr_clip = np.where(tv.split_a == 0, tv.clip_a, tv.clip_b)
    print("train-test pairs by track:", f.track.reindex(tr_clip).value_counts().to_dict())
    print("train-test overlap frames q10/50/90:", np.quantile(tv.n_overlap, [.1, .5, .9]))
ttest = same[(same.split_a == 1) & (same.split_b == 1)]
if len(ttest):
    print("test-test overlap frames q10/50/90:", np.quantile(ttest.n_overlap, [.1, .5, .9]))
