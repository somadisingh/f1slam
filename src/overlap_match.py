"""X1 overlap probe: which clips share footage (same source frames) with other clips?

1. Load frame_index shards (dhash + 16x8 scenery thumbs for every frame of every clip).
2. Candidates: for the first and last frame of every clip, k nearest frames by Hamming distance (FAISS binary).
   If clip A shares footage with clip B, A's first or last frame lies inside B, or B lies inside A (then B's
   first frame is found when B is the query).
3. Verify each (A, B, offset): align all overlapping frames, compute mean |thumb diff| (mad) and the
   correlation of the frame-to-frame change signal (dcorr). Same footage -> mad ~ compression noise and
   dcorr ~ 1; a different lap at the same place drifts out of alignment (speed differs) -> large mad.
4. Calibrate on train-train candidates with known answers: positive = same overlap group (stream E links,
   built from identical telemetry samples), negative = different laps (splits/folds.csv lap_id).
5. Report: share of test clips with a verified train partner, test-test pairs, per-track breakdown.
Usage: env/bin/python -u -I src/overlap_match.py <index_dir> <train_groups.csv> <folds.csv> <out_dir>
"""
import sys
from collections import defaultdict
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

IDX, GROUPS, FOLDS, OUT = map(Path, sys.argv[1:5])
OUT.mkdir(parents=True, exist_ok=True)
K, HMAX, MIN_OVL = 256, 10, 25

sh = [np.load(p) for p in sorted(IDX.glob("shard_*.npz"))]
clip_ids = np.concatenate([s["clip_ids"] for s in sh])
split = np.concatenate([s["split"] for s in sh])
lens = np.concatenate([np.diff(s["offsets"]) for s in sh])
dh = np.concatenate([s["dhash"] for s in sh])
th = np.concatenate([s["thumb"] for s in sh])  # uint8; cast per slice (float32 would be ~5.7 GB)
off = np.concatenate([[0], np.cumsum(lens)])
fclip = np.repeat(np.arange(len(clip_ids)), lens)
print(f"clips {len(clip_ids)} (test {split.sum()}), frames {len(dh)}", flush=True)

index = faiss.IndexBinaryFlat(64)
index.add(dh.view(np.uint8).reshape(-1, 8))
q_clip = np.repeat(np.arange(len(clip_ids)), 2)
q_frame = np.stack([np.zeros(len(lens), int), np.maximum(lens - 1, 0)], 1).ravel()
q_glob = off[q_clip] + q_frame
D, I = index.search(dh[q_glob].view(np.uint8).reshape(-1, 8), K)
print("search done", flush=True)

cands = set()
for qi in range(len(q_glob)):
    a, fa = q_clip[qi], q_frame[qi]
    for d, j in zip(D[qi], I[qi]):
        if j < 0 or d > HMAX:
            continue
        b = fclip[j]
        if b == a:
            continue
        o = (j - off[b]) - fa  # frame t in A <-> frame t+o in B
        cands.add((min(a, b), max(a, b), int(o if a < b else -o)))
print("candidates", len(cands), flush=True)


def verify(a, b, o):
    t0, t1 = max(0, -o), min(lens[a], lens[b] - o)
    n = t1 - t0
    if n < MIN_OVL:
        return n, np.nan, np.nan
    A = th[off[a] + t0: off[a] + t1].astype(np.float32)
    B = th[off[b] + t0 + o: off[b] + t1 + o].astype(np.float32)
    mad = np.abs(A - B).mean()
    da, db = np.abs(np.diff(A, axis=0)).mean((1, 2)), np.abs(np.diff(B, axis=0)).mean((1, 2))
    dc = np.corrcoef(da, db)[0, 1] if da.std() > 0 and db.std() > 0 else np.nan
    return n, mad, dc


def quick(a, b, o, m=5, thr=12.0):
    """cheap pre-check on m evenly spaced aligned frames; same footage has mad ~ compression noise"""
    t0, t1 = max(0, -o), min(lens[a], lens[b] - o)
    if t1 - t0 < MIN_OVL:
        return False
    t = np.linspace(t0, t1 - 1, m).astype(int)
    return np.abs(th[off[a] + t].astype(np.float32) - th[off[b] + t + o].astype(np.float32)).mean() < thr


rows = []
for i, (a, b, o) in enumerate(cands):
    if i % 500000 == 0:
        print(f"  verify {i}/{len(cands)}  kept {len(rows)}", flush=True)
    if not quick(a, b, o):
        continue
    n, mad, dc = verify(a, b, o)
    rows.append((a, b, o, n, mad, dc))
r = pd.DataFrame(rows, columns=["a", "b", "offset", "n_overlap", "mad", "dcorr"]).dropna(subset=["mad"])
r = r.sort_values("mad").drop_duplicates(["a", "b"])
r["clip_a"], r["clip_b"] = clip_ids[r.a], clip_ids[r.b]
r["split_a"], r["split_b"] = split[r.a], split[r.b]

# calibration on train-train pairs
g = pd.read_csv(GROUPS).set_index("clip_id")
f = pd.read_csv(FOLDS).set_index("clip_id")
tt = r[(r.split_a == 0) & (r.split_b == 0)].copy()
tt["same_group"] = g.group_id.reindex(tt.clip_a).values == g.group_id.reindex(tt.clip_b).values
tt["same_lap"] = f.lap_id.reindex(tt.clip_a).values == f.lap_id.reindex(tt.clip_b).values
pos, neg = tt[tt.same_group], tt[~tt.same_lap]
print(f"train-train verified candidates: {len(tt)}; positives (same overlap group) {len(pos)} of 4277 known links; "
      f"negatives (different lap) {len(neg)}")
for name, s in (("pos", pos), ("neg", neg)):
    if len(s):
        print(f"  {name}: mad q01/q50/q99 {np.nanquantile(s.mad, [.01, .5, .99]).round(2)}  "
              f"dcorr q01/q50 {np.nanquantile(s.dcorr, [.01, .5]).round(3)}")
thr = float(np.nanquantile(pos.mad, 0.99)) if len(pos) else 3.0
fp = (neg.mad <= thr).mean() if len(neg) else np.nan
print(f"threshold mad <= {thr:.2f}: recall on positives 0.99, false-positive rate on different-lap pairs {fp:.4f}")

r["same_footage"] = r.mad <= thr
r.to_csv(OUT / "overlap_pairs.csv", index=False)
tv = r[r.same_footage & (r.split_a != r.split_b)]
test_clips = set(np.where(split == 1)[0])
with_train = set(tv.a).union(tv.b) & test_clips
ttest = r[r.same_footage & (r.split_a == 1) & (r.split_b == 1)]
print(f"X1: test clips sharing footage with >=1 train clip: {len(with_train)} / {len(test_clips)} "
      f"({len(with_train) / len(test_clips):.3%})")
print(f"test-test same-footage pairs: {len(ttest)}; test clips involved: {len(set(ttest.a) | set(ttest.b))}")
# which train tracks the matched train partners come from
tr = pd.read_csv(FOLDS).set_index("clip_id")
partner = np.where(tv.split_a == 0, tv.clip_a, tv.clip_b)
if len(partner):
    print("matched train partners by track:", tr.track.reindex(partner).value_counts().to_dict())
