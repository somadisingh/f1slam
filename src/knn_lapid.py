"""Lap identity for the cached A1 kNN neighbours. CPU only.

src/a1_knn.py saves each neighbour's track, fraction and similarity, not which frame it was. The fraction is the
database frame's own float32 frame_frac, so (track, fraction) finds the frame again by exact match; the frame gives the
clip and the clip gives the lap (splits/folds.csv lap_id). Several frames can share a value (overlapping clips of one
lap sampled at the same instant): if all of them belong to one lap that lap is used, otherwise the neighbour is marked
-2 (ambiguous) and the HMM never merges it. -1 = no neighbour or no match.
Also nbr_frame: the database frame row (into a1_frames) of each neighbour whose lap is known (one of the frames when
several of that lap share the value), -1 otherwise (used by a re-ranking experiment, not by the submission).

Lap code = track index * 100000 + lap_id (unique across tracks).
Also prints, on OOF query frames, how much of the top-K is repeated votes from one lap (the thing LAPDEDUP removes).

usage: python -I src/knn_lapid.py <emb_dir> <folds.csv> <out.npz> [desc=emb] [data_dir]
Output feeds the lap vote in src/a1_hmm.py and src/chain_a1.py (env A1_LAPFILE, LAPDEDUP=1, LAPBIN=25).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a1_hmm import load_maps  # noqa: E402
from submission import TRACKS  # noqa: E402

E, FOLDS, OUTF = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
DESC = sys.argv[4] if len(sys.argv) > 4 else "emb"
DATA = Path(sys.argv[5]) if len(sys.argv) > 5 else None
z = np.load(E / "a1_frames.npz")
kn = np.load(E / f"a1_knn_{DESC}.npz")
ids, split, off = z["clip_ids"], z["split"], z["offsets"]
ftrack, ffrac = z["frame_track"], z["frame_frac"].astype(np.float32)
nt, nf, ns = kn["nbr_track"], kn["nbr_frac"], kn["nbr_sim"]
cfold = kn["clip_fold"]
fo = pd.read_csv(FOLDS).set_index("clip_id")
tid = {t: i for i, t in enumerate(TRACKS)}
lap = fo.lap_id.reindex(ids)
trk = fo.track.reindex(ids)
code = np.where(lap.notna(), trk.map(tid).fillna(0).to_numpy() * 100000 + lap.fillna(0).to_numpy(), -1).astype(np.int64)
fcode = np.repeat(code, np.diff(off))
ffold = np.repeat(cfold, np.diff(off))
print(f"frames {len(ftrack)}, K {nt.shape[1]}; train clips with a lap {int((code >= 0).sum())}", flush=True)

nl = np.full(nt.shape, -1, np.int32)
nfrm = np.full(nt.shape, -1, np.int32)
stats = dict(found=0, amb=0, miss=0)
for k in np.unique(ftrack[ftrack >= 0]):
    db = np.where((ftrack == k) & (split[np.repeat(np.arange(len(ids)), np.diff(off))] == 0))[0]
    u, first, inv = np.unique(ffrac[db], return_index=True, return_inverse=True)
    lo = np.full(len(u), np.iinfo(np.int64).max)
    hi = np.full(len(u), -1, np.int64)
    np.minimum.at(lo, inv, fcode[db])
    np.maximum.at(hi, inv, fcode[db])
    ulap = np.where(lo == hi, lo, -2)
    ii, jj = np.nonzero(nt == k)
    v = nf[ii, jj]
    p = np.minimum(np.searchsorted(u, v), len(u) - 1)
    hit = u[p] == v
    got = np.where(hit, ulap[p], -1)
    nl[ii, jj] = got
    nfrm[ii, jj] = np.where(got >= 0, db[first[p]], -1)
    stats["found"] += int((got >= 0).sum())
    stats["amb"] += int((got == -2).sum())
    stats["miss"] += int((~hit).sum())
tot = sum(stats.values())
print(f"neighbour lookup: found {stats['found'] / tot:.4%}, ambiguous {stats['amb'] / tot:.4%}, "
      f"no match {stats['miss'] / tot:.4%} of {tot}", flush=True)
np.savez(OUTF, nbr_lap=nl, nbr_frame=nfrm)
print(f"saved {OUTF}", flush=True)

# repeated votes on OOF query frames (sample), softmax weights as in a1_hmm (BETA 50)
rng = np.random.default_rng(0)
q = np.where((ffold >= 0) & (ffold <= 4))[0]
q = np.sort(rng.choice(q, min(200000, len(q)), replace=False))
T, F, S, Lp = nt[q].astype(int), nf[q], ns[q].astype(np.float64), nl[q]
w = np.exp(50 * (S - S.max(1, keepdims=True)))
w[T < 0] = 0
w /= w.sum(1, keepdims=True)
top = T[:, 0]
same = T == top[:, None]
n_same = same.sum(1)
lap_same = np.array([len(set(Lp[i, same[i]][Lp[i, same[i]] >= 0])) for i in range(len(q))])
w_top_lap = np.array([w[i, (Lp[i] == Lp[i, 0]) & (Lp[i] >= 0)].sum() for i in range(len(q))])
w_top_trk = (w * same).sum(1)
slots_top_lap = ((Lp == Lp[:, :1]) & (Lp >= 0)).sum(1)
print("\n== repeated votes, OOF query frames (sample) ==")
print(f"  neighbours on the top-1 track: median {np.median(n_same):.0f}; distinct laps among them: median "
      f"{np.median(lap_same):.0f}, p10 {np.percentile(lap_same, 10):.0f}")
print(f"  top-K slots from the top-1 neighbour's own lap: median {np.median(slots_top_lap):.0f}, "
      f"p90 {np.percentile(slots_top_lap, 90):.0f}")
print(f"  softmax weight on the top-1 neighbour's lap / weight on its track: median "
      f"{np.median(w_top_lap / np.maximum(w_top_trk, 1e-12)):.3f}, p90 "
      f"{np.percentile(w_top_lap / np.maximum(w_top_trk, 1e-12), 90):.3f}")
if DATA is not None:
    maps = load_maps(DATA)
    Lk = np.array([maps[t][2] for t in TRACKS])
    for lb in (10.0, 25.0, 100.0):
        b = np.floor(F * Lk[np.maximum(T, 0)] / lb).astype(np.int64)
        key = np.where(Lp >= 0, (Lp.astype(np.int64) << 20) + b, -1 - np.arange(Lp.size).reshape(Lp.shape))
        valid = T >= 0
        ngrp = np.array([len(np.unique(key[i, valid[i]])) for i in range(len(q))])
        nval = valid.sum(1)
        print(f"  LAPBIN {lb:5.0f} m: neighbours removed by the merge: median {np.median(nval - ngrp):.0f}, "
              f"mean {np.mean(nval - ngrp):.1f} of {np.mean(nval):.1f}")
