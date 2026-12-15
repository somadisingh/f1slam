"""Lap identity for the cached A1 kNN neighbours. CPU only.

src/a1_knn.py saves each neighbour's track, fraction and similarity, not which frame it was. The fraction is the
database frame's own float32 frame_frac, so (track, fraction) finds the frame again by exact match; the frame gives the
clip and the clip gives the lap (splits/folds.csv lap_id). Several frames can share a value (overlapping clips of one
lap sampled at the same instant): if all of them belong to one lap that lap is used, otherwise the neighbour is marked
-2 (ambiguous) and the HMM never merges it. -1 = no neighbour or no match.

Lap code = track index * 100000 + lap_id (unique across tracks).

usage: python -I src/knn_lapid.py <emb_dir> <folds.csv> <out.npz> [desc=emb]
Output (nbr_lap) feeds the lap vote in src/a1_hmm.py and src/chain_a1.py (env A1_LAPFILE, LAPDEDUP=1, LAPBIN=25).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from submission import TRACKS  # noqa: E402

E, FOLDS, OUTF = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
DESC = sys.argv[4] if len(sys.argv) > 4 else "emb"
z = np.load(E / "a1_frames.npz")
kn = np.load(E / f"a1_knn_{DESC}.npz")
ids, split, off = z["clip_ids"], z["split"], z["offsets"]
ftrack, ffrac = z["frame_track"], z["frame_frac"].astype(np.float32)
nt, nf = kn["nbr_track"], kn["nbr_frac"]
fo = pd.read_csv(FOLDS).set_index("clip_id")
tid = {t: i for i, t in enumerate(TRACKS)}
lap = fo.lap_id.reindex(ids)
trk = fo.track.reindex(ids)
code = np.where(lap.notna(), trk.map(tid).fillna(0).to_numpy() * 100000 + lap.fillna(0).to_numpy(), -1).astype(np.int64)
fcode = np.repeat(code, np.diff(off))
print(f"frames {len(ftrack)}, K {nt.shape[1]}; train clips with a lap {int((code >= 0).sum())}", flush=True)

nl = np.full(nt.shape, -1, np.int32)
stats = dict(found=0, amb=0, miss=0)
for k in np.unique(ftrack[ftrack >= 0]):
    db = np.where((ftrack == k) & (split[np.repeat(np.arange(len(ids)), np.diff(off))] == 0))[0]
    u, inv = np.unique(ffrac[db], return_inverse=True)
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
    stats["found"] += int((got >= 0).sum())
    stats["amb"] += int((got == -2).sum())
    stats["miss"] += int((~hit).sum())
tot = sum(stats.values())
print(f"neighbour lookup: found {stats['found'] / tot:.4%}, ambiguous {stats['amb'] / tot:.4%}, "
      f"no match {stats['miss'] / tot:.4%} of {tot}", flush=True)
np.savez(OUTF, nbr_lap=nl)
print(f"saved {OUTF}", flush=True)
