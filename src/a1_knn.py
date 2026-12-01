"""A1 step 3: exact kNN retrieval on the GPU, lap-grouped so no query sees its own lap.

Every sampled frame is a query exactly once, against a database chosen by the query clip's split:
  fold f in 0..4  -> train frames of the other 4 folds (holdout excluded)  [OOF]
  fold -1 (holdout) -> train frames of folds 0..4                          [frozen holdout]
  test            -> all train frames                                       [submission]
Output <emb_dir>/a1_knn_<desc>.npz: nbr_track (int16 N x K), nbr_frac (float32), nbr_sim (float16), fold (per clip).
Usage: env/bin/python -u -I src/a1_knn.py <emb_dir> <folds.csv> [desc=emb|cls] [K=64]
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

DEV = "cuda" if torch.cuda.is_available() else "cpu"  # CPU fallback (float32) for smoke tests

E, FOLDS = Path(sys.argv[1]), sys.argv[2]
DESC = sys.argv[3] if len(sys.argv) > 3 else "emb"
K = int(sys.argv[4]) if len(sys.argv) > 4 else 64
t0 = time.time()
z = np.load(E / "a1_frames.npz")
ids, split, off = z["clip_ids"], z["split"], z["offsets"]
X = z[DESC]
ftrack, ffrac = z["frame_track"], z["frame_frac"]
folds = pd.read_csv(FOLDS).set_index("clip_id").fold
cfold = np.where(split == 1, 99, folds.reindex(ids).fillna(-99).astype(int).to_numpy())  # 99 = test
assert (cfold != -99).all(), "train clip missing from folds.csv"
lens = np.diff(off)
ffold = np.repeat(cfold, lens)
print(f"frames {len(X)}, dim {X.shape[1]}, K {K}; clips per fold {pd.Series(cfold).value_counts().to_dict()}",
      flush=True)

nbr_track = np.full((len(X), K), -1, np.int16)
nbr_frac = np.full((len(X), K), np.nan, np.float32)
nbr_sim = np.zeros((len(X), K), np.float16)
Xg = torch.from_numpy(X).to(DEV)
if DEV == "cpu":
    Xg = Xg.float()
for f in (0, 1, 2, 3, 4, -1, 99):
    q = np.where(ffold == f)[0]
    if f == 99:
        db = np.where(ffold != 99)[0]
    elif f == -1:
        db = np.where((ffold >= 0) & (ffold <= 4))[0]
    else:
        db = np.where((ffold >= 0) & (ffold <= 4) & (ffold != f))[0]
    if not len(q):
        continue
    DB = Xg[torch.from_numpy(db).to(DEV)]
    CH = 4096 if DEV == "cuda" else 1024  # GPU: 4096 x ~670k fp16 = 5.5 GB; CPU: fp32, keep RAM < 3 GB
    for b in range(0, len(q), CH):
        qq = q[b:b + CH]
        s, j = (Xg[torch.from_numpy(qq).to(DEV)] @ DB.T).topk(K, dim=1)
        j = db[j.cpu().numpy()]
        nbr_track[qq], nbr_frac[qq], nbr_sim[qq] = ftrack[j], ffrac[j], s.cpu().numpy().astype(np.float16)
    print(f"  fold {f}: {len(q)} queries vs {len(db)} db frames, {time.time() - t0:.0f}s", flush=True)
    del DB
np.savez(E / f"a1_knn_{DESC}.npz", nbr_track=nbr_track, nbr_frac=nbr_frac, nbr_sim=nbr_sim, clip_fold=cfold)
# quick frame-level diagnostics on OOF frames: top-1 track accuracy and top-1 position error (fraction) if same track
oof = (ffold >= 0) & (ffold <= 4)
acc = (nbr_track[oof, 0] == ftrack[oof]).mean()
ok = oof & (nbr_track[:, 0] == ftrack)
dfrac = np.abs(nbr_frac[ok, 0] - ffrac[ok])
print(f"OOF frame top-1 track acc {acc:.4f}; top-1 |dfrac| median {np.median(dfrac):.5f} "
      f"p90 {np.quantile(dfrac, .9):.5f}; {time.time() - t0:.0f}s", flush=True)
