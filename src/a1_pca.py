"""A1 step 2: merge embedding parts, PCA-reduce MegaLoc descriptors, attach labels to train frames.

PCA (no whitening) is fit on ~200k random TRAIN frames on the GPU; every frame is projected to D dims and
re-L2-normalised. Two passes over the parts so the 8448-d descriptors (~19 GB) are never all in memory.
The DINOv2 CLS token is kept (L2-normalised, 768-d) as a second descriptor.
Labels per sampled train frame: track id and the telemetry track_fraction at sample = frame index
(clipped to the last sample).
Output <emb_dir>/a1_frames.npz: clip_ids, split, n_frames, offsets, frame_idx, emb (fp16 N x D), cls (fp16 N x 768),
  pca_mean, pca_comp, frame_track (int16, -1 for test), frame_frac (float32, nan for test).
Usage: env/bin/python -u -I src/a1_pca.py <emb_dir> <data_dir> [D=512]
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

DEV = "cuda" if torch.cuda.is_available() else "cpu"  # CPU fallback (float32) for smoke tests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from submission import TRACKS  # noqa: E402

E, DATA = Path(sys.argv[1]), Path(sys.argv[2])
D = int(sys.argv[3]) if len(sys.argv) > 3 else 512
FRAC_FIT = 0.3  # share of train frames per part used for the PCA fit (~200k of ~670k)
t0 = time.time()
parts = sorted(E.glob("shard*_part*.npz"))
print(f"{len(parts)} parts", flush=True)
rng = np.random.default_rng(0)
ids, split, nfr, lens, fidx, cls, sample = [], [], [], [], [], [], []
for p in parts:  # pass 1: metadata, CLS, PCA sample
    z = np.load(p)
    ids.append(z["clip_ids"]); split.append(z["split"]); nfr.append(z["n_frames"])
    ln = np.diff(z["offsets"]); lens.append(ln); fidx.append(z["frame_idx"]); cls.append(z["cls"])
    tr_rows = np.where(np.repeat(z["split"], ln) == 0)[0]
    pick = np.sort(rng.choice(tr_rows, int(len(tr_rows) * FRAC_FIT), replace=False)) if len(tr_rows) else []
    sample.append(z["desc"][pick])
ids, split, nfr, lens, fidx, cls = map(np.concatenate, (ids, split, nfr, lens, fidx, cls))
off = np.concatenate([[0], np.cumsum(lens)])
assert len(set(ids)) == len(ids), "duplicate clips across parts"
print(f"clips {len(ids)} (test {int(split.sum())}), sampled frames {len(fidx)}, {time.time() - t0:.0f}s", flush=True)

X = torch.from_numpy(np.concatenate(sample).astype(np.float32)).to(DEV)
del sample
mu = X.mean(0, keepdim=True)
C = (X - mu).T @ (X - mu) / len(X)
evals, evecs = torch.linalg.eigh(C.double())
comp = evecs[:, -D:].flip(1).float()  # (8448, D), descending variance
ev = evals.flip(0)
print(f"PCA fit on {len(X)} train frames, {X.shape[1]}->{D}: variance kept {float(ev[:D].sum() / ev.sum()):.3f}",
      flush=True)
del X, C

emb = np.empty((len(fidx), D), np.float16)
r = 0
for p in parts:  # pass 2: project
    d = np.load(p)["desc"]
    for b in range(0, len(d), 65536):
        y = (torch.from_numpy(d[b:b + 65536].astype(np.float32)).to(DEV) - mu) @ comp
        emb[r + b:r + b + len(y)] = torch.nn.functional.normalize(y, dim=-1).half().cpu().numpy()
    r += len(d)
assert r == len(emb)
clsn = torch.nn.functional.normalize(torch.from_numpy(cls.astype(np.float32)), dim=-1).half().numpy()

# labels for train frames
tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "track_fraction"])
tel_g = {c: g.track_fraction.to_numpy() for c, g in tel.groupby("clip_id", sort=False)}
tid = {t: i for i, t in enumerate(TRACKS)}
frame_track = np.full(len(fidx), -1, np.int16)
frame_frac = np.full(len(fidx), np.nan, np.float32)
for i, c in enumerate(ids):
    if split[i]:
        continue
    f = tel_g[c]
    sl = slice(off[i], off[i + 1])
    frame_track[sl] = tid[tr.at[c, "track"]]
    frame_frac[sl] = f[np.minimum(fidx[sl], len(f) - 1)]
np.savez(E / "a1_frames.npz", clip_ids=ids, split=split, n_frames=nfr, offsets=off, frame_idx=fidx, emb=emb, cls=clsn,
         pca_mean=mu.cpu().numpy(), pca_comp=comp.cpu().numpy(), frame_track=frame_track, frame_frac=frame_frac)
print(f"saved {E / 'a1_frames.npz'} in {time.time() - t0:.0f}s", flush=True)
