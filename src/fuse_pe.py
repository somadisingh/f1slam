"""Fused A1 descriptor: MegaLoc (PCA-512, from src/a1_pca.py) + PE-core pool (src/pe_embed.py), for every frame.

Each part L2-normalised, concatenated, re-normalised (cosine = mean of the two cosines), fp16, 1536-d; the best
variant of the backbone pilot (src/pilot_eval.py, "ml+pe"). Writes <out_dir>/a1_frames.npz with the same keys as
the MegaLoc one, so src/a1_knn.py / a1_hmm.py / chain_a1.py run on it unchanged (desc = emb).
Usage: env/bin/python -u -I src/fuse_pe.py <a1_emb_dir> <pe_dir> <out_dir>
"""
import sys
from pathlib import Path

import numpy as np

A1, PE, OUT = map(Path, sys.argv[1:4])
OUT.mkdir(parents=True, exist_ok=True)
z = np.load(A1 / "a1_frames.npz")
ids, off, fidx = z["clip_ids"], z["offsets"], z["frame_idx"]
pos = {c: i for i, c in enumerate(ids)}
parts = sorted(PE.glob("pe_part*.npz"))
print(f"{len(ids)} clips, {len(fidx)} frames, {len(parts)} PE parts", flush=True)

pe = np.zeros((len(fidx), 1024), np.float16)
seen = np.zeros(len(ids), bool)
for p in parts:
    q = np.load(p)
    qo = q["offsets"]
    for j, c in enumerate(q["clip_ids"]):
        i = pos[c]
        a, b = off[i], off[i + 1]
        assert np.array_equal(q["frame_idx"][qo[j]:qo[j + 1]], fidx[a:b]), f"frame mismatch {c}"
        pe[a:b] = q["pe_pool"][qo[j]:qo[j + 1]]
        seen[i] = True
assert seen.all(), f"{(~seen).sum()} clips without PE-core frames"

ml = z["emb"]
X = np.zeros((len(fidx), ml.shape[1] + 1024), np.float16)
for s in range(0, len(fidx), 200_000):
    a = ml[s:s + 200_000].astype(np.float32)
    b = pe[s:s + 200_000].astype(np.float32)
    a /= np.linalg.norm(a, axis=1, keepdims=True).clip(1e-6)
    b /= np.linalg.norm(b, axis=1, keepdims=True).clip(1e-6)
    x = np.concatenate([a, b], 1)
    X[s:s + len(x)] = x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-6)
np.savez(OUT / "a1_frames.npz", emb=X, **{k: z[k] for k in z.files if k != "emb"})
print(f"wrote {OUT / 'a1_frames.npz'}: {X.shape}", flush=True)
