"""Backbone pilot, evaluation: the A1 pipeline (src/a1_knn.py + src/a1_hmm.py, REFINE=2) on the pilot tracks only,
once per descriptor, so the scores are directly comparable (same clips, frames, folds, database = pilot tracks).

Variants: MegaLoc (PCA-512, from A1), DINOv3 CLS / patch-mean, PE-core pool / patch-mean, and fusions (each part
L2-normalised, concatenated, re-normalised -> cosine = mean of the parts' cosines).
Usage: env/bin/python -u -I src/pilot_eval.py <a1_emb_dir> <pilot_dir> <data_dir> <folds.csv> [variant ...]
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

A1, PD, DATA, FOLDS = map(Path, sys.argv[1:5])
VARIANTS = {
    "megaloc": ["emb"], "dino_cls": ["dino_cls"], "dino_mean": ["dino_mean"], "pe_pool": ["pe_pool"],
    "pe_mean": ["pe_mean"], "dino_cat": ["dino_cls", "dino_mean"], "ml+dino": ["emb", "dino_cls"],
    "ml+pe": ["emb", "pe_pool"], "ml+dino+pe": ["emb", "dino_cls", "pe_pool"],
}
want = sys.argv[5:] or list(VARIANTS)

parts = [np.load(p) for d in sorted(PD.glob("emb_*")) for p in sorted(d.glob("pilot_part*.npz"))]
P = {}
for z in parts:
    off = z["offsets"]
    arrs = {k: z[k] for k in ("frame_idx", "dino_cls", "dino_mean", "pe_pool", "pe_mean")}
    for i, c in enumerate(z["clip_ids"]):
        P[c] = {k: v[off[i]:off[i + 1]] for k, v in arrs.items()}
zz = np.load(A1 / "a1_frames.npz")
ids, off = zz["clip_ids"], zz["offsets"]
keep = [i for i, c in enumerate(ids) if c in P]
rows = np.concatenate([np.arange(off[i], off[i + 1]) for i in keep])
fidx = zz["frame_idx"][rows]
assert np.array_equal(fidx, np.concatenate([P[ids[i]]["frame_idx"] for i in keep])), "frame mismatch"
lens = np.array([off[i + 1] - off[i] for i in keep])
base = dict(clip_ids=ids[keep], split=zz["split"][keep], n_frames=zz["n_frames"][keep],
            offsets=np.r_[0, np.cumsum(lens)], frame_idx=fidx, frame_track=zz["frame_track"][rows],
            frame_frac=zz["frame_frac"][rows])
feat = {"emb": zz["emb"][rows].astype(np.float32)}
for k in ("dino_cls", "dino_mean", "pe_pool", "pe_mean"):
    feat[k] = np.concatenate([P[ids[i]][k] for i in keep]).astype(np.float32)
print(f"pilot: {len(keep)} clips, {len(rows)} frames", flush=True)


def nrm(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-6)


res = []
for v in want:
    E = PD / f"var_{v}"
    E.mkdir(exist_ok=True)
    X = nrm(np.concatenate([nrm(feat[k]) for k in VARIANTS[v]], 1)).astype(np.float16)
    np.savez(E / "a1_frames.npz", emb=X, **base)
    subprocess.run([sys.executable, "-u", "-I", "src/a1_knn.py", str(E), str(FOLDS), "emb", "64"], check=True)
    subprocess.run([sys.executable, "-u", "-I", "src/a1_hmm.py", str(E), str(DATA), str(E / "out"), "emb", "16",
                    "REFINE=2"])
    per = pd.read_csv(E / "out" / "eval_oof.csv", index_col=0)
    ok = per.ok
    pt = per.groupby("track").score.mean()
    r = dict(variant=v, score=pt.mean(), acc=ok.mean(), start_med=per.e_start[ok].median(),
             span_med=per.e_span[ok].median(), s_start=per.s_start[ok].mean(), s_span=per.s_span[ok].mean(),
             s_path=per.s_path[ok].mean(), **{t.replace("2025_", ""): s for t, s in pt.items()})
    res.append(r)
    print(pd.DataFrame(res).round(4).to_string(index=False), flush=True)
pd.DataFrame(res).to_csv(PD / "pilot_results.csv", index=False)
