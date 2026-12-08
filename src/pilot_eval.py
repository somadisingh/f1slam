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
    # CliqueMining (src/cm_embed.py; parts in <pilot_dir>/emb_cm*/cm_part*.npz), PCA-512 like A1's MegaLoc
    "cm": ["cm"], "ml+cm": ["emb", "cm"], "ml+pe+cm": ["emb", "pe_pool", "cm"],
}
want = sys.argv[5:] or list(VARIANTS)

parts = [np.load(p) for d in sorted(PD.glob("emb_*")) if not d.name.startswith("emb_cm")
         for p in sorted(d.glob("pilot_part*.npz"))]
CMP = {}
for p in sorted(PD.glob("emb_cm*/cm_part*.npz")):
    z = np.load(p)
    o, fi, cmz = z["offsets"], z["frame_idx"], z["cm"]  # read once: z[key] re-reads the array on every access
    for i, c in enumerate(z["clip_ids"]):
        CMP[c] = (fi[o[i]:o[i + 1]], cmz[o[i]:o[i + 1]])
P = {}
for z in parts:
    off = z["offsets"]
    arrs = {k: z[k] for k in ("frame_idx", "dino_cls", "dino_mean", "pe_pool", "pe_mean")}
    for i, c in enumerate(z["clip_ids"]):
        P[c] = {k: v[off[i]:off[i + 1]] for k, v in arrs.items()}
zz = np.load(A1 / "a1_frames.npz")
ids, off = zz["clip_ids"], zz["offsets"]
keep = [i for i, c in enumerate(ids) if c in P and (not CMP or c in CMP)]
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
if CMP:
    assert np.array_equal(fidx, np.concatenate([CMP[ids[i]][0] for i in keep])), "cm frame mismatch"
    cm = np.concatenate([CMP[ids[i]][1] for i in keep])  # fp16; projected in chunks (8448-d fp32 copies OOM'd a 23 GB node)
    CMP.clear()
    tr_rows = np.flatnonzero(base["split"].repeat(lens) == 0)
    sub = np.sort(np.random.default_rng(0).choice(tr_rows, min(30000, len(tr_rows)), replace=False))
    S = cm[sub].astype(np.float32)
    mu = S.mean(0)
    _, _, Vt = np.linalg.svd(S - mu, full_matrices=False)
    W = Vt[:512].T.copy()
    del S, Vt
    feat["cm"] = np.concatenate([(cm[j:j + 20000].astype(np.float32) - mu) @ W for j in range(0, len(cm), 20000)])
    del cm
print(f"pilot: {len(keep)} clips, {len(rows)} frames, cm {'on' if 'cm' in feat else 'off'}", flush=True)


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
