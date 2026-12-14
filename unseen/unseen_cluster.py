"""Group the open-set (unseen-circuit) test clips into circuits by place recognition among themselves.

Clip-clip similarity: for each frame of clip a, its best match among frames of the other flagged clips; clip-level
score = median over a's frames of the best match per partner clip (computed via frame-level top-K). Edges with
score >= EDGE; also the exact-footage links (X1). Connected components / label propagation -> groups.
Validation of the procedure: run the same on the simulated-unseen train clips (3 hidden circuits per triple)
and report purity / completeness against the true circuit.
Output <out>/unseen_groups.csv: clip_id, group, size.
Usage: env/bin/python -u -I src/unseen_cluster.py <emb_dir> <openset_test.csv> <out_dir> [pairs_same.csv]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parent))
from submission import TRACKS  # noqa: E402

E, OS, OUT = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
PAIRS = sys.argv[4] if len(sys.argv) > 4 else None  # exact-footage links (X1), chain consecutive clips of a lap
OUT.mkdir(parents=True, exist_ok=True)
K, EDGE, MINFR = 20, 0.6, 0.3
z = np.load(E / "a1_frames.npz")
ids, off, emb, ftrack = z["clip_ids"], z["offsets"], z["emb"], z["frame_track"]
lens = np.diff(off)
fclip = np.repeat(np.arange(len(ids)), lens)
X = torch.from_numpy(emb.astype(np.float32))


def group(clips_idx):
    """clips_idx: array of clip indices. Returns component labels (array aligned to clips_idx) and edge stats."""
    rows = np.concatenate([np.arange(off[c], off[c + 1]) for c in clips_idx])
    Q = X[rows]
    fc = fclip[rows]
    edges = {}
    for b in range(0, len(rows), 2048):
        s, j = (Q[b:b + 2048] @ Q.T).topk(K + 15, dim=1)
        s, j = s.numpy(), j.numpy()
        for r in range(len(s)):
            a = fc[b + r]
            seen = set()
            for sv, jj in zip(s[r], j[r]):
                c = fc[jj]
                if c == a or c in seen:
                    continue
                seen.add(c)
                if sv >= EDGE:
                    edges[(a, c)] = edges.get((a, c), 0) + 1
                if len(seen) >= K:
                    break
    # an edge counts if at least MINFR of a's frames found c above EDGE
    pos = {c: i for i, c in enumerate(clips_idx)}
    ii, jj = [], []
    for (a, c), n in edges.items():
        if n >= MINFR * lens[a]:
            ii.append(pos[a]); jj.append(pos[c])
    if PAIRS:
        pr = pd.read_csv(PAIRS)
        pr = pr[(pr.mad <= 1.0) & (pr.n_overlap >= 25)]
        cid = {ids[c]: i for i, c in enumerate(clips_idx)}
        nx = 0
        for a, b in zip(pr.clip_a, pr.clip_b):
            if a in cid and b in cid:
                ii.append(cid[a]); jj.append(cid[b]); nx += 1
        print(f"    + {nx} exact-footage links", flush=True)
    A = coo_matrix((np.ones(len(ii)), (ii, jj)), shape=(len(clips_idx),) * 2)
    ncomp, lab = connected_components(A, directed=True, connection="weak")
    return lab, len(ii)


def report(lab, truth):
    df = pd.DataFrame(dict(g=lab, t=truth))
    sizes = df.g.value_counts()
    big = sizes[sizes >= 20].index
    pur = df[df.g.isin(big)].groupby("g").t.agg(lambda x: x.value_counts(normalize=True).iloc[0])
    comp = df.groupby("t").g.agg(lambda x: x.value_counts(normalize=True).iloc[0])
    return sizes, pur, comp


# validation on a simulated triple
for gi, tri in enumerate([("2025_hungarian", "2025_singapore", "2025_british"),
                          ("2025_japanese", "2025_canadian", "2025_bahrain")]):
    tk = [TRACKS.index(t) for t in tri]
    ctrack = np.array([ftrack[off[c]] for c in range(len(ids))])
    cl = np.where(np.isin(ctrack, tk))[0]
    lab, ne = group(cl)
    sizes, pur, comp = report(lab, ctrack[cl])
    pd.DataFrame(dict(clip_id=ids[cl], group=lab)).to_csv(OUT / f"sim_groups_{gi}.csv", index=False)
    print(f"[sim {tri}] clips {len(cl)}, edges {ne}, components {len(sizes)} (top sizes {sizes.head(6).tolist()}), "
          f"purity of comps>=20: {pur.round(3).tolist()}, share of each circuit in its largest comp: "
          f"{comp.round(3).tolist()}", flush=True)
# test
ot = pd.read_csv(OS).set_index("clip_id")
un = ot.index[ot.unseen]
pos = {c: i for i, c in enumerate(ids)}
cl = np.array([pos[c] for c in un])
lab, ne = group(cl)
g = pd.DataFrame(dict(clip_id=ids[cl], group=lab))
g["size"] = g.group.map(g.group.value_counts())
g.to_csv(OUT / "unseen_groups.csv", index=False)
print(f"[test] flagged clips {len(cl)}, edges {ne}, components {g.group.nunique()}, top sizes "
      f"{g.group.value_counts().head(8).tolist()}", flush=True)
