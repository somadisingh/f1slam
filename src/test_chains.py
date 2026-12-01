"""Test<->test exact-footage links on seen circuits (same lap, known frame offset), from src/thumbs.py thumbnails.

Per predicted seen track: all frames of the track's test clips (96x24 gray, mean-centred, L2-normalised). Every
STEP-th frame of each clip is a probe; its best NCC over the OTHER clips' frames gives (other clip, frame offset).
A pair (a, b) is linked when >= MINP probes of a hit b with NCC >= TH at offsets within +-2 frames of their median.
Usage: python -u -I src/test_chains.py <thumbs_dir> <rows.csv (clip_id, track)> <out_dir>
Writes <out>/pairs_test.csv (clip_a, clip_b, offset: frame t of a <-> frame t + offset of b, n, ncc) and
<out>/chains_test.csv (clip_id, chain, pos = chain frame of the clip's frame 0, track).
"""
import sys
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
import torch

TD, ROWS, OUT = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
STEP, TH, MINP = 25, 0.995, 3
OUT.mkdir(parents=True, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
dt = torch.float16 if dev == "cuda" else torch.float32
rows = pd.read_csv(ROWS)


def norm(x):
    x = torch.from_numpy(x).to(dev, torch.float32)
    x -= x.mean(1, keepdim=True)
    x /= x.norm(dim=1, keepdim=True) + 1e-6
    return x.to(dt)


pairs = []
for t, g in rows.groupby("track"):
    ids = [c for c in g.clip_id if (TD / "test" / f"{c}.npy").exists()]
    X, owner, fr = [], [], []
    for i, c in enumerate(ids):
        x = np.load(TD / "test" / f"{c}.npy")
        X.append(norm(x))
        owner.append(np.full(len(x), i, np.int32)); fr.append(np.arange(len(x), dtype=np.int32))
    X = torch.cat(X)
    owner_t = torch.from_numpy(np.concatenate(owner)).to(dev)
    owner, fr = np.concatenate(owner), np.concatenate(fr)
    starts = np.r_[0, np.cumsum([np.sum(owner == i) for i in range(len(ids))])]
    hits = defaultdict(list)  # (a, b) -> list of offsets
    for i in range(len(ids)):
        q = np.arange(starts[i] + STEP // 2, starts[i + 1], STEP)
        if len(q) == 0:
            continue
        S = X @ X[q].T  # (frames, probes)
        S[owner_t == i] = -2
        # best per (probe, other clip): take top-8 frames per probe and keep distinct clips above TH
        v, k = S.topk(8, dim=0)
        v, k = v.float().cpu().numpy(), k.cpu().numpy()
        for p in range(len(q)):
            seen_b = set()
            for r in range(8):
                if v[r, p] < TH:
                    break
                b = owner[k[r, p]]
                if b in seen_b:
                    continue
                seen_b.add(b)
                hits[(i, b)].append((fr[k[r, p]] - fr[q[p]], v[r, p]))
    n_link = 0
    for (a, b), h in hits.items():
        if a > b:
            continue
        h2 = hits.get((b, a), [])
        offs = np.array([o for o, _ in h] + [-o for o, _ in h2])
        if len(offs) < MINP:
            continue
        med = np.median(offs)
        ok = np.abs(offs - med) <= 2
        if ok.sum() >= MINP:
            nc = np.median([s for _, s in h] + [s for _, s in h2])
            pairs.append(dict(clip_a=ids[a], clip_b=ids[b], offset=int(round(med)), n=int(ok.sum()), ncc=float(nc), track=t))
            n_link += 1
    print(f"{t}: {len(ids)} clips, {n_link} links", flush=True)

pairs = pd.DataFrame(pairs)
pairs.to_csv(OUT / "pairs_test.csv", index=False)

adj = defaultdict(list)
for a, b, o in zip(pairs.clip_a, pairs.clip_b, pairs.offset):
    adj[a].append((b, o)); adj[b].append((a, -o))
pos, out = {}, []
tr_of = dict(zip(rows.clip_id, rows.track))
for ch, s in enumerate(sorted(adj)):
    if s in pos:
        continue
    pos[s] = 0
    comp, dq = [s], deque([s])
    while dq:
        x = dq.popleft()
        for y, o in adj[x]:
            if y not in pos:
                pos[y] = pos[x] - o
                comp.append(y); dq.append(y)
    lo = min(pos[c] for c in comp)
    out += [dict(clip_id=c, chain=s, pos=pos[c] - lo, track=tr_of[c]) for c in comp]
out = pd.DataFrame(out)
out["chain"] = pd.factorize(out.chain)[0]
out.to_csv(OUT / "chains_test.csv", index=False)
sz = out.groupby("chain").size()
print(f"pairs {len(pairs)}; clips in chains {len(out)} of {len(rows)}; chains {len(sz)}; size median {sz.median()}, max {sz.max()}")
