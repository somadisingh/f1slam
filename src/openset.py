"""Open-set detection: which test clips come from circuits with no training video (Dutch, Miami, São Paulo)?

Clip feature: median over its frames of the top-1 kNN cosine similarity (MegaLoc PCA-512), plus the share of
frames whose top-1 neighbour is on the clip's majority track.
"Seen" reference: lap-grouped OOF clips (a1_knn_emb.npz, database = other folds).
"Unseen" reference: simulated -- for several triples of train circuits, query their clips against a database
with those 3 circuits removed entirely (all other train frames).
Picks the threshold maximising balanced accuracy on (seen OOF, simulated unseen), reports the confusion, and
applies it to test: count of test clips flagged unseen (expected: São Paulo 1,747 + Miami + Dutch).
Output <out>/openset_test.csv: clip_id, med_top1, maj_share, unseen (bool).
Usage: env/bin/python -u -I src/openset.py <emb_dir> <out_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from submission import TRACKS  # noqa: E402

E, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
z = np.load(E / "a1_frames.npz")
kn = np.load(E / "a1_knn_emb.npz")
ids, off, emb, ftrack = z["clip_ids"], z["offsets"], z["emb"], z["frame_track"]
cfold = kn["clip_fold"]
lens = np.diff(off)
fclip = np.repeat(np.arange(len(ids)), lens)


def per_clip(sim1, trk1, rows):
    df = pd.DataFrame(dict(c=fclip[rows], s=sim1, t=trk1))
    g = df.groupby("c")
    med = g.s.median()
    maj = g.t.agg(lambda x: x.value_counts(normalize=True).iloc[0])
    return pd.DataFrame(dict(med_top1=med, maj_share=maj))


# seen: OOF clips (folds 0-4)
oof_rows = np.where(np.isin(np.repeat(cfold, lens), [0, 1, 2, 3, 4]))[0]
seen = per_clip(kn["nbr_sim"][oof_rows, 0].astype(np.float32), kn["nbr_track"][oof_rows, 0], oof_rows)
# simulated unseen: hide 3 circuits at a time
X = torch.from_numpy(emb.astype(np.float32))
tr_rows = np.where(ftrack >= 0)[0]
triples = [("2025_hungarian", "2025_singapore", "2025_british"), ("2025_austrian", "2025_mexico_city", "2025_italian"),
           ("2025_japanese", "2025_canadian", "2025_bahrain"), ("2025_spanish", "2025_australian", "2025_abu_dhabi")]
uns = []
for tri in triples:
    tk = [TRACKS.index(t) for t in tri]
    q = tr_rows[np.isin(ftrack[tr_rows], tk)]
    db = tr_rows[~np.isin(ftrack[tr_rows], tk)]
    DB = X[db]
    s1 = np.empty(len(q), np.float32)
    t1 = np.empty(len(q), np.int16)
    for b in range(0, len(q), 2048):
        s, j = (X[q[b:b + 2048]] @ DB.T).max(1)
        s1[b:b + 2048], t1[b:b + 2048] = s.numpy(), ftrack[db[j.numpy()]]
    u = per_clip(s1, t1, q)
    u["triple"] = "+".join(t.replace("2025_", "") for t in tri)
    uns.append(u)
    print(f"  unseen sim {tri}: {len(u)} clips, med_top1 median {u.med_top1.median():.3f}", flush=True)
uns = pd.concat(uns)
print(f"seen OOF clips {len(seen)}: med_top1 q01/q05/q50 {np.quantile(seen.med_top1, [.01, .05, .5]).round(3)}")
print(f"simulated unseen clips {len(uns)}: med_top1 q50/q95/q99 {np.quantile(uns.med_top1, [.5, .95, .99]).round(3)}")
best = None
for thr in np.linspace(0.3, 0.95, 131):
    tpr = (uns.med_top1 < thr).mean()  # unseen correctly flagged
    tnr = (seen.med_top1 >= thr).mean()
    ba = (tpr + tnr) / 2
    if best is None or ba > best[0]:
        best = (ba, thr, tpr, tnr)
ba, thr, tpr, tnr = best
print(f"threshold med_top1 < {thr:.3f}: unseen recall {tpr:.4f}, seen kept {tnr:.4f} (balanced acc {ba:.4f})")
# test
te_rows = np.where(np.repeat(cfold, lens) == 99)[0]
te = per_clip(kn["nbr_sim"][te_rows, 0].astype(np.float32), kn["nbr_track"][te_rows, 0], te_rows)
te["unseen"] = te.med_top1 < thr
te.index = ids[te.index]
te.index.name = "clip_id"
te.to_csv(OUT / "openset_test.csv")
print(f"test clips {len(te)}: flagged unseen {int(te.unseen.sum())} "
      f"(expected ≈ São Paulo 1,747 + Miami + Dutch); med_top1 histogram:")
h, e = np.histogram(te.med_top1, bins=np.linspace(0.3, 1.0, 15))
for a, b, c in zip(e[:-1], e[1:], h):
    print(f"  [{a:.2f},{b:.2f}) {c}")
