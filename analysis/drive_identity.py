"""PLAN 14.3 O3: circuit identity of unseen drive components from appearance (MegaLoc PCA-512 frames).

For each component C, every frame of C queries the frames of the *other* labelled components of the same set
(test: components where yaw drive fit and the old geometry HMM agree; sim: true circuit from train.csv).
Reports per circuit: share of top-K neighbour votes, median best cosine per frame, and the cosine between
mean descriptors. Sim triples validate the method (each comp scored against the other comps, truth known).

usage: drive_identity.py <f1 root>   (reads bundle/, preds/drive_diag/, preds/drive_ref15/, preds/drive_ho/, data/train.csv)
"""
import sys
import numpy as np
import pandas as pd

R = sys.argv[1]
K = 5
z = np.load(f"{R}/bundle/a1_features_unseen_and_sim.npz", allow_pickle=True)
cids, off = z["clip_ids"], z["offsets"]
E = z["emb"].astype(np.float32)
E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-8
row = {c: i for i, c in enumerate(cids)}
tr = pd.read_csv(f"{R}/data/train.csv", usecols=["clip_id", "track"]).set_index("clip_id").track


def frames(clips):
    ii = [np.arange(off[row[c]], off[row[c] + 1]) for c in clips if c in row]
    return np.concatenate(ii) if ii else np.zeros(0, int)


def run(diag, label, name):
    d = pd.read_csv(diag)
    comps = {k: g["clip"].tolist() for k, g in d.groupby("comp")}
    F = {k: frames(v) for k, v in comps.items()}
    lab = {k: label(k, v) for k, v in comps.items()}
    circs = sorted({l for l in lab.values() if l})
    mean = {k: E[f].mean(0) / (np.linalg.norm(E[f].mean(0)) + 1e-8) for k, f in F.items() if len(f)}
    out = []
    for k, f in F.items():
        if len(f) < 20:
            continue
        db = [(kk, ff) for kk, ff in F.items() if kk != k and lab.get(kk) and len(ff)]
        dbi = np.concatenate([ff for _, ff in db])
        dbl = np.concatenate([[circs.index(lab[kk])] * len(ff) for kk, ff in db])
        D = E[dbi].T.copy()
        masks = [dbl == ci for ci in range(len(circs))]
        votes = np.zeros(len(circs))
        best = np.full((len(f), len(circs)), -1.0, np.float32)
        for s in range(0, len(f), 512):
            S = E[f[s:s + 512]] @ D
            top = np.argpartition(-S, K, axis=1)[:, :K]
            np.add.at(votes, dbl[top].ravel(), 1)
            for ci in range(len(circs)):
                m = masks[ci]
                if m.any():
                    best[s:s + 512, ci] = S[:, m].max(1)
        votes /= votes.sum()
        mc = [float(mean[k] @ np.mean([mean[kk] for kk, _ in db if lab[kk] == c], 0)) for c in circs]
        r = dict(set=name, comp=k, n=len(comps[k]), label=lab[k] or "", vote_pick=circs[int(votes.argmax())])
        for ci, c in enumerate(circs):
            sc = c.replace("2025_", "")[:6]
            r[f"v_{sc}"] = round(votes[ci], 3)
            r[f"b_{sc}"] = round(float(np.median(best[:, ci])), 3)
            r[f"m_{sc}"] = round(mc[ci], 3)
        out.append(r)
    o = pd.DataFrame(out)
    print(o.to_string(index=False))
    return o


# sim triples: truth per clip from train.csv (majority per comp)
for s in (0, 1):
    o = run(f"{R}/preds/drive_diag/diag_sim{s}.csv", lambda k, v: tr.reindex(v).mode().iat[0], f"sim{s}")
    print(f"sim{s}: vote accuracy {np.mean(o.vote_pick == o.label):.3f} over {len(o)} comps "
          f"({o[o.vote_pick == o.label].n.sum()}/{o.n.sum()} clips)\n")

# test: label = circuit where yaw drive fit and geometry HMM agree, else unlabelled (queried only)
tc = pd.read_csv(f"{R}/preds/drive_ref15/test_components.csv").set_index("comp")
agree = {k: r.drive for k, r in tc.iterrows() if r.drive == r.geo}
o = run(f"{R}/preds/drive_diag/diag_test.csv", lambda k, v: agree.get(k), "test")
o["drive_fit"] = o.comp.map(tc.drive)
o["geo_hmm"] = o.comp.map(tc.geo)
print(o[["comp", "n", "label", "drive_fit", "geo_hmm", "vote_pick"]].to_string(index=False))
o.to_csv(f"{R}/work/drive_identity_test.csv", index=False)
