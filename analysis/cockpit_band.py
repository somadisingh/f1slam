"""PLAN 14.3 O4: are test-only laps a different car? Static cockpit band (halo, livery, mount) per clip.

extract <root> <task> <ntask>: 5 frames per clip (10..90 % of length), bottom 45 % of the frame resized to 64x24,
    per-pixel median over the 5 frames (keeps the static cockpit, drops the moving scenery), plus the halo top row
    (first row from the top of the band where the median vertical gradient is strong). -> work/cockpit/shard_<task>.npz
analyze <root>: per seen circuit, each clip's best cosine to a train clip of the same circuit on a *different lap*
    (train queries) or any train clip (test queries). Test clips are split into laps that touch train
    (preds/end_stack/overlap_detect.csv score >= 0.995) and test-only laps. Also the halo-row shift.
    If test-only clips match train cockpits about as well as other train laps do, they are the same cars.
"""
import sys, os, glob
import numpy as np
import pandas as pd

R, MODE = sys.argv[1], sys.argv[2]
OUT = f"{R}/work/cockpit"
W, H, TOP = 64, 24, 0.55


def clip_feat(path):
    import cv2
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    crops = []
    for q in (0.1, 0.3, 0.5, 0.7, 0.9):
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(n * q) - 1))
        ok, fr = cap.read()
        if not ok:
            continue
        h = fr.shape[0]
        crops.append(fr[int(h * TOP):])
    cap.release()
    if len(crops) < 3:
        return None, -1
    hh = min(c.shape[0] for c in crops)
    med = np.median(np.stack([c[:hh] for c in crops]), 0).astype(np.uint8)
    g = np.abs(np.diff(med.astype(np.float32).mean(2), axis=0)).mean(1)   # row-wise vertical gradient
    halo = int(np.argmax(g > 3 * np.median(g))) / hh if (g > 3 * np.median(g)).any() else -1
    return cv2.resize(med, (W, H), interpolation=cv2.INTER_AREA), halo


if MODE == "extract":
    task, ntask = int(sys.argv[3]), int(sys.argv[4])
    os.makedirs(OUT, exist_ok=True)
    vids = sorted(glob.glob(f"{R}/data/train/*.mp4")) + sorted(glob.glob(f"{R}/data/validation/*.mp4"))
    vids = vids[task::ntask]
    ids, X, halo = [], [], []
    for v in vids:
        f, hl = clip_feat(v)
        if f is None:
            continue
        ids.append(os.path.basename(v)[:-4]); X.append(f); halo.append(hl)
    np.savez_compressed(f"{OUT}/shard_{task}.npz", ids=np.array(ids), X=np.stack(X), halo=np.array(halo, np.float32))
    print(task, len(ids))
    sys.exit()

# ---------- analyze ----------
ids, X, halo = [], [], []
for f in sorted(glob.glob(f"{OUT}/shard_*.npz")):
    z = np.load(f)
    ids += list(z["ids"]); X.append(z["X"]); halo.append(z["halo"])
X = np.concatenate(X).reshape(len(ids), -1).astype(np.float32)
halo = np.concatenate(halo)
X -= X.mean(1, keepdims=True)
X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
idx = {c: i for i, c in enumerate(ids)}
folds = pd.read_csv(f"{R}/splits/folds.csv").set_index("clip_id")
unseen = set(pd.read_csv(f"{R}/bundle/unseen_groups.csv").clip_id)
ov = pd.read_csv(f"{R}/preds/end_stack/overlap_detect.csv").set_index("clip_id")
# seen test clips: assigned circuit = track of the best-overlap train clip (open-set already split off unseen)
test = ov[~ov.index.isin(unseen) & ov.index.isin(idx)].copy()
test["track"] = test["track"] if "track" in test else folds.track.reindex(test.best).values
test["grp"] = np.where(test.score >= 0.995, "test_touch", "test_only")

rows = []
for tk, tr in folds[folds.index.isin(idx)].groupby("track"):
    ti = np.array([idx[c] for c in tr.index]); laps = tr.lap_id.values
    S = X[ti] @ X[ti].T
    S[laps[:, None] == laps[None, :]] = -1                       # other laps only
    for c, s, h in zip(tr.index, S.max(1), halo[ti]):
        rows.append((tk, "train_otherlap", c, s, h))
    te = test[test.track == tk]
    if len(te):
        qi = np.array([idx[c] for c in te.index])
        for c, g, s, h in zip(te.index, te.grp, (X[qi] @ X[ti].T).max(1), halo[qi]):
            rows.append((tk, g, c, s, h))
d = pd.DataFrame(rows, columns=["track", "grp", "clip", "best_cos", "halo"])
d.to_csv(f"{OUT}/cockpit_match.csv", index=False)
q = lambda x: f"{np.median(x):.3f} [{np.quantile(x, .1):.3f}]"
print("best cosine to a train cockpit, median [p10]; halo row median (fraction of band); share best_cos < train p10")
p10 = d[d.grp == "train_otherlap"].groupby("track").best_cos.quantile(0.1)
d["low"] = d.best_cos < d.track.map(p10)
print(d.groupby("grp").agg(n=("clip", "size"), cos=("best_cos", q), halo=("halo", "median"), low=("low", "mean")).to_string())
print()
t = d.pivot_table(index="track", columns="grp", values="best_cos", aggfunc="median").round(3)
t["low_test_only"] = d[d.grp == "test_only"].groupby("track").low.mean().round(2)
print(t.to_string())
