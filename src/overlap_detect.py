"""Which test clips share exact footage with a train clip? (Those rows got copied train labels in v3's overlap branch,
so they are near-exact; later seen-row corrections should leave them alone.)

Per seen track: every train frame's 96x24 thumbnail (src/thumbs.py), mean-centred and L2-normalised. For each probe
clip, three frames (20 / 50 / 80 % of the clip) are matched against all train frames of the track; the score is the
median over the three probes of the best NCC. Same footage gives ~1 (compression noise only); the same place on a
different lap does not.
Calibration on train: probes from train clips scored against (a) train clips of OTHER laps only and (b) the other
clips of the SAME lap that overlap it in telemetry (true shared footage).
Usage: python -u -I src/overlap_detect.py <data> <thumbs_dir> <test_rows.csv> <out.csv>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATA, TD, ROWS, OUT = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
PROBES = (0.2, 0.5, 0.8)

tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
fo = pd.read_csv(Path(__file__).resolve().parents[1] / "splits/folds.csv").set_index("clip_id")
lap = (tr.track + "_" + fo.lap_id.reindex(tr.index).astype(str)).to_dict()
sub = pd.read_csv(ROWS).set_index("clip_id")
seen = set(tr.track)


def norm(x):
    x = x.astype(np.float32)
    x -= x.mean(1, keepdims=True)
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-6
    return x


def probes(x):
    n = len(x)
    return norm(x[[min(n - 1, int(p * n)) for p in PROBES]])


rows, cal = [], []
rng = np.random.default_rng(0)
for t in sorted(seen):
    ids = [c for c in tr.index[tr.track == t] if (TD / "train" / f"{c}.npy").exists()]
    X, owner = [], []
    for i, c in enumerate(ids):
        x = np.load(TD / "train" / f"{c}.npy")
        X.append(norm(x))  # float32: numpy has no BLAS path for float16
        owner.append(np.full(len(x), i, np.int32))
    X, owner = np.concatenate(X), np.concatenate(owner)
    olap = np.array([lap[c] for c in ids])
    # calibration: 60 train clips per track
    f0 = tr.loc[ids]
    for i in rng.choice(len(ids), min(60, len(ids)), replace=False):
        c = ids[i]
        q = probes(np.load(TD / "train" / f"{c}.npy"))
        S = X @ q.T  # (frames, 3)
        same = olap[owner] == olap[i]
        other = ~same
        r = f0.loc[c]
        s0, s1 = r.fraction_start, r.fraction_start + (r.fraction_end - r.fraction_start) % 1
        ov = []
        for j in np.where(olap == olap[i])[0]:
            if j == i:
                continue
            rr = f0.loc[ids[j]]
            a0, a1 = rr.fraction_start, rr.fraction_start + (rr.fraction_end - rr.fraction_start) % 1
            if min(s1, a1) - max(s0, a0) > 0.002:
                ov.append(j)
        cal.append(dict(track=t, kind="other_lap", score=float(np.median(S[other].max(0)))))
        if ov:
            m = np.isin(owner, ov)
            cal.append(dict(track=t, kind="same_footage", score=float(np.median(S[m].max(0)))))
    # test clips of this track
    te = [c for c in sub.index[sub.track == t] if (TD / "test" / f"{c}.npy").exists()]
    if te:  # all probes of the track at once, train frames in chunks
        Q = np.concatenate([probes(np.load(TD / "test" / f"{c}.npy")) for c in te])
        best, arg = np.full(len(Q), -2.0, np.float32), np.zeros(len(Q), np.int64)
        for a in range(0, len(X), 40000):
            S = X[a:a + 40000] @ Q.T
            m = S.max(0)
            up = m > best
            best[up], arg[up] = m[up], a + S.argmax(0)[up]
        best, arg = best.reshape(-1, 3), arg.reshape(-1, 3)
        for k, c in enumerate(te):
            rows.append(dict(clip_id=c, track=t, score=float(np.median(best[k])), best=ids[owner[arg[k, 1]]]))
    print(f"{t}: {len(ids)} train clips, {len(te)} test rows", flush=True)

cal = pd.DataFrame(cal)
print(cal.groupby("kind").score.describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]).round(4).to_string())
out = pd.DataFrame(rows)
for th in (0.97, 0.98, 0.99, 0.995):
    print(f"test rows with score >= {th}: {(out.score >= th).sum()} of {len(out)}")
out.to_csv(OUT, index=False)
