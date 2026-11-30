"""Does sample_submission.csv row order carry structure (like train.csv, which is sorted by track, lap, position)?

Feature per clip: the first decoded frame, downscaled; colour histogram of the bottom band (car body + helmet
livery = driver identity) and of the top band (scenery). Compare cosine similarity of consecutive rows vs
random pairs. train.csv order is the positive control; a within-file shuffle the negative control.
Usage: env/bin/python -u -I analysis/order_probe.py /scratch/ss20288/f1/data /scratch/ss20288/f1/inspect
"""
import sys
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd

D, OUT = Path(sys.argv[1]), Path(sys.argv[2])


def feat(path):
    with av.open(str(path)) as c:
        f = next(c.decode(video=0)).to_ndarray(format="bgr24")
    f = cv2.resize(f, (192, 108), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    out = []
    for band in (hsv[60:], hsv[:45]):  # bottom (car, helmet) / top (scenery)
        h = cv2.calcHist([band], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
        out.append(np.sqrt(h / h.sum()))
    return np.concatenate(out)


def run(ids, folder, name, limit):
    ids = ids[:limit]
    F = np.stack([feat(D / folder / f"{c}.mp4") for c in ids])
    np.save(OUT / f"order_feat_{name}.npy", F)
    Fb, Ft = F[:, :192], F[:, 192:]

    def cos(A, i, j):
        a, b = A[i], A[j]
        return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))

    i = np.arange(len(ids) - 1)
    rng = np.random.default_rng(0)
    r = rng.permutation(len(ids))
    for lab, A in (("bottom(car/helmet)", Fb), ("top(scenery)", Ft)):
        adj = cos(A, i, i + 1); rnd = cos(A, r[:-1], r[1:])
        print(f"{name:6s} {lab:20s} consecutive mean {adj.mean():.4f}  random-pair mean {rnd.mean():.4f}  "
              f"share consecutive > 95th pct of random {(adj > np.quantile(rnd, .95)).mean():.3f}", flush=True)


tr = pd.read_csv(D / "train.csv")
ss = pd.read_csv(D / "sample_submission.csv")
n = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
run(tr.clip_id.to_numpy(), "train", "train", n)
run(ss.clip_id.to_numpy(), "validation", "test", n)
