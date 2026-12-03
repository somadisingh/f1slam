"""Scenery-band JPEG crops for the fine-tuned frame descriptor (src/ftdesc_train.py, src/ftdesc_loc.py).

Every STRIDE-th frame (default 3, ~16.7 fps) plus the six path-time frames round(q * T * fps), q = .25 ... .75,
T = duration_s from train.csv (test: decoded frame count / 50). Crop rows Y0..Y1 of the image (scenery band above the halo, below the broadcast logos), resize to
W x H, JPEG quality 90. Output <out>/<split>/<clip_id>.pkl = {"idx": int32 frame indices, "jpg": [bytes, ...]}.
Usage: python -u -I src/ftdesc_frames.py <data_dir> <out_dir> <split train|test> <shard k> <n shards> [workers]
"""
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd

W, H = int(os.environ.get("FW", 448)), int(os.environ.get("FH", 112))
Y0, Y1 = 0.07, 0.47
STRIDE = int(os.environ.get("STRIDE", 3))
QS = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
cv2.setNumThreads(1)


def one(a):
    src, dst, T, fps = a
    if dst.exists():
        return 0
    try:
        c = av.open(str(src))
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        ims = []
        for fr in c.decode(s):
            g = fr.to_ndarray(format="bgr24")
            h = g.shape[0]
            ims.append(cv2.resize(g[int(Y0 * h): int(Y1 * h)], (W, H), interpolation=cv2.INTER_AREA))
        c.close()
        n = len(ims)
        T = T if T > 0 else n / fps
        want = set(np.minimum(np.round(QS * T * fps).astype(int), n - 1).tolist())
        idx = [i for i in range(n) if i % STRIDE == 0 or i in want]
        jpg = [cv2.imencode(".jpg", ims[i], [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes() for i in idx]
        tmp = dst.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump({"idx": np.array(idx, np.int32), "jpg": jpg}, f, protocol=4)
        tmp.rename(dst)
        return 1
    except Exception as e:  # noqa: BLE001
        print(f"FAIL {src.name}: {e}", flush=True)
        return -1


if __name__ == "__main__":
    data, out, split = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    k, n = int(sys.argv[4]), int(sys.argv[5])
    workers = int(sys.argv[6]) if len(sys.argv) > 6 else 8
    vdir = data / ("train" if split == "train" else "validation")
    if split == "train":
        meta = pd.read_csv(data / "train.csv")
    else:
        ids = sorted(p.stem for p in vdir.glob("*.mp4"))
        meta = pd.DataFrame({"clip_id": ids, "duration_s": 0.0, "fps": 50.0})
    only = os.environ.get("ONLY")  # optional csv with clip_id column (e.g. seen test clips)
    if only:
        meta = meta[meta.clip_id.isin(pd.read_csv(only).clip_id)]
    (out / split).mkdir(parents=True, exist_ok=True)
    fps_col = meta.fps if "fps" in meta else 50.0
    jobs = [(vdir / f"{c}.mp4", out / split / f"{c}.pkl", T, f)
            for c, T, f in zip(meta.clip_id, meta.duration_s, np.broadcast_to(fps_col, len(meta)))]
    mine = jobs[k::n]
    with Pool(workers) as pool:
        r = list(pool.imap_unordered(one, mine, chunksize=2))
    print(f"shard {k}/{n} {split}: {len(mine)} clips, new {r.count(1)}, skipped {r.count(0)}, failed {r.count(-1)}", flush=True)
