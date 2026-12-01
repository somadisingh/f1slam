"""Per-frame scenery-band thumbnails for fine frame alignment (src/frame_align.py).

Every video frame (50 fps): gray, top 46 % of the image (scenery band, above cockpit/halo), INTER_AREA resize to
96x24, stored raw uint8 (normalised at load). Output <out>/{train,test}/<clip_id>.npy, shape (n_frames, 2304).
Usage: python -u -I src/thumbs.py <data_dir> <out_dir> <shard k> <n shards> [workers]
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import av
import cv2
import numpy as np

TW, TH, BAND = 96, 24, 0.46
cv2.setNumThreads(1)


def one(a):
    src, dst = a
    if dst.exists():
        return 0
    try:
        c = av.open(str(src))
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        out = []
        for fr in c.decode(s):
            g = fr.to_ndarray(format="gray")
            out.append(cv2.resize(g[: int(BAND * g.shape[0])], (TW, TH), interpolation=cv2.INTER_AREA).reshape(-1))
        c.close()
        tmp = dst.with_suffix(".tmp.npy")
        np.save(tmp, np.stack(out).astype(np.uint8))
        tmp.rename(dst)
        return 1
    except Exception as e:  # noqa: BLE001
        print(f"FAIL {src.name}: {e}", flush=True)
        return -1


if __name__ == "__main__":
    data, out, k, n = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    workers = int(sys.argv[5]) if len(sys.argv) > 5 else 8
    jobs = []
    for split, d in (("train", "train"), ("test", "validation")):
        (out / split).mkdir(parents=True, exist_ok=True)
        jobs += [(p, out / split / f"{p.stem}.npy") for p in sorted((data / d).glob("*.mp4"))]
    mine = jobs[k::n]
    with Pool(workers) as pool:
        r = list(pool.imap_unordered(one, mine, chunksize=4))
    print(f"shard {k}/{n}: {len(mine)} clips, new {r.count(1)}, skipped {r.count(0)}, failed {r.count(-1)}", flush=True)
