"""Per-frame perceptual index of every clip (train + validation), for the overlap probe (X1) and later reuse.

For each frame: decode, reformat in libav to 128x72 gray, keep the scenery band (top 32 rows ~ 44 % of the
image; the cockpit/helmet below is identical across a driver's clips), then
  dhash  : 64-bit difference hash of the band resized to 9x8
  thumb  : band resized to 16x8 uint8 (for alignment verification)
Shard k of n over the sorted list of all clips. Output: <out>/shard_<k>.npz with
  clip_ids (str), split (0 train / 1 test), offsets (int64, len n_clips+1), dhash (uint64), thumb (uint8 N x 8 x 16)
Usage: env/bin/python -u -I src/frame_index.py <data_dir> <out_dir> <k> <n> <workers>
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import av
import cv2
import numpy as np

BAND = 32
POW = (1 << np.arange(64, dtype=np.uint64)).astype(np.uint64)


def index_clip(path):
    hs, th = [], []
    try:
        with av.open(str(path)) as c:
            s = c.streams.video[0]
            s.thread_type = "NONE"
            for f in c.decode(s):
                g = f.reformat(width=128, height=72, format="gray").to_ndarray()[:BAND]
                small = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
                bits = (small[:, 1:] > small[:, :-1]).ravel()
                hs.append(np.uint64((bits.astype(np.uint64) * POW).sum()))
                th.append(cv2.resize(g, (16, 8), interpolation=cv2.INTER_AREA))
    except Exception as e:  # keep going; report
        print("ERR", path.name, e, flush=True)
    return np.array(hs, dtype=np.uint64), (np.stack(th) if th else np.zeros((0, 8, 16), np.uint8))


def main():
    D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
    k, n, workers = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    OUT.mkdir(parents=True, exist_ok=True)
    clips = sorted([(0, p) for p in (D / "train").glob("*.mp4")] + [(1, p) for p in (D / "validation").glob("*.mp4")],
                   key=lambda x: x[1].name)
    mine = clips[k::n]
    print(f"shard {k}/{n}: {len(mine)} clips, {workers} workers", flush=True)
    t0 = time.time()
    with Pool(workers) as pool:
        res = []
        for i, r in enumerate(pool.imap(index_clip, [p for _, p in mine], chunksize=4)):
            res.append(r)
            if i % 500 == 0:
                nf = sum(len(h) for h, _ in res)
                print(f"  {i}/{len(mine)} clips, {nf} frames, {nf / (time.time() - t0):.0f} frames/s", flush=True)
    lens = np.array([len(h) for h, _ in res])
    np.savez(OUT / f"shard_{k}.npz", clip_ids=np.array([p.stem for _, p in mine]), split=np.array([s for s, _ in mine]),
             offsets=np.concatenate([[0], np.cumsum(lens)]), dhash=np.concatenate([h for h, _ in res]),
             thumb=np.concatenate([t for _, t in res]))
    print(f"done shard {k}: {lens.sum()} frames in {time.time() - t0:.0f} s; empty clips {(lens == 0).sum()}", flush=True)


if __name__ == "__main__":
    main()
