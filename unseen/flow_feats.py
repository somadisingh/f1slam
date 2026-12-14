"""Dense-flow grid features per clip for a learned yaw-rate / speed regressor (Track B motion).

Per clip: decode at 25 fps (every 2nd frame), gray 320x180. Every PAIR_EVERY sampled frames, Farneback flow
between frame i and i+1 (dt = 0.04 s); per cell of a GR x GC grid over the whole frame, the median flow x and y
-> 2*GR*GC features (static cockpit cells give ~0 and are harmless). Mid-time t = (i + 0.5) * 0.04 s.
Output <out>/shard_k.npz: clip_ids, split, offsets, t (float32), F (float16, n_pairs x 2*GR*GC).
Usage: env/bin/python -u -I src/flow_feats.py <data_dir> <out_dir> <k> <n> <workers> [clip_list.txt]
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import av
import cv2
import numpy as np

W, H, GR, GC, PAIR_EVERY = 320, 180, 9, 16, 5


def clip_feats(path):
    fr = []
    try:
        with av.open(str(path)) as c:
            s = c.streams.video[0]
            s.thread_type = "NONE"
            for n, f in enumerate(c.decode(s)):
                if n % 2 == 0:
                    fr.append(f.reformat(width=W, height=H, format="gray").to_ndarray())
    except Exception as e:
        print("ERR", path.name, e, flush=True)
    ts, feats = [], []
    ys = np.linspace(0, H, GR + 1).astype(int)
    xs = np.linspace(0, W, GC + 1).astype(int)
    for i in range(0, len(fr) - 1, PAIR_EVERY):
        fl = cv2.calcOpticalFlowFarneback(fr[i], fr[i + 1], None, 0.5, 3, 15, 3, 5, 1.2, 0)
        v = np.empty((2, GR, GC), np.float32)
        for a in range(GR):
            for b in range(GC):
                cell = fl[ys[a]:ys[a + 1], xs[b]:xs[b + 1]]
                v[0, a, b] = np.median(cell[..., 0])
                v[1, a, b] = np.median(cell[..., 1])
        feats.append(v.ravel())
        ts.append((i + 0.5) * 0.04)
    if not feats:
        return np.zeros(0, np.float32), np.zeros((0, 2 * GR * GC), np.float16)
    return np.array(ts, np.float32), np.stack(feats).astype(np.float16)


def main():
    D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
    k, n, workers = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    OUT.mkdir(parents=True, exist_ok=True)
    clips = sorted([(0, p) for p in (D / "train").glob("*.mp4")] + [(1, p) for p in (D / "validation").glob("*.mp4")],
                   key=lambda x: x[1].name)
    if len(sys.argv) > 6:
        keep = set(Path(sys.argv[6]).read_text().split())
        clips = [c for c in clips if c[1].stem in keep]
    mine = clips[k::n]
    print(f"shard {k}/{n}: {len(mine)} clips", flush=True)
    t0 = time.time()
    with Pool(workers) as pool:
        res = []
        for i, r in enumerate(pool.imap(clip_feats, [p for _, p in mine], chunksize=2)):
            res.append(r)
            if i % 250 == 0:
                print(f"  {i}/{len(mine)} {time.time() - t0:.0f}s", flush=True)
    lens = np.array([len(r[0]) for r in res])
    np.savez(OUT / f"shard_{k}.npz", clip_ids=np.array([p.stem for _, p in mine]),
             split=np.array([s for s, _ in mine], np.int8), offsets=np.concatenate([[0], np.cumsum(lens)]),
             t=np.concatenate([r[0] for r in res]), F=np.concatenate([r[1] for r in res]))
    print(f"done shard {k}: {len(mine)} clips, {lens.sum()} pairs, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
