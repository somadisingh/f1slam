"""Classical yaw-rate (and image-shift) signal per clip from far-field scenery shift (Track B, unseen circuits).

Rotation-induced image motion is depth-independent: a yaw step dpsi shifts distant scenery by ~f * dpsi pixels
horizontally (f = 980 px at 1920 wide). Per clip:
  - decode every STEP-th frame (50 fps / 5 = 10 fps), libav reformat to 640x360 gray, keep the top BAND rows
    (scenery; the cockpit fills the lower ~55 %);
  - subtract the clip's median band image (removes static overlays: halo pillar, F1 TV logo, cockpit edges) and
    apply a Hann window;
  - cv2.phaseCorrelate between consecutive sampled bands -> (dx, dy, response).
Yaw rate estimate: yaw = dx * (1920/640) / 980 / dt  [rad/s]; sign and gain are calibrated against telemetry
heading on train clips (`--validate`). Output: <out>/shard_k.npz with clip_ids, split, offsets, t (s), dx, dy, resp.
Usage: env/bin/python -u -I src/yaw_flow.py <data_dir> <out_dir> <k> <n> <workers> [clip_list.txt]
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import av
import cv2
import numpy as np

STEP, W, H, BAND = 5, 640, 360, 150


def clip_flow(path):
    bands, idx = [], []
    try:
        with av.open(str(path)) as c:
            s = c.streams.video[0]
            s.thread_type = "NONE"
            for n, f in enumerate(c.decode(s)):
                if n % STEP == 0:
                    bands.append(f.reformat(width=W, height=H, format="gray").to_ndarray()[:BAND].astype(np.float32))
                    idx.append(n)
    except Exception as e:
        print("ERR", path.name, e, flush=True)
    if len(bands) < 2:
        return np.zeros(0, np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32)
    B = np.stack(bands)
    B -= np.median(B, axis=0, keepdims=True)  # static overlays out
    win = cv2.createHanningWindow((W, BAND), cv2.CV_32F)
    dx, dy, rs = [], [], []
    for i in range(1, len(B)):
        (sx, sy), r = cv2.phaseCorrelate(B[i - 1], B[i], win)
        dx.append(sx); dy.append(sy); rs.append(r)
    t = (np.array(idx[1:]) + np.array(idx[:-1])) / 2 / 50.0  # mid-time of each pair
    return t.astype(np.float32), np.array(dx, np.float32), np.array(dy, np.float32), np.array(rs, np.float32)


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
        for i, r in enumerate(pool.imap(clip_flow, [p for _, p in mine], chunksize=4)):
            res.append(r)
            if i % 500 == 0:
                print(f"  {i}/{len(mine)} {time.time() - t0:.0f}s", flush=True)
    lens = np.array([len(r[0]) for r in res])
    np.savez(OUT / f"shard_{k}.npz", clip_ids=np.array([p.stem for _, p in mine]),
             split=np.array([s for s, _ in mine], np.int8), offsets=np.concatenate([[0], np.cumsum(lens)]),
             t=np.concatenate([r[0] for r in res]), dx=np.concatenate([r[1] for r in res]),
             dy=np.concatenate([r[2] for r in res]), resp=np.concatenate([r[3] for r in res]))
    print(f"done shard {k}: {len(mine)} clips, {lens.sum()} pairs, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
