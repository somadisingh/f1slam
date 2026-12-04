"""Depth-selected far-pixel flow features for the HistGB yaw model (PLAN 13.1, Track B unseen circuits).

Per clip, on exactly the flow_feats.py pair grid (decode at 25 fps, pair every 5th sampled frame, dt = 0.04 s,
t = (i + 0.5) * 0.04): Depth Anything V2 Small relative inverse depth on frame i, Farneback flow i -> i+1 at
640x360. Car / cockpit pixels = low temporal std of the clip (static in the camera frame). Far = the 35 % of the
remaining pixels with the lowest inverse depth; textured = Sobel magnitude above the 60th percentile of non-car pixels.
Features per pair (NF = 11):
  0 u_ft   median horizontal flow, far & textured        6 iqr_ft  IQR of u over far & textured
  1 v_ft   median vertical flow, far & textured          7 n_ft    fraction of pixels that are far & textured
  2 u_f    median u, far (any texture)                   8 yaw_ph  arctan(u_ft / f) / dt, f = 980 px at 1920 wide
  3 u_ftL  median u, far & textured, left half           9 d_far   median inverse depth of the far set
  4 u_ftR  median u, far & textured, right half         10 u_f10   median u, farthest 10 % & textured
  5 u_nt   median u, near 35 % & textured
Output <out>/shard_k.npz: clip_ids, offsets, t (float32), D (float32, n_pairs x NF) - same t as flow_*_shard npz.
Usage: env/bin/python -u -I src/depth_yaw.py <data_dir> <out_dir> <clip_list.txt> <k> <n> <workers>
Model: depth-anything/Depth-Anything-V2-Small-hf (Apache-2.0), loaded through transformers (HF_HOME for the cache).
"""
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import av
import cv2
import numpy as np

W, H, PAIR_EVERY, DT = 640, 360, 5, 0.04
DW, DH = 518, 294                       # DA input (multiples of 14)
FPX = 980.0 * W / 1920.0
NF = 11
TPW = int(os.environ.get("TPW", "2"))    # torch threads per worker
MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
_net = None


def net():
    global _net
    if _net is None:
        import torch
        from transformers import AutoModelForDepthEstimation
        torch.set_num_threads(TPW)
        _net = AutoModelForDepthEstimation.from_pretrained(MODEL).eval()
    return _net


def depth(rgbs):
    import torch
    x = np.stack([cv2.resize(r, (DW, DH), interpolation=cv2.INTER_AREA) for r in rgbs]).astype(np.float32) / 255.0
    x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    out = []
    with torch.inference_mode():
        for s in range(0, len(x), 8):
            d = net()(pixel_values=torch.from_numpy(x[s:s + 8]).permute(0, 3, 1, 2)).predicted_depth
            out.append(torch.nn.functional.interpolate(d[:, None], (H, W), mode="bilinear")[:, 0].numpy())
    return np.concatenate(out)


def med(a):
    return float(np.median(a)) if a.size >= 20 else np.nan


def clip_feats(path):
    cv2.setNumThreads(1)
    rgb = []
    try:
        with av.open(str(path)) as c:
            s = c.streams.video[0]
            s.thread_type = "NONE"
            for n, f in enumerate(c.decode(s)):
                if n % 2 == 0:
                    rgb.append(f.reformat(width=W, height=H, format="rgb24").to_ndarray())
    except Exception as e:
        print("ERR", path.name, e, flush=True)
    if len(rgb) < 2:
        return np.zeros(0, np.float32), np.zeros((0, NF), np.float32)
    gray = [cv2.cvtColor(r, cv2.COLOR_RGB2GRAY) for r in rgb]
    small = np.stack([cv2.resize(g, (W // 4, H // 4), interpolation=cv2.INTER_AREA) for g in gray]).astype(np.float32)
    std = cv2.resize(small.std(0), (W, H), interpolation=cv2.INTER_LINEAR)
    car = std < max(6.0, np.percentile(std, 15))
    pairs = list(range(0, len(gray) - 1, PAIR_EVERY))
    dep = depth([rgb[i] for i in pairs])
    xs = np.arange(W)[None, :].repeat(H, 0)
    ts, feats = [], []
    for j, i in enumerate(pairs):
        fl = cv2.calcOpticalFlowFarneback(gray[i], gray[i + 1], None, 0.5, 3, 15, 3, 5, 1.2, 0)
        u, v = fl[..., 0], fl[..., 1]
        g = gray[i].astype(np.float32)
        mag = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
        ok = ~car
        d = dep[j]
        if ok.sum() < 200:
            feats.append(np.full(NF, np.nan, np.float32)); ts.append((i + 0.5) * DT); continue
        dv = d[ok]
        far = ok & (d <= np.percentile(dv, 35))
        f10 = ok & (d <= np.percentile(dv, 10))
        near = ok & (d >= np.percentile(dv, 65))
        tex = ok & (mag > np.percentile(mag[ok], 60))
        ft = far & tex
        uft = u[ft]
        q75, q25 = (np.percentile(uft, [75, 25]) if uft.size >= 20 else (np.nan, np.nan))
        um = med(uft)
        feats.append(np.array([um, med(v[ft]), med(u[far]), med(u[ft & (xs < W // 2)]), med(u[ft & (xs >= W // 2)]),
                               med(u[near & tex]), q75 - q25, ft.mean(), np.arctan(um / FPX) / DT if np.isfinite(um) else np.nan,
                               med(d[far]), med(u[f10 & tex])], np.float32))
        ts.append((i + 0.5) * DT)
    return np.array(ts, np.float32), np.stack(feats)


def main():
    D, OUT, LST = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    k, n, workers = int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
    OUT.mkdir(parents=True, exist_ok=True)
    ids = sorted(set(LST.read_text().split()))[k::n]
    paths = [(D / "train" / f"{c}.mp4") if (D / "train" / f"{c}.mp4").exists() else (D / "validation" / f"{c}.mp4") for c in ids]
    print(f"shard {k}/{n}: {len(ids)} clips", flush=True)
    t0 = time.time()
    with Pool(workers) as pool:
        res = []
        for i, r in enumerate(pool.imap(clip_feats, paths, chunksize=1)):
            res.append(r)
            if i % 25 == 0:
                print(f"  {i}/{len(ids)} {time.time() - t0:.0f}s", flush=True)
    lens = np.array([len(r[0]) for r in res])
    np.savez(OUT / f"shard_{k}.npz", clip_ids=np.array(ids), offsets=np.concatenate([[0], np.cumsum(lens)]),
             t=np.concatenate([r[0] for r in res]), D=np.concatenate([r[1] for r in res]))
    print(f"done shard {k}: {len(ids)} clips, {lens.sum()} pairs, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
