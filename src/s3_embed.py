"""S3 (PLAN §11): frozen DINOv2 descriptors of the scenery band, sampled every STEP frames, for train + test clips.

Decode in CPU worker processes (full H.264 decode, keep every STEP-th frame, crop the top band, resize in libav-free
cv2), embed on GPU in the main process. Descriptor = [CLS, GeM(patch tokens)] -> L2-normalised, fp16.
Shard k of n over the sorted list of all clips (train + validation).

Output <out>/emb_<k>.npz: clip_ids (str), split (0 train / 1 test), offsets (n_clips+1), frame_idx (int32), desc (fp16),
n_frames (decoded frames per clip; test duration = (n_frames - 1) / 50)
Usage: env/bin/python -u -I src/s3_embed.py <data_dir> <out_dir> <k> <n> <workers> [step=25] [band=0.46]
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import av
import cv2
import numpy as np
import torch

W, H = 644, 168  # 46 x 12 patches of 14 px; aspect of a 1920 x 500 band
STEP, BAND = 25, 0.46


def grab(path):
    out, idx, n = [], [], 0
    try:
        with av.open(str(path)) as c:
            s = c.streams.video[0]
            s.thread_type = "NONE"
            for i, f in enumerate(c.decode(s)):
                n = i + 1
                if i % STEP:
                    continue
                a = f.to_ndarray(format="rgb24")
                a = a[: int(round(a.shape[0] * BAND))]
                out.append(cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA))
                idx.append(i)
    except Exception as e:
        print("ERR", path.name, e, flush=True)
    if not out:
        return np.zeros((0, H, W, 3), np.uint8), np.zeros(0, np.int32), n
    return np.stack(out), np.array(idx, np.int32), n


def init(step, band):
    global STEP, BAND
    STEP, BAND = step, band
    cv2.setNumThreads(1)


@torch.no_grad()
def embed(model, x, mean, std):
    x = torch.from_numpy(x).cuda(non_blocking=True).permute(0, 3, 1, 2).float().div_(255).sub_(mean).div_(std)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        o = model.forward_features(x)
    cls = o["x_norm_clstoken"].float()
    p = o["x_norm_patchtokens"].float().clamp(min=1e-6)
    gem = p.pow(3).mean(1).pow(1 / 3)
    d = torch.cat([torch.nn.functional.normalize(cls, dim=-1), torch.nn.functional.normalize(gem, dim=-1)], -1)
    return torch.nn.functional.normalize(d, dim=-1).half().cpu().numpy()


def main():
    D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
    k, n, workers = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    step = int(sys.argv[6]) if len(sys.argv) > 6 else STEP
    band = float(sys.argv[7]) if len(sys.argv) > 7 else BAND
    OUT.mkdir(parents=True, exist_ok=True)
    clips = sorted([(0, p) for p in (D / "train").glob("*.mp4")] + [(1, p) for p in (D / "validation").glob("*.mp4")],
                   key=lambda x: x[1].name)
    mine = clips[k::n]
    print(f"shard {k}/{n}: {len(mine)} clips, {workers} workers, step {step}, band {band}", flush=True)
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14").cuda().eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
    descs, fidx, lens, nfr = [], [], [], []
    t0 = time.time(); nf = 0
    with Pool(workers, initializer=init, initargs=(step, band)) as pool:
        for i, (fr, ix, ntot) in enumerate(pool.imap(grab, [p for _, p in mine], chunksize=2)):
            descs.append(embed(model, fr, mean, std) if len(fr) else np.zeros((0, 1536), np.float16))
            fidx.append(ix); lens.append(len(ix)); nfr.append(ntot); nf += len(ix)
            if i % 250 == 0:
                el = time.time() - t0
                print(f"  {i}/{len(mine)} clips, {nf} frames, {nf / el:.0f} kept frames/s, {el / 60:.1f} min", flush=True)
    np.savez(OUT / f"emb_{k}.npz", clip_ids=np.array([p.stem for _, p in mine]), split=np.array([s for s, _ in mine]),
             offsets=np.concatenate([[0], np.cumsum(lens)]), frame_idx=np.concatenate(fidx), desc=np.concatenate(descs),
             n_frames=np.array(nfr, np.int32))
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
