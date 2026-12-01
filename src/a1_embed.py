"""A1: MegaLoc place-recognition descriptors for every clip (train + test) at 5 fps on the scenery band.

Frame sampling: frames 0, 10, 20, ... (50 fps video -> 5 fps); frame i <-> telemetry sample i (t = i / 50 s).
Crop: libav reformats the full 1920x1080 frame to 644x362 RGB, keep the top 168 rows (top 46 % of the image:
sky, horizon, trackside; the cockpit/helmet fill the lower ~55 %). 644x168 is a multiple of 14 (DINOv2 patch).
Per frame we store
  desc : MegaLoc global descriptor (8448-d, L2-normalised, fp16)
  cls  : DINOv2-B CLS token from the same forward pass (768-d, fp16) -- a free second descriptor
Shard k of n over the sorted list of all clips; written in parts of PART clips so a restarted job resumes.
Output: <out>/shard{k}_part{j:03d}.npz with clip_ids, split (0 train / 1 test), n_frames (decoded frames per clip),
offsets (into the sampled rows), frame_idx (int32), desc, cls.
Usage: env/bin/python -u -I src/a1_embed.py <data_dir> <out_dir> <k> <n> <workers> [max_clips]
"""
import os
import sys
import time
from pathlib import Path

import av
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

STEP, W, H, BAND, PART, BATCH = 10, 644, 362, 168, 400, 128
STALE = 900  # s; a part takes ~2 min on one A100
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _ident(x):  # keep numpy arrays (the default collate would convert them to tensors)
    return x


class Clips(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        frames, idx, n = [], [], 0
        try:
            with av.open(str(self.paths[i])) as c:
                s = c.streams.video[0]
                s.thread_type = "NONE"
                for f in c.decode(s):
                    if n % STEP == 0:
                        frames.append(f.reformat(width=W, height=H, format="rgb24").to_ndarray()[:BAND])
                        idx.append(n)
                    n += 1
        except Exception as e:
            print("ERR", self.paths[i].name, e, flush=True)
        arr = np.stack(frames) if frames else np.zeros((0, BAND, W, 3), np.uint8)
        return self.paths[i].stem, arr, np.array(idx, np.int32), n


def main():
    D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
    k, n, workers = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    max_clips = int(sys.argv[6]) if len(sys.argv) > 6 else None
    OUT.mkdir(parents=True, exist_ok=True)
    allclips = sorted([(0, p) for p in (D / "train").glob("*.mp4")] + [(1, p) for p in (D / "validation").glob("*.mp4")],
                      key=lambda x: x[1].name)
    # ALL=1: work-queue mode -- loop over every shard starting at k (k, k+1, ... mod n); a part is claimed with an
    # O_EXCL lock file so concurrent jobs on other nodes take different parts; claims older than STALE s are ignored
    shards = [(k + i) % n for i in range(n)] if os.environ.get("ALL") == "1" else [k]
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = "cuda"
    model = torch.hub.load(str(Path(torch.hub.get_dir()) / "gmberton_MegaLoc_main"), "get_trained_model",
                           source="local").eval().to(dev).to(memory_format=torch.channels_last)
    mean, std = MEAN.to(dev), STD.to(dev)
    t0, nf_total = time.time(), 0
    tasks = []
    for kk in shards:
        clips = allclips[kk::n][:max_clips]
        parts = [clips[j:j + PART] for j in range(0, len(clips), PART)]
        order = range(len(parts) - 1, -1, -1) if os.environ.get("REVERSE") == "1" else range(len(parts))
        tasks += [(kk, j, len(parts), parts[j]) for j in order]
    print(f"shards {shards}: {len(tasks)} parts, {workers} decode workers", flush=True)
    for kk, j, nparts, part in tasks:
        split_of = {p.stem: s for s, p in part}
        fn = OUT / f"shard{kk}_part{j:03d}.npz"
        if fn.exists():
            continue
        lock = OUT / f".lock_shard{kk}_part{j:03d}"
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
        except FileExistsError:
            if time.time() - lock.stat().st_mtime < STALE:
                continue  # another job is on it
            lock.touch()
        dl = DataLoader(Clips([p for _, p in part]), batch_size=None, num_workers=workers, prefetch_factor=4,
                        collate_fn=_ident,
                        persistent_workers=False)
        ids, nfr, offs, fidx, descs, clss = [], [], [0], [], [], []
        for cid, arr, idx, nframes in dl:
            dsc, cl = [], []
            for b in range(0, len(arr), BATCH):
                x = torch.from_numpy(arr[b:b + BATCH]).to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255
                x = ((x - mean) / std).contiguous(memory_format=torch.channels_last)
                with torch.no_grad():
                    with torch.autocast("cuda", dtype=torch.bfloat16):  # backbone in bf16
                        feats = model.backbone(x)
                    feats = (feats[0].float(), feats[1].float())  # Sinkhorn aggregation in fp32
                    d = model.aggregator(feats)
                dsc.append(torch.nn.functional.normalize(d.float(), dim=-1).half().cpu())
                cl.append(feats[1].float().half().cpu())
            ids.append(cid)
            nfr.append(nframes)
            offs.append(offs[-1] + len(arr))
            fidx.append(idx)
            descs.append(torch.cat(dsc).numpy() if dsc else np.zeros((0, 8448), np.float16))
            clss.append(torch.cat(cl).numpy() if cl else np.zeros((0, 768), np.float16))
        tmp = OUT / f".shard{kk}_part{j:03d}.{os.getpid()}.npz"
        np.savez(tmp, clip_ids=np.array(ids), split=np.array([split_of[c] for c in ids], np.int8),
                 n_frames=np.array(nfr, np.int32), offsets=np.array(offs, np.int64), frame_idx=np.concatenate(fidx),
                 desc=np.concatenate(descs), cls=np.concatenate(clss))
        os.replace(tmp, fn)  # atomic: a concurrent job never sees a half-written part
        lock.unlink(missing_ok=True)
        nf_total += sum(nfr)
        el = time.time() - t0
        print(f"  shard {kk} part {j + 1}/{nparts} saved: {offs[-1]} sampled frames; {nf_total / el:.0f} decoded frames/s; "
              f"{el / 60:.1f} min", flush=True)
    print(f"done (shards {shards}) in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
