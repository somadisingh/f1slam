"""PE-core-L/14 descriptors for every clip (train + test), to fuse with MegaLoc in A1 (pilot: src/pilot_eval.py).

Same frames and band as src/a1_embed.py (frames 0, 10, 20, ...; 644x362, top 168 rows). Per frame: the model's pooled
head output (attention pool), L2-normalised, fp16. Work queue: parts of PART clips over the sorted clip list; a part
is claimed with an O_EXCL lock file (claims older than STALE s are retaken) and written atomically, so any number of
processes on any nodes can run at once and a restarted job resumes.
Output <out>/pe_part{j:03d}.npz: clip_ids, offsets, frame_idx, pe_pool.
Usage: env/bin/python -u -I src/pe_embed.py <data_dir> <out_dir> <workers> [start_part]
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import timm
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a1_embed import Clips, _ident  # noqa: E402

PART, BATCH, STALE = 200, 128, 1200
NAME, W, H = "vit_pe_core_large_patch14_336.fb", 644, 168


def main():
    D, OUT, workers = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    start = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    OUT.mkdir(parents=True, exist_ok=True)
    paths = sorted(list((D / "train").glob("*.mp4")) + list((D / "validation").glob("*.mp4")), key=lambda p: p.name)
    parts = [paths[j:j + PART] for j in range(0, len(paths), PART)]
    order = [(start + i) % len(parts) for i in range(len(parts))]
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    m = timm.create_model(NAME, pretrained=True, num_classes=0, dynamic_img_size=True).eval().to(dev)
    mean = torch.tensor(m.pretrained_cfg["mean"], device=dev).view(1, 3, 1, 1)
    std = torch.tensor(m.pretrained_cfg["std"], device=dev).view(1, 3, 1, 1)
    print(f"{len(paths)} clips, {len(parts)} parts, start {start}", flush=True)
    t0, done = time.time(), 0
    for j in order:
        fn = OUT / f"pe_part{j:03d}.npz"
        if fn.exists():
            continue
        lock = OUT / f".lock_pe{j:03d}"
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            if time.time() - lock.stat().st_mtime < STALE:
                continue
            lock.touch()
        dl = DataLoader(Clips(parts[j]), batch_size=None, num_workers=workers, prefetch_factor=4, collate_fn=_ident)
        ids, offs, fidx, emb = [], [0], [], []
        for cid, arr, idx, nframes in dl:
            ids.append(cid); offs.append(offs[-1] + len(arr)); fidx.append(idx)
            acc = []
            for b in range(0, len(arr), BATCH):
                x = torch.from_numpy(arr[b:b + BATCH]).to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255
                x = ((x[:, :, :H, :W] - mean) / std).contiguous()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    p = m.forward_head(m.forward_features(x), pre_logits=True)
                acc.append(torch.nn.functional.normalize(p.float(), dim=-1).half().cpu())
            emb.append(torch.cat(acc).numpy() if acc else np.zeros((0, 1024), np.float16))
        tmp = OUT / f".pe_part{j:03d}.{os.getpid()}.npz"
        np.savez(tmp, clip_ids=np.array(ids), offsets=np.array(offs, np.int64), frame_idx=np.concatenate(fidx),
                 pe_pool=np.concatenate(emb))
        os.replace(tmp, fn)
        done += 1
        print(f"part {j}: {len(ids)} clips, {offs[-1]} frames, {time.time() - t0:.0f}s ({done} done here)", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
