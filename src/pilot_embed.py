"""Backbone pilot: frozen DINOv3-L/16 and PE-core-L/14 descriptors on the same frames and band as A1 (src/a1_embed.py).

Frames: 0, 10, 20, ... decoded at 644x362, top 168 rows (as A1). PE-core gets 644x168 (multiple of 14); DINOv3 gets
the top-left 640x160 (multiple of 16). Both models run with dynamic image size (RoPE), bf16.
Per frame and model: pooled head output (CLS / attention pool, L2-normalised) and the mean of the patch tokens
(L2-normalised), fp16.
Output <out>/pilot_part{j:03d}.npz: clip_ids, offsets, frame_idx, dino_cls, dino_mean, pe_pool, pe_mean.
Usage: env/bin/python -u -I src/pilot_embed.py <data_dir> <clip_list.txt> <out_dir> <workers>
"""
import sys
import time
from pathlib import Path

import numpy as np
import timm
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a1_embed import Clips, _ident  # noqa: E402

PART, BATCH = 300, 128
MODELS = {"dino": ("vit_large_patch16_dinov3.lvd1689m", 640, 160), "pe": ("vit_pe_core_large_patch14_336.fb", 644, 168)}


def main():
    D, LST, OUT, workers = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
    OUT.mkdir(parents=True, exist_ok=True)
    ids = LST.read_text().split()
    paths = [D / "train" / f"{c}.mp4" if (D / "train" / f"{c}.mp4").exists() else D / "validation" / f"{c}.mp4"
             for c in ids]
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    models = {}
    for k, (name, w, h) in MODELS.items():
        m = timm.create_model(name, pretrained=True, num_classes=0, dynamic_img_size=True).eval().to(dev)
        cfg = m.pretrained_cfg
        mean = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1)
        std = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1)
        models[k] = (m, w, h, mean, std)
        print(k, name, "mean", cfg["mean"], "prefix tokens", m.num_prefix_tokens, flush=True)
    t0 = time.time()
    for j in range(0, len(paths), PART):
        fn = OUT / f"pilot_part{j // PART:03d}.npz"
        if fn.exists():
            continue
        dl = DataLoader(Clips(paths[j:j + PART]), batch_size=None, num_workers=workers, prefetch_factor=4,
                        collate_fn=_ident)
        cid_, offs, fidx = [], [0], []
        out = {k: [] for k in ("dino_cls", "dino_mean", "pe_pool", "pe_mean")}
        for cid, arr, idx, nframes in dl:
            cid_.append(cid); offs.append(offs[-1] + len(arr)); fidx.append(idx)
            acc = {k: [] for k in out}
            for b in range(0, len(arr), BATCH):
                x0 = torch.from_numpy(arr[b:b + BATCH]).to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255
                for k, (m, w, h, mean, std) in models.items():
                    x = ((x0[:, :, :h, :w] - mean) / std).contiguous()
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        f = m.forward_features(x)
                        pooled = m.forward_head(f, pre_logits=True)
                    pm = f[:, m.num_prefix_tokens:].float().mean(1)
                    nrm = torch.nn.functional.normalize
                    a, bb = ("dino_cls", "dino_mean") if k == "dino" else ("pe_pool", "pe_mean")
                    acc[a].append(nrm(pooled.float(), dim=-1).half().cpu())
                    acc[bb].append(nrm(pm, dim=-1).half().cpu())
            for k in out:
                out[k].append(torch.cat(acc[k]).numpy() if acc[k] else np.zeros((0, 1024), np.float16))
        np.savez(fn, clip_ids=np.array(cid_), offsets=np.array(offs, np.int64), frame_idx=np.concatenate(fidx),
                 **{k: np.concatenate(v) for k, v in out.items()})
        print(f"part {j // PART}: {len(cid_)} clips, {offs[-1]} frames, {time.time() - t0:.0f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
