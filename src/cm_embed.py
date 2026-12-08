"""CliqueMining descriptors (DINOv2-B/14 + SALAD, 8448-d; Izquierdo & Civera, ECCV 2024, github.com/serizba/cliquemining,
trained on GSV-Cities + MSLS) on the same frames and band as A1 (src/a1_embed.py): frames 0, 10, 20, ... at 644x362,
top 168 rows (644x168 = 46x12 patches), ImageNet mean/std (as SALAD / A1).

Built without pytorch_lightning from the repo's own modules: DINOv2(num_trainable_blocks=4, norm_layer=True,
return_token=True) + SALAD(768, 64, 128, 256); the hub ViT comes from the local torch.hub cache (weights are overwritten
by the checkpoint). Checkpoint: a plain state dict or a Lightning ckpt ({'state_dict': ...}).
Output <out>/cm_part{j:03d}.npz: clip_ids, offsets, frame_idx, cm (fp16, L2-normalised).
Usage: env/bin/python -u -I src/cm_embed.py <data_dir> <clip_list.txt> <out_dir> <workers> <repo_dir> <ckpt> <dinov2_hub_dir>
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a1_embed import MEAN, STD, Clips, _ident  # noqa: E402

PART, BATCH = int(os.environ.get("CM_PART", 300)), 128
DEV = "cuda" if torch.cuda.is_available() else "cpu"  # CPU fallback: fp32, slower


class CM(torch.nn.Module):
    def __init__(self, repo, hub_dir):
        super().__init__()
        sys.path.insert(0, str(repo))
        _load = torch.hub.load
        torch.hub.load = lambda r, name, *a, **k: _load(str(hub_dir), name, source="local", pretrained=False)
        from models.aggregators.salad import SALAD
        from models.backbones.dinov2 import DINOv2
        self.backbone = DINOv2("dinov2_vitb14", num_trainable_blocks=4, norm_layer=True, return_token=True)
        torch.hub.load = _load
        self.aggregator = SALAD(num_channels=768, num_clusters=64, cluster_dim=128, token_dim=256)

    def forward(self, x):
        return self.aggregator(self.backbone(x))


def load(repo, ckpt, hub_dir, dev):
    m = CM(repo, hub_dir)
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = sd.get("state_dict", sd)
    sd = {k: v for k, v in sd.items() if k.startswith(("backbone.", "aggregator."))}
    print(m.load_state_dict(sd, strict=True), flush=True)
    return m.eval().to(dev)


def main():
    D, LST, OUT, workers = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
    repo, ckpt, hub_dir = sys.argv[5], sys.argv[6], sys.argv[7]
    OUT.mkdir(parents=True, exist_ok=True)
    ids = LST.read_text().split()
    paths = [D / "train" / f"{c}.mp4" if (D / "train" / f"{c}.mp4").exists() else D / "validation" / f"{c}.mp4"
             for c in ids]
    dev = DEV
    torch.backends.cuda.matmul.allow_tf32 = True
    m = load(repo, ckpt, hub_dir, dev)
    mean, std = MEAN.to(dev), STD.to(dev)
    t0 = time.time()
    for j in range(0, len(paths), PART):
        fn = OUT / f"cm_part{j // PART:03d}.npz"
        if fn.exists():
            continue
        dl = DataLoader(Clips(paths[j:j + PART]), batch_size=None, num_workers=workers, prefetch_factor=4,
                        collate_fn=_ident)
        cid_, offs, fidx, out = [], [0], [], []
        for cid, arr, idx, nframes in dl:
            cid_.append(cid); offs.append(offs[-1] + len(arr)); fidx.append(idx)
            for b in range(0, len(arr), BATCH):
                x = torch.from_numpy(arr[b:b + BATCH]).to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255
                x = ((x - mean) / std).contiguous()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                    out.append(torch.nn.functional.normalize(m(x).float(), dim=-1).half().cpu())
        np.savez(fn, clip_ids=np.array(cid_), offsets=np.array(offs, np.int64), frame_idx=np.concatenate(fidx),
                 cm=torch.cat(out).numpy() if out else np.zeros((0, 8448), np.float16))
        print(f"part {j // PART}: {len(cid_)} clips, {offs[-1]} frames, {time.time() - t0:.0f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 4:  # smoke: <repo> <ckpt> <hub_dir> -> load on CPU, run one random batch
        m = load(sys.argv[1], sys.argv[2], sys.argv[3], "cpu")
        print(m(torch.randn(2, 3, 168, 644)).shape)
    else:
        main()
