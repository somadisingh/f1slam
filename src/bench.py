"""P0.1 throughput benchmark on one A100: video decode (PyAV, CPU) and frame-encoder throughput (GPU).

Decode: 4 train clips; full decode to RGB 1080p, single-thread vs libav AUTO threads; and decode + libav
reformat to 644x362 (what a 5-fps embedding pipeline would request).
Encoder: timm DINOv2 ViT-B/14 and ViT-L/14 (lvd142m), bf16 autocast, batch 64, inputs: 224x224, 336x336 and
scenery-band crops 644x168, 896x224 (W x H; the band is the top ~45 % of the frame, aspect ~4:1).
Weights must already be in $HF_HOME (download on a CPU node with internet).
Usage: env/bin/python -u -I src/bench.py <data_dir>
"""
import sys
import time
from pathlib import Path

import av
import numpy as np
import torch

D = Path(sys.argv[1])
clips = sorted((D / "train").glob("*.mp4"))[:4]


def dec(path, threads, size=None):
    n, t0 = 0, time.time()
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        s.thread_type = threads
        for f in c.decode(s):
            if size:
                f.reformat(width=size[0], height=size[1], format="rgb24").to_ndarray()
            else:
                f.to_ndarray(format="rgb24")
            n += 1
    return n / (time.time() - t0)


for mode, size in (("NONE", None), ("AUTO", None), ("NONE", (644, 362)), ("AUTO", (644, 362))):
    fps = [dec(p, mode, size) for p in clips]
    print(f"decode threads={mode:4s} out={size or '1920x1080'}: {np.mean(fps):.0f} frames/s per process", flush=True)

import timm  # noqa: E402

dev = "cuda"
print(torch.cuda.get_device_name(0), flush=True)
for name in ("vit_base_patch14_dinov2.lvd142m", "vit_large_patch14_dinov2.lvd142m"):
    m = timm.create_model(name, pretrained=True, num_classes=0, dynamic_img_size=True).to(dev).eval()
    m = m.to(memory_format=torch.channels_last)
    for (w, h) in ((224, 224), (336, 336), (644, 168), (896, 224)):
        x = torch.randn(64, 3, h, w, device=dev).to(memory_format=torch.channels_last)
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(3):
                m(x)
            torch.cuda.synchronize(); t0 = time.time()
            for _ in range(10):
                m(x)
            torch.cuda.synchronize()
        ips = 640 / (time.time() - t0)
        print(f"{name:36s} {w}x{h}: {ips:7.0f} img/s  peak mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    del m
    torch.cuda.empty_cache()
print("BENCH_OK")
