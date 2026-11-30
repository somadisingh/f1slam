# P0.1 Throughput (measured 2026-11-30, job 48841, NVIDIA A100-SXM4-40GB, driver 610.43, 12 CPUs)

Script: `src/bench.py`, sbatch `hpc/bench.sbatch` (account cs_gy_9223_int3-2026fa, partition c12m85-a100-1).

## Video decode (PyAV 19 / libav, CPU on the GPU node; 4 train clips, 1080p H.264 Constrained Baseline)

| Threads | Output | frames/s per process |
|---|---|---|
| NONE (1 thread) | 1920x1080 RGB | 318 |
| AUTO (libav threads) | 1920x1080 RGB | 1,182 |
| NONE | 644x362 RGB (libav swscale) | 289 |
| AUTO | 644x362 RGB | 815 |

Frame indexer (`src/frame_index.py`, 22 single-thread workers on an n2c48m24 node, gray 128x72): 5,000–6,000 frames/s per node.

## Frame encoders (timm DINOv2, bf16 autocast, batch 64, channels_last, images/s)

| Model | 224x224 | 336x336 | 644x168 band | 896x224 band | peak mem |
|---|---|---|---|---|---|
| ViT-B/14 | 2,292 | 1,112 | 1,154 | 591 | ≤ 2.0 GiB |
| ViT-L/14 | 838 | 380 | 391 | 201 | ≤ 3.3 GiB |

## Implications

- Corpus: 11.2 M frames (6.7 M train + 4.5 M test). At 5 fps that is 1.12 M frames:
  ViT-B band ≈ 16 GPU-min, ViT-L band ≈ 48 GPU-min. Embedding is cheap; **decode dominates**.
- Full decode of 11.2 M frames: ~1 h on one 12-CPU GPU node with libav threads (≈ 3 processes × ~1,000 fps),
  or ~10 min across 4 CPU nodes. Plan: decode once on CPU nodes, cache frames/bands as uint8 at 5 fps
  (≈ 1.12 M × 644×168×3 B ≈ 360 GB raw — too big; cache JPEG at q90 ≈ 30 KB → ~34 GB) or embed on the fly
  inside the GPU job with 3 decode workers.
- Motion models need all 50 fps or 25 fps at low resolution: decode + optical flow cost to be measured in B1.
- Memory is not a constraint for frozen encoders (≤ 3.3 GiB at batch 64).
