# F1-SLAM (CS-GY 6643, Fall 2026)

Kaggle: https://www.kaggle.com/competitions/f-1-slam-cs-gy-6643-fall26

From a 5–15 s F1 onboard clip, predict the circuit, where on the lap the clip starts and ends, and the six path
points the car drove through. Data: `pxndey/csgy6643-p5` on Hugging Face (288 GB of video, kept on the NYU burst HPC
under `/scratch/ss20288/f1/data`, never in this repo).

Final submission: `sub_v5o.csv` (md5 `591cd4ca…`), public LB 0.92169. The history of every approach we tried, kept or
dropped, is in `docs/trackB_log.md` (the build log) and `docs/holdout_log.md` (the holdout scores).

## Pipeline

Test clips come in three kinds, handled separately and joined by `src/assemble.py`:

- **Exact-footage clips (638).** Their video is part of a train clip. The labels are copied from that train clip
  (`inputs/exact_footage_638.csv`), and `src/exact_xy.py` replaces the six path points with the lap's own telemetry xy.
- **Unseen circuits (3,332 clips: Dutch, Miami, São Paulo).** No train video exists for these circuits. Their rows
  are a frozen input, `inputs/unseen_rows_v4m.csv`, produced on the Torch cluster by geometry/audio map-matching.
  That code is not in this branch; see `docs/trackB_log.md` and the `backup` branch.
- **Seen circuits (the rest).** These go through the chain below:

| Stage | Script | What it does |
|---|---|---|
| A1 retrieval | `a1_embed` → `a1_pca`, `pe_embed` → `fuse_pe` → `a1_knn` | Per-frame MegaLoc (PCA-512) + PE-core descriptors, kNN over other-fold train frames (GPU) |
| A1 localisation | `a1_hmm` → `chain_a1` → `a1_rows` | HMM over lap position per clip, then chained across clips that share footage; rows for OOF, holdout and test |
| Path shaping | `path_audio` | Six path points (and ends) spaced by the audio speed profile's shape |
| Frame alignment | `frame_align` | Thumbnail NCC against other laps' frames at the start and end (2, 1 and 4 s windows) |
| Stacker | `end_stack` | Gradient boosting on the residual along-track errors of start, end and path points |
| Anchors | `anchor_seen` | Partial train-footage frame matches pin start and end where they exist |
| Telemetry shape | `path_shape` | Six points replaced by the donor-lap median shape at the same fractions |
| Submission | `assemble`, `exact_xy` | Joins the three kinds, fixes lap-seam crossings, copies exact-footage xy |

The anchor rows were fitted once, on the base stacker's rows (v5m), and the final build reuses them. They are shipped as
`inputs/anchor_rows_v5m.csv`; `RECOMPUTE_ANCHORS=1 bash run.sh` rebuilds them (base stacker + `anchor_seen`).

## Run

`run.sh` runs everything from the A1 kNN output to `sub_v5o.csv` on CPU (one 24-core node, under an hour when the
frame alignment is cached). Each stage skips when its output exists, so a rerun resumes.

```bash
DATA=/scratch/ss20288/f1/data CACHE=/path/to/cache OUT=/path/to/out PY=/scratch/ss20288/f1/env/bin/python bash run.sh
```

`CACHE` holds the GPU and long-running outputs:

| Path in `CACHE` | Made by |
|---|---|
| `emb/a1_frames.npz`, `emb/a1_knn_emb.npz` | `a1_embed`, `a1_pca`, `pe_embed`, `fuse_pe`, `a1_knn` (GPU) |
| `pairs_same.csv` | `frame_index` → `overlap_match` (clips that share footage) |
| `test_overlap_labels.csv` | `overlap_labels` (labels copied for test clips with a train-footage partner) |
| `speed_folds.npz`, `test_speed.npz` | `audio_mel` → `audio_speed` (audio speed regressor: fold OOF; holdout + test) |
| `audio_adapt_test_speed.npz` | `audio_adapt` (test-adapted audio speed, used by the anchors) |
| `thumbs/{train,test}/<clip>.npy` | `thumbs` (96x24 frame thumbnails) |
| `sift/sift_ends`, `sift/sift_ends_v5m` | `sift_ends` (SIFT end matches; second dir re-centred on the fused-A1 rows); release `sift-ends-v5n` |
| `align/align_seg{2,1,4}` (optional) | `frame_align`; `run.sh` computes it when absent (180 CPU tasks) |

Every script's docstring gives its usage. The files in `inputs/` are frozen outputs of earlier steps:
`exact_footage_638.csv` and `overlap_detect.csv` from `overlap_detect`, `anchor_rows_v5m.csv` from `anchor_seen`, and
the unseen rows described above.
`splits/folds.csv` is the shared CV split from `make_folds` (1,908 laps, 5 group folds and a frozen holdout,
`fold = -1`).

### Reproducibility

`run.sh` was rerun on burst from the cached features and reproduces the submitted `sub_v5o.csv` byte for byte
(md5 `591cd4ca…`); the intermediate v5n is exact too (`7dd9321f…`). Every stage checks out against the files of the
original builds: A1 HMM and chains, A1 rows, path_audio, frame_align on sampled tasks, the base and final stackers,
v5l and v5m (`docs/trackB_log.md` §34).

Two things are not bit-exact:
- **GPU embeddings.** These are why the cache starts after them.
- **Anchor frame matches.** `anchor_seen` with this code gives 514 anchored rows against the original 519; the same
  count came out on Torch. Fitted on the original anchor frames, the same code reproduces the original rows exactly,
  which is why those rows are shipped.

## Layout

| Path | Contents |
|---|---|
| `run.sh` | Seen-circuit pipeline driver, cached features → `sub_v5o.csv` |
| `src/` | Pipeline code; `metric.py` re-implements the official metric, `submission.py` validates submissions |
| `inputs/` | Frozen inputs (exact-footage labels, overlap scores, anchor rows, unseen-circuit rows) |
| `splits/folds.csv` | CV split |
| `docs/` | Build log and holdout log |
