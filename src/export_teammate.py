"""Bundle Track-B inputs for the teammate (unseen-circuit work).

Writes <out>/:
  a1_features_unseen_and_sim.npz -- per-frame A1 retrieval features (MegaLoc -> PCA-512, L2-normalised, fp16) at 5 fps
      for (a) the 3,332 test clips flagged as unseen circuits and (b) all train clips of the 6 circuits used as
      simulated unseen circuits (hungarian, singapore, british, japanese, canadian, bahrain).
      Keys: clip_ids, split (0 train / 1 test), n_frames, offsets (rows per clip), frame_idx (video frame index,
      50 fps; t = frame_idx / 50 s), emb (N x 512 fp16), frame_track (track index into submission.TRACKS, -1 test),
      frame_frac (telemetry track_fraction for train frames, nan for test), pca_mean, pca_comp (8448 -> 512).
  unseen_groups.csv, sim_groups_0.csv, sim_groups_1.csv, openset_test.csv, geo_res.pkl, geo_test_assigned.csv,
  geo_test_refined.csv, flow_train_shard_0.npz, flow_geo_shard_0.npz, README.md
Usage: env/bin/python -u -I src/export_teammate.py <root> <out_dir>
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
SIM = ["2025_hungarian", "2025_singapore", "2025_british", "2025_japanese", "2025_canadian", "2025_bahrain"]
z = np.load(R / "work/a1_megaloc/a1_frames.npz")
ids, off = z["clip_ids"], z["offsets"]
os_ = pd.read_csv(R / "work/openset/openset_test.csv")
tr = pd.read_csv(R / "data/train.csv").set_index("clip_id").track
keep = set(os_.clip_id[os_.unseen]) | set(tr.index[tr.isin(SIM)])
sel = np.array([i for i, c in enumerate(ids) if c in keep])
rows = np.concatenate([np.arange(off[i], off[i + 1]) for i in sel])
lens = off[sel + 1] - off[sel]
np.savez(OUT / "a1_features_unseen_and_sim.npz", clip_ids=ids[sel], split=z["split"][sel], n_frames=z["n_frames"][sel],
         offsets=np.r_[0, np.cumsum(lens)], frame_idx=z["frame_idx"][rows], emb=z["emb"][rows],
         frame_track=z["frame_track"][rows], frame_frac=z["frame_frac"][rows], pca_mean=z["pca_mean"],
         pca_comp=z["pca_comp"].astype(np.float16))
print(f"features: {len(sel)} clips ({int(z['split'][sel].sum())} test), {len(rows)} frames", flush=True)
for src, dst in [("work/openset/unseen_groups.csv", "unseen_groups.csv"), ("work/openset/sim_groups_0.csv", "sim_groups_0.csv"),
                 ("work/openset/sim_groups_1.csv", "sim_groups_1.csv"), ("work/openset/openset_test.csv", "openset_test.csv"),
                 ("work/geo/geo_res.pkl", "geo_res.pkl"), ("work/geo/geo_test_assigned.csv", "geo_test_assigned.csv"),
                 ("work/geo/geo_test_refined.csv", "geo_test_refined.csv"),
                 ("work/flow_train/shard_0.npz", "flow_train_shard_0.npz"), ("work/flow_geo/shard_0.npz", "flow_geo_shard_0.npz")]:
    shutil.copy(R / src, OUT / dst)
(OUT / "README.md").write_text("""# Track-B bundle (unseen circuits), 2026-12-01

Repo code: github.com/somadisingh/f1slam (src/). Track ids: src/submission.py TRACKS (23, NFC).

| file | what | produced by |
|---|---|---|
| a1_features_unseen_and_sim.npz | per-frame MegaLoc PCA-512 features at 5 fps for the 3,332 flagged test clips + all train clips of the 6 simulation circuits (with telemetry fraction per train frame) | src/a1_embed.py, src/a1_pca.py |
| openset_test.csv | per test clip: med_top1 (median top-1 kNN similarity to train), unseen flag (threshold 0.49) | src/openset.py |
| unseen_groups.csv | flagged test clips -> fragment id (place-recognition components; 19 fragments) | src/unseen_cluster.py |
| sim_groups_0/1.csv | same grouping for simulation triples (hungarian/singapore/british; japanese/canadian/bahrain) | src/unseen_cluster.py |
| geo_res.pkl | dict clip_id -> {circuit: {ll, fs, fe, f6}} geometry-HMM result per candidate circuit (test: dutch/miami/são_paulo; sim: its triple) | src/geo_match.py |
| geo_test_assigned.csv | final fragment->circuit assignment + predictions for the flagged test clips (in LB 0.87327 submission) | src/geo_assign.py |
| geo_test_refined.csv | same after 2 rounds of pseudo-label kNN self-refinement (sim +0.03; not yet submitted) | src/pseudo_refine.py |
| flow_train_shard_0.npz | Farneback flow-grid features (9x16 cells x (dx,dy) = 288, fp16) every 0.2 s for 2,000 train clips (100/circuit); keys clip_ids, split, offsets, t (s), F | src/flow_feats.py |
| flow_geo_shard_0.npz | same for the 3,332 flagged test clips + all clips of the 6 simulation circuits | src/flow_feats.py |

Yaw-rate regressor: HistGradientBoosting on F -> (heading(t+0.1)-heading(t-0.1))/0.2, leave-circuits-out corr 0.855 (src/motion_reg.py).
Simulated unseen score (fragment-level, 2 triples): 0.693 / 0.693; LB v2 implies ~0.58 on the real unseen circuits.
""")
for p in sorted(OUT.iterdir()):
    print(f"  {p.name}: {p.stat().st_size / 1e6:.1f} MB", flush=True)
