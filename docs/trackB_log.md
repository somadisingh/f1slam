# Track B log (Preyansh)

Running notes on Track B work so both of us can see what's live. Newest first. LB numbers are in `docs/holdout_log.md`.

## Status (2026-12-01)

| Sub | What | LB |
|---|---|---|
| v3 (yours) | A1 REFINE=2 + audio geometry + pseudo-refine | 0.87686 |
| **v4a** | v3 with the 3,332 unseen-circuit rows replaced by whole-drive matching | **0.90625** (best) |
| v4b | v4a + seen span blended with audio distance (w = 0.6) | 0.90392 (worse, reverted) |
| v4c (built, not submitted) | v4a + per-clip refinement in drives (`REFINE=1 R_SD=15`); `output/sub/sub_v4c_drive_refine.csv`, md5 74f0efb8… | gate: folds +0.0006, holdout +0.0009 (below the +0.005 gate) |
| v4d (built, not submitted) | v4c + audio-shaped path points on seen rows (`analysis/path_audio.py`, W=0.7); `output/sub/sub_v4d_pathaudio.csv`, md5 b2535566… | holdout seen +0.0051 (CI90 +0.0038…+0.0062) → est-LB ≈ +0.0044 over v4c |

Goal: 0.92 public.

## 1. Whole-drive matching for the unseen circuits (`src/drive_match.py`) → v4a

The idea: many test clips come from the same continuous drive, so stitch them into long drives first, then fit each drive to a map once.

1. **Stitch.** Frame kNN on your A1 features (`a1_features_unseen_and_sim.npz`, MegaLoc PCA-512, cosine ≥ 0.80, K = 10) among the pooled clips. Each matched frame pair gives a relative offset between two clips, using distance driven from audio: `p_j − p_i = d_i(t_a) − d_j(t_b)`. Then robust per-pair median, connected components, and least squares for clip start positions, with outlier edges dropped.
   - Feasibility probe (`analysis/stitch_probe.py`): matches are 100 % same-circuit; |Δpos| median 4.5 m.
2. **Rigid fit per drive.** Yaw rate from the flow-feature HistGB (same recipe as `src/geo_match.py`) is compared against map curvature × audio speed, `yaw ~ N(κ_c(o + a·s)·v, 0.18²)`. All offsets are scored at once by FFT circular correlation, with scale `a ∈ [0.97, 1.03]`. Best circuit and offset per drive.
3. Clips in no drive (< 3 clips) fall back to `geo_res.pkl` fragment argmax.

**Simulation** (your two triples; yaw model and audio both trained without the triple's circuits):

| | v2 geo | v3 | drive |
|---|---|---|---|
| hungarian / singapore / british | 0.695 | – | 0.861 |
| japanese / canadian / bahrain | 0.682 | – | 0.843 |
| both (track-weighted, via `src/gate.py`) | 0.689 | 0.741 | 0.879 (folds) |

- Drive circuit choice is 100 % correct (62/62 drives) vs 78–93 % for geometry. In-drive start error median 11–16 m.
- **Test:** 3,323 of 3,332 clips sit in 21 drives. Counts: São Paulo 1,750 (organiser says 1,747), Miami 1,139, Dutch 443. 651 clips change circuit vs v3.
- Gate (`src/gate.py`, base v3): folds +0.0180 (CI +0.0173…+0.0186). The holdout look was invalid at first because the LOCO audio had no speeds for holdout laps; fixed in `src/audio_speed.py` (LOCO now also predicts the held-out circuits' holdout laps, never trains on them). Rerun pending.
- LB 0.90625 (+0.0294, more than the estimate).

## 2. Audio speed model (`src/audio_mel.py`, `src/audio_speed.py`)

Separate from your `src/audio_feats.py` / `src/speed_reg.py`; renamed to avoid the clash.

- **Input:** 128 log-mel at 50 Hz (aligned to telemetry). Model: dilated 1-D CNN predicting speed per 20 ms frame; L1 vs telemetry.
- **Distance error** (median): folds 5.8 m (1.5 %); holdout 4.4 m (1.1 %); leave-circuits-out (unseen circuits) larger, with bias about +3.5–4 m on the sim triples.
- **Outputs on Torch** under `/scratch/pa2753/f1/preds/audio_speed/`:
  - `test_speed.npz`: holdout + test, 3 seeds.
  - `speed_folds.npz`
  - `speed_loco{0,1}.npz`: the sim triples.
- **Warning: test audio runs long.** On seen-circuit test clips, audio distance ÷ A1 span has median **1.017** (|diff| median 14.4 m). On holdout it's 1.000 (7.7 m). So test audio has a domain shift, which is why v4b lost on LB despite +0.0035 on holdout. Don't blend raw audio distance into seen spans. Drive matching has a per-drive scale term that may absorb this; I'm checking the fitted scales now.

## 3. Other findings

- **Sim loss breakdown** (`analysis/sim_breakdown.py`): on unseen circuits the biggest loss was span (s_span ≈ 0.48 vs 0.86 seen). Fixing the circuit alone was worth only +0.06.
- **Seen span blend** (`analysis/audio_seen_blend.py`): OOF +0.0026, holdout +0.0035, LB −0.0023 (see the warning above).
- **Submission builder:** `analysis/build_v4.py` (v3 CSV + drive rows, optional `SPAN_W`).

## 4. Compute helpers

- `hpc/race_submit.sh cpu|gpu <sbatch>`: submits the same job under all 5 Torch accounts. The first to start wins and the rest are cancelled (`hpc/race_run.sh`).
- Sbatch files: `hpc/drive_match.sbatch` (MODE=sim|test), `hpc/audio_*.sbatch`, `hpc/stitch_probe.sbatch`.

## 5. Drive-matching variants and diagnostics (2026-12-01, night)

Sim = the two leave-3-circuits-out triples. Track-weighted score over the 6 circuits; the LOCO audio now also covers holdout laps (`preds/audio_speed_ho`).

| Variant (`src/drive_match.py` env) | Sim score | s_start | s_span | e_start med | e_span med |
|---|---|---|---|---|---|
| v4a setup (`preds/drive_ho`) | 0.8799 | 0.842 | 0.779 | 12.1 m | 9.9 m |
| wider drive scale ±6 % (`SCALE_RANGE=0.06 SCALE_STEP=0.005`) | 0.8722 | 0.829 | 0.742 | 13.3 m | 11.4 m |
| per-clip refinement, `REFINE=1 R_SD=15` | **0.8846** | 0.847 | 0.786 | 12.0 m | 9.5 m |
| per-clip refinement, `REFINE=1 R_SD=30` | 0.8840 | 0.846 | 0.785 | 12.1 m | 9.5 m |

- **Per-clip refinement** (`refine_clip`): each clip gets a shift (±40 m) and scale (0.95–1.05) from its own yaw fit, with Gaussian priors (15 m, 0.02) toward the drive placement. +0.005 on the unseen sim ≈ **+0.0006 LB** (unseen is 3/23 of the LB). Small but positive.
- **Wider scale grid hurts.** Keep ±3 %. On test the fitted scales spread over 0.94–1.06 with no cluster, so the +1.7 % test audio bias isn't a clean per-drive offset.
- **Test drives look like sim drives** (`MODE=diag`, output `preds/drive_diag/diag_*.csv`):
  - Circuit margins are in the thousands of log-likelihood. Yaw-fit gain per sample: 0.8–3.9 on test vs 0.7–3.9 in sim.
  - Only Dutch drive 9 (110 clips) looks shaky: lowest gain (0.77), and 24 % of its clips prefer a shift > 40 m (sim max 4 %).
- **Open-set split is clean.** `openset_test.csv` med_top1 is bimodal: 3,332 flagged clips sit at 0.27–0.50, the rest at 0.55–0.95, and only 4 seen clips fall in 0.55–0.60. So no unseen clips are hiding in the seen rows.
- **Implication for 0.92.** v3→v4a LB gain (+0.0294) means the unseen-test score went up ≈ +0.22. If seen test = OOF 0.9236, unseen test ≈ 0.80. If seen test is lower (≈0.91, plausible given the test audio shift), unseen test ≈ 0.88, matching sim. Either way, 0.92 now needs the **seen** circuits to improve, not just the unseen ones.

## 6. Seen circuits: path points from audio (2026-12-01)

- **Where seen OOF loses score** (v3 A1 eval_oof, 13,066 clips): s_path 0.915 (loss 0.043), s_span 0.860 (loss 0.021), s_start 0.935 (loss 0.016). Path is the biggest.
- **Probe (5,000 seen OOF clips, telemetry truth):** map xy at the *true* per-frame fractions gives s_path 0.984, so the map isn't the limit; A1's along-track spacing is. Even with true fs/fe, a linear time→fraction gives only 0.781. Using the audio distance profile D(t)/D(T) gives 0.926.
- **Method** (`analysis/path_audio.py`): project A1's six xy onto the map → fractions fa; least-squares fit fa ≈ c0 + c1·prof (prof = audio distance shape, so the audio scale bias cancels); final = 0.7·fit + 0.3·fa. Skip a row if the shapes disagree (|span ratio − 1| > 0.15; none skipped). Only x1..y6 change.
- **Holdout** (v3 holdout.parquet, final audio model): 0.9217 → 0.9268 (+0.0051, lap-bootstrap CI90 +0.0038…+0.0062). W=0.5 gives +0.0042, W=1.0 +0.0050. Gains are largest on Azerbaijan, Monaco, Qatar, Singapore and Canadian (+0.012…0.016); no track loses more than −0.0016.
- **Test:** shape-deviation median 0.004 (holdout 0.003), so the test audio shift doesn't show up in the shape.

## Next

1. Check the per-drive fitted scales on test (does the +1.7 % audio bias get absorbed?).
2. Per-clip refinement inside each drive: small offset and scale per clip, fitted to yaw with the stitch constraints.
3. Gate the next candidate with the fixed holdout look before using a submission.
