# Track B log (Preyansh)

Running notes on Track B work so both of us can see what's live. Newest first. LB numbers are in `docs/holdout_log.md`.

## Status (2026-12-01)

| Sub | What | LB |
|---|---|---|
| v3 (yours) | A1 REFINE=2 + audio geometry + pseudo-refine | 0.87686 |
| v4a | v3 with the 3,332 unseen-circuit rows replaced by whole-drive matching | 0.90625 |
| v4b | v4a + seen span blended with audio distance (w = 0.6) | 0.90392 (worse, reverted) |
| v4c (built, not submitted) | v4a + per-clip refinement in drives (`REFINE=1 R_SD=15`); `output/sub/sub_v4c_drive_refine.csv`, md5 74f0efb8… | gate: folds +0.0006, holdout +0.0009 (below the +0.005 gate) |
| v4d (built, not submitted) | v4c + audio-shaped path points on seen rows (`analysis/path_audio.py`, W=0.7); `output/sub/sub_v4d_pathaudio.csv`, md5 b2535566… | holdout seen +0.0051 (CI90 +0.0038…+0.0062) → est-LB ≈ +0.0044 over v4c |
| v4e (built) | v4c + audio-shaped path points **and** start/end refit on seen rows (`FSFE=1 WF=0.5 W=0.7`); `output/sub/sub_v4e_pathaudio_ends.csv`, md5 67aa5161… | **gate passes**: folds est-LB +0.0069 over v4a (seen CI95 +0.0080…+0.0087), holdout +0.0059 → expected LB ≈ 0.912 |
| v4f (built; superseded by v4g) | v4e + unseen rows from pseudo-label kNN refinement on top of the drives (`src/drive_refine.py`, `aud12_fit`, 2 rounds, w = 1); `output/sub/sub_v4f_unseen_pseudo.csv`, md5 9921eae8… | gate passes: folds est-LB +0.0078 over v4a (v4e +0.0069, unseen sim +0.0071 × 3/23); with test-like audio noise the unseen gain is +0.0143 (× 3/23 = +0.0019) → expected LB ≈ 0.913 |
| v4g (built; superseded by v4h) | v4f + residual end stacker on seen rows (§13: alignment, median-speed-profile and audio-shape features; corrects fs, fe and the six path points) + 638 exact-footage test rows kept at their copied labels; `output/sub/sub_v4g_endstack.csv`, md5 10457633… | gate passes: folds seen +0.0067 (CI95 +0.0062…+0.0072) → est-LB +0.0058 over v4f; holdout +0.0066 → expected LB ≈ 0.919 |
| v4h (built; superseded by v4h_ts) | v4g's stacker with three frame-alignment runs (1 / 2 / 4 s windows) as features, tuned HGB, median speed profile without holdout laps; exact-footage rows kept; `output/sub/sub_v4h_endstack3.csv`, md5 3fb9b612… | gate passes: folds seen +0.0074 (CI95 +0.0068…+0.0080) → est-LB +0.0064 over v4f; holdout +0.0078 → expected LB ≈ 0.920 |
| v4h_ts (built; superseded by v4j) | v4h seen rows + unseen rows rebuilt with test audio ×1/1.0225 (§14: test-only laps read +2.25 % long; `TEST_SCALE=0.978`, `preds/drive_pr_ts`); `output/sub/sub_v4h_ts.csv`, md5 2831ab91… | seen part = v4h (folds est-LB +0.0064 over v4f). Unseen correction backed by seen-test leave-one-track-out (|audio − span| 15.9 → 14.7 m) and the bias sim (a +2.25 % bias costs 0.0073 unseen); est. +0.0009 LB, not sim-gateable → expected LB ≈ 0.921 |
| v4j (built; superseded by v4k) | v4h_ts + unseen rows corrected by the unseen residual stacker (§15: unseen rows sit 8–10 m behind truth because the yaw model lags; HGB trained on the simulated triples, ends + path points, a = 0.75); `output/sub/sub_v4j_unseenstack.csv`, md5 7ad1ba6f… | seen part = v4h. Unseen: leave-one-circuit-out on the 6 sim circuits +0.0194 / +0.0189 sim (two noise seeds), positive on all 6 circuits → +0.0025 LB → expected LB ≈ 0.923 |
| v4k (built; superseded by v4l) | v4h seen rows + unseen rows rebuilt with the yaw lag fixed upstream (`YAW_LAG=0.15`) on `f1slam-b7`'s fine-tuned test audio (`TEST_SCALE=1.0`), then the unseen stacker retrained on lag-fixed sim rows (ends + path, a = 0.5) (§16); `output/sub/sub_v4k_ftlag_stack.csv`, md5 b160e1ae… | seen part = v4h. Unseen sim (noisy, leave-one-circuit-out): 0.9041 / 0.9055 vs v4j's 0.9044 / 0.9061, same within noise. On top of that come the fine-tuned audio (leave-group-out 15.6 → 11.4 m) and no 0.978 over-shrink on the 55–60 m/s band; neither is sim-checkable → expected LB ≈ 0.923–0.924 |
| v4k0 (built, fallback) | v4k without the stacker (lag fix + fine-tuned audio only); `output/sub/sub_v4k0_ftlag.csv`, md5 02d77294… | unseen sim 0.8981 / 0.8992 (lag fix alone +0.0123 over the unfixed refine) → expected ≈ 0.922 |
| v4l (built; superseded by v4m) | seen: path_audio with `RATE=1` (audio distance → track fraction through a learned per-location rate, §18) + the v4h stacker. Unseen: per-circuit yaw lags (dutch 0.15 / miami 0.21 / são paulo 0.30 s, `f1slam-b7`'s apex statistic, §19) + fine-tuned audio + unseen stacker a = 0.5. Plus the lap-seam fix (§20); `output/sub/sub_v4l_rate_lagc_seam.csv`, md5 4084128f… | seen: folds 0.9386 vs v4h 0.9382, holdout 0.9360 vs 0.9352. Unseen sim 0.9052 / 0.9056 vs v4k 0.9041 / 0.9055. Seam fix: crossing rows 0.73 → 0.95 (OOF), 0.82 → 0.97 (holdout). Each piece is small and positive → expected LB ≈ 0.924 |
| v4m (submitted) | v4l + `f1slam-b7`'s partial train-footage anchors on 514 seen test rows (start/end blended with the anchor-implied start/end, `REL=0.02 SB=3`, path points moved along the map with the new ends, §21); `output/sub/sub_v4m_anchor.csv`, md5 47725776… | 0.91649 (+0.0102 over v4a, but 0.0075 under the ≈ 0.924 expected, §24) |
| v5m (Somaditya, submitted) | v4m's recipe rebuilt on the fused A1 (MegaLoc + PE-core, chain decoding; `hpc/v5m_burst.sbatch`); only seen rows differ from v4m. File on burst `rebuild/mlpe_v5m/sub_v5m.csv`, not in `output/sub/` | 0.92012 (+0.0036 over v4m, holdout est-LB +0.0023) |
| **v5n (submitted)** | v5m + SPAN_MODE=2 + SIFT end features + telemetry path shape w = 1 on seen rows (§29); `output/sub/sub_v5n_span2_sift_shape.csv`, md5 7dd9321f… | **0.92151** (best; +0.00139 over v5m) |
| cand_A (diagnostic) | v4m with v4a's path points on the 6,470 seen non-exact rows; `output/sub/sub_cand_A_v4m_ends_v4a_path.csv`, md5 cf259055… | 0.91330 (path points worth +0.0032) |
| cand_B (diagnostic) | v4m with the stacker undone on 1,973 test-only clips with aff1 < 0.75; `output/sub/sub_cand_B_v4m_stack_revert_aff075.csv`, md5 c4c4f752… | 0.91620 (stacker worth +0.0003 there) |
| v4e_seen_v4a_unseen (diagnostic) | v4e seen rows (path_audio), 638 exact rows + unseen rows as v4a; `output/sub/sub_v4e_seen_v4a_unseen.csv`, md5 64fabe53… | 0.90783 (path_audio step +0.0016; expected +0.006) |
| v4h_seen_v4a_unseen (diagnostic) | v4h seen rows (+ end stacker), unseen as v4a; `output/sub/sub_v4h_seen_v4a_unseen.csv`, md5 ff106835… | 0.91157 (stacker step +0.0037; expected +0.0064) |
| v4m_seen_v4a_unseen (diagnostic) | v4m seen rows (+ RATE, seam fix, anchors), unseen as v4a; `output/sub/sub_v4m_seen_v4a_unseen.csv`, md5 cf6ab1f0… | 0.91251 (+0.0009 as expected; unseen chain = 0.91649 − 0.91251 = +0.0040, expected +0.0035) |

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

## 7. Fold gate for the audio path points, start/end refit → v4e (2026-12-01, day)

- **Fold check** (new `oof` mode in `analysis/path_audio.py`; A1 v2 OOF rows `a1_oof_predictions_v2.csv` = REFINE=0 Viterbi paths, fold-trained audio `speed_folds.npz`; 13,060/13,066 clips reshaped). Seen track-weighted OOF 0.9226 →

  | variant | seen OOF | gain (lap-bootstrap 95 % CI) |
  |---|---|---|
  | W=0.6 | 0.9298 | +0.0072 |
  | W=0.7 (v4d) | 0.9302 | +0.0076 (+0.0074…+0.0079), every fold and every track > 0 |
  | W=0.8 | 0.9303 | +0.0077 |
  | W=1.0 | 0.9296 | +0.0070 |
  | W=0.7 + start/end refit (`FSFE=1`), WF=0.3 | 0.9307 | +0.0081 |
  | **W=0.7 + start/end refit, WF=0.5** (v4e) | **0.9309** | **+0.0083 (+0.0080…+0.0087)** |
  | W=0.7 + start/end refit, WF=1.0 | 0.9295 | +0.0069 |
  | end anchors weighted ×3 (WE=3), any WF | 0.9298–0.9299 | +0.0072–0.0073 |

  Against the v3 base (REFINE=2, seen OOF 0.9236) v4e's seen OOF is +0.0073 → est-LB +0.0063, plus v4c's +0.0006 unseen.
- **Start/end refit** (`FSFE=1`): the LS line also takes fs (at profile 0) and fe (at profile 1) as anchors; new fs/fe = WF·fit + (1 − WF)·A1. Scale-free like the path fit, so the test audio bias still cancels.
- **Holdout** (v3 holdout.parquet): W=0.7 +0.0051 (v4d), W=0.8 +0.0053, FSFE WF=0.5 W=0.7 **+0.0057** (CI90 +0.0044…+0.0068), FSFE WF=0.3 +0.0059, FSFE WF=0.5 W=0.8 +0.0059. Logged in `docs/holdout_log.md`.
- **v4e test build:** 7,068 of 7,108 seen rows reshaped (40 skipped: shapes disagree), fs moved on 7,060 rows (median 0.00037 of a lap ≈ 2 m). Validator: OK except 9 rows with end < start (v4a had 6, v4c 10; pre-existing wrap-around rows).
- **Why test audio is off (checked, not a decode bug):** 150 train vs 150 test videos have identical container metadata (Lavf63.1.102, 50 fps, AAC 48 kHz stereo, audio/video duration ratio 1.0008 in both). On test seen clips the implied per-clip audio distance error is sd 16.3 m vs 9.7 m on holdout, and the audio/A1 span ratio varies by track (Italian 0.967 … Monaco 1.067). So test audio is noisier as well as biased, probably different cars/drivers than train. Shape-only uses (path points, v4e) are fine; raw audio distances on seen rows are not.
- **Stacking with your chains (Track A):** the gain was measured on REFINE=0 Viterbi paths, the same kind your chain decoding outputs, so `path_audio.py build` with `FSFE=1 WF=0.5 W=0.7` should stack on chain rows. I can't read `/scratch/ss20288` (permission denied); if you drop your chain-decoded seen rows (clip_id, track, fraction_start, fraction_end, x1..y6) somewhere readable, I'll build and gate the stack.

## 8. Unseen circuits: pseudo-label refinement on top of the drives → v4f (2026-12-01, day)

- **Method** (`src/drive_refine.py`, `hpc/f1b_pr.sbatch`): start from the drive placements (`REFINE=1 R_SD=15`, circuit fixed). Every 5 fps frame of every clip gets a pseudo lap position from its clip's trajectory. Each clip is then re-localised by kNN (K = 32) among the *other* clips' frames of the same circuit, decoded by Viterbi over 5 m bins in a frame rotated away from the lap seam. Speed prior = the clip's own audio distance (CV 0.12). Positions come from a robust fit pos = a + s·D(t) on the audio distance shape (fs/fe from the fit, f25…f75 = 0.7·fit + 0.3·Viterbi). Two rounds. Same idea as `src/pseudo_refine.py` (your v3 step), now on the drive output.
- **Sim** (both triples, LOCO audio, yaw model without the triple's circuits; independently checked for leakage and scoring bugs):

  | variant (2 rounds, w = 1) | sim | s_start | s_span | s_path | e_start / e_span med |
  |---|---|---|---|---|---|
  | drive baseline (v4c rows) | 0.8846 | 0.853 | 0.798 | 0.904 | 12.0 / 9.5 m |
  | map speed prior, Viterbi positions | 0.8798 | 0.850 | 0.807 | 0.893 | 13.3 / 9.5 m |
  | map speed prior, audio-shape fit | 0.8908 | 0.860 | 0.821 | 0.906 | 11.5 / 8.6 m |
  | **audio prior CV 0.12, audio-shape fit** | **0.8920** | 0.865 | 0.823 | 0.905 | 11.0 / 8.5 m |

  Raw Viterbi positions don't help; the gain comes from the audio-shape fit plus the second round. Blending 50/50 with the drive helps the Viterbi variants only. Capping large moves (40–200 m; clips moving further keep their drive row) changes nothing (≤ −0.0005), so no cap.
- **Test-like audio noise in the sim** (new env `NOISE_LAP` / `NOISE_CLIP` in `src/drive_match.py`: speeds × (1 + e_lap)(1 + e_clip); lap sd 2 %, clip sd 3 %, about what seen test clips show):

  | | clean sim | noisy sim |
  |---|---|---|
  | v4a drive (`REFINE=0`) | 0.8799 | 0.8590 |
  | v4c drive (`REFINE=1 R_SD=15`) | 0.8846 | 0.8715 |
  | v4c + `R_SB=0.04` (looser per-clip scale prior) | – | 0.8708 |
  | wider drive scale grid ±6 % | 0.8722 | 0.8660 |
  | v4c + pseudo-refine | **0.8917** | **0.8858** |
  | v4a + pseudo-refine | – | 0.8775 |

  Audio noise costs v4a 0.021 in sim, which may explain part of the gap between unseen test (≈ 0.83 implied by LB) and sim (0.88). Pseudo-refine is worth twice as much under noise (+0.014 vs +0.007). Looser scale priors and wider grids don't help.
- **Test** (`preds/drive_pr_cap/drive_test.csv`): 3,332 rows, no circuit changes (São Paulo 1,750, Miami 1,139, Dutch 443), start moves median 3.7 m, p90 12.7 m, 7 clips > 100 m. Two identical runs differ by > 0.5 m on 2,179 clips (median 1.5 m; parallel decoding is not bit-deterministic). Sim scores agree (0.8920 vs 0.8917).
- **v4f** = v4e seen rows + these unseen rows. Validator OK apart from 8 wrap-around rows (end < start; pre-existing kind).

## 9. Ceiling check: better audio speed won't help seen paths much

Fold check with *telemetry* speed in place of audio (oracle, `preds/f1b_oracle/speed_tel.npz`): seen OOF 0.9329–0.9332 vs 0.9309 with audio (v4e). So a perfect speed model is worth ≤ +0.002 LB on seen rows. What's left on seen rows is A1's start/end (Track A). A quick harmonic-pitch probe also locks onto 60–100 Hz noise (16 % octave jumps), so hand-built pitch features need more work than they're worth. Dropped.

## 10. Seen circuits: per-clip yaw refinement of start/span is a dead end (other session, `f1slam-b7`)

`analysis/seen_refine.py`: per seen row, grid over start shift (±30 m) and span scale (0.90–1.10) with the audio distance shape, flow yaw (HistGB trained without fold −1) vs map curvature × speed, priors 8 m / 0.03, base = A1 ends + audio path (holdout 0.9245). Holdout: SIG 0.18 → 0.9080 (−0.0166; e_start median 4.36 → 6.42 m), SIG 0.6 → −0.0040, SIG 1.2 → +0.0001 (prior only). Flow yaw is far weaker than A1 on seen clips; dropped. Assets kept: seen-clip flow features `work/flow_seen/shard_{0..11}.npz` (9,282 seen test + holdout clips, bundle format), yaw predictions `preds/seen_ref/yaw_model_preds.npz`.

## 11. Seen circuits: fine frame alignment to other laps (probes, negative) (2026-12-01)

Target set to LB 0.95. That needs seen test ≈ 0.957 (with unseen ≈ 0.90), i.e. start/end precision of ~1–2 m (A1: 4.6 m median). Tried aligning a clip's frames directly to other train laps' frames (each has an exact telemetry position). Train-vs-train, 25 fold-0 query clips each on Monaco and Italian, initial position = truth + A1-like error (offset sd 6 m, scale sd 2 %). Scripts in `analysis/probes/`.

| method | Monaco start / end err (median) | Italian start / end err |
|---|---|---|
| initial guess (A1-like) | 4.0 / 8.1 m | 4.6 / 14.4 m |
| per-frame best match per lap, 96×24 gray thumbnail NCC, median over laps (`align_probe.py`) | 3.8 / 4.9 m | 4.9 / 11.3 m |
| whole-clip offset+scale fit, all laps (z-scored sum) (`align_probe2.py`) | 3.9 / 3.6 m | 9.3 / 8.5 m |
| same, top-5…20 most similar laps (same car) | **2.7–2.9 / 2.7–3.1 m** | 4.7–9 / 7.6–11 m |
| 160×40 thumbnails | same as 96×24 | same |
| ORB + partial-affine zoom zero-crossing vs top-5 laps (`align_probe3.py`) | 3.0 / 3.0 m (per frame 2.9 m) | 5.8 / 9.3 m (per frame 5.9 m) |

- Same-car laps exist (best lap affinity 0.78–0.91 vs median 0.40–0.60) and help on Monaco, but Italian (long straights, trees) doesn't improve. Errors don't average down across laps, so they're systematic per clip, not matching noise.
- Conclusion: cross-lap visual alignment tops out near A1's own precision (~3 m on good tracks). It is not the route to ~1 m. Dropped.

## 12. Seen circuits: fine frame alignment at scale (`src/thumbs.py`, `src/frame_align.py`) (2026-12-01)

Re-tried §11 with real A1 starts (not simulated) and every frame of every clip.
- `src/thumbs.py` (`hpc/f1b_thumbs.sbatch`, 16 shards): 96×24 gray scenery-band thumbnails for every frame, 15,240 train + 10,440 test clips, 24 GB at `work/thumbs_u8`.
- `src/frame_align.py` (`hpc/f1b_align.sbatch`, 20 tracks × 3 chunks): for each query, NCC of its frames against other laps' frames (telemetry positions) over an offset ±30 m × scale 0.96–1.04 grid. Laps are ranked by best NCC (same car / camera first) and the top-K surfaces averaged. OOF queries skip their own lap and the holdout laps; holdout queries skip the holdout laps.
- First version fit the whole clip as p(k) = start + offset + scale·D(k), with D the audio distance. Monaco/Italian chunk 0 (345 / 134 OOF + holdout queries), start / end error median/mean in m:

  | | Monaco start | Monaco end | Italian start | Italian end |
  |---|---|---|---|---|
  | A1 | 4.20 / 5.35 | 3.76 / 5.99 | 7.07 / 9.12 | 6.94 / 9.29 |
  | whole clip, telemetry D (oracle shape), K=10 | 3.20 / 4.36 | 3.75 / 5.26 | 6.26 / 8.69 | 8.02 / 9.96 |
  | whole clip, audio D, K=10, 50/50 with A1 | 3.91 / 5.09 | 3.95 / 5.76 | 5.33 / 8.39 | 7.10 / 9.36 |
  | **start / end windows of 2 s (`SEG=2`), K=5, 50/50 with A1** | **3.28 / 4.59** | **3.40 / 5.15** | 6.20 / 8.16 | 7.48 / 9.00 |
  | windows of 4 s (`SEG=4`), K=5, 50/50 | 3.38 / 4.72 | 3.81 / 5.34 | 6.02 / 7.95 | 7.21 / 8.60 |

  The audio shape error over a whole clip breaks the rigid fit, so `SEG` fits the first and last 2 s separately (own offset and local scale, laps ranked per window). (Earlier "outlier" means in the 50/50 blend were an eval bug: averaging fractions across the lap seam.)
- Full 60-task run with `SEG=2 QSTEP=2` → `preds/align_seg2full` (13,066 OOF + 2,174 holdout + test seen clips, all aligned; top-lap affinity median 0.91). Screen (`analysis/align_eval.py screen`, start/span part of the metric vs A1 ends): best K=5, w=0.5 → OOF +0.0029, holdout +0.0035. Used as stacker features (§13) rather than on its own.

## 13. Seen circuits: residual stacker for start / end (`analysis/end_stack.py`) (2026-12-01)

- **Why:** on v2 OOF, A1's signed end error correlates −0.39 with the car's true speed / median speed at the end (start +0.22): the HMM's median-speed prior pulls the ends. Errors also share a small bias by lap position across laps (corr 0.14–0.21). Errors of clips sharing the same frames correlate 0.90, so pooling nested clips (chains) adds little for the ends.
- **Method:** HistGradientBoosting (absolute-error loss: the metric is linear in |error|) predicts the signed start and end errors of the v4e rows (A1 + FSFE). Features: track, fs, fe, duration, span, median-profile span for the same duration and the ratio, median speed / acceleration / curvature at both ends, audio speed *shape* at the ends against the median profile's shape. Correction = a × prediction, kept on the same side of the lap seam. OOF: trained on the other folds; holdout: trained on all OOF.
- **Results** (v4e rows: OOF 0.9309, holdout 0.9274):

  | variant | OOF gain (lap-bootstrap 95 %) | holdout gain | holdout with test-like audio noise |
  |---|---|---|---|
  | shape-only audio, a=1.0 | +0.0043 (+0.0040…+0.0046), every fold +0.004 | +0.0047 (+0.0040…+0.0054) | +0.0047 (scale-free) |
  | + per-track-normalised audio distance ratio, a=1.0 | +0.0054 (+0.0050…+0.0058) | +0.0069 | +0.0046 |

  | + audio-line residuals of the ends / path points (`FIT=1`), shape-only, a=1.0 | +0.0043 | +0.0047 | – |
  | `FIT=1` + audio distance ratio trained with test-like noise (`NOISE_TR=0.02:0.03`) | +0.0047 (+0.0044…+0.0050) | +0.0058 | +0.0055 (+0.0047…+0.0063) |
  | + six path points corrected too (`PATH_STACK=1`), shape-only | ends+path +0.0051 (path alone +0.0008) | +0.0049 (path alone +0.0002) | – |
  | **+ frame-alignment deltas and confidences as features (`ALIGN`, §12), shape-only, a=1.0** | **+0.0056 (+0.0053…+0.0060)** | **+0.0057 (+0.0048…+0.0068)** | scale-free |

  | **+ six path points (`PATH_STACK=1`), alignment features, shape-only, a=1.0 → v4g** | **+0.0067 (+0.0062…+0.0072)** | **+0.0066 (+0.0055…+0.0081)** | scale-free |
  | same with the noise-trained audio distance ratio | +0.0069 (+0.0064…+0.0075) | – | +0.0071 |

  Median errors (alignment variant): OOF start 4.55 → 4.00 m, span 6.20 → 4.93 m; holdout start 4.33 → 3.75 m, span 6.62 → 5.16 m. Trained on clean audio, the audio-distance variant loses its edge under test-like noise; trained with the same noise injected (`NOISE_TR`) it keeps it (+0.0055). Path points don't learn much (along-track point errors aren't predictable from these features). With alignment the ends alone give +0.0056 seen; adding the path points (+0.0011) brings it to +0.0067 = est-LB +0.0058, above the gate. v4g uses the shape-only variant: the noise-trained audio one is only +0.0002 better and depends more on how the test audio behaves.

- **Exact-footage test rows** (`src/overlap_detect.py`): v3's overlap branch copied train labels onto test clips that share footage with a train clip, so those rows are near-exact and later corrections should skip them. Median over three probe frames of the best thumbnail NCC against all train frames of the track: other-lap train pairs max 0.994 (1,200 checks), shared footage median 0.9997. Threshold 0.995 → 638 of 7,108 seen test rows (`preds/end_stack/overlap_detect.csv`). v4e's FSFE had moved them by a median 1.0 m (other rows 2.1 m); v4g keeps their v4c values.

- **v4h** (stacker on three alignment runs, `SEG` = 2 / 1 / 4 s, HGB 600 iters lr 0.03 63 leaves, ends + path): folds +0.0074 seen (CI95 +0.0069…+0.0079) → est-LB +0.0064 over v4f; holdout +0.0078. Rerun with the median speed profile built without holdout laps: same numbers (+0.0074, CI95 +0.0068…+0.0080; holdout +0.0078). That clean run is the v4h file: `output/sub/sub_v4h_endstack3.csv`, md5 3fb9b612….
- **Leak caught (path-point windows, `QPTS=1`):** the first run gave folds +0.0195 but holdout −0.0044. Cause: the new loop `for q in QS6` overwrote the query clip id `q`, so OOF queries no longer excluded their own lap. Holdout queries skip all holdout laps anyway, which is why only OOF looked too good. Fixed (`qf`, plus an assert that every OOF / holdout query id is found), leaky outputs moved to `preds/align_seg2q_LEAKY`, rerun as `preds/align_seg2q`. v4h doesn't use this run.
- **v4i** (v4h + the corrected path-point alignment run as features; leak check passed: its start windows equal the clean 2 s run on all 13,066 OOF / 2,174 holdout / 7,108 test clips): folds +0.0074 seen (CI95 +0.0069…+0.0080, same as v4h), holdout +0.0086 (v4h +0.0078). The path-point windows lift OOF s_path only 0.9364 → 0.9368, so this doesn't pass as a step over v4h. Not used (`preds/end_stack/sub_v4i_4align.csv` kept).
- **Adversarial review** (3 lenses: leakage, train/test feature parity, scoring; each finding re-checked by a refuter): no material problem in v4g / v4h. Minor: the median speed profile included holdout laps (now excluded), exact-footage test rows must be kept at their copied labels at build time (done), and the holdout has been looked at for each variant (selection optimism ≈ 0.0001–0.0003).

## 14. Test audio shift is per-lap (other session, `f1slam-b7`) (2026-12-01)

- **Test-test chains** (`src/test_chains.py` on `work/thumbs_u8`): 2,317 exact-footage pairs link 3,609 of 7,108 seen test clips into 1,456 chains (`preds/test_chains/{pairs_test,chains_test}.csv`).
- **Shift lives in laps the audio model never heard.** Seen test clips whose chain touches a train lap (exact footage, overlap score ≥ 0.995; 660 clips): audio / v4h span median 0.996 (IQR 0.978–1.017), holdout-like. Test-only laps (6,448 clips): median 1.0225 (IQR 0.990–1.066). v4h / A1 span median 0.998, and corr(v4h − A1, audio − A1) = 0.10, so the stacker doesn't follow the audio. The shift is in the audio.
- **Shrinkage to the mean:** test-only laps give audio mean speed = 0.934·ref + 4.41 m/s (holdout: 0.985·ref + 0.57). Slow tracks read long (Monaco +6.7 %, Hungarian +5.1 %), fast ones short (Italian −3.3 %).
- **Correction, leave-one-track-out, |audio − span| median on test-only seen clips:**

  | correction | median | bias |
  |---|---|---|
  | raw | 15.9 m | +8.8 m |
  | global ×1/1.0225 | 14.7 m | +0.1 m |
  | per-frame affine | 15.5 m | – |

  The rest is per-lap noise: within chains the log-ratio sd is 0.073, against 0.091 for chain means.
- **For the unseen drives:** every unseen-circuit test clip is on a test-only lap, so its audio distances are probably about +2.2 % long. The sim can't show this (sim audio is train-lap audio), so `src/drive_match.py` now has `NOISE_BIAS` / `NOISE_SHRINK` (sim) and `TEST_SCALE` (test). Running sims: noisy sim + 2.25 % bias (`preds/drive_nz_bias`), noisy sim + the shrink model (`preds/drive_nz_shrink`); compare with the noisy sim without bias (0.8715 drive / 0.8858 refined).
- **Bias sims (noisy, lap 2 % / clip 3 %):** no bias: drive 0.8715, refined 0.8858. +2.25 % global bias: 0.8641 / 0.8785 (−0.0073). Shrink model: 0.8654 / 0.8802 (−0.0056). Undoing the bias on unseen test audio is worth about 0.006–0.007 unseen, about +0.0009 LB.
- **Which correction:** leave-one-track-out on 6,448 test-only seen clips, |audio − span| median: global ×1/1.0225 14.7 m (bias +0.1); clip-level inverse affine on the clip's own audio mean speed 15.5 m (bias −0.4). The clip mean is a noisy regressor and dividing by 0.934 amplifies it. In the 55–60 m/s band (where Dutch, Miami and São Paulo sit): global 13.3 m, inverse affine 13.9 m. **Global it is:** `TEST_SCALE=0.978` → `preds/drive_pr_ts/drive_test.csv`. Against v4f, unseen spans shrink by a median 1.1 % (the drive scale fits absorb about half), starts move a median 2.0 m (about the run-to-run noise). The `TEST_SHRINK=0.934:4.41` variant (`preds/drive_pr_tk`) is kept but not used.
- Next on that side: fine-tune the audio model / AdaBN on test-only seen clips (pseudo-label = v4h span), validated leave-track-group-out.

## 15. Unseen circuits: the drive rows lag 8–10 m (yaw model lag) → unseen stacker → v4j (2026-12-01)

- **Saved the refined sim rows:** `src/drive_refine.py SAVE_REFS=1` pickles the refined rows per (variant, round) to `sim_refined_rows.pkl`. Runs: noisy (lap 2 % / clip 3 %, seed 0) `preds/drive_refs_nz` 0.8858, clean `preds/drive_refs_clean` 0.8920, noisy seed 1 `preds/drive_refs_nz1`.
- **Bias:** on every sim circuit, unseen rows sit behind the truth by a near-constant amount. Start, end and all six path points have the same signed median (pred − true): bahrain −9…−16 m, british −4, canadian −13, hungarian −10, japanese −5, singapore −8; overall −8…−10 m. It's already in the drive baseline, identical with clean and noisy audio, and the span is unbiased (ratio 1.00).
- **Cause:** the yaw model lags. Its yaw at t correlates best with the telemetry heading rate at t − 0.15…0.2 s on hungarian, singapore, canadian and bahrain, and at about t (0 / −0.05 s) on british and japanese. That is the same split as the offsets (0.2 s × 50–60 m/s ≈ 10–12 m). Not the map: map points at the true telemetry fraction fit best at d = 0 m on every sim circuit (s_path 0.983–0.993). The other session `f1slam-b7` suggested the flow-sampling lag.
- **Unseen residual stacker** (`analysis/unseen_stack.py`): HGB (absolute error), no track id; features from the map's physics speed profile and curvature, the audio shape and the row; trained on all three sim runs. Check: leave-one-circuit-out on the 6 sim circuits, scored with the metric.

| eval run | ends, a = 0.75 | ends + path, a = 0.5 | ends + path, a = 0.75 | ends + path, a = 1.0 |
|---|---|---|---|---|
| noisy seed 0 (base 0.8849) | +0.0106 | +0.0164 | **+0.0194** (all 6 circuits +0.0076…+0.0307) | +0.0184 |
| noisy seed 1 (base 0.8872) | +0.0100 | +0.0162 | **+0.0189** (all 6 +0.0049…+0.0313) | +0.0176 |
| constant shift only (`CONST=1`), seed 0 | +0.0072 | +0.0123 | +0.0151 | +0.0155 (british −0.0002) |

  The per-clip prediction correlation is about 0, so the stacker mostly learns the shift. It beats the plain constant by about +0.004 and doesn't go negative on the low-lag circuits. **→ v4j:** v4h_ts with the unseen rows from `preds/unseen_stack/unseen_v1.csv` (a = 0.75, ends + path; test audio ×0.978 as in v4h_ts; test start shift median 8.9 m forward). It is +0.0025 LB if the test circuits lag like the sim ones (their yaw also comes from a model that never saw them), so expected LB ≈ 0.923.
- **Seen side effect (dead end):** with true telemetry fractions, map points fit best shifted by −5 m on spanish (s_path 0.9705 → 0.9846), −2 m on qatar / hungarian, −1 m chinese, +1 m azerbaijan, +3 m united_states (d estimated on non-holdout laps, `work/map_shift.py`). Applied to the holdout rows' path points: +0.0002 track-weighted, spanish itself −0.0001. Not used.

## 16. Unseen circuits: yaw lag fixed upstream + fine-tuned test audio → v4k (2026-12-01)

- **Upstream lag fix:** `src/drive_match.py YAW_LAG` (s) moves the yaw time stamps back before the map fit. Refined noisy sim (lap 2 % / clip 3 %): 0.8858 (no lag) → 0.8953 (0.10 s), **0.8985 (0.15 s)**, 0.8984 (0.20 s); clean sim 0.8920 → 0.9020 (0.15 s). Signed start / path offsets go from −9 / −8 m to −4.6 / −3.4 m at 0.15 s (−2.8 / −1.9 m at 0.20 s). British and japanese now overshoot (+1…+2 m), canadian is still −9 m: the lag is per circuit.
- **Stacker on lag-fixed rows** (`analysis/unseen_stack.py`, trained on `preds/drive_lag015{,_clean,_nz1}`), noisy sim base 0.8981 / 0.8992: ends + path a = 0.5 +0.0060 / +0.0063 (all 6 circuits positive), a = 0.75 +0.0058 / +0.0060 (british −0.0002 on one seed), a = 1.0 worse. Final 0.9041 / 0.9055, the same as v4j's post-hoc stacker (0.9044 / 0.9061). The lag fix is the principled part and the stacker's correction is smaller (test start shift median 3.9 m vs 8.9 m), so v4k uses lag fix + stacker a = 0.5.
- **Fine-tuned test audio (other session, `f1slam-b7`, `src/audio_adapt.py`):**
  - The test-audio shift is per lap. Test-only laps: audio / span ratio 1.0225. Laps that touch train: 0.996.
  - Fine-tuning works and AdaBN alone doesn't. Leave-group-out over 7 circuit groups (6,448 test-only seen clips), |audio − span| median: raw 15.6 m, global scale 15.6 m, AdaBN 22.7 m, fine-tune 11.4 m (ab + ft 11.3 m). Fine-tune = from the final model, L1 telemetry loss + 30·|log clip distance / v4h span| on labelled test clips, BN frozen, 4 epochs. Every circuit improves except austrian (8.0 → 8.5).
  - Residual bias by speed band: ≤45 m/s +1.4 %, 55–60 m/s −0.1 %. On the 55–60 m/s band (dutch, miami, são paulo): raw +0.52 %, 14.2 m; fine-tune −0.10 %, 10.1 m. The global 0.978 of v4h_ts over-corrects this band by about −1.2 %.
  - Final npz: `/scratch/pa2753/f1/preds/audio_adapt/test_speed.npz`, md5 108a06f9dd5edd073462a6d435dca37f (3-seed fine-tune on all 7,108 labels; holdout telemetry distance error 4.4 m, same as before). On the 3,332 unseen clips, new / old distance median 0.9974, so the gain is per-clip shape and noise, not a rescale. Use with `TEST_SCALE=1.0`. `preds/audio_adapt/adabn/` is broken (holdout 21.7 m); don't use.
- **Test run:** `preds/speed_ft` = loco sim speeds + the fine-tuned test npz (symlinks); `hpc/f1b_pr.sbatch` now takes `SD`. `drive_refine` with `YAW_LAG=0.15 TEST_SCALE=1.0` → `preds/drive_pr_ft_lag015/drive_test.csv`. Against v4h_ts's unseen rows: spans +1.7 % dutch, +1.5 % miami, +0.5 % são paulo (undoing the over-shrink); starts +3–4 m forward (lag fix). Then the stacker → `preds/unseen_stack/unseen_ft_lag015_a05.csv` → **v4k**.
- Running: `f1slam-b7` is testing whether a truth-free statistic can pick each circuit's yaw lag (drive-fit LL, yaw vs placed-map heading-rate corr, apex lag), `analysis/lag_sel.py` → `preds/lag_sel`. If it ranks british / japanese low and the other four high, it'll send per-circuit lags for dutch / miami / são paulo.

## 17. Seen circuits: where the path loss is (holdout decomposition) (2026-12-01)

`analysis/path_decomp.py` (holdout rows `ho_rows_v4e.csv`, 2,174 clips, holdout audio from `preds/audio_speed_ho`): the six path points re-placed under true / predicted ends and true / estimated interior shape, s_path track-weighted:

| ends | interior shape | s_path |
|---|---|---|
| predicted (v4e rows as they are) | audio, W = 0.7 | 0.930 |
| **true** | audio | 0.930 |
| **true** | median speed profile | 0.932 |
| true | constant speed | 0.780 |
| predicted | **true** | **0.958** |
| true | true (map line at the true fractions) | 0.986 |

- **The within-clip shape is the bottleneck, not the ends.** Perfect ends with our shape estimates gain nothing. Perfect shape with our ends gains +0.028 s_path (about +0.012 LB). The remaining 0.014 to 1.0 is lateral (the map line vs the car's line), which can't be fixed: each clip's telemetry xy is in its own frame.
- **Frame alignment at the path times doesn't give a better shape** (`analysis/path_align_check.py` on `preds/align_seg2q`, holdout). Along-track |err| median: current 3.83 m, alignment 3.90–4.51 m (K = 1…20). Used alone, s_path is 0.904–0.915. Blended 25 % with the current points it's 0.9317 (+0.0014 s_path), which v4h's stacker already gets from the same features (v4i: no fold gain).
- So with thumbnail alignment, A1 and audio all at about 4 m per point, the seen side is near its floor for these inputs. 0.95 public would need seen ≈ 0.96–0.97, i.e. about 2 m path-point errors: a better visual localiser (Track A), not more stacking.

## 18. Seen circuits: audio distance → track fraction through a learned per-location rate (`RATE=1`) (2026-12-01)

- **Why:** even the telemetry speed (oracle) integrated over the clip only reaches s_path 0.9385 with true ends, vs 0.986 for the true fractions. Distance driven does not advance the track fraction at a constant rate: the car's line vs the map line (corners, chicanes) gives a local rate d(fraction·L)/d(distance) with p5–p95 of about 0.92–1.07 per circuit. The map fraction axis itself is linear in arc length (deviation < 2 m, 1 m on most circuits).
- **Flow speed is no help:** HGB on the Farneback flow grid → speed has per-sample |err| 5.6 m/s vs audio 0.95 m/s; shape s_path 0.884, and blends only hurt (`work/flow_shape.py`).
- **Rate mapping** (`analysis/path_audio.py RATE=1`): g(f) per 2 m bin = Σ map-metres / Σ driven-metres over train telemetry (holdout laps out; in oof mode the clip's own fold out too), ±10 m smoothing; the audio speed is integrated through g from fs. Holdout shape check (`work/rate_shape.py`), pred ends: audio 0.9287 → 0.9318; true ends: 0.9297 → 0.9357; oracle speed + rate 0.9451.
- **Pipeline:** path_audio FSFE holdout +0.0057 → **+0.0070** (s_path 0.9294 → 0.9320); folds +0.0082 → **+0.0092** (95 % CI +0.0088…+0.0095, every fold +0.009…+0.010). After the v4h stacker (3 alignment runs): folds 0.9386 (v4h 0.9382), holdout 0.9360 (v4h 0.9352). The stacker absorbs most of it: about +0.0003–0.0007 LB. Far under the +0.005 gate, but positive on both checks and low risk, so it goes into v4l (`preds/end_stack/sub_v4r_3align.csv`).

## 19. Unseen circuits: per-circuit yaw lags (other session, `f1slam-b7`) (2026-12-01)

- **Statistic (S3, "apex"):** pooled corr(|yaw(t)|, −v_audio(t + lag)) over a circuit's clips, z-scored per clip, at YAW_LAG 0 (no placement needed); argmax over −1.5…0 s in 0.05 steps. Sim: british −0.60, japanese −0.80, hungarian −0.45, singapore −0.35, bahrain −0.30, canadian −0.25. Unseen: dutch −0.65, miami −0.50, são paulo −0.20.
- **Mapping to YAW_LAG:** linear fit to the placement-optimal lag on the sim (unrefined drive), lag = 0.404·apex + 0.414, corr 0.91 (four circuits sit at the 0.30 sweep edge). Leave-one-circuit-out lags: bahrain .29, british .19, canadian .30, hungarian .22, japanese .07, singapore .28. Test: **dutch 0.15, miami 0.21, são paulo 0.30** (raw 0.334, clamped).
- The other statistics failed (neither tracks the truth lag): S1 = drive-fit LL per sample, S2 = placed curvature·v corr. Files: `analysis/lag_sel.py`, `preds/lag_sel/`.
- **Pipeline check (mine):** `src/drive_match.py YAW_LAGS` (per candidate circuit, in the fit and the per-clip refine). Noisy sim with the LOO lags: refined 0.9016 (fixed 0.15: 0.8985). + stacker (a = 0.5): 0.9052 / 0.9056 (fixed: 0.9041 / 0.9055). The stacker's test shift shrinks to a median 2.2 m (fixed lag: 3.9 m, no lag fix: 8.9 m). Test rows: `preds/drive_pr_ft_lagc`, `preds/unseen_stack/unseen_ft_lagc_a05.csv`.

## 20. Lap-seam fix (2026-12-01)

- Train clips never cross the lap line: 0 of 15,240 have fraction_end < fraction_start, and they pile up right at it (57 start within 5 m after the line, 51 end within 5 m before; about 15 if uniform). The metric compares raw fractions, so a predicted row that crosses the line gets s_start ≈ 0 and s_span = 0.
- Fix (`analysis/seam_fix.py`): move each crossing row to the side holding most of it, keeping its span; path points unchanged. On rows with truth: OOF crossing rows (3) clip score 0.728 → 0.952, holdout (2) 0.816 → 0.965. Test: 5 rows in v4l (dutch, austrian, chinese, são paulo, las vegas), 7 in v4k. Worth about +0.0003 LB.
- `analysis/build_sub_seen_unseen.py`: seen rows from a stacker output + unseen rows from a csv, exact-footage rows kept at v4c, validator.

## 21. Partial train-footage anchors on seen rows (2026-12-01)

- `f1slam-b7` built `src/anchor_seen.py`: thumbnail NCC of each seen test clip against all train frames of its circuit. Frames with NCC ≥ 0.995 sit on train footage, so their track fraction is known (anchor error vs telemetry: median 0 m, p99 2.5 m). 514 of the 6,470 seen test rows outside the 638 exact-footage rows get ≥ 3 anchors.
- v1 (anchor-implied ends extended by audio distance, path points moved too) lost on partial clips: 0.9176 vs 0.9251. Dropped.
- v2: blend the base start/end with the anchor-implied start/end by inverse variance (anchor sd = 1 m + 0.02 · audio distance from the nearest anchor, base sd 3 m); path points move along the map only by the change in ends.
- Gate on our own base (the peer validated on A1 OOF rows): reran val with `preds/end_stack/oof_rows_v4r.csv` (v4l's seen pipeline, folds) as base, reusing the peer's val anchors (`work/anchor_gate`). Partial-footage clips (1,463 with anchors): best setting is the same (rel 0.02, sb 3, path off), 0.9322 → 0.9373; track-weighted +0.0046, lap-bootstrap 95 % CI [+0.0033, +0.0060]; 17/19 tracks up (chinese −0.001, emilia-romagna −0.005). 7 % of clips lose > 0.02, 18 % gain > 0.02. Moving the interior path points to the anchors still loses (−0.001…−0.007).
- Test: reran the blend on v4l's seen rows (`work/anchor_v4l`, reusing the peer's test anchors) → 514 rows replaced (`analysis/merge_anchor_rows.py`), then the seam fix (1 austrian row now crossed the lap line; fixed). Validator OK. `output/sub/sub_v4m_anchor.csv`, md5 47725776….
- Size: 514 of 7,108 seen rows × +0.005 × 20/23 ≈ +0.0003 LB.

## 22. Rebuild kit for v4e → v4j (2026-12-01)

- Teammate is rebuilding v4e → v4j's seen rows on burst with a new A1 (MegaLoc + PE-core, chain decoding), keeping v4j's unseen rows. Release `trackB-rebuild-20261201` holds `speed_folds.npz`, `test_speed.npz` (holdout = `split` 0), `audio_adapt_test_speed.npz` (not used by v4e…v4j), `exact_footage_638.csv`, `overlap_detect.csv`, `sub_v4j_unseenstack.csv` and `hpc/rebuild_v4e_v4j.sh`.
- The commands were reconstructed from sacct SubmitLines, Slurm logs and session transcripts, then rerun on Torch (`work/rebuild_check/`). Byte-identical to the originals: v4e oof/holdout/build (a3990e57 / b578d56a / 67aa5161), v4h stacker (61607b4c), v4h_endstack3 (3fb9b612), v4h_ts (2831ab91), unseen_v1 (c96998f6), v4j (7ad1ba6f), overlap_detect (f668ea9f), one frame_align task (SEG=2, austrian chunk 2) and one thumbs shard. Not rerun: the full thumbs array and the SEG 1/4 arrays (~26 task-hours).
- Findings: v4h is `sub_v4h2_3align.csv` (not `sub_v4h_3align.csv`, an earlier run with holdout laps in the median profile) + the 638 rows reset. The original run mixed A1 flavours (OOF REFINE=0, holdout/test REFINE=2). Holdout mode of path_audio reads `f25..f75` from the holdout parquet.

## 23. Audio target from xy displacement: no gain over RATE (2026-12-01)

- `f1slam-b7` found that integrating telemetry `speed_mps` reproduces the holdout path shape far worse than xy displacement does (true ends: s_path 0.939 vs 0.986), and that our audio shape errors follow `speed_mps`'s deviation from xy. It retrained `src/audio_speed.py` with `TARGET=xy` (`preds/audio_xy`) plus a seed-matched `speed_mps` control (`preds/audio_sp1`); 1 seed each, test + holdout speeds only.
- Holdout check (`work/xy_check/`, `path_audio.py holdout` with `FSFE=1 WF=0.5 W=0.7`, full pipeline, predicted ends):

  | audio | RATE=0 | RATE=1 (g from speed_mps) |
  |---|---|---|
  | control, speed_mps target (1 seed) | 0.9274 (s_path 0.9293) | 0.9286 (0.9318) |
  | xy target (1 seed) | 0.9279 (0.9300) | 0.9279 (0.9307) |
  | current `preds/audio_speed` (3 seeds, used in v4l/v4m) | 0.9274 (0.9294) | **0.9287 (0.9320)** |

- Shape alone (`rate_shape`, s_path): xy-target linear shape beats the control's linear shape (true ends 0.9312 vs 0.9292; predicted ends 0.9277 vs 0.9280), but not `speed_mps` audio + RATE (0.9357 / 0.9318). With g(f) learned from xy displacement instead of `speed_mps` (`XYG=1`), the rate and linear shapes are identical to 4 decimals: g is flat, because xy displacement already equals map distance. So RATE is the same correction (`speed_mps` → true motion, location by location), learned exactly from telemetry rather than implicitly by the audio net. The xy-speed oracle reaches 0.983 with true ends, so the remaining gap is audio error, not the target.
- Verdict: no-go. v4m stays.

## 24. v4m public LB 0.91649: 0.0075 under expectation (2026-12-01)

- v4m (`output/sub/sub_v4m_anchor.csv`, md5 47725776…) scored **0.91649** public, the new best: +0.0102 over v4a (0.90625). The gates predicted ≈ 0.924 (+0.018: about +0.0145 from seen steps v4e path_audio, v4g/v4h end stacker, RATE, seam, anchors; +0.0035 from unseen steps). v4c…v4l were never submitted, so there is no public score per step.
- Precedent: v4b passed both gates (+0.0023 folds, +0.0030 holdout) but lost 0.0023 on LB, because test-only laps' audio reads long (§14: audio/span median 1.0225, slow tracks +5–7 %), while holdout laps' audio is like train. Every audio-dependent seen gate (path_audio shape and end refit, the stacker's audio features, frame_align's audio-distance search, RATE) was measured on holdout-like audio.
- Running: shifted-audio holdout stress test (perturbation calibrated so v4b's LB loss is reproduced) + test-side checks with audio-free references (anchors on train-touching laps, exact-footage test-test pairs on test-only laps). Work in `work/lb_attr/`.
- Built `sub_v4m_seen_v4a_unseen.csv` (md5 cf6ab1f0…): its LB minus 0.91649 is the unseen chain's real contribution.
- Bracket for public LB (unseen rows fixed at v4a's in all three, so each difference is one seen step): `sub_v4e_seen_v4a_unseen.csv` (64fabe53…, path_audio; 638 exact rows reset to v4a values, 633 of them had been moved by v4e), `sub_v4h_seen_v4a_unseen.csv` (ff106835…, + stacker), `sub_v4m_seen_v4a_unseen.csv` (cf6ab1f0…, + RATE, seam, anchors). Expected by the gates: ≈ 0.9125 / 0.919 / 0.920. v4e and v4h seen rows still have 4 lap-seam crossings (fixed from v4l on); all three keep v4a's 6 unseen crossings.
- **Public LB of the bracket (2026-12-01):**

  | step | expected (gates) | public LB Δ | realised |
  |---|---|---|---|
  | v4a | – | 0.90625 | – |
  | + v4e path_audio (seen) | +0.0059 … +0.0069 | **+0.0016** (0.90783) | ~25 % |
  | + v4h end stacker (seen) | +0.0064 | **+0.0037** (0.91157) | ~58 % |
  | + RATE, seam fix, anchors (seen) | ≈ +0.001 | +0.0009 (0.91251) | ~100 % |
  | + unseen chain v4a → v4m | ≈ +0.0035 | +0.0040 (0.91649) | ~115 % |

  The whole 0.0075 shortfall sits in the two audio-heavy seen steps: path_audio about −0.0047, stacker about −0.0027. The unseen chain (sim-gated) transferred in full. This matches the v4b lesson: holdout laps have train-like audio, test-only laps don't (§14), so seen gates that use audio shape or audio distance are over-optimistic.
- Fix candidates for seen clips on test-only laps: (a) the §14 affine inverse on raw test audio; (b) AdaBN audio (BatchNorm statistics re-estimated on test audio, no labels; `f1slam-b7`, file not on Torch yet); (c) smaller path_audio W/WF there. **Not** the fine-tuned `preds/audio_adapt/test_speed.npz` ("ft"): it is fine-tuned on seen test clips with v4h spans as labels (`src/audio_adapt.py` docstring; `work/audio_adapt/labels.csv`), so on seen clips it echoes v4h and is circular as a stacker input. It stays fine for the unseen rows (no unseen-track labels).
- **Attribution of the 0.0075 (2026-12-01, `work/lb_attr/`, stress probe + test-side probe + synthesis):**
  - Bookkeeping, about −0.0021: the "+0.0145 seen" expectation was a folds figure; the holdout figure for the seen chain is +0.0124 est-LB.
  - Exact-footage dilution, about −0.0010: 638 of 7,108 seen test rows are copied labels and no step moves them (holdout has none). Gain-weighted keep factor 0.9155, so the diluted seen expectation is ≈ +0.0114–0.0120, not +0.0145.
  - Real seen shortfall, about −0.0055: path_audio −0.003…−0.004, stacker −0.0025. Clip-sampling noise on a seen delta is only 0.0002–0.0005.
  - Unseen chain: ≈ 75 % realised against the sum of the docs' own step estimates (≥ +0.0049), not 115 %. Up to −0.0014 of the gap may be unseen.
  - Audio *scale* has ≈ 0 effect on path_audio and the stacker: their profiles are normalised to the clip's own cumulative distance (identical holdout scores at lap sd 0, 0.03, 0.045). It does explain v4b (which reads audio distance).
  - Audio *shape* is noisier on test-only laps (A1 residual sd to the audio profile 2.27 m vs 1.44 m holdout). Matching shape noise on holdout costs the seen chain −0.0008…−0.0024; it explains about half of the path_audio gap.
  - **Test-only laps are out of distribution for frame_align too:** median aff1 0.792 vs 0.912 OOF / 0.911 holdout; 18.6 % below 0.7 (0.8 % OOF, 0.2 % holdout); lower on all 20 tracks. Alignment-implied span delta −3.5 m vs −1.6 m holdout. The stacker moves test-only spans by −1.67 m on average vs +0.02 m on holdout (16/20 tracks negative). Holdout has only 19 clips below aff1 0.75 (stack −0.0129/clip there, weak); test-only has 1,973.
  - Test-side pairs (exact-footage test↔test overlaps, audio-free): every step improves along-track consistency by about the holdout amount, except v4e's end refit, which worsens test-only end boundaries by +1.41 m [+1.12, +1.69] vs +0.22 m on holdout (≈ −0.001…−0.0026 LB).
  - About −0.002…−0.003 is left unexplained (A1 weaker on test-only laps, lateral error, lap-common-mode errors pairs can't see).
  - Working hypothesis: holdout is lap-held-out, but test-only laps behave like unseen sessions (visual, acoustic and probably A1). There is no session ID in the data, so a session-held-out gate can't be built directly.
  - Not recommended: AdaBN audio (log-ratio sd vs span 0.117 vs raw 0.085; moves correct train-touching laps 0.998 → 0.948); shrinking seen rows toward v4a (≤ +0.0006).
- **Diagnostic subs built from this** (`work/lb_attr/syn/build.py`, both 10,440 rows, no NaN, same columns/order as v4m):
  - A `output/sub/sub_cand_A_v4m_ends_v4a_path.csv` (md5 cf2590558d7626a42f3e808d26129085): v4m with x1..y6 of the 6,470 seen non-exact rows from v4a. Expected 0.9131 (0.9100–0.9160). ≥ 0.915 → the path-point step is worthless on test-only laps; ≤ 0.911 → path points are fine and the shortfall is in the ends.
  - B `output/sub/sub_cand_B_v4m_stack_revert_aff075.csv` (md5 c4c4f752d567794dffb83bf0f3f96c7e): v4m with the 1,973 non-exact, non-anchored seen clips with mean aff1 < 0.75 reverted to the pre-stack rows (`sub_v4r_pa.csv`). Expected 0.9155 (0.9140–0.9190). ≥ 0.9165 → stacker covariate shift confirmed; then try threshold 0.78 or a continuous gate a = clip((aff1 − 0.65)/0.15, 0, 1).
- **Public LB of A, B and v5m (2026-12-01):**

  | file | changes vs v4m | expected | public LB | Δ vs v4m |
  |---|---|---|---|---|
  | cand_A | v4a path points on 6,470 seen rows | 0.9131 | **0.91330** | −0.0032 |
  | cand_B | stacker undone on 1,973 low-aff1 test-only clips | 0.9155 | **0.91620** | −0.0003 |
  | v5m (Somaditya) | fused A1 under the v4m recipe, seen rows only | holdout +0.0023 | **0.92012** | **+0.0036** |

  - A: v4m's audio-shaped path points are worth +0.0032 on LB, about 52 % of their holdout share (≈ +0.0062). The ends (v4e refit + stacker + RATE/seam/anchors) carry the other +0.0030 of the +0.0062 seen gain, about 55 % of theirs. Neither half is broken; both transfer at about half. Keep the path points.
  - B: on the 1,973 low-aff1 clips the stacker is worth ≈ +0.0003 (a uniform gain would be ≈ +0.0011). Weaker there, not harmful; the difference is at clip-noise level (0.0003–0.0005). The continuous aff1 gate is not worth building (best case ≈ +0.0003).
  - v5m: the A1 swap realised ≥ 100 % of its holdout estimate (+0.0036 vs +0.0023), while every audio- or alignment-driven seen step realised ~50 %. Better A1 on test-only laps is the lever that transfers; seen-step gates should be discounted to about half.
  - From here on, seen-row experiments must be built on v5m, not v4m. The fix candidates in `work/lb_fix/` (abn, aff, w) are built on v4m; any that pass review are LB diagnostics only (paired against v4m 0.91649), to be ported to v5m if positive.

## 25. Seen circuits: session adaptation of A1 on test-only laps (Track A, 2026-12-02)

- **Idea.** Test-only laps behave like unseen sessions (§24). So frames of *other* test clips, pseudo-labelled from v5m, may match a test query better than any train frame does. Visual gains have transferred to the LB in full (v5m).
- **Method** (`src/a1_session.py`, `hpc/a1_session_burst.sbatch`):
  - Pseudo frame positions come from the clip's row. Knots at 0, 0.25T…0.75T and T are set from fs, the six path points projected onto the map, and fe, with linear interpolation in time between knots.
  - Sources are confident clips only: aff1 ≥ 0.85 and A1 track posterior ≥ 0.99. The 638 exact rows and the 519 anchored rows are always included.
  - A query never sees its own clip or its exact-footage chain (`work/overlap/pairs_same.csv`).
  - The best 16 pseudo neighbours, with similarity − DELTA, are merged into the 64 cached train neighbours, keeping the top 64. Then `a1_hmm` (REFINE=2) and `chain_a1` (pp) run unchanged.
- **Is there a session effect?** Medians of top-1 similarity, and how often the best pseudo frame beats the best train frame:

  | pool | train top-1 | pseudo top-1 | pseudo wins | pseudo share of sources |
  |---|---|---|---|---|
  | holdout (other holdout laps) | 0.906 | 0.866 | 9 % | 85 % |
  | OOF fold f (other laps of fold f) | 0.903 | 0.874 | 17–19 % | 84–87 % |
  | **test** (other seen test clips) | **0.877** | 0.866 | **33 %** | 38 % |

  Test queries sit further from train and closer to each other, as expected if test-only laps are separate sessions.
- **No-harm check on folds.** OOF fold f takes pseudo frames from the other laps of fold f, using v5m's OOF path_audio rows. Those laps share sessions with the train database, so this measures the cost of label noise, not the gain. A1 OOF with chains, against 0.9269:

  | variant | OOF |
  |---|---|
  | aff1 ≥ 0.85 | 0.9270 |
  | all clips | 0.9271 |
  | **aff1 ≥ 0.85, DELTA 0.02 (`a85d2`, used)** | **0.9274** |

  Track accuracy stays 1.0. No harm; the small gain is within noise.
- **Train-touching test clips** (638 exact labels, 519 anchors): A1 start error gets slightly worse, mean 3.16 → 3.23 m (exact) and 4.02 → 4.13 m (anchors). Those laps are in the train database, so pseudo frames can only dilute there. The final rows of these clips are overwritten by labels and anchors, so this does not reach the submission.
- **Rebuild (`TAG=sess`).** OOF and holdout A1 are unchanged, so the stacker trains on the same rows; only test rows move.
  - `analysis/sess_prep.py` builds the new `a1_test.csv`: 1,607 seen test clips change start/end, median 0.00093 of a lap, about one 5 m bin.
  - Only those clips are re-aligned with `hpc/sess_realign_burst.sbatch`. Unchanged rows are byte-identical, and the aligned optimum barely moves.
  - Then `hpc/v5m_burst.sbatch` runs with `TAG=sess`. Reusing `anchors/anchors_test.npz` from `mlpe_v5m` is valid: it depends only on the query clip set and the train frames.
  - Result: `rebuild/sess_v5m/sub_v5m.csv`, md5 2b66648f78c1de87a6d156146d56b9af. Unseen rows are identical to v5m, tracks agree, and the validator passes. Seam fixes: 3 + 2.
  - Against v5m, 3,993 seen rows change. Start moves have median 0.22 m and p90 2.9 m; path points move a median 0.51 m.
  - Folds and holdout are identical to v5m (0.9390 / 0.9387) by construction.
- **Test-side gate** (`analysis/sess_testside.py`, audio-free; exact-footage test↔test pairs on test-only laps, mean along-track disagreement over the overlap):
  - v5m 4.46 m → sess 4.40 m, B − A −0.063 m, CI95 [−0.083, −0.045] with a bootstrap over 2,284 chains.
  - 21 % of pairs are better and 16 % worse. On the 1,256 pairs that changed: 4.01 → 3.84 m.
  - It is consistent in direction but small. This check can't see lap-common-mode shifts, and that is what session adaptation mainly changes.
- **Public LB (2026-12-02): 0.91985**, which is −0.0003 against v5m (0.92012). That is within clip noise (0.0003–0.0005), so it reads as no gain. It was expected at +0.0005 to +0.001.
  - Pair consistency improved but the LB did not. So the pairs check is blind to what moved: session pseudo-labels shift whole laps together, and this test can't see that.
  - Self-training on v5m's own rows can't correct v5m's lap-level errors; it mostly re-applies them.
  - Not adopted. v5m stays the selection, and session adaptation of A1 is closed. The file is in `output/sub/sub_v5m_sess.csv`.

## 26. Seen circuits: path shape from other laps' telemetry (Track A, 2026-12-02)

- Idea (Codex review, `docs/codex_review.md`): our six points are map-line lookups. At the six fractions, take the xy of
  other train laps covering them, similarity-fit each lap's six points onto the map's six points, use the per-point
  median as the shape (`m6 + w·(median − m6)`). Donors: same track, other folds, one clip per lap, not holdout.
  `analysis/path_shape_tel.py`, `hpc/path_shape_tel.sbatch` (job 52753, 2.5 min), output `work/shape/shape_tel.csv`.
- Folds only (13,066 OOF clips, median 59 donors per clip). Track-weighted s_path:

  | fractions | map line | telemetry median, w = 0.25 / 0.5 / 0.75 / 1.0 | lap-bootstrap 95 % at w = 1 |
  |---|---|---|---|
  | true | 0.9852 | +0.0013 / +0.0025 / +0.0034 / +0.0038 | [+0.0036, +0.0040] |
  | predicted (v5m OOF rows) | 0.9380 | +0.0005 / +0.0008 / +0.0010 / +0.0011 | [+0.0009, +0.0013] |

- So the car's line does repeat across laps, but at our fraction errors (~4 m per point) most of the gain is lost:
  +0.0011 s_path ≈ +0.0005 clip score ≈ +0.0005 LB at full transfer. Below Codex's own bar (+0.004 true / +0.003
  predicted) and far below the submission gate. Not built.
- The gain is concentrated: at predicted fractions Spanish +0.0092 s_path (true fractions +0.022), Qatar +0.0026,
  Chinese / Hungarian +0.0020, United States +0.0018, Belgian +0.0015; 12 tracks ≤ +0.0002. On Spanish the map
  line looks off the 2025 racing line somewhere (worth a look if anyone touches maps). Keep as an optional add-on to
  a combined candidate (w = 1, positive on every track), not as a submission of its own.

## 27. Seen circuits: lap-vote A1, direct span target, end refit off (Track A, 2026-12-02)

Three follow-ups from the Codex review (`docs/codex_review.md`), all on the v5m inputs, all opt-in flags (defaults
unchanged). None submitted.

**Lap-vote A1 (idea 2).** The kNN keeps the top 64 frames; several can come from one reference lap.
- `analysis/knn_lapid.py` recovers each neighbour's lap from its stored (track, fraction): 90.5 % resolve to one lap,
  9.5 % are ambiguous (the same float32 fraction on several laps; left unmerged). Output `work/lapvote/a1_knn_emb_lap.npz`.
- Repeated votes are common: on OOF frames the top-1 neighbour's own lap holds 4 of the 64 slots (p90 8) and 26 % of
  its track's softmax weight (p90 56 %). A 25 m merge removes 22 of 64 neighbours per frame.
- `a1_hmm.py` / `chain_a1.py` `LAPDEDUP=1 LAPBIN=<m>` (env `A1_LAPFILE`): within one (frame, lap, LAPBIN bin) only the
  max-weight neighbour votes. Job 52778, OOF paired against `preds/A1_mlpe_r2` / `A1_mlpe_chain_pp`
  (`analysis/lapvote_compare.py`, track-weighted, lap bootstrap):

| LAPBIN | HMM | chain (pp) |
|---|---|---|
| 10 m | +0.0001 [+0.0000, +0.0002] | +0.0002 [+0.0001, +0.0003] |
| 25 m | +0.0002 [+0.0001, +0.0004] | +0.0003 [+0.0001, +0.0004] |
| 100 m | +0.0003 [+0.0001, +0.0005] | +0.0002 [+0.0000, +0.0005] |

  No track flips (track acc 1.0 both). Real but far below Codex's +0.002 pass rule, and the stacker usually absorbs
  part of an A1 gain. **No-go**; not worth the 180-task alignment rebuild. Not tried: a wider list (K > 64, GPU kNN
  rerun) to refill the slots the merge frees.

**Direct span target (review section 3).** `end_stack.py SPAN_MODE=1`: end shift = start shift + a direct model of
the signed span error; `SPAN_MODE=2`: mean of that and the separate end model. Job 52782 (`hpc/ends_ab.sbatch`), same
inputs and `PATH_TARGET_DT=0.02` as v5m, so v5m's stacker run (job 52734 task 0) is the paired baseline.
- Span-error prediction corr 0.586 direct vs 0.563 implied by the two separate models.
- SPAN_MODE=1: OOF 0.9389 → 0.9393 (paired +0.0004 [+0.0003, +0.0005], all 5 folds +0.0002…+0.0004), holdout
  0.9386 → 0.9392; e_span median 4.79 → 4.70 m. SPAN_MODE=2: OOF +0.0003 [+0.0002, +0.0003], holdout 0.9390.
- Test-side pairs (`analysis/sess_testside.py`, audio-free, 3,371 test-only pairs): SPAN_MODE=1 +0.031 m
  [+0.013, +0.048] (slightly worse), SPAN_MODE=2 −0.002 m [−0.011, +0.007].
- Below the gate. Keep SPAN_MODE=2 as an optional add-on to a combined candidate.

**End refit off (review section 3; §24 found v4e's end refit worsens test-only end boundaries by 1.41 m).**
path_audio rerun with `WF=0` (A1's ends kept, path still audio-fitted), then the v5m stacker and rebuild.
- Pre-stack OOF 0.9333 → 0.9327, but after the stacker OOF 0.9389 → 0.9389 and holdout 0.9386 → 0.9383: the stacker
  recovers what the refit gave on folds.
- Test-side pairs: −0.103 m [−0.144, −0.063] (better; pairs better 35.7 %, worse 28.8 %).
- Folds cannot see the test-only effect, so only an LB A/B can decide. Candidate on burst:
  `rebuild/endsab_wf0/sub_v5m.csv` (md5 d9760551…, 10,440 rows; unseen rows identical to v5m; 6,470 seen rows moved, path points median 0.7 m).
  Caveat: §25's test-side improvement did not show on the LB (−0.0003).
- **LB A/B (2026-12-02): 0.91991 vs v5m 0.92012 (−0.0002).** Not adopted; the end refit stays. Second time a
  test-side pair gain did not transfer to the LB (§25 −0.0003), so that check is not a usable gate on its own.

## 28. Seen circuits: local-feature re-ranking of A1 candidates (Track A, 2026-12-02)

- Idea (Codex review, top slot): verify A1's kNN candidates with local features and let geometric support re-rank
  them. `analysis/rerank_lf.py` (plan / feat / match / merge), `hpc/rerank_pilot.sbatch` (job 52814, CPU only, about
  10 min on 4 nodes). `a1_hmm.py RRG=<g>` adds `g * log1p(inliers)` to a candidate's softmax logit (`A1_RRFILE`);
  `RRONLY=1` lets only verified candidates vote in verified frames. Defaults unchanged.
- Setup: 600 random OOF clips (27,055 sampled frames). Per frame, the top 8 candidates with distinct (reference lap,
  25 m bin), whose database frame is known (`knn_lapid.py` now also saves `nbr_frame`). SIFT (400 features) on the
  scenery band at 960x540 (top 248 rows), ratio test 0.8, matches moving < 1.5 px dropped (halo, TV graphics),
  MAGSAC fundamental matrix at 1.5 px. 158k frames described in 9,893 clips (about 1.3 s per clip).
- Frame level: inliers fall with the candidate's position error (mean 74 at < 5 m, 69 at 5–15 m, 57 at 15–50 m, 39
  beyond 50 m, 15 on a wrong track), but they add little on top of descriptor similarity. Top pick within 10 m:
  similarity alone 0.7935, best blend 0.7984 (g = 2), inliers alone 0.7740; best of the 8 candidates 0.9837. The
  relative zoom of a similarity fit on the inliers barely tracks the along-track offset (corr +0.18; residual
  5.84 m vs 6.05 m raw).
- HMM level, paired against `preds/A1_mlpe_r2` on the 600 pilot clips (track-weighted, lap bootstrap):
  RRG 0.5 +0.0003 [−0.0002, +0.0010]; RRG 1 +0.0004 [−0.0003, +0.0013]; RRG 2 −0.0003 [−0.0011, +0.0009];
  RRG 1 + RRONLY +0.0004 [−0.0003, +0.0013]. No track flips; start median 4.52 → 4.43 m.
- **No-go.** Not significant and an order below the +0.002 pass rule. The global descriptor already finds the right
  place; what is missing is metre-level position within it, and match counts carry little of that. Not tried: a
  learned matcher (SuperPoint/LightGlue needs a GPU and an install; not in the burst env), or using matched geometry
  to estimate the along-track offset directly (frame_align already does fine alignment downstream).

## 29. v5m-base experiments on Torch: reproduction, add-ons, QPTS, fix review, unseen stress stacker (2026-12-02)

Workflow `wk9l1mq5d` (this session); work dirs under `/scratch/pa2753/f1/work/`; code copy `repo_b` = track-b 45da834.

- **v5m reproduced on Torch** (`work/v5m_torch`, README there). Fused-A1 frame_align SEG 2/1/4 (QSTEP=2) + a SEG=2 `QPTS=1` array. path_audio rows, the stacker output (`sub_v4h2_3align.csv` ffb672ee…) and `sub_v5l.csv` (15f62e73…) are byte-identical to v5m's. **The stacker needs `PATH_TARGET_DT=0.02`**: v5m predates the path-timing fix, and the new default 0 moves path points by a median 0.72 m. The anchor stage is not byte-identical: 514 anchored rows here vs 519, 62 rows differ, probably NCC ≥ 0.995 matches at the threshold on other hardware. Passing v5m's own `output/a1_mlpe/v5m_anchor_rows_v5l.csv` (`ANCHOR_ROWS=`) gives 02abf6e6… exactly. Reuse: `stack.sh` (end_stack on the v5m base, env passes through) and `post.sh <stacker csv> <dir>` (assemble → seam → anchors → merge → seam).
- **Add-ons on the v5m base** (`work/addons`, scored by `analysis/addon_eval.py`, paired lap-bootstrap 95 % CI, est-LB = Δ × 20/23):

  | arm | folds Δ | holdout Δ | holdout est-LB |
  |---|---|---|---|
  | SPAN_MODE=2 | +0.00029 [+0.00024, +0.00034] | +0.00036 [+0.00025, +0.00047] | +0.00031 |
  | SIFT end features | +0.00031 [+0.00020, +0.00043] | +0.00039 [+0.00010, +0.00066] | +0.00034 |
  | telemetry path shape w = 1 | +0.00055 [+0.00045, +0.00065] | +0.00042 [+0.00015, +0.00070] | +0.00036 |
  | shape w = 1.5 | +0.00035 | +0.00015 (CI spans 0) | +0.00013 |
  | PATH_TARGET_DT=0 | +0.00003 | −0.00005 | −0.00004 (excluded) |
  | span2 + SIFT + shape | **+0.00114 [+0.00099, +0.00129]** (5/5 folds, 20/20 tracks) | **+0.00112 [+0.00072, +0.00149]** (17/20 tracks) | **+0.00097** |

  SIFT is positive here (+0.0004 holdout) though f1slam-b7 saw +0.0001 with old-A1 alignment features; the fused-A1 alignment base differs. Shape plugs in as post-processing of the stacker's final six points (`analysis/path_shape_tel.py` APPLY mode; donors are other-fold, non-holdout train laps; test uses all train telemetry). The combination misses the +0.001 gate by 0.00003. Built anyway as the one LB candidate: **`output/sub/sub_v5n_span2_sift_shape.csv`** (md5 7dd9321f93d8a95b9a040c4c9dcf9461), anchors pinned to v5m's rows; 5,951 rows differ from v5m, all seen non-exact; path points move median 1.10 m (p90 2.31, max 7.13). An adversarial review recomputed every gate number from the per-clip files with its own bootstrap, found no leakage, and rated multiple testing as mild (about 9 arms). Expected LB ≈ 0.9205 (0.9203–0.9210); span and SIFT read audio/alignment and may realise 25–58 %, shape uses no audio and should transfer best. Read: ≥ 0.9204 → add-ons transfer, run the shape-only ablation next (`hpc/f1b_addon_post.sbatch shape_xa base/stack_shape_w1.0.csv <v5m anchor rows>`, holdout est-LB +0.00036 alone); ≤ 0.9199 → close stacker-level add-ons.
- **QPTS path-point alignment features in the v5m stacker: closed.** Folds 0.9389 → 0.9390 (+0.00008 [−0.00006, +0.00022]), holdout 0.9386 → 0.9385 (−0.00009 [−0.00042, +0.00024]). Same null as v4i on the old A1. No file built (`work/qpts`).
- **Fix candidates abn / aff / w (v4m-based): all closed, none ported** (review only). Controls reproduce v4m byte for byte; each changes ~6,400 seen only==1 rows by a median ~1 m. abn keeps the AdaBN shape damage (§24); aff's scale part is a no-op for the scale-free pipeline and §14 preferred a global scale over the clip-level inverse affine; w has a measured cost of about −0.0026 est-LB.
- **Unseen stress-simulation stacker (Codex): closed.** Mixed clean/biased/shrunk sims (`analysis/unseen_stress.py`, `hpc/unseen_stress_{sim,an}.sbatch`) beat the production stacker by +0.0006 track-mean under stress (both seeds, both triples, clean loss nil) against a +0.005 bar; ≈ +0.00006 LB. The stacker cannot read audio bias or shrink from its features.
- **Shift proxy (Codex "validate incremental gain under shift"): fails, closed.** Per-circuit aff1-band reweighting of paired per-clip deltas to the test-only band mix (exact rows 0, anchored pass-through, K = 10 pooling), on holdout and on OOF (`work/proxy`, independently re-implemented and reproduced to 5 decimals in `work/proxy_verify`). Backtest on 7 public-LB deltas (est-LB):

  | case | LB | plain holdout | proxy holdout | proxy OOF |
  |---|---|---|---|---|
  | path_audio v4a→v4e | +0.0016 | +0.0050 | +0.0073 | +0.0107 |
  | stacker v4e→v4h | +0.0037 | +0.0068 | +0.0037 | +0.0060 |
  | RATE+seam+anchors (approx) | +0.0009 | +0.0013 | +0.0017 | +0.0009 |
  | A1 swap v4m→v5m | +0.0036 | +0.0023 | +0.0065 | +0.0009 |
  | cand_A | −0.0032 | −0.0065 | −0.0060 | −0.0104 |
  | cand_B | −0.0003 | −0.0000 | +0.0019 | −0.0016 |
  | v4b | −0.0023 | +0.0030 | +0.0029 | +0.0017 |

  Mean |error|: plain holdout 0.0024, proxy 0.0028 (holdout) / 0.0038 (OOF), against a pass bar of 0.0012. It gets path_audio < stacker wrong, and no aff1 reweighting can see v4b (an audio-scale effect). Cause: 33 % of test-only clips have aff1 < 0.75, holdout has 18 such clips and OOF 215; 70 % of the test-only mass sits in circuit × band cells with < 10 holdout clips, and where data exist the low-aff1 bands show *larger* path_audio gains, so reweighting inflates rather than discounts. **Best honest estimator: a constant realisation factor on plain holdout est-LB, k ≈ 0.44** (leave-one-case-out error 0.0014; per step: path_audio 0.32, stacker 0.55, RATE+anchors 0.68, cand_A 0.49, A1 swap 1.54). For v5n: +0.00097 × 0.44 ≈ +0.0004 → LB ≈ 0.9205 (0.9204–0.9208), inside the estimator's ±0.0014 scatter.
- **v5n public LB 0.92151 (2026-12-02), new best: +0.00139 over v5m.** Holdout est-LB was +0.00097, folds +0.00114, so it realised 143 % of holdout (the k ≈ 0.44 realisation factor predicted +0.0004). First seen-side stacker step since the A1 swap to realise ≥ 100 %. Updated factor table: path_audio 0.32, stacker 0.55, RATE+anchors 0.68, cand_A 0.49, A1 swap 1.54, v5n add-ons 1.43. The two steps above 1 are the ones built on the fused A1 with its own alignment. Next: shape-only ablation (holdout est-LB +0.00036 alone, audio-free) to split shape from span + SIFT.
  - Built the ablation: `output/sub/sub_v5n_shape_only.csv` (md5 bfd48757d7bbd37c2aed2d80fd92d79f; Torch `work/addons/out_shape_xa`, v5m anchor rows pinned). v5m + telemetry path shape only: path points move on 5,936 seen non-exact, non-anchored rows; start/end and all other rows identical to v5m. Its LB minus 0.92012 is the shape part; 0.92151 minus its LB is the span2 + SIFT part.
  - **Ablation LB 0.92066.** Shape alone +0.00054 over v5m (holdout est-LB +0.00036 → 150 %). span2 + SIFT on top +0.00085 (holdout est-LB of span2+sift +0.00059 → 144 %). Both halves realised above 100 %; neither carried it alone. On the fused-A1 base, stacker-level add-ons transfer in full, unlike the audio steps on the old A1 (25–58 %). Top public score seen 0.935 (another team, method unknown): gap 0.0135.

- **Fused-A1 path points vs v5m's (direct test, `work/a1path`, job f1b_a1path, 2026-12-02): closed.** v5m's starts/ends kept, only x1..y6 swapped to the fused A1's own points (`output/a1_mlpe/a1_{oof.csv,holdout.parquet}`), scored with `analysis/addon_eval.py` against the v5m stacker rows:

  | variant | holdout s_path | holdout Δ [95 % CI] | OOF Δ [95 % CI] |
  |---|---|---|---|
  | v5m (base) | 0.9391 | – | – |
  | A1 path points, w = 1 | 0.9238 | −0.00765 [−0.0086, −0.0067] | −0.00654 [−0.0069, −0.0062] |
  | blend w = 0.5 | 0.9337 | −0.00271 | −0.00203 |
  | blend w = 0.25 | 0.9371 | −0.00102 | −0.00064 (all 5 folds < 0) |
  | fused A1 rows as is | 0.9238 | −0.01345 | −0.01199 |

  Even a 25 % blend loses on both sets. The fused A1 places frames worse than v5m's audio-shaped + stacked points, as with the old A1 (cand_A LB −0.0032, §17 frame alignment 3.9–4.5 m vs 3.8 m). Visual path points need a localiser well under 4 m along-track before they can help.

## 30. Stacker add-ons past v5n (`f1slam-b7`, 2026-12-02)

- Base = v5n (span2 + SIFT + telemetry shape w = 1). Own copy of repo_b in `work/addons2/repo_x`, driver `hpc/f1x_arm.sbatch`
  (end_stack with the v5m settings → shape w = 1 → `analysis/addon_eval.py` against v5n). The `rep` arm reproduces v5n exactly
  (delta 0.00000 on folds and holdout). Gate: holdout est-LB ≥ +0.0005, CI > 0, folds ≥ 0. **Nothing passed.**

  | arm | folds est-LB | holdout est-LB (95 % CI) |
  |---|---|---|
  | `ITER=1200 LR=0.015` | −0.00005 | −0.00016 [−0.00030, −0.00003] |
  | `LEAF=31` | −0.00012 | −0.00029 [−0.00044, −0.00012] |
  | shape weight per track (picked on folds from 0…3) | – | −0.00002 (w = 1 is best globally; 0.5 / 1.5 lower) |
  | donor-timing path points, blended post hoc, w = 0.25 / 0.5 / 1 | +0.00016 / −0.00028 / −0.00242 | +0.00005 / −0.00058 / −0.00310 |
  | donor-timing path features in the stacker (`DONOR=`) | +0.00015 (5/5 folds +) | +0.00003 [−0.00008, +0.00016] |
  | bagging `NBAG=5 MAXF=0.7` | +0.00013 | +0.00002 [−0.00011, +0.00015] |
  | bagging `NBAG=5 MAXF=0.5` | +0.00013 | −0.00007 |
  | bagging 0.7 + `DONOR=` | +0.00032 (5/5 folds +) | +0.00015 [−0.00003, +0.00030] |

- Donor timing (`analysis/trackb_probes/donor_timing.py`, `donor_path.py`): other train laps' time-of-fraction profile between a
  clip's ends places the six interior points. With true ends it is very good (median along-track |err| 3.0 m vs 21.7 m for
  points evenly spaced in fraction), but with predicted ends it adds almost nothing over v5n's audio-shaped points, which
  already carry that information. Also: fe from fs + T via donor pace has median |err| 9.7 m (worse than the stacker; the
  stacker already has donor median span / time as `ms` / `mt`).
- New opt-in flags in `analysis/end_stack.py` (off by default; v5n reproduces): `DONOR=<donor_path tables>` (per-point
  features `p_dd`, `p_dq`, `p_dn`) and `NBAG` / `MAXF` (bag of HGB fits with feature subsampling).
- Best candidate (bag 0.7 + DONOR) is consistently positive on folds but under the gate on holdout (est-LB +0.00015 with
  ~145 % realisation ≈ +0.0002 LB). Not built as an LB file. Stacker-level tuning on this base looks exhausted; the
  remaining error is in the pre-stack ends (audio / alignment), not in the stacker.

## 31. Fine-tuned frame descriptor for path points (Track A pilot, `f1slam-b7`, 2026-12-03) — fails the gate

- Code: `src/ftdesc_frames.py` (crops y 0.07–0.47 at 448×112, every 3rd frame plus the 6 path frames, JPEG,
  `hpc/ftdesc_frames.sbatch`), `src/ftdesc.py` (`train` / `embed` / `loc`), `hpc/ftdesc.sbatch` (GPU),
  `hpc/ftdesc_swap.sbatch` (blend + `addon_eval`), `hpc/ftdesc_burst.sbatch` (burst copy, unused in the end).
- Model: DINOv2-B (`vit_base_patch14_dinov2.lvd142m`, public pretrained weights, timm), last 4 blocks + head
  fine-tuned 3000 steps (bf16, H200, ~3 min). Descriptor = CLS projection ⊕ 2×8 pooled patch grid (768-d).
  Batches: 2 tracks × 8 places × 4 laps (prefer other sessions); positives same track within ±3 m along-track,
  negatives other track or ≥ 8 m. Holdout laps (fold −1) excluded from training and from the database.
- Localisation: each holdout path frame vs train frames of the same track within ±40 m of the v5m-base row
  (`work/addons/base/ho.csv`); best frame per lap with parabolic refine, median of the top 8 laps.
- Holdout along-track error at the 6 path times (2,174 clips, clip median / point median):

| estimate | clip median | point median |
|---|---|---|
| current rows (prior only) | **3.34 m** | 3.25 m |
| zero-shot DINOv2-B, top-8 median | 4.94 m | 4.16 m |
| fine-tuned (`ft1`), top-8 median | 3.75 m | 3.46 m |
| fine-tuned, top-1 lap | 4.74 m | 4.02 m |

- Per-point error correlates 0.71 with the prior's error; even the most confident fifth (smallest top-lap IQR)
  only edges the prior (2.52 vs 2.61 m), the least confident fifth is far worse (5.22 vs 3.95 m).
- Holdout path-point swap vs v5m base (score 0.93862): w1 −0.01112 CI [−0.01235, −0.00992]; w0.5 −0.00255
  CI [−0.00315, −0.00201]; w0.25 −0.00029 CI [−0.00060, −0.00002]. Negative at every weight.
- Verdict: fine-tuning cuts the zero-shot error by a quarter but stays above the current rows; the 3.0 m gate is
  far off. Closed. No test run, no LB file.

## 32. PLAN §12.4 loop closure in `src/drive_match.py` (`f1slam-b7`, 2026-12-03) — not needed, closed without compute

- Code: no explicit closure term. `fit_component` bins `round(a·s/DS) % nb` and correlates circularly, and `place`
  takes `pos % Lc`, so a drive longer than a lap would wrap onto the map (and a wrong scale would misalign lap 2).
  `stitch` has no lap-wrap edge term.
- Why it doesn't matter: `stitch` places clips by along-track offsets from frame matches, so clips of the same stretch
  on different laps land at the same coordinate. A component is a stretch of track, not a time-ordered drive.
  Extent × scale / lap length over all components (`preds/drive_ref15/*_components.csv`; `stitch` is unchanged since):
  test 21 components (dutch 4,213 m, miami 5,345 m, são paulo 4,226 m laps), max 0.34 lap, 0 of 3,323 clips in a
  component over one lap; sim triple 0 max 0.25 lap, triple 1 max 0.33. A closure constraint has nothing to act on.

## 33. PLAN §13.1 depth-selected far-pixel flow as extra yaw features (`f1slam-b7`, 2026-12-04) — fails the gate, closed

**Question.** Do Depth Anything V2 Small far-pixel flow features (the P5 codelab's yaw idea), added to the HistGB yaw model, cut the residual sd and the per-circuit lag spread on held-out circuits?

**Setup.** `src/depth_yaw.py` uses exactly the `flow_feats.py` pair grid (25 fps decode, pair every 5th frame, dt 0.04 s, same `t`). Steps: DA-V2-Small relative inverse depth on frame i (518×294 → 640×360); car/cockpit mask from low temporal std; Farneback flow at 640×360. That gives 11 features per pair: median u/v on far-35 % textured pixels, far-any, left/right halves, near-35 %, farthest-10 %, IQR, coverage, far depth, and the physical `arctan(u/f)/dt` with f = 980 px at 1920 wide. The model gets them plus the same features at t ± 0.2 s. Pilot clips: 400 non-sim `flow_train` clips (train) and 180 held-out clips, 30 on each of the 6 sim circuits. CPU array `f1x_da` (8 shards, about 5 min); gate script `analysis/depth_yaw_eval.py`. HGB hyper-parameters as in `drive_match.py`; truth = heading difference over ±0.1 s.

| arm (180 sim clips) | pooled resid sd (rad/s) | ratio vs prod | median clip corr | best-lag spread (s) |
|---|---|---|---|---|
| production HGB (1,400 clips, `preds/drive_lagc/yaw.npz`) | 0.2050 | 1.000 | 0.880 | 0.22 |
| flow-grid HGB, same 400 clips | 0.2169 | 1.058 | 0.864 | 0.22 |
| flow + depth features, 400 clips | 0.1986 | 0.969 | 0.891 | 0.22 |
| depth features only | 0.2206 | 1.076 | 0.849 | 0.22 |
| physical `arctan(u/f)/dt`, no training | 0.3001 | 1.464 | 0.792 | 0.08 |

Per-circuit best lag for flow+depth is −0.30/−0.28/−0.08/−0.10/−0.30/−0.10 s (hungarian/singapore/british/japanese/canadian/bahrain); the physical yaw gives −0.36/−0.32/−0.28/−0.30/−0.34/−0.32. Physical yaw gain (lstsq slope of truth on phys) is 0.60–0.85 and r 0.71–0.90 per circuit, close to the codelab's numbers.

**Reading.** The depth features carry real yaw information: on the same 400 clips they cut sd by 8.4 % (0.917 × flow-only), and with 1,400 clips they might reach about −8 % vs production. That is far from the −30 % gate. The lag spread doesn't move for any learned arm (0.22 s). The physical yaw has a tighter spread (0.08 s, still above 0.05) but 46 % more residual. So the per-circuit lag is partly something the learned model picks up, not removed by adding depth. An L2 rebuild could gain at most about +0.001 LB (PLAN 13.1 ceiling) and the gate is clearly failed, so I stopped at the pilot.

**Verdict.** Fails both criteria (sd ratio 0.969 vs ≤ 0.70; lag spread 0.22 vs ≤ 0.05). Closed; no L2 rebuild, no LB file. Model declared for the report: Depth Anything V2 Small, https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf (Apache-2.0).

## 34. v5o public score (2026-12-07)

- **v5o public LB 0.92169, new best: +0.00018 over v5n (0.92151).** File `output/sub/sub_v5o_exactxy.csv` (md5 591cd4ca…) = v5n + same-lap telemetry xy copied onto 399 of the 638 exact-footage test rows (`analysis/exact_xy_copy.py`, PLAN §14.0). Estimate was +0.0004, so it realised 45 %, in line with the earlier seen-side factors (0.32–0.68). Any later build re-applies `exact_xy_copy.py build` as its last step and is compared against v5o, not v5n.

## 35. PLAN §14.3 O3: Dutch drive 9 circuit identity from appearance (2026-12-07) — Dutch confirmed, no change, closed

`analysis/drive_identity.py` (Torch CPU, ~2 min; output `work/drive_identity_test.csv`). Frames = MegaLoc PCA-512 from `bundle/a1_features_unseen_and_sim.npz`. Each component is compared with the *other* labelled components of its set: top-5 frame-neighbour votes (v), median best cosine per frame (b), and cosine of mean descriptors (m). Labels: sim = true circuit (`train.csv`); test = components where the yaw drive fit and the old geometry HMM agree.

- **Validation on the sim triples:** votes 33/33 (sim0) and 28/28 (sim1) components correct (3,217 clips); mean descriptor also 61/61, smallest winning margin 0.133.
- **Drive 9 (comp 9, 110 clips; drive fit Dutch, geometry HMM São Paulo):** m dutch 0.561 / são paulo 0.281 / miami 0.244 (margin 0.28, above every sim margin); votes dutch 0.59 / são paulo 0.24 / miami 0.17. **Dutch, not Miami** → production (drive fit) is right, the −0.011 risk is gone.
- The other drive-vs-geometry disagreements also side with the drive fit: comps 6, 13, 21 (268 clips) vote Miami 0.83–0.94; comp 15 votes Dutch 0.999. Comps 8 and 11 (148 clips) are weak: votes lean São Paulo (0.65) but m favours Dutch (margins 0.115, 0.098, below the sim minimum). Votes are biased toward São Paulo for Dutch queries: the labelled Dutch pool is only 147 clips vs ~1,750 São Paulo, and even agreed-Dutch comp 5 votes São Paulo 0.71. Left unchanged.

## 36. PLAN §14.3 O4: test-only laps are a different car (2026-12-07) — yes; report material, no build change

`analysis/cockpit_band.py` (Torch CPU, 64-task array ~10 min; output `work/cockpit/cockpit_match.csv`). Per clip: bottom 45 % of 5 frames
(10…90 % of the clip), per-pixel median (static cockpit stays, scenery washes out), 64×24 RGB, mean-centred cosine. Per seen circuit,
each clip's best cosine to a train clip: train queries against *other laps* only; test clips against all train clips of the circuit.

| group | n | best cos median [p10] | share below the circuit's train p10 |
|---|---|---|---|
| train, other lap | 15,240 | 0.971 [0.937] | 0.10 |
| test, lap touches train (overlap ≥ 0.995) | 638 | 0.972 [0.940] | 0.08 |
| test-only laps | 6,470 | **0.477 [0.341]** | **0.84** |

- Holds on every circuit (test-only median 0.32–0.55, train 0.95–0.99). All train laps share one cockpit per circuit; test-only laps don't match it.
- So the test-only-lap shift (audio +2.25 % long, aff1 0.79 vs 0.91, §14) comes from **other cars/onboards**: different engine note and camera mount.
  This explains why seen audio steps realise ~50 % of holdout gain on LB and why fine-tuning on test-only pseudo-labels helped (§26).
- The halo-row feature saturated (same value for all groups), so it gives no mount-height estimate; the vertical-shift search in `frame_align` stays untested.
- Too late for 9 Dec. Report: train/test domain shift = car identity, not session.

## 37. PLAN §14.3 O2: lap-vote A1 (`LAPDEDUP=1 LAPBIN=25`) in a full v5n rebuild (2026-12-09) — fails the gate, v5o stays

Rebuild on Torch `work/o2` (copy of `work/v5m_torch` + the v5n add-ons): teammate's `A1_mlpe_chain_pp_lap25` oof/holdout/test (release
`a1-mlpe-lap25`) → path_audio → frame_align seg1/2/4 (180 tasks; one Qatar chunk ran on a slow node and was re-split 9- then 27-way) →
end_stack SPAN_MODE=2 + SIFT → path_shape_tel w=1 → post.sh with the v5m anchor rows → `exact_xy_copy.py build` (run on Torch in `work/o2/xy`).
Test A1 input: lap25 on seen rows, old values kept on unseen (3,332), exact (638) and overlap-copy rows (520, proxy for the burst-only overlap_test.csv).

| set | v5n | O2 | delta [paired 95 % CI] |
|---|---|---|---|
| OOF (13,066) | 0.94007 | 0.94014 | +0.00007 [−0.00007, +0.00022]; folds +0.00024 / +0.00016 / −0.00017 / +0.00011 / +0.00006 |
| holdout (2,174) | 0.93974 | 0.93964 | −0.00010 [−0.00037, +0.00019] |

- Fails §14.4 (CI includes 0 and holdout drops). The A1-level gain (+0.0002/+0.0003, §27) is mostly absorbed by frame_align + the stacker.
- Candidate `output/sub/sub_v5p_lap25_exactxy.csv` (md5 c142cbae…, not committed): vs v5o it changes 5,951 seen rows (median fraction shift
  0.00015, p90 0.00044); anchor 519 rows and exact rows identical to v5o; no track changes. Not a final selection; v5o stays.
- **Public LB 0.92140** (user-reported, 2026-12-09): −0.00029 vs v5o (0.92169). Confirms the gate; worse than the holdout
  estimate (−0.00008). Lap-vote A1 is closed.

## 38. v5q: 50/50 blend of v5n and the lap-vote rebuild (2026-12-09) — passes the gate

The O2 rows lose alone, but their errors differ from v5n's, so averaging should help. `analysis/blend_rows.py`
(circular mean of fractions, linear mean of x1..y6) on the stacker+shape rows (`work/addons/span2_sift/*_shape_w1.0.csv`
vs `work/o2/stack/*_s.csv`), scored with `analysis/addon_eval.py` (Torch `work/blend`):

| arm (w = weight on O2) | OOF delta vs v5n [95 % CI] | holdout delta [95 % CI] |
|---|---|---|
| w 0.25 | +0.00022 [+0.00018, +0.00026], folds all > 0 | +0.00017 [+0.00009, +0.00024] |
| **w 0.50** | **+0.00031 [+0.00023, +0.00038]**, folds +0.00043 / +0.00034 / +0.00024 / +0.00031 / +0.00030 | **+0.00021 [+0.00007, +0.00035]** |
| w 0.75 | +0.00024 [+0.00013, +0.00036] | +0.00012 [−0.00009, +0.00033] |
| w 1.00 (O2 alone) | +0.00007 [−0.00007, +0.00022] | −0.00010 [−0.00037, +0.00019] |

- w 0.5 passes §14.4 (both CIs > 0, all folds up). w was picked on OOF; holdout agrees. Est-LB +0.0002…+0.0003; seen
  steps have realised about half on LB, so expect about +0.0001.
- Test: blend of the two test stacks → `post.sh` (ANCHOR_ROWS = v5m rows) → `exact_xy_copy.py build` (399 copied).
  `output/sub/sub_v5q_blend50.csv` md5 ce47fbee19a5e8c74d2c30ed1df72037 (not committed). vs v5o: the same 5,951 seen rows
  as v5p change, each exactly halfway between v5o and v5p (fraction error ≤ 1e-6); unseen, anchor and exact rows identical;
  no track changes.
- **Public LB 0.92175** (user-reported, 2026-12-09): +0.00006 vs v5o (0.92169), new best. Direction confirmed; about half
  the +0.0001 expected, within public noise.
- **v5r: 3-way equal blend** (v5n + O2 + `work/addons2/bag5_f07_don`, the §30 bagging+DONOR stacker that missed the gate
  alone), `work/blend/blendn.py`. Vs v5q: OOF +0.00013 [+0.00010, +0.00016], folds +0.00015 / +0.00017 / +0.00014 /
  +0.00017 / +0.00014; holdout +0.00009 [+0.00003, +0.00016] → passes. Other arms vs v5q: O2 weight 2 of 4 +0.00012 /
  +0.00007; bag+O2 only +0.00017 / +0.00008 (holdout CI spans 0); 5-way with leaf31/it1200 +0.00005 / −0.00002.
  `output/sub/sub_v5r_blend3.csv` md5 f39294eb9c61dbfe279c7d8fb783e205: same 5,951 seen rows changed as v5q
  (|Δfraction| vs v5q median 3e-5, max 0.0016); everything else identical to v5o.
- **v5r public LB 0.92195** (user-reported, 2026-12-09): +0.00020 vs v5q, +0.00026 vs v5o. New best; larger than the
  +0.00004 expected.

## Running now (claims, so we don't duplicate)

- *Done 2026-12-04:* PLAN §13.1 depth far-pixel yaw features (`f1slam-b7`) — fails the gate, see §33.
- `f1slam-b7`, 2026-12-03: PLAN §12.4 loop-closure check. **Done, not needed: no unseen or sim component exceeds 0.34 lap (§32).** No f1x_ jobs running.
- `f1slam-b7`, 2026-12-03: fine-tuned frame descriptor (Track A pilot). **Done, fails the gate (§31).** No f1x_ jobs running.

- `f1slam-b7`, 2026-12-02 22:00–23:05: stacker add-ons past v5n. **Done, nothing passed the gate (§30).** No f1x_ jobs running.
- Mine (`Running experiments` session): v5m-base experiments and shift proxy done (§29); nothing running. v5n submitted (LB 0.92151). Ablation for upload: `output/sub/sub_v5n_shape_only.csv`.
- `f1slam-b7`, claimed 2026-12-02 01:00 (accepted split): PLAN §12 items that touch `src/drive_match.py`, in order: §12.3 wrap/sign audit, L3 robust likelihood, L1 essential-matrix VO yaw (Torch CPU, jobs `f1x_vo*`, dir `work/vo`), then L2 and L4 if L1 passes. Code changes are opt-in env flags only, so v5m's unseen rows still reproduce.
  - SIFT end features: stacker A/B already done ("SIFT end features in the stacker: no gain" above): +0.0002 folds, +0.0001 holdout with the Torch align_seg{2,1,4}full features. Worth repeating only on the fused-A1 align base if that one differs.
- `f1slam-b7` (other session): SIFT end features in production (CPU). Gate passed against the stacked holdout prior (`work/lb_attr/testside/ho_stack_v4r.csv`, 117 ends), median |err| stacked → 0.5 blend: ≤ 40 m/s 2.84 → 2.05 m; 40–65 m/s 4.21 → 4.56 (worse); 65+ m/s 5.45 → 4.54; overall 3.89 → 3.79. LightGlue gives nothing below 40 m/s. Search is centred ±30 m on the stacker's pre-stack rows: `oof_rows_v4r.csv` (OOF), `ho_rows_v4r1.csv` (holdout), `preds/sub/sub_v4r_pa.csv` (test, md5 07efc580…). Reference exclusions: OOF queries skip the same (track, group_id) and all holdout laps; holdout queries skip holdout laps; test queries use every train clip. Output per clip end: (sift_frac, n_inl, ok). Next: added as stacker features → gate on folds and holdout → LB A/B against v4m.
  - Rebased on the Track A handoff (2026-12-02): the v4r and v5m pre-stack centres differ by median ≈ 1 m (p90 5–8 m), well inside the ±30 m window, so the v4r run (`work/sift_ends/`, 64 shards) stays valid. The 1,579 ends whose centre moved > 10 m (test 735, OOF 690, holdout 154; list in `work/sift_moved.csv`) are re-run on the v5m centres with `SIFT_PRIOR=v5m SIFT_ONLY=…` (`hpc/sift_patch.sbatch` → `work/sift_ends_v5m/`) and replace the v4r values for those ends. Stacker gate and LB A/B are now against v5m. If Track A's test-session adaptation is adopted, only the test ends whose centre moves again need the same patch.
- **Handoff from Track A (2026-12-02): new-A1 rows for v5m are in `output/a1_mlpe/`** (MD5SUMS inside). Rebase SIFT end features and the audio-fix candidates on these, not on the v4r/v4m rows:
  - `a1_oof.csv`, `a1_holdout.parquet`, `a1_test.csv`: fused A1 (MegaLoc + PE-core + chains), `analysis/rebuild_inputs.py` format. Seen OOF 0.9269 (old 0.9226).
  - `v5m_oof_rows_v4e.csv`, `v5m_ho_rows_v4e.csv`, `v5m_sub_v4e_pathaudio_ends.csv`: pre-stack rows (path_audio RATE=1) on the new A1. These replace `oof_rows_v4r.csv` / `ho_rows_v4r1.csv` / `sub_v4r_pa.csv` as the ±30 m SIFT search centres.
  - `v5m_sub_v4h2_3align.csv`, `v5m_sub_v5l.csv`, `v5m_anchor_rows_v5l.csv`, `v5m_sub_v5m.csv`: the rest of the v5m chain (v5m = LB 0.92012, md5 02abf6e6…). LB A/Bs pair against v5m from now on.
  - Same files on burst: `/scratch/ss20288/f1/work/handoff_mlpe/`.
- Not touching: A1 / chains / backbone fusion (Track A, yours).
- **Track A (Somaditya), claimed 2026-12-02: test-session adaptation of A1 on seen circuits.** Done: §25, LB 0.91985 (−0.0003 vs v5m), not adopted; closed.
  - Method: confidently placed seen test frames get pseudo lap positions from v5m rows. Sources are the 638 exact rows, the 519 anchored rows, and high-aff1 rows. Those frames are added to the train kNN database for test queries only. The query's own clip and its exact-footage chain are excluded. Test clips are then re-decoded with the A1 HMM and chains, and the result is rebuilt with `hpc/v5m_burst.sbatch` under a new TAG.
  - OOF and holdout A1 stay unchanged. The gate is the test-side pair and anchor check from §24, then an LB A/B against v5m.
  - Not touching: audio (speed model, audio_adapt, AdaBN, affine), the SIFT/LightGlue end features, the unseen circuits (`drive_refine.py`, `pseudo_refine.py`), or the stacker.
  - If adopted, the pre-stack test rows change. Any SIFT test search centres would then need to be rebuilt from the new `v5m_sub_v4e_pathaudio_ends.csv`.
- **Track A (Somaditya), claimed 2026-12-02: Codex review follow-ups (docs/codex_review.md).**
  - Done, §27. Lap-vote A1 (mine): no-go (+0.0002…+0.0004 OOF).
  - Two read-only A/Bs in your area, opt-in flags only (defaults unchanged, v5m reproduces): direct span residual in the stacker (`end_stack.py SPAN_MODE=1/2`) and path_audio with the end refit off (`WF=0`). Job 52782, outputs in `rebuild/endsab_*` on burst. Results in §27: span +0.0004 OOF (below gate); end refit off is fold-neutral but better on test-side pairs; LB 0.91991 (−0.0002 vs v5m), not adopted.
  - Done, §28. Local-feature re-ranking of A1 candidates (mine): no-go (+0.0004, CI includes 0, on 600 OOF clips).
  - Not touching: unseen circuits, the unseen stacker, audio, SIFT/LightGlue end features, LB attribution.

## Next

1. Submit v4m (expected ≈ 0.924). Fallbacks: v4l ≈ 0.924, v4k ≈ 0.923–0.924, v4j ≈ 0.923.
2. Stack v4e's path/end refit on your Track A chain rows once they're shareable. That's the main route left to 0.92: the remaining seen loss is start/end.

### SIFT end features in the stacker: no gain (2026-12-01)
- A/B with `hpc/sift_stack_gate.sbatch off|on` on the v5m pre-stack rows (`output/a1_mlpe`), same settings as `step_end_stack`, Torch align_seg{2,1,4}full features on both sides. SIFT features: `work/sift_ends` (64 shards, 44,696 ends, ok 0.96) patched by `work/sift_ends_v5m` (1,579 ends whose centre moved > 10 m).
- Folds, ends+path: 0.9391 → 0.9393 (+0.0002). Holdout, ends+path: 0.9387 → 0.9388 (+0.0001); e_start median 3.64 → 3.55 m, e_span 4.85 → 4.79 m. OOF pred corr start 0.421 → 0.430, end 0.516 → 0.527.
- Verdict: within noise, and seen gains reach LB at about half strength, so it isn't worth an upload. The hook in `analysis/end_stack.py` (`SIFT=` env) stays off by default.

### PLAN §12 drive_match items: wrap/sign audit, L3, L1 (2026-12-02, `f1slam-b7`)
Noisy sim (`hpc/dm_sim_ab.sbatch`: NOISE_LAP 0.02, NOISE_CLIP 0.03, YAW_LAG 0.15, REFINE=1 R_SD=15; drive pipeline before the stacker; outputs `work/vo/dm_<tag>`). All new flags are off by default, so v5m's unseen rows don't change.

| run | sim score (both triples) |
|---|---|
| base | 0.8542 |
| `YSIGN=-1` (yaw sign flipped) | 0.1865 |
| `BINFIX=1` (offset bins at L/n instead of 5 m + map arc→`fraction`) | 0.8536 |
| `BINFIX=bins` | 0.8543 |
| `BINFIX=frac` | 0.8534 |
| `ROBUST=1` (Student-t ν=4, IRLS in the fit) | 0.8548 |

- **§12.3 audit passes.** The sign is right: corr(heading rate, map k·v) = +0.94…+0.97 on all 20 circuits, and a flipped fit collapses. The wrap is circular (FFT correlation, `% Lc`). Two small mismatches turned up: fit offsets use 5 m bins, but map bins are L/n (end-of-lap error L − n·5 = 0–4.75 m; dutch 2.6, miami 0.07, são paulo 0.5); and the map's `fraction` column differs from arc length / L by up to 3.8 m (hungarian). Fixing either doesn't help (refine with R_SD = 15 absorbs the first), so both fixes stay off.
- **L3 robust likelihood: fail.** +0.0006 against a +0.002 bar.
- **L1 essential-matrix VO yaw: killed.** `analysis/trackb_probes/vo_yaw.py`: 200 clips, pair failures 11 % (median 5 %). Residual sd of yaw rate vs telemetry: VO 0.416 rad/s vs HGB 0.162 (2.3× worse). Per-circuit best-lag spread: VO 0.68 s vs HGB 0.20 s. Per-pair corr with the true heading change has median 0.01, varying from −0.3 to +0.7 between clips. Even the median horizontal SIFT flow on the same band only reaches corr 0.5–0.7 (`vo_dbg.py`). Sparse geometry on the top band can't beat the learned dense-flow yaw. L2 and L4 were gated on L1, so they don't run.
