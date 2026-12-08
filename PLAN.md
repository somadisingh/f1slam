# F1-SLAM — Research synthesis and two-track solution plan (v2, 2026-11-30)

Kaggle: https://www.kaggle.com/competitions/f-1-slam-cs-gy-6643-fall26 · Repo: github.com/somadisingh/f1slam
v1 → v2: revised after the devil's-advocate / editorial review (`output/research/REVIEW_plan_v1.md`,
verdict MAJOR REVISION: validation protocol, provenance, metric reading) and split into two independent tracks.

**How to read this.** §1–§3 are the shared evidence. §4 is the shared foundation (Phase 0, already mostly
built). **§5 Track A and §6 Track B are independent**: each needs only Phase 0 files and the raw data,
produces a complete standalone submission, and never waits for the other track. §7 (fusion) is the only
joint phase. Provenance tags: **[measured]** our runs, **[lit]** a cited paper in `output/research/`,
**[inferred]** our reasoning, to be tested.

---

## 0. Where we are and who owns what (updated 2026-12-02; supersedes the ownership lines in §4–§6)

**Score.** Public LB best **0.92151** (v5n = v5m + `SPAN_MODE=2` + SIFT end features + telemetry path shape, 2026-12-02,
`docs/trackB_log.md` §29; +0.00139 over v5m 0.92012, the v4m recipe on the fused A1, which was +0.0036 over v4m 0.91649;
v4m was expected at ≈ 0.924 and that shortfall sits in the audio-heavy seen steps, §24). Kaggle closes **9 Dec 2026 23:59**; report + code ZIP due **16 Dec**.

**What actually got built vs this plan.** The plan's B2 (speed model, with audio), B4 (test-only circuits by
geometry) and X1/S2 (label copy from shared footage) were done and carry most of the score. Most later gains came from
work the plan did not have: audio-shaped path points + end refit, fine frame alignment against other laps, a residual
end/path stacker (which took the place of §7's product-of-experts fusion), the learned distance→fraction rate
(`RATE=1`), the lap-seam fix, partial train-footage anchors, per-circuit yaw lags, an unseen-circuit residual stacker
and test-audio fine-tuning (all in `docs/trackB_log.md`). Not done and dropped: B1 (DPVO / SEA-RAFT noise), video
motion models and B3's motion-only submission (audio replaced them), §7 calibrated fusion, S1 metadata check.

**Ownership.** The split moved from "appearance vs motion" to "visual localiser vs everything downstream of it".

| Area | Owner | Scope |
|---|---|---|
| **Track A: seen-circuit visual localiser** | Somaditya | A1 and its upgrades: descriptors (MegaLoc + PE-core fusion), kNN/HMM decoding, test↔test chains, any new localiser (A2/A3, fine-tuned descriptors, local-feature matching of frames against train frames). Delivers the **A1 handoff** below. Also rebuilds Track B's seen pipeline on a new A1 (`hpc/rebuild_v4e_v4j.sh`, `hpc/v5m_burst.sbatch`) and reports the gate numbers. |
| **Track B: seen refinement layers** | teammate | Everything that consumes the A1 handoff for seen rows: path_audio (shape, end refit, `RATE`), frame alignment (`src/thumbs.py`, `src/frame_align.py`), end/path stacker (`analysis/end_stack.py`), exact-footage rows, partial anchors, seam fix. |
| **Track B: unseen circuits + audio** | teammate | Audio speed model and test-audio adaptation, open-set rows (3,332 test clips), whole-drive matching, yaw lags, unseen stacker, LB-shortfall attribution (Track B log §24). |
| Overlap | — | Local-feature end placement (DISK + LightGlue, teammate's `f1slam-b7` session, running) is a localiser, so Track A by this table; it stays with that session until it reports, and an adopted version enters through the A1 handoff or as stacker features. New work is claimed in `docs/trackB_log.md` "Running now" before it starts. |
| Shared | both | Submission decisions (gate in §4; both agree before a submit; every holdout look in `docs/holdout_log.md`), the report, the code ZIP, the list of pretrained models and AI use. |

**A1 handoff (Track A → Track B)**, the format of `analysis/rebuild_inputs.py`: `a1_oof.csv` (13,066 OOF rows:
clip_id, fold, track, fraction_start, fraction_end, x1…y6), `a1_holdout.parquet` (2,174 rows + f25…f75), `a1_test.csv`
(10,440 rows in sample_submission order; unseen-circuit rows kept from the current best submission). Track B's seen
pipeline runs on any A1 in this format; the unseen rows never depend on A1.

**A1 rebuild status (2026-12-02, burst).** The fused A1 (MegaLoc + PE-core + chains, `preds/A1_mlpe_chain_pp`, seen
OOF 0.9269 vs 0.9226) run through Track B's seen pipeline:

| build | seen OOF | seen holdout | est-LB gain (folds / holdout) | file on burst |
|---|---|---|---|---|
| v5 = v4j recipe | 0.9389 (v4h 0.9382) | 0.9383 (v4h 0.9352) | +0.0006 / +0.0027 | `rebuild/mlpe/sub_v4j_rebuilt.csv` |
| v5m = v4m recipe (RATE, seam fix, anchors, v4m's unseen rows) | 0.9390 (v4l 0.9386) | 0.9387 (v4l 0.9360) | +0.0003 / +0.0023 | `rebuild/mlpe_v5m/sub_v5m.csv` (md5 02abf6e6…), **LB 0.92012 (+0.0036 vs v4m)** |

On folds and holdout the stacker seemed to absorb most of the A1 gain (A1 alone led by +0.0043 OOF), but the LB
realised +0.0036, more than either gate predicted: visual gains transfer to test-only laps, audio gains only 25–58 %.
So A1 upgrades are worth more than their stacked OOF suggests. Track A gains now have to be ones the stacker cannot reconstruct: Track B log §17 shows within-clip shape is
the bottleneck (perfect shape with our ends: +0.028 s_path ≈ +0.012 LB; perfect ends with our shape: +0).

---

## 1. What is scored

`clip = track_ok × (0.10 + 0.25·s_start + 0.15·s_span + 0.50·s_path)`; s_start = 1 − e_start/100 m,
s_span = 1 − e_span/60 m, s_path = 1 − (Procrustes RMSE / true path length)/0.20, all floored at 0.
A wrong track zeroes the clip. Local copy: `src/metric.py` (reproduces the page's worked examples).

**Confirmed by the organiser (2026-12-01, `CV_Project_5.pdf` Q3 + clarification).** True path length = sum of
the 5 straight distances between the 6 true points, floored at 5 m. No reflection (proper rotation, uniform scale,
translation). **Leaderboard = track-weighted mean**: mean clip score per test track, then the plain mean of the
23 track means. São Paulo (1,747 test clips, no training video) and Bahrain (137) each weigh 1/23, so the three
test-only circuits are **3/23 ≈ 13 % of the score** and each seen track is ≈ 4.3 %; optimise per-track mean, not
clip accuracy. `src/metric.py` now defaults to `per_track=True`.
**Deadlines.** Kaggle closes **9 Dec 2026, 11:59 pm**; Q3 report (Overleaf template) + code ZIP due 16 Dec.
Points: 25 private LB, 5 report/code, +5 one-time for reaching #1 at any point. Rules: no external data;
pretrained models allowed but must be declared with a link and their training data.

**Error budget, track correct, 2,000 train clips, 6-point reading** [measured, `analysis/eda5_budget.py` + review re-run]

| Prediction | total | s_span | s_path | median path err |
|---|---|---|---|---|
| map at the exact fraction of the 6 times | 0.992 | 1 | 0.983 | 0.16 % |
| true start/end, mean speed profile for timing | 0.950 | 1 | 0.900 | 1.57 % |
| true start/end, constant speed | 0.890 | 1 | 0.780 | 3.97 % |
| true start, span from the speed prior only | 0.857 | **0.505** | 0.862 | 1.83 % |
| straight line, true start/end | 0.797 | 1 | 0.594 | 7.92 % |

⇒ Points come from: **track ID** (gate), **start** (≤ 5 m to keep 95 % of s_start), **span** (≤ 1–2 % of
distance), and **fraction(t) inside the clip** (worth up to 0.2 of the path term). Path *shape* from motion
alone is not enough under this reading.

## 2. Dataset facts (all measured unless tagged)

1. Scored path = reference racing line: telemetry x,y equals the map at the same fraction to 0.9 m RMS;
   fraction = arc length. Every scored quantity is a function of **(track, fraction(t))**.
2. 23 circuits appear; **Saudi never** (never predict it). **Dutch, Miami, São Paulo are test-only**
   (maps, no video). Their test share is unknown (≈ 13 % if uniform over circuits [inferred]).
3. All clips are qualifying laps. **train.csv is ordered by track → lap → position**: 1,908 laps rebuilt
   from row order, median 8 clips/lap covering 88 % of the lap; every overlap pair (4,277, stream E) lies
   inside one rebuilt lap. **sample_submission.csv order is random** (consecutive-row similarity at chance:
   5.4 % vs 5 % expected), so it carries no information.
4. Coverage holes are long contiguous lap blocks (e.g. Baku 0.73–1.00, Mexico 0.00–0.205, Las Vegas
   0.62–0.745), and **no train clip has < 19° of total turning** [reviewer-measured]. Likely the generator
   drops near-straight windows; the alternative (test held out by position) is tested by X0.
5. Video: H.264 Constrained Baseline, 1920×1080, 50 fps, ~10 Mb/s; **88 % of clips have n_samples − 1
   frames, 12 % have n_samples** (align frames to telemetry per clip). **AAC 48 kHz stereo audio** is
   present (engine pitch ∝ RPM — a speed cue). **Allowed** (user, 2026-12-01: the only rule is "no external
   data; pretrained models, student-teacher and other training methods allowed"; audio is competition data). PyAV decode: median 90 fps per weak CPU core.
6. Camera: **behind the driver's head** — cockpit, halo, steering wheel and helmet fill the lower ~55 % of the
   frame; the image rolls with the car; "F1 TV" logo top-right. **Mount height/pitch differs between
   weekends** (contact sheets `inspect/sheet_*.jpg` on HPC). Masks and horizon must be estimated per clip.
7. Speed at the same lap position varies 8 % (median) between laps — qualifying laps still differ.
8. **Shared footage** (X1, exact frames, 0 false positives on 989,895 different-lap train pairs): 10.3 % of test clips contain frames that also appear in a train clip, and 53.3 % contain frames shared with another test clip (median 275 shared frames ≈ 5.5 s). So test clips come from partly the same laps as train, and test clips chain into laps of their own. A linked pair has the same track and a start-fraction difference fixed by the frame offset, which fusion can enforce jointly.
   **Overlap branch (done, `src/overlap_labels.py`, `preds/overlap/test_overlap_labels.csv`):** BFS over the
   links to train anchors, exact positions on covered frames, speed-profile extrapolation elsewhere. Labels-hidden
   check on 9,040 linked train clips: 0.878 (≥ 80 % covered: 0.98–0.99; < 50 %: 0.76). Test: 1,075 clips labelled,
   0 track conflicts, median coverage 0.68 (414 clips ≥ 95 %). Fusion: trust it where coverage ≥ 0.8; below that,
   feed the exact covered frames to the A1 HMM as hard emissions.

## 3. Literature per sub-problem (corrected provenance)

| Sub-problem | Best-supported approach | Evidence | Main risk |
|---|---|---|---|
| Track + position (seen) | Frame-descriptor retrieval against labelled train frames + per-track HMM/Viterbi over lap position with a speed prior | Sattler CVPR'19 (pose regression does not consistently beat retrieval; abstract-level read) [lit]; Badino'11, Doan ICCV'19, Xu RA-L'21 [lit]; MegaLoc / BoQ-DINOv2, MIT [lit] | Straights alias; night circuits; mount changes |
| Lap-position classifier | Frozen per-frame embeddings + temporal head, ~1,000 lap bins with soft labels (bins are **not** circular: the score has no wrap) | Classification beat regression for angles on 13/16 backbones [lit] | Overfitting to laps → lap-grouped CV |
| Distance (span) | Supervised speed regressor on per-frame telemetry, with uncertainty | Monocular VO scale drift: DPVO/DROID ~54 m ATE on KITTI; DF-VO 1.65 % with in-domain depth [lit] | Shortcut: model recognises the track instead of measuring motion → leave-tracks-out test |
| Heading profile | Learned yaw rate and/or DPVO (MIT) | Rotation drift ~0.3°/100 m is ORB-SLAM's figure on KITTI, not DPVO's [lit]; VROOM (unreviewed class project, qualitative): car masking essential [lit] | Vibration, roll, halo |
| Unseen circuits | Geometry-only matching of heading-vs-distance to the 23 maps | Synthetic noise: unseen-track ID 80–86 % (Dutch 97 %, SP 77–83 %, Miami 67–77 %); matched seen control 69–73 %; collapses on straights, but the top-50 % most confident ≈ 100 % [measured, synthetic noise only] | Real VO noise unknown → P0.5 |
| Open set + fusion | Max-logit rejection; calibrated product of experts; leave-tracks-out thresholds | Vaze ICLR'22; Chao ECCV'16 [lit] | Calibration seen vs unseen |
| Decoding | Track = argmax P(k)·E[score | k]; start/span = peak of the posterior convolved with the 100 m / 60 m triangles; never circular | Derived in streams C, E | Needs calibrated posteriors |

Rules: released pretrained weights only (street-view VPR weights count as pretrained models); no retraining on
their source datasets, no geolocation-specific external models, no external footage/telemetry/maps, no
hand-labelling of test clips, no leaderboard probing. Licences: prefer MIT/Apache (MegaLoc, BoQ, DINOv2, DPVO,
SEA-RAFT, V-JEPA 2); DINOv3 / SuperPoint custom; MASt3R, VGGT, π3, CUT3R non-commercial; SALAD code GPL-3.

## 4. Phase 0 — shared foundation (owner: Somaditya; both tracks consume, neither produces)

| Item | Status | File |
|---|---|---|
| Dataset on HPC, sha256-verified (15,240 train, 10,440 test) | done | `/scratch/ss20288/f1/data/{train,validation,tracks}` |
| Python env (torch 2.15 cu13.2, PyAV, OpenCV, FAISS, timm, transformers) | done | `/scratch/ss20288/f1/env` |
| Metric (6-point default) | done | `src/metric.py` |
| Folds: 1,908 laps, 5 group folds + frozen 15 % holdout (`fold = -1`, used once, for final selection) | done | `splits/folds.csv` |
| Video facts, contact sheets | done | `inspect/` on HPC |
| P0.1 decode + embedding throughput on one A100: PyAV 318 fps/thread, 1,182 fps with libav threads (1080p); DINOv2-B 1,154 img/s and ViT-L 391 img/s on the 644×168 scenery band → embeddings at 5 fps cost < 1 GPU-h; decode dominates | done | `docs/throughput.md` |
| Per-frame index of all 11,174,842 frames (64-bit scenery dHash + 16×8 thumbnail), reusable for retrieval prefiltering and near-duplicate checks | done | `/scratch/ss20288/f1/work/frame_index/shard_{0..3}.npz` |
| P0.3 exact-frame overlap probe (X1), calibrated on train pairs with known answers: matcher recovers 4,276 / 4,277 known train overlaps at mad < 0.5 and accepts 0 of 989,895 different-lap pairs at mad ≤ 1. Result: **1,073 test clips (10.3 %) share footage with ≥ 1 train clip; 5,563 (53.3 %) share footage with another test clip** (median overlap 275 frames) | done (jobs 48863, 49290) | `work/overlap/overlap_pairs.csv`, `src/overlap_recalib.py`, `logs/recal_49290.out` |
| P0.4 submission writer + validator (23 ids, NFC São Paulo, Saudi rejected, row order, NaN) | done | `src/submission.py` |

**Interface contract (what each track hands to fusion).** For every model, three files in
`preds/<model>/` — `oof.parquet` (train clips, out-of-fold), `holdout.parquet`, `test.parquet` — plus
`submission.csv` (a complete, valid submission on its own). Columns:
- all models: `clip_id`, `p_<track>` for the 23 circuits (probabilities), `fs_<track>` and `fe_<track>`
  (best start/end fraction given that track), `fs_sd_m`, `span_sd_m` (uncertainty in metres);
- Track A additionally: `f25 … f75` (fraction at the 6 scored times, for its top track);
- Track B additionally: `dist_m`, `dist_sd_m`, `d25 … d75` (cumulative distance fraction at the 6 times),
  `x1 … y6` (motion-only path), `turn_deg` (total |Δheading|).

**Submission gate (user rule, 2026-12-01).** A new Kaggle submission is made only when a change gains
**≥ +0.005 in estimated LB** = (20 × OOF track-weighted seen score + 3 × simulated unseen score) / 23, with the
lap-bootstrap 95 % CI > 0 on the folds, **and ≥ +0.003 on the frozen holdout** (same formula). Unseen-circuit
scores come from leave-3-circuits-out simulation on train circuits. Rationale: fold SE ≈ 0.0006, so 0.005 is ~5×
noise; the est-LB formula reproduced the first LB (0.80 predicted vs 0.79866). Every holdout look is logged in
`docs/holdout_log.md` and only made after the fold gate passes.

**Validation rules (both tracks).** Score on the 5 folds with the 6-point scorer; report mean ± SE where the
bootstrap resamples **laps** (not clips). A change is adopted only if it gains ≥ 0.005 with the lap-bootstrap
95 % CI above 0. Open-set work also reports leave-3-seen-tracks-out folds. The frozen holdout is touched once
per track, at the end. Leaderboard = sanity check only (public 50 % of test).

## 5. Track A — appearance localiser (owner: Somaditya; current scope in §0)

Goal: seen-track ID ≥ 99.5 %, median start error ≤ 5 m, fraction(t) for the path, and a calibrated
"not a seen circuit" score.

**A1 — zero-training retrieval baseline (days 1–4).** Decode train frames at 5 fps, crop the upper band
(mask cockpit/helmet with a per-clip temporal-variance mask), MegaLoc and BoQ-DINOv2 descriptors (fp16, PCA),
FAISS. Query test/OOF frames; emission over (track, 5 m bin); per-track Viterbi with the telemetry speed
prior; outputs per the contract. *Deliverable:* `preds/A1_megaloc/` + submission. *Accept:* OOF seen-track
ID and start error reported per track.
*Status (2026-12-01):* implemented — `src/a1_embed.py` (MegaLoc 8448-d + DINOv2 CLS on the top 46 % band at
644×168, every 10th frame), `src/a1_pca.py` (PCA → 512, labels from telemetry), `src/a1_knn.py` (exact GPU kNN,
K = 64, database excludes the query's fold and the holdout), `src/a1_hmm.py` (emission = softmax-weighted KDE of
neighbours over 5 m bins with a shared floor; transition = train median speed profile, CV 12 %; forward
log-likelihood → track posterior, Viterbi → fs/fe/f25…f75; contract outputs). Decoder verified on synthetic
neighbours from real telemetry (8 m noise, 30 % decoy frames → median start error 3 m). Embedding jobs
49322–49323 (2×A100 each; the 1×A100 pool failed to power up nodes) → localise job 49324. Note: test retrieval also hits train frames that are the same footage
(X1, 10.3 % of test), so OOF slightly understates test accuracy for those clips.
*First real result (smoke, 2026-12-01, `logs/a1_smoke.log`; database = shard 3 only, ¼ of train frames):*
OOF track-weighted **0.904** (folds 0.906–0.910), seen-track ID **100 %** on every track, frame top-1 track 99.97 %,
start median 5.5 m (p90 18 m), span median 7.5 m (s_span 0.83 — the weakest term), path median 1.5 %. PCA keeps
53 % variance at 512-d. kNN on CPU takes ~5 s/fold, so localise runs on the CPU partition. Implication: with the
3 video-less circuits at 0, the leaderboard ceiling of A1 alone is ≈ 20/23 × 0.92 ≈ 0.80 → Track B4 is the
biggest lever; span (B2 / audio) the second.
*Full run (2026-12-01, job 49433, `logs/a1loc_49433.out`):* OOF track-weighted **0.9226** (folds 0.920–0.924,
SE 0.0006), seen-track ID **100 %**, frame top-1 99.98 %, start median 4.6 m (p90 13.6), span median 6.4 m
(s_span 0.86), path median 1.44 %; every track 0.909–0.940. Trajectory refinement (REFINE=1) +0.0015 on the
smoke set → not adopted; CV/SIG/BETA/EPS insensitive (±0.002). **First submission:**
`preds/sub/sub_a1_overlap.csv` (A1 for 9,958 clips, overlap labels for 482 with coverage ≥ 0.8; validator OK).
Test predictions put Bahrain at exactly 137 clips (= organiser's count) but inflate Japanese (1,020) and US (872):
the ~3k clips from São Paulo / Miami / Dutch are being forced onto look-alike seen circuits. Expected LB ≈
20/23 × 0.92 ≈ 0.80 until A4 (open-set rejection) + B4 (geometry) handle them.
**Public LB (2026-12-01): 0.79866** — matches the prediction; implies seen-track test score ≈ 0.918 ≈ OOF 0.9226,
so the lap-grouped OOF is a reliable proxy. Each unseen circuit solved is worth up to +0.043.
**Unseen circuits (2026-12-01).** (1) Open-set: median top-1 MegaLoc similarity < 0.49 flags a clip as unseen
(simulated hidden circuits: recall 100 %, seen kept 99.95 %); **3,332 test clips flagged**, clean gap at 0.50–0.55.
(2) Grouping: place recognition among flagged clips → 19 pure fragments (100 % purity in simulation; circuits
split at uncovered straights). (3) Motion: classical phase-correlation yaw failed (corr ≤ 0.39); a learned
HistGB regressor on 9×16 Farneback flow grids gives yaw-rate corr 0.855 leave-circuits-out (speed weak, R² 0.53).
(4) Physics speed-from-map: LOCO median 4.4 % error. (5) Geometry HMM (yaw ≈ curvature × physics speed) per clip,
pooled per fragment, constrained assignment (no two fragments on one stretch; São Paulo = 1,747 clips):
simulated hidden triples score **0.693 / 0.693** (circuit acc 0.91 / 0.86, start err ~20 m).
Test assignment: São Paulo 1,780, Miami 1,183, Dutch 369. **Gate: est-LB 0.80 → 0.893 (+0.093); passes.**
Submission v2: `preds/sub/sub_v2_a1_overlap_geo.csv` (A1 6,626 + overlap 482 + geometry 3,332).
**Public LB v2: 0.87327** (+0.0746). Implied unseen-circuit test score ≈ (23·0.873 − 20·0.918)/3 ≈ 0.58 vs 0.69
simulated → real unseen circuits are harder (assignment/position errors).
**Speed from engine audio (2026-12-01, `src/audio_feats.py`, `src/speed_reg.py`).** 64 log-mel + pitch features at
0.2 s, ±0.2 s context; HistGB, leave-circuits-out on 4,633 train clips: audio R² 0.80 / per-clip distance error
median 5.0 % (flow alone 0.52 / 10.6 %; both 0.81 / 5.6 %). Audio beats video motion by 2× but is coarser than A1's
span on seen circuits (≈ 1.7 %), so it is used where speed is unknown: the unseen-circuit geometry HMM
(transition mean = W·v_audio(t) + (1−W)·v_physics(s)).
**v3 candidate (2026-12-01).** GEO_W = 0.5 + pseudo-label refine (`src/pseudo_refine.py`, 2 rounds), circuit assignment held at v2's (`ASSIGN_GD`), plus A1 REFINE=2 on seen tracks. `src/gate.py`: est-LB +0.0070 on folds (lap-bootstrap CI +0.0062…+0.0078; unseen sim 0.694 → 0.741, seen 0.9226 → 0.9236) and +0.0070 on the holdout (seen flat, unseen holdout laps 0.688 → 0.742). **Gate passes** → `preds/sub/sub_v3_a1r2_overlap_geo05ref.csv`; expected LB ≈ 0.880; **LB 0.87686** (+0.0036). The simulation overstates the unseen gain by about 2×.
**Test↔test chains (2026-12-01, `src/chain_a1.py`, `GEO_CHAIN` in `src/geo_match.py`, `REFINE_CHAIN` in `src/pseudo_refine.py`).** 63 % of test clips share exact footage with another test clip (offsets exactly consistent; median chain = 2 clips, twice the clip's span). Chains are decoded as one longer clip and members read their positions off the chain trajectory. Seen (OOF): 0.9236 → 0.9257 using the chain's Viterbi path for all outputs (the refined path, REFINE=2, hurts on chains: 0.911 → 0.888 s_path on linked clips). Unseen sim (fixed assignment, after pseudo-refine): 0.741 → 0.748; geometry alone gains more (0.709 → 0.724) but refinement absorbs most of it. Gate vs v3: +0.0025 on folds (CI +0.0017…+0.0033), +0.0034 on the holdout → **below the +0.005 bar; held**, to be stacked with the next change.
**Backbone pilot (2026-12-01, `src/pilot_embed.py`, `src/pilot_eval.py`).** Frozen DINOv3-L/16 and PE-core-L/14 (timm) on the A1 band/frames, A1 kNN + HMM (REFINE=2), 4 weak seen tracks (Monaco, Azerbaijan, Italian, Belgian; 3,024 clips, database = those tracks). Track-weighted: MegaLoc 0.9079; DINOv3 0.8948; PE pool 0.8926; PE patch-mean 0.8758; MegaLoc+DINOv3 0.9064; **MegaLoc+PE pool 0.9110 (+0.0031, lap-bootstrap CI +0.0018…+0.0046)**; all three 0.9083. Single newer backbones lose to MegaLoc (start 5.6–6.0 m vs 4.8 m); PE-core adds complementary signal. (timm DINOv3 with num_classes=0 pools by patch mean, so the 'cls' variant equals 'mean'.)
**A2 — lap-position classifier (days 4–9).** Frozen DINOv2/v3 (or PE-core) per-frame embeddings → temporal
transformer → track × ~1,000 lap-bin soft labels; per-frame speed auxiliary head; clip-consistent decoding.
*Deliverable:* `preds/A2_lapcls/`.
**A3 — fine-tuned descriptor (days 9–14).** Last blocks + SALAD/BoQ head, classes = (track, 10–25 m bin),
positives from different laps; night-style augmentation from own frames. *Deliverable:* `preds/A3_ft/`.
**A4 — open-set score and X0 (days 3–14, alongside).** Max-logit / retrieval-confidence score; threshold on
leave-3-tracks-out folds; X0 (are confident test positions inside the train coverage holes?).

## 6. Track B — motion, geometry and the test-only circuits (owner: teammate; current scope in §0)

> Live Track B work log (methods, results, files, what's running): `docs/trackB_log.md`.

Goal: distance error ≤ 2 %, heading profile good enough for geometry, unseen-circuit ID ≥ 80 %, and a
complete submission from motion + maps alone (no appearance model needed).

**B1 — measure real motion noise (days 1–3; reviewer edit, decides everything downstream).** On ~200 train
clips: zero-shot DPVO (MIT) and SEA-RAFT optical-flow yaw with a cockpit mask, compare against telemetry
heading and distance; place the result on stream C's noise ladder (`output/research/C_scripts/`).
*Deliverable:* `docs/motion_noise.md` with drift °/100 m and distance error %.
**B2 — supervised speed + yaw-rate model (days 3–9).** Inputs: flow fields or frozen V-JEPA 2 (MIT) clip
tokens, **plus the engine audio** (allowed; engine pitch ∝ RPM, gear changes → a direct speed cue), cockpit masked, per-clip horizon/roll normalisation (mounts differ). Targets: per-frame speed_mps and
heading rate from telemetry; heteroscedastic loss; clip-distance head. Test on lap-grouped folds **and**
leave-3-tracks-out (shortcut check: the model must not succeed by recognising the track).
*Deliverable:* `preds/B2_motion/` (dist_m, d25…d75, x1…y6). *Accept (X3):* distance error ≤ 2 % on
leave-tracks-out.
**B3 — geometry matcher (days 6–11).** Stream C's grid matcher (heading-vs-distance against the 23 maps, no
start/finish crossing, scale search, margin confidence) fed by B2; produces `p_<track>`, `fs_`, `fe_` for
every track. *Deliverable:* `preds/B3_geo/` + a complete motion-only submission.
**B4 — test-only circuits (days 10–15).** Leave-3-tracks-out simulation of the unseen route; cluster
geometry-confident test clips on Dutch/Miami/São Paulo; decoder for start/span from the geometry posterior.

## 7. Phase F — fusion (joint, after both tracks deliver; days 14–18)

Calibrate each model (temperature on OOF), product of experts over (track, start, span) with a uniform
floor; route clips with low appearance confidence to the geometry posterior; metric-aware decoder (§3);
choose path points from the map at fused fraction(t) or the motion path when the position posterior is
broad; select on folds, confirm once on the frozen holdout, then submit.

## 8. Experiments

| ID | Owner | Hypothesis | Kill / switch criterion |
|---|---|---|---|
| X0 | A | Holes = low-curvature windows dropped by the generator, so test positions avoid them | > 10 % of confident test positions in holes → motion+geometry must carry them |
| X1 | P0 | Exact frame overlap test↔train is small (dataset cut by lap) | **Rejected: 10.3 % of test clips overlap train, 53.3 % overlap other test clips.** Train overlap → copy labels via frame offset (allowed: competition data only); test-test links → joint decoding (same lap, known fraction offset; no labels used) |
| X2 | A | A1 reaches seen-track ID ≥ 99 % and median start ≤ 10 m on folds | < 95 % → go straight to A3 |
| X3 | B | B2 distance error ≤ 2 % on leave-tracks-out, better than the span from A1's fraction(t) | > 4 % → use A's span |
| X4 | B | Unseen-circuit ID ≥ 80 % with real (B1) noise | < 60 % → clustering + joint assignment over test clips |
| X5 | F | Fusion beats the best single track by ≥ 0.005 (lap bootstrap) | otherwise submit the best single track |

## 9. Compute and risks

A100 40 GB via burst; accounts `cs_gy_6643-2026fa`, `cs_gy_6923-2026fa`, `cs_gy_9223_int3-2026fa` (mix for
queue). Unmeasured estimates (streams B, D): decode + embeddings 10–25 GPU-h; motion model 10–20 GPU-h;
DPVO subset ≤ 25 GPU-h; fine-tuning 20–40 GPU-h. Risks: real VO noise worse than simulated (B1 measures it
first); unseen circuits misrouted (leave-tracks-out calibration); overfitting to laps (lap-grouped CV);
mount differences (per-clip normalisation); metric ambiguity (strict reading).

## 10. Open questions for the user / course staff

1. ~~Deadline~~ — Kaggle closes 9 Dec 2026 11:59 pm; report + code 16 Dec.
2. ~~Audio / shared footage~~ — resolved 2026-12-01 (user): the only restriction is no external data, so audio is
   allowed. By the same rule, copying labels to test clips that share exact frames with train (X1: 10.3 % of test)
   and test↔test linking (53.3 %) use only competition data and are allowed.
3. ~~Metric ambiguities~~ — resolved (section 1): 6-point length, no reflection, track-weighted mean.

## 11. Shortcut triage after a reported 0.91 within 2 h of launch (2026-11-30, Track B owner)

**Trigger.** Another team reportedly reached **0.91** about 2 h after launch (source: user report; the board is
the public 50 %, so it is unverified). Two hours is too little for VO, fine-tuning or the full 5 fps decode in §5–§6,
so a cheap route exists. **Ceiling check** [measured, §1]: the exact fraction scores 0.992 with the track correct.
If the 3 test-only circuits are about 13 % of test and all score 0, the most a team can reach is ≈ 0.86. So either
the unseen share is ≤ ~8 %, or the 0.91 team also handles unseen circuits cheaply. The order below is cheapest check first.
Each item is a go/kill gate, not a research project.

| ID | Hypothesis (shortcut) | Test | Cost | Pass / kill |
|---|---|---|---|---|
| S1 | **Container metadata leak**: clips were cut with stream copy or `-copyts`, so the first PTS, `start_time`, timecode, `creation_time`, encoder tags or file size encodes the position in the source lap | `ffprobe -show_format -show_streams -show_packets -read_intervals %+#1` on 200 train clips; Spearman of each field against `fraction_start`, and test whether a field groups by lap (`splits/folds.csv` lap ids) | 15 min CPU | \|ρ\| > 0.9 or the field groups by lap → it is a leak: **ask staff before using it** (rules §3: "everything from pixels"). Otherwise closed |
| S2 | **Exact footage shared test↔train** (X1, stream E: ≈ 47 % of seen-track test clips if the split was random by clip) | Read job 48863 output `/scratch/ss20288/f1/work/overlap/overlap_pairs.csv`; share of test clips with ≥ 25 aligned frames | 0 (already running) | > 5 % → copy the telemetry from the matched train clip for those clips (**staff approval**, §10 Q2) |
| S3 | **Plain frame kNN is enough**: train clips cover 88 % of each lap at 1,908 laps, so nearest-neighbour train frames give the track and the fraction per frame directly, and the map at that fraction gives start, span and path (no VO, no training) | 1 fps, scenery band (top 45 %), frozen DINOv2-B CLS (MIT), FAISS flat on train; per query frame take the top-k fraction; clip-level track vote; robust line fit fraction(t) = a + b·t (monotone, speed from slope); 6 points from the map. Run on fold 0 OOF first, then on test | ≈ 1.2 M train frames at 1 fps ≈ 1 h decode (1,182 fps) + 20 min embed on one A100 | fold-0 OOF ≥ 0.85 on seen tracks → this is the baseline; submit it. < 0.75 → the 0.91 used S1/S2 |
| S4 | **Span without vision**: `duration_s` × mean speed at the kNN start position (telemetry prior, §1 row 4 gives s_span 0.505 alone) vs the kNN-fit slope | Compare both span estimates on fold-0 OOF | in S3 | keep whichever has lower median span error |
| S5 | **Unseen circuits cheaply**: low kNN similarity → candidate Dutch/Miami/São Paulo; pick the circuit by matching the yaw-rate sign pattern from 1 fps SEA-RAFT/horizon-roll against the 3 maps only (3-way, not 23-way) | Leave-3-tracks-out on train: reject rate at the max-similarity threshold, then 3-way geometry ID | 2–4 h | reject AUROC ≥ 0.95 and 3-way ID ≥ 70 % → ship; else predict the nearest seen track (score 0 either way) |

**Effect on §6 (Track B).** B1–B4 are on hold until S1–S3 report. If S3 passes, Track B narrows to S5
(unseen circuits) plus span refinement (B2-lite: speed from the kNN slope + flow magnitude), because path
shape from motion is not needed when the fraction is known (§1 table). S3 overlaps Track A1 (MegaLoc retrieval):
coordinate with Somaditya so one baseline is built, not two.

**Status (2026-11-30 22:25):** S2 done by Track A (X1: 10.3 % of test share exact frames with train; labels
copied in sub v1). S3 stopped as redundant with A1 (see 11.1). S1 not run. Burst tunnel restored 22:20 via
`GeoGuesser/hpc/burst_refresh.sh` (job `nycg_tunnel` pushes its URL to Torch).

### 11.1 S3 run log (Track B owner, Torch cluster)

- 2026-11-30: user approved running S3 now ("use torch, yeah run s3"). S1/S2 deferred because the burst tunnel is down.
- Data copied to Torch: `/scratch/pa2753/f1/data` (streamed from HF with sha256 check, `hpc/torch_download.sbatch`,
  job 25255482). Env `/scratch/pa2753/f1/env` (`hpc/torch_env.sbatch`, job 25255483).
- Code: `src/s3_embed.py` (DINOv2-B [CLS ‖ GeM] on the top 46 % band, 644×168, every 25th frame = 2 fps) →
  `src/s3_decode.py` (top-32 kNN per frame; candidate tracks = top 3 by vote; trajectory fit
  f(t) = τ⁻¹(τ(a) + s·t) with τ from the database mean speed profile, speed factor s ∈ [0.70, 1.30]; triangle
  kernel 25 m; track = best fit). Unseen circuits are not handled yet; they fall to the nearest seen track.
  Jobs: `hpc/s3_embed.sbatch` (array 0–7), `hpc/s3_decode.sbatch` (MODE=oof, then MODE=test).
- Synthetic check (Monaco, 6 clips, true neighbours + 75 % distractors): median e_start ≈ 4 m.
- Synthetic end-to-end (fake near-perfect retrieval, 3 tracks): OOF 0.935 = decoder ceiling at 2 fps.
- Embed race public 25265752 vs tandon 25279543: shards 0–3 done on tandon (7.5 min each) →
  `/scratch/pa2753/f1/work/s3_emb_t/emb_{0..3}.npz` (≈ half of train+test). Shards 4–7 cancelled 2026-11-30 22:24.
- **Stopped (user decision 2026-11-30):** A1 (MegaLoc + DINOv2, 5 fps, HMM) already scores OOF 0.9226 on seen
  tracks, above what S3 can reach (decoder ceiling 0.935 with perfect retrieval). GPU time goes to unseen circuits,
  span (audio) and test↔test linking instead. Code kept for reference; no OOF run.

## 12. Ideas from Lecture 11 (SfM) slides and codelab, mapped to measured gaps (2026-12-02, Track B owner)

Sources: `CV_2026_L11.pptx` (slides 83–92 "Project 5 ideas", slides 40–74 tracking / epipolar / VO / SLAM) and
`CS_GY_6643_Lecture11_SfM_Codelab.ipynb` (Part 3: SIFT + `findEssentialMat` RANSAC + `recoverPose`, chained poses,
step length from the speedometer, keyframes, no BA, no loop closure). **Status: plan only, nothing implemented or run.**

**Measured gaps these ideas must point at** (all from `docs/trackB_log.md`, none new):

| Gap | Number | Where |
|---|---|---|
| Unseen circuits vs seen, sim | 0.905 vs 0.939; unseen = 3/23 of the score, so unseen at seen level ≈ +0.0044 LB (hard cap) | §19, §0 |
| Seen shape bottleneck | perfect interior shape with our ends: +0.028 s_path ≈ +0.012 LB; perfect ends: +0 | §17 |
| Yaw model quality | per-circuit lag 0.07–0.30 s (≈ 4–18 m at 60 m/s), needed `YAW_LAGS`; per-clip stacker prediction corr ≈ 0 | §15, §19 |
| Flow yaw on seen ends | −0.0166 holdout at σ 0.18, ≈ 0 at σ 1.2 (weaker than A1) | §10 |
| Speed | audio 0.95 m/s vs flow 5.6 m/s; oracle speed worth ≤ +0.002 LB seen | §9, §18 |
| Test-only laps are OOD | seen gates realise ≈ 50 %; discount any seen-row gain by half | §24 |

### 12.1 Slide ideas already built or closed (do not redo)

| Lecture idea | Our equivalent | Status |
|---|---|---|
| Slides 83–91: read a circuit as an ordered curve, turn angles, speed, template-match 22 circuits × start points × speeds, RMS over turn angles | `src/drive_match.py`: yaw rate vs map curvature × audio speed, FFT circular correlation over all offsets, scale a ∈ [0.97, 1.03], whole drives stitched first (trackB_log §1) | **Done**, LB +0.0294 (v4a). Our version adds test↔test stitching and audio speed |
| Slide 86: speed from camera pose | Audio CNN (1.1–1.5 % distance error); flow speed tested | **Closed**: flow speed worse (§18); better speed ≤ +0.002 (§9) |
| Slide 84: yaw from optic flow, mind the sign | Farneback grid + HistGB yaw model, sign learned | **Done**; lag found and fixed (§15–19) |
| Slides 73–74: loop closure | Circular FFT correlation already makes offsets cyclic; stitch is least squares on offsets | Open check only, 12.4 |
| Slides 33–38 Depth Anything, 43–47 CoTracker, 62 Monodepth2, 75–77 DROID-SLAM, 69–71 bundle adjustment | – | **Not planned**, reasons in 12.5 |

### 12.2 Plan items

Order is cheapest first; each later item is gated by the one before it. Owner: Track B (unseen circuits + yaw,
seen shape per §0). Claim in `docs/trackB_log.md` "Running now" before starting.

**L1. Essential-matrix VO yaw as a replacement signal (diagnostic).**
- *Tests:* does classical two-view geometry (codelab recipe: SIFT or ORB on the top ~45 % band only, Lowe ratio 0.75, `findEssentialMat` RANSAC thr 1 px, `recoverPose`, rotation about the vertical axis) give a cleaner yaw rate than our learned Farneback HistGB? Cockpit, halo and helmet fill the lower ~55 % (§2.6) and move rigidly with the camera, so they must be masked or E collapses to identity. Slide 47's warning applies: report inlier spatial coverage, not just inlier count; drop pairs whose inliers sit in one image region (other cars).
- *Data:* ~200 train clips across ≥ 8 circuits incl. the 6 sim circuits, pairs every 5th frame (10 fps, baseline 1.6 m at 80 m/s), 960×540.
- *Cost:* CPU only, ~2–4 CPU-h [inferred, SIFT on 540p; B1 was never measured], no GPU. Use Torch CPU nodes.
- *Expected effect:* none on LB by itself. It only decides L2–L4.
- *Pass:* on held-out circuits, robust residual sd of yaw rate vs telemetry heading rate ≥ 30 % lower than the current model's on the same clips **and** per-circuit best lag spread ≤ 0.05 s across the 6 sim circuits (today 0.07–0.30 s). *Kill:* residual no better than HGB, or > 25 % of pairs fail RANSAC on cockpit/blur. Fallback if classical fails but the idea looks right: DPVO (the old B1; pretrained, would need declaring with a link and training data per §1), ≥ 25 GPU-h [plan §9], only on a go from the user.

**L2. Swap VO yaw into the unseen drive fit and rebuild the unseen stacker.**
- *Tests:* L1's yaw in `drive_match.py` (fit + per-clip refine) in place of the HGB yaw; `YAW_LAGS` set to 0 if L1 shows no lag, else re-measure with the apex statistic (§19).
- *Cost:* flow-feature extraction replaced by VO over the 3,332 unseen clips + sim triples' clips (~10× L1, CPU, ~1 day on a few Torch nodes [inferred]); drive fit is minutes.
- *Expected effect:* unseen sim 0.9052 / 0.9056 → ≥ 0.912 would be +0.007 sim × 3/23 ≈ +0.0009 LB; the cap is +0.0044. Honest: small.
- *Pass:* leave-one-circuit-out sim, both noise seeds, ≥ +0.005 over v4m's 0.9052 / 0.9056 with no circuit worse by > 0.005, and drive circuit choice stays 62/62. *Kill:* anything less. Also counts as a win if equal score with no per-circuit lag (removes the §19 clamped lag for São Paulo, raw 0.334 → 0.30).

**L3. Robust likelihood in the drive fit (cheap, independent of L1).**
- *Tests:* slide 91 scores each window by RMS over 20 half-second turn angles. Our fit uses a Gaussian σ 0.18 per sample. Try (a) Student-t ν = 4 and (b) per-half-second binned turn angles with a per-clip σ. Check trackB_log §5 first, which may already cover σ variants.
- *Cost:* minutes on CPU, reuses `preds` yaw rows.
- *Expected effect:* [inferred] +0.001…+0.003 on unseen sim, i.e. ≤ +0.0004 LB.
- *Pass:* ≥ +0.002 sim LOCO on both seeds. *Kill:* otherwise. Low value; do only while L1 runs.

**L4. Interior shape on seen clips from turn-event timing (only if L1 passes).**
- *Tests:* the §17 bottleneck is shape inside the clip. Within each seen clip, warp fraction(t) (monotone, ≤ ±1.5 % rate change) so VO yaw matches map heading rate at the audio-integrated positions; only for clips with ≥ 2 apexes. Differs from the closed §10 (which refined start/span with weak flow yaw) and from §17 frame alignment (appearance).
- *Doubt, stated up front:* shape error is ≈ 4 m per point; at 60 m/s a 0.05 s timing error is 3 m, so it needs sub-0.05 s turn timing from VO. That is why L1's lag-spread criterion gates this.
- *Cost:* CPU; VO already extracted for seen holdout + test clips (~9,300 clips, ~1–2 days CPU) [inferred].
- *Expected effect:* holdout s_path with predicted ends 0.9320 → 0.935 would be +0.003 × 0.5 × 20/23 ≈ +0.0013 est-LB, ≈ +0.0007 after the ×0.5 test-only discount (§24).
- *Pass:* holdout +0.003 s_path **and** folds +0.003, CI95 above 0, on both. Must be built on v5m, not v4m (§24). *Kill:* < +0.002 or negative on > 5 of 19 tracks.

### 12.3 Not new but sharpened by the slides

- **Audit wrap and sign conventions** (slide 85: wrap differences into (−π, π], keep the map's sign; slide 84: world flow runs opposite to car motion). Read `src/drive_match.py` curvature/heading differencing for wrap at ±π and for mirrored-sign aliasing between left/right bend patterns. Zero compute; a bug here would look exactly like the per-circuit lags we already fitted around. Pass: the code wraps, and a sign-flipped yaw fit scores clearly worse than the right sign on the sim triples (confirms the fit is not sign-blind).
- **Inlier coverage as a quality gate** (slide 47) feeds L1/L2 only.

### 12.4 Open check, not an item

Do drives that wrap more than one lap get a closure constraint (heading integral ±360°, distance × a = lap length) in `drive_match.py`? The circular FFT probably covers it; confirm with the teammate before building anything (slides 72–74).

### 12.5 Not planned, with reasons

- **Depth Anything V2, Monodepth2, CoTracker, DROID-SLAM, bundle adjustment.** Speed is already from audio (0.95 m/s); depth/tracking would buy speed or scale we do not need (§9: oracle speed ≤ +0.002 LB). Metric scale from monocular depth is the same unknown the codelab solves with the speedometer. DROID-SLAM / DPVO is the L1 fallback only. Any of these needs a declared link and training-data note (§1), plus a license check, before use.
- **Keyframes** (slide 68): our drives already use 5-frame pairs; no gain expected.

### 12.6 Questions for the user

1. Run L1 now on Torch CPU (about half a day, no GPU)? It decides everything else here.
2. Time: Kaggle closes 9 Dec. L1 ≈ 0.5 day, L2 ≈ 1–2 days, L4 ≈ 2 days. Expected total ≤ +0.002 LB. Worth it versus the LB-shortfall work in §24 and the SIFT end features in production?
3. If L1 fails on classical features, is DPVO (declared pretrained, ≥ 25 GPU-h) acceptable?

**Nothing is implemented or run for this section.**

## 13. Ideas from the P5 mini codelab (Depth Anything: masks, motion, maps) (2026-12-03, Track B owner)

Source: `P5_mini_codelab.ipynb` (course draft; 45 train clips, 8 circuits, 640×360 @ 25 fps). Mapped against what is built or closed:

| Codelab idea | Our equivalent | Status |
|---|---|---|
| Part 2: car mask from depth + temporal std, to kill the livery shortcut | A1 keeps the top 46 % of the frame (`src/a1_embed.py`), so the car is already cropped | Done (crop); a mask would only add the road band, which carries little place information |
| Part 3: yaw from far-pixel flow, `arctan(u/f)`; far & textured r 0.82, gain 0.93 vs fixed crop r 0.75, gain 0.59 | Learned Farneback-grid HistGB yaw (residual sd 0.162 rad/s); classical top-band VO and median SIFT flow were worse (L1, trackB_log §PLAN 12: VO sd 0.416, median-flow corr 0.5–0.7) | Closed except the depth-selected variant (13.1) |
| Part 4: heading-per-metre template match over all 24 centerlines, stretch search for speed | `src/drive_match.py`: yaw vs curvature × audio speed, FFT over all offsets, scale a ∈ [0.97, 1.03], drives stitched | Done (v4a, +0.0294 LB) |
| Part 4 note: speed is the hard part, flow magnitude anti-correlated with speed | Audio speed model (0.95 m/s); flow speed tested and worse (§18) | Done; matches our finding |
| Part 5: depth as image, late fusion, 4th channel | — | Not planned: the codelab itself reports the 4th channel got worse (9.5 vs 7.9 m), and Track A visual path points are closed (§29, §31) |

### 13.1 Only candidate: depth-selected far-pixel flow as extra yaw features (unseen circuits)
- *Tests:* do Depth Anything V2 Small far-35 % textured-pixel horizontal flow features, added to the HistGB yaw model, cut residual sd and the per-circuit lag spread (0.07–0.30 s, §19)? Physical `arctan(u/f)` rotation should carry no learned lag.
- *Cost:* DA-Small on GPU for the sim + unseen clips at 5 fps (~150k frames, ≈ 1–2 GPU-h [inferred]) + flow; then the L2 rebuild.
- *Expected effect:* same ceiling as L2: ≤ +0.001 LB (unseen is 3/23; cap +0.0044).
- *Gate:* as L1 (residual sd ≥ 30 % lower than HGB on held-out circuits, lag spread ≤ 0.05 s), then L2's sim gate.
- *Doubt:* L1's classical top-band yaw was 2.3× worse than the HGB; the codelab's far-pixel yaw has per-circuit r from 0.27 (belgian) to 0.93, so a replacement is unlikely to win. Only worth it as added features.
- *Status:* run 2026-12-04, closed (trackB_log §33). Pilot of 400 train / 180 held-out sim clips: flow+depth residual sd 0.969 × production (gate ≤ 0.70), lag spread 0.22 s unchanged (gate ≤ 0.05). Physical arctan(u/f) yaw: 1.46 × sd, spread 0.08 s. No L2 rebuild.

## 14. Plan from the independent research audits (2026-12-07)

Sources: `docs/audit_research_codex.md` (Codex gpt-6.2-astra, high) and `docs/audit_research_opus.md` (Opus 5.5, high), both from
`docs/audit_brief_research.md`. Both found the initial research honest (real citations, no downgrading). The errors were in
transfer and framing: path budget (interior timing understated), the +0.005 gate (would have rejected v5m and v5n), and late joint inference.
Kaggle closes **9 Dec 23:59**: about 6 submission slots left.

### 14.0 Done (both audits' shared top idea)
- **Same-lap telemetry xy on exact-footage rows** (`analysis/exact_xy_copy.py`). Train val: s_path 0.9867 → 0.9999 (2,764 single-donor
  queries), 0.9779 → 1.0000 (315 queries covered only by joined lap-mates); never worse. 399 of 638 test rows copied (the other 239 run
  past the lap's train footage; a partial copy loses, 0.869 vs 0.981). **v5o** = v5n + this, `output/sub/sub_v5o_exactxy.csv`
  (md5 591cd4ca…), est. +0.0004 LB. **Public LB 0.92169 (2026-12-08), new best, +0.00018 over v5n; final-selection checkbox on v5o.** Any later build should re-apply `build` as its last step.

### 14.1 Split
Each track works from **v5n** and produces its own complete submission; neither waits for the other. Ownership by file:

| | Somaditya: Codex-only ideas | Teammate: Opus-only ideas |
|---|---|---|
| Files | new `analysis/chain_reconcile.py`, A1 descriptor code (`src/a1_embed.py` + fusion), `src/drive_match.py` (scale-fit flag only) | `src/anchor_seen.py`, A1 lap-vote flags, new `analysis/drive_identity.py` |
| Rows touched | C1/C2: seen non-exact rows; C3: unseen rows | O1: the 519 anchored seen rows; O2: seen non-exact rows; O3: Dutch/Miami unseen rows |

Overlap and how it is kept apart: C1 and O2 both change A1. Each is gated as its own v5n rebuild; if both pass, one joint rebuild on 9 Dec
(A1 with lap-vote + CliqueMining). C3 freezes circuit assignments; if O3 flips a drive, C3 is re-run on the new assignment (one job).
v5o's exact rows stay fixed in every build.

### 14.2 Somaditya (Codex's ideas)
- **C1. CliqueMining descriptor fused into A1** (Codex idea 2, +0.0006, range −0.0005…+0.002, 3–5 h). Frozen weights (github.com/serizba/cliquemining;
  declare in the report). Pilot on the 4-track backbone pilot set with the fixed MegaLoc+PE fusion; stop if only coarse recall improves
  (top-8 already has a frame within 10 m on 98 % of queries). Pass → full A1 embed (A100, 6643 account) → v5n rebuild.
  *Status 2026-12-08 02:20 UTC:* `src/cm_embed.py` (no Lightning; repo modules + local DINOv2 hub) loads the README's Drive checkpoint
  with all keys matched (8448-d; same DINOv2-B + SALAD architecture as MegaLoc, so errors may be correlated). `src/pilot_eval.py` has
  `cm`, `ml+cm`, `ml+pe+cm` (cm reduced by PCA-512); `hpc/cm_pilot.sbatch`. On burst: repo `ext/cliquemining`, hub `ext/dinov2_hub`,
  weights `ext/cliquemining_weights.ckpt` (352 MB). Pilot jobs 64426/64447/64448/64642–64645 (all 3 accounts, both A100 partitions)
  queued; every A100 node boot has failed so far (64426: 5 restarts). Baseline to beat on the pilot: ml+pe 0.9110 (megaloc 0.9079).
  Eval once embeds exist: `cd repo; ../env/bin/python -u -I src/pilot_eval.py ../work/a1_megaloc ../work/pilot ../data ../splits/folds.csv ml+pe cm ml+cm ml+pe+cm`.
  **Result 2026-12-08 03:25 UTC: fails, closed.** A100s never booted, so the 135,077 pilot frames were embedded on CPU (fp32, ~17 img/s,
  12-task array `hpc/cm_pilot_cpu.sbatch`), eval one variant per job (`hpc/cm_eval.sbatch`; fixed a per-clip npz re-read that OOM'd).
  Same 3,022 clips: ml+pe **0.9110**, ml+pe+cm 0.9109, ml+cm 0.9081, cm alone 0.9077 (megaloc alone 0.9079). CliqueMining matches MegaLoc
  alone and adds nothing on top of it (same DINOv2+SALAD family, correlated errors). No full A1 embed.
- **C2. Reconcile interior fractions across exact test↔test chains** (Codex idea 3, +0.0003, −0.0004…+0.001, 2–4 h). After the stacker,
  fit one monotone timeline per chain (`preds/test_chains/chains_test.csv`) to the final interior estimates, keeping each clip's own shape
  correction. Test on linked OOF clips without train anchors, lap-paired CI. Caution: Opus measured plain trajectory averaging on 6,270
  linked OOF clips at −0.0002 (errors are shared), so this must beat averaging, not just pair agreement.
- **C3. Joint per-clip distance scale on unseen drives** (Codex idea 4, +0.0004, −0.0007…+0.0015, 4–6 h). In `drive_match.py` keep the
  separate frame matches per pair (not one median offset) and fit a regularised scale per clip with its start. Test on both simulated
  triples, clean and perturbed audio, through pseudo-refinement and the unseen stacker.
  *Status 2026-12-08 04:10 UTC:* built as `JSCALE=1` in `src/drive_match.py` (`joint_scale`: every kept frame match gives
  p_i + (1+e_i) d_i = p_j + (1+e_j) d_j, sparse LSQ per component, prior e ~ N(0, JS_SB), match sd JS_SM 4 m, pair weight n^-0.25,
  |e| ≤ 0.08; `BS[c]` scales the clip's audio distance and speed downstream). Synthetic check: recovers relative scales (corr 0.81).
  Noisy sim on burst (`hpc/c3_sim.sbatch`; **fold-OOF audio instead of LOCO**, which is on Torch only; noise lap 2 % / clip 3 %, LOO
  yaw lags, REFINE=1), drive stage, both triples, seeds 0 / 1: base 0.8614 / 0.8632; JS_SB .02 0.8752 / 0.8745; .03 0.8745 / 0.8751;
  .03 with weight n^-0.5 0.8737 / 0.8726; .05 0.8524 / 0.8717 (unstable, many clipped). The gain is span (s_span 0.72–0.76 → 0.79–0.82).
  After `drive_refine` (aud12_fit r2 w1.0, `hpc/c3_refine.sbatch`, holdout clips' speeds from `test_speed.npz` split 0): noisy
  seed 0 base 0.9073 / SB .02 0.9098 / SB .03 0.9120; seed 1 0.9058 / 0.9124 / 0.9103; clean audio 0.9106 / 0.9120 (no harm).
  Mean noisy gain +0.0046 on unseen → about +0.0006 LB (unseen is 3/23 circuits). Chosen SB .02.
  *Test build 2026-12-08* (`hpc/c3_test.sbatch`, ran on n2c48m24; the A100 copies on all 3 accounts never left CONFIGURING):
  test jscale e sd 0.028, |e| p90 0.053, 115 of 3332 clipped. The unseen stacker (LOCO, Torch) cannot be rebuilt on burst, so
  `analysis/c3_merge.py` adds (c3 − base) refined test rows to v5o's unseen rows: 3331 of 3332 moved (1 kept, seam), median
  |Δstart| 0.00033 lap, mean |Δspan| 0.00106 lap; circuits unchanged, no wrap flips, ids match. Output on burst
  `work/c3/sub/sub_v5p_c3.csv` (md5 d635c24d…). **Below the +0.005 / +0.003 gate** (estimate +0.0006 LB, sim on fold-OOF audio,
  stacker untested): submit only on user override + teammate agreement.
  *LB 2026-12-08 (user override):* `sub_v5p_c3.csv` **0.92158** vs v5o 0.92169 (−0.00011, within noise; the sim's +0.0006 did not
  show). **C3 closed.** Final selection stays on v5o.
- **Checks (Codex):** (a) Kaggle final-selection checkbox on v5n (md5 7dd9321f…): user to check (Kaggle not signed in on Edge).
  (b) **Done 2026-12-08, passes.** 237 of the 638 protected rows have an end outside the same-lap train footage as rebuilt by
  `splits/folds.csv` (154 by > 60 m), but the pipeline's independent estimates agree with their frozen labels about as well as on fully
  covered rows (path_audio ends: median |Δstart| 1.6 m vs 0.8 m, |Δend| 1.5 vs 0.9; stacker 2.1 vs 1.4). So the labels are sound and the
  gap is in the lap reconstruction (the copied footage sits in clips that `folds.csv` puts in other laps). It also caps v5o at 399 rows.
  (c) **Closed by inspection.** With lag dx = 0.07–0.30 s, only yaw samples in a clip's first dx seconds read a clamped position
  (about 1–3 % of samples, each off by at most v·dx); not worth a sim run.
### 14.3 Teammate (Opus's ideas)
- **O1. Interior anchoring fix** (Opus idea 2). **Done 2026-12-08, closed: bug real, no production change.** The bug is confirmed: inside
  points moved by (anchor − shape model) from their own fraction. Fixed in `src/anchor_seen.py`, inside points now go to the anchor fraction.
  Val on burst (`/scratch/ss20288/f1/anchorfix`, base = v5m stacker OOF `rebuild/timing_dt0.02/oof_diag.csv`, 250 clips/track, same anchors for both codes):
  | setting rel 0.02 sb 3 | partial clips (1,463) | full-overlap clips (1,502) |
  |---|---|---|
  | path off (production) | +0.0017 | +0.0112 |
  | path on, original code | −0.0060 | +0.0197 |
  | path on, fixed code | +0.0001 | +0.0305 |
  The fix removes the loss, but moving inside points still does not beat path-off on partial clips (best overall: rel 0.03 sb 3 path off,
  +0.0018). Full-overlap clips are the exact-footage rows, which v5o already covers with copied xy. Keep `PATH_ANCHOR=0`; no v5n rebuild.
  Note: on the v5m stacker base the partial-clip anchor gain is +0.0017, down from §21's +0.0046 on the v4r base.
- **O2. Lap-vote A1 in a full v5n rebuild** (Opus idea 3, `LAPDEDUP=1 LAPBIN=25`, +0.0001…+0.0004, 5–7 h). A1 OOF +0.0002…+0.0004
  (§27); A1 gains have realised 0.84–1.5× on LB. Paired OOF/holdout vs v5n with `addon_eval.py`.
- **O3. Dutch "drive 9" identity** (Opus check 3, <1 h, guards −0.011 LB). 110 clips, lowest yaw-fit gain, 24 % prefer a shift > 40 m.
  Compare the drive's mean MegaLoc/PE descriptor to the other Dutch and Miami components; validate the method on the simulated triples.
  Re-examine only if it clusters with Miami.
- **O4 (only if time is left). Is the test-only-lap shift a different car?** Cluster clips by the static cockpit band (halo, helmet, mount).
  If test-only laps are other cars, a vertical-shift search in `frame_align` NCC is the fix; too large for 9 Dec, report material.

### 14.4 Submissions and gate
- The +0.005 gate rejects every remaining idea (all are +0.0003…+0.002), and both audits show it would have rejected v5m and v5n.
  Proposal for the user and teammate to decide: for these rows-limited changes, submit when the **paired** fold gain has lap-bootstrap
  CI > 0 and the holdout does not drop; log every holdout look as before.
- Slots: 8 Dec: v5o; then the first of C2/C3/O3 that passes. 9 Dec: the joint build of everything that passed (v5o + C2 + C3 + one
  A1 rebuild with C1/O2), then final selection = best public + the joint build.
