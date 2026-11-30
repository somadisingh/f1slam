# F1-SLAM — Research synthesis and solution plan (v1, 2026-11-30)

Kaggle: https://www.kaggle.com/competitions/f-1-slam-cs-gy-6643-fall26 · Repo: github.com/somadisingh/f1slam

Evidence base: our EDA on the training labels (`analysis/eda1-5*.py`), a local copy of the official
metric (`src/metric.py`), and five literature streams in `output/research/` (A place recognition,
B visual odometry, C map matching, D learning formulation, E data structure and competitions;
~250 verified references, search logs, and the per-paper WHY/HOW/WHAT with provenance-labelled
weaknesses). Claims tagged **[measured]** come from our own runs; **[lit]** from a cited paper;
**[inferred]** are our reasoning and must be tested before being relied on.

---

## 1. What is scored, and where the points are

`clip = track_ok × (0.10 + 0.25·s_start + 0.15·s_span + 0.50·s_path)`, with s_start → 0 at 100 m,
s_span → 0 at 60 m, s_path → 0 at 20 % (Procrustes RMSE / true path length). A wrong track zeroes the clip.

**Facts that drive the design [measured]**
1. The scored path is the reference racing line: train telemetry x,y equals the map interpolated at the
   same lap fraction to 0.9 m RMS (rigid, scale 1.0004). Lap fraction is arc length (non-linearity 1e-5).
   ⇒ every scored quantity is a function of **(track, fraction(t))**.
2. Error budget with the track correct (2,000 train clips, `eda5_budget.py`, path length = full clip):

   | Prediction | total | s_start | s_span | s_path |
   |---|---|---|---|---|
   | exact fraction at the 6 times | 0.996 | 1 | 1 | 0.993 |
   | true start/end, mean speed profile | 0.978 | 1 | 1 | 0.956 |
   | true start/end, constant speed | 0.952 | 1 | 1 | 0.905 |
   | true start, span from speed prior only | 0.895 | 1 | **0.505** | 0.939 |
   | straight line, true start/end | 0.911 | 1 | 1 | 0.823 |

   Stream E measured with the *6-point* path length: straight line 0.59, constant-speed arc 0.78,
   arc 50 m off 0.72. **The metric's "true path length" is ambiguous; we plan for the stricter reading**
   (6 points), under which getting fraction(t) right is worth up to ~0.2 of the path term.
3. Track is a gate. 23 circuits appear; Saudi never does (never predict it). Dutch, Miami and São Paulo
   are test-only (maps, no video). Unseen share of test is unknown (≈13 % if uniform over circuits).
4. Train clips are qualifying-lap windows. 11,116 recording groups over 15,240 clips (stream E);
   47.9 % of clips overlap another; if test was split at random from the same footage, ≈47 % of
   seen-track test clips may share exact frames with train [inferred from an overlap model; untested].

**Targets implied by the metric** (our arithmetic): seen-track ID ≥ 99.5 %; unseen-track ID ≥ 85 %;
median start error ≤ 5 m; span error ≤ 1–2 % of distance (≈ 4–8 m); fraction(t) good to a few metres.

## 2. What the literature says, per sub-problem

| Sub-problem | Best-supported approach | Key evidence | Main risk |
|---|---|---|---|
| Track + position on seen circuits | Retrieval of frame descriptors against 6.7 M labelled train frames + per-track HMM/Viterbi over lap position with a speed prior (topometric localisation) | Sattler CVPR'19: pose regression ≈ retrieval, never consistently better [lit]; Badino'11, Doan ICCV'19, Xu RA-L'21 HMM route localisation [lit]; MegaLoc/BoQ (MIT) zero-shot [lit] | Long straights alias; night circuits; lap bins with no training coverage |
| Distance travelled (span) | Supervised speed (+ yaw-rate) regressor trained on per-frame telemetry, with uncertainty | No off-the-shelf monocular VO reaches 1–2 % scale: DPVO/DROID ≈ 54 m ATE on KITTI from scale drift; DF-VO 1.65 % with in-domain depth [lit]; metric-depth models fail on scale [lit, 2611.20518] | Train/test domain shift is small here (same season, same cameras) — favourable [inferred] |
| Heading/curvature profile | DPVO (MIT, ~60 fps) or learned yaw rate; rotation drift ~0.3°/100 m [lit] | VROOM (only F1-onboard VO work): car masking essential, fails < 12 fps [lit] | Vibration, halo, blur |
| Unseen circuits | Geometry-only matching of heading-vs-distance to the maps | Our simulation: 88 % track top-1 on real profiles at moderate VO noise, 80–86 % on Dutch/Miami/SP; 8 % when < 20° of turning; top-50 % confident ≈ 100 % [measured, synthetic noise] | Real VO noise heavier-tailed than simulated |
| Fusion + open set | Calibrated product of experts over (track, start, scale); max-logit open-set rejection; leave-tracks-out threshold | Vaze ICLR'22 [lit]; Chao ECCV'16 calibrated stacking [lit]; Brubaker CVPR'13 VO-on-map [lit] | Calibration across seen/unseen |
| Learning backbone | Frozen per-frame embeddings first (DINOv2/v3, PE-core, SigLIP2 for appearance; V-JEPA 2 for motion); classification over ~1,000 circular lap bins with soft labels | Image encoders ≥ video encoders on appearance probes, V-JEPA 2 leads SSv2 motion [lit]; classification beat regression on 13/16 backbones for angles [lit] | Decode throughput is the real bottleneck [inferred] |
| Decoding | Track = argmax P(k)·E[score | k]; start/span = posterior peak after convolving with the 100 m / 60 m triangle; never circular | Derived in streams C and E; mean can be badly wrong on bimodal posteriors | Needs calibrated posteriors |

## 3. Architecture

```
video ─► decode (NVDEC/PyAV) ─► per-frame embeddings (cached, fp16)
             │                         │
             │                         ├─► [A] retrieval / lap-bin classifier ─► p(track, fraction | frame)
             │                         │
             └─► [B] motion head: speed_t, yawrate_t (+σ) ─► distance d(t), heading θ(t)
                                                   │
                       [C] map matcher: θ vs arc length on 23 maps ─► p(track, start, scale | motion)
                                                   │
   [F] fusion: per-track HMM over lap position, transition = speed from [B], emission = [A] (+ floor)
       × geometry likelihood [C]; open-set route to Dutch/Miami/SP when [A] is unconfident
                                                   │
   [E] metric-aware decoder ─► track, fraction_start, fraction_end, 6 points (map at fraction(t_k),
                                  or the motion path when the position posterior is broad)
```

## 4. Validation protocol (fixed before any modelling)

- **Folds:** `StratifiedGroupKFold` (5 folds) on stream E's `group_id`, stratified by track. Every score
  is reported overall and split by "has an overlapping partner in train folds" vs not.
- **Open-set folds:** leave-3-seen-tracks-out (several random triples) to tune the unseen-track route
  and calibration; never tune on the public LB.
- **Scorer:** `src/metric.py`, both path-length readings and with/without reflection; we optimise
  the stricter.
- **Adoption rule:** a change is kept only if CV improves by ≥ 0.005 with a paired bootstrap 95 % CI
  above 0 (clip-level), on both the overlap and non-overlap subsets. LB public-minus-private noise is
  ≈ 0.007 SD [inferred, stream E], so the LB is a sanity check, not a selector.
- **Adversarial validation** train vs test once embeddings exist (domain shift check).

## 5. Work plan (ordered by expected score per GPU-hour)

**Phase 0 — infrastructure and probes (days 1–2).**
- P0.1 Decode/embedding throughput benchmark on one A100 (NVDEC vs PyAV; 5/10/25 fps; 224–518 px).
- P0.2 Video inspection: overlays, static car-body mask, camera consistency (running).
- P0.3 **Exact-frame overlap probe**: perceptual hash of every test frame at 5 fps vs train frames; and
  test-vs-test. If large, overlapping clips inherit exact (track, fraction(t)) from train telemetry.
  *Decision for the user/staff (rules): it uses only competition data, but stream E recommends asking.*
- P0.4 Folds, scorer, submission writer + validator (23 ids, NFC São Paulo, no NaN); constant
  baselines to check the scorer end-to-end.

**Phase 1 — zero-training appearance baseline (days 2–4).** MegaLoc/BoQ frame descriptors at 5 fps
(masked car body), FAISS kNN, per-track Viterbi with telemetry speed prior, map lookup for outputs;
open-set via retrieval confidence. Expected: very strong on seen tracks [inferred]. First submission.

**Phase 2 — motion head (days 3–7).** Frozen V-JEPA 2 (MIT) and/or optical-flow features → per-frame
speed + yaw-rate with heteroscedastic loss and a clip-distance head; trained on telemetry with grouped
folds. Target ≤ 2 % distance error. Cross-check heading with DPVO on a subset.

**Phase 3 — geometry matcher and fusion (days 5–9).** Stream C's grid matcher (heading-vs-distance,
23 maps, no S/F crossing) on Phase-2 motion; calibrated product of experts with Phase 1; open-set
routing; leave-3-tracks-out tuning; metric-aware decoder.

**Phase 4 — learned appearance (days 8–14).** Fine-tune a descriptor (DINOv2/v3 last blocks + SALAD/BoQ
head, MIT parts only) with (track, 10–25 m bin) classes and positives from different laps; or the
lap-bin classifier on frozen features (stream D P1). Night-style augmentation from our own frames.

**Phase 5 — transductive and ensembling (days 12–18).** Test-test stitching of overlapping clips,
geometry-confident pseudo-labels for the 3 unseen circuits (re-fit their appearance), model averaging,
TTA; final selection on CV only.

## 6. Experiments, each with a falsifiable hypothesis

| ID | Hypothesis | Measure | Kill criterion |
|---|---|---|---|
| X1 | ≥ 30 % of test clips share exact frames with train | hash-match rate | < 5 % → drop overlap branch |
| X2 | Frozen MegaLoc kNN + HMM gets seen-track ID ≥ 99 % and median start ≤ 10 m | grouped CV | ID < 95 % → fine-tuned descriptor first |
| X3 | Learned speed head gives ≤ 2 % distance error | CV span error | > 4 % → integrate retrieval fraction(t) for span instead |
| X4 | Geometry on predicted motion keeps ≥ 80 % unseen-track ID | leave-3-out CV | < 60 % → appearance-cluster + geometry voting over test clips |
| X5 | Fusion beats best single expert by ≥ 0.005 | CV, paired bootstrap | otherwise keep the simpler model |
| X6 | Decoder (peak-of-triangle) beats argmax/mean | CV | otherwise argmax |

## 7. Risks

1. **VO on real onboard footage is worse than simulated** (VROOM drift; heavy tails) → learned
   heads trained on our telemetry, not off-the-shelf VO; geometry used only where confident.
2. **Unseen circuits misrouted** to a seen track (zero score) → leave-tracks-out calibration;
   clip clustering across the test set.
3. **Overfitting to recordings** → grouped folds; positives from different laps.
4. **Decode cost** (≈ 11 M 1080p frames) → benchmark first; cache embeddings once.
5. **Licences** (rules allow pretrained models; note DINOv3, SuperPoint custom; MASt3R, VGGT, π3,
   CUT3R non-commercial; SALAD code GPL-3) → prefer MIT/Apache weights; academic use only.
6. **Metric ambiguities** (path-length definition, reflection, "track-weighed" mean) → optimise the
   strict reading; confirm with staff.

## 8. Compute

A100 40 GB via burst (accounts `cs_gy_6643-2026fa`, `cs_gy_6923-2026fa`, `cs_gy_9223_int3-2026fa`;
partitions `c12m85-a100-1`, `c24m170-a100-2`). Estimated budget (streams B, D; unmeasured):
decode + embeddings 10–25 GPU-h; motion head 10–20 GPU-h; DPVO subset ≤ 25 GPU-h; fine-tuning 20–40 GPU-h.

## 9. Open questions

1. Deadline and team (affects Phase 4–5 scope).
2. Exploiting exact footage shared between train and test: allowed? (competition data only, but ask staff)
3. Metric: "true path length" = full clip or 6-point polyline? Reflection allowed? "track-weighed mean"?
