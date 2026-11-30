# Stream C: registering a short VO trajectory to 24 known racing lines (which track, where, how far), and fusing that with appearance

Date: 2026-11-30. Stream C of 5. Protocol: CONTEXT.md (literature-survey + three-way-scan + critical-thinking).
Files: this report; `C_search_log.json`; `C_references.bib` (33 verified entries); scripts and raw results in
`C_scripts/` (`c0_extract.py`, `c1_feasibility.py`, `c2_summarise.py`, `c3_heading_check.py`,
`results/feasibility_rows.csv`, `results/summary.md`; v2 for the official metric:
`c4_official_metric.py`, `results/official_rows.csv`, `results/official_summary.md`).

---

## 0a. Update after the official metric was published (v2, 2026-11-30)

The official clip score is track · (0.10 + 0.25 s_start + 0.15 s_span + 0.50 s_path).
- Track is a **gate**: a wrong track scores 0.
- s_start falls linearly to 0 at 100 m, measured in metres along the map with **no wrap**.
- s_span falls linearly to 0 at 60 m.
- s_path falls to 0 when the similarity-fit RMSE reaches 20 % of the true path length.
- Saudi never appears. Dutch, Miami and São Paulo appear only in test.

Changes made: Section 6 is rewritten for this exact formula, and Section 2.7 adds a re-run with 23 candidate
maps, the no-wrap constraint and 3 unseen tracks. The v1 numbers in Sections 0-2.6 used 24 candidates and a
circular start error. They are kept for traceability.

**Headline v2 numbers.** These are geometry only, at moderate synthetic VO noise, using the official clip
score (mean over clips, a wrong track scores 0):

| Clip set | Official score | Track accuracy |
|---|---|---|
| Real seen-track telemetry | 0.79 | 88 % |
| Synthetic clips on the 3 test-only circuits, demean / detrend | 0.74 / 0.82 | 80 / 86 % |
| Seen-track telemetry, **track given (e.g. by appearance)** | 0.89 | 100 % |

- Organiser's zero-shot baseline: 0.75.
- Track accuracy per test-only circuit, moderate noise: Dutch 97 %, São Paulo 77-83 %, Miami 67-77 %.
- With the track given, s_path is about 0.95 and s_start about 0.87. **s_span is about 0.65 and is the weak
  term:** a 5 % VO scale error on a 390 m clip is about 20 m, against a 60 m zero point. VO scale, or a span
  prior, is therefore worth more than position refinement.
- An explicit Bayes decoder (marginal track × expected score, triangle-kernel start/span) was **no better than
  argmin decoding** (±1 point) with an uncalibrated likelihood. Its value comes once geometry is fused with
  appearance (Section 6).
- **New structural prior:** no train clip crosses the start/finish line (0/15,240 have fraction_end <
  fraction_start, and none start above 0.99). Windows that wrap are now forbidden.

## 0. Summary of findings (v1: 24 candidate maps, circular start error)

1. **Geometry alone identifies track and position for most clips, including the 4 tracks with no video.**
   Our feasibility test matched heading-vs-distance profiles against all 24 maps, with free rotation and a
   ±20 % distance-scale search. Results on 600 real train-telemetry clips (30 per seen track):
   - **Near noise-free input** (telemetry heading, which already differs from the map tangent by 2.4° RMS):
     track top-1 is **98.2 %**, and **98 % of starts are within 50 m**.
   - **"Moderate" VO noise** (5 % scale error, 2° white noise, 3°/√100 m random walk, 2°/100 m yaw-rate bias):
     track top-1 is **87 %**, top-3 is **96 %**, and 85 % of starts are within 50 m. When the track is right,
     the median start error is 6 m.
   - **Severe VO noise:** track top-1 drops to **58-60 %**.

   On clips cut synthetically from the 4 unseen maps, accuracy at moderate noise is **70-81 %**, the same
   range as the 20 seen tracks (71-74 %). Geometry is therefore a usable zero-shot channel for Dutch, Saudi,
   Miami and São Paulo.
2. **Geometry fails on straights, and the matcher knows when.** Under moderate noise, accuracy is 8 % for
   clips with less than 20° of total turning, 49 % for 20-60°, and 95 % above 150°.
   - The top-1/top-2 track-score margin is a good confidence signal. The 50 % most confident clips are
     **99.8-100 % correct even under moderate noise**.
   - The geometric likelihood is therefore "sharp or flat". The fusion should let appearance decide where
     geometry is flat (straights, Monza-like layouts: Italian GP 60 %).
   - All 600 sampled train clips had at least 20° of turning. 59 % had more than 150°, and only 4 % fell in the
     20-60° bin.
3. **Span and path are mostly solved by VO itself; map snapping is a refinement.**
   - **Span:** after matching, the median span error is 3-4 % of clip length under moderate noise. This is
     dominated by the VO scale error, which the scale search only partly corrects.
   - **Path:** the 6 scored points are compared after a similarity transform. The raw VO path already has a
     median normalised Procrustes error of 1.9 % (moderate). Snapping to the matched map cuts the median to
     1.3-1.4 %, but the *mean* only improves when snapping is gated by the match margin (3.1 % → 2.3 %).
4. **Literature consensus** (Newson & Krumm; Brubaker et al.; Floros et al.; Badino et al.; Gustafsson et al.):
   use a sequential Bayesian model on the map's 1-D arc-length coordinate. Odometry drives the transition, and a
   shape or appearance term drives the emission. Represent the posterior non-parametrically: a grid/HMM, a
   Gaussian mixture or particles.
   - Our setting is unusually easy on the *map* side: 24 closed loops, about 125 km in total, against 2,150 km
     in Brubaker et al.
   - It is unusually hard on the *time* side: 5-15 s clips, against the ≈52 s Brubaker et al. needed to
     localise from stereo VO.
   - A brute-force grid over (track, start, scale) is exact and cheap: 920 clips × 4 noise levels × 2 scorers
     ran in 18 s on 8 CPU cores.
5. **Metric-aware decoding matters** (Nitzan et al. 2016). The posterior circular mean is Bayes-optimal only
   for the cosine cost. It is also optimal under squared/absolute periodic error when the posterior is
   *unimodal and symmetric*.
   - Ours is multimodal (repeated corners, two tracks).
   - Choose the decoder after the metric is published: circular median for |Δs| loss, posterior mode for
     hit/threshold losses.
   - Decide the track first by marginal probability. The position score is presumably void when the track is
     wrong.

---

## 1. Search log summary (full log: `C_search_log.json`)

| Channel | What happened |
|---|---|
| `paper_search.py --sources arxiv` (14 field-syntax queries, retry ×3 with 30 s back-off, 15 s spacing) | **arXiv export API returned HTTP 429 (rate limited) for every query.** Five other streams were hitting the same API at the same time. Per protocol we did not bypass this. All queries are logged with 0 results. |
| arXiv web search (arxiv.org/search, abstract field), 6 queries | Counts: "map matching" odometry → 6; OpenStreetMap "visual odometry" → 1; OpenStreetMap odometry localization → 2; autonomous racing localization → 65 (first 42 screened); curvature trajectory matching localization → 29 (0 relevant); "generalized zero-shot" calibrated stacking → 1. |
| Web search (targeted, for seminal and venue papers) | 30 queries (logged). Each candidate was verified by opening an official, venue or indexing page. |
| Full-text reads (PDF → text, local extraction) | Newson & Krumm 2009; Brubaker et al. 2016 (PAMI); Floros et al. 2013; Badino et al. 2012; Lim et al. 2024 (SynPF); Nitzan et al. 2016; Hoffmann et al. 2026 (A2RL, localisation sections); Chao et al. 2016 (GZSL, method section); Ninan & Rathinam 2023 (via the PMC full-text page). |
| Dropped | Gustafsson et al. 2002 full text (host DNS failure; the record is verified, so it is kept as abstract-only). Alt & Godau volume/pages (dblp/scilit bot-protected; existence verified, pages omitted). Racing-localisation candidates whose abstract does not describe localisation. |

Screening outcome: about 140 records were screened. **33 verified references** are in the bib, and 30 are
discussed below. Evidence tiers: peer-reviewed journal/conference (26), arXiv preprint (6), and accepted RA-L
with an arXiv-only record (1).

---

## 2. Feasibility test (local, CPU, 18 s): heading-profile matching against all 24 maps

### 2.1 Set-up (`C_scripts/c1_feasibility.py`)

**Maps.** Each 1,001-point racing line gets a periodic cubic spline in arc length. The heading θ(s) is sampled
every ≈2 m and unwrapped. It is concatenated over two laps (θ + total turning) so windows can cross the
start/finish line.

**Clips.**
- 600 real train clips: 30 per seen track. The telemetry heading and speed-integrated distance stand in for
  an ideal VO.
- 320 synthetic clips cut from the maps: 30 per unseen track and 10 per other track. Lengths are drawn from the
  train distribution (median 392 m, P10-P90 238-665 m).

**VO noise model.** The noise is applied after resampling to a 2 m observed-distance grid:

| Level | Global distance-scale error σ | White heading noise | Heading random walk | Constant yaw-rate bias σ |
|---|---|---|---|---|
| clean | 0 | 0 | 0 | 0 |
| mild | 2 % | 1° | 1°/√100 m | 0.5°/100 m |
| moderate | 5 % | 2° | 3°/√100 m | 2°/100 m |
| severe | 10 % | 5° | 8°/√100 m | 5°/100 m |

These are *assumed* values. Stream B (VO) should replace them with measured monocular-VO error on F1 onboard
footage. For calibration, the telemetry heading already differs from the map tangent by **2.42° RMS (median),
4.3° P90** (`c3_heading_check.py`). So "clean" telemetry is not noise-free.

**Score.** For each track, start index i and scale k (0.80-1.20, step 0.02), we compute the MSE between the
clip heading and the map heading window. Two variants:
- **(A) demean:** remove the best constant offset. This is equivalent to the free rotation in the path metric.
- **(B) detrend:** also remove the best linear trend, which absorbs a constant gyro/yaw-rate bias.

Both are computed exactly for all i at once with FFT cross-correlation plus cumulative sums. Decoding takes
the argmin over (track, i, k).

**Path check.** The 6 scored points sit at 25-75 % of clip time. We compare the VO-integrated points and the
map-snapped points with the truth, using a normalised RMS after Umeyama similarity alignment without
reflection.

### 2.2 Results: real telemetry clips, 20 seen tracks (n = 600 per row)

| Noise | Scorer | Track top-1 | Top-3 | Start error ≤ 20 m | ≤ 50 m | Median start error (correct track) | Median span error |
|---|---|---|---|---|---|---|---|
| clean | demean | **0.982** | 0.995 | 0.967 | 0.980 | 3.6 m | 0.7 % |
| mild | demean | 0.957 | 0.993 | 0.912 | 0.953 | 4.6 m | 2.6 % |
| moderate | demean | **0.873** | 0.962 | 0.747 | 0.853 | 6.4 m | 3.8 % |
| moderate | detrend | 0.842 | 0.933 | 0.770 | 0.822 | 6.1 m | 3.2 % |
| severe | demean | 0.583 | 0.773 | 0.403 | 0.522 | 11.4 m | 8.1 % |
| severe | detrend | 0.597 | 0.795 | 0.458 | 0.568 | 9.0 m | 6.2 % |

### 2.3 Results: map-synthesised clips, unseen 4 tracks vs seen 20 (detrend)

| Noise | Unseen top-1 (n = 120) | Seen top-1 (n = 200) | Unseen start ≤ 50 m |
|---|---|---|---|
| mild | 0.917 | 0.865 | 0.917 |
| moderate | 0.808 | 0.740 | 0.808 |
| severe | 0.583 | 0.465 | 0.550 |

Per unseen track (moderate, detrend), track top-1 / top-3:

| Track | Top-1 | Top-3 |
|---|---|---|
| Dutch | 0.93 | 0.97 |
| São Paulo | 0.80 | 0.90 |
| Saudi | 0.77 | 0.87 |
| Miami | 0.73 | 0.90 |

### 2.4 What drives success (all clips, detrend)

**By total turning in the clip.**

| Noise | < 20° | 20-60° | 60-150° | > 150° |
|---|---|---|---|---|
| mild | 0.34 | 0.85 | 0.86 | 0.96 |
| moderate | **0.08** | 0.49 | 0.81 | **0.95** |
| severe | 0.04 | 0.05 | 0.42 | 0.79 |

**By clip length.**

| Noise | < 250 m | 250-400 m | 400-600 m | > 600 m |
|---|---|---|---|---|
| moderate | 0.60 | 0.78 | 0.86 | 0.97 |
| severe | 0.34 | 0.45 | 0.65 | 0.84 |

**Selective accuracy.** Clips are ranked by the log ratio of the second-best to the best track MSE.

| Noise | Scorer | Top 25 % | Top 50 % | Top 75 % | All |
|---|---|---|---|---|---|
| moderate | demean | 1.000 | 0.998 | 0.958 | 0.814 |
| moderate | detrend | 1.000 | 1.000 | 0.968 | 0.815 |
| severe | detrend | 0.996 | 0.896 | 0.707 | 0.566 |

**Weakest seen tracks** (moderate, detrend):

| Track | Top-1 | Likely reason |
|---|---|---|
| Italian | 0.60 | long straights |
| Chinese | 0.70 | |
| Abu Dhabi | 0.73 | |
| Las Vegas | 0.73 | long straights |

### 2.5 Path component (normalised Procrustes RMS of the 6 points; lower is better)

| Noise | VO path, median / mean | Map-snapped, median / mean | Snap only if margin > 0.5, mean |
|---|---|---|---|
| clean | 0.008 / 0.022 | 0.005 / 0.018 | 0.018 |
| moderate | 0.019 / 0.031 | 0.013 / 0.025-0.031 | 0.023-0.026 |
| severe | 0.042 / 0.052 | 0.032 / 0.046-0.057 | 0.045-0.048 |

### 2.6 Interpretation and caveats

**What the test shows (our measurements).**
- The 24 racing lines are geometrically distinctive at the 200-700 m scale *whenever the clip contains a
  corner*.
- A trivially cheap exhaustive matcher gets about 87 % track accuracy at moderate VO noise, with no learning
  and no appearance.
- Under severe noise, detrending (gyro-bias invariance) helps. Under low noise it hurts, because it throws
  away the information in constant-radius arcs. A likelihood that models the bias as a nuisance with a prior is
  the principled middle ground (Section 7).

**What it does *not* show (caveats).**
- (i) The noise model is synthetic. Real monocular VO at 50 fps, 170 km/h, with motion blur, onboard vibration,
  the halo pillar and other cars, may have heavier tails. Brubaker et al. report heavy-tailed monocular VO
  outliers that broke localisation on 3 of 11 KITTI sequences.
- (ii) Telemetry "clean" heading is not VO output.
- (iii) Seen-track synthetic clips sample start positions uniformly. Real clips concentrate where the source
  videos were (EDA finding 5), so per-track numbers will shift.
- (iv) The scale search assumes a single global scale error per clip. Scale drift within a clip is untested.
- (v) We did not test temporal misalignment between VO and frames, or lateral line offset. Different cars take
  different lines, but heading residuals of 2.4° RMS already include this for the training laps.

### 2.7 v2 re-run under the official metric (`c4_official_metric.py`, 54 s on 8 cores)

**Protocol.**
- 23 candidate maps; Saudi is removed.
- Windows that cross the start/finish line are forbidden.
- Synthetic clips are cut inside one lap: 30 each for Dutch, Miami and São Paulo, and 10 for each seen track.
- Same 600 telemetry clips and the same noise model as v1.
- s_path uses the denominator "polyline length of the 6 true points". This is an **assumption**. If the
  official "true path length" means the whole clip, e_path halves; `score_alt` in the CSV gives that variant,
  about +0.01.
- Decoders:
  - **D0:** argmin MSE.
  - **D1:** posterior ∝ exp(−n·MSE/2τ²) with τ ∈ {2, 4, 8}°. Track = argmax P(k)·E[score | k]. Start and span
    = argmax of the posterior convolved with the 100 m / 60 m triangles. Path is snapped when ≥ 80 % of the
    within-track mass is within ±50 m.
  - **Oracle-track:** D1 restricted to the true track.

**Mean official clip score.** Values are demean / detrend (D1 uses τ = 4°).

| Noise | Clips | D0 (geometry only) | D1 (Bayes) | Oracle track | Track accuracy (D0) |
|---|---|---|---|---|---|
| mild | seen telemetry | 0.89 / 0.82 | 0.89 / 0.82 | 0.93 / 0.91 | 0.96 / 0.89 |
| mild | 3 test-only, synthetic | 0.91 / 0.91 | 0.91 / 0.88 | 0.96 / 0.96 | 0.93 / 0.93 |
| moderate | seen telemetry | **0.79** / 0.77 | 0.78 / 0.77 | **0.89** / 0.89 | 0.88 / 0.85 |
| moderate | 3 test-only, synthetic | 0.74 / **0.82** | 0.74 / 0.82 | 0.90 / 0.94 | 0.80 / 0.86 |
| moderate | seen, synthetic (uniform starts) | 0.64 / 0.69 | 0.64 / 0.70 | 0.87 / 0.90 | 0.69 / 0.73 |
| severe | seen telemetry | 0.50 / 0.52 | 0.47 / 0.49 | 0.81 / 0.84 | 0.59 / 0.60 |
| severe | 3 test-only, synthetic | 0.45 / 0.55 | 0.48 / 0.52 | 0.80 / 0.83 | 0.52 / 0.60 |

**Component scores, oracle track, moderate, demean.**

| Clips | s_start | s_span | s_path | Median e_start | Median e_span |
|---|---|---|---|---|---|
| Seen telemetry | 0.87 | **0.65** | 0.95 | 7.2 m | 15.5 m |
| 3 test-only, synthetic | 0.81 | 0.67 | 0.99 | 3.4 m | 7.6 m |

**Path, official normalisation, oracle track.**
- The VO path gives a median e = 0.64 % at moderate noise; map snapping gives 0.33-0.39 %.
- Mean s_path is 0.952 for VO and 0.960-0.964 for snapped. Path is nearly saturated either way.

**Takeaways.**
1. Track identity gates everything. Geometry alone gets about 0.8 of an "oracle-track" score at moderate
   noise.
2. Given the track, **span** (VO scale) is the largest remaining loss. It costs 0.15 × 0.35 ≈ 0.05 per clip,
   more than start (0.25 × 0.13 ≈ 0.03) or path (0.5 × 0.05 ≈ 0.025).
3. The decoder sophistication of D1 does not matter much yet. It matters once appearance and geometry
   disagree (Section 6).
4. Per test-only circuit at moderate noise (D0 track accuracy, demean / detrend): Dutch 0.97 / 0.97,
   São Paulo 0.77 / 0.83, Miami 0.67 / 0.77.

---

## 3. Per-paper three-way scan (WHY / HOW / WHAT + method weaknesses)

The paper-type checklist (empirical) follows academic-paper-reviewer §2.1: hypothesis clarity, operational
definitions, internal validity, external validity, statistical reporting, conclusion conservatism. Read scope is
stated per paper. Where scope is `abstract_only`, weaknesses are "not assessed".

### Theme A: HMM / Bayesian map matching and odometry-on-map global localisation

#### A1. Hidden Markov Map Matching Through Noise and Sparseness (Newson & Krumm, ACM GIS 2009)

Source: ACM SIGSPATIAL proceedings | Year: 2009 | Link: microsoft.com/research/publication/hidden-markov-map-matching-noise-sparseness/

- **WHY:** Nearest-road matching of noisy, sparse GPS fails. A principled model must balance measurement noise
  against path feasibility.
- **HOW:** HMM whose states are road segments. Emission is Gaussian on the great-circle distance to the
  segment, with σz = 4.07 m estimated by MAD. Transition is exponential in |great-circle − route distance|, with
  β estimated robustly. Viterbi decoding. Breaks are healed by deleting points.
- **WHAT:** Perfect route on an 80 km, 1 Hz drive. Route-mismatch error is 0.11 % at a 30 s sampling period.
  Robust to 50 m noise at long sampling periods. Surprisingly, it is *more* sensitive to noise at 1 s
  sampling.
- **Method weaknesses** (empirical; read: full text)
  - checked: found: operational definitions, statistical reporting (partial: single route, no CIs), external
    validity | checked: none found: internal-validity threats discussed | not checked: (none)
  - Ground truth is the algorithm's own output, hand-corrected in a tool limited to "choosing alternate HMM
    states or transitions". It distorts results when the inspector misses plausible-looking errors.
    [author-acknowledged in part, section: 5 "Ground Truth Data"] [reader-inferred for the bias]
  - Degradation is simulated by adding Gaussian noise to one 80 km Seattle drive, while the authors note GPS
    errors are "not strictly Gaussian" (section 3.1). The tested robustness overstates robustness to correlated,
    biased error such as VO drift. [author-acknowledged, section: 3.1] [reader-inferred for the extrapolation]
  - The method is batch Viterbi. An online variant is only speculated, and σz/β are not optimised.
    [author-acknowledged, sections: 3 and 5.2]
- **Applicability to us:** directly usable as the decoder skeleton. Emissions must change from absolute
  position to *rotation-invariant shape* (heading residual), because VO has no global frame.

#### A2. Lost! / Map-Based Probabilistic Visual Self-Localization (Brubaker, Geiger, Urtasun; CVPR 2013 and TPAMI 2016)

Source: CVF Open Access; IEEE TPAMI 38(4) | Years: 2013, 2016 | Links: openaccess.thecvf.com (CVPR 2013); cvlibs.net/publications/Brubaker2016PAMI.pdf

- **WHY:** Self-localise a car with no GPS and no appearance database, using only VO and a free road map
  (OSM). This works "in places that have never before been seen". It is exactly our 4-unseen-tracks case.
- **HOW:**
  - Lane-level graph of street segments, each with start/end, initial heading β and curvature α.
  - State is (street u, distance d along it, local heading θ, plus previous values), with a 2nd-order
    constant-velocity transition.
  - The VO observation is linear-Gaussian in (Δd, Δθ), with curvature α coupling d and heading.
  - The posterior per street is a Gaussian mixture, simplified by a variational KL bound. Streets below a
    probability threshold are pruned. Inference is distributed over workers.
- **WHAT:**
  - 4 m average error after 52 s of driving on a map with 2,150 km of roads (KITTI, stereo VO).
  - Sequences 04 and 06 are fundamentally ambiguous with any odometry, including GPS-based.
  - Monocular VO "suffers catastrophic failures" on 01, 08 and 10. On highway sequence 01 the odometry error
    exceeds 500 m.
  - The authors note the framework "could be easily extended to incorporate other visual cues".
- **Method weaknesses** (empirical; read: full text of TPAMI; CVPR version abstract_only)
  - checked: found: operational definitions ("localised" = single posterior mode for ≥ 10 s), statistical
    reporting (noise study averaged over 5 samples), external validity | checked: none found: confidence
    intervals | not checked: (none)
  - Gaussian odometry noise model. It fails when monocular VO produces heavy-tailed outliers.
    [author-acknowledged, section: Conclusions/experiments: "noise in the observations is likely heavy tailed"]
  - The noise-robustness study adds Gaussian noise to GPS-derived odometry, not real VO. It overstates
    robustness when real VO errors are correlated (scale drift). [author-acknowledged, section: 4.5 "Noise"
    describes the synthesis] [reader-inferred for the consequence]
  - All sequences come from one city's KITTI drives. External validity to 300 km/h onboard racing video is
    untested. [reader-inferred]
- **Applicability:** this is the closest prior art. Our map is 17× smaller (~125 km) but our clips are 4-10×
  shorter than their time-to-localise. Our feasibility test reproduces their qualitative finding: straight or
  ambiguous segments cannot be localised from odometry alone.

#### A3. OpenStreetSLAM: Global Vehicle Localization Using OpenStreetMaps (Floros, van der Zander, Leibe; ICRA 2013)

Source: IEEE ICRA | Year: 2013 | Link: vision.rwth-aachen.de/publication/00105

- **WHY:** VO drifts. A street graph can correct drift and give global position.
- **HOW:**
  - Directional chamfer matching of the VO path (a 250-frame history per particle) to OSM edges.
  - Weights are w = λ·exp(−λ·d_CM). Monte Carlo localisation uses 500 particles.
  - Initialisation is exhaustive chamfer matching over the street graph, triggered only after travelling *k*
    metres **and** accumulating a minimum turning angle θmin.
- **WHAT:** Outperforms VO alone on KITTI. Map information "signiﬁcantly reduces drift".
- **Method weaknesses** (empirical; read: full text)
  - checked: found: operational definitions, external validity (KITTI only) | checked: none found: variance
    across runs, sensitivity to λ, k, θmin | not checked: (none)
  - Needs a rough GPS prior ("can be several hundred meters off") and downloads only the surrounding map. It
    distorts the claim of "global" localisation when the prior is absent. [author-acknowledged, section: I
    Introduction]
  - The heuristic exponential-of-chamfer-cost likelihood has a hand-set λ. Particle weights are uncalibrated,
    which matters when fusing with another cue. [reader-inferred]
- **Applicability:** two ideas transfer directly. (1) The "minimum turning angle before trusting geometry"
  gate; our margin plays the same role. (2) Rotation-free path-to-polyline matching as the emission.

#### A4. Visual Topometric Localization / Real-Time Topometric Localization (Badino, Huber, Kanade; IV 2011, ICRA 2012)

Source: IEEE IV / ICRA (CMU RI pages) | Years: 2011, 2012 | Links: ri.cmu.edu/publications/visual-topometric-localization; .../real-time-topometric-localization

- **WHY:** Localise a vehicle *along a known route* without GPS. Topological methods are robust but coarse;
  metric methods are accurate but drift. Combine them.
- **HOW:**
  - The map is a 1-D route (one drive with GPS) with visual descriptors (and in 2012, 3D range features) at
    each location.
  - A discrete Bayes filter over route positions. The prediction uses measured velocity with Gaussian noise.
    The update uses learned similarity → probability pdfs (χ² / exponential).
  - **Each pdf is mixed with a uniform floor α** to absorb perceptual aliasing.
- **WHAT:**
  - IV 2011: 2.7 m mean error and about 10 m worst case on an 8.8 km route.
  - ICRA 2012: about 1 m mean error on 8 km, across months of seasonal and lighting change. It converges from
    a wrong initial position (kidnapped robot).
- **Method weaknesses** (empirical; read: full text of ICRA 2012; IV 2011 abstract_only)
  - checked: found: operational definitions, external validity (one route), statistical reporting (mean, std,
    max) | checked: none found: comparison with other filters | not checked: (none)
  - The map requires a prior traversal with appearance capture at every route location, so it is inapplicable
    where no reference traversal exists (our 4 unseen tracks, and 5 % bins with no train clip).
    [reader-inferred]
  - Single route per paper. The uniform-floor weight α is set by hand. [reader-inferred]
- **Applicability:** this is the **template for our fusion**. A 1-D discrete Bayes filter on lap fraction,
  with velocity (VO) prediction, an appearance-retrieval emission plus a uniform floor, and kidnapped-robot
  initialisation. For a 1,001-node (or 5,000-node at 1 m) loop × 24 tracks, the grid filter is exact and
  costs microseconds.

#### A5. Particle Filters for Positioning, Navigation, and Tracking (Gustafsson et al., IEEE TSP 2002)

Source: IEEE Trans. Signal Processing 50(2) | Year: 2002 | Link: doi 10.1109/78.978396

- **WHY:** Nonlinear, multimodal positioning problems such as terrain and road-map matching.
- **HOW:** Particle filter with marginalisation (Rao-Blackwellisation).
- **WHAT:** A car's driven path matched to a street map gives GPS-comparable accuracy (per abstract).
- **Method weaknesses:** not assessed (read scope: abstract_only). The full text host was unreachable.

#### A6. Monte Carlo Localization for Mobile Robots (Dellaert, Fox, Burgard, Thrun; ICRA 1999)

Source: IEEE ICRA | Year: 1999 | Link: ri.cmu.edu/publications/monte-carlo-localization-for-mobile-robots

- **WHY:** Represent a multimodal pose posterior for global localisation.
- **HOW:** Sample-based posterior.
- **WHAT:** Faster, more accurate and less memory-hungry than grid-based Markov localisation (per abstract).
- **Method weaknesses:** not assessed (read scope: abstract_only).
- **Note:** on a 1-D loop with only ~10^5 cells (24 tracks × 5,000 m), the grid is exact and cheap. The MCL
  advantage does not apply. [reader-inferred]

#### A7. A Survey on Map-Matching Algorithms (Chao, Xu, Hua, Zhou; arXiv 1910.13065, ADC 2020 submission)

- **WHY:** No taxonomy covers twenty years of map matching.
- **HOW:** Taxonomy by matching model and working scenario, plus an experimental comparison of three
  representative methods.
- **WHAT:** A taxonomy, and evidence that the matching model affects performance.
- **Method weaknesses:** not assessed (read scope: abstract_only).

#### A8. Road Descriptors for Fast Global Localization on Rural Roads Using OpenStreetMap (Ninan & Rathinam, Sensors 2023)

Source: Sensors 23(18):7915 | Year: 2023 | Link: pmc.ncbi.nlm.nih.gov/articles/PMC10537067/

- **WHY:** Particle filters over large OSM maps converge slowly or not at all from global uncertainty.
- **HOW:** Per-node polar binary "road descriptor" (ray distance × angle). Row sums give rotation invariance,
  and the top 1,500 candidates seed MapLite's particle filter.
- **WHAT:**
  - Route 1: 0.5-0.7 m error.
  - Route 2: MapLite alone fails to converge even with 150k particles, while descriptor seeding converges to
    0.81 m.
  - Convergence is about 4× faster on Route 1.
- **Method weaknesses** (empirical; read: full text via PMC page)
  - checked: found: operational definitions, statistical reporting (means only), external validity (2 routes)
    | checked: none found: variance over runs | not checked: (none)
  - Performs worse on mostly straight roads. [author-acknowledged, section: 4.4 "Limitations"]
  - Particle collapse onto a wrong pose with fewer than 1,000 seeds on large maps. [author-acknowledged,
    section: 4.4]
  - Depends on OSM accuracy. [author-acknowledged, section: 4.4]
- **Applicability:** an independent replication of "straights are unlocalisable from geometry". It also shows
  that *descriptor-based global proposals + local refinement* beats a filter from a uniform prior.

#### A9. Odometer-Agnostic Drift Correction Using OpenStreetMap Lane Geometry (Caballero et al., arXiv 2609.10336, RA-L 2026)

- **WHY:** Map-assisted drift correction usually needs dense maps or sensor-specific matching.
- **HOW:** Align short recent odometry segments to sparse OSM lane centrelines, independent of the odometry
  source.
- **WHAT:** Consistent gains with LiDAR and visual odometry backends, largest under severe drift. No numbers
  in the abstract.
- **Method weaknesses:** not assessed (read scope: abstract_only).
- **Applicability:** confirms the "short segment ↔ centreline" alignment is a current, accepted design.

#### A10. OrienterNet: Visual Localization in 2D Public Maps with Neural Matching (Sarlin et al., CVPR 2023, arXiv 2304.02009)

- **WHY:** Localise single images against OSM rather than 3D maps.
- **HOW:** Neural BEV from the image, matched exhaustively against rasterised OSM over (x, y, yaw), trained
  only with poses.
- **WHAT:** Sub-metre accuracy; generalises to new cities.
- **Method weaknesses:** not assessed (read scope: abstract_only).
- **Applicability:** limited. Our "map" is a 1-D racing line with no semantics. The transferable idea is
  *exhaustive correlation of a learned query embedding against every map cell* (our FFT matcher is the
  hand-crafted analogue). A learned BEV of the track edges could replace VO heading if VO is poor.
  [reader-inferred]

### Theme B: curve / shape descriptors and partial matching

#### B1. Curvature Scale Space (Mokhtarian & Mackworth, TPAMI 1992)

- **WHY:** Recognise noisy planar curves under arbitrary scale and orientation.
- **HOW:** Curvature zero-crossings across Gaussian smoothing scales (CSS image; renormalised and resampled
  variants).
- **WHAT:** Invariant multiscale curve representation (per abstract).
- **Method weaknesses:** not assessed (read scope: abstract_only).
- **Use:** multiscale smoothing of κ(s) before matching. It reduces VO jitter, at the cost of erasing chicanes.
  [reader-inferred]

#### B2. An Efficiently Computable Metric for Comparing Polygonal Shapes (Arkin et al., TPAMI 1991)

- **WHY:** A true metric for shape similarity, invariant to translation, rotation and scale.
- **HOW:** L2 distance between *turning functions* (cumulative tangent angle vs normalised arc length),
  minimised over rotation and start point.
- **WHAT:** O(mn log mn) for polygons.
- **Method weaknesses:** not assessed (read scope: abstract_only).
- **Use:** our "demean" score is exactly a turning-function L2 with the rotation minimised in closed form and
  the start point searched by FFT. It is the partial-curve version, against a closed reference.

#### B3. On Curve Matching (Wolfson, TPAMI 1990)

- **WHY:** Find the longest common subcurve of two 2D curves.
- **HOW:** Shape-signature strings and substring matching, then verification.
- **WHAT:** O(n) candidate generation, with no reliance on special points.
- **Method weaknesses:** not assessed (read scope: abstract_only).
- **Use:** a precedent for signature-string indexing (e.g. a quantised curvature alphabet) if a fast
  candidate stage is needed. With 24 maps it is not needed.

#### B4. Shape Contexts (Belongie, Malik, Puzicha, TPAMI 2002)

- **WHY:** Point correspondence for shape matching.
- **HOW:** Log-polar histograms of relative point positions; matching as an assignment problem.
- **WHAT:** Strong results on silhouettes, digits and COIL-20.
- **Method weaknesses:** not assessed (read scope: abstract_only).
- **Use:** an alternative rotation-tolerant descriptor (relative-angle shape context of the VO polyline).
  Probably inferior to 1-D heading profiles for long, thin curves. [reader-inferred]

#### B5. Computing the Fréchet Distance Between Two Polygonal Curves (Alt & Godau, 1995)

- **WHY / HOW / WHAT:** Free-space diagram; O(pq log pq) algorithm. The abstract also mentions closed-curve and
  partial-matching variants.
- **Method weaknesses:** not assessed (read scope: abstract_only via index record).

#### B6. Exact Algorithms for Partial Curve Matching via the Fréchet Distance (Buchin, Buchin, Wang; SODA 2009)

- **WHY / HOW / WHAT:** Maximise the total length of subcurves matching within a Fréchet threshold. The
  reported complexity is O(mn(m+n) log mn) (secondary source).
- **Method weaknesses:** not assessed (read scope: abstract_only).
- **Use (both B5 and B6):** Fréchet is a *bottleneck* (max) distance. It is less noise-tolerant than L2
  heading residuals for drift-prone VO, and needs explicit similarity alignment first. Use it only as a
  verification score. [reader-inferred]

#### B7. Stream Monitoring under the Time Warping Distance (SPRING; Sakurai, Faloutsos, Yamamuro; ICDE 2007)

- **WHY:** Find subsequences of a stream similar to a query under DTW.
- **HOW:** Subsequence time-warping matrix with star-padding; constant space and time per tick.
- **WHAT:** Exact subsequence DTW in streaming time.
- **Method weaknesses:** not assessed (read scope: abstract_only).
- **Use:** subsequence DTW of κ(s) against each map handles *non-uniform* distance error (scale drift within a
  clip), which our global-scale search does not. Cost is O(N·n) per track, still trivial. [reader-inferred]

#### B8. Least-Squares Estimation of Transformation Parameters Between Two Point Patterns (Umeyama, TPAMI 1991)

- **WHY:** The closed-form similarity transform (s, R, t) minimising MSE, avoiding the reflections returned by
  earlier closed forms.
- **HOW:** SVD with determinant correction.
- **WHAT:** A strict solution.
- **Method weaknesses:** not assessed (read scope: abstract_only).
- **Use:** this is almost certainly what the path metric does (free rotation, scale, translation). Implement
  it to evaluate locally *exactly as Kaggle will*. Note that with similarity alignment, only the **shape** of
  the 6 points matters: global scale and heading errors are free.

### Theme C: racing-specific localisation

#### C1. Autonomous Vehicles on the Edge: A Survey on Autonomous Vehicle Racing (Betz et al., IEEE OJ-ITS 2022, arXiv 2202.07008)

- **WHY / HOW / WHAT:** Holistic survey of perception, planning, control and end-to-end learning for
  autonomous racecars, plus open challenges.
- **Method weaknesses:** not assessed (read scope: abstract_only).

#### C2. TUM Autonomous Motorsport: Software for the Indy Autonomous Challenge (Betz et al., JFR 2023, arXiv 2205.15979)

- **WHY / HOW / WHAT:** Full IAC stack (first place at Indianapolis). Identical Dallara AV-21 platform across
  teams.
- **Method weaknesses:** not assessed (read scope: abstract_only).

#### C3. Head-to-Head Autonomous Racing at the Limits of Handling in the A2RL Challenge (Hoffmann et al., arXiv 2602.08571, 2026)

- **WHY:** A2RL Yas Marina has GNSS gaps (bridges, hotel section).
- **HOW:** LiDAR and radar registration to an offline georeferenced point-cloud map, fused with RTK-GNSS, IMU,
  wheel speed and optical velocity in an EKF. Measurement covariances are adapted from registration
  uncertainty.
- **WHAT:** Map-based localisation accuracy comparable to RTK GNSS. Won the first 4-car autonomous final.
- **Method weaknesses** (empirical system paper; read: localisation sections)
  - checked: found: operational definitions | checked: none found: quantitative localisation error table in
    the sections read | not checked: other sections
  - The stack relies on LiDAR/radar plus a pre-built 3D map. It does not address camera-only localisation.
    [author-acknowledged, section: Introduction: "the field lacks dedicated developments for visual
    localization techniques"]
- **Applicability:** this is a gap statement. Camera-only localisation at more than 200 km/h is explicitly
  open. Also, **Abu Dhabi is one of our tracks** (Yas Marina), but A2RL data is external and banned.

#### C4. Robustness Evaluation of Localization Techniques for Autonomous Racing (SynPF; Lim, Ghignone, Baumann, Magno; DATE 2024, arXiv 2401.07658)

- **WHY:** Pose-graph SLAM degrades under wheel slip.
- **HOW:** MCL with a speed-dependent motion model that narrows lateral spread at high speed (TUM motion
  model) and "boxed" LiDAR beams.
- **WHAT:**
  - With slippery odometry, the lateral error rises from 6.86 to 11.43 cm (+67 %) for Cartographer, but only
    changes from 8.22 to 7.68 cm for SynPF.
  - SynPF runs in 1.25 ms without a GPU.
- **Method weaknesses** (empirical; read: full text, 2 pages)
  - checked: found: operational definitions | checked: none found: ground-truth pose, statistical tests |
    not checked: (none)
  - Accuracy uses proxies (lap time, deviation from race line, scan alignment). It misrepresents true
    localisation error if the controller compensates. [author-acknowledged, section: III: "serve as proxy
    measurements"]
  - 10 laps on one 1:10 track at ≤ 7.6 m/s. [author-stated, section: III] [reader-inferred limitation]
- **Applicability:** the transferable prior is a **speed-dependent motion model**. At high speed, heading
  change per metre is bounded by physics; Section 9 uses this as a VO/scale prior.

#### C5. ForzaETH Race Stack (Baumann et al., arXiv 2403.11784, 2024)

- **WHY / HOW / WHAT:** Open-source F1TENTH head-to-head stack with two interchangeable localisation options
  (SynPF or Cartographer). It works in a Frenet frame along the race line.
- **Method weaknesses:** not assessed (read scope: abstract_only).

#### C6. AMZ Driverless: The Full Autonomous Racing System (Kabzan et al., arXiv 1905.05150, JFR 2020)

- **WHY / HOW / WHAT:** Formula Student Driverless stack. Its state estimation fuses 5 sensors with outlier
  rejection; SLAM is built on cones. Three competition wins.
- **Method weaknesses:** not assessed (read scope: abstract_only).
- **Theme C take-away:** every racing stack localises with GNSS, LiDAR and/or wheel odometry against a map
  built *by the same vehicle*. None performs camera-only, map-only *global* localisation from a few seconds of
  onboard video. [reader-inferred from the sections and abstracts listed; 65 arXiv "autonomous racing
  localization" hits screened]

### Theme D: fusion, open set, calibration, metric-aware estimation

#### D1. Factor Graphs for Robot Perception (Dellaert & Kaess, FnT Robotics 2017)

- **WHY / HOW / WHAT:** Factor-graph formulation of SLAM and inference; sparse nonlinear least squares,
  incremental smoothing (iSAM), manifold optimisation.
- **Method weaknesses:** not assessed (read scope: abstract_only).
- **Use:** smoothing over the whole clip (not filtering) is the right inference, because all frames are
  available offline. Cross-clip factors (shared recordings) can be added later. [reader-inferred]

#### D2. SeqSLAM (Milford & Wyeth, ICRA 2012)

- **WHY:** Single-image place recognition fails under drastic appearance change (day/night, weather).
- **HOW:** Match *sequences* of heavily downsampled, contrast-normalised images. Search for linear paths in the
  difference matrix (velocity ratio).
- **WHAT:** 100 % precision at up to 60 % recall where feature matching failed (secondary report of the
  abstract).
- **Method weaknesses:** not assessed (read scope: abstract_only).
- **Use:** the appearance-side analogue of our geometric subsequence search. The constant-velocity
  "line in the cost matrix" assumption is exactly where VO speed can be injected.

#### D3. Toward Open Set Recognition (Scheirer et al., TPAMI 2013)

- **WHY / HOW / WHAT:** Formalises open-set risk; proposes the 1-vs-set machine.
- **Method weaknesses:** not assessed (read scope: abstract_only).

#### D4. An Empirical Study and Analysis of Generalized Zero-Shot Learning (Chao, Changpinyo, Gong, Sha; ECCV 2016, arXiv 1605.04253)

- **WHY:** When test data can come from seen *or* unseen classes, classifiers overwhelmingly predict seen
  classes.
- **HOW:** **Calibrated stacking:** ŷ = argmax_c f_c(x) − γ·1[c ∈ seen]. Sweeping γ traces a Seen-Unseen
  accuracy curve (AUSUC).
- **WHAT:** Outperforms novelty-detection gating across ZSL methods.
- **Method weaknesses** (empirical; read: sections: abstract, calibrated stacking, AUSUC)
  - checked: found: operational definitions | not checked: internal/external validity, statistics
    (sections not read)
  - γ is tuned with validation data containing unseen classes. It cannot be tuned directly when no unseen
    examples exist. We would simulate "unseen" by holding out seen tracks. [reader-inferred]
- **Use:** this is exactly our seen (20) / unseen (4) track problem. An appearance-trained scorer is biased
  toward the 20 seen tracks. A γ penalty (or a uniform appearance floor for unseen tracks) restores the
  balance. Tune γ by leave-k-tracks-out.

#### D5. On Calibration of Modern Neural Networks (Guo et al., ICML 2017, arXiv 1706.04599)

- **WHY / HOW / WHAT:** Modern deep nets are overconfident. Temperature scaling fixes most of it.
- **Method weaknesses:** not assessed (read scope: abstract_only).
- **Use:** both the appearance softmax *and* the geometric "likelihood" need a fitted temperature before
  multiplication. Otherwise one channel dominates.

#### D6. Adjusting the Outputs of a Classifier to New a Priori Probabilities (Saerens, Latinne, Decaestecker; Neural Computation 2002)

- **WHY / HOW / WHAT:** EM procedure that re-estimates class priors on unlabelled target data and corrects
  posteriors, without refitting.
- **Method weaknesses:** not assessed (read scope: abstract_only).
- **Use:** validation track frequencies differ from train (unbalanced: Las Vegas 2,255 vs Austria 245, plus
  unseen tracks). Run EM over the 10,440 validation clips to estimate p(track), then re-decode.

#### D7. Stochastic Filtering Using Periodic Cost Functions (Nitzan, Routtenberg, Tabrikian; JAIF 11(2) 2016)

- **WHY:** For circular states, MSE is meaningless. Which point estimate is optimal under periodic losses?
- **HOW:** Express 2π-periodic costs by Fourier series: squared periodic error (SPE), absolute periodic error
  (APE), cyclic error 2 − 2cos(·). Solve for the Bayes estimator by root-finding, on particles or Fourier
  coefficients.
- **WHAT:**
  - The posterior circular mean is optimal **only** for the cyclic (cosine) cost.
  - For SPE/APE it is optimal only when the posterior is unimodal and symmetric.
  - Otherwise the root-finding estimators lower MSPE/MAPE in DOA tracking.
- **Method weaknesses** (theoretical + simulation; read: full text sections 1-5)
  - checked: found: conceptual definitions, testability | checked: none found: real-data evaluation | not
    checked: (none)
  - Optimality holds in the limit K → ∞ of the Fourier truncation. [author-acknowledged, section: 3, remarks
    on PERF convergence]
  - Evaluation is a synthetic DOA model only. [author-stated, abstract] [reader-inferred limitation]
- **Use:** lap position is a circular state (period = lap length). On a grid posterior we can compute the
  exact Bayes decision for any periodic loss by brute force (O(N²), or O(N log N) by circular convolution).
  We don't need the Fourier approximation (Section 6).

---

## 4. Cross-paper synthesis (three-way-scan)

- **Common WHY:** odometry is locally accurate but globally unanchored. A map of the drivable geometry is
  enough to anchor it if the trajectory contains distinctive turns, and appearance (where available) breaks
  the remaining ties.
- **Divergent HOW:**

  | Axis | Options in the literature |
  |---|---|
  | Posterior representation | HMM/Viterbi [A1]; Gaussian mixtures per segment [A2]; particles [A3, A6, C4]; discrete 1-D grid [A4] |
  | Shape emission | Absolute distance [A1]; linear-Gaussian on odometry increments with map curvature [A2]; chamfer [A3]; descriptors [A8]; turning-function / Fréchet / DTW [B2-B7] |
  | Fusion | Additive cue in observation model [A2 suggestion, A4]; EKF with adaptive covariance [C3] |

- **Strongest WHAT:**
  - [A2] reaches 4 m after 52 s on 2,150 km of roads without appearance. [A4] reaches 1 m on an 8 km route
    with appearance plus a uniform floor.
  - Our test reaches 87 % track / 85 % start ≤ 50 m at moderate noise in 5-15 s on 24 loops, and ≥ 99.8 % on
    the confident half.
- **Unresolved global gap:**
  - No work addresses *short-clip, camera-only, global* localisation on a closed racing line at more than
    200 km/h. [C3] states this as an open problem for visual localisation.
  - None studies Bayes-optimal decoding of lap position for a competition-style circular metric.
  - None treats a mixed seen/unseen route set where appearance exists for only a subset.

---

## 5. Quantitative evidence table (from papers vs ours)

| Source | Setting | Map size | Data needed | Result |
|---|---|---|---|---|
| Newson & Krumm [A1] | GPS, 1-600 s sampling | city roads | 80 km drive | 0 % route error at 1 s; 0.11 % at 30 s |
| Brubaker et al. [A2] | stereo VO + OSM | 2,150 km roads | ≈52 s driving | 4 m mean; 2/11 sequences ambiguous; mono fails on 3/11 |
| Floros et al. [A3] | VO + OSM, MCL (500 particles) | local OSM tile | k m + θmin turning | beats VO; needs rough GPS prior |
| Badino et al. [A4] | appearance + velocity, 1-D Bayes grid | 8-8.8 km route | prior traversal | 1-2.7 m mean, ≈10 m max |
| Ninan & Rathinam [A8] | LiDAR road mask + OSM | 9-36 km² | ≈100-500 steps | 0.5-0.8 m; fails on straights |
| SynPF [C4] | LiDAR MCL, 1:10 car | 1 track | odometry slip | 7.7-8.2 cm lateral; 1.25 ms |
| **Ours** (moderate VO noise) | heading profile, FFT grid | 24 loops, ≈125 km | **5-15 s clip** | **87 % track, 85 % ≤ 50 m, median 6 m**; ≥ 99.8 % on top-50 % confident |
| **Ours** (unseen 4, map-synthesised) | same | same | same | **81 %** (vs 74 % on seen tracks, same protocol) |

---

## 6. Metric-aware decoding for the official formula (v2; replaces the v1 circular-loss section)

**Score of one clip.** For a prediction a = (k̂, ŝ, ℓ̂, P̂):

S(a) = 1[k̂ = k] · (0.10 + 0.25·max(0, 1 − |ŝ − s₀|/100) + 0.15·max(0, 1 − |ℓ̂ − ℓ|/60) + 0.50·max(0, 1 − e(P̂)/0.20))

- ŝ is the start in metres = L·fraction.
- ℓ is the span in metres.
- e = RMSE of the similarity-fitted path divided by max(true path length, 5 m).

**Posterior.** Let p(k, s₀, ℓ | x) be the posterior from the fused grid (Section 7). Because of the gate, the
expected score factorises:

E[S(a)] = P(k̂ | x) · V(k̂, ŝ, ℓ̂, P̂), with
V = 0.10 + 0.25·E[tri₁₀₀(ŝ − s₀) | k̂] + 0.15·E[tri₆₀(ℓ̂ − ℓ) | k̂] + 0.50·E[s_path(P̂) | k̂].

Given k̂, the three terms only share the posterior, so each is maximised separately.

1. **Start (not circular).** ŝ* = argmax_s Σ_{s₀} p(s₀ | k̂)·max(0, 1 − |s − s₀|/100).
   - This is the posterior (marginalised over ℓ) convolved with a 200 m-wide triangle, then argmaxed. It is
     one `np.convolve` per track.
   - Its form depends on the posterior's shape:
     - **unimodal and narrower than about 50 m:** ≈ the posterior median or mode;
     - **two modes less than 100 m apart:** a mass-weighted compromise between them;
     - **two modes more than 200 m apart:** the heavier mode, *never* the midpoint, which scores 0.
   - Neither the circular mean nor the circular median of v1 is right here. The error is linear in metres with
     no wrap, and clips never cross the start/finish line (0/15,240 in train). Restrict s₀ ∈ [0, L − ℓ].
2. **Span.** ℓ̂* = argmax_ℓ Σ p(ℓ | k̂)·max(0, 1 − |ℓ − ℓ'|/60). This is the same triangle construction
   with a 60 m half-width.
   - Span here is the *difference* end − start in fraction × L, which equals the travelled arc length because
     fraction is linear in distance (EDA finding 1).
   - VO scale is the dominant error source (Section 2.7: s_span ≈ 0.65 at 5 % scale noise). Proposal 3's
     speed-profile prior attacks the largest remaining loss.
3. **Path.** P̂* = argmax over candidates of E[max(0, 1 − e(P̂, P)/0.20) | k̂]. Candidates are the VO
   6-point path and map paths at the top within-track modes. Note:
   - e is normalised by path length, and the zero point is 20 %, so a 390 m clip tolerates up to about 78 m
     RMSE (or 39 m if "path length" means the 6-point polyline).
   - Both the VO path and the snapped path score about 0.95-0.99 at realistic noise (Section 2.7).
   - Snap when the within-track posterior is concentrated, otherwise keep VO. Path is nearly saturated, so
     this is a second-order choice.
   - The scored points sit at *time* quantiles. Place them using VO's relative distance-vs-time, which is
     scale-free.
4. **Track (the gate).** k̂* = argmax_k P(k | x)·V*(k), where V*(k) uses ŝ*, ℓ̂*, P̂* computed *within* track
   k.
   - This is not plain argmax P(k), because V ranges from 0.10 to 1.
   - Example: a track with P = 0.45 and a sharp within-track posterior (V = 0.95) beats one with P = 0.55 and a
     flat posterior (V = 0.60): 0.43 > 0.33.
   - In practice V*(k) differs across tracks mainly through start/span sharpness. With geometry alone this
     changed little (Section 2.7: D1 ≈ D0). It matters when appearance says "track A, position unsure" while
     geometry says "track B, position sharp".
   - P(k) must be the **marginal** over (s₀, ℓ) (sum-product), not the best-window score.
5. **Candidate set and priors.**
   - P(Saudi) = 0. Remove it from the grid.
   - Dutch, Miami and São Paulo have no appearance data, so they get the open-set treatment (Section 7.3).
   - Their prior share is unknown. Estimate it by EM on the 10,440 test clips [D6]. They appear *only* in
     test, so their share there is likely well above the 3/23 a uniform prior would give if the train
     distribution of seen tracks carries over.
6. **No abstention.** A wrong track scores 0, the same as "unknown". Always predict the arg-max track, with
   no reject option.
7. **Aggregation.** The final score is the mean over clips. The "track-weighed mean" wording is ambiguous. If
   it means per-track averaging, clips of rare tracks weigh more, and the test-only circuits' accuracy matters
   proportionally more. Still decode each clip by its own expected score.

**Organiser's baseline arithmetic.** The baseline reports 6.4 m start, 8.5 % path and 9 m span:
0.10 + 0.25·0.936 + 0.15·0.85 + 0.50·0.575 = 0.749 ≈ 0.75. This reproduces their 0.75 only with **100 % track
accuracy**. So their "zero-shot baseline" presumes the track is known, and its weak term is path (0.575). Our
VO path scores about 0.95 on that term.

---

## 7. How to fuse geometry with appearance (principled recipe)

Model, with z = (k, s₀, ℓ) and an implied per-frame position s(t) = s₀ + ℓ·u(t), where u(t) is VO's normalised
cumulative distance:

p(z | images, VO) ∝ p(k) · p(s₀ | k) · p(ℓ | k, s₀) · L_geo(VO | z)^{1/T_g} · L_app(images | z)^{1/T_a}

1. **Geometry likelihood.** Gaussian on the heading residual after closed-form rotation removal,
   exp(−n_eff·MSE/(2σ²)).
   - Use n_eff < n, because residuals are correlated.
   - Add nuisance parameters: a yaw-rate bias with a Gaussian prior (between our "demean" and "detrend"), and a
     scale with a prior from VO's own uncertainty.
   - Robustify with a Student-t or a uniform floor, after [A2]'s heavy-tail finding.
   - Fit T_g (or σ, n_eff) on train clips run through the *real* VO, by maximising held-out log-likelihood
     (temperature scaling [D5]).
2. **Appearance likelihood.** Retrieval/classifier scores per (k, s) cell, converted to a likelihood.
   - Use softmax with fitted T_a, divided by the training-occupancy prior p_train(k, s). This "scaled
     likelihood" avoids double-counting the train track imbalance (EDA finding 3).
   - Mix with a **uniform floor α** [A4], so a wrong confident retrieval cannot zero out the true cell.
3. **Unseen tracks (open set).**
   - For k ∈ {Dutch, Miami, São Paulo}, set L_app = constant c_unseen ("no appearance information").
   - Saudi is removed from the grid; it never appears (v2).
   - Tune c_unseen exactly like γ in calibrated stacking [D4], by **leave-tracks-out**: retrain or re-score
     appearance with 4 seen tracks hidden, simulate them as unseen, and pick c to maximise the seen/unseen
     balanced score.
   - An appearance-only novelty score (max similarity to any train frame) can also enter as a feature, but the
     generative constant is simpler and more calibrated. [reader-inferred]
4. **Prior p(k).** Uniform, or EM-estimated on the 10,440 validation clips [D6]. Validation clips are cut from
   the same recordings (EDA finding 4), so track frequencies are probably train-like for seen tracks, but
   unknown for unseen ones.
5. **Inference.** An exact grid (24 × ~5,000 × 21) per clip in NumPy/PyTorch is about 2.5 M cells, which
   costs milliseconds on GPU or about 10 ms on CPU per clip with FFT. Smoothing, not filtering: all frames
   are available. For more than one VO segment per clip (e.g. VO breaks), add a 1-D HMM over sub-segments
   [A1].
6. **Cross-clip transduction (optional, with stream E).** Overlapping validation clips from the same
   recording must share k and have consistent s₀ offsets. Add pairwise factors in a factor graph [D1] once
   near-duplicate frames identify such pairs.

Conditional-independence caveat: L_geo and L_app both come from the same frames. Failure modes correlate
(night, rain, blur → bad VO *and* bad retrieval), so the product overcounts evidence on hard clips. The fitted
temperatures partly absorb this. [reader-inferred]

---

## 8. Gaps (specific to our setting)

1. **Short-horizon global localisation.** Prior map-only localisation needs about 50 s or more [A2], or a GPS
   prior [A3]. No published evaluation exists for 5-15 s clips. Our test is the first evidence in this regime
   (synthetic noise).
2. **Camera-only racing localisation.** The racing literature uses LiDAR, radar, GNSS or wheel odometry, and
   states visual localisation above 200 km/h as open [C3].
3. **Mixed seen/unseen route sets.** Open-set and GZSL work [D3, D4] concerns categories, not *places*. No
   localisation paper calibrates an appearance channel that exists for only 20 of 24 maps.
4. **Metric-aware decoding of circular position.** The estimation theory exists [D7], but no localisation
   benchmark uses Bayes-optimal decoding for the scoring rule. Most report the posterior mean or particle
   average [A3].
5. **Measured VO error for onboard F1 video.** Every geometric conclusion here depends on the VO noise level.
   No published characterisation exists for halo-occluded, 50 fps, more than 80 m/s onboard footage
   (stream B).
6. **Straight-line ambiguity.** Geometry cannot resolve straights by construction ([A2], [A8], ours). Only
   appearance, speed profile (braking points), or context (next corner entering the frame) can.

---

## 9. Cross-domain transfers

| From | Idea | Use here |
|---|---|---|
| Speech recognition (hybrid HMM/ANN) | Divide network posteriors by class priors to get "scaled likelihoods" for HMM decoding | Appearance softmax / p_train(k, s) before multiplying with L_geo (Section 7.2) [reader-inferred; not cited] |
| Machine translation / ASR | Minimum-Bayes-risk decoding over an N-best list | Choose the 6-point path minimising expected Procrustes loss (Section 6.4) [reader-inferred; not cited] |
| GZSL [D4] | Calibrated stacking γ | Unseen-track appearance constant, tuned by leave-tracks-out |
| Directional statistics [D7] | Periodic-risk Bayes estimators | Circular median/mode decoding of s₀ |
| Racing MCL [C4] | Speed-dependent motion model (lateral spread shrinks with speed) | Prior on curvature-vs-speed: κ ≤ a_lat/v². It regularises VO heading and gives a physics speed prior for unseen tracks |
| Time-series mining [B7] | Subsequence DTW | Handles within-clip VO scale drift; replaces the global scale grid |
| Label-shift [D6] | EM prior re-estimation | Validation track frequencies |

---

## 10. Concrete proposals

### Proposal 1: Exact grid matcher "GeoLoc" as a standalone zero-shot track/position/span estimator

**Idea.** The FFT heading-profile matcher from `c1_feasibility.py`, upgraded with three changes:
1. A nuisance yaw-bias prior instead of the demean/detrend switch.
2. A Student-t / uniform-floor robust likelihood.
3. Subsequence DTW or a piecewise-scale search.

It outputs a full calibrated posterior grid over (k, s₀, ℓ) for every clip, with VO from stream B as input.

**Feasibility.**
- Already runs: 18 s for 7,360 clip-evaluations on 8 CPU cores, so the 10,440 validation clips take about
  1 min per noise setting.
- No GPU and no training.
- Calibration needs train clips run through the same VO.

**Expected gain.**
- At "moderate" VO quality: about 87 % track accuracy on seen tracks *without any appearance*, and the only
  source of signal on 4 unseen tracks (≈ 74-81 %).
- With a margin gate it is 99.8 %+ on half the clips. It provides hard, near-certain labels that could also
  pseudo-label validation clips for stream A.

**Failure modes.**
- VO heavier-tailed than assumed. Mitigation: robust likelihood, and drop frames with low VO inlier counts.
- Straights. Inherent; hand off to appearance.
- Pit-lane or off-line driving. Rare in onboard race footage.
- Heading convention or sign flip: map +y left; telemetry heading + left. Verified consistent by EDA (no
  reflection). Our matcher should still test the mirrored hypothesis as a sanity check.

**Landing plan.**
1. Day 1: port `c1` to a module with exact grid output; implement the Umeyama scorer and position metrics.
2. Days 2-3: plug in stream B's VO for about 1,000 train clips (grouped by recording). Fit σ, n_eff, bias
   prior and T_g.
3. Day 4: report accuracy vs margin and per-track.

**Fallback.** If VO heading is too noisy, use telemetry-trained regression of yaw-rate from frames (a small
CNN on optical flow) as the "VO". Its heading profile only needs to be good to about 3°/100 m.

### Proposal 2: Calibrated product-of-experts fusion with an open-set appearance floor (topometric posterior)

**Idea.** Section 7 implemented end-to-end:

posterior = prior × L_geo^{1/T_g} × (α + L_app / p_train)^{1/T_a}, with L_app = c_unseen on the 3 test-only
tracks.

T_g, T_a, α and c_unseen are fitted on grouped-CV folds. The **leave-4-tracks-out** fold simulates unseen
tracks: appearance scores for 4 held-out seen tracks are replaced by the constant. The decoder is metric-aware
(circular median/mode, MBR path).

**Feasibility.**
- Four scalars to fit by grid search on CPU, with no retraining for the fusion itself.
- Appearance retrieval (stream A) must output per-cell scores. Top-K neighbours with their (k, s) labels,
  kernel-smoothed onto the grid, are enough.

**Expected gain.** Each channel covers the other's blind spot:
- Geometry fixes appearance aliasing: same-looking straights at different tracks, night tracks.
- Appearance fixes geometric ambiguity: straights.
- The leave-tracks-out protocol gives an honest estimate of unseen-track accuracy before submission.

**Failure modes.**
- Correlated errors overcount evidence. Mitigation: temperatures fitted jointly, not separately.
- Validation unseen-track share differs from the CV simulation. Mitigation: EM prior re-estimation [D6].
- Train/val near-duplicates make appearance overconfident in CV. Mitigation: group CV by recording.

**Landing plan.**
1. Week 1: geometry-only (Proposal 1) and appearance-only (stream A) grids saved per clip.
2. Week 2: fit the fusion scalars; ablation (geo, app, fused) × (seen, held-out-unseen).
3. Week 3: metric-specific decoder once the Kaggle formula is public.

**Fallback.** A rule-based switch: if geometric margin > m* use geometry; else if appearance confidence > p*
use appearance; else fuse with default temperatures. A third of our clips are already confident on geometry.

### Proposal 3: Physics and speed-profile priors for span and for VO scale (track-conditional "where you are tells how fast you go")

**Idea.**
- Given (k, s₀), training telemetry gives v_k(s) (median 8 % std across clips). Predict the span as
  ∫₀^T v_k(s(t)) dt and fuse it with VO distance.
- For unseen tracks, use v(s) = min(v_max, √(a_lat,eff · R(s))), with R(s) from map curvature. Fit a_lat,eff
  and the braking/acceleration envelope on the 20 seen tracks. This is a minimum-lap-time "g-g" approximation.
- Use the same prior to regularise VO scale inside the geometric matcher (replacing the flat 0.8-1.2 scale
  grid with a prior).

**Feasibility.** Pure CPU and data that we have; about 1-2 days. It can be tested immediately on telemetry:
predict the clip distance from (k, fraction_start, duration) alone and measure the error, grouped by
recording.

**Expected gain.**
- Span error is currently bounded by VO scale error (3-4 % median at moderate noise). An independent 8 %
  estimate combined by precision weighting reduces it modestly (≈ 10-20 %).
- More importantly, it protects against VO scale failures, the severe-noise rows.
- It also helps disambiguate tracks: the matched speed profile must be physically plausible.

**Failure modes.**
- Safety-car or in/out laps. Speed priors are badly wrong there. Mitigation: a mixture prior with a "slow
  lap" component.
- Wet races.
- Unseen-track physics prior is crude on street circuits (Saudi, Miami). Mitigation: fit on similar seen
  street tracks (Baku, Singapore, Las Vegas).

**Fallback.** Use VO distance alone. It is the only signal on unseen tracks anyway.

---

## 11. Reader-inferred claims (not shown by the cited papers; our inferences or our own measurements)

1. The 1-D grid is exact and cheaper than MCL or GMMs for 24 closed loops. (Ours; the grid computed in
   18 s/7,360 evals.)
2. Turning-function L2 with closed-form rotation removal and an FFT start search is the right emission for
   rotation-free VO. (Ours; supported by the feasibility test, not by a paper on this exact setting.)
3. Max-product vs sum-product track decoding: sum-product (marginal) is Bayes-optimal for exact-match track
   accuracy. (Standard decision theory.)
4. The MBR path selection and the margin gate generalisation. (Our proposal; the margin-gate numbers are
   measured.)
5. Geometry and appearance likelihoods are not conditionally independent; temperatures absorb part of the
   over-counting. (Inference.)
6. Fréchet (bottleneck) distances are less suitable than L2 heading residuals for drift-prone VO. (Inference
   from the definition.)
7. The speed-profile span prior gives a 10-20 % span-error reduction. (Rough estimate from precision weighting
   of 8 % vs 3-4 % errors; not measured.)
8. Validation track frequencies for seen tracks are train-like. (From EDA finding 4; unverified until video
   frames are compared.)
9. Racing-stack generalisation: "no racing stack performs camera-only global localisation from seconds of
   onboard video". Based on the sections and abstracts read and 65 screened arXiv hits, not an exhaustive
   review.
10. All feasibility numbers use a *synthetic* VO noise model. Real accuracy depends on stream B's measured VO
    error.
11. (v2) The official "true path length" denominator is assumed to be the 6-point polyline. If it is the whole
    clip, scores rise by about 0.01.
12. (v2) "Clips never cross the start/finish line" is inferred from train (0/15,240). It is assumed to hold for
    test.
13. (v2) The test-only circuits' test share is unknown. The EM prior estimate [D6] is a proposal, not
    measured.

## 12. Reproduce

```bash
cd /Users/somaditya/cv-kaggle/f1/output/research/C_scripts
../../../.venv/bin/python -I c0_extract.py        # 600-clip stratified telemetry subset (seconds)
../../../.venv/bin/python -I c1_feasibility.py clean mild moderate severe   # ~18 s, 8 procs
../../../.venv/bin/python -I c2_summarise.py      # tables -> results/summary.md
../../../.venv/bin/python -I c3_heading_check.py  # telemetry-vs-map heading residual
../../../.venv/bin/python -I c4_official_metric.py clean mild moderate severe  # v2 official metric, ~1 min
```
