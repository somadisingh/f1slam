# Stream E: dataset structure, validation design, metric-aware decoding, comparable competitions

Date: 2026-11-30. Written against the OFFICIAL METRIC section of `CONTEXT.md`.
Scripts, logs and outputs live in `E_scripts/`. The search log is in `E_search_log.json`. References are in
`E_references.bib` (57 entries; every one was verified by opening its arXiv abs/bibtex page, its Crossref DOI record,
or, for gray literature, the page itself).

Provenance labels used below:
- **[data]**: computed by us from the training metadata (script named).
- **[author, locator]**: stated by the source's authors.
- **[reader-inferred]**: our inference. Every such claim is also listed in Section 11.
- Read scope for each source: `abstract_only`, `page` (a project, competition or README page) or `full`. We did not
  assess method weaknesses for abstract-only reads.

---------------------------------------------------------------------------------------------------

## 0. Top findings (TL;DR)

1. **The training clips form 11,116 overlap groups, not a few long recordings** [data, `group_recordings.py`].
   - We linked two clips when they share at least 25 identical 50 Hz telemetry samples (same track, fraction to 1e-6
     and speed to 0.01) at a consistent time lag. This gives 4,277 strong links.
   - 7,934 groups are singletons. 2,531 have 2 clips, 458 have 3, and the largest has 7.
   - The median group covers 8.7% of a lap and the maximum covers 19.9%.
   - No clip and no group crosses the start/finish line.
   - 47.9% of training clips overlap at least one other training clip.
   - Pairs either share the exact same end (2,437 pairs, where the shorter clip is a suffix of the longer) or overlap
     partially, typically by about 50% (1,933 pairs).
   - The "1.76 M overlapping pairs" in CONTEXT finding 4 overlap in fraction only. Most of them are different laps at the
     same place, not shared footage.
2. **Recording groups are approximately (session, driver, lap)**, given the official facts (qualifying laps only; 29
   sessions, 21 drivers).
   - Telemetry can link clips only when they overlap in time. Clips from the same lap that do not overlap cannot be
     joined from metadata. Linking them needs the videos (e.g., car livery and helmet cues, or frame continuity).
3. **If the test set is a random clip-level split of the same footage, about 47% of test clips on seen tracks would
   share exact frames with a training clip** [reader-inferred, from a random-window model; per track 0.6% (Hungary) to
   82% (Las Vegas)]. Those clips could be solved almost exactly by frame-hash matching plus telemetry transfer.
   - This is testable as soon as the videos are on disk. It is the single highest-value check for stream E.
4. **Probe of the official metric on 2,000 training clips** [data, `metric_probe.py`]:
   - A naive straight line with 6 equally spaced points already scores **s_path = 0.59**.
   - The map arc at the true position with constant speed scores 0.78. With the true speed profile it scores 0.98.
   - The map arc shifted by 100 m scores 0.61, which is no better than the straight line. Map-based path decoding only
     pays off if the start is localised to within about 50 m (0.72). Otherwise a VO-only path shape is the safer hedge.
   - Span: a relative error of 5% in distance gives s_span 0.65, and 10% gives 0.33. Span needs speed accurate to a few
     percent.
5. **Bayes-optimal decoding is conditional on the chosen track.**
   - A wrong track zeroes the whole clip, so the track should be chosen as `argmax_k P(k) * V_k`, where V_k is the best
     achievable expected sub-score given track k. It should not simply be `argmax P(k)`.
   - The start, span and path should each be optimised under p(· | track = k_chosen).
   - For the start, the optimum is the maximiser of the posterior smoothed with a triangular kernel of ±100 m half-width.
     It is not the mean, the median or a circular statistic: e_start is linear in fraction, with no wrap.
   - With two modes 150 m or more apart, the posterior mean scores 0.30 or less, while the kernel mode scores 0.50
     (Section 4).
6. **Open set**:
   - 3 test-only circuits: Dutch, Miami and São Paulo. Saudi must never be predicted.
   - The literature says to use a good closed-set classifier with maximum-logit or MSP scores, calibrate seen against
     unseen with a GZSL-style offset, and assign rejected clips with the auxiliary geometry modality (VO matched to the 3
     candidate maps).
   - We cannot yet estimate the unseen share of the test set. It plausibly lies between about 5% and 30% of test clips
     [reader-inferred].
7. **Lessons from comparable competitions** (verified):
   - Retrieval with an angular-margin embedding plus re-ranking won Google Landmarks in 2019, 2020 and 2021.
   - Whole-trajectory factor-graph smoothing plus outlier rejection won GSDC 2022.
   - A temporal alignment model on frame-similarity matrices won the Meta VSC 2023 matching track.
   - Matcher ensembles plus test-time augmentation (TTA) were standard in IMC 2022.
   - The comma.ai speed challenge evaluated on a *different video*. A random frame split of a single video overstates
     generalisation, which is exactly the leakage pattern we must avoid.

---------------------------------------------------------------------------------------------------

## 1. Search log summary (details in `E_search_log.json`)

- **arXiv export API (`paper_search.py`, as the protocol requires):** every request returned **HTTP 429** on 2026-11-30,
  most likely because parallel streams share the IP. We stopped after the backoff retries failed and did not bypass the
  limit.
- **arXiv public advanced-search page:** we used our own script, `E_scripts/arxiv_web_search.py`, with abstract-field
  AND terms, a 4 s pause between calls, and 36 queries. Hit counts are logged per query (from 0 to 4,072). The result
  lists come back ordered by date, not relevance, so recall depends on specific terms. Seminal papers were added by
  targeted lookups.
- **WebSearch:** 16 queries, for competition write-ups and non-arXiv seminal papers.
- **Verification:**
  - 44 arXiv IDs: `arxiv.org/bibtex/<id>` plus the abs page (title, comments and abstract saved in
    `E_scripts/bib/*.abs.txt`).
  - 6 DOIs via Crossref.
  - 7 gray-literature pages opened.
- **Dropped as unverifiable or inconsistent:**
  - Kaggle discussion write-ups (pages rendered with JavaScript could not be opened).
  - GSDC 2021 winner attribution (sources conflict).
  - arXiv 2305.12361 winner claim.
  - Stanford CS231N F1 report, FormulaTracker and a personal F1 yaw-rate project (non-archival).
- **Read scope:** abstract plus arXiv comments for arXiv papers, and the page itself for gray literature. No full PDFs
  were read: PDF text extraction was unavailable, since poppler and pypdf are not installed.

---------------------------------------------------------------------------------------------------

## 2. Grouping analysis [data]

Scripts: `E_scripts/group_recordings.py` (groups) and `E_scripts/overlap_stats.py` (overlap types and random-split
model). Outputs:
- `train_groups.csv` (clip_id, group_id, track, fraction_start, fraction_end, duration_s)
- `group_summary.csv`
- `overlap_model_per_track.csv`
- `*.log`

Each script runs in about 5 s on CPU.

### 2.1 Method
- **Key:** (track, round(fraction × 1e6), round(speed × 100)). Out of 6,699,338 samples, 1,129,199 distinct keys occur
  in two or more clips. A key is shared by at most 8 clips; 98.7% of shared keys are in exactly 2.
- **Candidate pairs:** 13,617 pairs share at least one key.
  - 9,340 share fewer than 25 samples, almost always just 1. These are coincidental collisions between different laps
    and were dropped.
  - 4,277 pairs share at least 25 samples with a consistent lag (at least 90% of shared samples at one offset), and
    these are linked.
  - Only 73 pairs had inconsistent lags.
- **Groups:** connected components (union-find) of the linked pairs. The sanity check that no group spans two tracks
  passes.

### 2.2 Results
| quantity | value |
|---|---|
| groups | **11,116** (of 15,240 clips) |
| group size distribution | 1: 7,934, 2: 2,531, 3: 458, 4: 114, 5: 61, 6: 17, 7: 1 |
| clips with at least one overlapping partner | 47.9% |
| lap coverage per group (median / 90% / max) | 8.7% / 14.0% / 19.9% of a lap |
| groups or clips crossing the start/finish line | 0 / 0 (min start 1.3e-5, max end 0.99997) |
| overlap types among linked pairs | same `fraction_end` (suffix clips): 2,437; partial overlap: 1,933 (typically ≈50% of the shorter clip); nested (other): 30 |
| clips whose end is immediately followed by another clip's start | 2.1% (clips do not tile laps contiguously) |
| largest group / top-10 groups share of all clips | < 0.1% / 0.4% |

Per track (groups / clips / median clips per group / sum of group coverage in lap-equivalents):

| track | groups | clips | med | Σcover (laps) | P(test clip overlaps a train clip), random-split model |
|---|---|---|---|---|---|
| abu_dhabi | 344 | 461 | 1 | 34.2 | 0.40 |
| australian | 445 | 550 | 1 | 46.1 | 0.32 |
| austrian | 241 | 245 | 1 | 25.3 | 0.03 |
| azerbaijan | 404 | 695 | 2 | 35.7 | 0.65 |
| bahrain | 293 | 363 | 1 | 29.3 | 0.32 |
| belgian | 647 | 896 | 1 | 52.3 | 0.53 |
| british | 413 | 543 | 1 | 37.3 | 0.40 |
| canadian | 665 | 910 | 1 | 70.2 | 0.46 |
| chinese | 1,060 | 1,317 | 1 | 78.1 | 0.37 |
| emilia-romagna | 283 | 306 | 1 | 23.5 | 0.14 |
| hungarian | 335 | 335 | 1 | 30.2 | 0.01 (zero overlaps) |
| italian | 289 | 391 | 1 | 34.5 | 0.44 |
| japanese | 418 | 525 | 1 | 37.4 | 0.34 |
| las_vegas | 1,109 | 2,255 | 2 | 103.8 | 0.82 |
| mexico_city | 261 | 298 | 1 | 22.2 | 0.22 |
| monaco | 821 | 1,042 | 1 | 70.0 | 0.43 |
| qatar | 1,509 | 2,103 | 1 | 158.4 | 0.54 |
| singapore | 434 | 557 | 1 | 34.9 | 0.38 |
| spanish | 336 | 403 | 1 | 35.5 | 0.28 |
| united_states | 809 | 1,045 | 1 | 69.9 | 0.38 |

**Random-split model** [reader-inferred]:
- Assume windows are placed at random within T_k seconds of footage per track. Then the number of overlapping pairs is
  E ≈ N²·d / T. Inverting gives T_k, and the probability that a test clip overlaps at least one training clip is
  1 − exp(−2·N·d / T).
- Weighted over clips, the result is **0.47**. This agrees with the 0.48 within-train overlap rate.
- Implied footage per track is about 90 to 480 lap-equivalents for most tracks. That is the right order of magnitude
  for 1–2 qualifying sessions of about 20 drivers × several flying laps.
- Hungary (0 overlaps) and Austria (4 overlaps) do not fit the model. These tracks seem to have been cut differently, for
  example as non-overlapping windows or with deduplication. The clip-generation process is therefore *not* uniform
  across tracks.

### 2.3 What the groups mean for CV, given "qualifying laps only, 29 sessions, 21 drivers"
- A true recording unit is (session, driver, lap). Our groups are sub-units of a lap: chains of clips that share footage.
  The telemetry cannot link non-overlapping clips of the same lap, since contiguity is only 2.1%. Nor can it link laps
  of the same driver or session.
- **Leakage by exact frame reuse** (clips sharing footage) is fully removed by grouping on `group_id`.
- **Remaining correlation:** different laps by the same driver in the same session at the same place look very similar
  (same car, same light). This is *not* leakage relative to the test set, provided the test set was drawn from the same
  sessions. All 20 seen tracks are in both train and test, and all clips come from the same 29 sessions. So
  "same-session, different-lap" similarity is a real and legitimate signal at test time.
- **Recommended primary CV:** `StratifiedGroupKFold(n_splits=5, groups=group_id, y=track)`, with the training-fold
  fraction set to 59% to mimic the 15,240 / 25,680 ratio if folds are rotated.
  - Report every metric in **two strata**: clips whose overlap partner is in the training folds versus clips without
    one.
  - Once the test-set overlap rate is measured (Section 5, P2), re-weight the strata to predict the leaderboard.
- **Secondary CV for the open-set branch:** leave-3-tracks-out folds. Hold out 3 seen tracks entirely and run the
  geometry-only (VO to map) pipeline as if they were Dutch, Miami and São Paulo. Choose held-out tracks that resemble
  the unseen ones: a street-like permanent circuit for Miami, and an anticlockwise, undulating track for São Paulo,
  e.g., Austin, Baku, Abu Dhabi.
- **Tertiary check, for coverage holes (CONTEXT finding 5):** hold out contiguous 5% lap bins per track ("spatial block
  CV" in the sense of Roberts et al. 2017). This tests how retrieval degrades where training coverage is missing.
  Following Roberts et al., do not use it as the primary estimate, because it over-penalises interpolation.
- **Adversarial validation** (Pan et al. 2020; Rabanser et al. 2019), once the videos exist: train a domain classifier
  on train-versus-test clip embeddings within each predicted track.
  - An AUC near 0.5 supports a random split.
  - High-AUC test clips cluster where the test set differs from the training data: the unseen circuits, coverage holes,
    or other sessions.

---------------------------------------------------------------------------------------------------

## 3. Transductive and joint inference over the test set (literature to our setting)

| idea | evidence | when it helps or hurts | our setting |
|---|---|---|---|
| Exact or near-duplicate frame matching (perceptual hash, SSCD descriptors) | Barz & Denzler: 3.3% and 10% of CIFAR test images had training duplicates, and removing them cost 9–14% relative accuracy [author, abstract]. SSCD: copy-detection descriptor, +48% absolute over SimCLR on DISC21 [author, abstract]. | Helps massively if the test set shares footage with the training set. Useless if the split is by lap or session. | Same camera, same encoder, possibly the same source frames. A tiny grayscale thumbnail hash (e.g., 32×18 at 5 fps) is enough for *exact* reuse; SSCD is only needed for different laps. |
| Temporal alignment of overlapping videos | VSC 2023 matching-track winner (SAM) and VSAL/TransVCL align segments on frame-similarity matrices [author, abstract]. TCC learns frame embeddings for alignment by nearest neighbour [author, abstract]. | Needs overlapping content. | Once a test↔train frame match is found, the lag gives telemetry transfer for the overlap. Test↔test chains give joint constraints: same track, and fraction offsets equal to the VO distance. |
| Diffusion, query expansion and k-reciprocal re-ranking over the test gallery | Iscen et al. 2017 diffusion; Radenović α-QE/GeM; Zhong et al. k-reciprocal re-ranking; landmark winners 2019–2021 all re-rank [author, abstracts]. | Helps when the test set is dense in near neighbours. Hurts when hubs or confusable places dominate. | Test clips from the same session at the same place reinforce each other. Use it for track assignment (graph label propagation). |
| Label propagation and pseudo-labelling | Iscen et al. 2019 label propagation; Noisy Student; Arazo et al.: naive pseudo-labelling suffers confirmation bias, mitigated by mixup and a minimum number of labelled samples per batch [author, abstracts]. | Helps with an appearance shift (unseen circuits); hurts if pseudo-labels are systematically wrong. | Pseudo-label test clips of Dutch, Miami and São Paulo *only* where VO-to-map geometry is confident, then fine-tune the appearance model. Keep labelled clips in every batch. |
| Test-time adaptation | Tent: entropy minimisation of norm-layer affine parameters on test batches [author, abstract]. | Helps under covariate shift (night versus day). Can collapse when batches are class-imbalanced. | Low priority; our shift is semantic (new places), not corruption. |
| Sequence or topometric filtering along a known route | SeqSLAM family (DeepSeqSLAM), sequence-filtering analysis (Tomită et al.), topometric localisation with an "off-map" state (Xu et al.) [author, abstracts]. | Helps with a 1-D route and repeated traversals, which is exactly a lap. | Score all frames in a clip jointly along the lap. The "off-map" state is the open-set rejection analogue. |

---------------------------------------------------------------------------------------------------

## 4. Metric-aware decoding under the OFFICIAL metric

The official metric is

`clip = 1[track correct] × (0.10 + 0.25·s_start + 0.15·s_span + 0.50·s_path)`

where:
- `s_start = max(0, 1 − L|Δf_start| / 100 m)`
- `s_span = max(0, 1 − L|Δspan| / 60 m)`
- `s_path = max(0, 1 − e_path / 0.20)`, where e_path is the similarity-aligned RMSE divided by max(true length, 5 m).

### 4.1 Decision rule (derivation, [reader-inferred] but elementary Bayes decision theory; Gneiting 2011 "the optimal point forecast is the Bayes rule" for a known scoring function)
1. **Track.** Expected clip score if we answer track k and then decode optimally:
   `U(k) = P(k | x) · V_k`, where `V_k = max_{a} E[0.10 + 0.25 s_start + 0.15 s_span + 0.50 s_path | x, track = k]`.
   - Choose `k* = argmax_k U(k)` and never choose Saudi (set its prior to 0).
   - V_k is low when localisation within track k is uncertain, for example on an unseen circuit where VO-to-map matching
     is ambiguous. In that case a slightly less probable seen track can be the better answer.
   - Example: P = 0.55 / 0.45 with V = 0.95 / 0.60 gives 0.52 versus 0.27.
   - **If the leaderboard metric is "track-weighed"** (a per-track mean of clip scores; the wording is unclear), each clip
     is weighted by 1/n_k(test) of its *true* track. The rule then becomes `argmax_k P(k|x)·V_k / n̂_k`, which favours
     rare tracks, including the 3 unseen ones. Check this with organisers before relying on it.
2. **Everything else is decoded conditional on k\***. A wrong track gives 0 whatever we answer, so mass on other tracks is
   irrelevant to every other decision. This "gate conditioning" is the main departure from naive averaging over tracks.
3. **Start.** `f̂ = argmax_c ∫ p(f | x, k*) · max(0, 1 − L|c − f| / 100) df`, the mode of the posterior smoothed with a
   triangular kernel.
   - This is not the mean or the median, and not circular. e_start is the absolute difference in fraction, with no
     wrap-around.
   - Training clips never cross the start/finish line, so the posterior should be supported on [0, 1 − span/L].
   - The probe in `metric_probe.py` uses a bimodal posterior with weights 0.6 / 0.4 and σ = 20 m. With modes 150 m apart:
     the posterior mean scores 0.30, and the main mode (the optimum) scores 0.50. With modes 250 m apart: 0.05 versus 0.50.
     With modes 80 m apart, the optimum lies between the modes (0.62).
4. **Span.** The same rule with a ±60 m kernel on the posterior over distance travelled (VO speed integral). Required
   accuracy:

   | relative span error | mean s_span [data] |
   |---|---|
   | 2% | 0.86 |
   | 5% | 0.65 |
   | 10% | 0.33 |
   | 15% | 0.14 |

5. **Path.** Use minimum-Bayes-risk (MBR) selection (Bertsch et al. 2023 give the general recipe).
   - Draw candidates: map arcs at posterior samples of (start, speed profile) given k*, plus the VO-derived shape.
   - Compute the pairwise score matrix `S_ij = s_path(pred = i, true = j)` and output `argmax_i Σ_j w_j S_ij`.
   - The 6 points are evaluated after a similarity fit (Umeyama 1991; Sim(3) alignment as in Zhang & Scaramuzza 2018).
     So only the *relative* spacing (the speed profile) and the curvature matter.

   Probe results [data, 2,000 clips, `metric_probe.py`]:

   | path decoder | mean s_path |
   |---|---|
   | straight, equal spacing | 0.594 |
   | map arc at true start, constant speed | 0.780 |
   | map arc at true fractions | 0.983 |
   | map arc, +50 m error | 0.722 |
   | map arc, +100 m error | 0.614 |

   - On the most curved quartile of clips the straight line falls to 0.35, while constant-speed map arcs keep 0.72.
   - Implications:
     - The speed profile is worth about 0.2 of s_path.
     - The map shape beats a straight line only if start error is under about 100 m.
     - A good VO trajectory (curvature plus relative speed) is a *track-independent hedge* for the path term, worth up to
       50% of the clip.
6. **Calibration** is required for rules 1 and 5.
   - Fit temperature scaling (Guo et al. 2017) on grouped out-of-fold predictions.
   - Add a seen-versus-unseen calibration offset (Chao et al. 2016, "calibrated stacking") for the 3 unseen circuits. A
     classifier trained only on the 20 seen tracks systematically under-scores the unseen ones.

### 4.2 Leaderboard noise [reader-inferred]
- The public leaderboard uses about 5,220 clips. A per-clip score SD of about 0.3–0.4, driven by the track gate, gives a
  standard error of the public mean of about 0.005, and a public-minus-private SD of about 0.007.
- Clips are correlated within sessions and laps, so the true noise is larger.
- Treat leaderboard differences under about 0.01 as noise, and select models on grouped CV.

---------------------------------------------------------------------------------------------------

## 5. Open-set: 3 test-only circuits (Dutch, Miami, São Paulo); Saudi never appears

- **Evidence:**
  - Vaze et al. (ICLR 2022): open-set "none-of-above" ability correlates strongly with closed-set accuracy. A
    maximum-logit baseline built on a strong closed-set classifier matches the state of the art [author, abstract].
  - OpenMax: rejection based on penultimate-layer activations [author, abstract].
  - Hendrycks & Gimpel: maximum softmax probability (MSP) baseline [author, abstract].
  - Chao et al.: in generalised zero-shot learning, a naive classifier is biased toward seen classes, and a single
    calibration offset fixes much of this [author, abstract].
  - Xu et al. (topometric localisation): an explicit "off-map" state in the filter [author, abstract].
- **Auxiliary modality:** the circuit geometry (map) plays the role of the class embedding. Brubaker et al. (CVPR 2013)
  localised a car using *only* visual odometry and a road map: about 3 m after a few seconds, over 2,150 km of road
  [author, project page]. OrienterNet localises against 2D map data [author, abstract], but it needs a semantic map
  (OSM, which is external, so it is not applicable).
- **Proposed decision flow** [reader-inferred]:
  1. Run the closed-set appearance model over the 20 seen tracks and compute a rejection score (max logit, or retrieval
     similarity to the nearest training frame).
  2. Run VO-to-map matching against all 23 maps, with Saudi excluded.
  3. Fuse the two in U(k) from Section 4.1. The prior for the 3 unseen tracks is the estimated unseen share of test
     clips.
  4. Refine with transductive clustering of the rejected test clips. They should form 3 appearance clusters, and each
     cluster can be matched to a map jointly. This uses many clips per cluster, which makes geometry matching much more
     reliable than single-clip matching.
- **Unseen share:** unknown. If test clips were spread evenly over the 23 circuits, the 3 unseen ones would be about
  13% (~1,360 clips). The plausible range is about 5–30% [reader-inferred]. Measure it from the test videos (rejection
  clusters) before tuning priors.

---------------------------------------------------------------------------------------------------

## 6. Comparable competitions (verified sources only)

| competition | year | rank | key transferable tricks | link (verified) |
|---|---|---|---|---|
| Google Landmark Recognition | 2020 | 1st | CNN embeddings with additive angular margin (ArcFace) loss; classify by visual similarity; re-rank; filter noise using similarity to out-of-domain images [author, abstract 2010.01650] | arxiv.org/abs/2010.01650; github.com/psinger/kaggle-landmark-recognition-2020-1st-place |
| Google Landmark Retrieval | 2020 | 1st | metric learning; transfer learning across 2 training sets; fine-tuning at larger image size; loss reweighting for clean samples; ensemble [author, abstract 2009.05132] | arxiv.org/abs/2009.05132 |
| Google Landmark Recognition + Retrieval | 2021 | 1st (both) | DOLG + Hybrid-Swin-Transformer, sub-center ArcFace with dynamic margins, discriminative re-ranking [author, abstract 2110.03786] | arxiv.org/abs/2110.03786 |
| Google Landmark Retrieval (Recognition) | 2019 | 1st (3rd) | cosine-softmax embedding; automated data cleaning; two-stage discriminative re-ranking (kNN soft-voting sort step + insert step) [author, abstracts 1906.04087, 2003.11211] | arxiv.org/abs/2003.11211 |
| Google Smartphone Decimeter Challenge | 2022 | 1st | whole-trajectory factor graph optimisation; two-step (velocity from Doppler, then position with TDCP); Huber robust losses; cycle-slip rejection; Makima gap filling. Private score 1.229 m vs 1.499 m for 2nd [author, Sensors 23(3):1205] | doi.org/10.3390/s23031205 |
| Google Smartphone Decimeter Challenge | 2021 | 18th | snapping predictions to a grid built from *training ground truth* in hard areas; phone-mean ensembling; LightGBM stop detection; Kalman smoothing [author slides] | speakerdeck.com/kuto5046/18th-place-solution-in-gsdc |
| Meta AI Video Similarity Challenge | 2023 | 1st matching | Similarity Alignment Model for copy-segment matching; +0.108 / +0.144 over 2nd [author, abstract 2305.15679]. Top descriptor solution 0.60 → 0.87 µAP, top matching solution 0.44 → 0.92 [DrivenData page] | arxiv.org/abs/2305.15679; drivendata.org/competitions/group/meta-video-similarity |
| Meta AI Video Similarity Challenge | 2023 | 3rd (both) | image copy-detection descriptors adapted to video properties; +38% / +60% over baseline [author, abstract 2304.11964] | arxiv.org/abs/2304.11964 |
| Image Matching Challenge | 2022 | top-10 (recap) | ensembles of LoFTR, SuperGlue, QuadTree and DKM; multi-scale TTA; crop to co-visible region and re-match; MAGSAC++; 2nd place used no pre- or post-processing [Mishkin recap] | ducha-aiki.github.io/.../2022-07-05-imc2022-recap.html |
| Image Matching Challenge | 2024 | 160th (review) | survey of top-team methods, abstract only; low-ranked authors [author, abstract 2407.03172] | arxiv.org/abs/2407.03172 |
| comma.ai speed challenge | 2017 | n/a | speed from dashcam; MSE metric; **test is a different driving video** [repo README] | github.com/commaai/speedchallenge |
| Lyft motion prediction (dataset) | 2020 | n/a | 1,000 h along a fixed route plus an HD map [author, abstract 2006.14480]; we did not verify winning solutions | arxiv.org/abs/2006.14480 |
| GeoGuessr-like geolocation (PIGEON) | 2023 | n/a (research) | semantic geocells, geographic label smoothing, retrieval over location clusters for refinement [author, abstract 2307.05845] | arxiv.org/abs/2307.05845 |

**Transferable tricks, ranked for us** [reader-inferred]:
1. Use retrieval (ArcFace-style embeddings) against the 6.7 M labelled training frames, then re-rank. Retrieval plus
   re-ranking won every landmark edition.
2. Smooth the whole trajectory with a factor graph or robust optimisation instead of per-frame estimates (GSDC). For us:
   a 1-D fraction-versus-time curve with speed priors from VO.
3. Snap to known geometry (GSDC snap-to-grid).
   - For us the reference racing line *is* the label geometry, so snapping is native: the prediction is (track, f(t)).
   - GSDC teams snapped to grids built from training ground truth. Our equivalent is the training telemetry of the same
     track, which is allowed because it is competition data.
4. Use temporal alignment on similarity matrices (VSC) for frame reuse.
5. Ensemble with TTA (IMC).
6. Evaluate on a *different* recording (comma.ai) as an open-set or leave-out check.

---------------------------------------------------------------------------------------------------

## 7. Motorsport-specific prior work (sparse)

- **VROOM (arXiv 2508.17172, class project):** 3D/4D reconstruction of Monaco from F1 onboard footage. Compares
  DROID-SLAM, AnyCam and MonST3R with masking, temporal chunking and resolution scaling to cope with high-speed motion
  and camera cuts. Recovers track and vehicle trajectories only *partially* [author, abstract].
  - Relevance: the only verified paper on SLAM/VO from F1 onboard video. It shows that off-the-shelf SLAM struggles on
    this footage, so VO quality is a key risk for streams B and C.
- **Shehadeh et al. (arXiv 2603.07126):** aligned noisy F1 GPS telemetry to standardised reference lines for 17 tracks
  and learned raceline offsets from geometry [author, abstract].
  - Relevance: its reference-line representation resembles our maps.
  - Its dataset is external data built from public F1 telemetry. **Using it is banned.**
- **Gran Turismo / drone racing** (2504.09021, 2601.15222 in the search log): vision-based racing agents. These are not
  localisation from broadcast footage and are not relevant. Listed only in the log.
- **No verified public F1 onboard localisation dataset or competition was found.** This is a gap.

---------------------------------------------------------------------------------------------------

## 8. Per-source WHY / HOW / WHAT (29 most relevant; read scope noted)

Weaknesses are given only when the source itself states them (author-acknowledged) or when we read beyond the abstract.
Otherwise the entry says "not assessed (read scope: abstract_only)".

1. **Roberts et al. 2017, Ecography 40(8):913–929 (peer-reviewed review; scope: Dryad abstract).**
   - WHY: random CV underestimates error when data are dependent.
   - HOW: simulations and case studies comparing random and block CV.
   - WHAT: block CV is "nearly universally more appropriate" for predicting new data.
   - Weakness [author, abstract]: blocking can force extrapolation and over-estimate interpolation error.
   - For us: group by recording, but do not use spatial blocks as the main estimate.
2. **Cerqueira, Torgo & Mozetic 2019 (arXiv 1905.11744, preprint; scope: abstract_only).**
   - WHY: how to estimate performance on dependent time series.
   - HOW: compare CV variants with out-of-sample methods on 62 real and 3 synthetic series.
   - WHAT: CV is fine for stationary series; order-preserving out-of-sample estimates are better under non-stationarity.
   - Weakness: not assessed (abstract_only).
3. **Kapoor & Narayanan 2022 (arXiv 2207.07048, preprint; venue not checked).**
   - WHY: leakage causes reproducibility failures.
   - HOW: survey of 17 fields and 329 papers, plus a case study.
   - WHAT: a taxonomy of 8 leakage types and model info sheets.
   - For us: a checklist covering duplicates across splits, and training and test from the same recordings.
4. **Barz & Denzler 2019 (arXiv 1902.00423; arXiv comment: Journal of Imaging).**
   - WHY: test images duplicated in training inflate benchmarks.
   - HOW: nearest-neighbour search in CNN features plus manual check.
   - WHAT: 3.3% (CIFAR-10) and 10% (CIFAR-100) duplicates; 9–14% relative accuracy drop on the duplicate-free set.
   - For us: quantify train↔test duplicates and *report CV with and without them*.
5. **"Not All Data Leakage Is Equal" (arXiv 2611.18598, preprint).**
   - WHY: leakage mechanisms differ in severity.
   - HOW: 600 paired clean-versus-leaked comparisons.
   - WHAT: duplicate contamination inflates AUC by +1.52 points (CI 0.40–2.80) on tabular data.
   - Weakness: tabular only; not assessed further (abstract_only).
6. **UCF101 (arXiv 1212.0402 plus CRCV dataset page).**
   - WHY: action dataset.
   - WHAT (page): clips are organised in 25 groups cut from long source videos. Clips of one group must not be split
     across train and test, because doing so inflates performance.
   - Our situation is identical: clips cut from one lap.
7. **comma.ai speed challenge (repo).**
   - WHY/HOW: predict speed from a 20 fps dashcam, scored by MSE.
   - WHAT: the test is a *different* video.
   - For us: speed is the label we most need from VO (span and path spacing). A random frame split of one recording is
     not a valid estimate.
8. **Pan et al. 2020 (arXiv 2004.03045; Uber, preprint).**
   - WHY: detect concept drift before inference.
   - HOW: adversarial validation, i.e., a classifier that separates training from new data.
   - WHAT: effective on AutoML3 and in production.
   - Weakness: not assessed (abstract_only).
9. **Rabanser et al. 2019 "Failing Loudly" (arXiv 1810.11953; NeurIPS 2019).**
   - WHY: ML fails silently under shift.
   - HOW: compare shift detectors.
   - WHAT: two-sample tests on pretrained-classifier features work best, and domain classifiers help characterise
     shifts.
   - For us: run train-versus-test tests per track on frame embeddings.
10. **Pizzi et al. 2022 SSCD (arXiv 2202.10261; CVPR 2022).**
    - WHY: image copy detection.
    - HOW: SimCLR-style training adapted with entropy regularisation, GeM pooling and mixed-image augmentations.
    - WHAT: +48% absolute over SimCLR on DISC21.
    - For us: a pretrained descriptor (allowed) for near-duplicate frames across laps.
11. **Douze et al. 2021 DISC21 (arXiv 2106.09672)** and **Pizzi et al. 2023 VSC (arXiv 2306.09489).**
    - WHY: benchmarks for image and video copy detection and localisation.
    - WHAT: needle-in-haystack settings with distractors.
    - For us: the metric design shows how to set match thresholds when most queries have no copy.
12. **Liu et al. 2023 SAM (arXiv 2305.15679).**
    - WHY: video copy-segment matching.
    - HOW: Similarity Alignment Model.
    - WHAT: VSC 2023 matching-track winner.
    - Weakness: not assessed (abstract_only).
13. **Yokoo et al. 2023 (arXiv 2304.11964).**
    - WHAT: VSC 3rd place in both tracks, by extending image copy detection with video properties.
    - For us: a simple, reproducible baseline with code.
14. **Han et al. VSAL (arXiv 2108.01817, ACM MM 2021)** and **TransVCL (arXiv 2211.13090, AAAI 2023).**
    - HOW: learn alignments on frame-to-frame similarity matrices.
    - For us: estimating the lag between overlapping clips.
15. **Iscen et al. 2017 diffusion (arXiv 1611.05113, CVPR 2017)**, **Radenović et al. GeM/α-QE (arXiv 1711.02512,
    TPAMI 2018 per arXiv comment)** and **Zhong et al. k-reciprocal (arXiv 1701.08398, CVPR 2017).**
    - WHAT: transductive re-ranking using the gallery manifold.
    - For us: track voting over test-test neighbourhoods.
16. **Iscen et al. 2019 label propagation (arXiv 1904.04717, CVPR 2019).**
    - HOW: a kNN graph on embeddings, then propagation, then pseudo-labels, then retraining, iterated.
    - For us: semi-supervised track and region labels on the test set.
17. **Arazo et al. 2019 (arXiv 1908.02983, preprint; venue not checked).**
    - WHAT: confirmation bias in pseudo-labelling, reduced by mixup and a minimum number of labelled samples per batch
      [author, abstract].
    - For us: rules for safe pseudo-labelling of unseen-circuit clips.
18. **Xie et al. Noisy Student (arXiv 1911.04252, CVPR 2020).**
    - HOW: teacher pseudo-labels, then a noised student of equal or larger size, iterated.
    - WHAT: ImageNet 88.4% top-1.
    - For us: the student-teacher procedure the rules explicitly allow.
19. **Wang et al. Tent (arXiv 2006.10726, ICLR 2021).**
    - HOW: test-time entropy minimisation on normalisation-layer affine parameters.
    - WHAT: state of the art on ImageNet-C.
    - For us: low priority, since our shift is not corruption.
20. **Vaze et al. 2022 (arXiv 2110.06207, ICLR 2022 oral).**
    - WHAT: open-set ability tracks closed-set accuracy, and the maximum-logit baseline is competitive.
    - For us: invest in the closed-set model and reject with max logit.
21. **Bendale & Boult OpenMax (arXiv 1511.06233, CVPR 2016)** and **Hendrycks & Gimpel MSP (arXiv 1610.02136,
    ICLR 2017).**
    - WHAT: standard rejection baselines.
22. **Chao et al. 2016 GZSL (arXiv 1605.04253, ECCV 2016).**
    - WHAT: seen-class bias in the generalised setting; a calibration constant trades seen against unseen accuracy.
    - For us: tune the offset added to unseen-circuit scores in the leave-3-tracks-out CV.
23. **Brubaker, Geiger & Urtasun 2013 "Lost!" (CVPR 2013, DOI 10.1109/CVPR.2013.393; scope: project page).**
    - HOW: probabilistic localisation from VO plus a road map only.
    - WHAT: about 3 m accuracy after a few seconds over 2,150 km of roads.
    - For us: the closest precedent for unseen-circuit localisation from VO and geometry. A racing line is a far smaller
      "map" (1 loop), but straights are ambiguous.
24. **Newson & Krumm 2009 (ACM SIGSPATIAL, DOI 10.1145/1653771.1653818).**
    - HOW: an HMM over road candidates to find the most likely route.
    - For us: an HMM or Viterbi decoder over (track, fraction) per frame.
25. **Gneiting "Making and evaluating point forecasts" (arXiv 0912.0902; venue not checked).**
    - WHAT: when the scoring function is specified in advance, the optimal point forecast is the Bayes rule for that
      scoring function.
    - For us: the theoretical basis of Section 4.
26. **Guo et al. 2017 (arXiv 1706.04599, ICML 2017).**
    - WHAT: modern networks are miscalibrated, and temperature scaling fixes much of it.
    - For us: calibrate P(track) before computing U(k).
27. **Bertsch et al. 2023 MBR (arXiv 2310.01387, preprint).**
    - WHAT: choose the candidate with the lowest expected risk among samples; several existing methods are special cases.
    - For us: MBR over path candidates under s_path.
28. **Umeyama 1991 (IEEE TPAMI 13(4), DOI 10.1109/34.88573; scope: Crossref record)** and **Zhang & Scaramuzza 2018
    (IROS, DOI 10.1109/IROS.2018.8593941; toolbox README).**
    - WHAT: closed-form least-squares similarity alignment. Sim(3) is the correct alignment for monocular VO.
    - For us: the path metric *is* a Sim(2) alignment, so monocular scale ambiguity costs nothing on s_path. It does cost
      on s_span, which needs metric scale (f = 980 px, plus known road and car geometry).
29. **Suzuki 2023 (Sensors 23(3):1205; scope: MDPI page).**
    - WHAT: the GSDC 2022 winning method (Section 6).
    - Weakness [author, page]: street driving is much worse than highway (1.116 m versus 0.372 m).
    - For us: whole-clip robust optimisation beats per-frame estimates.

Also verified and used, but less central: GLDv2 (2004.01804), landmark winners (2010.01650, 2009.05132, 2110.03786,
2003.11211, 1906.04087), PIGEON (2307.05845), TCC (1904.07846), DeepSeqSLAM (2011.08518),
sequence filtering (2103.01994), topometric localisation with an off-map state (2107.07707), OrienterNet (2304.02009),
VROOM (2508.17172), F1 raceline (2603.07126), Lyft dataset (2006.14480), IMC 2024 review (2407.03172), IMC 2022 recap,
DrivenData VSC page, and the GSDC 18th-place slides.

---------------------------------------------------------------------------------------------------

## 9. Gaps

1. No verified public F1 onboard localisation dataset, competition or paper beyond VROOM's partial reconstruction.
   Direct evidence for VO reliability at 50–90 m/s with motion blur and kerb vibration is missing.
2. Kaggle 1st-place write-ups for GSDC 2021, IMC 2022–2025 and Lyft could not be opened. Our competition table relies on
   arXiv reports, papers and recaps.
3. Metric details that are still ambiguous:
   - whether "track-weighed mean" means a per-track average;
   - the definition of "true path length" (6-point polyline versus arc); our probe uses the polyline;
   - whether the similarity fit allows reflection; our probe disallows it.
4. Whether the test split is a random clip-level split (frames shared with training) or a lap or session split. This is
   unknowable from metadata; check it with the videos.
5. The unseen-circuit share of the test set is unknown.
6. No literature combines exact frame reuse between training and test with *metric decoding*. This is a practical
   competition niche rather than a research topic.

---------------------------------------------------------------------------------------------------

## 10. Concrete proposals

### P1: Leakage-aware CV harness plus an exact implementation of the official metric (do first; about 1 day, CPU)
- **What:**
  - An `eval/` module that implements the clip score exactly as in Section 4, extending `metric_probe.py`. Include
    variants for the ambiguous points: reflection on or off, polyline or arc length, per-clip or per-track mean.
  - Fold files: (a) `StratifiedGroupKFold` on `train_groups.csv` group_id, 5 folds; (b) leave-3-tracks-out (4 folds of 3
    seen tracks); (c) spatial 5%-bin blocks.
  - Every report is split into strata (overlap partner in the training folds: yes or no).
- **Feasibility:** high. Groups and metric code already exist.
- **Failure modes:**
  - The test split is by session. Then even grouped CV is optimistic, because the same-session, different-lap
    similarity would be absent from the test set. Detect this with adversarial validation once the videos exist.
  - Per-track weighting changes model selection.
- **Landing plan:** commit the fold CSVs. All streams report OOF scores on folds (a) and (b).
- **Fallback:** if folds (a) and (b) disagree strongly about model ranking, choose by the test-mix-weighted
  combination from P2's measured overlap rate.

### P2: Train↔test (and test↔test) exact-footage matching with telemetry transfer (high value if the split is clip-level; about 2 days on HPC)
- **What:**
  1. Decode every clip at low resolution (e.g., 64×36 grayscale, 10 fps) on the HPC, using ffmpeg or NVDEC.
  2. Hash each frame (DCT-pHash, or the raw thumbnail quantised) and build an inverted index over 25,680 clips.
  3. For each test clip, find training clips with runs of consecutive matching frames at a constant lag. This is
     VSC-style alignment on the similarity matrix, verified as a diagonal run.
  4. Transfer the training telemetry for the overlap: track, fraction(t) and speed. Extrapolate outside the overlap with
     VO or the speed prior.
  5. Build test↔test match chains (joint inference): all clips in a chain share a track, and their fraction offsets equal
     the lag × speed integral.
- **Expected gain** [reader-inferred]: if the split is a random clip-level split, about 47% of seen-track test clips have
  an exact partner. Those clips become almost perfect: track 1.0, start error about 1 m, and span and path transferred
  exactly over the overlap.
- **Feasibility:** decoding 288 GB once is the main cost, and is shared with the other streams. Hashing is trivial.
  Validate first on training clips: the hash method must recover the 4,277 telemetry-linked pairs, with precision and
  recall reported.
- **Failure modes:**
  - The split is by lap or session, so there are zero exact matches. Then fall back to SSCD or retrieval matching
    *across laps* (stream A).
  - The broadcast re-encode differs between clips, which breaks the hashes. Then use SSCD descriptors with a looser
    threshold.
  - False matches on visually repetitive places (long straights, night races). Require diagonal runs of at least 1 s and
    agreement between telemetry speed and VO.
- **Compliance:** this uses only competition data. Flag it to the course staff anyway (Section 12).

### P3: Gate-conditioned MBR decoder with calibrated track posteriors (about 2 days, CPU, after the first models exist)
- **What:**
  1. Take grouped OOF outputs from streams A–D: track logits, a posterior over start (e.g., a histogram over 0.1% lap
     bins), a span distribution, and path candidates.
  2. Calibrate with temperature scaling, plus a GZSL offset for unseen tracks tuned on the leave-3-tracks-out folds.
  3. Decode with Section 4.1: track by P·V, start and span by triangular-kernel modes, path by MBR over map-arc samples
     plus the VO shape.
- **Evidence:**
  - The probe shows the mean can lose up to 0.45 of s_start on bimodal posteriors.
  - The straight-line hedge already scores 0.59 on s_path.
  - Map arcs lose their advantage at about 100 m start error.
- **Failure modes:**
  - Posteriors that are overconfident or miscalibrated, so MBR amplifies the errors. Calibrate on grouped OOF only.
  - The V_k estimates are biased on unseen tracks. Estimate them on the leave-3-tracks-out folds.
- **Fallback:** argmax track, posterior mode for start, and the VO path. These are rules 1 to 5 without the
  expectations.

---------------------------------------------------------------------------------------------------

## 11. Reader-inferred claims (ours, not from the sources)

1. Groups ≈ sub-lap chains; the true recording unit is (session, driver, lap); same-session, different-lap similarity is
   legitimate at test time if the test set comes from the same sessions.
2. The random-window model: 47% of test clips would overlap a training clip under a random clip-level split. The
   per-track values and implied footage (90–480 lap-equivalents) are model-based. The model fails for Hungary and
   Austria, which suggests heterogeneous clip cutting.
3. Coincidental single-sample key collisions (9,340 pairs) are different laps, not the same footage.
4. The Bayes-decision derivations in Section 4.1 (gate conditioning, the P·V track rule, the 1/n_k weighting variant,
   the triangular-kernel mode) and the leaderboard-noise estimate.
5. Unseen-circuit share of 5–30%, and the suggestion of 3 clusters among rejected clips.
6. Rankings of transferable tricks, and the expected gains in P1–P3.
7. Assumptions in the probe: the path length is the 6-point polyline, and the fit allows no reflection.

---------------------------------------------------------------------------------------------------

## 12. Rule-compliance flags ("no external data" and the spirit of the competition)

- **Banned (external data):**
  - any F1 footage beyond the competition videos (YouTube onboards, F1TV);
  - FastF1 or other public telemetry or timing;
  - GPS or OSM circuit maps, satellite imagery, OrienterNet-style map tiles;
  - the F1 raceline dataset of arXiv 2603.07126;
  - VROOM's Monaco data;
  - any lap-time or sector database.
- **Allowed:**
  - pretrained generic models (SSCD, DINOv2, RAFT, DROID-SLAM weights; the rules allow pretrained models);
  - the competition track maps;
  - training telemetry;
  - test videos used without labels (transductive, pseudo-labelling, student-teacher).
- **Grey areas; ask the staff before relying on them:**
  - Exploiting exact footage shared between training and test (P2). This is standard Kaggle practice, but it is a course
    competition and the organisers may consider it unintended.
  - Hand-inspecting or hand-labelling test clips, for example identifying Zandvoort by eye. This is against the spirit;
    do not do it.
  - Probing the public leaderboard to infer test labels or the unseen share. This is against the spirit; do not do it.
  - Pretrained models trained on geolocation data (e.g., PIGEON weights). These are technically "pretrained models",
    but their knowledge of real circuit locations is arguably external. They are low value anyway.
