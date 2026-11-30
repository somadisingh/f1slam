# Stream A - Appearance-based localisation from onboard frames

Visual place recognition (VPR), image and sequence retrieval, and direct position regression, applied to
"which circuit, and where along the lap" from driver-POV F1 2025 video.

Date: 2026-11-30. Protocol: CONTEXT.md (literature-survey + three-way-scan + scientific-critical-thinking).
Companion files: `A_search_log.json` (every query), `A_references.bib` (verified entries only).

Provenance conventions used below:
- `[author-acknowledged, <locator>]`: a weakness the authors state themselves (section or quote given).
- `[reader-inferred]`: our own inference. It is untested, and it is not the paper's claim.
- `not assessed (read scope: abstract_only)`: we read only the abstract, so we list no method weaknesses.
- Read scope `full text (via WebFetch)`: we read the arXiv HTML through a summarising fetcher. Numbers
  were copied from its table extraction. Re-check any number in the PDF before quoting it in a report.
- Evidence tier: peer-reviewed (venue verified on the arXiv comments/journal-ref field, the DOI, or the
  official repo) > preprint > gray literature.

---

## 0. Bottom line for our task (read this first)

1. **Use retrieval, not absolute regression, as the main appearance signal.** Sattler et al. (CVPR 2019)
   show that CNN absolute pose regression behaves like image retrieval plus interpolation, and it does
   not reliably beat a retrieval baseline. Our labels make retrieval unusually strong. The training
   telemetry gives a dense (track, fraction) label for every one of the ~6.2-6.7 M training frames.
   Training clips are overlapping windows of the same laps, so validation frames probably have
   near-duplicate neighbours in the database.
2. **Off-the-shelf VPR descriptors are a zero-training baseline that should work on day one.** Use
   MegaLoc (DINOv2-B + SALAD, MIT, torch.hub) or BoQ-DINOv2 (MIT), with a DINOv2-VLAD (AnyLoc-style)
   variant for robustness. All three need only pretrained weights, which the rules allow. MegaLoc and
   BoQ were trained on external street-view datasets, but only their weights are used, so the rule
   holds. Flag this for the organisers if the "pretrained" clause is read narrowly.
3. **The clip is a sequence on a known 1-D loop.** The best-matching literature is sequence and route
   localisation: SeqSLAM's constant-velocity line search, the HMM / discrete-Bayes-filter topometric
   localisers (Badino 2011; Doan ICCV 2019; Xu RA-L 2021), and TRAIL (ECCV 2026). Here this collapses
   to a cheap 2-parameter search per clip: start fraction f0 plus a speed profile. Every scored output
   (track, fraction_start, span, the 6 path points) is a deterministic function of (track, fraction(t)),
   per CONTEXT.md finding 1. So a good (track, f0, f(t)) decode yields all of the score at once.
4. **Two holes that appearance retrieval cannot fill on its own.** (i) Lap bins with no training clip
   (CONTEXT finding 5). (ii) The **3 test-only circuits: Dutch, Miami and São Paulo** (id NFC
   `2025_são_paulo`). Saudi never appears, so never predict it. In both, VPR can at best say "no
   confident match among the 20 seen circuits". Position, and for (ii) *which* of the 3 circuits, must
   then come from motion plus map geometry (streams B and C). Calibrated retrieval confidence (Zaffar
   CVPR 2024; SUE) is the hand-off trigger. "Unknown" is never a valid output, because a wrong track
   zeroes the clip.

### 0.1 Implications of the official metric (CONTEXT "OFFICIAL METRIC AND FACTS", published 2026-11-30)

Clip score = track × (0.10 + 0.25·s_start + 0.15·s_span + 0.50·s_path), where:
- s_start = max(0, 1 - e_start/100 m), with **no circular wrap**.
- s_span = max(0, 1 - e_span/60 m).
- s_path = max(0, 1 - (RMSE/len)/0.20).

The organiser's zero-shot baseline (6.4 m start, 9 m span, 8.5% path error) scores 0.75. Arithmetic
below is ours; `[reader-inferred]` only where marked.

- **Track ID gates everything.** A 1% track error costs about 1% of the total score, more than any
  plausible gain elsewhere. Retrieval's first job is near-100% track accuracy on the 20 seen circuits.
  Its second job is a reliable "not one of the 20" decision that routes a clip to the
  3-way Dutch/Miami/São Paulo geometric matcher. Track-level aggregation over a whole clip (hundreds
  of frames, HMM marginal) should make seen-track ID near-saturated. The open-set threshold is the
  risk [reader-inferred].
- **Start-error targets.** s_start loses 0.01 per metre. To match the baseline's start term you need
  a median of about 6 m or better. That means retrieval plus decoding must place the clip start to a
  few metres, so 5 m HMM bins are too coarse for the final estimate. Use 1-2 m bins, or refine
  sub-bin by interpolating the top-K neighbours' telemetry fractions. Dense 50 Hz labels give about
  1 m spacing at 172 km/h even when frames are subsampled to 5 fps. Each 0.001 of fraction is
  3.3-7 m.
- **No wrap in the score.** Clips that cross the start/finish line must output the start fraction on
  the correct side (near 0.99, not 0.01). A wrong side is a full-lap error, so s_start = 0. Keep the
  circular state space inside the decoder, but unwrap the prediction deliberately.
- **Span targets.** Span loses about 0.017 per metre (to zero at 60 m). Span ≈ Σ speed·dt. Retrieval
  gives span as fraction(T) - fraction(0) from the decoded endpoints, so end-point errors add.
  Fusion with VO speed (stream B) should be at least as good [reader-inferred].
- **Path.** Path is the map polyline sampled at the decoded fraction(t), so it is already exact for
  the correct track and start. Its error comes only from start and span errors moving the window
  along a curved section.
- **All clips are qualifying laps with a fixed forward camera.** Lap-to-lap appearance and speed
  variance is lower than the earlier EDA assumed (no race traffic or safety car). That favours
  retrieval with a telemetry speed prior. Night circuits are filmed at the same session time-of-day
  as their training clips, which lowers the night-invariance priority (§2.7) [reader-inferred].
5. **In-domain fine-tuning is cheap and is the main expected gain beyond zero-shot.** Treat
   (track, ~10-25 m bin) as classes (CosPlace / EigenPlaces / Divide&Classify style), or use a
   SALAD/BoQ head with multi-similarity loss on the training frames. Group splits by recording.
   Evidence that this helps comes from test-time reference-set fine-tuning (ICCVW 2025): +2 to +5.5
   R@1 on top of BoQ and SALAD with no new labels. Our case has true labels, so the gain should be
   larger. That last step is `[reader-inferred]`.

---

## 1. Search log summary

Full log: `A_search_log.json`. Sources: arXiv API via `paper_search.py` (field syntax), WebSearch,
direct arXiv abs/HTML pages, Crossref API (DOI check), PMLR page, CMU RI publication page, GitHub API
(licences).

- **arXiv API.** The first batch (8 queries, 2026-11-30) returned 20, 20, 20, 20, 20, 3, 19 and 20
  results. From the second batch on, the arXiv API returned **HTTP 429 (rate limited)**, most likely
  because the four parallel streams share one IP. The runner retried each query 4 times with
  45-60 s back-off and logged the result. Queries that failed are marked `note: HTTP 429` in the log,
  with result_count 0. They are not "no papers exist".
- **Retry outcome.** A spaced retry (45-60 s back-off) later succeeded for 8 of the 12 batch-2
  queries:
  - SeqSLAM/SeqNet/SeqMatchNet: 14 results.
  - day AND night: 15.
  - autonomous racing AND localization: 15.
  - racing AND onboard camera: 2.
  - "Formula 1" AND video: 2, of which only VROOM is relevant.
  - APR AND limitations: 7.
  - place recognition AND HMM: 3, which surfaced HM4 2011.00450 and filtering approaches 1811.08063.
    Both are title-only, so they are not cited.
  - topological localization AND route: 4.

  A third spaced batch (title lookups for MegaLoc/BoQ and EigenPlaces/CosPlace, DINOv3 AND place
  recognition, VPR AND uncertainty) is logged in the JSON.
- **Compensation.** We used targeted WebSearch queries (logged, ~10 links each). We then opened each
  candidate's arXiv abs page directly (title, date, comments and journal-ref scraped; 70 pages in
  total), plus Crossref for SeqSLAM, PMLR for SeqMatchNet, and the CMU RI page for Badino 2011.
- **Dedup and screen.** About 200 unique arXiv hits in total. We screened by title and abstract for
  relevance to (a) global descriptors, (b) sequence or route localisation, (c) re-ranking,
  (d) uncertainty, (e) APR, (f) night, and (g) racing. We kept 52 verified works: 30 get detailed
  entries below and the rest appear in tables.
- **Verification.** Every reference in this file and in the .bib was opened (abs page, DOI or venue
  page). We used 1 placeholder id (2111.xxxxx, our guess for SeqMatchNet) that turned out to be an
  unrelated maths paper, so we dropped it. SeqMatchNet is cited from PMLR instead. We found no
  peer-reviewed or arXiv paper that does appearance localisation from real F1 onboard video. The
  closest are VROOM (3-D reconstruction of Monaco onboards, preprint) and DeepRacing (F1 game
  simulator). This is a real gap.

---

## 2. Per-paper three-way scan (WHY / HOW / WHAT + method weaknesses)

### 2.1 Global descriptors and VPR

#### [P1] NetVLAD: CNN architecture for weakly supervised place recognition
Arandjelovic et al. | CVPR 2016 (arXiv comment) | arXiv:1511.07247 | code: github.com/Relja/netvlad (MIT) | read scope: abstract_only
- WHY: Large-scale place recognition needs a trainable, compact image representation.
- HOW: A differentiable VLAD pooling layer on CNN features, trained with a weakly supervised ranking
  loss on Street View Time Machine.
- WHAT: Beat non-learnt and off-the-shelf CNN descriptors. It is the ancestor of every aggregation
  head below (SALAD, BoQ and AnyLoc are all VLAD variants or replacements).
  - Method weaknesses: not assessed (read scope: abstract_only).

#### [P2] CosPlace: Rethinking Visual Geo-localization for Large-Scale Applications
Berton, Masone, Caputo | CVPR 2022 | arXiv:2204.02287 | code: github.com/gmberton/CosPlace (MIT) | read scope: full text (via WebFetch)
- WHY: Contrastive VPR training needs expensive negative mining that scales O(n). It also could not
  use very large datasets.
- HOW: Partitions space into 10 m UTM cells × 30° heading bins, giving classes. Groups classes so
  that same-group classes are spatially separated (N=5, L=2; 50 groups, 8 used). Trains one
  CosFace/LMCL classifier per group. Uses the backbone embedding (512-D) for retrieval.
- WHAT: R@1 (VGG-16): Pitts30k 88.5, Tokyo 24/7 82.8, MSLS 79.5, St Lucia 94.3. Needs about 7.5 GB of
  GPU memory, versus four 11 GB GPUs for SFRS. Trains in about 1 day on SF-XL.
  **Relevance:** our labels are 1-D (track, fraction), so "classification over spatial cells, then use
  the embedding for retrieval" maps directly onto (track, fraction-bin) classes. Heading is implicit,
  since a car always drives the lap in one direction.
  - Method weaknesses:
    - Needs heading labels, so it is "not trainable on such datasets" as Pitts30k and MSLS
      [author-acknowledged, §5.5]. For us the heading is fixed by the lap direction, so this does not
      bite.
    - "CosPlace needs a large number of training images to reach SOTA performance"
      [author-acknowledged, §5.5]. Our ~6 M frames are large in count, but they are highly redundant
      (overlapping windows of a few laps per track). The effective number of distinct "places" per
      class may be small [reader-inferred].
    - Spatially separated groups assume a 2-D map. On a 1-D loop, adjacent fraction bins are the hard
      negatives. A grouping that separates them removes exactly the confusions we care about
      [reader-inferred].

#### [P3] EigenPlaces: Training Viewpoint Robust Models for Visual Place Recognition
Berton et al. | ICCV 2023 | arXiv:2308.10832 | code: github.com/gmberton/EigenPlaces (MIT) | read scope: full text (via WebFetch)
- WHY: CosPlace classes are heading-specific. Models should be robust to viewpoint.
- HOW: Uses 15 m cells. SVD of the image positions within each cell gives a focal point (D = 10 m) on
  the 2nd principal axis, so images facing it form a "lateral" class. A "frontal" class lies along the
  1st axis. Two CosFace losses. Trained on SF-XL.
- WHAT: ResNet-50 at 2048-D: Pitts30k 94.1, Tokyo 93.0, MSLS-val 89.1, SVOX-night 58.9,
  Nordland 71.2 R@1.
  - Method weaknesses:
    - Assumes images "are likely aligned in a straight line along a road", which is "certainly not
      true in general" [author-acknowledged, §3.2].
    - Weak at night, with SVOX-night R@1 58.9 even at 2048-D (Table). Five of our 23 appearing circuits are night or
      dusk races [reader-inferred from the reported numbers].
    - The viewpoint-robustness motivation matters little for us. An onboard camera follows almost the
      same racing line every lap (CONTEXT finding 1: about 1 m RMS), so lateral viewpoint change is
      small [reader-inferred].

#### [P4] MixVPR: Feature Mixing for Visual Place Recognition
Ali-bey, Chaib-draa, Giguère | WACV 2023 | arXiv:2303.02190 | code: github.com/amaralibey/MixVPR (no licence file reported by the GitHub API) | read scope: abstract_only
- WHY: Aggregation should be holistic and cheap.
- HOW: An MLP-mixer cascade over flattened feature maps.
- WHAT: Strong frontal-view results (as a baseline in [P6]: MSLS-val 88.0, Nordland 58.4).
  - Method weaknesses: not assessed (read scope: abstract_only). Licence: none detected; check before
    use.

#### [P5] AnyLoc: Towards Universal Visual Place Recognition
Keetha et al. | IEEE RA-L 2023 (presented at ICRA 2024) | arXiv:2308.00688 | code: github.com/AnyLoc/AnyLoc (BSD-3) | read scope: full text (via WebFetch)
- WHY: VPR models trained on street view fail in other domains (indoor, aerial, underwater,
  subterranean).
- HOW: **No training.** Takes dense DINOv2 ViT-G/14 features (layer 31, *value* facet). Builds an
  unsupervised domain-specific VLAD vocabulary (32 clusters) from *database* images, uses hard
  assignment, and gives a 49,152-D descriptor that is PCA-whitened to 512-D. A GeM variant is also
  given.
- WHAT: Structured average R@1 86.5 (MixVPR 83.9, CosPlace 77.0). Unstructured average 65.0, against
  33.2 and 29.3. Oxford day-night 99.5. Pitts30k 87.7, below MixVPR's 91.5.
  **Relevance:** the "domain vocabulary from the database" recipe fits a racetrack domain far from
  street view, and it needs zero labels. It is the natural zero-shot fallback descriptor, including for
  the 3 test-only circuits if we ever had reference footage, which we do not.
  - Method weaknesses:
    - "AnyLoc-VLAD is inferior by 3-4% on daytime conditions of Pitts30k and St Lucia"
      [author-acknowledged, §V-A1]. Supervised street-trained models win in-domain.
    - Without fine-tuning it trails SALAD badly on MSLS-challenge (42.2 vs 75.0) and Nordland
      (16.1 vs 76.0), per [P6] Table 4. Third-party numbers [author-acknowledged in P6].
    - ViT-G at full resolution is costly. It is too slow for 6.7 M frames on one A100 in our time
      budget unless frames are heavily subsampled, so use ViT-B/L [reader-inferred].

#### [P6] SALAD: Optimal Transport Aggregation for Visual Place Recognition
Izquierdo, Civera | CVPR 2024 (official repo BibTeX) | arXiv:2311.15937 | code: github.com/serizba/salad (**GPL-3.0**) | read scope: full text (via WebFetch)
- WHY: NetVLAD's soft assignment is only feature-to-cluster. Uninformative features (sky, road)
  pollute the descriptor.
- HOW: DINOv2-B, fine-tuning the last 4 blocks. Feature-to-cluster scores are normalised with
  Sinkhorn optimal transport in both directions, with a learnable **dustbin** that discards
  non-informative tokens. Output is 8192 + 256-D (global token). Trained on GSV-Cities for about
  30 min on one RTX 3090.
- WHAT (R@1): MSLS-challenge 75.0, MSLS-val 92.2, Nordland 76.0, Pitts250k 95.1, SPED 92.1.
  2.41 ms/image on an RTX 3090.
  **Relevance:** the dustbin is attractive for us. The car's own bodywork, halo and mirrors appear in
  every frame and are non-informative, which the dustbin should learn to drop. That is
  `[reader-inferred]`; explicit masking is the safer option.
  - Method weaknesses:
    - The DINOv2 backbone "results in slower processing speeds compared to ResNet-based methods"
      [author-acknowledged, §5].
    - Effectiveness "is tied to the choice of backbone", "less suited for coarser features"
      [author-acknowledged, §5].
    - Optimal transport is used "in its simplest form" [author-acknowledged, §5].
    - GPL-3.0 code. Prefer MegaLoc's MIT re-implementation if licence matters [reader-inferred].

#### [P7] BoQ: A Place is Worth a Bag of Learnable Queries
Ali-bey, Chaib-draa, Giguère | CVPR 2024 | arXiv:2405.07364 | code + weights: github.com/amaralibey/Bag-of-Queries (MIT) | read scope: full text (via WebFetch)
- WHY: Aggregate local features with learned global "queries" instead of clusters.
- HOW: A fixed bag of learnable query vectors (self-attention among the queries, then cross-attention
  to backbone tokens). Concatenated, projected and L2-normalised. Backbones are ResNet-50 or DINOv2-B
  (last 2 blocks tuned). Trained on GSV-Cities at 280 px, tested at 322 px.
- WHAT: DINOv2-BoQ: MSLS-val 93.8, Pitts30k 93.7, Nordland* 81.3, Nordland** 90.6,
  AmsterTime 63.0. ResNet-50 BoQ: SVOX-night 87.1 vs MixVPR 64.4 and EigenPlaces 58.9.
  **Relevance:** the strongest published night robustness among the heads we checked (SVOX-night).
  Night/dusk circuits are 5 of the 23 that appear (Saudi never appears).
  - Method weaknesses:
    - Struggles on AmsterTime's "decades-old historical imagery" [author-acknowledged, §4.3]. That is
      long-term change, which matters less for us because all our data is 2025.
    - About 66 h of training for ResNet-50 on GSV-Cities [author-acknowledged, §6]. No time is given
      for the DINOv2 variant, so expect the cost of fine-tuning on our frames to be non-trivial
      [reader-inferred].
    - The spatial layout of the encoder output is unused. The authors suggest re-ranking as future work
      [author-acknowledged, §5].

#### [P8] MegaLoc: One Retrieval to Place Them All
Berton, Masone | CVPR Workshops 2025 (official repo BibTeX; arXiv says "Tech Report") | arXiv:2502.17237 | code: github.com/gmberton/MegaLoc (MIT), `torch.hub.load("gmberton/MegaLoc","get_trained_model")` | read scope: full text (via WebFetch)
- WHY: A single retrieval model that works across VPR, landmark retrieval and visual-localisation
  tasks.
- HOW: DINOv2-B + SALAD (64 clusters × 256, plus a 256 global token), projected to 8,448-D. Trained
  jointly on GSV-Cities, MSLS, MegaScenes, ScanNet and SF-XL with multi-similarity loss per
  sub-batch, at 224 px training and 322 px inference. Last 4 blocks trained. About 228 M parameters.
- WHAT: Pitts30k 94.1, MSLS-val 91.0, Tokyo 24/7 96.5, Baidu 87.7, SF-XL night 52.8. Best or
  near-best on LaMAR.
  **Relevance:** the default zero-shot descriptor for our baseline (MIT licence, torch.hub, robust
  across domains). It was trained on external data, but only its pretrained weights are used, which
  the rules allow.
  - Method weaknesses:
    - Suboptimal in "very unusual natural environments, like forests or caves" (AnyLoc suggested)
      [author-acknowledged, §4]. A racetrack (tarmac, run-off, barriers, grandstands) lies between
      street and nature. Expect within-track aliasing on long straights [reader-inferred].
    - Fails where "database images do not cover properly the search area"
      [author-acknowledged, §3.2.4]. This is exactly our 5%-bin coverage holes (CONTEXT finding 5).
    - Training needs about 60 GB VRAM even with per-dataset backward [author-acknowledged, §2/3]. Our
      fine-tuning must be lighter: fewer unfrozen blocks or smaller batches [reader-inferred].

#### [P9] CricaVPR: Cross-image Correlation-aware Representation Learning for VPR
Lu et al. | CVPR 2024 | arXiv:2402.19231 | code: github.com/Lu-Feng/CricaVPR (MIT) | read scope: abstract_only
- WHY: Single-image descriptors ignore cross-image variation (viewpoint, illumination).
- HOW: Attention across the images in a batch, plus multi-scale convolution adapters on a frozen
  foundation model.
- WHAT: Reported SOTA at publication.
  - Method weaknesses: not assessed (read scope: abstract_only). **Relevance:** batch-level
    cross-image attention is a natural fit for the frames of one clip (a sequence = a "batch" of the
    same place-ish). That is `[reader-inferred]`.

#### [P10] SelaVPR (ICLR 2024, arXiv:2402.14505) and SelaVPR++ (IEEE T-PAMI 2025, arXiv:2502.16601)
Lu et al. | code: github.com/Lu-Feng/SelaVPR (MIT) | read scope: abstract_only
- WHY: Adapt frozen foundation models to VPR efficiently.
- HOW: Lightweight global and local adapters plus a mutual-nearest-neighbour local-feature loss give
  two-stage retrieval (global, then local re-rank). SelaVPR++ adds MultiConv adapters that need no
  backprop through the backbone, aimed at efficiency.
- WHAT: Parameter-efficient adaptation. On TRAIL's [P17] relative-cost scale (raw MegaLoc 0.2×,
  TRAIL 1×), SelaVPR's two-stage pipeline costs about 7.2×. That is our reading of TRAIL's timing
  table.
  - Method weaknesses: not assessed (read scope: abstract_only).

#### [P11] EffoVPR: Effective Foundation Model Utilization for VPR
Tzachor et al. | ICLR 2025 | arXiv:2405.18065 | read scope: abstract_only
- WHY: Foundation features are thought to be insufficient for VPR without fine-tuning.
- HOW: Uses self-attention-layer features of DINOv2 as a **zero-shot re-ranker**, and pools internal
  ViT layers for a compact global feature (down to 128-D).
- WHAT: Zero-shot re-ranking beats prior zero-shot methods and is competitive with supervised ones.
  - Method weaknesses: not assessed (read scope: abstract_only). **Relevance:** gives a zero-training
    re-ranker that reuses the same DINOv2 forward pass [reader-inferred].

#### [P12] Divide&Classify: Fine-Grained Classification for City-Wide VPR
Trivigno et al. | ICCV 2023 | arXiv:2307.08417 | read scope: abstract_only
- WHY: Retrieval over dense, city-wide databases is slow, and approximate NN search loses accuracy.
- HOW: VPR as classification, with a partitioning designed for fine-grained aliasing between
  neighbouring classes. It can be combined with retrieval.
- WHAT: Competitive accuracy. Combined with retrieval it is reported as more than 20× faster with
  higher recall.
  - Method weaknesses: not assessed (read scope: abstract_only). **Relevance:** a (track, bin)
    classifier as a fast first stage or prior on top of retrieval [reader-inferred].

#### [P13] The Overlooked Value of Test-time Reference Sets in VPR (Reference-Set Fine-Tuning, RSF)
arXiv:2510.03751 | ICCV 2025 Workshop (CrocoDL) | read scope: full text (via WebFetch)
- WHY: The reference (database) set is available at test time and carries the target domain.
- HOW: Fine-tunes a trained VPR model on the reference images themselves. Queries are synthesised
  with Kornia viewpoint and appearance augmentation. Positives and negatives are mined from reference
  poses. Triplet loss, learning rate 1e-7, 1-5 h on one A100 80 GB.
- WHAT: BoQ-DINOv2 Nordland 90.4→94.2, SVOX-night 97.1→98.8. SALAD Nordland 85.9→91.4. Average
  +2.0 to +2.3 R@1.
  **Relevance:** the closest published analogue to "fine-tune a generic VPR model on our training
  frames". It is direct evidence that in-domain adaptation of a strong DINOv2 VPR model gives several
  points of recall cheaply. We have true labels and real cross-lap pairs instead of augmentations.
  - Method weaknesses:
    - Requires that "the test-time reference set is available offline" plus compute to fine-tune
      [author-acknowledged, Intro]. Both hold for us.
    - Gains are small where the domain gap is small [author-acknowledged, §4.3].
    - "Only having viewpoint augmentations and no appearance augmentations is hurtful"
      [author-acknowledged, §4.4]. For us, cross-session pairs of the same place (different laps,
      sessions and lighting) replace synthetic appearance augmentation [reader-inferred].

#### [P14] Deep Visual Geo-localization Benchmark
Berton et al. | CVPR 2022 (oral) | arXiv:2204.03444 | code: github.com/gmberton/deep-visual-geo-localization-benchmark (MIT) | read scope: abstract_only
- WHY: Components of VG pipelines were never compared under one protocol.
- HOW: A modular framework (backbone, aggregation, mining, pre/post-processing, resizing).
- WHAT: Simple engineering choices matter. For example, downscaling images to 80% gives similar
  results at lower cost.
  - Method weaknesses: not assessed (read scope: abstract_only). **Relevance:** supports running
    descriptors at reduced resolution (e.g. 322-448 px short side from 1080p) [reader-inferred].

#### Newer 2025-2026 VPR SOTA candidates (titles and abstracts verified, not studied in depth)
- SuperPlace (arXiv:2506.13073, preprint): revives GeM and NetVLAD on foundation models, with
  cross-dataset label alignment.
- Focus on Local / FoL (arXiv:2504.09881, AAAI 2025): mines discriminative local regions for both
  retrieval and re-ranking. TRAIL [P17] uses it as an alternative backbone.
- DC-VLAQ (arXiv:2601.12729, preprint): fuses complementary foundation models (anchored in DINOv2
  space) with query-residual aggregation.
- Query-based adaptive aggregation for multi-dataset training (arXiv:2507.03831, ICRA 2026).
- Pair-VPR (arXiv:2410.06614, RA-L 2025): ViT pair classifier for re-ranking, with place-aware MIM
  pre-training.
- Method weaknesses for all: not assessed (read scope: abstract_only). As of the TRAIL paper
  (ECCV 2026), MegaLoc is still used as the default strong backbone. That suggests no
  clearly-dominant successor yet [reader-inferred].

### 2.2 Foundation features used for retrieval

#### [P15] DINOv2 (arXiv:2304.07193, Apache-2.0); DINOv3 (arXiv:2508.10104, custom "DINOv3 License"); SigLIP 2 (arXiv:2502.14786, Apache-2.0 via big_vision); CLIP (arXiv:2103.00020)
Read scope: abstract_only for all four.
- WHY / HOW: General-purpose visual features from self-supervised (DINO) or image-text (CLIP, SigLIP)
  pretraining. DINOv3 introduces *Gram anchoring* to stop dense features degrading in long training,
  plus resolution and size flexibility. SigLIP 2 adds self-distillation and masked prediction to
  improve dense and localisation features.
- WHAT: Every leading VPR head above (SALAD, BoQ, MegaLoc, AnyLoc, CricaVPR, SelaVPR) is built on
  **DINOv2**. The only DINOv3 VPR evidence found is TFA (arXiv:2609.25937, preprint;
  read scope: abstract_only). It is a **training-free, label-free aggregation** on frozen DINOv2/DINOv3.
  It reports +17.4 R@1 over AnyLoc on MSLS-val and +9.6 on SPED with DINOv2-B, and 91.5 R@1 on
  Pitts30k with DINOv2-G. DINOv3 appears only in its aerial/cross-view protocols. **No ground-level
  DINOv3-vs-DINOv2 VPR comparison was found**, so this is an open question and a cheap ablation for
  us. TFA is also a candidate drop-in replacement for AnyLoc-VLAD in the zero-training baseline.
  - Method weaknesses: not assessed (read scope: abstract_only).
  - Licence notes: the DINOv3 weights are under a bespoke Meta licence (LICENSE.md "DINOv3 License",
    updated 2025-08-19). Read it before use. DINOv2 is Apache-2.0.

### 2.3 Sequence-based VPR and route localisation (core for 5-15 s clips)

#### [P16] SeqSLAM: Visual route-based navigation for sunny summer days and stormy winter nights
Milford, Wyeth | ICRA 2012 | DOI 10.1109/ICRA.2012.6224623 (verified via Crossref) | read scope: metadata only
- WHY / HOW (from background knowledge, `[reader-inferred]`, not read in this session): Matches
  *sequences* of locally contrast-normalised low-resolution images against a route. It searches
  straight-line trajectories (assumed constant relative velocity) through the query-vs-database
  difference matrix.
- WHAT: The canonical sequence-matching baseline. [P19] and [P20] use it as a comparison and report
  its dependence on a homogeneous motion model.
  - Method weaknesses: not assessed (read scope: metadata only). **Relevance:** its line search is
    exactly our (f0, speed) search over a frame-vs-database similarity matrix.

#### [P17] TRAIL: Trajectory-Aware Visual Place Recognition against Unordered Databases
Kloepfer, Wenzel | ECCV 2026 (arXiv comment) | arXiv:2609.07373 | no code link found | read scope: full text (via WebFetch, first 100k of 125k chars)
- WHY: Sequence methods need *ordered* database sequences. Real maps are unordered image sets.
- HOW: A CRF with forward recursion (a discrete Bayes filter) over top-K candidate references from a
  VPR backbone (MegaLoc). The emission is an MLP on the descriptor product. The transition is a CNN
  over DINOv2 local-feature correlations between consecutive query/reference pairs, zeroed beyond
  75 m. A dustbin state covers "none of the candidates".
- WHAT: MSLS R@1/5/10 is 56.5/65.2/66.7 vs MegaLoc 55.1/58.0/58.3. Nordland 75.3/81.3/78.1 vs
  73.8/73.8/68.8. Gains grow with sequence length.
  - Method weaknesses:
    - Relies on "some light locality assumptions" [author-acknowledged, §3.2]. Classifies the closest
      reference rather than modelling position directly; the authors say modelling position directly
      "could yield smaller localization errors" [author-acknowledged, Conclusion].
    - About 5× the backbone cost by its own timing ratio. Cached local features need about 1.3× the
      storage of the raw images [author-acknowledged in tables; ratio computed by us].
    - Only street-level driving was evaluated [author-acknowledged, Conclusion].
    - For us the database is *already ordered and labelled* by fraction, so TRAIL's learned transition
      is unnecessary. A simple monotone-progress transition on the fraction axis should suffice
      [reader-inferred].

#### [P18] JIST: Joint Image and Sequence Training for Sequential VPR
Berton et al. | IEEE RA-L (DOI 10.1109/LRA.2023.3339058) | arXiv:2403.19787 | code: github.com/ga1i13o/JIST (MIT) | read scope: full text (via WebFetch)
- WHY: Sequence datasets are small. Single-image datasets are huge but have no sequences.
- HOW: A shared ResNet-18 trained with two losses: CosPlace/CosFace on SF-XL images and a triplet
  loss on MSLS sequences. **SeqGeM**, a learnable GeM pooled over time, gives an order-invariant
  sequence descriptor. Sequence length 5. 512-D or less.
- WHAT: MSLS R@1 90.6 vs SeqVLAD+PCA (R18) 85.5. 87.9 at 128-D. Trains in under 10 h on one GPU. On a
  Jetson Nano, about 276 ms per sequence. FAISS IVF-PQ is discussed for scale.
  - Method weaknesses:
    - The two losses "require different format of datasets" [author-acknowledged, §V]. We have both
      formats natively (frames and clips) [reader-inferred].
    - Being order-invariant, SeqGeM discards the direction of motion, which carries lap-position
      information on a one-way loop [reader-inferred].

#### [P19] Learning Sequential Descriptors for Sequence-based VPR (SeqVLAD)
Mereu et al. | IROS 2022 | arXiv:2207.03868 | code: github.com/vandal-vpr/vg-transformers | read scope: full text (via WebFetch)
- WHY: There was no taxonomy or fair benchmark of sequential descriptors.
- HOW: A taxonomy of fusion types. Late fusion: concatenation or pooling of per-frame descriptors.
  Intermediate fusion: FC, SeqNet's 1-D conv, and the new **SeqVLAD**. Early fusion: TimeSformer.
  Backbones from ResNet to CCT/ViT.
- WHAT: Oxford RobotCar R@1: SeqVLAD+PCA (CCT384) 93.3, NetVLAD+CAT 92.1, SeqSLAM-style sequence
  matching (HVPR 56.8, SeqMatchNet 51.9). Recall rises with sequence length (78.2 at 1 frame to 95.2
  at 15).
  - Method weaknesses:
    - Sequence matching "relies heavily on assumptions of homogeneity regarding the motion model"
      [author-acknowledged, §I]. F1 speed varies 3-4× within a lap (braking zones), so a
      constant-velocity line search must allow variable speed or use short windows
      [reader-inferred].
    - Transformers scale quadratically with resolution [author-acknowledged, §IV-B].

#### [P20] SeqNet (arXiv:2102.11603, RA-L 2021; code: oravus/seqNet, no licence detected) and SeqMatchNet (CoRL 2021, PMLR v164:429-443; code: oravus/SeqMatchNet, MIT)
Garg, Milford (+Vankadari) | read scope: abstract_only
- WHY: Combine learned sequence descriptors with sequence matching.
- HOW: SeqNet uses a 1-D temporal conv over single-image descriptors to build a shortlist, then
  re-ranks with sequence-matched single-image scores (hierarchical). SeqMatchNet trains single-image
  descriptors to be responsive to sequence matching, using a 2-D conv formulation of distance-matrix
  aggregation.
- WHAT: Gains on four benchmarks (per the authors).
  - Method weaknesses: not assessed (read scope: abstract_only).

#### [P21] Adapt-STformer: Flexible and Efficient Spatio-Temporal Transformer for Sequential VPR
arXiv:2510.04282 (preprint) | read scope: abstract_only
- WHY / HOW: A recurrent deformable transformer encoder fuses frames iteratively, so it supports
  variable sequence length with low latency and memory.
- WHAT: Up to +17% recall, 36% faster extraction and 35% less memory than the best comparable
  baseline (Nordland, Oxford, nuScenes). The v1 and v2 abstracts state the gain differently.
  - Method weaknesses: not assessed (read scope: abstract_only).

#### [P22] Visual Topometric Localization
Badino, Huber, Kanade | IEEE Intelligent Vehicles Symposium 2011 | publications.ri.cmu.edu/visual-topometric-localization | read scope: abstract (venue page)
- WHY: Long-term vehicle localisation without GPS or 3-D sensors.
- HOW: Drive the route once and store visual features per position. At runtime a **discrete Bayes
  filter** along the 1-D route fuses noisy matches over time.
- WHAT: 8.8 km route, mean error 2.7 m, worst isolated errors about 10 m.
  **Relevance:** the closest classical analogue to our setting (a fixed 1-D route, the same direction,
  dense labelled mapping run, and a 1-D state).
  - Method weaknesses: not assessed (read scope: abstract only).

#### [P23] Scalable Place Recognition Under Appearance Change for Autonomous Driving
Doan et al. | ICCV 2019 (oral) | arXiv:1908.00178 | read scope: full text (via WebFetch)
- WHY: Appearance change (weather, season) plus continuously growing maps.
- HOW: An **HMM** whose hidden states are database images on a road graph. The transition is a band
  of Gaussian-decaying weights over index distance up to W (tied to maximum speed). The emission is a
  diagonal likelihood exp(-d/σ) from the L nearest neighbours of a dense-SIFT VLAD descriptor.
  **Forward filtering**, MAP state, O(rK) per step.
- WHAT: About 4 ms per query. Oxford RobotCar Seq-6 mean error 19.3 m vs MapNet 26.3 m and VidLoc
  51.1 m. Map update in about 99 s vs 11-14 h for APR retraining.
  **Relevance:** a direct template for kNN votes → HMM over (track, fraction bin). It is also direct
  evidence that retrieval+HMM beats APR (MapNet, VidLoc) on driving data.
  - Method weaknesses:
    - The simple index-band edges "ignore complex trajectories (e.g., loops)" [author-acknowledged,
      §5.1]. Our lap is a loop, so the fraction must be treated as circular (wrap at the start/finish
      line) [reader-inferred].
    - Assumes all cameras "face a similar direction" [author-acknowledged, §2]. This holds for
      onboards.
    - Pose is inherited from the matched image, so error is bounded by database density
      [author-acknowledged, §6].

#### [P24] Probabilistic Appearance-Invariant Topometric Localization with New Place Awareness
Xu, Fischer, Sünderhauf, Milford | IEEE RA-L 2021 (DOI 10.1109/LRA.2021.3096745) | arXiv:2107.07707 | read scope: full text (via WebFetch)
- WHY: Earlier VPR+filter systems ignore odometry and cannot handle route deviations.
- HOW: A discrete HMM over map nodes plus an **off-map state**. The motion model uses 3-DoF odometry
  (Mahalanobis distance to the mapped segment). The measurement model is p ∝ exp(-λ‖z_q - z_r‖), with
  λ calibrated on the first query. The off-map likelihood is the k-th best match. Forward-backward
  smoothing.
- WHAT: Oxford RobotCar R@99%P 0.86-0.98 across dusk, night, rain and sun, vs 0.11-0.49 for an MCL
  baseline and about 0.0 single-image at night. About 100 ms per step on CPU.
  **Relevance:** the off-map state is our "coverage hole / unseen track" state. Odometry in the motion
  model is our VO-speed input from stream B. Forward-backward smoothing over a whole clip is exactly
  offline clip decoding.
  - Method weaknesses:
    - Single-traverse map with index-proximity edges [author-acknowledged, §III-A].
    - "Odometry is of especially poor quality on the night and dusk query traverses"
      [author-acknowledged, §IV-C].
    - Including the off-map state cost about 10% R@99%P on HF-Net night [author-acknowledged, §V-A].

#### [P25] Other verified route and sequence-filtering work (abstract_only; weaknesses not assessed)
- Sequence-Based Filtering for Visual Route-Based Navigation (Tomită et al., arXiv:2103.01994, IEEE
  Access DOI 10.1109/ACCESS.2022.3196389). Sequence filtering gains vary by base descriptor and cost
  more compute. Sequence length changes the curve.
- Improving VPR with Sequence-Matching Receptiveness Prediction (arXiv:2503.06840, IROS 2025).
  Sequence matching can **make results worse** in some situations. They learn per-frame when to trust
  it, tested with CosPlace, MixVPR, EigenPlaces and SALAD.
- Probabilistic VPR for Hierarchical Localization (Xu et al., arXiv:2105.03091, RA-L, DOI
  10.1109/LRA.2020.3040134). Puts retrieval into a Bayesian state-estimation formulation.
- Topometric AV localisation combining visual embeddings and feed-forward 3-D models
  (arXiv:2608.06021, preprint). A topometric particle filter plus FF3D metric refinement.

### 2.4 Re-ranking with local features and geometric verification

#### [P26] Matching stack: SuperPoint (arXiv:1712.07629, CVPRW 2018), SuperGlue (arXiv:1911.11763, CVPR 2020), LightGlue (arXiv:2306.13643, ICCV 2023; cvg/LightGlue Apache-2.0), RoMa (arXiv:2305.15404, CVPR 2024; MIT), MASt3R (arXiv:2406.09756; naver/mast3r **CC BY-NC-SA 4.0**), Patch-NetVLAD (arXiv:2103.01486, CVPR 2021; MIT), HF-Net/hloc (arXiv:1812.03506, CVPR 2019; Apache-2.0)
Read scope: abstract_only for all.
- WHY / HOW: Verify or re-rank retrieval candidates with local correspondences. The methods range
  from sparse (SuperPoint+LightGlue, adaptive and fast on easy pairs) to dense (RoMa uses frozen
  DINOv2 features plus a fine ConvNet; MASt3R casts matching in 3-D). Patch-NetVLAD does patch-level
  matching of NetVLAD residuals.
- WHAT: The standard second stage. Licence flags: MASt3R is non-commercial. The original SuperPoint
  and SuperGlue weights are distributed by Magic Leap under a licence the GitHub API reports as
  NOASSERTION (a non-SPDX licence), so check it.
  - Method weaknesses: not assessed (read scope: abstract_only).

#### [P27] To Match or Not to Match: Revisiting Image Matching for Reliable VPR
Sferrazza et al. | CVPR Workshops 2025 | arXiv:2504.06116 | code: github.com/FarInHeight/To-Match-or-Not-to-Match | read scope: abstract_only
- WHY: Modern global descriptors are strong, so does re-ranking still help?
- HOW: Studies when matching-based re-ranking helps. Uses inlier counts as a confidence estimate to
  decide adaptively whether to re-rank.
- WHAT: Re-ranking **can hurt** when the first retrieval is already strong. Inlier counts predict
  when it helps.
  - Method weaknesses: not assessed (read scope: abstract_only). **Relevance:** with near-duplicate
    train/val frames, first-stage retrieval may already be near-perfect. Spend matching compute only on
    low-confidence clips [reader-inferred].

### 2.5 Uncertainty of retrieval-based localisation

#### [P28] On the Estimation of Image-matching Uncertainty in VPR
Zaffar, Nan, Kooij | CVPR 2024 | arXiv:2404.00546 | read scope: full text (via WebFetch)
- WHY: Confident but wrong retrievals cause catastrophic localisation failures.
- HOW: Compares retrieval-based uncertainty (L2 to the top-1, PA-score), data-driven aleatoric
  uncertainty (BTL, STUN) and geometric verification (RANSAC inliers). Proposes **SUE**: a weighted
  Gaussian over the poses of the top-K references, with weights exp(-λ·d) and the covariance trace as
  uncertainty (K=10).
- WHAT: Average AUC-PR is 0.77 for SUE, 0.69 for L2, 0.28 for BTL and 0.54 for STUN. Geometric
  verification is best (0.87-0.93) but costs about 1.6 s/query, against about 1 ms for SUE.
  **Relevance:** the spatial spread of the top-K neighbours' (track, fraction) labels is a cheap,
  well-founded per-frame confidence. Use it as HMM emission weighting and as an open-set trigger.
  - Method weaknesses:
    - "SUE may underestimate the uncertainty if K is too small to retrieve aliased references"
      [author-acknowledged, §4.5].
    - Biased where some locations have many more references [author-acknowledged, §4.5]. Our
      coverage depth ranges from 0 to 370 clips per bin, so normalise votes per bin [reader-inferred].
- Also verified (abstract_only): "Through the Lens of Doubt" (arXiv:2510.13464). Three training-free
  confidence metrics from similarity-score statistics (distribution separation, ratio spread, ...).

### 2.6 Absolute pose regression vs retrieval; classification vs retrieval

#### [P29] Understanding the Limitations of CNN-based Absolute Camera Pose Regression
Sattler, Zhou, Pollefeys, Leal-Taixé | CVPR 2019 | arXiv:1903.07504 | read scope: abstract_only
- WHY: Explain what APR networks actually learn.
- HOW: A theoretical model plus experiments.
- WHAT: APR "is more closely related to pose approximation via image retrieval", and current
  approaches "do not consistently outperform a handcrafted image retrieval baseline".
  - Method weaknesses: not assessed (read scope: abstract_only). **Relevance:** directly argues
    against a pure "regress fraction from pixels" head as the main estimator. A regression head mostly
    interpolates training poses and cannot reach unseen lap bins any better than retrieval can
    [reader-inferred].

#### [P30] PlaNet (arXiv:1602.05314, ECCV 2016, DOI 10.1007/978-3-319-46484-8_3) and Revisiting IM2GPS in the Deep Learning Era (Vo, Jacobs, Hays, arXiv:1705.04838; venue not verified on the arXiv page)
Read scope: abstract_only.
- WHY / HOW: PlaNet treats geolocation as classification over adaptive cells. Vo et al. compare
  classification and retrieval, and do **kernel density estimation over the kNN neighbours'
  locations**.
- WHAT: Features trained with a *classification* loss work best *for retrieval* (kNN + KDE), with
  less training data.
  - Method weaknesses: not assessed (read scope: abstract_only). **Relevance:** supports training with
    a (track, bin) classification loss, then predicting by kNN retrieval with KDE over fraction. This
    is the same recipe as CosPlace [reader-inferred].

### 2.7 Day/night condition invariance (abstract_only; weaknesses not assessed)
- NocPlace (arXiv:2402.17159, preprint). Generative day→night translation plus self-distilled
  knowledge transfer. +7.6 R@1 Tokyo 24/7-night and +16.8 SVOX-night over EigenPlaces. It uses an
  **external** NightCities dataset to train the translator, so it is **banned for us** unless
  re-derived from our own frames.
- Similarity Min-Max (arXiv:2307.08779, ICCV 2023 oral). Zero-shot day-night adaptation by learned
  darkening plus a feature-similarity max. It needs no night data, so it is usable as augmentation
  with our own frames.
- Reported night numbers: BoQ SVOX-night 87.1 (ResNet-50) / BoQ-DINOv2 97.1 (in [P13]), MegaLoc SF-XL
  night 52.8, EigenPlaces SVOX-night 58.9.

### 2.8 Approximate nearest neighbour at scale
- Billion-scale similarity search with GPUs (FAISS) (Johnson, Douze, Jégou, arXiv:1702.08734; code
  facebookresearch/faiss, MIT). Read scope: abstract_only. Brute-force, IVF and PQ on GPU. A k-NN
  graph over 95 M images in 35 min. **Relevance:** 1-7 M × 512-D fp16 fits in A100 memory for exact
  (Flat) search, so ANN is optional at our scale [reader-inferred; see the §6 arithmetic].

### 2.9 Motorsport, racing and onboard video
- **VROOM: Visual Reconstruction over Onboard Multiview** (arXiv:2508.17172, preprint; code
  yajatyadav/vroom, MIT). Read scope: full text (via WebFetch). Uses 2023 Monaco GP onboards for all
  20 cars from F1 TV, at 1280×720 and 50 fps, downsampled to 512×144 at 24 fps. DROID-SLAM was
  abandoned. AnyCam "consistently failed to recover plausible camera trajectories". MonST3R on about
  5 s chunks, stitched together, worked best. **Masking the bottom half (the car body) worked best.**
  Weaknesses: no quantitative evaluation (qualitative only); "lowering the FPS too much (lower than
  12) would lead to terrible reconstruction"; the loop does not close; MonST3R memory limits
  [author-acknowledged, §3.2.3, §4.2]. **The only F1-onboard paper found.** It is about
  reconstruction, not retrieval.
- **RACECAR dataset** (arXiv:2306.03252, IROS 2023). Indy Autonomous Challenge cars at up to
  273 km/h, with camera, LiDAR and radar, and localisation benchmarks. Read scope: abstract_only.
  Not usable as data (external).
- **Enhancing State Estimator for Autonomous Racing** (arXiv:2308.07173, IEEE T-IV 2024). Read scope:
  title and metadata. Shows that real racing localisation relies on GNSS, LiDAR and multi-modal
  fusion rather than vision.
- **DeepRacing** (arXiv:2005.05178, preprint). An F1 video-game testbed for trajectory prediction.
  Not localisation. Read scope: abstract_only.
- **Gap:** no published work does visual place recognition or lap-position estimation from real F1
  (or any motorsport) onboard video. We checked WebSearch (2 queries) and arXiv
  (`abs:"Formula 1" AND abs:"video"`, `abs:"racing" AND abs:"onboard camera"`, which were
  rate-limited; see the log). Racing papers found use GNSS, LiDAR or game data.

---

## 3. Theme clusters

| Theme | Papers | Shared WHY | Divergent HOW | Relevance to us |
|---|---|---|---|---|
| T1 Foundation-model global descriptors | P5-P11, P15 | Robust retrieval under appearance change | Training-free VLAD (AnyLoc) vs fine-tuned heads (SALAD OT, BoQ queries, MegaLoc multi-dataset) vs adapters (Crica/Sela) | Day-1 baseline: MegaLoc / BoQ-DINOv2 / AnyLoc |
| T2 Classification-trained retrieval | P2, P3, P12, P30 | Avoid mining, scale to many places | Cell or heading classes, CosFace; kNN+KDE at test time | Natural fit for (track, fraction-bin) labels |
| T3 Sequence descriptors and sequence matching | P16-P21, P25 | One frame is ambiguous; sequences disambiguate | Line search (SeqSLAM), descriptor fusion (SeqVLAD, SeqGeM), learned CRF (TRAIL) | Clips are 250-750 frames: sequence evidence is abundant |
| T4 Probabilistic route localisation | P22-P24, P25 | Fuse noisy matches with a motion model along a route | Discrete Bayes / HMM, forward or forward-backward, off-map state | Our 1-D circular lap is the ideal case |
| T5 Verification / re-ranking | P26, P27, P11 | Precision for top-K | Sparse vs dense vs 3-D matching; adaptive re-rank | Only for low-confidence clips |
| T6 Uncertainty | P28 | Avoid confident failures | Retrieval stats vs learned vs GV vs pose spread (SUE) | Emission weights, open-set trigger |
| T7 APR limits | P29, P23 | Can a net regress pose? | Theory + experiments | Argues for retrieval as the main appearance path |
| T8 Night invariance | NocPlace, SimMinMax, BoQ | Night is the hardest condition | Generative translation vs darkening augmentation | 5 night/dusk circuits (Saudi absent); lower priority since all clips are qualifying |
| T9 Motorsport | VROOM, RACECAR, DeepRacing | Racing perception | Reconstruction, multimodal, game | No appearance-localisation precedent |

---

## 4. Quantitative evidence table (as reported by the authors; Recall@1 %, not re-measured)

| Method (backbone, dim) | Pitts30k | MSLS-val | MSLS-chal | Nordland | Night (set) | Tokyo 24/7 | Cost | Source |
|---|---|---|---|---|---|---|---|---|
| CosPlace (VGG16, 512) | 88.5 | 79.5* | – | – | – | 82.8 | ~1 day train, 7.5 GB | P2 T3 (*MSLS test as reported) |
| EigenPlaces (R50, 2048) | 94.1 | 89.1 | 67.4 (via P6) | 71.2 | 58.9 (SVOX) | 93.0 | – | P3 T3/4 |
| MixVPR (R50, 4096) | 91.5 (via P5) | 88.0 | 64.0 | 58.4 | 64.4 (SVOX, via P7) | – | – | P6, P7 |
| AnyLoc-VLAD (DINOv2-G, 49k→512) | 87.7 | 68.7 (P6 abl.) | 42.2 (P6 abl.) | 16.1 (P6 abl.) | 99.5 (Oxford day-night) | – | no training | P5, P6 T4 |
| SALAD (DINOv2-B, 8448) | – | 92.2 | 75.0 | 76.0 | – | – | 2.41 ms/img; 30 min train (3090) | P6 |
| BoQ (R50, 4096) | 92.4 | 91.1 | – | 69.5 / 83.1** | 87.1 (SVOX) | – | 66 h train (RTX 8000) | P7 |
| BoQ (DINOv2-B) | 93.7 | 93.8 | – | 81.3 / 90.6** | 97.1 (SVOX, in P13) | – | – | P7 T9, P13 |
| MegaLoc (DINOv2-B+SALAD, 8448) | 94.1 | 91.0 | – | – | 52.8 (SF-XL night) | 96.5 | ~60 GB train VRAM | P8 |
| BoQ-DINOv2 + RSF | – | – | – | 94.2 | 98.8 (SVOX) | – | 1-5 h on A100-80 | P13 |
| SALAD + RSF | – | – | – | 91.4 | 96.1 (SVOX) | – | 1-5 h on A100-80 | P13 |
| JIST (R18 seq, 512) | – | 90.6 (seq) | – | – | – | – | <10 h train | P18 |
| SeqVLAD+PCA (CCT384, seq 5) | – | 89.2 (seq) | – | – | – | – | – | P19 |
| TRAIL (MegaLoc, T=10) | – | 66.7 (MSLS A+B, R@T) | – | 78.1 (R@10) | – | – | ~5× backbone | P17 |
| Doan HMM (VLAD-SIFT) | – | – | – | – | RobotCar mean err 19.3 m vs MapNet 26.3 m | – | 4 ms/query | P23 |
| Xu topometric (HF-Net) | – | – | – | – | RobotCar night R@99%P 0.86 | – | 100 ms/step CPU | P24 |
| SUE uncertainty | – | – | – | – | AUC-PR 0.77 avg (L2 0.69) | – | ~1 ms | P28 |

Notes: Nordland splits differ between papers (* vs **), so numbers are comparable only within one
paper. MSLS-val vs MSLS-challenge also differ. None of these benchmarks resembles a racetrack. The
ordering among the top-4 DINOv2 methods is within a few points and domain-dependent: the 2026 ISPRS
and benthic evaluations found in WebSearch say the same, but were not verified in depth, so they are
not cited.

---

## 5. Research gaps (relative to our task)

G1. **No appearance-localisation work on motorsport onboard video.** Unknowns include aliasing
    statistics within a circuit, the effect of the static cockpit in frame, and broadcast-graphics
    overlays.
G2. **VPR benchmarks evaluate "nearest place within 25 m".** No benchmark checks continuous position
    along a known 1-D loop with sub-10 m precision, or clip span estimation. Our metric (fraction and
    span in metres, path after a similarity transform) is closer to topometric localisation
    (P22-P24) than to VPR recall.
G3. **Dense, same-route, labelled databases are the norm in teach-and-repeat** but rare in modern
    deep VPR evaluation. Modern descriptors (DINOv2 heads) have not been combined with route HMMs on
    dense video databases in the papers found. TRAIL is the closest, but it targets *unordered*
    databases.
G4. **DINOv3 / SigLIP 2 for ground-level VPR: no evaluation found.** DINOv3 appears only in TFA's
    (arXiv:2609.25937) aerial/cross-view protocols.
G5. **Open-set VPR (query from a place with no reference)** is handled only by off-map/dustbin states
    (P17, P24). There is no work on deciding *which unmapped route* the query belongs to. That needs
    geometry (stream C).
G6. **Coverage holes.** VPR assumes the database covers the query area. MegaLoc names
    under-coverage as a main failure (P8 §3.2.4).

---

## 6. Cross-domain transfers (method → our use)

| From | Transfer | Why it should transfer |
|---|---|---|
| SeqSLAM line search (P16) | Search over (f0, mean speed) lines in the frame × database-fraction similarity matrix, per track | A clip is 5-15 s on a fixed route, with speed known within ±8% from training statistics at the same lap position (CONTEXT finding 6) |
| Doan / Xu HMM (P23, P24) | Hidden state = (track, fraction bin of ~5 m). Transition = forward progress in [v_min·Δt, v_max·Δt] (a speed prior per bin from telemetry). Emission = exp(-λ·d) over the kNN of each frame. Forward-backward or Viterbi per clip; circular wrap | The training telemetry gives a *position-dependent speed prior*, a far stronger motion model than generic odometry |
| Off-map / dustbin state (P17, P24) | An "unknown track / uncovered bin" state with the likelihood of the k-th best match | Handles the 3 test-only circuits and coverage holes. Hands off to VO + map matching |
| SUE (P28) | Per-frame confidence = spread of the top-K neighbours' fractions (circular) and of their tracks | Down-weights aliased frames (long straights, tunnels, night) |
| CosPlace / IM2GPS (P2, P30) | Train with a CosFace classification loss over (track, 10-25 m bin) classes; predict by kNN + KDE | Labels are free and dense. Avoids mining |
| RSF (P13) | Fine-tune MegaLoc / BoQ on the training frames with real cross-lap positives | The domain gap from street view to racetrack is large. RSF shows gains grow with domain gap |
| VROOM masking (P-VROOM) | Mask the static car-body region before descriptor extraction | Cockpit pixels are identical across tracks and would dominate similarity |
| JIST SeqGeM (P18) | Clip-level or window-level descriptor for cheap track ID (20 seen + open-set) | Track ID needs only coarse, order-free evidence |

---

## 7. Concrete proposals for OUR task (A100 40 GB, ~2-3 weeks)

### Proposal A1 (primary, zero-training baseline in days 1-4): "MegaLoc kNN + lap-HMM decoding"
- **Database.** Decode training clips at reduced frame rate (for example 5 fps) and down-scale to
  322-448 px short side. Mask the static car-body band, height to be measured on frames; VROOM found
  the bottom half best. Dedupe frames shared by overlapping clips via (track, fraction) hashing, which
  is exact by CONTEXT finding 4.
  - Arithmetic `[reader-inferred]`: 6.7 M frames / 10 (50→5 fps) ≈ 0.67 M frames, fewer after dedup.
  - Descriptor: MegaLoc 8,448-D fp16 ≈ 16.9 KB/frame ≈ 11 GB. PCA-whitening to 1024-D ≈ 1.4 GB, so
    exact FAISS GPU Flat search fits in 40 GB.
  - Speed: DINOv2-B at 322 px reaches about 400 img/s at 2.4 ms each per P6 on a 3090. A100 batched
    throughput is likely higher (unmeasured). Extraction ≈ 0.67 M / 400 ≈ 30 min. **Video decoding
    will dominate**: 288 GB of 1080p H.264. Measure NVDEC or PyAV throughput first.
- **Query.** For each validation clip, sample frames at the same rate (40-75 frames) and take the
  top-K=50 neighbours for each frame. Emission over (track, bin) = Σ_k exp(-λ·d_k), normalised by
  per-bin database density (the SUE caveat).
- **Decoding.** For each of the 20 seen tracks, run a coarse Viterbi over 5 m bins with transition
  limited to [0.7, 1.3] × (telemetry median speed at that bin) × Δt (circular wrap inside the
  decoder). Pick the track with the max marginal likelihood. Then refine the start to sub-metre bins
  by a weighted median of the top-K neighbours' exact 50 Hz telemetry fractions, aligned along the
  decoded path. Output fraction(t) → fraction_start (unwrapped near start/finish), span, and the
  6 path points from the map polyline.
- **Targets (official metric, §0.1).** Seen-track ID ≥ 99.5% on grouped CV. Median start error
  ≤ 5 m (s_start ≥ 0.95). Fewer than 2% of clips with start error > 100 m (which gives s_start = 0).
  Span error ≤ 6 m (s_span ≥ 0.9). The organiser's 0.75 baseline (6.4 m / 9 m / 8.5%) is the bar to
  beat [reader-inferred thresholds].
- **Validation.** Grouped CV by recording (CONTEXT finding 4). Hold out entire laps. Evaluate with the
  official clip score (track gate × weighted s_start, s_span, s_path) and its components.
- **Expected failure modes.**
  1. Aliasing on long straights: fraction ambiguity along the straight. Partly resolved by the speed
     prior and the clip endpoints.
  2. Coverage holes: no emission mass, so the HMM bridges them only if the clip also sees covered
     bins.
  3. Night tracks with sparse lighting.
  4. Other cars filling the frame. This should be rare, since all clips are qualifying laps.
  5. The 3 test-only circuits (Dutch, Miami, São Paulo): they will be force-matched to a wrong seen
     track, which zeroes the clip, unless the open-set threshold triggers. They must then be assigned
     to one of exactly those 3 by stream C. Never predict Saudi.
  6. Possible broadcast overlays or camera-position differences between teams. Unknown until videos
     are inspected.
  7. Start/finish wrap: predicting 0.99 vs 0.01 gives a full-lap start error, since the score has no
     wrap.
- **Landing plan.**
  - Day 1-2: decode, mask, extract MegaLoc on a 10% subset of tracks; sanity-check top-1 fraction
    error on held-out laps.
  - Day 3-4: full DB, HMM decoder, first submission.
  - Day 5: threshold the open-set rule on held-out *tracks*. Leave-3-tracks-out simulates the 3
    test-only circuits. Tune for the clip-score trade-off: a false 'unseen' costs a seen clip, and a
    missed unseen costs that clip.
- **Fallback.** Per-frame majority vote over the top-K neighbours' (track, fraction), then a robust
  line fit fraction = f0 + s·t (RANSAC). No HMM.

### Proposal A2 (main improvement, week 2): in-domain fine-tuned descriptor
- Fine-tune DINOv2-B (last 2-4 blocks) + SALAD (MegaLoc init, MIT) or a BoQ head (MIT). Use a
  **multi-similarity** or CosFace loss with classes = (track, 10-25 m bin). Positives come from
  *different recordings or laps* at the same bin, so the model learns lighting, traffic and session
  invariance. Hard negatives: the same track ±50-200 m (along-track aliasing) and other tracks.
  Add darkening augmentation (Similarity-Min-Max-style, no external data) for night circuits.
- Feasibility `[reader-inferred]`: SALAD trains in about 30 min on GSV-Cities (560 k images) on a 3090.
  RSF takes 1-5 h on an A100. A few epochs over about 0.5 M of our frames at 224-322 px fit one
  A100-40 GB with batch 128-256 and the last-4-blocks fine-tuning used by MegaLoc and SALAD. MegaLoc's
  60 GB came from 6 sub-batches of 128, so use 1-2.
- Expected gain: from RSF (+2 to +5.5 R@1 on Nordland and SVOX-night with *synthetic* queries). Ours
  uses real cross-lap pairs and labels.
- Failure modes:
  - Overfitting to recording-specific cues (cars ahead, tyre marks, session lighting). Mitigate with
    grouped CV by recording, and positives required from different recordings.
  - Very few distinct recordings per track for low-count tracks (Austria 245 clips).
- Landing: swap the descriptor in A1 and keep the decoder. Fallback: A1's frozen MegaLoc. Ensemble
  frozen + fine-tuned similarities.

### Proposal A3 (cheap add-ons, as time permits)
- (a) **Clip-level track classifier.** JIST-style SeqGeM over frame descriptors, or a linear probe on
  mean-pooled DINOv2 CLS tokens, 20-way (seen circuits) plus open-set via max-softmax or energy. Use as a prior on the
  HMM track marginal. Under an hour of training.
- (b) **Adaptive geometric verification.** SuperPoint+LightGlue (check SuperPoint weight licence;
  DISK or ALIKED + LightGlue as an Apache-2.0 alternative), run only on clips whose SUE spread or
  HMM posterior entropy is high (P27's finding that re-ranking can hurt strong retrievals).
- (c) **Zero-cost ablations.** DINOv3 vs DINOv2 (gap G4; check the DINOv3 licence). AnyLoc-VLAD with
  a racetrack vocabulary built from our own training frames (no labels).
- Expected failure mode: little gain if first-stage retrieval is already near-saturated because of
  near-duplicate frames. Confirm with the CV before investing.

### Interfaces to other streams
- Stream B (VO): span and speed. Replaces the telemetry speed prior in the HMM transition for coverage
  holes and unseen tracks.
- Stream C (geometry-to-map): sole localiser (and 3-way track ID) for the 3 test-only circuits (Dutch, Miami, São Paulo) and long coverage holes.
  Triggered by A1's open-set state.
- Stream E (data structure): near-duplicate detection is a special case of A1 (distance ≈ 0 →
  inherit label). Grouped CV is required for honest threshold tuning.

---

## 8. Claims in this document that are reader-inferred (not shown by any cited paper)

1. That validation frames will have near-duplicate neighbours in the training database. This is
   plausible from CONTEXT finding 4 but unverified until the videos are on disk.
2. That SALAD's dustbin or explicit masking will suppress the static car body, and that the body would
   otherwise dominate similarity.
3. That retrieval will beat a direct fraction-regression head on our data. Extrapolated from
   Sattler 2019 and Doan 2019 (APR on street/driving data), not tested on racetracks.
4. That frozen street-view VPR models (MegaLoc, BoQ) will transfer usefully to racetrack imagery
   without fine-tuning. No racetrack evaluation exists.
5. That in-domain fine-tuning with real cross-lap positives will gain more than RSF's +2-5 R@1.
6. All compute and memory estimates in §7: descriptor storage, extraction throughput on an A100, and
   fine-tuning batch fitting in 40 GB. Video-decoding cost is unmeasured.
7. That a position-dependent speed prior from training telemetry (±8% median relative std) makes a
   better HMM transition than generic odometry.
8. That SeqGeM's order invariance loses useful lap-direction information.
9. That CosPlace-style spatially separated groups would remove the useful along-track hard negatives on
   a 1-D loop.
10. That the 3 test-only circuits can be detected as open-set by retrieval confidence thresholds.
    Leave-one-track-out CV is needed to check this.
11. That re-ranking adds little when first-stage retrieval is near-saturated (extrapolated from P27).
12. That night circuits will be the hardest cases. This follows from benchmark night numbers. Since
    all clips are qualifying laps filmed at the same time of day per circuit, this is now *less*
    likely.
13. The metric-derived targets in §0.1 and A1 (≤ 5 m start, ≤ 6 m span, ≥ 99.5% track): our
    arithmetic on the published formula, not evidence from any paper.

## 9. External-data flags
- MegaLoc, BoQ, SALAD, CosPlace, EigenPlaces, MixVPR, JIST: use **pretrained weights only** (trained
  on GSV-Cities, MSLS, SF-XL and others). This is allowed as "pretrained models". Re-training them on
  their original datasets would be external data and is not allowed.
- NocPlace: requires the external NightCities dataset to train its translator, so it is **not
  allowed**. Only the idea (night-style augmentation) is reusable with our own frames.
- RACECAR, DeepRacing: datasets/simulators, so they are **not allowed** as data.
- Everything in Proposals A1-A3 uses only competition data plus pretrained weights.

## 10. Licence summary of candidate weights/code (GitHub API, 2026-11-30)
MIT: MegaLoc, BoQ, CosPlace, EigenPlaces, CricaVPR, SelaVPR, JIST, SeqMatchNet, Patch-NetVLAD, RoMa,
FAISS, NetVLAD, VROOM, DVG benchmark.
Apache-2.0: DINOv2, LightGlue, hloc, big_vision (SigLIP).
BSD-3: AnyLoc.
**GPL-3.0: SALAD.**
**CC BY-NC-SA 4.0: MASt3R.**
**Custom: DINOv3 License; SuperPoint/SuperGlue (Magic Leap, NOASSERTION).**
No licence detected: MixVPR, seqNet.
