# Stream D: Learning formulation and backbones for clip-level F1 onboard localisation

Date: 2026-11-30. Stream D of 5. Read together with `CONTEXT.md`.
Files: `D_search_log.json` (queries, counts, verification records, read scope), `D_references.bib` (47 verified entries; arXiv BibTeX).

**Contents:** 0. Bottom line · 1. Search log summary · 2. Per-paper WHY / HOW / WHAT · 3. Theme clusters · 4. Quantitative evidence table · 5. Compute arithmetic · 6. Learning formulation (design notes) · 7. Gaps · 8. Cross-domain transfers · 9. Proposals · 10. Reader-inferred claims

Evidence labels used throughout:
- **[P]** peer-reviewed venue (stated on the arXiv page). **[pre]** preprint or technical report. **[gray]** vendor docs, README or model card.
- **[RI]** reader-inferred: our own inference, untested. Every [RI] claim is also listed in Section 10.
- **[AA, loc]** author-acknowledged weakness, with a locator into the paper.
- Read scope per paper: `full_text`, `sections(...)` or `abstract_only`. Method weaknesses are given only for papers whose text was read.

---

## 0. Bottom line (for the team)

1. **Precompute frozen per-frame embeddings; do not fine-tune end-to-end first.** The cost is decoding and I/O, not the ViT (see Section 5).
   - Decoding all ~11.2 M frames (train plus validation) costs about 1-2 A100-hours on NVDEC (A100 has 5 NVDEC engines). This is an estimate.
   - A ViT-L/16 at 384 px on 5 fps of the full corpus (1.1 M frames) costs about 2 A100-hours. This is scaled from a measured 514 im/s at 224 px.
   - Pooled 1024-d fp16 vectors take 2 KB per frame, so 22 GB for every frame at 50 fps.
2. **Use separate encoders for appearance and motion.** In matched frozen-probe tables:
   - Image encoders (DINOv2/v3, SigLIP2, PE-core) are as good as or better than video encoders on appearance tasks (K400, ImageNet, COIN).
   - Video SSL encoders (V-JEPA 2/2.1) lead by 20+ points on the motion benchmark SSv2 (V-JEPA 2 Table 4; DINOv3 Table 6).
   - Position along the lap (fraction) is an appearance and place-recognition problem. Span and path shape are ego-motion problems. [RI]
3. **Do not regress fraction directly; classify it.** Predict fraction per frame as a classification over ~1,000 circular bins. Use wrap-around Gaussian ("HL-Gauss" / circular-smooth) soft labels, ideally jointly over (track × bin) cells. Then decode the clip with a constraint that position increases monotonically with travelled distance.
   - Evidence: classification with neighbourhood-aware soft labels beat regression on 13 of 16 backbones for angle estimation (2603.25351). HL-Gauss beat MSE and two-hot (2403.03950). Geo-cell classification is the standard in geolocation (PlaNet, CityGuessr).
   - sin/cos or von Mises regression is unimodal: it averages two look-alike straights into a wrong midpoint. [RI]
4. **The scored targets are deterministic functions of (track, fraction(t)).** Per-frame telemetry gives dense labels: 6.7 M frames with fraction, speed and yaw rate, versus 15 k clip labels. Use them as multi-task targets with uncertainty weighting (Kendall et al. 2018).
   - Path points are a map lookup at the predicted fractions. Span is the integral of speed divided by lap length.
5. **Run a kNN retrieval baseline before any absolute-pose-style regression head.** Sattler et al. (CVPR 2019) show that pose regression behaves like retrieval and never consistently beat a retrieval baseline. Train and validation clips likely share source recordings, so retrieval may be very strong. [RI]
6. **Two structural risks the literature does not solve:**
   - Lap-position coverage holes: 1-5 bins of 5% per track have no training clip, and neither classifiers nor retrieval can produce positions never seen.
   - Four unseen tracks.

   Both need the motion (VO) plus map-geometry route of streams B and C. The learning stream should provide calibrated speed and yaw-rate heads plus an open-set score (max logit; Vaze et al. ICLR 2022).
7. **Validate with grouped (recording/lap) CV and with leave-tracks-out CV.** The second simulates the four unseen circuits for the motion heads and for calibrating the open-set threshold.

---

## 1. Search log summary

Full detail is in `D_search_log.json`.

**arXiv API searches** (`paper_search.py`, field syntax, from 2012-01, 20 results each):
- 9 of 30 planned queries succeeded:
  - V-JEPA (20), VideoMAE dual masking (1), InternVideo2 (11), VideoPrism (7), DINOv3 (20), SigLIP 2 (20), Perception Encoder video (7), parameter-efficient video from image models (7), video geolocalization (3).
- From query 10 on, the arXiv export API returned **HTTP 429** (rate limit shared with the 4 parallel streams).
  - We retried with 45 s back-off ×3, then stopped. We did not bypass the limit.
  - These 21 queries are logged as `rate_limited_HTTP_429` with 0 results. They are not true zero-hit queries.
- Coverage gap closed by:
  - 8 WebSearch queries: V-JEPA 2.1; video geolocalisation; NVDEC/torchcodec throughput; A100 NVDEC count; ViT-L A100 throughput; decoder library comparison; circular regression; frozen-DINOv2 sequence VPR.
  - Targeted verification of 48 seed or known arXiv ids through `arxiv.org/abs/<id>` (title and date read from the page).
  - One guessed id (2002.10715) resolved to an unrelated maths paper and was dropped.

**Verification and BibTeX:**
- 47 arXiv papers verified on their abs pages, with BibTeX from `arxiv.org/bibtex/<id>`.
- Prokudin et al. was also verified on CVF open access (ECCV 2018).
- Gray sources were opened: NVDEC application note (SDK 13.0/13.1), NVIDIA A100 developer blog, the vjepa2 README, and HF model-card licences via `huggingface.co/api/models`.

**Read scope:**
- Full text: CityGuessr, Sattler APR, AIM, VideoMAE, TWLV-I.
- Main sections (≥100 k characters of HTML): V-JEPA 2, V-JEPA 2.1, DINOv3, VidTAG, HL-Gauss ("Stop Regressing"), Vaze OSR, logit adjustment, Perception Encoder.
- Throughput tables only: Hiera.
- Abstract only: everything else.

**Dropped as unverifiable or unopened:**
- A 2026 LoWi workshop paper (search snippet only).
- QuickVideo and the decoder benchmark repo (the repo's certificate had expired).
- Biternion nets, DEX, MDN (Bishop 1994) and Umeyama (1991). These are named only as background, without citation.

---

## 2. Per-paper WHY / HOW / WHAT (37 verified papers in 33 entries; 14 read beyond the abstract)

Format follows deep-research Three-Way Scan. Licences for weights come from HF model cards [gray].

### A. Video and image foundation encoders

#### A1. V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning
Assran et al., 2025, arXiv 2506.09985 [pre]. Code: github.com/facebookresearch/vjepa2 (MIT; some files Apache-2.0).
- **Weights** [gray]:
  - ViT-L/16 256 (300 M, HF licence MIT), ViT-H, ViT-g/16 256, ViT-g/16 384 (HF licence Apache-2.0).
- **Read scope:** sections (Sec. 1-5, Table 4).
- **WHY:** Self-supervised video features that support understanding (motion and appearance), prediction and planning without text supervision.
- **HOW:**
  - Mask-denoising feature prediction in latent space (JEPA) on VideoMix22M (>1 M h of video plus images).
  - ViT-L to ViT-g with 2×16×16 tubelets and 3D-RoPE.
  - Progressive resolution: 16 frames at 256 px during warm-up and constant phases, then a cooldown to 64 frames at 384 px. This gives an 8.4× GPU-time saving versus about 60 GPU-years at full resolution.
  - Evaluation uses a **frozen encoder plus a 4-block attentive probe** (cross-attention to a learned query) and multi-clip × multi-crop logit averaging.
- **WHAT (frozen probe, Table 4, same protocol):**
  - SSv2: ViT-L 73.7, ViT-g 75.3, ViT-g384 77.3. Compare DINOv2 50.7, SigLIP2 49.9, PE-core-G 55.4.
  - Diving-48: ViT-L 89.0. Compare DINOv2 82.5 and SigLIP2 75.3.
  - Image encoders lead on appearance: K400 (PE-core-G 88.5 vs ViT-g 86.6), COIN and IN1K (88.0 SigLIP2 vs 84.6).
  - No gain beyond 64 frames.
- **Method weaknesses:**
  - [AA, Sec. 5] Baselines "are trained on different data … not directly comparable". Only system-level comparison is valid.
  - [AA, Sec. 2.4] "did not observe any further improvement beyond 64 frames". The benchmarks are short actions, so this says little about 5-15 s driving clips. The extrapolation is [RI].
  - [RI] "Motion understanding" is measured on object and hand actions (SSv2). It has not been shown that frozen V-JEPA features encode camera ego-motion magnitude (speed) and yaw rate.
- **Aspects checked:**
  - Matched-protocol baselines: found (Table 4).
  - Ablations (data, scale, resolution): found.
  - Seed variance: none found in read sections.
  - Compute reporting: found (GPU-years estimate).

#### A2. V-JEPA 2.1: Unlocking Dense Features in Video Self-Supervised Learning
Mur-Labadia et al., 2026, arXiv 2603.14482 [pre; paper licence CC BY-NC-ND 4.0].
- **Weights** (via PyTorch Hub) [gray]: ViT-B 80 M, ViT-L 300 M, ViT-g 1 B, ViT-G 2 B, all at 384.
- **Read scope:** sections (first ~100 k characters).
- **WHY:** V-JEPA 2's patch features were poor for dense tasks; the authors want dense and global quality in one encoder.
- **HOW:**
  - Dense predictive loss on visible and masked tokens.
  - Deep self-supervision on intermediate layers.
  - Joint image and video tokenizers.
  - Cooldown on 64 frames at 384 px and images at 512 px.
  - ViT-L and ViT-B are distilled from larger models.
- **WHAT:**
  - Dense frozen features jump relative to V-JEPA 2 ViT-g: NYUv2 depth RMSE 0.642 → 0.350 (ViT-g) / 0.307 (ViT-G); Cityscapes mIoU 45.9 → 71.8 / 73.5.
  - Global frozen features stay level: SSv2 76.9 (g) / 77.7 (G); K400 87.0 / 87.7.
  - Still behind DINOv3-7B on semantic segmentation (ADE20K 47.9 vs 55.9).
  - Navigation planning on Tartan Drive: ATE 5.687, the best reported in the paper.
- **Method weaknesses:**
  - [AA, Sec. 3.5] "Performance on ADE20K and Cityscapes remains slightly behind the best image encoders". The authors attribute this to fewer cluttered scenes in pretraining data.
  - [AA, Sec. 3.2] ViT-g 2.1 is "comparable to V-JEPA 2" on global tasks. The gain is in dense features only.
  - [RI] No camera-pose or odometry regression benchmark appears in the read sections, so transfer to speed and yaw rate is untested.
- **Aspects checked:**
  - Matched baselines: found (SigLIP2, PE "same protocol"; DINOv3 "literature").
  - Ablations: found (Sec. 2.3.1).
  - Variance: not checked.

#### A3. DINOv3
Siméoni et al., 2025, arXiv 2508.10104 [pre].
- **Weights:** ViT-7B teacher; distilled ViT-S/S+/B/L/H+ and ConvNeXt. HF licence "other" (DINOv3 License), gated manual [gray].
- **Read scope:** sections (~0-200 k characters; conclusion not read).
- **WHY:** Scale SSL image features without dense-feature degradation over long training.
- **HOW:**
  - DINO/iBOT-style SSL at 7B with Gram anchoring.
  - High-resolution adaptation with global crops of 512/768.
  - Distillation into smaller students; RoPE positions.
- **WHAT:**
  - Best frozen dense features: ADE20K 55.9, NYUv2 0.309.
  - Instance retrieval: +10.8 points (Met) and +7.6 (AmsterTime) over DINOv2.
  - 3D correspondence: NAVI 64.4; the distilled ViT-L reaches 62.3.
  - Video attentive probe (Table 6): SSv2 70.1 / K400 87.8, comparable to SigLIP2 (68.8 / 86.9) and PE-core (69.0 / 87.9). V-JEPA 2-g leads SSv2 with 73.8.
  - In this probe, TTA (3 spatial × 2 temporal crops) adds 0.4-1.4 points.
  - Pre-training the 7B cost ~61 k H100 h.
- **Method weaknesses:**
  - [AA, Sec. 6, Table 3 discussion] The ADE20K linear probe (55.9) trails the 63.0 state of the art.
  - [AA, video section] Differences between models are "less visible" on video classification.
  - [RI] Instance-retrieval gains on landmarks (Met, AmsterTime) are the closest proxy we have for "same place, different lap" recognition on a circuit. Transfer to track-side signage at motorsport speeds is untested.
- **Aspects checked:**
  - Baselines: found.
  - Ablations: found.
  - Seeds: not checked.
  - Compute and CO2: found.

#### A4. SigLIP 2
Tschannen et al., 2025, arXiv 2502.14786 [pre]. Weights Apache-2.0 [gray].
- **Read scope:** abstract_only.
- **WHY / HOW:** Multilingual image-text sigmoid-loss encoder. Adds captioning, self-distillation, masked prediction and data curation; NaFlex variants keep the native aspect ratio.
- **WHAT:** Better dense features and localisation than SigLIP. External frozen comparisons: SSv2 49.9 and K400 87.3 under the V-JEPA 2 protocol.
- **Method weaknesses:** not assessed (read scope: abstract_only).

#### A5. Perception Encoder: The best visual embeddings are not at the output of the network
Bolya et al., 2025, arXiv 2504.13181 [pre]. PE-Core-L14-336 weights Apache-2.0 [gray].
- **Read scope:** sections (0-100 k characters).
- **WHY:** Contrastive VL pretraining alone can yield general features.
- **HOW:**
  - Scaled CLIP-style training (PE-core B/L/G at 224/336/448).
  - The best features for spatial and language tasks lie in intermediate layers; alignment tuning produces PE-lang and PE-spatial.
  - Video is handled by averaging 8 frame embeddings.
- **WHAT:** PE-core-G zero-shot K400 76.9 with 8 frames at 448 px. Intermediate layers are best for spatial tasks.
- **Method weaknesses:**
  - [RI] Frame-average pooling discards temporal order. That is fine for a track or place ID, useless for motion.
  - Limitations section not in the read portion: not assessed beyond this.

#### A6. VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training
Tong et al., NeurIPS 2022 [P], arXiv 2203.12602. Weights CC-BY-NC-4.0 (MCG-NJU/videomae-large) [gray].
- **Read scope:** full_text.
- **WHY:** Video SSL that works with small data.
- **HOW:** Tube masking at 90-95%, ViT, MAE reconstruction. Fine-tuning uses layer-wise LR decay 0.75 (0.7 for small datasets) and drop-path 0.1-0.2.
- **WHAT:**
  - **Data efficiency:** in-domain SSL on HMDB51 (3.5 k clips) gives 62.6% vs 18.0% from scratch; UCF101 (9.5 k) gives 91.3% vs 51.4%.
  - "Data quality is more important than quantity" under domain shift: 42 k in-domain videos ≈ 240 k K400 videos for SSv2.
- **Method weaknesses:**
  - [AA, Sec. 9] With an extreme masking ratio, "tokens containing the small motion might all be masked". Small-object motion is hard to capture.
  - [AA, Future work] RGB only.
  - [RI] Small-data in-domain pretraining needed 3,200-4,800 epochs. At our scale (62 h of video) that is not affordable in 2-3 weeks of A100 time.
- **Aspects checked:**
  - Baselines: found.
  - Ablations (mask ratio, data): found.
  - Seeds: none found.

#### A7. VideoMAE V2: Scaling Video Masked Autoencoders with Dual Masking
Wang et al., CVPR 2023 [P], arXiv 2303.16727. Weights CC-BY-NC-4.0 (VideoMAEv2-giant) [gray].
- **Read scope:** abstract_only.
- **WHY / HOW:** Billion-parameter video MAE via dual (encoder plus decoder) masking and progressive post-pre-training on labelled mixtures.
- **WHAT:** Reported elsewhere under frozen probes: SSv2 56.1, K400 82.8 (V-JEPA 2 Table 4, literature numbers).
- **Method weaknesses:** not assessed (read scope: abstract_only).

#### A8. InternVideo2: Scaling Foundation Models for Multimodal Video Understanding
Wang et al., ECCV 2024 [P], arXiv 2403.15377. HF weights Apache-2.0, gated [gray].
- **Read scope:** abstract_only.
- **HOW:** Progressive masked modelling, then video-text contrastive learning, then next-token prediction; up to 6B parameters.
- **WHAT:**
  - Under the V-JEPA 2 protocol, InternVideo2-1B: SSv2 69.7, K400 89.4 (Table 4).
  - TWLV-I reports InternVideo2-g as best on linear K400 (81.8).
- **Method weaknesses:** not assessed (read scope: abstract_only).
- **InternVideo2.5** (arXiv 2501.12386, [pre]) is an MLLM extension (long context, token compression). It is not an encoder upgrade relevant to us; abstract only.

#### A9. VideoPrism: A Foundational Visual Encoder for Video Understanding
Zhao et al., ICML 2024 [P], arXiv 2402.13217. Weights Apache-2.0 (JAX) [gray].
- **Read scope:** abstract_only.
- **HOW:** Global-local distillation plus token shuffling on 36 M captioned and 582 M noisy-text clips.
- **WHAT:** Frozen probe (literature numbers in V-JEPA 2 Table 4): SSv2 68.5, Diving-48 71.3, K400 87.6.
- **Method weaknesses:** not assessed. The JAX-only release adds engineering friction [RI].

#### A10. TWLV-I: Analysis and Insights from Holistic Evaluation on Video Foundation Models
Lee et al., 2024, arXiv 2408.11318 [pre, tech report].
- **Read scope:** full_text.
- **WHY:** Separate appearance and motion competence of video foundation models (FMs).
- **HOW:** Linear, attentive and kNN probes at matched ViT-B/L scale on K400 (appearance), SSv2 and Diving-48 (motion).
- **WHAT:**
  - Image encoder DFN lags on motion: Diving-48 linear 26.3 vs 46.4 for TWLV-I-L.
  - UMT and InternVideo2 cannot tell forward from reversed "moving something up".
  - **Averaging clip embeddings hurts motion-heavy content** (kNN).
- **Method weaknesses:**
  - [AA, Sec. 3] Only ViT-B and ViT-L were evaluated; multi-clip aggregation is left open.
  - [AA, Sec. 2.2.2] Weaker kNN than InternVideo2 and V-JEPA.
  - [RI] Probe frame counts were fixed at 16, so there is no evidence on the temporal sampling we need.
- **Aspects checked:**
  - Matched baselines: found.
  - Seeds: none found.

#### A11. Hiera (compute reference only)
Ryali et al., ICML 2023 [P], arXiv 2306.00989.
- **Read scope:** sections (throughput tables).
- **WHAT:** A100-40GB, fp16, PyTorch 1.12, **no FlashAttention**, best batch size:
  - Images: ViT-B/16 1,448 im/s; ViT-L/16 514 im/s; ViT-H 205 im/s.
  - Video (16×224 clips): ViT-L 17.8 clip/s; ViT-H 11.3 clip/s; Hiera-L 40.8 clip/s.
- **Method weaknesses:** not assessed (only tables read).

### B. Adapting image and video models (what to freeze and what to tune)

#### B1. AIM: Adapting Image Models for Efficient Video Action Recognition
Yang et al., ICLR 2023 [P], arXiv 2302.03024.
- **Read scope:** full_text.
- **WHY:** Full video fine-tuning of big image models is costly.
- **HOW:** Frozen CLIP ViT with spatial, temporal and joint bottleneck adapters (ratio 0.25). The frozen spatial attention is reused along time.
- **WHAT:**
  - K400 87.5 with 38 M tunable parameters (ViT-L/14, 32 frames).
  - On SSv2 with IN-21K ViT-B: 62.0 with 14.3 M tunable vs 59.5 for full fine-tuning of TimeSformer.
  - **Low data: at 1% of K400 the adapter beats a fully fine-tuned TimeSformer by 8.9 points.** The gap widens as data shrinks.
  - Memory −30-50%, training time −25-42%.
- **Method weaknesses:**
  - [AA, Conclusion] Reusing spatial attention for time "might not be strong enough for temporally challenging videos".
  - [AA, Sec. 4.2.2] AIM falls behind fully fine-tuned video models on SSv2.
- **Aspects checked:**
  - Baselines: found.
  - Data-fraction ablation: found.
  - Seeds: none found.

#### B2. Frozen CLIP Models are Efficient Video Learners (EVL)
Lin et al., ECCV 2022 [P], arXiv 2208.03550.
- **Read scope:** abstract_only.
- **HOW:** Frozen CLIP frame features, read by a light Transformer decoder with a learned query over multi-layer features plus local temporal modules.
- **WHAT:** Frozen-backbone video recognition with a small trainable head. This is the template for "precomputed frame features + temporal head".
- **Method weaknesses:** not assessed.

#### B3. ST-Adapter: Parameter-Efficient Image-to-Video Transfer Learning
Pan et al., NeurIPS 2022 [P], arXiv 2206.13559.
- **Read scope:** abstract_only.
- **HOW:** Depth-wise 3D-conv adapters inside a frozen image ViT.
- **Method weaknesses:** not assessed.

#### B4. LoRA: Low-Rank Adaptation of Large Language Models
Hu et al., 2021, arXiv 2106.09685 [pre; widely used].
- **Read scope:** abstract_only.
- **HOW:** Low-rank updates on frozen weights; no inference latency once merged.
- **Method weaknesses:** not assessed. Evidence is NLP-only in the abstract [RI].

#### B5. TimeSformer / ViViT
Bertasius et al., ICML 2021 [P], arXiv 2102.05095 / Arnab et al., ICCV 2021 [P], arXiv 2103.15691.
- **Read scope:** abstract_only.
- **HOW:** Divided or factorised space-time attention on top of image-pretrained ViTs. ViViT reports regularisation tricks that make it trainable on small datasets.
- **WHAT:** Superseded as backbones by the encoders above. Their factorised designs are the natural temporal head over cached frame tokens [RI].
- **Method weaknesses:** not assessed.

### C. Geolocalisation, place recognition and pose regression

#### C1. CityGuessr: City-Level Video Geo-Localization on a Global Scale
Kulkarni et al., ECCV 2024 [P], arXiv 2411.06344. Code: per paper.
- **Read scope:** full_text.
- **WHY:** No worldwide video geolocalisation benchmark existed.
- **HOW:**
  - VideoMAE ViT-S (K400 init), fine-tuned on 15 frames at 224.
  - Four hierarchical classification heads (city, state, country, continent) with self-cross attention.
  - Auxiliary soft scene labels and alignment to CLIP text labels.
  - Trained 10 epochs on one RTX A6000.
- **WHAT:**
  - 68,269 videos, 166 cities, 54.6 k for training.
  - City top-1: **video 64.5 vs single-frame image 55.8** (same family); full model 69.6. Auxiliary scene labels add +3.4, text alignment +1.7.
- **Method weaknesses:**
  - [AA, Sec. 5.7 / Sec. 2] No retrieval-based or prior worldwide-video baselines; comparisons are adapted baselines.
  - [AA, Sec. 14.1-14.2] Failures on videos without distinctive features; more errors at fine levels.
  - [RI] We found no frame-count, resolution or frozen-vs-fine-tuned ablation. Checked: Sec. 4-5 and supplementary Sec. 11-14 as rendered in HTML. The paper therefore cannot tell us how many frames or what resolution we need.
- **Aspects checked:**
  - Baselines: found.
  - Ablations (auxiliary heads): found.
  - Seed variance: none found.

#### C2. VidTAG: Temporally Aligned Video to GPS Geolocalization with Denoising Sequence Prediction at a Global Scale
Kulkarni et al., CVPR 2026 [P per arXiv comment], arXiv 2604.12159.
- **Read scope:** sections (0-100 k characters; Appendix L not read).
- **WHY:** Frame-wise geolocation is jittery and can jump between continents; CityGuessr gives one label per video.
- **HOW:**
  - Concatenated CLIP and DINOv2 CLS frame embeddings feed a temporal Transformer (TempGeo).
  - Frames are retrieved against a **GPS gallery** encoded by a GeoCLIP location encoder with random Fourier features.
  - "GeoRefiner" is trained to denoise corrupted GPS sequences (shifts, collapses, jitter), then a second retrieval is run.
- **WHAT:**
  - MSLS accuracy within 1 km: 41.0% vs 22.5% for fine-tuned GeoCLIP.
  - CityGuessr68k city accuracy: 94.9 vs 69.6.
  - **CLIP+DINOv2 40.1% vs CLIP+SigLIP 27.8% at 1 km.**
  - The refiner cuts trajectory jitter (DFD 9.15 → 3.01).
- **Method weaknesses:**
  - [AA, Sec. 6.1] Adding CLIP raises 1 km accuracy "at the cost of some smoothness".
  - [AA, Sec. 5.5] Finer galleries grow quadratically.
  - [RI] Backbone freezing is not clearly stated in the main text, so the cost of reproducing it is uncertain.
- **Aspects checked:**
  - Baselines: found.
  - Ablations: found.
  - Seeds: not checked.

#### C3. PlaNet: Photo Geolocation with Convolutional Neural Networks
Weyand et al., 2016, arXiv 1602.05314 [pre; ECCV 2016 per community record, not verified on the page].
- **Read scope:** abstract_only.
- **HOW:** Geolocation as **classification over adaptive geographic cells** instead of retrieval.
- **WHAT:** The template for (track × lap-bin) cell classification.
- **Method weaknesses:** not assessed.

#### C4. GeoCLIP: CLIP-Inspired Alignment between Locations and Images
Vivanco Cepeda et al., NeurIPS 2023 [P], arXiv 2309.16020.
- **Read scope:** abstract_only.
- **HOW:** Image-to-GPS contrastive retrieval with a continuous location encoder (random Fourier features). This avoids the coarseness of cells.
- **Transfer** [RI]: a Fourier-feature encoder of (track, θ) gives a continuous gallery of lap positions.
- **Method weaknesses:** not assessed.

#### C5. AnyLoc: Towards Universal Visual Place Recognition
Keetha et al., RA-L 2023 [P], arXiv 2308.00688.
- **Read scope:** abstract_only.
- **HOW:** Off-the-shelf DINOv2 dense features with unsupervised VLAD/GeM aggregation; no VPR training.
- **WHAT:** Up to 4× better than VPR-specific methods across environments. This supports frozen SSL features for place retrieval.
- **Method weaknesses:** not assessed.

#### C6. SALAD: Optimal Transport Aggregation for Visual Place Recognition
Izquierdo & Civera, 2023, arXiv 2311.15937 [pre per page; CVPR 2024 per community record, not verified].
- **Read scope:** abstract_only.
- **HOW:** Fine-tuned DINOv2 with Sinkhorn optimal-transport aggregation of local features and a dustbin cluster.
- **Method weaknesses:** not assessed.

#### C7. SeqNet: Learning Descriptors for Sequence-based Hierarchical Place Recognition
Garg & Milford, RA-L 2021 [P], arXiv 2102.11603.
- **Read scope:** abstract_only.
- **HOW:** A 1-D temporal convolution over single-frame descriptors forms a short-sequence descriptor for candidate generation, followed by sequence score aggregation.
- **Relevance:** Our clips are 5-15 s sequences along a fixed route.
- **Method weaknesses:** not assessed.

#### C8. Understanding the Limitations of CNN-based Absolute Camera Pose Regression
Sattler et al., CVPR 2019 [P], arXiv 1903.07504.
- **Read scope:** full_text.
- **WHY:** Explain why absolute pose regression (APR) is inaccurate.
- **HOW:** Theory (APR outputs a linear combination of learned base poses) plus experiments against retrieval (DenseVLAD) and structure-based methods (Active Search).
- **WHAT:**
  - "None of the absolute and relative pose regression approaches is able to consistently outperform the retrieval baselines."
  - When training poses lie on a line, APR predictions stay on that line and "never generalize".
  - MapNet degrades on the larger RobotCar FULL set (scalability).
- **Method weaknesses:**
  - [AA, Sec. 6] Retrieval is offered as a "sanity check", not a solution.
  - [RI] The setting is 6-DoF pose in small scenes; our target is 1-D arc position along a known loop, where interpolation between training positions is natural. The "linear combination of base poses" result suggests regression heads interpolate between seen lap positions and cannot extrapolate into coverage holes.
- **Aspects checked:**
  - Baselines: found.
  - Synthetic controlled study: found.
  - Seeds: not checked.

### D. Output parameterisation for periodic and ordinal targets and uncertainty

#### D1. Stop Regressing: Training Value Functions via Classification for Scalable Deep RL
Farebrother et al., 2024, arXiv 2403.03950 [pre; ICML 2024 per community record, not verified].
- **Read scope:** sections (0-100 k characters).
- **WHY:** MSE regression of values scales poorly.
- **HOW:** **HL-Gauss**: the target becomes a Gaussian N(y, σ²) integrated over m histogram bins, trained with cross-entropy, decoded by the expectation. Default σ/bin-width = 0.75 (about 6 bins get mass).
- **WHAT:**
  - HL-Gauss beats MSE and two-hot across Atari, offline RL, chess and robotics.
  - Mechanisms identified: robustness to noisy targets, better representations, plasticity.
  - The optimal σ is independent of bin count.
- **Method weaknesses:**
  - [AA, Sec. 7] Cross-entropy "does not fully alleviate any of these problems entirely". Other settings (pre-training, fine-tuning) are left to future work.
  - [AA, Sec. 6] A cited supervised study (Imani & White 2018) found no representation benefit over MSE.
  - Gains under deterministic dynamics were comparable to MSE (Sec. 5.2.1).
- **Aspects checked:**
  - Baselines: found.
  - Ablations: found.
  - Seeds: found (multiple seeds in RL plots).

#### D2. Image Rotation Angle Estimation: Five Circular-Aware Methods Across Sixteen Architectures
Woehrer, 2026, arXiv 2603.25351 [pre, under review].
- **Read scope:** abstract_only.
- **WHAT** (abstract):
  - Classification (angular binning, circular Gaussian labels) gives the lowest error on 13 of 16 backbones.
  - **Plain CE "fails intermittently"; circular smooth labels remove every observed failure.**
  - Classification heads learned a JPEG-grid shortcut that regression heads largely did not.
- **Method weaknesses:** not assessed (abstract_only).
- **Note** [RI]: the shortcut finding is a warning for us. Codec artefacts or overlay graphics could correlate with lap position.

#### D3. Deep Directional Statistics: Pose Estimation with Uncertainty Quantification
Prokudin, Gehler, Nowozin, ECCV 2018 [P], arXiv 1805.03430 (verified on CVF open access).
- **Read scope:** abstract_only.
- **HOW:** von Mises likelihood for angles; finite or infinite **mixtures of von Mises** for multimodal predictions.
- **Method weaknesses:** not assessed.

#### D4. On the Continuity of Rotation Representations in Neural Networks
Zhou et al., 2018, arXiv 1812.07035 [pre; CVPR 2019 per community record].
- **Read scope:** abstract_only.
- **WHAT:** Continuity argument against raw angles and Euler/quaternion parameterisations. For SO(2) the (cos, sin) embedding is the continuous choice [RI from the abstract's general claim].
- **Method weaknesses:** not assessed.

#### D5. DORN: Deep Ordinal Regression Network for Monocular Depth Estimation
Fu et al., CVPR 2018 [P], arXiv 1806.02446.
- **Read scope:** abstract_only.
- **HOW:** Spacing-increasing discretisation with ordinal regression instead of MSE; faster convergence.
- **Relevance** [RI]: speed bins.
- **Method weaknesses:** not assessed.

#### D6. CORAL: Rank-consistent ordinal regression
Cao, Mirjalili, Raschka, Pattern Recognition Letters 2020 [P], arXiv 1901.07884.
- **Read scope:** abstract_only.
- **HOW:** K−1 binary rank logits with consistency guarantees.
- **Method weaknesses:** not assessed.

#### D7. What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision?
Kendall & Gal, NeurIPS 2017 [P], arXiv 1703.04977.
- **Read scope:** abstract_only.
- **HOW:** Heteroscedastic (aleatoric) Gaussian or Laplace NLL with a predicted variance, "learned attenuation"; this makes the loss robust to noisy data.
- **Method weaknesses:** not assessed.

#### D8. Multi-Task Learning Using Uncertainty to Weigh Losses
Kendall, Gal, Cipolla, CVPR 2018 [P], arXiv 1705.07115.
- **Read scope:** abstract_only.
- **HOW:** Learn homoscedastic task variances to balance classification and regression losses across different units.
- **Method weaknesses:** not assessed.

### E. Imbalance, open set, self-training, ensembling

#### E1. Long-tail learning via logit adjustment
Menon et al., ICLR 2021 [P], arXiv 2007.07314.
- **Read scope:** sections (0-100 k characters).
- **HOW:** Add τ·log π_y to the logits in the loss, or subtract it post hoc. It is Fisher-consistent for balanced error.
- **WHAT:** Balanced error with τ = 1 and no tuning: ImageNet-LT 53.1 → 48.9; iNaturalist 38.7 → 33.6. Beats adaptive margin and equalised loss.
- **Method weaknesses:**
  - [AA, Sec. 5.3] Do not combine post-hoc adjustment with the adjusted loss; probabilities get distorted.
  - [AA, Sec. 2] Weight-norm effects are optimiser-dependent (SGD vs Adam).
  - [RI] Our test-set track prior is unknown. Balanced error is the right target only if the validation set is roughly balanced, so the scored metric (exact match over clips) may prefer the training prior.
- **Aspects checked:**
  - Baselines: found.
  - τ sweep: found (Fig. 3).
  - Seeds: not checked.

#### E2. Open-Set Recognition: a Good Closed-Set Classifier is All You Need?
Vaze et al., ICLR 2022 (oral) [P], arXiv 2110.06207.
- **Read scope:** sections (0-100 k characters).
- **HOW:** Strengthen the closed-set baseline (longer training, RandAugment, label smoothing, cosine LR) and score openness with the **maximum logit** (MLS) instead of the max softmax probability.
- **WHAT:**
  - Closed-set accuracy vs AUROC correlation ρ = 0.95.
  - TinyImageNet AUROC: MSP 57.7 → MLS 83.0.
  - On a fine-grained Semantic Shift Benchmark, MLS matches the more complex ARPL+.
- **Method weaknesses:**
  - [AA, App. A] The trend "seems less clear at very high accuracies".
  - [AA, Sec. 3.2] ViT is an outlier.
  - [RI] Our unknowns (4 circuits) come with a *known map*. The open-set score only routes clips to the geometry matcher; it does not identify which unseen circuit.
- **Aspects checked:**
  - Baselines: found.
  - Correlation across architectures: found.

#### E3. When Does Label Smoothing Help?
Müller, Kornblith, Hinton, NeurIPS 2019 [P], arXiv 1906.02629.
- **Read scope:** abstract_only.
- **WHAT:** Label smoothing improves calibration, but **a teacher trained with label smoothing distils worse**.
- **Method weaknesses:** not assessed.

#### E4. Self-training with Noisy Student / Mean Teacher / Knowledge Distillation
Xie et al., CVPR 2020 [P], arXiv 1911.04252 / Tarvainen & Valpola, 2017, arXiv 1703.01780 [pre; NeurIPS 2017 per community record] / Hinton et al., 2015, arXiv 1503.02531 [NIPS 2014 workshop].
- **Read scope:** abstract_only.
- **HOW:**
  - Noisy Student: a teacher pseudo-labels unlabelled data; an equal-or-larger noised student is trained; the loop iterates.
  - Mean Teacher: EMA teacher consistency.
  - KD: soft targets.
- **Relevance:** Test videos are allowed (transductive).
- **Method weaknesses:** not assessed.

#### E5. Model soups
Wortsman et al., ICML 2022 [P], arXiv 2203.05482.
- **Read scope:** abstract_only.
- **HOW:** Average the weights of fine-tunes from the same initialisation; no inference cost.
- **Method weaknesses:** not assessed.

#### E6. Efficiency and sampling: ToMe / TSN / FineGym
- **ToMe: Token Merging: Your ViT But Faster** (Bolya et al., ICLR 2023 [P], arXiv 2210.09461; abstract_only): no retraining needed; about 2× throughput for ViT-L at 512 and ViT-H at 518, and 2.2× for video ViT-L, with a 0.2-0.3% accuracy drop.
- **TSN: Temporal Segment Networks** (Wang et al., ECCV 2016 [P], arXiv 1608.00859; abstract_only): sparse segment sampling across the whole video.
- **FineGym** (Shao et al., CVPR 2020 [P], arXiv 2004.06704; abstract_only): fine-grained video classification remains hard for action models.
- Method weaknesses: not assessed for any of the three.

#### E7. Earlier video geolocation (minor)
Where is this? Video geolocation based on neural network features (2018, arXiv 1810.09068 [pre]; abstract_only). Not assessed. Listed for completeness.

---

## 3. Theme clusters

1. **Frozen foundation features plus a light head is the strong default.**
   - V-JEPA 2, DINOv3, TWLV-I, EVL and AnyLoc all evaluate *frozen* encoders with attentive or linear probes, which is competitive with fine-tuning.
   - Image SSL and VL encoders lead on appearance; video JEPA encoders lead on motion.
   - For fine place identity, DINO-family features beat SigLIP in VidTAG's ablation (40.1 vs 27.8 at 1 km) and lead instance retrieval (DINOv3).
2. **Parameter-efficient adaptation beats full fine-tuning in the low-data regime.**
   - AIM: +8.9 at 1% K400.
   - VideoMAE recipe if fully fine-tuning: LLRD 0.75, drop-path 0.1-0.2.
   - LoRA and adapters keep the cached-feature pipeline valid for most layers.
3. **Location as classification, retrieval or denoised sequence.**
   - Geolocation moved from retrieval (classic VPR) to cells (PlaNet, CityGuessr) to continuous retrieval (GeoCLIP).
   - Then temporally consistent sequences: VidTAG's refiner, SeqNet.
   - Pose regression is retrieval in disguise (Sattler).
4. **Periodic and ordinal targets: bins with neighbourhood-aware soft labels win.**
   - HL-Gauss, circular smooth labels, DORN, CORAL.
   - Mixtures of von Mises for multimodal continuous outputs.
   - Heteroscedastic NLL and uncertainty-weighted multi-task loss for combining heads.
5. **Robustness and long-tail tooling.**
   - Logit adjustment; MLS open-set scoring (a better closed-set classifier gives a better open-set score).
   - Label-smoothing caveat for distillation; Noisy Student and Mean Teacher for transductive use; model soups.

---

## 4. Quantitative evidence table

Headline numbers are from read sections unless marked (abs), meaning taken from the abstract.

| Source | Setting | Number | Use for us |
|---|---|---|---|
| V-JEPA 2 Tab. 4 | Frozen attentive probe SSv2 (motion) | V-JEPA2-L 73.7; g384 77.3; DINOv2 50.7; SigLIP2 49.9; PE-G 55.4 | Motion needs a video encoder |
| V-JEPA 2 Tab. 4 | Frozen probe K400 / IN1K (appearance) | PE-G 88.5 / 87.6; SigLIP2 87.3 / 88.0; V-JEPA2-g 86.6 / 84.6 | Appearance: image encoders are at least as good |
| DINOv3 Tab. 6 | Attentive probe SSv2 / K400 | DINOv3-7B 70.1 / 87.8; V-JEPA2-g 73.8 / 83.3; TTA +0.4-1.4 | Same split; TTA gain is small |
| DINOv3 text | Instance retrieval vs DINOv2 | +10.8 Met, +7.6 AmsterTime | DINOv3 for place retrieval |
| V-JEPA 2.1 | Dense NYUv2 RMSE / Cityscapes mIoU | 0.642 → 0.307 / 45.9 → 73.5 | Dense video features now usable |
| CityGuessr | City top-1, video vs frame | 64.5 vs 55.8; full 69.6 (166 classes, 54.6 k training videos) | Temporal context helps (+8.7) |
| VidTAG Tab. 6 | MSLS 1 km acc., CLIP+DINOv2 vs CLIP+SigLIP | 40.1 vs 27.8 | DINO features for location |
| VidTAG Tab. 4 | Trajectory jitter DFD with refiner | 9.15 → 3.01 | Sequence denoising of per-frame positions |
| AIM | 1% K400, adapters vs full fine-tuning | +8.9 points | PEFT in low data |
| VideoMAE Tab. 2 | In-domain SSL with 3.5 k clips | 62.6 vs 18.0 (scratch) | Data efficiency; too expensive for us |
| HL-Gauss | σ/bin-width | 0.75 default | Starting value for circular bins |
| 2603.25351 (abs) | Bins vs regression (angles) | Classification best on 13/16 backbones; plain CE unstable; CSL fixes it | Use circular soft labels |
| Logit adj. Tab. 3 | ImageNet-LT balanced error | 53.1 → 48.9 (τ = 1) | Track imbalance (9.2:1) |
| Vaze Tab. 1 | TinyImageNet AUROC, MSP vs MLS | 57.7 → 83.0 | Open-set flag for 4 unseen tracks |
| Sattler Tab. 2 | APR vs DenseVLAD retrieval | No APR consistently beats retrieval | Retrieval baseline first |
| Hiera tables | A100-40GB fp16 (no flash) | ViT-B 1,448 im/s; ViT-L 514 im/s; ViT-L video 16×224 17.8 clip/s | Compute arithmetic |
| NVDEC note | 1080p H.264 per NVDEC, Turing @1860 MHz | 771 fps; GA100 = Turing scaled by clock | Decode arithmetic |
| NVIDIA blog | A100 NVDEC count | 5 (V100: 1) | Decode arithmetic |
| ToMe (abs) | ViT-L @512 throughput | ~2× at −0.2-0.3% accuracy | High-resolution embedding cost |

---

## 5. Compute arithmetic (A100 40 GB)

All derived numbers are [RI] estimates built on the measured anchors in Section 4. Benchmark on day 1.

### 5.1 Corpus size
- **Train:** 37 h × 3,600 × 50 fps = **6.66 M frames**. Mean clip = 37 h / 15,240 = 8.74 s.
- **Validation** (estimate, assuming the same mean length): 10,440 × 8.74 s = 25.3 h, about **4.56 M frames**.
- **Total:** about 62 h, **11.2 M frames**, 288 GB, so roughly 10 Mbit/s average bitrate.

### 5.2 Decoding
H.264 has long GOPs, so sampling 5 fps still decodes nearly every frame. Decode once and emit everything in that pass.

**NVDEC** (anchors: 771 fps per engine for Turing at 1860 MHz; GA100 = Turing scaled by clock; 5 engines):
- Assuming an A100 video clock of about 1.4 GHz (unverified; check with `nvidia-smi -q -d CLOCK`): about 580 fps per engine, about **2,900 fps per A100** if at least 5 concurrent streams keep all engines busy.
- Full corpus: 11.2 M / 2,900 ≈ **1.1 GPU-h**, or about 2.2 h at 50% efficiency.
- Use `torchcodec.VideoDecoder(device="cuda")`, PyNvVideoCodec, or `ffmpeg -hwaccel cuda`, with one process per clip shard and ≥5 workers per GPU.

**CPU (libavcodec, PyAV/torchcodec CPU):**
- No verified 1080p benchmark was found; measure before planning around it.
- Planning prior [RI, unverified]: a few hundred fps per multi-threaded decoder process on modern cores. Then 11.2 M frames is O(5-20) node-hours, parallelisable across Slurm CPU jobs.
- Resizing 1080p on CPU is a hidden cost; resize on GPU.
- Decord is reported as unmaintained (QuickVideo, not cited) and is not recommended.

### 5.3 Encoder FLOPs and throughput
FLOPs per image: MACs ≈ L·(12·d²·N + 2·N²·d), where N = tokens + 1.
- This formula reproduces ViT-L/16@224 = 61.4 GMACs and the measured ViT-B/ViT-L throughput ratio (2.8).
- Throughput below is scaled from the measured ViT-L 514 im/s (fp16, no FlashAttention).
- PyTorch SDPA (flash) with bf16 typically adds roughly 1.3-2× [RI]. ToMe adds about 2× at ≥512 px.

| Encoder @ input | Tokens | GMACs/frame | Estimated im/s per A100 (no flash) | GPU-h for 1.12 M frames (5 fps of the whole corpus) | GPU-h for 11.2 M (all frames) |
|---|---|---|---|---|---|
| ViT-B/16 @224 | 197 | 17 | 1,448 (measured) | 0.2 | 2.1 |
| ViT-L/16 @224 | 197 | 61 | 514 (measured) | 0.6 | 6.1 |
| ViT-L/16 @384² | 577 | 191 | ~165 | 1.9 | 19 |
| **ViT-L/16 @384×672 (16:9)** | 1,009 | 355 | ~89 | **3.5** | 35 |
| ViT-L/14 @518² | 1,370 | 506 | ~62 | 5.0 | 50 |
| ViT-g/14 @224 | 257 | ~300 | ~105 | 3.0 | 30 |
| ViT-g/14 @518² | 1,370 | ~1,780 | ~18 | 17 | 173 |

**Video encoder:**
- Anchor: ViT-L at 16×224 (1,568 tokens) = 17.8 clip/s measured, about 3× below the MAC prediction because of quadratic attention without flash.
- V-JEPA 2-L at 16×256 has 2,048 tokens and 824 GMACs, so about **12 clips/s** [RI].
- Tiling the corpus with non-overlapping 16-frame windows at 25 fps (0.64 s each) gives 349 k windows, about **8 GPU-h**. At 12.5 fps (1.28 s windows) it is about 4 GPU-h.
- V-JEPA 2-g384 with 64 frames (18,432 tokens) costs about 60 TMACs per window, about 1 s per clip at 50% MFU. One window per validation and train clip is about **7 GPU-h**. That is feasible as frozen features, but not for fine-tuning.

**Fine-tuning (LoRA or adapters):**
- Training ≈ 3× forward. One epoch of 15,240 clips × 16 frames = 244 k frames:
  - ViT-L @224: about 0.4 GPU-h per epoch.
  - ViT-L @384²: about 1.2 GPU-h per epoch.
- 10 epochs at 384 is about 12 GPU-h. That allows 2-4 runs, not wide sweeps.
- Frames should come from a pre-decoded JPEG cache, not from 1080p H.264, inside the training loop.

### 5.4 Storage
| What | Per frame | 5 fps (1.12 M frames) | 10 fps | All 50 fps |
|---|---|---|---|---|
| Pooled vector 1024-d fp16 (CLS + mean concat: 4 KB) | 2-4 KB | 2.2-4.5 GB | 4.5-9 GB | 22-45 GB |
| Spatial grid 4×7×1024 fp16 (keeps left/right/top layout) | 57 KB | 64 GB | 128 GB | infeasible |
| Full patch tokens ViT-L @384×672 | 2.06 MB | 2.3 TB | n/a | n/a |
| JPEG cache 224×398 (q90, about 25 KB) for fine-tuning | 25 KB | 28 GB | 56 GB | 280 GB |
| Motion: V-JEPA-L window token grid pooled to 8×8×1024 fp16 per 0.64 s window | 128 KB per window | n/a | n/a | 45 GB (349 k windows) |

**Conclusion** [RI]: the full frozen pipeline fits in about 10-25 GPU-h plus about 100-200 GB of storage:
- Appearance at 5-10 fps, 384×672.
- Motion windows at 25 fps.
- Pooled grids.

Training heads on cached features takes minutes per epoch: a clip is ≤75 tokens at 5 fps × 15 s.

---

## 6. Learning formulation (design notes)

**Targets** (from `CONTEXT.md` EDA: the scored quantities are deterministic in (track, fraction(t))):
- **Per frame:**
  - θ(t) = 2π·fraction(t), cell (track, bin).
  - Speed v(t), m/s.
  - Yaw rate ψ̇(t), from the unwrapped heading.
- **Per clip:**
  - Track.
  - fraction_start = fraction(0).
  - span = ∫v dt / L_track. The telemetry path length / map span ratio is 1.0007.
  - Path = map(track, fraction(0.25T … 0.75T)).

**Heads (recommended order of trial):**
1. **kNN retrieval** on cached frame embeddings against train frames with (track, fraction) labels. Use per-clip voting and a monotonic-in-time alignment (a SeqNet-style sequence score).
   - This is the no-training baseline and the Sattler sanity check.
2. **Joint cell classifier over 24 × K bins.**
   - K = 1,000 matches the 1,001-point maps: 3.3-7 m per bin, about 0.1 s at 48 m/s.
   - Soft labels: wrap-around Gaussian over bins of the true track (HL-Gauss, σ = 0.75 bin to start; larger σ, e.g. 3-5 bins, if labels are jittery).
   - Track posterior is the marginal over bins. Fraction is the circular mean in a window around the argmax bin of that track.
   - This keeps multimodality (look-alike straights) that sin/cos or single-von-Mises regression would average away [RI].
3. **Clip-consistent decoding.** Fraction(t) = f₀ + (1/L)∫₀ᵗ v. Maximise Σₜ log p_t(bin(f₀ + D̂(t)/L)) over f₀ (K candidates) and a few speed scalings. This is cheap 1-D dynamic programming.
   - It turns noisy per-frame posteriors into one consistent trajectory, VidTAG's insight done with known geometry.
4. **Speed and yaw-rate heads**: per-frame regression with heteroscedastic Gaussian or Laplace NLL (Kendall & Gal), or ordinal bins (DORN/CORAL style, 1 m/s bins).
   - Input: motion features (V-JEPA windows or frame-pair features at native 50 fps).
   - At 48 m/s a frame step is about 1 m, so 5 fps appearance features carry almost no direct speed signal [RI].
5. **Loss balancing:** uncertainty weighting (Kendall et al. 2018) across CE(track), CE(cells), NLL(v), NLL(ψ̇).

**Procrustes-aligned path loss** (for paths integrated from predicted v and ψ̇; derived here, no citation):
- Represent the 6 points as complex vectors z, w ∈ ℂ⁶ and centre them.
- The optimal similarity-aligned residual is d²(z, w) = 1 − |⟨z, w⟩|² / (‖z‖²‖w‖²). It is closed-form, differentiable and invariant to rotation, scale and translation.
- Backpropagate it through cumulative sums of v·Δt·(cos ψ, sin ψ).
- Because scale is factored out, **constant multiplicative speed bias does not affect the path score**. Only the relative speed profile and heading changes matter [RI]. Span still needs absolute speed.
- Check reflection: the metric allows rotation but probably not mirroring. Confirm once the Kaggle formula is public.

**Augmentation and TTA warnings** [RI]:
- Horizontal flip is **not label-preserving**: it mirrors the circuit and negates yaw. Use it only for motion heads, with ψ̇ → −ψ̇.
- Temporal reversal breaks the direction of travel.
- Safe options: colour/exposure jitter (day/night), small crops, multi-temporal-crop TTA.
- The DINOv3 and V-JEPA protocols show TTA gains of about 0.5-1.5 points: useful, not decisive.

**Imbalance:**
- Track classification is probably easy (distinct venues, night vs day) [RI].
- Use class-balanced sampling *by recording* (clips overlap heavily) plus logit adjustment τ = 1. Check against grouped CV.
- Position bins have hard zeros (coverage holes). No reweighting fixes that.

**Open set:**
- Max-logit score from the track head. Calibrate the threshold with **leave-4-tracks-out** CV, choosing held-out tracks that resemble the unseen ones (e.g. a night track for Saudi).
- Flagged clips go to the geometry matcher (stream C).

---

## 7. Gaps (what the literature does not give us)

1. **No work on localisation along a known closed route from onboard racing video.**
   - Closest: city-level video geolocalisation (CityGuessr, VidTAG), sequence VPR (SeqNet) and APR (Sattler).
   - None uses a 1-D periodic position with known map geometry and dense telemetry.
2. **No evidence that frozen video foundation features encode camera ego-motion magnitude.**
   - "Motion" benchmarks are about object and actor actions.
   - V-JEPA 2.1's Tartan Drive planning ATE is the nearest signal, and it is a planning, not a regression, evaluation.
3. **Extrapolating into unseen lap segments (coverage holes) and unseen circuits.**
   - Classifiers, retrieval and APR all interpolate between training positions (Sattler's linear-combination result).
   - No learning paper addresses map-conditioned zero-shot localisation.
4. **Similarity-invariant trajectory losses for learning from video.** Not covered by the verified literature here; derived in Section 6.
5. **Grouped-split evaluation with overlapping windows from the same recordings.** Video benchmarks rarely face this, so published data-efficiency numbers overstate what 15 k overlapping clips are worth. The effective sample size is the number of distinct laps [RI].
6. **Exact decode throughput for 1080p H.264 with torchcodec on A100.** No published number; must be measured.

---

## 8. Cross-domain transfers

| Source domain | Idea | Transfer to F1 |
|---|---|---|
| Deep RL (HL-Gauss) | Regression as histogram CE with Gaussian smoothing | Circular bins for fraction; ordinal bins for speed |
| Image rotation (2603.25351) | Circular smooth labels stabilise bin classification | Wrap-around soft labels across the start/finish line |
| Worldwide geolocation (PlaNet, CityGuessr) | Cell classification, hierarchical heads | Joint (track × bin) cells; hierarchy track → sector → bin |
| GeoCLIP / VidTAG | Continuous location encoder plus retrieval; sequence denoiser | Fourier-feature encoder of (track, θ) as a continuous gallery; denoise per-frame fraction sequences |
| VPR (AnyLoc, SALAD, SeqNet) | Frozen DINO features, aggregation, sequence scoring | Train-frame retrieval with sequence alignment |
| Monocular depth (DORN) | Ordinal discretisation | Speed bins |
| Semi-supervised (Noisy Student, Mean Teacher) | Pseudo-labels on unlabelled pool | Transductive use of the 10,440 validation clips |
| Shape analysis (Procrustes; derivation in Section 6) | Similarity-invariant distance | Path loss matching the metric |

---

## 9. Proposals

### P1 (primary). Frozen appearance features + temporal head with circular cell classification and clip-consistent decoding

**Description:**
- **Encoder:** DINOv3 ViT-L/16, frozen, at 384×672 and 5-10 fps.
  - Alternatives: PE-core-L (Apache-2.0) or SigLIP2-so400m if the DINOv3 licence or gating is a problem.
  - Cache CLS + mean + a 4×7 pooled grid, optionally intermediate-layer features (Perception Encoder finding).
- **Head:** a 4-6 layer temporal transformer (d = 512) over ≤75 frame tokens, with:
  - track head (logit-adjusted);
  - joint 24 × 1,000 cell head with circular HL-Gauss labels;
  - auxiliary speed and yaw-rate heads.
- **Decoding:** monotone, speed-integrated decoding gives f₀, span and path via map lookup.
- **Parallel baseline:** kNN over the same cache.

**Feasibility:**
- About 4-8 GPU-h to embed (5-10 fps), about 70-130 GB of cache.
- Head training takes minutes; dozens of ablations fit in a day.
- No external data.

**Failure modes:**
- 5-10 fps appearance features are weak for speed, so span is mediocre. Mitigation: P2.
- Coverage holes give unreachable bins.
- Leakage from shared recordings inflates CV. Use grouped CV and also report leave-lap-out.
- Overlay or graphics shortcuts (cf. 2603.25351). Mask the on-screen HUD region.
- DINOv3 is gated: request access early.

**Landing plan:**
- Day 1: decode benchmark (NVDEC vs CPU) on 50 clips; settle on fps and resolution.
- Days 2-3: embedding job over all 25,680 clips (array job).
- Day 4: kNN baseline with grouped CV and a local re-implementation of the metric.
- Week 2: cell head, decoding, track/open-set heads, then ablations of σ, K, fps and resolution.
- **Success metric:** grouped-CV fraction_start error (in metres) and a path-Procrustes proxy, better than kNN.
- **Fallback:** kNN + sequence alignment + map lookup alone.

### P2. Motion stream for span, path and unseen tracks: frozen V-JEPA 2 / 2.1-L windows + heteroscedastic speed and yaw-rate heads + Procrustes path loss

**Description:**
- Inputs: 16-frame windows at 25 fps (0.64 s), 256 px (V-JEPA 2-L, MIT) or 384 px (2.1-L).
- Attentive probe (the V-JEPA 2 protocol) regresses per-window v and ψ̇ with Laplace NLL.
- Integrate the predictions into a local path. Train with an added Procrustes loss on the 6 path points.
- Outputs feed stream C's curvature-to-map matching for the 4 unseen tracks and for coverage holes.

**Feasibility:**
- About 4-8 GPU-h of features and about 45 GB of storage.
- Optional LoRA on the last blocks: about 1 GPU-h per epoch at 256 px.

**Failure modes:**
- Frozen features may not encode ego-speed (gap 2). Detect early with a linear probe for v on 1 k windows.
- Shortcut: the model memorises speed by recognising lap position, which does not transfer to unseen tracks. **Validate leave-tracks-out**; add appearance-randomising augmentation.

**Landing plan:**
- Week 1: linear and attentive probe for v and ψ̇, leave-tracks-out vs grouped CV.
- Week 2: integration and Procrustes loss; fusion with P1 by inverse variance.
- **Fallback:** classical optical flow or VO from stream B feeding the same heads.

### P3. Transductive self-training and light fine-tuning

**Description:** After P1 and P2:
- Pseudo-label validation clips that are confident (max-logit, entropy) and consistent (agreement between overlapping or chained clips, stream E).
  - Add their frames to the kNN gallery and the training set.
  - For unseen tracks, use the geometry matcher's labels to seed appearance training. This propagates to straights where geometry is ambiguous.
- Then LoRA (rank 8-16) or adapters on ViT-L at 224-384 with LLRD 0.75, Noisy-Student-style noise (no flips), and a model soup over 2-4 runs.

**Feasibility:** About 12 GPU-h per fine-tune at 384 for 10 epochs; JPEG cache about 30-60 GB.

**Failure modes:**
- Confirmation bias on wrong pseudo-labels, especially near look-alike segments.
- Label-smoothed teachers distil worse (Müller et al.).
- Gains may be small if frozen features already saturate.

**Landing plan:** Only after P1 is stable. Run one iteration, measured on grouped CV with simulated "unlabelled" held-out laps.

**Fallback:** Skip fine-tuning; only expand the retrieval gallery with confident test clips.

---

## 10. Reader-inferred claims (untested; verify before relying on them)

1. Fraction is mainly an appearance/place problem; span and path are mainly motion problems.
2. sin/cos and single-von-Mises regression will average look-alike segments; bin classification keeps multimodality.
3. Train and validation clips share recordings, so retrieval will be very strong (unverified until videos are on disk; `CONTEXT.md` item 4).
4. Track classification will be easy (distinct venues, lighting).
5. Throughput and decode-time estimates in Section 5 (scaled from Hiera and NVDEC anchors; A100 video clock assumed at about 1.4 GHz; flash/bf16 speed-up assumed 1.3-2×; CPU decode prior unverified).
6. 5-10 fps appearance features carry little direct speed information at about 1 m per frame.
7. A constant speed bias does not affect the similarity-invariant path score (follows from the metric definition; confirm with the official formula, including reflection handling).
8. Horizontal flip and temporal reversal are not label-preserving here.
9. Regression or classification heads cannot extrapolate into lap segments without training coverage (supported by, but not proven for our setting from, Sattler et al.).
10. Speed heads may shortcut through position recognition and fail on unseen tracks; leave-tracks-out CV detects this.
11. Published data-efficiency results overstate the value of 15 k overlapping clips; the effective sample size is the number of distinct laps.
12. VideoPrism's JAX-only release adds friction; VideoMAE-style in-domain pretraining is not affordable in the time budget.
