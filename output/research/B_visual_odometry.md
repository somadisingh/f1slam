# Stream B: monocular ego-motion (speed, yaw, distance) from F1 onboard video

Date: 2026-11-30. Scope: get **distance travelled (span)**, **per-frame speed (timing)** and the **heading/yaw-rate profile (for map matching and track ID)** from 5-15 s, 50 fps, 1920x1080 clips with a fixed forward camera (pinhole, f = 980 px). We have 15,240 labelled training clips (~6.7 M frames with speed, heading, x, y per frame) and 10,440 test clips (~4.5 M frames). Compute is an A100 40 GB and roughly 2-3 weeks.

Files: this report; `B_search_log.json` (64 logged queries, verification method, dropped IDs); `B_references.bib` (53 entries, all taken verbatim from arxiv.org/bibtex).

Provenance labels:
- **[A, loc]**: the authors state it, at that location in the paper.
- **[P]**: a number from the paper's own table, which I read.
- **[R]**: my own (reader-inferred) inference.
- **[G]**: gray literature (READMEs and blogs, not peer reviewed).

Read scope is given for each paper: `full` (HTML full text read through WebFetch), `tables` (only the results, limitations and runtime sections were extracted), or `abstract_only`. I list weaknesses only for papers read at `full` or `tables` scope.

---

## 0. Re-weighting after the official metric was published (read this first)

The official metric changes what we need from motion. Clip score = track x (0.10 + 0.25 s_start + 0.15 s_span + 0.50 s_path).
- s_span = 1 - e_span/60 m.
- s_path is a Procrustes RMSE divided by path length, and it reaches 0 at 20 %.

Our label budget (eda5) shows that s_path is already 0.82 for a straight line and 0.905 for the map arc at constant speed. So VO **path shape** is not the main lever. What matters from motion, in priority order:

| Need | Why it matters | Accuracy target [R] |
|---|---|---|
| **Distance over clip (span)** | 15 % weight. A speed prior alone gives a median error of 25 m, so s_span is about 0.58. | Median clip is 385 m. A 1 % scale error is 3.9 m (s_span 0.94); 2 % is 7.7 m (0.87); 5 % is 19 m (0.68). Moving from the prior to 1-2 % error is worth about +0.045-0.054 per clip (x track-correct rate). |
| **Heading / yaw-rate profile** | This signal feeds map matching to the track ID. The track ID gates 100 % of the score, and Dutch, Miami and São Paulo (test-only circuits) can only be recognised from geometry. | The integrated heading change must be right to within a few degrees over a corner, and corner timing to within about 0.1-0.2 s. Bias matters more than noise. |
| **Per-frame speed (timing)** | It places the 6 path points (25-75 % of duration) and the clip end along the arc, refining s_path from the 0.905 constant-speed baseline and the end fraction. | About 2-3 % relative speed error per second. Integrated distance is what really counts. |
| Path shape from VO | 50 % weight, but the map arc already reaches about 0.9. | Low priority. A 2° integrated yaw drift over 385 m changes e_path by only about 0.06 % of path length after the similarity fit (derivation in §6) [R]. |

Bottom line [R]: the motion module should be a **metric speed + yaw-rate estimator**. A full 6-DoF SLAM system is not needed. Scale is what matters, and no off-the-shelf monocular method delivers 1-2 % metric scale in this domain. The 6.7 M frames of in-domain telemetry make supervised regression the natural primary route.

---

## 1. Search log summary

- **arXiv API** (`paper_search.py`, 21 field-syntax queries):
  - API1, query "visual odometry deep patch", returned 12 results.
  - API2, query "visual SLAM feed-forward reconstruction", returned 6.
  - API3 (ego-motion + vehicle speed) genuinely returned 0.
  - API4-21 hit **HTTP 429**. The arXiv rate limit is shared with the 4 other streams. Retries with 45 s backoff also failed, and I did not bypass the limit.
- **Fallback: the arxiv.org/search HTML abstract search** (the public UI, spaced 6 s apart). I re-ran the 18 failed queries plus 6 new ones (24 in total). Result counts ranged from 0 to 44; they are all logged with the top 20 IDs.
- **WebSearch**: 19 queries, for venues, repos, gray literature (comma.ai), and F1-specific work (found VROOM).
- **Verification**: I opened the arXiv abs page for every cited ID (title, date and comments parsed), fetched BibTeX from arxiv.org/bibtex, and checked code and weight licences through the GitHub API and the LICENSE/README files. Three wrongly guessed IDs were dropped (listed in the log).
- **Full text read** (16): DPV-SLAM, VGGT-Long, MegaSaM, SEA-RAFT, DF-VO, π3, VGGT, CUT3R, TartanVO, ViPE, Depth Anything 3, MASt3R-SLAM, VROOM, WAFT, Large-scale SLAM in the wild (2504.20496), DPVO (abstract and venue page only, with its numbers taken from the DPV-SLAM tables).

---

## 2. Per-paper analysis (WHY / HOW / WHAT / weaknesses)

### 2.1 Classical and learned VO/SLAM

**[1] ORB-SLAM3**: Campos et al., IEEE T-RO 2021 (venue from memory, not verified; arXiv 2007.11898). Code UZ-SLAMLab/ORB_SLAM3, **GPL-3.0**. Read scope: abstract_only; its numbers come from the third-party tables in [6] and [21].
- WHY: a single feature-based library for visual, visual-inertial and multi-map SLAM.
- HOW: ORB features, MAP estimation, place recognition with map merging.
- WHAT: KITTI ATE without loop closure (ORB-SLAM2 row in [21]) averages 69.7 m, and it fails on seq 01 (highway) at 502 m [P, from VGGT-Long Tab. 1]. DF-VO's table gives ORB-SLAM2 without loop closure a t_err of 8.07 % and an r_err of 0.30°/100 m [P].
- Weaknesses: not assessed first-hand. [R] The rotation drift (0.3°/100 m) is excellent, but scale drift is large, and the highway failure is a red flag for F1 straights.

**[2] DSO**: Engel, Koltun, Cremers (arXiv 1607.02565; TPAMI from memory, not verified). Code JakobEngel/dso, **GPL-3.0**. Read scope: abstract_only.
- WHY: direct, sparse photometric bundle adjustment. Works on edges and low-gradient regions, which matters for tarmac.
- WHAT: DF-VO's table reports a DSO ATE of 52.2 m on KITTI 09 [P].
- Weaknesses: not assessed. [R] DSO needs photometric calibration and a global shutter (see [3]).

**[3] DSO with Rolling Shutter**: Schubert et al., ECCV 2018 (verified on the ECVA page; arXiv 1808.00558). Read scope: abstract_only.
- WHY: ignoring the rolling shutter "severely degrades accuracy and robustness" [A, abstract].
- HOW: a per-keyframe velocity with a constant-velocity prior inside the direct BA.
- WHAT: improves on global-shutter VO on rolling-shutter sequences.
- Relevance [R]: F1 broadcast onboard cameras are probably rolling shutter (not verified). At yaw rates of 60°/s, a readout of 10-20 ms skews the image horizontally by 0.6-1.2°. That is a systematic bias for geometric VO. A supervised regressor absorbs it implicitly.

**[4] Challenges in monocular VO: photometric calibration, motion bias, rolling shutter**: Yang et al., RA-L 2018 (from the arXiv comments; arXiv 1705.04300). Read scope: abstract_only.
- Quantifies all three effects across direct, feature and semi-direct VO.
- Weaknesses: not assessed.

**[5] DROID-SLAM**: Teed & Deng, **NeurIPS 2021** (verified in proceedings; arXiv 2108.10869). Code princeton-vl/DROID-SLAM, **BSD-3**. Weights were trained on TartanAir; using the released weights is allowed, but retraining on TartanAir would be external data. Read scope: abstract and tables via [6].
- HOW: recurrent updates through a dense bundle adjustment (DBA) layer, on RAFT-style correlation.
- WHAT, KITTI ATE (from [6]):
  - DROID-VO averages 54.2 m. DROID-SLAM fails or diverges on 01 (344 m), 02 and 09.
  - Runtime: 17 FPS on KITTI on an RTX 3090; 20 GB VRAM on EuRoC [P, DPV-SLAM Tab. 2-3].
- Weaknesses [R from [6]'s tables]: it is memory-hungry, has no metric scale, and suffers large scale drift on long driving sequences.

**[6] Deep Patch Visual Odometry (DPVO)**: Teed, Lipson, Deng, **NeurIPS 2023** (verified on the neurips.cc poster page; arXiv 2208.04726). **[7] Deep Patch Visual SLAM (DPV-SLAM)**: Lipson, Teed, Deng, **ECCV 2024** (verified on the ECVA page; arXiv 2408.01654). Code princeton-vl/DPVO, **MIT** (weights trained on TartanAir). Read scope: DPV-SLAM full; DPVO abstract.
- WHY: DROID-level accuracy at a fraction of the cost, by tracking sparse patches instead of dense flow.
- HOW: recurrent patch-correlation updates plus a differentiable sparse BA. DPV-SLAM adds a proximity loop closure, plus a classical (DBoW-style) loop closure in DPV-SLAM++.
- WHAT:
  - DPVO runs at about 60 FPS with 4 GB, and DPV-SLAM at about 50 FPS with 5 GB, on an RTX 3090 (DPVO is "3x faster, 1/3 memory" vs DROID [A, abstract]). On KITTI, DPVO runs at 48 FPS and DPV-SLAM at 39 FPS [P, Tab. 2].
  - KITTI ATE: DPVO averages 53.6 m (113 m on 00, 123 m on 02, 0.68 m on 04). DPV-SLAM++ averages 25.7 m [P, Tab. 2].
- Weaknesses:
  - "DPV-SLAM, like most monocular systems, sometimes suffers from scale-drift in outdoor environments" [A, §5 Limitations].
  - Global BA cost is quadratic, so it is capped at 1000 keyframes [A, §5].
  - Proximity-based loop detection fails under strong scale drift [A, §4].
  - [R] Our clips have no loops (5-15 s), so DPVO is the relevant row. Its ATE on km-long KITTI sequences is dominated by scale drift, which a similarity fit removes for path shape but which **kills span**.

**[8] TartanVO**: Wang et al., **CoRL 2020** (from the arXiv journal-ref; arXiv 2011.00359). Code castacks/tartanvo, **BSD-3**. Read scope: full.
- WHY: a learned VO that generalises across cameras.
- HOW: PWC-style flow, then a pose network. An intrinsics layer is concatenated with the flow, and random crop/resize simulates 40-90° fields of view. Training is on synthetic TartanAir only. The translation loss is up-to-scale (normalised).
- WHAT, KITTI 06/07/09/10 averages: t_rel 5.48 %, r_rel 3.05°/100 m. DeepVO (trained on KITTI) gets 5.81 % and 6.41°/100 m; ORB-SLAM gets 12.16 % and 0.30°/100 m [P, Tab.]. About 40 ms per frame on a GTX 1080 [P].
- Weaknesses:
  - Frame-pair only, with no backend [A].
  - No scale [A].
  - Sometimes much worse than ORB-SLAM (TartanAir MH000: 4.88 vs 1.3 ATE) [P].
  - [R] Pose regressors drift in **rotation** about 10x more than geometric methods (3°/100 m vs 0.3°/100 m). If we regress yaw rate directly, we need far more in-domain data than KITTI. We have it (6.7 M frames vs about 23 k).
- **Key idea to transfer**: the intrinsics-layer input; our camera is fixed, so this matters little.

**[9] DeepVO**: Wang et al., **ICRA 2017** (from the arXiv comments; arXiv 1709.08429). Read scope: abstract, with numbers via [8].
- WHY: end-to-end pose regression with a recurrent CNN (FlowNet encoder + LSTM), supervised by ground-truth poses.
- WHAT: t_rel 5.81 %, r_rel 6.41°/100 m on KITTI test sequences [P, via TartanVO].
- Weaknesses: not first-hand. [R] It was trained on about 11 KITTI sequences, so its poor rotation accuracy is a data-scale result, not a ceiling. It is the closest prior art to our "supervised on telemetry" proposal.

**[10] DF-VO**: Zhan et al. (arXiv 2103.00933, the extended version of ICRA 2020). Code Huangying-Zhan/DF-VO, **MIT**. Read scope: full.
- WHY: learn only the parts that should be learned (flow and depth) and keep geometry (essential matrix / PnP) for pose.
- HOW:
  - An essential matrix from flow correspondences gives up-to-scale pose.
  - Scale is recovered by aligning triangulated depth with a scale-consistent depth CNN, using iterative inlier selection. Scale is initialised from the previous frame.
  - The depth CNN is trained with stereo or with a mono scale-consistency loss.
- WHAT, KITTI 09/10:
  - Average **t_err 1.65 %, r_err 0.35°/100 m** with stereo-trained depth; 1.85 % / 0.37° with mono-SC depth.
  - ORB-SLAM2 with loop closure: 3.25 % / 0.27°; without: 8.07 % / 0.30°. SfMLearner: 14.1 % / 4.66° [P, Tab. 1].
- Weaknesses:
  - Single-view depth has about 10 % relative error, so it is used only for scale [A].
  - Online depth fine-tuning was unstable because of scale fluctuations [A].
  - Fails under very poor exposure, where it falls back to a constant-velocity model [A].
- [R] This is the best published evidence that **about 2 % metric distance drift** is achievable from monocular video plus learned depth in driving. The depth net was trained in-domain on KITTI stereo.

**[11] D3VO**: Yang et al., **CVPR 2020** (from the arXiv comments; arXiv 2003.01060). Read scope: abstract_only.
- Deep depth, pose and photometric uncertainty inside DSO-style BA.
- Weaknesses: not assessed.

**[12] SfMLearner**: Zhou et al., **CVPR 2017** (arXiv 1704.07813). Read scope: abstract_only.
- The founding self-supervised depth + ego-motion work.
- 14.1 % / 4.66°/100 m on KITTI 09/10 [P, via DF-VO].
- Weaknesses: not assessed.

### 2.2 Optical flow

**[13] RAFT**: Teed & Deng (arXiv 2003.12039; ECCV 2020 from memory, not verified). Code **BSD-3**. Read scope: abstract.
- An all-pairs 4D correlation volume with recurrent refinement.
- KITTI F1-all 5.10 %, Sintel final EPE 2.855 [A, abstract].
- 141 ms per pair at 540x960 on an RTX 3090 [P, from SEA-RAFT Tab. 5].

**[14] SEA-RAFT**: Wang, Lipson, Deng, **ECCV 2024** (verified on ECVA; arXiv 2405.14793). Code princeton-vl/SEA-RAFT, **BSD-3**. Read scope: full.
- HOW:
  - A mixture-of-Laplace loss gives a **per-pixel uncertainty** (mixing weight α, scale β2).
  - It directly regresses the initial flow.
  - Rigid-motion pre-training on TartanAir.
- WHAT:
  - Latency at 540x960 on an RTX 3090: **S 47.5 ms, M 70.9 ms, L 108 ms**, vs RAFT 141 ms [P, Tab. 5]. "S runs at 21 fps on 1080p" [A]; the setup is not clearly reconciled with the 540p table.
  - Zero-shot KITTI Fl-all 12.9-14.2 % [P].
- Weaknesses:
  - Unexplained gap on the Sintel final pass [A].
  - TartanAir has limited motion diversity [A].
  - [R] Large displacements at 1080p and 90 m/s (more than 100 px near the bottom of the image) are at the edge of what these models were trained on.

**[15] FlowFormer**: Huang et al., **ECCV 2022** (from the arXiv comments; arXiv 2203.16194). **Apache-2.0**. Read scope: abstract.
- A transformer over cost-volume tokens. Sintel EPE 1.159 (clean) and 2.088 (final) [A].
- 335.6 ms per pair, 540p, RTX 3090 [P, via SEA-RAFT]. Too slow for us.

**[16] MemFlow**: Dong & Fu, **CVPR 2024** (from the arXiv comments; arXiv 2404.04808). **Apache-2.0**. Read scope: abstract.
- Real-time multi-frame flow with a memory of past motion. [R] It matches our temporally coherent video, but no runtime was verified.

**[17] WAFT**: Wang et al. (arXiv 2506.21526, 2026 revision). Code princeton-vl/WAFT, **BSD-3**. Read scope: full.
- Replaces the cost volume with high-resolution warping.
- Ranked 1st on Spring, Sintel and KITTI. Best zero-shot KITTI Fl-all is 9.9 %, vs the prior best of 11.1 [P].
- Latency 212-290 ms at 540p on a 3090, i.e. **slower than SEA-RAFT** [P, Tab. 2].
- Weaknesses: large displacements are handled only implicitly by attention [A].
- [R] For bulk processing of 11 M frames, SEA-RAFT-S (or an even lighter flow model) is the practical choice.

### 2.3 Feed-forward 3D reconstruction / pointmap SLAM (2024-2026)

**[18] DUSt3R** (arXiv 2312.14132) and **[19] MASt3R** (arXiv 2406.09756). Read scope: abstract.
- Pairwise pointmap regression, the basis of [20], [22], [23].
- Their CC BY-NC-SA lineage carries into derived models (see the licence column in §4).

**[20] MASt3R-SLAM**: Murai et al., **CVPR 2025 Highlight** (from the arXiv comments; arXiv 2412.12392). Code **CC BY-NC-SA 4.0**. Read scope: full.
- Real-time dense SLAM on MASt3R two-view priors: about **15 FPS on an RTX 4090**, 512 px input [A].
- WHAT: TUM ATE 0.030 m calibrated [P].
- Driving: it **timed out on all 11 KITTI sequences** in [21] Tab. 1 [P], and scored 122 m ATE on KITTI in ViPE [27] [P].
- Weaknesses: degrades with distortion; not all geometry is refined in global optimisation [A]. [R] Unsuitable for us.

**[21] VGGT-Long**: Deng et al., **ICRA 2026** (from the arXiv comments; arXiv 2507.16443). Code DengKaiCQ/VGGT-Long under the **VGGT License** (Meta, research-only terms). Read scope: full.
- WHY: VGGT runs out of memory beyond about 60-80 frames on 24 GB [A]. Chunk the sequence, align chunks with Sim(3), then close loops.
- HOW:
  - Overlapping chunks (overlap = chunk/2).
  - IRLS Huber Sim(3) alignment between chunks, using confidence-weighted points.
  - Global Levenberg-Marquardt over chunk Sim(3) poses.
- WHAT:
  - KITTI ATE averages 22.7-26.4 m for chunk sizes 60-120. VGGT, Fast3R and CUT3R run out of memory on full KITTI sequences (RTX 4090) [P, Tab. 1].
  - Waymo 200-frame segments: ATE **2.0 m** vs MASt3R-SLAM 5.6 m and CUT3R 9.9 m [P, Tab. 2].
  - Timing (chunk 75): **2.6-2.8 s per chunk**, about 27-29 frames/s for chunk processing [P, Tab. 5; the FPS figure is derived].
- Weaknesses:
  - "accumulated Sim(3) drift" across chunks without loop constraints [A, Fig. 6].
  - Revisits in the opposite direction are missed [A, Fig. 8].
  - [R] Calibration-free, so it does not exploit our known f = 980.

**[22] VGGT**: Wang et al., **CVPR 2025** (from the arXiv comments; arXiv 2503.11651). Weights under the **VGGT License** (non-commercial research terms). Read scope: full.
- 1.2 B parameters; frames resized to a 518 px long side.
- **Runtime/memory on H100**: 20 frames 0.31 s / 5.6 GB; 50 frames 1.04 s / 11.4 GB; 100 frames 3.12 s / 21.2 GB; 200 frames 8.75 s / 40.6 GB [P].
- No driving pose evaluation in the paper. Virtual KITTI is in its training set [A].
- Weaknesses: fails with substantial non-rigid deformation; drops under extreme rotations [A].

**[23] π³**: Wang et al., **ICLR 2026** (from the iclr.cc listing in search results; arXiv 2507.13347). Code **BSD-3**; weights **CC BY-NC 4.0** (README licence table). Read scope: full.
- WHY: drop VGGT's reference-view bias with a permutation-equivariant architecture that predicts affine-invariant poses and scale-invariant local pointmaps.
- WHAT:
  - Sintel ATE 0.074 vs VGGT 0.167 [P, Tab. 2].
  - **57.4 FPS on KITTI on one A800**, 959 M parameters (VGGT 43.2 FPS, CUT3R 6.98, Fast3R 65.8) [P].
  - **Output is up to scale** [A].
- Weaknesses: transparent objects; grid artefacts in uncertain regions [A, App. A.5].
- Training data has no driving set except GTA-SfM, MatrixCity and TartanAir [A, §3.4].

**[24] CUT3R**: Wang et al., **CVPR 2025** (verified on CVF open access; arXiv 2501.12387). **CC BY-NC-SA 4.0**. Read scope: full.
- A recurrent persistent state; outputs **metric-scale** pointmaps and poses [A]. Waymo is among its 32 training sets.
- 16.6 FPS at 512x144 on an A100 [P].
- Sintel ATE 0.213 [P].
- Weaknesses: "may eventually drift over very long sequences due to the absence of global alignment" [A]. Out of memory on full KITTI sequences [P, from 21].

**[25] Spann3R** (arXiv 2408.16061, venue unverified), **Fast3R** (CVPR 2025 per the arXiv comments; arXiv 2501.13928; **FAIR Noncommercial**), **StreamVGGT** (arXiv 2507.11539; CC BY-NC-SA), **TTT3R** (arXiv 2509.26645), **VGGT-SLAM** (arXiv 2505.12549; code BSD-2, but it uses VGGT weights).
- Read scope: abstract only for all of these. Weaknesses not assessed.
- Notable claims: TTT3R reaches 20 FPS on 6 GB for thousands of images [A, abstract]. Fast3R reaches 65.8 FPS [P, via π³].

**[26] MegaSaM**: Li et al., **CVPR 2025 oral** (verified on CVF open access; arXiv 2412.04463). Code mega-sam/mega-sam, **Apache-2.0** (depends on DepthAnything and UniDepth weights). Read scope: full.
- HOW:
  - A DROID-style differentiable BA.
  - Depth Anything disparity initialisation, metrically aligned with UniDepth.
  - A motion-probability map that downweights dynamic pixels.
  - Uncertainty-aware mono-depth regularisation, switched on only when parallax is poorly observable.
  - Focal length is optimised, and disabled when unobservable.
- WHAT: Sintel calibrated ATE 0.018 vs CasualSAM 0.036 [P]. KITTI ATE 25.4 m (in ViPE's table) [P].
- Weaknesses:
  - "camera tracking fails if moving objects dominate the entire image or if there is nothing for the system to track reliably" [A].
  - No varying focal length or strong distortion [A].
  - Training needed 4 days on 8xA100 [A]. Retraining would need external data.

**[27] ViPE (Video Pose Engine)**: Huang et al., NVIDIA (arXiv 2508.10934). Code nv-tlabs/vipe, **Apache-2.0**. Read scope: full.
- Explicitly targets dashcams.
- HOW: BA plus metric depth priors (Metric3Dv2 in all experiments), with dynamic masking via GroundingDINO + SAM + XMem.
- WHAT: **KITTI ATE 9.2 m** vs VGGT 23.8 m, MegaSaM 25.4 m, MASt3R-SLAM 122 m [P, Tab. 2].
- **3-5 FPS at 640x480 on an RTX 5090** [A].
- Weaknesses: noisy depth in textureless regions; falls back to metric depth where BA coverage is low [A]. [R] Too slow for us (4.5 M frames at 4 FPS is about 310 GPU-hours).

**[28] Depth Anything 3**: Lin et al., **ICLR 2026** (from the ICLR proceedings link; arXiv 2511.10647). Read scope: full.
- A plain DINOv2 transformer that predicts depth + ray maps for any number of views.
- **A100 throughput at 504x336**: Giant 37.6 FPS, Large 78.4, Base 126.5, Small 160.5 [P].
- Pose AUC3 beats VGGT and π³ on 4 of 5 indoor/object sets [P]. No driving pose benchmark.
- Licences: DA3-Small/Base **Apache-2.0**; Large/Giant **CC BY-NC 4.0**; **DA3METRIC-LARGE Apache-2.0**, where metric depth = focal x out / 300 [repo README].
- **DA3-Streaming** (sliding window, < 12 GB) was released in the repo; no paper numbers are available.
- Weaknesses: dynamic scenes are future work [A, conclusion].

**[29] MapAnything** (3DV 2026 per the arXiv comments; arXiv 2509.13414; code Apache-2.0, weight licence not checked).
- Feed-forward metric reconstruction that accepts optional intrinsics. Read scope: abstract_only.

**[30] 2026 hybrids, all abstract_only**:
- HyVGGT-VO (2604.02107): a classical flow front end switching to VGGT.
- Scal3R (2604.08542): test-time-trained global context for long sequences.
- Dynamic Visual SLAM with a General 3D Prior (2512.06868): patch BA + a feed-forward model for dynamic masking and depth-based scale.
- FoundationVIO (2610.14951): IMU-enforced metric scale for feed-forward VO. It confirms that "GFM predictions are up-to-scale" [A, abstract].

### 2.4 Metric depth / scale

**[31] Metric3Dv2**: Hu et al., **TPAMI 2024** (from the journal-ref; arXiv 2404.15506). **BSD-2**. Read scope: abstract.
- A canonical-camera-space transform resolves metric ambiguity across focal lengths [A].
- [R] Our f = 980 is known, which suits this design.

**[32] UniDepth / UniDepthV2**: **CVPR 2024** (verified on CVF open access; arXiv 2403.18913) and arXiv 2502.20110. **CC BY-NC 4.0**. Read scope: abstract.
- A self-promptable camera module. V2 notes that MMDE "fail[s] to generalize to unseen domains even in the presence of moderate domain gaps" [A, abstract].

**[33] Depth Pro**: Bochkovskii et al., **ICLR 2025** (from the arXiv comments; arXiv 2410.02073). Apple licence (custom). Read scope: abstract.
- 2.25 MP metric depth in 0.3 s [A]. [R] Too slow for every frame.

**[34] Depth Anything V2**: **NeurIPS 2024** (from the arXiv comments; arXiv 2406.09414). Small **Apache-2.0**; Base/Large/Giant **CC BY-NC 4.0**. Read scope: abstract.

**[35] "What the Averages Hide"**: Jiang et al. (arXiv 2611.20518, Nov 2026). Read scope: abstract.
- Across 11 recent metric-depth models, the best still has a **7.7 % per-image failure rate** (δ1 < 0.5), and **78.8 % of failures have intact structure but wrong scale** [A, abstract].
- [R] Strong evidence against relying on zero-shot metric depth for a 1-2 % span target.

**[36] Ground-plane scale**:
- Zhou et al., T-ITS (from the arXiv comments; arXiv 1903.00912).
- Tian et al. (arXiv 2101.05995).
- **Camera Height Doesn't Change (FUMET)**, Kinoshita et al., **ECCV 2024** (arXiv 2312.04530).
- Gamma-from-Mono, 3DV 2026 (arXiv 2512.04303).
- Read scope: abstract_only for all.
- Common idea: a constant camera height above the road plane fixes metric scale. FUMET learns metric depth from driving video alone by enforcing a consistent camera height.
- [R] This is directly applicable. The F1 camera height is fixed per car, and we can **learn it from telemetry** instead of assuming it.

### 2.5 Ego-speed regression, dashcams, F1, uncertainty, blur

**[37] Ego Vehicle Speed Estimation using 3D Convolution with Masked Attention**: Mathew & Khalid (arXiv 2212.05432, no venue). Read scope: abstract only (it has no numbers).
- A 3D-CNN that regresses ego speed from a single forward camera (nuImages, KITTI).
- [A] notes that very little prior work exists on monocular ego-speed.

**[38] comma.ai speed challenge** [G]: commaai/speedchallenge (deprecated).
- Task: 20 fps dashcam, 20,400 training frames, scored by MSE. "<10 is good. <5 is better. <3 is heart" [G, README].
- Public solutions use dense flow (Farnebäck / PWC-Net) + a small CNN. They report validation MSE of about 1-5 and warn that **flow-to-speed needs depth** and that models **generalise poorly to a new video** [G, voof README].
- [R] Lesson: flow + CNN works in-domain, but cross-video generalisation is the failure mode. Our 29 sessions and 23 circuits mitigate this; the 3 test-only circuits are the stress test.

**[39] Exploiting Motion Prior for Dashcam Pose** (arXiv 2409.18673) and **[40] Large-scale visual SLAM for in-the-wild videos** (arXiv 2504.20496).
- Read scope: [39] abstract; [40] full.
- [39] learns a forward-motion/turn prior to regularise pose under blur and dynamic objects.
- [40] lists the failure modes: **rapid rotation, pure forward motion (small parallax), textureless regions, dynamic objects** [A]. Its fixes are focal estimation from early frames, Mask2Former dynamic and sky masks, and Metric3D-regularised BA.
- Weaknesses of [40]: no ground-truth poses ("GPS tracks are rough") and no ATE [A].

**[41] VROOM**: Yadav et al. (arXiv 2508.17172; a class project). Read scope: full. **This is the only F1-onboard VO paper found.**
- Data: 2023 Monaco onboard footage, 1280x720 at 50 fps, downsampled to 512x144 at 24 fps.
- Findings, all qualitative (there are no metrics):
  - Masking the static car region was essential [A].
  - **Below about 12 fps, reconstruction is "terrible"** [A].
  - DROID-SLAM gave no usable output. AnyCam "consistently failed to recover plausible camera trajectories", especially in turns [A]. MonST3R recovered individual corners well, but drifted and did not close the lap [A].
  - Even an H200 could not hold the whole video at 1 fps [A].
- Weaknesses: no quantitative evaluation; contradictory description of the mask [R].

**[42] Uncertainty**:
- Consistent covariance from DPVO via a factor graph on its implicit layer (arXiv 2403.13170, IROS submission). Read scope: abstract.
- MBA-VO, motion-blur-aware VO (arXiv 2103.13684; ICCV 2021 from memory, not verified). Read scope: abstract.
- SEA-RAFT's Laplace-mixture flow uncertainty [14].

---

## 3. Theme clusters

1. **Geometric VO and deep-BA VO** (ORB-SLAM3, DSO, DROID, DPVO/DPV-SLAM, MegaSaM, ViPE). Rotation drift is about 0.3°/100 m and runtime is real-time on one GPU. Scale is unobservable, and on driving data scale drift dominates ATE (DPVO 54 m average on KITTI). Metric scale comes only from external priors such as metric depth (ViPE, MegaSaM) or a known camera height.
2. **Feed-forward pointmap / geometry transformers** (DUSt3R to VGGT, π³, CUT3R, DA3, MapAnything, VGGT-Long, TTT3R). These are fast (π³ 57 FPS, DA3-Small 160 FPS) and robust, but bounded by chunk length and memory. They are up to scale (VGGT, π³) or have weakly reliable metric scale (CUT3R, DA3-Nested). Most weights are **non-commercial**. Their driving performance relies on chunk alignment (VGGT-Long reaches 2 m ATE on 200-frame Waymo segments).
3. **Learned pose regression and supervised ego-speed** (DeepVO, TartanVO, the comma.ai-style flow-CNN, 3D-CNN ego-speed). Cheap and trivially scale-aware when supervised. Historically poor on rotation (3-6°/100 m) and cross-domain generalisation, but always data-starved (KITTI-size).
4. **Optical flow** (RAFT, SEA-RAFT, WAFT, MemFlow, FlowFormer). The SEA-RAFT family offers the best speed/accuracy trade-off plus per-pixel uncertainty. The newest models (WAFT) are more accurate but slower.
5. **Metric scale** (Metric3Dv2, UniDepthV2, Depth Pro, DAv2 / DA3-Metric, ground-plane / camera-height methods). Zero-shot metric depth still fails per image about 8 % of the time, mostly on scale [35]. Camera-height constancy is the strongest geometric prior for vehicles.
6. **Robustness to blur, rolling shutter and dynamics** (DSO-RS, the Yang et al. RA-L study, MBA-VO, MegaSaM motion maps, ViPE semantic masks). No paper evaluates at 50-90 m/s on a car. VROOM is the only F1 work, and it is qualitative.

---

## 4. Quantitative evidence table

| Method | Setting | Translational drift / ATE | Rotational drift | Runtime (GPU) | Memory | Metric scale? | Weights licence |
|---|---|---|---|---|---|---|---|
| ORB-SLAM2, no LC | KITTI 09/10 | 8.07 % t_err; ATE avg 69.7 m (fails on 01) | 0.30°/100 m | CPU real-time | – | No | GPL-3.0 (ORB-SLAM3) |
| DSO | KITTI 09 | ATE 52.2 m | – | CPU real-time | – | No | GPL-3.0 |
| DF-VO (stereo-trained depth) | KITTI 09/10 | **1.65 %** t_err | 0.35°/100 m | n/r | – | Yes (in-domain depth) | MIT code |
| TartanVO | KITTI 06/07/09/10 | 5.48 % (scale aligned to GT) | 3.05°/100 m | 40 ms/frame (GTX 1080) | – | No | BSD-3 |
| DeepVO (supervised on KITTI) | KITTI 06/07/10 | 5.81 % | 6.41°/100 m | n/r | – | Yes (learned) | – |
| SfMLearner | KITTI 09/10 | 14.1 % | 4.66°/100 m | – | – | No | – |
| DROID-VO / DROID-SLAM | KITTI 00-10 | ATE 54.2 m / fails on 3 seqs | – | 17 FPS (3090) | 20 GB (EuRoC) | No | BSD-3 |
| DPVO | KITTI 00-10 | ATE 53.6 m | – | **48-60 FPS (3090)** | **4 GB** | No | MIT |
| DPV-SLAM++ | KITTI 00-10 | ATE 25.7 m | – | 39 FPS (3090) | 5-7 GB | No | MIT |
| VGGT-Long (chunk 60-90) | KITTI 00-10 / Waymo 200 f | ATE 22.7-26.4 m / **2.0 m** | – | ~28 frames/s (4090; derived) | 24-48 GB | No | VGGT License (NC) |
| ViPE | KITTI | ATE **9.2 m** | – | 3-5 FPS (5090, 640x480) | n/r | Yes (Metric3Dv2) | Apache-2.0 |
| MegaSaM | KITTI (via ViPE) / Sintel | ATE 25.4 m / 0.018 | – | ~1 s per short clip | n/r | Partly (UniDepth) | Apache-2.0 code |
| VGGT | (no driving eval) | – | – | 100 frames 3.1 s (H100) | 21 GB @100 f, 41 GB @200 f | No | VGGT License (NC) |
| π³ | Sintel / KITTI speed | ATE 0.074 (Sintel) | – | **57.4 FPS (A800)** | n/r | No | CC BY-NC 4.0 |
| CUT3R | KITTI speed / Sintel | ATE 0.213 (Sintel); OOM on full KITTI seqs | – | 16.6 FPS (A100, 512x144) | n/r | Yes (claimed) | CC BY-NC-SA |
| MASt3R-SLAM | KITTI | timeout (all seqs) / 122 m (ViPE) | – | 15 FPS (4090) | n/r | No | CC BY-NC-SA |
| DA3 (S/B/L/G) | indoor pose AUC | best AUC3 | – | **160 / 127 / 78 / 38 FPS (A100, 504x336)** | 80 GB holds 4000/2100/1500/900 imgs | Metric variant | S/B & Metric-L Apache; L/G NC |
| SEA-RAFT S/M/L | flow, 540x960 | KITTI Fl-all 12.9-14.2 % zero-shot | – | **47.5 / 70.9 / 108 ms (3090)** | – | – | BSD-3 |
| WAFT | flow, 540p | Fl-all 9.9 % zero-shot | – | 212-290 ms (3090) | 7-9 GiB train | – | BSD-3 |

Notes:
- "n/r" = not reported.
- KITTI sequences are about 0.5-5 km long, while our clips are about 385 m with no loops. Over such short windows, ATE is dominated by local scale error [R].

**Feasibility for 4.5 M test frames (plus 6.7 M train frames if we use VO as a training feature) on A100s** [R, extrapolated from the numbers above, assuming A100 ≈ 3090/4090 speed]:
- DPVO at full 50 fps: about 21-26 GPU-hours (test); about 10-13 h at stride 2.
- π³ at stride 5 (10 fps): about 2-4 h.
- VGGT-Long at stride 5: about 9 h.
- SEA-RAFT-S at 540p on every frame: about 60 h test, about 150 h train+test, so it needs lower resolution or a stride.
- ViPE: about 250-400 h, **infeasible**.
- **1080p H.264 decode of 11 M frames is likely the real bottleneck and must be benchmarked on the HPC** (NVDEC vs ffmpeg CPU). Not verified.

---

## 5. Gaps (what the literature does not give us)

1. **No quantitative VO benchmark at racing speeds** (50-90 m/s, 1.8 m per frame). VROOM is qualitative only, and drone-racing VIO uses IMUs.
2. **No published per-frame metric speed + yaw-rate regressor trained at our scale** (millions of frames with telemetry). DeepVO and TartanVO-era evidence is from data-starved regimes.
3. **No metric-depth model is validated on onboard racing views**, where the car body or halo occludes the lower image and the camera sits about 1 m high at a steep angle to the road [R]. Generic MMDE still fails about 8 % per image on scale [35].
4. **Rolling-shutter and vibration effects on learned VO are uncharacterised** (only DSO-RS and the RA-L study, both geometric).
5. **Licence gap**: the best feed-forward models (VGGT, π³, CUT3R, MASt3R, Fast3R, UniDepth, DA3-L/G) are non-commercial. That is probably acceptable for a class Kaggle competition, but it needs a rules check.

---

## 6. Cross-domain transfers and back-of-envelope geometry [R]

- **Yaw from far-field flow.** Rotation-induced flow is depth-independent: Δu ≈ f·Δψ. A 60°/s corner gives 980 x (1.047/50) ≈ 20.5 px per frame at 1080p, which is very well conditioned. Translation contaminates near points, so restrict the flow to the upper / far band, or fit flow = rotation + focus-of-expansion. Random per-frame noise of 1e-4 rad integrates to only about 0.1° over 400 frames, so **bias** (rolling shutter, lateral slip vs heading) is the issue, and supervised training on telemetry heading removes it.
- **Effect of yaw drift on the scored path.** A heading drift growing linearly to Δ over a clip bends the path into a parabola. After a similarity fit on the 6 points (25-75 %, about 190 m), the residual RMS is about 0.298·(Δ/2L)·(L'/2)². For Δ = 2° and L = 385 m this is about 0.12 m, or 0.06 % of path length. **s_path is insensitive to yaw drift**, but map matching (track ID, unseen circuits) needs heading-change *profiles* to be right to within a few degrees per corner.
- **Speed from ground-plane flow.** A ground point at depth Z sits at y = f·h/Z below the horizon, so v = f·h·ẏ/y². Metric scale needs only the camera height h, which is fixed per car mount. This transfers the ground-plane scale idea [36] and FUMET: **learn h (or the whole mapping) from telemetry**. The lower image band is partly occluded by the car body, so use the visible road ahead (about 5-30 m).
- **Distance without scale, via map matching.** Integrated yaw gives heading vs time, and the reference map gives heading vs arc length. Aligning the two (DTW / correlation) yields arc length vs time, i.e. distance and speed **without any metric VO**, wherever the clip contains a corner. Straights need the speed estimate. This connects to Stream C.
- **Frame-rate trade-off.** At 90 m/s, stride 1 means 1.8 m per frame. Near-road flow exceeds 100 px at 1080p, so flow should run at 1/2-1/4 resolution with stride 1 (displacements shrink proportionally). Stride 2-5 is fine for yaw on far features and for feed-forward models. VROOM reports failure below about 12 fps [A].
- **Laplace / heteroscedastic heads** (SEA-RAFT) carry over to speed and yaw-rate regression and give per-frame σ for Kalman smoothing and map-matching weights.

---

## 7. Proposals for our task (re-weighted for the official metric)

### P1 (primary): supervised metric speed + yaw-rate regressor trained on telemetry
- **What**: a per-frame-pair (or short window) network that predicts v (m/s) and ψ̇ (deg/s) with Laplace NLL uncertainty.
  - Inputs: frames t and t+1 (or t-2..t+2) at about 480x270 to 640x360. Mask the static car/halo region; it is fixed per camera, so it can be estimated from per-pixel temporal variance on training clips [R].
  - Backbone options:
    - (a) a small CNN on stacked frames, trained from scratch on 6.7 M frames;
    - (b) frozen or fine-tuned DA3-Small / DAv2-Small features (both Apache-2.0) + a temporal conv;
    - (c) SEA-RAFT-S flow at reduced resolution + a CNN.
  - Add a clip-level head that predicts total distance directly. A temporal transformer over per-frame features reduces integration bias.
- **Labels**: speed from telemetry; yaw rate = d(heading)/dt, low-pass filtered. Distance = Σ v·dt is consistent with span (path length / map span = 1.0007).
- **Why it fits**: supervised metric scale from in-domain data. The fixed camera and identical cameras across cars make the camera-height prior implicit. 6.7 M frames vastly exceeds DeepVO/TartanVO-scale data. Cost per frame is tiny compared with any SLAM.
- **Targets**: distance error ≤ 1-2 % (DF-VO's 1.65 % on KITTI is the published reference), heading-change error ≤ 2-3° per corner.
- **Feasibility (A100 40 GB, 2-3 weeks)**:
  - Training on a subsample (every 5th frame pair, about 1.3 M pairs) at 480x270 takes a few GPU-hours per epoch [R].
  - Inference over 4.5 M test frames is bounded by video decoding.
  - Status: **feasible**.
- **Failure modes**:
  - Session/lap leakage (use grouped CV by session).
  - Unseen circuits (Dutch, Miami, São Paulo): appearance shift. Mitigate with flow-like inputs and colour/blur augmentation.
  - Night races, tunnels (Monaco), and occluding cars ahead.
  - Speed-dependent motion blur. The model may learn blur-to-speed shortcuts that do not transfer [R].
  - Yaw bias in long corners from lateral slip; heading ≠ velocity direction, but telemetry "heading" defines the target either way.
- **Landing plan**:
  - (1) Decode a 1/5 subsample of training clips at 480x270 and cache it.
  - (2) Baseline: SEA-RAFT-S flow on a 200-clip pilot, plus a closed-form yaw (far-field) and ground-plane speed with h fitted to telemetry. This gives an analytic lower bound on error.
  - (3) Train the CNN / DA3-Small regressor with grouped CV and report distance error %, s_span and heading-profile correlation.
  - (4) Calibrate σ.
  - (5) Hand per-frame (v, ψ̇, σ) to Stream C map matching.
- **Fallback**: the per-track/per-position speed prior (s_span ≈ 0.58) blended by learned σ.

### P2 (diagnostic / unseen-track fallback): off-the-shelf DPVO with metric scale injected from P1 or ground-plane geometry
- **What**: run DPVO (MIT; about 60 FPS / 4 GB; f = 980 given) at stride 1-2 and 1/2 resolution with the car mask, giving an up-to-scale SE(3) trajectory. Take the yaw profile from DPVO and the scale from P1 speed or a fitted camera height.
- **Why**: geometric rotation drift is about 0.3°/100 m with no training, so it gives an **independent heading profile** to cross-check map matching on the 3 unseen circuits, where an appearance-trained P1 could fail.
- **Feasibility**: about 10-25 A100-hours for the test set. Run it only on test clips, plus a few thousand train clips for validation.
- **Failure modes**:
  - Highway-like straights (KITTI 01-style failures), low texture, blur, and cars ahead.
  - DPVO weights come from TartanAir. That is allowed (pretrained), but **fine-tuning on TartanAir would be external data**. Fine-tuning DPVO on our own clips is permissible but needs ground-truth poses; we have planar x, y and heading, which give SE(2) supervision.
- **Fallback**: π³ chunks at stride 5 (57 FPS, but CC BY-NC weights), up to scale, used only for the heading profile.

### P3 (hybrid, recommended final form): P1 regressor + geometric consistency + map-matching fusion
- **What**: fuse P1 (v, ψ̇, σ) with the DPVO / closed-form flow yaw in a 1-D Kalman/RTS smoother with vehicle dynamics priors (|a| limits, speed ≥ 0). Then align the heading-vs-time curve to each candidate map's heading-vs-arc-length curve (Stream C), which yields track, start fraction, and a distance re-estimate from corners. The final span combines P1-integrated distance with map-aligned distance, weighted by σ.
- **Why**: corners make distance observable without metric scale, and straights need P1. Fusion also guards the track-ID gate.
- **Feasibility**: the smoother and DTW are CPU-cheap. The cost is P1 plus optional P2.
- **Failure modes**: clips that are mostly straight (Monza, Baku, Las Vegas, Jeddah-style), where map alignment is ambiguous, so rely on P1 and appearance.

**Not recommended** [R]:
- ViPE / MegaSaM over all clips (too slow).
- MASt3R-SLAM (fails on KITTI).
- Zero-shot metric depth (DA3-Metric, UniDepth, Depth Pro) as the *primary* scale source, because of the per-image scale failures in [35]. Use it at most as a feature or sanity check.
- Retraining any VO model on TartanAir or KITTI (external data, banned).

---

## 8. Explicit list of reader-inferred claims ([R])

1. Racing-specific conclusions (F1 rolling shutter, about 1 m camera height, fixed car mask, identical camera mounts across cars) are assumptions to verify on the video.
2. The s_span sensitivity numbers (1 % to 3.9 m to 0.94, etc.) and the +0.045-0.054 per-clip gain are my arithmetic on the official formula and the 385 m median.
3. The parabola residual (0.12 m for 2° drift) and the s_path insensitivity to yaw drift are my derivation, assuming the path length counts only the 25-75 % section.
4. The rotation-flow magnitudes and the yaw noise integration (0.1° over 400 frames) are my estimates.
5. All GPU-hour estimates extrapolate 3090/4090/A800/H100 numbers to the A100. Decode cost is unknown.
6. "Pose regressors' poor rotation is a data-scale artefact": a hypothesis; the DeepVO/TartanVO evidence is from about 23 k frames.
7. Map-matching distance from corners (P3) is untested.
8. The VGGT-Long FPS (~28) is my derivation from its per-chunk timings.
9. That non-commercial weight licences are acceptable under the competition rules is unverified.
10. Venues marked "from memory, not verified" (ORB-SLAM3 T-RO, DSO TPAMI, RAFT ECCV, MBA-VO ICCV) are not asserted in the .bib. The BibTeX entries are the arXiv @misc records.

## 9. Methods needing external training data (flag)
- Retraining or fine-tuning DPVO, DROID-SLAM, TartanVO or SEA-RAFT on TartanAir / KITTI / Sintel, MegaSaM's motion-probability training, and FUMET-style training on KITTI would all use external data. Use **only the released pretrained weights**, and fine-tune only on competition data.
- Training P1 uses only competition telemetry: OK.

## 10. Gray literature used
- commaai/speedchallenge README; antoninodimaggio/voof README (flow + CNN speed regression, poor cross-video generalisation).
