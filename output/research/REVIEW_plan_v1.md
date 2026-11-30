# Phase-5 review of PLAN.md (v1, 2026-11-30)

Roles applied: deep-research `devils_advocate_agent` (3 checkpoints), `editor_in_chief_agent`, and the
scientific-critical-thinking appraisal workflow (question/unit → evidence → design/analysis → synthesis → traceable critique).
Reviewed text is treated as data. No file other than this one was modified.

**Verdict: MAJOR REVISION.** The architecture is sound and well grounded. It does not need a redesign. But the
validation protocol, which the plan says is "fixed before any modelling", cannot be run as written. The plan also
optimises the "stricter" metric reading while its error budget uses the lenient one. Some literature and simulation
numbers are reported more favourably than their sources support. The fix is a bounded rewrite of §4 and §6, plus about
15 line edits (§E).

Reviewer re-runs (all local, no network):
- `analysis/eda5_budget.py`: reproduced the §1 table exactly.
- Re-ran the same script with the 6-point path length (scratch copy): the new numbers are in §E, edit 6.
- Read `metric_probe.log`, `overlap_stats.log`, `group_recordings.log` and `C_scripts/results/official_summary.md`.
- Unit-tested `src/metric.py` (§A.2).
- Measured lap-coverage holes and per-clip total turning from train metadata. This is a new finding, in §B.2.

---

## A. Claim audit

### A.1 Numbers and provenance tags in PLAN.md

Status codes: OK = matches the source. MIS = mismatch. OVER = overclaim or wrong scope. PROV = missing or
wrong provenance. INF = an inference stated as fact.

| # | PLAN.md location / claim | Source checked | Status | Note |
|---|---|---|---|---|
| 1 | §1: "s_start → 0 at 100 m, s_span → 0 at 60 m, s_path → 0 at 20 %"; weights 0.10/0.25/0.15/0.50 | CONTEXT official section | OK | |
| 2 | §1 fact 1: 0.9 m RMS, scale 1.0004, non-linearity 1e-5 | CONTEXT EDA 1 (300 clips) | OK | Add "n = 300 clips". |
| 3 | §1 fact 2 budget table (0.996 / 0.978 / 0.952 / 0.895 / 0.911) | `eda5_budget.py` re-run | OK, but inconsistent with the plan's own policy | Computed with the **full-clip** path length (`tl = full`), while §1 and §4 say "we plan for the stricter reading". See edit 6 for the 6-point numbers. The `true_se_prof` row builds its mean speed profile from all clips, including the clip being scored. This in-sample effect is small but should be noted. |
| 4 | §1: "straight line 0.59, constant-speed arc 0.78, arc 50 m off 0.72" | `metric_probe.log` | OK numbers, MIS label | These are mean **s_path** values. The table just above them shows **total clip** scores, so the two are easy to confuse. |
| 5 | §1: "getting fraction(t) right is worth up to ~0.2 of the path term" | probe: 0.983 − 0.780 | OK | Also state it as clip score: ≈ 0.10 of the clip (0.5 × 0.20). |
| 6 | §1 fact 3: "≈13 % if uniform over circuits" | arithmetic (3/23) | INF, weak | Train counts per circuit vary 9× (245–2,255), so "uniform" is not a credible prior. Stream E gives 5–30 %. Quote that range. |
| 7 | §1 fact 4: "11,116 recording groups" | `group_recordings.log`, E §0.1–0.2 | MIS (terminology) | E calls them **overlap groups** (sub-lap chains: median 8.7 % of a lap, 7,934 singletons). E says the true recording unit, (session, driver, lap), *cannot* be recovered from metadata. Calling them "recording groups" hides the CV problem in §B.3. |
| 8 | §1: 47.9 % of clips overlap; ≈47 % test overlap [inferred] | `overlap_stats.log` | OK, tagged | Add E's own caveat: the model fails for Hungary (0.6 %) and Austria (3 %), which suggests heterogeneous clip cutting. The 47 % is a clip-weighted mean dominated by Las Vegas (82 %) and Qatar (54 %). |
| 9 | §1 targets (ID ≥ 99.5 %, start ≤ 5 m, etc.), "our arithmetic" | A §0.1 / A §8 item 13 | PROV | These are design targets, not derivations. Tag them [target]. |
| 10 | §2: "Sattler CVPR'19: pose regression ≈ retrieval, never consistently better [lit]" | A: "read scope: abstract_only" | PROV | Add "(abstract-level; street/indoor data, not racetracks; A §8 item 3)". |
| 11 | §2: "MegaLoc/BoQ (MIT) zero-shot [lit]" | A P8 and A §8 item 4 | OVER | Zero-shot results exist only on urban VPR benchmarks. A §8 states "No racetrack evaluation exists". Transfer is [inferred]. |
| 12 | §2: "DPVO/DROID ≈ 54 m ATE on KITTI from scale drift" as evidence that no VO "reaches 1–2 % scale" | B [6], [5]; B table | OVER / unit mix | 53.6 m and 54.2 m are absolute ATE on km-long sequences, not a % scale error. The authors say only "sometimes suffers from scale-drift"; "dominated by scale drift" is reader-inferred [R]. |
| 13 | §2: "DF-VO 1.65 % with in-domain depth" | B table | OK | KITTI 09/10, stereo-trained depth. |
| 14 | §2: "metric-depth models fail on scale [lit, 2611.20518]" | B [35]: abstract only | OVER | The source says the best of 11 models has a 7.7 % per-image gross-failure rate (δ1 < 0.5), and 78.8 % of those failures are scale errors. "Fail on scale" overgeneralises. Write "not shown to reach 1–2 % scale; gross scale failures in 7.7 % of images for the best model [lit, abstract]". |
| 15 | §2: "DPVO (MIT, ~60 fps)" | B [6] | Scope | 60 FPS is on an RTX 3090 at benchmark resolution; it is 48 FPS on KITTI. It is not measured at our resolution or on an A100. |
| 16 | §2: "rotation drift ~0.3°/100 m [lit]", attached to "DPVO or learned yaw rate" | B [1], [8] | MIS | 0.3°/100 m is the **ORB-SLAM** r_err from third-party tables (ORB-SLAM3 read abstract-only). DPVO's r_err is not quoted. Learned pose regressors drift about 3°/100 m (TartanVO), which B flags as roughly 10× worse. The figure must not be attached to "learned yaw rate". |
| 17 | §2: "VROOM: car masking essential, fails < 12 fps [lit]" | B [41] | PROV / tier | VROOM is a non-peer-reviewed class project with qualitative findings only. Tag it [lit, gray, qualitative]. |
| 18 | §2 geometry row: "88 % track top-1 on real profiles at moderate VO noise, 80–86 % on Dutch/Miami/SP" | `official_summary.md` | OVER (best-of selection) | 88 % is demean/D0 on seen telemetry (detrend: 84.5 %; Bayes decoder: 86–87 %). The 80–86 % range spans the demean and detrend variants on only **n = 90 synthetic** clips (95 % CI ≈ ±8 pp). No single configuration gets both 88 % and 86 %. The matched control for the unseen synthetic clips is seen_synth, which gets **69–73 %**, not 88 %. |
| 19 | §2: "8 % when < 20° of turning; top-50 % confident ≈ 100 %" | C §0 item 2 (v1) | MIS (version) | These are **v1** numbers (24 maps, circular start error), not the v2 official-metric run. C also notes that all 600 real clips have ≥ 20° of turning, so the 8 % comes from synthetic straights only. See §B.2. |
| 20 | §2: "Vaze ICLR'22; Chao ECCV'16; Brubaker CVPR'13 [lit]" | E §5, C D4 / A2 | OK | |
| 21 | §2: "classification beat regression on 13/16 backbones for angles [lit]" | D (2603.25351, abstract) | OK, scope | This is for angle estimation, read at abstract level. Its transfer to lap position is [inferred]. |
| 22 | §2: "V-JEPA 2 leads SSv2 motion [lit]", used to justify V-JEPA 2 for speed and yaw | D A1 | OVER | SSv2 is a temporal action-recognition benchmark, not metric ego-motion. Using it for a speed regressor is [inferred]. Optical flow plus the fixed camera height (FUMET idea, B [36]) is the more physical prior. |
| 23 | §2: "~1,000 circular lap bins" next to "never circular" | D §0.3 vs C/E | MIS (internal) | D wrote this before the finding that no clip crosses start/finish (0/15,240). Circular soft labels put mass across the S/F line, where no clip can be. Use non-circular soft labels. |
| 24 | §2: "Train/test domain shift is small here (same season, same cameras) — favourable [inferred]" | none | INF, partly wrong | It does not hold for the 3 unseen circuits, which are exactly where the motion head matters most (§B.1 C1-3). |
| 25 | §4: "LB public-minus-private noise ≈ 0.007 SD [inferred, stream E]" | E §4.2 | OK | Add E's caveat that within-session correlation makes the true noise larger. |
| 26 | Preamble: "~250 verified references" | bib counts 56+53+33+47+57 = 246 | OK | |
| 27 | §3/§7: "≈ 11 M 1080p frames", "6.7 M labelled train frames" | train.csv: 6.68 M train frames; about 11.3 M total | OK | |
| 28 | §8 compute "10–25 GPU-h decode+embeddings" | D §0.1: 1–2 A100-h decode + ~2 h ViT-L | OK (conservative) | Correctly marked unmeasured. |
| 29 | Not in the plan: organiser zero-shot baseline 0.75 (6.4 m, 9 m, 8.5 %) | CONTEXT | Missing | This is a useful external anchor, and it supports the 6-point reading (see edit 6). |

### A.2 `src/metric.py` against the official formula

- **Fit direction: correct.** `similarity_fit(P=pred, Q=true)` fits pred onto truth, as the official text specifies
  ("similarity … fit onto truth"). The Umeyama solution for row vectors (A·R ≈ B, R = U D Vᵀ from SVD(AᵀB),
  s = tr(SD)/‖A‖²) is right. Unit tests:
  - a rotated, scaled and translated copy gives RMSE 4e-14;
  - a reflected copy gives RMSE 37 with reflection disallowed and 4e-14 with it allowed;
  - the RMSE is measured in truth units (metres), as required.
- **Reflection guard: correct.** `np.sign(det) or 1.0` handles det = 0.
- **Degenerate prediction: scale-variance bug (minor).** The threshold `va < 1e-12` is absolute. A valid prediction
  in very small units (for example, metres × 1e-7) is treated as a single point: e = 0.498 instead of 0. The official
  scorer is scale-invariant, so use a relative threshold (`va < 1e-12 * max((B**2).sum(), 1e-12)`). The official
  behaviour on a truly degenerate prediction is unknown (it may be NaN). Our submissions must therefore never contain
  6 identical points: the sample submission's -1 rows are exactly that case.
- **NaN handling: incomplete.** A NaN `fraction_start` or `fraction_end` gives a NaN clip score, and the plain mean
  then becomes NaN (`clip_scores([True],[nan],...)` returns `[nan]`). Only the path term is NaN-guarded. Add an
  assert, or map NaN to 0 with a warning. The submission validator in P0.4 must reject NaN, as the plan says.
- **Track string comparison** is not NFC-normalised. This is correct for emulating Kaggle, but the validator must
  enforce NFC `2025_são_paulo`, because the map filename is decomposed (NFD).
- **Default `path_len="full"`** contradicts §4 ("we optimise the stricter"). Flip the default to `"six"`, or make
  `score()` require the argument.
- **`per_track=True`** implements one reading of "track-weighed" (a mean of per-true-track means). E §4.1 shows this
  reading changes the optimal track rule (divide by n̂_k). The plan lists the ambiguity but never hedges against it in
  the decoder.
- Start and span: `L*|Δf|`, non-circular, using the true-track lap length. This matches the official formula.

---

## B. Devil's advocate

### Checkpoint 1: scope and method

**Verdict: REVISE.**

**C1-1 (Major): Phase ordering is asserted, not computed.** §5 says "ordered by expected score per GPU-hour" but gives
no expected gains. The 6-point budget (edit 6) supports a rough calculation on seen tracks, track correct:
- span from the speed prior alone loses 0.074 of clip score (s_span 0.505);
- timing from the mean speed profile, with the true start and end, loses 0.042;
- each 1 pp of track ID loses about 0.009;
- an unseen-circuit clip sent to the wrong track loses about 0.85.

With an unseen share of 5–30 %, the open-set route is worth 0.04–0.25 of the final score. That is more than any
seen-track refinement. Yet its key input, real VO noise, is not measured until Phase 2–3.

**C1-2 (Major): Retrieval already gives span on seen tracks.** Span = f(T) − f(0) from the HMM decode, so Phase 1
produces a span estimate at no extra cost. The plan treats retrieval span only as X3's fallback. It should be X3's
**baseline**. The learned speed head is mainly needed for:
- the unseen circuits;
- coverage holes;
- the timing profile.

**C1-3 (Major): The speed head may learn a shortcut.** A speed regressor trained on frames from 20 circuits can learn
"this looks like the Monaco hairpin → 20 m/s", which is track and position recognition rather than ego-motion. Such a
model would do well on grouped CV and fail on the unseen circuits, which are exactly where it is needed. X3 is
measured only on grouped CV. It must also be measured on leave-tracks-out folds.

**C1-4 (Minor): Night-style augmentation is out of date.** Phase 4 still plans night augmentation and §2 lists night
circuits as a risk. Stream A's update says otherwise: all clips are qualifying laps filmed at the same time of day per
circuit, so night priority drops (A §0.1, A §8 item 12). The 3 unseen circuits are day events. Keep night augmentation
only if adversarial validation shows a shift.

### Checkpoint 2: evidence base and synthesis

**Verdict: REVISE.**

**C2-1 (Major): The geometry evidence is cherry-picked.** See audit rows 18 and 19. The plan reports the best of 8
configurations per group and mixes v1 and v2 runs. The like-for-like comparison is:
- seen_synth: 69–73 %;
- unseen3_synth: 79–86 %;
- seen_telemetry: 84–88 %.

The decisive unknown is where real monocular VO sits on C's noise ladder. At "moderate" noise, unseen ID is about 80 %.
At "severe" noise it is 52–60 %, below X4's kill line. No phase measures this before Phase 2–3. It should be a day-1
probe: DPVO or optical flow, zero-shot, on about 200 train clips, compared with telemetry heading. This costs only a
few GPU-hours.

**C2-2 (Major, new evidence from this review): Lap-coverage holes are systematic, not sampling gaps.** I computed
per-track coverage at 0.5 % lap resolution from `train.csv`. Holes are long contiguous blocks, at circuits whose mean
coverage depth is 25–200 clips:

| Circuit | Hole (lap fraction) | Notes |
|---|---|---|
| Azerbaijan | 0.73–1.00 | 27 % of the lap |
| Mexico City | 0.00–0.205 | |
| Las Vegas | 0.62–0.745 | depth 149 elsewhere |
| Chinese | 0.705–0.805 | |
| Italian | 0.00–0.08 | |
| Spanish | 0.00–0.10 | |

Random sampling cannot produce such holes at those depths. Many of them lie on the long straights (Baku, Mexico,
Monza, Barcelona main straights), which is [reviewer-inferred] from layout knowledge.

The turning data agree: total |Δheading| per train clip has a minimum of **19.0°**. No clip is below 18°, and only 23
of 15,240 are below 21° [reviewer-measured]. The most likely explanation is a generator filter that rejects near-straight
windows. If that filter is real:
- (a) Test clips probably avoid straights too, so the "8 % ID below 20° turning" failure mode is largely moot.
- (b) C's synthetic unseen-circuit clips, placed uniformly and including straights, understate geometry ID. The gap
  between seen_synth (69–73 %) and seen_telemetry (84–88 %) is this selection effect.
- (c) The holes are where windows fail the filter, so retrieval will rarely be asked to localise there.

**The alternative explanation is dangerous**: a *spatial* test holdout. In that case test clips would concentrate in
the holes, where retrieval has no data at all. Distinguish the two before Phase 3:
- check whether every hole lies on a low-curvature map segment, using maps only;
- after Phase 1, compare the histogram of predicted test positions with the train holes.

**C2-3 (Major): Confirmation bias toward retrieval and overlap.** Three of the plan's "very strong on seen tracks"
supports are untested:
- the 47 % overlap model, which E itself says breaks for two circuits;
- Sattler 2019, read at abstract level, on street data;
- the zero-shot transfer of street-view VPR to racetracks, which A §8 lists as unverified.

Racetracks are visually repetitive: barriers, kerbs, catch-fencing and run-off look alike. They are also filmed at
50–90 m/s with motion blur and halo occlusion. None of these conditions appears in the VPR benchmarks. The plan should
run a cheap supervised comparator in Phase 1, on the same cached embeddings: a frozen-DINOv2 lap-bin linear probe
(stream D P1). That way, X2's outcome does not depend on a single zero-shot model.

**C2-4 (Minor): Literature tags are uneven.** Read scope and evidence tier are missing on several [lit] tags (rows 10,
14, 16, 17, 22).

### Checkpoint 3: conclusions, validation, failure modes

**Verdict: REVISE.** C3-1 blocks progression.

**C3-1 (Critical): The overlap split is empty, so the adoption rule cannot run.** Groups are connected components of
the overlap graph (`group_recordings.py`, union-find over pairs with ≥ 25 lag-consistent shared samples).
`StratifiedGroupKFold` on `group_id` therefore guarantees that **no validation clip has a linked overlapping partner in
the training folds**. Only the 9,340 coincidental weak pairs (< 0.5 s) cross folds. As a result:
- the plan's "overlap" subset in §4 is empty by construction;
- the adoption rule ("on both the overlap and non-overlap subsets") cannot be executed.

Fix: treat the two regimes separately.
- (i) Non-overlap regime: grouped CV, which is what it measures.
- (ii) Overlap regime: evaluate the hash-transfer branch directly on the 4,277 known train–train linked pairs. Hold one
  clip of each pair out and recover its labels from its partner. This also measures the hash matcher's
  precision and recall.
- Expected test score ≈ p̂ · score_overlap + (1 − p̂) · score_grouped, where p̂ comes from X1.

**C3-2 (Major): The bootstrap unit is wrong.** The adoption rule uses a clip-level paired bootstrap. Clips are not
independent: they cluster within overlap groups, laps, sessions and tracks. Bootstrap by `group_id` at minimum, and
report the track-cluster bootstrap as a sensitivity check.

Many experiments will be run on the same 5 folds, which creates a garden of forking paths. Freeze a **final holdout**
of about 15 % of groups, stratified by track, and use it once, for final selection.

**C3-3 (Major): Does unlinked same-lap data make CV optimistic for retrieval? The direct effect is small; the
indirect effects need care.**

- **Direct retrieval leakage: small.** Two clips of the same lap that cover the same position share footage, and
  therefore share samples, so they are grouped together. Same-lap clips that stay unlinked cover different positions.
  They cannot hand the validation clip its (track, fraction) by nearest-neighbour lookup. Adjacent clips are rare
  (2.1 % end-to-start adjacency), and sub-0.5 s overlaps are negligible.
- **Session and driver leakage: real, and legitimate only conditionally.** Other laps of the same (session, driver)
  at the same position stay in the training folds. They match the validation clip's lighting, weather, track rubber
  and car body. That is fair if the test set is a random clip-level split of the same sessions. It is optimistic if the
  organiser split by lap, driver or session. Metadata cannot tell these apart.
  - Mitigation: cluster clips by the static car-body region (livery means team/driver), plus session appearance.
  - Run a **leave-driver-cluster-out** stress fold.
  - Run adversarial validation train vs test on that same car-body embedding, to see whether test drivers or sessions
    differ.
- **Lap-context leakage for non-retrieval parts: mild optimism.** Two parts can absorb information from same-lap
  neighbouring clips:
  - the HMM speed prior and the per-position speed profile (must be fitted inside each fold);
  - a motion head that recognises the car and session, and so learns that lap's speed profile.
- **CV is also pessimistic.** If shared footage is legitimate and X1 finds about 47 %, grouped CV **understates** the
  test score on those clips. That is why C3-1's two-regime estimate is needed.

**C3-4 (Major): Several kill criteria leave gaps.**

| Experiment | Problem | Fix |
|---|---|---|
| X1 | Hypothesis ≥ 30 %, kill < 5 %: 5–30 % has no decision. | The branch is cheap. Keep it whenever its measured precision on train–train pairs is ≥ 99 %, and the branch's own score beats the model on matched clips. |
| X2 | Kill only on ID (< 95 %); 95–99 % is undefined; no kill on position. | Add "median start error > 15 m or p90 > 60 m → fine-tune first". |
| X3 | Measured on grouped CV only. Fallback (retrieval span) is not available on unseen tracks. | Add leave-tracks-out. Make retrieval span the comparator. |
| X4 | "Unseen-track ID" is undefined: among 23 maps or among the 3-way route? Misrouting of *seen* clips is not measured. | Report open-set routing precision and recall, and the expected-score-optimal threshold under unseen shares of 5 %, 13 % and 30 %. |
| X6 | C already found Bayes ≈ argmin (±1 pt) without fusion. | Lowest priority. Keep it, but only after fusion. |

Missing experiments:
- calibration (ECE of the track posterior on grouped OOF);
- performance by coverage depth and in holes;
- the hole hypothesis from C2-2;
- real VO-noise placement (C2-1).

**C3-5 (Major): The unseen share is a prior the plan never estimates.** "Never tune on the public LB" is right, but the
open-set threshold depends on the unseen share. It can be estimated **transductively without labels**: the
distribution of retrieval-confidence scores on seen tracks is known from CV, and the mixture proportion of the test
distribution then gives the unseen share. This is allowed, since it uses unlabelled test data. Hedge against the
"track-weighed" reading as well (E §4.1: divide by n̂_k).

**C3-6 (Minor): Failure modes not covered.**
- **Handedness.** VO or image-frame outputs with y pointing down are mirror images. With reflection disallowed, a
  mirrored path costs about the full s_path. Add a CV assertion: the score with reflection allowed must equal the score
  with reflection disallowed for our predictions.
- **Frame timing.** Check variable frame rate and dropped frames: the 6 points are at % of `duration_s`, not % of
  frame count.
- **Camera type.** Confirm in P0.2 that the camera is car-fixed, not a helmet cam, because head yaw would corrupt the
  heading profile.
- **Wet sessions.**
- **Hole positions on test** (C2-2).

### Strongest counter-argument

> "The plan builds a five-component system to win the seen-track 87 %, where every competent team will saturate with
> off-the-shelf retrieval. Meanwhile it defers measurement of the one quantity that decides the unseen-circuit and
> open-set score, real VO noise on onboard footage, to day 5–9. And its validation protocol cannot even compute the
> overlap/non-overlap split it relies on for every adoption decision."

### What's missing

- The organiser baseline anchor (0.75).
- The systematic-hole and turning-filter structure (C2-2).
- A transductive estimate of the unseen share.
- Cluster-aware statistics.
- A final untouched holdout.
- A speed-head shortcut test on leave-tracks-out folds.

### Stress tests

| Test | Result |
|---|---|
| Remove the strongest source (the 47 % overlap model): does the plan hold? | Yes. The overlap branch is optional, and the architecture does not depend on it. |
| Flip the question (motion and geometry first, appearance second): is that credible? | Partly. It is credible for unseen circuits, the share-weighted decisive part. It is not credible for seen tracks. |
| Different context (spatial test holdout instead of a random split): does the plan generalise? | No. Retrieval would fail in the holes, and nothing in the plan detects this until the LB. |
| "So what?": is the significance justified? | Yes. Each component maps to a scored term. |

---

## C. Editorial review

| Dimension | Weight | Score | Notes |
|---|---|---|---|
| Originality and contribution | 20 % | 4.0 | Good problem reframing (everything is a function of (track, fraction(t))); the gate-conditioned decoder; geometry as a zero-shot channel. |
| Methodological rigour | 25 % | 2.0 | The validation protocol cannot be run (C3-1); clip-level bootstrap; no final holdout; X3 is not tested where it matters. |
| Evidence sufficiency | 25 % | 2.5 | Best-of selection and v1/v2 mixing (rows 18–19); abstract-level citations tagged as plain [lit]; scope overreach (rows 11, 14, 16, 22). |
| Argument coherence | 15 % | 3.0 | "Stricter reading" vs a full-length budget; circular vs non-circular; night augmentation vs stream A's update. |
| Writing quality | 15 % | 3.5 | Dense and clear. Provenance tags are a strength when they are correct. |
| **Weighted** | | **2.9** | **Major Revision** |

Strengths:
1. The metric-first framing in §1: the measured error budget and the gate logic.
2. Provenance tagging and explicit falsifiable experiments with kill criteria, which are rare in competition plans.
3. Correct handling of the no-wrap start error, Saudi exclusion, NFC São Paulo, and the decision to leave the
   exact-footage exploit to staff.
4. The licence awareness in §7.5 is accurate against A §10 and B.

---

## D. Ethics and rules check

- **Pretrained VPR weights trained on street-view data are allowed as pretrained models.** The plan treats them
  correctly by implication (§7.5: "rules allow pretrained models"), but should say so explicitly. Add the following
  rules:
  - use released weights only;
  - never re-train or fine-tune on their source datasets (GSV-Cities, MSLS, SF-XL; also TartanAir and KITTI for
    VO);
  - fine-tune only on competition frames.

  This matches A §9, B §455 and E §12.
- **Exclude geolocation-specialised models** (PIGEON, StreetCLIP, GeoCLIP-style). Their knowledge of real circuit
  locations is arguably external data (E §12 grey area), and their value is low.
  - Note: several seen circuits are on public roads (Monaco, Las Vegas, Baku, Singapore, Melbourne, Montréal) and may
    appear in street-view training sets.
  - The 3 unseen circuits are not street circuits, so a hidden-knowledge advantage there is unlikely.
  - Record this reasoning in the plan.
- **Leave out any NC-licensed training data.** MegaLoc's training data include NC-licensed sets (MSLS is
  CC BY-NC-SA). Combined with §7.5's "academic use only", this is fine for a course competition. Check the rules page
  for any obligation to licence winning code openly. GPL-3 (SALAD) and NC (MASt3R, VGGT) components would conflict
  with such an obligation.
- **Exact-footage reuse (X1, P0.3):** correctly deferred to staff. Make the gating explicit: the overlap branch is
  built and validated on train–train pairs, but **not used in any submission** until staff answer.
- **Add explicit prohibitions** (E §12), all of which are currently absent from the plan:
  - no hand-inspection or hand-labelling of test clips (for example, recognising Zandvoort by eye);
  - no public-LB probing to infer the unseen share or labels.
- **Transductive use of test videos** (stitching, pseudo-labels, mixture-proportion estimation) uses unlabelled
  competition data and is allowed.
- **External maps and telemetry** (OSM, FastF1, YouTube onboards, the arXiv 2603.07126 raceline dataset): the plan
  does not propose them. List them as banned for completeness.

---

## E. Required edits, in priority order (quote → replacement)

1. **[Critical] §4 Folds.**
   - Replace: "Every score is reported overall and split by "has an overlapping partner in train folds" vs not."
   - With: "Grouped folds remove every linked overlap partner by construction, so grouped CV measures the
     **non-overlap regime** only. The **overlap regime** is evaluated separately: the hash/label-transfer branch is
     run on the 4,277 known train–train linked pairs (hold one clip of each pair out), which also gives the matcher's
     precision and recall. Expected test score = p̂·S_overlap + (1−p̂)·S_grouped, with p̂ from X1 (0 until staff
     approve the branch)."
   - Replace in the adoption rule: "on both the overlap and non-overlap subsets"
   - With: "on grouped CV, with a **group-level** (cluster) paired bootstrap; final model selection once on a frozen
     15 % group holdout (stratified by track) that is never used for development."
2. **[Major] New P0.5, before Phase 1 ends.** "Real VO-noise placement: run zero-shot DPVO and RAFT/SEA-RAFT flow
   (masked car body, stride 1–2, ½ resolution) on 200 train clips. Measure heading-profile error and scale error
   against telemetry, and place the result on stream C's clean/mild/moderate/severe ladder. Re-run `c4_official_metric.py`
   at the measured noise. This number decides how much weight the unseen-circuit route gets."
3. **[Major] Add to §1 a new fact 5 [reviewer-measured; filter inferred].** "Coverage holes are contiguous and
   systematic: for example Azerbaijan 0.73–1.00, Mexico 0–0.205, Las Vegas 0.62–0.745, at mean depths of 25–200
   clips. Every train clip has ≥ 19° of total turning, and none has less than 18°. Likely cause: the clip generator
   rejects near-straight windows. Alternative: a spatial test holdout." Add to §6:

   | ID | Hypothesis | Measure | Kill criterion |
   |---|---|---|---|
   | X0 | Holes = low-curvature segments, so test clips avoid them | map curvature in holes; Phase-1 test position histogram vs holes | > 10 % of confident test positions fall in holes → treat as a spatial holdout: motion and geometry carry those clips |

   Also regenerate C's synthetic unseen clips with a ≥ 20° turning filter.
4. **[Major] §6 X3.**
   - Replace: "Learned speed head gives ≤ 2 % distance error | CV span error | > 4 % → integrate retrieval fraction(t)
     for span instead"
   - With: "Learned speed head beats retrieval-derived span (f(T)−f(0) from the Phase-1 HMM) on seen tracks, and gives
     ≤ 3 % distance error on **leave-3-tracks-out** folds | span error on grouped and on leave-tracks-out CV | worse
     than retrieval span on seen tracks → use it only for unseen and hole clips; > 5 % on leave-tracks-out → shortcut
     learning, so switch to flow + camera-height features."
5. **[Major] §2 geometry row.**
   - Replace: "88 % track top-1 on real profiles at moderate VO noise, 80–86 % on Dutch/Miami/SP; 8 % when < 20° of
     turning; top-50 % confident ≈ 100 % [measured, synthetic noise]"
   - With: "At C's 'moderate' synthetic VO noise (official metric, v2): 84–88 % track top-1 on 600 real seen-track
     profiles (best of 8 variants; Bayes decoder 86–87 %). 79–86 % on 90 synthetic Dutch/Miami/SP clips (±8 pp;
     matched seen-synthetic control 69–73 %). 52–60 % at 'severe' noise. v1 only: 8 % below 20° of turning (synthetic
     straights; no real clip has < 19°), top-50 % confident ≈ 100 % [measured, synthetic noise; real VO noise
     unmeasured, see P0.5]."
6. **[Major] §1 fact 2 and `src/metric.py`.** Show the 6-point reading as the primary table (reviewer re-run of
   `eda5_budget.py` with `tl` = 6-point polyline, 2,000 clips):

   | Prediction | total | s_span | s_path | median e_path |
   |---|---|---|---|---|
   | exact fraction | 0.992 | 1 | 0.983 | 0.16 % |
   | mean speed profile | 0.950 | 1 | 0.900 | 1.57 % |
   | constant speed | 0.890 | 1 | 0.780 | 3.97 % |
   | span from speed prior | 0.857 | 0.505 | 0.862 | 1.83 % |
   | straight line | 0.797 | 1 | 0.594 | 7.92 % |

   Then add: "The organiser baseline's 8.5 % path error matches a straight line under the 6-point reading (7.9 %) and
   would be worse than a straight line under the full-length reading (3.5 %). This is weak evidence for the 6-point
   reading [inferred]." Further changes:
   - label the stream-E figures "(mean s_path)";
   - flip the `metric.py` default to `path_len="six"`;
   - add a NaN guard on fraction_start and fraction_end;
   - use a relative degenerate threshold;
   - add the assertion that scores with reflection allowed and disallowed are identical for our predictions.
7. **[Major] §2 provenance fixes.**
   - Sattler: "[lit, abstract-level, street data]".
   - MegaLoc/BoQ: "zero-shot on urban VPR only; racetrack transfer [inferred]".
   - Replace "DPVO/DROID ≈ 54 m ATE on KITTI from scale drift" with "DPVO/DROID-VO ATE 53.6/54.2 m on KITTI; the
     authors attribute errors to scale drift (DPV-SLAM §5)".
   - Replace "metric-depth models fail on scale" with "best of 11 metric-depth models: 7.7 % gross per-image failures,
     78.8 % of them scale [lit, abstract]".
   - Replace "rotation drift ~0.3°/100 m [lit]" with "geometric VO (ORB-SLAM) ≈ 0.3°/100 m; learned pose regression
     ≈ 3°/100 m (TartanVO) [lit, KITTI]".
   - VROOM: "[gray, qualitative]".
   - V-JEPA 2 for speed: "[inferred from SSv2 action recognition]".
   - Replace "classification over ~1,000 circular lap bins" with "~1,000 lap bins (non-circular: no clip crosses S/F),
     sub-bin refinement from top-K neighbour fractions".
   - Replace "11,116 recording groups" with "11,116 overlap groups (sub-lap chains; laps and sessions are not
     recoverable from metadata)".
8. **[Major] §6 X1, X2 and X4 decision gaps, and Phase 1 comparator.**
   - X1: "kill if hash-matcher precision on train–train linked pairs < 99 %; otherwise keep the branch at any rate
     ≥ 1 %, conditional on staff approval".
   - X2: add "or median start error > 15 m / p90 > 60 m".
   - X4: "report open-set routing precision and recall for seen→unseen and unseen→seen, and the expected-score
     threshold under unseen shares of 5 %, 13 % and 30 %".
   - Phase 1: add "frozen-DINOv2 lap-bin linear probe on the same cached embeddings, as a supervised comparator to
     MegaLoc kNN".
9. **[Major] New §4 bullets.**
   - "Leakage stress test: leave-driver-cluster-out fold (clusters from the static car-body region); fit HMM speed
     priors and speed profiles inside folds only."
   - "Estimate the unseen share transductively (mixture proportion of test retrieval-confidence scores against the
     seen-track CV distribution); evaluate decoders under both the plain-mean and per-track-mean readings."
10. **[Minor] §7.5.** Add the explicit rule list from §D:
    - released weights only;
    - no re-training on their source datasets;
    - no geolocation-specialised models;
    - no hand-labelling of test clips;
    - no LB probing;
    - overlap branch unused until staff approve;
    - check any winner-licence obligation against the GPL and NC components.
11. **[Minor] §1 fact 3.** Replace "≈13 % if uniform over circuits" with "5–30 % (stream E; train counts per circuit
    vary 9×, so a uniform prior is not credible), estimated transductively (edit 9)".
12. **[Minor] Phase 4.** Replace "Night-style augmentation from our own frames." with "Night-style augmentation only if
    adversarial validation shows a time-of-day shift (all clips are qualifying laps; per-circuit time of day matches;
    the unseen circuits are day events)."
13. **[Minor] §1.** Add the anchor: "Organiser zero-shot baseline = 0.75; CV below this is a pipeline bug."

---

## F. Reviewer reproducibility log

| What | Command / source | Result |
|---|---|---|
| Budget (full length) | `.venv/bin/python -I analysis/eda5_budget.py data/meta` | Matches PLAN §1 exactly |
| Budget (6-point length) | scratch copy of eda5 with `tl = six polyline` | Table in edit 6 |
| Metric unit tests | inline Python against `src/metric.py` | Fit direction and reflection OK; degenerate-threshold scale bug; NaN start → NaN score |
| Coverage holes | 0.5 %-bin interval cover per track from `train.csv` | Contiguous holes listed in C2-2 |
| Turning filter | sum of \|Δheading_deg\| per clip, `train_telemetry.csv` | min 19.0°, 0 clips < 18°, 23 clips < 21° |
| Group construction | `group_recordings.py` (union-find on ≥ 25 lag-consistent shared samples) | Grouped folds contain no linked overlap pairs across folds |
| C geometry numbers | `C_scripts/results/official_summary.md` | Rows 18–19 |
