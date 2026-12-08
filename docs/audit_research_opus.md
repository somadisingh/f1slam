# Independent audit of the initial research (output/research/, 2026-11-30) and remaining ideas

Auditor: Claude Opus 5.5, 7 Dec 2026. Read-only on the repo. Evidence labels: **[file:line]**, **[verified]** (web
check), **[probe]** (my own run on the local train metadata, scripts in
`/private/tmp/claude-501/s/517768796207/scratchpad/`), **[hypothesis]**.
Disclosure: one `rg` over `docs/` printed two lines of `docs/audit_research_codex.md` (its rows on MegaLoc recall and
"CliqueMining"). I did not open the file. Nothing below depends on those lines, and I left CliqueMining out.

## 1. Summary verdict (5 lines)

1. The research was honest and mostly sound. I found no fabricated citation (10 checked), no sign of deliberate downgrading, and its estimates erred on the optimistic side, not the pessimistic one.
2. Its biggest miss was scope: none of the five streams considered the **audio track**, which became the main motion signal. The cause is that CONTEXT.md never mentioned it.
3. The most costly reasoning error was the validation premise. E stated that all test clips come from the same sessions as train, so lap-grouped CV would be representative. Plan v2 then **dropped the adversarial-validation check** that E and plan v1 had specified. Test-only laps turned out to be out of distribution, and audio-driven gates realised at only 25–58 %.
4. A labelling fact was missed. The scored fraction(t) is a linear interpolation of a ~3.8 Hz position stream, and it does not agree with `speed_mps`. The research treated it as physical motion. Later logs then over-stated how much better within-clip path shape could get, and under-used same-lap label copying.
5. Best remaining move (about 3–5 h, low risk): copy **same-lap telemetry xy** into the 638 exact-footage rows, and fix interior anchoring on the 519 partial-footage rows. Expected gain is about +0.0004 to +0.0009 LB, and because these rows copy exact labels it should be realised in full.

## 2. Question 1 findings, ranked by consequence

**F1. Audio is absent from every stream (scope error, accidental).**
- `rg -i audio output/research/*.md` finds nothing relevant. CONTEXT.md describes the clips only as "H.264".
- Stream B concluded that "no off-the-shelf monocular method delivers 1–2 % metric scale" (B §0) and built its whole plan on video speed regression, DPVO and flow.
- What was measured instead:
  - The video options did poorly. Flow speed had R² 0.53 and 10.6 % distance error (PLAN.md §5, "Speed from engine audio"); flow-speed per-sample error was 5.6 m/s against 0.95 m/s for audio (trackB_log §18). Essential-matrix VO was 2.3× worse than learned flow yaw (trackB_log, "PLAN §12").
  - Audio gave 1.1–1.5 % distance error (trackB_log §2) and underpins v4a's +0.0294 LB.
- Plan v2 picked audio up on 1 Dec, so the calendar cost was about a day. But stream B's literature, compute and proposals (P1–P3) were mostly spent on routes that were later dropped.
- Verdict: a gap in the brief, not in B's reasoning. B's video-only conclusions were themselves correct.

**F2. The validation premise was stated as fact, and plan v2 dropped the check that would have tested it (most consequential).**
- E wrote: "all clips come from the same 29 sessions. So 'same-session, different-lap' similarity is a real and legitimate signal" [E_structure_and_competitions.md:173].
- In the same section E did prescribe two-strata CV and adversarial validation [E:176-192], and plan v1 listed "Adversarial validation train vs test once embeddings exist" [`git show 6a96764:PLAN.md` line 86].
- Plan v2 (5bb00b9) no longer mentions adversarial validation, sessions or shift. The internal review even flagged the related plan-v1 claim "Train/test domain shift is small" as partly wrong [REVIEW_plan_v1.md, row 24], but the check was still dropped.
- What happened next:
  - Test-only laps have median aff1 0.792 against 0.912 on OOF.
  - Their audio reads 2.25 % long.
  - Pseudo test frames beat train frames 33 % of the time, against 9–19 % in-fold [trackB_log §14, §24, §25].
  - Audio-driven seen gates realised 25–58 % [trackB_log §24]. v4b passed both gates and lost 0.0023.
- E's own number was an early warning. Its 47 % random-split overlap estimate [E:34] against the measured 10.3 % already showed that the split was not random by clip.
- A caveat I found: with 23 weekends and 29 sessions, non-sprint circuits have only one qualifying session. So "unseen sessions" cannot be the whole story; test-only laps may be other drivers or cars [hypothesis]. A quick probe of lap speed found no systematic shift (median ratio 0.997) [probe].
- Verdict: a synthesis error (plan v2) built on an over-confident premise in E.

**F3. The label was read as physical motion (CONTEXT finding 1; later decisions rested on it).**
- CONTEXT says "track_fraction is linear in travelled distance (relative non-linearity 1e-5)" [CONTEXT.md:48]. This check is circular: the telemetry x, y are the map evaluated at the fraction. The rate of x, y and the rate of the fraction differ by only 0.11 m/s sd [probe].
- The physical speed channel tells a different story [probe, 3,000 clips]:
  - The fraction is piecewise linear in time, with knots every 0.26 s (median), which matches a ~3.8 Hz position stream.
  - At 20 ms resolution, d(fraction·L)/dt departs from `speed_mps` by 14 m/s sd.
  - Over a clip, the ratio of position distance to integrated speed has a 2.4 % sd between clips of the same lap.
  - Integrating `speed_mps` perfectly, with the best offset and scale fitted to the truth, gives only s_path 0.947. The truth fractions themselves give 0.985.
- Effect on later decisions:
  - The budget's ceilings (0.983 / 0.992, PLAN §1) became the reference point.
  - trackB_log §17 [line 286] and HANDOFF.md:179 called within-clip shape the bottleneck, worth "+0.028 s_path ≈ +0.012 LB".
  - §23 [line 336] concluded "the remaining gap is audio error, not the target".
  - That framing motivated §26, §29 (visual path points), §31 and §33. All failed or gave ≤ +0.0005.
- How much of the remaining error is label noise is a [hypothesis], with support from three sources:
  - (a) The fused A1, a visual localiser fed no `speed_mps`, has a detrended shape error that correlates 0.52 with the label's lap-specific deviation from the speed-consistent path. The regression slope is 0.83, the correlation is 0.64 for the path_audio rows, and there is no correlation with the location-systematic part [probe, 5,000 OOF clips]. Caveat: A1's HMM speed prior can produce the same correlation.
  - (b) Cross-lap alignment errors "don't average down across laps" [trackB_log:177].
  - (c) Errors of the fine-tuned per-frame descriptor correlate 0.71 with the prior's error [trackB_log:615].
- What follows: the physically reachable shape headroom is well below +0.012 LB. The only way past the noise is **same-lap label copying**, and the pipeline uses that only through map lookups (§4, ideas 1–2). Exact rows are pure map lookups (every point lies on the map polyline, identical in v5n) [probe].
- §17's claim that lateral error "can't be fixed: each clip's telemetry xy is in its own frame" is false for exact-footage rows. The same-lap train clip's xy is the truth up to a similarity transform, which the metric removes.

**F4. Stream B used the lenient path-length reading to deprioritise timing (minor; the review caught it).**
- `eda5_budget.py:55` measures path length over the full trajectory. B §0 [B:23] then quotes straight-line s_path 0.82 and constant-speed 0.905, and calls path shape "not the main lever". Under the official six-point reading these are 0.59 and 0.78.
- REVIEW_plan_v1 rows 3 and 4 and edit 6 corrected this, and plan v2's table uses the six-point reading.
- The impact was small, because B's motion work was superseded by audio anyway.

**F5. Dismissed or down-ranked options: no wrongful rejection found, except audio (F1).**

| Option | Research stance | Outcome | Judgement |
|---|---|---|---|
| DPVO / dense VO | diagnostic only (B P2) | essential-matrix VO 2.3× worse than learned flow yaw; depth-yaw fails (§33) | justified |
| End-to-end regression | avoid, retrieval first (Sattler) | retrieval + HMM reached 100 % track ID and ~4.6 m start | justified, low regret |
| Descriptor fine-tuning | "main expected gain" (A2) | §31: 3.75 m vs 3.34 m prior; loses | **over-sold**: Recall@1 at 25 m does not predict metre-level gains |
| Sequence matching / HMM | primary | adopted | right |
| Local features | only for low-confidence clips | SIFT rerank +0.0004; SIFT end features ≈ +0.0003 holdout as a v5n component | fair |
| Test↔test joint inference, clustering rejected clips | E §3, §5 step 4 | became whole-drive matching (+0.0294) | the research's best contribution; plan v2 ranked per-clip geometry first |
| Pseudo-labelling unseen clips | E, D P3 | pseudo_refine / drive_refine, +0.007 sim | right |
| TTA | low priority | untested | reasonable |

**F6. Citation and number integrity: clean [verified].**
- Real and correctly reported:
  - Woehrer, arXiv 2603.25351: classification wins on 13 of 16 backbones.
  - MegaLoc 2502.17237 (a tech report).
  - Jiang et al. 2611.20518: 7.7 % failure rate, 78.8 % of failures on scale; quoted exactly in REVIEW row 14.
  - TRAIL 2609.07373, ECCV 2026.
  - Zaffar et al. 2510.03751 (RSF, ICCVW 2025, ~2.3 % average R@1).
  - Doan et al. ICCV 2019, 1908.00178.
  - DPV-SLAM ECCV 2024 KITTI averages: DPVO 53.61, DROID-VO 54.19, DPV-SLAM++ 25.76 m; B quotes 53.6 / 54.2 / 25.7.
  - Caballero et al. 2609.10336 (RA-L 2026).
  - Brubaker et al. CVPR 2013.
- Minor inconsistency: E quotes Brubaker's abstract ("≈3 m after a few seconds") and C quotes the TPAMI paper ("4 m after 52 s"). Both are sourced; C's figure is the better one.
- Doan's RobotCar errors (19.3 m vs 26.3 m) are not checkable from the abstract.
- The overclaims REVIEW_plan_v1 found were real (best-of selection of geometry ID, mixing v1 and v2 runs, ORB-SLAM drift attributed to DPVO), and plan v2 fixed them.

**F7. Metric, compute and test-only-circuit analysis: fine.**
- `src/metric.py` matches the organiser's clarification. E's "divide by n̂_k" rule for track weighting was correct in advance.
- Compute estimates were conservative to accurate (decode 1,182 fps measured; embeddings < 1 GPU-h).
- The unseen share: E said 5–30 % of clips; actual 31.9 %, or 3/23 of the score.
- E's LB-noise estimate (SD 0.007) dates from when track misses dominated. Now that track ID is 100 %, real public noise is about 0.0003–0.0005 (holdout_log), so "treat < 0.01 as noise" no longer applies.
- C's synthetic per-clip unseen ID of 80–86 % was optimistic: the first real unseen result implied ≈ 0.58 against 0.69 in simulation (PLAN §5).

**F8. Signs of deliberate downgrading: none.** The errors run the other way: optimistic expectations for fine-tuning, video VO accuracy, the 47 % overlap and geometry ID. The plan review was rigorous and caught most of them.

## 3. Per-stream verdict

| Stream | Verdict | Single most consequential error |
|---|---|---|
| A place recognition | sound | Fine-tuning gain inferred from R@1 benchmarks (A §0.5, A2) |
| B visual odometry | minor issues (low usefulness) | Video-only motion scope (no audio), plus the lenient path reading in §0 |
| C map matching | minor issues | Synthetic-noise geometry ID (80–86 %) did not carry over to real data; per-clip rather than per-drive framing |
| D learning formulation | minor issues | Circular bins on a no-wrap target (fixed by review); A2 lap classifier never justified against kNN |
| E structure and competitions | minor issues, one material premise | "same 29 sessions → lap-grouped CV is representative" [E:173] |
| Plan synthesis (v1 → v2) | **materially misleading on validation** | Dropped adversarial validation and two-strata CV; gate relies only on lap-grouped folds and a lap holdout |
| CONTEXT brief | material omissions | No audio; label provenance (4 Hz interpolated position stream) never checked |

## 4. Question 2: remaining ideas (ranked by expected public-LB gain per hour)

Closed work I did not re-open: lap-vote alone, session adaptation, local-feature re-ranking, visual and fine-tuned path
points, stacker tuning, depth yaw, VO yaw, loop closure, unseen stress stacker.

I also tested one new idea and it failed, so it is not proposed: **chain-consensus averaging**. The idea was to average the trajectories of linked clips over their shared frames. On 6,270 linked OOF clips it gave −0.0002 on path_audio rows [probe], because errors of linked clips are almost fully shared.

**1. Same-lap telemetry xy for the 638 exact-footage rows.**
- *Mechanism.* These rows have exact fractions, but their six points are map lookups, so s_path is capped at about 0.985: 0.965 on Spanish, 0.975 on Monaco and Qatar [probe]. The linked train clip is the same lap, so its telemetry x, y at frame q·duration_s + offset equals the scored truth up to a similarity transform, giving s_path ≈ 1.0.
  - If one train clip covers all six times, copy its xy directly. Otherwise, Umeyama-fit that clip's xy to map(track_fraction) (0.9 m RMS) and copy only the covered points.
  - Put the truth at q·duration_s, not n_frames/50.
- *Evidence.* Track-weighted arithmetic with each track's map-vs-telemetry s_path gives **+0.00055 LB** if all 638 rows are fully covered [probe].
- *Gain.* +0.0003 to +0.0006. *Hours.* 2–3 on CPU: offsets come from `work/overlap/overlap_pairs.csv` on burst, or from matching the row's exact fraction_start inside the `best` train clip's telemetry.
- *Cheapest test.* The labels-hidden harness in `src/overlap_labels.py` on train↔train pairs: s_path on fully covered clips should rise from ≈ 0.985 to ≥ 0.998.
- *Risk.* An offset or convention error; the harness catches it. This step uses no audio and no A1.

**2. Fix interior anchoring on the 519 partial-footage rows, and copy same-lap xy there too.**
- *Mechanism.* In `src/anchor_seen.py:215-223`, inside points move by `dq = target − (fs + span·sh(tqs))`. That is a shift relative to the audio-shape model, not to the point's own projected fraction `po`. So an "anchored" point lands at `po + (anchor − shape)`, which is not the anchor, unless the base points lie exactly on the audio shape.
  - In val mode the base points are A1 OOF points, which sit about 3–4 m off that shape. This plausibly explains why "moving the interior path points to the anchors still loses (−0.001…−0.007)" [trackB_log §21] [hypothesis from reading the code].
  - Fix: for inside points use `dq = anchor_frac − po`. Better still, take the anchored train clip's xy as in idea 1.
- *Evidence.* Anchors are exact (median error 0 m, p99 2.5 m) [§21], and frames are probed every 5 frames.
- *Gain.* +0.0001 to +0.0005, depending on how many path times fall inside shared frames. *Hours.* 2 (rerun val mode, then test with pinned rows).
- *Test.* Quick check 1.
- *Risk.* Low. Ship ideas 1 and 2 together as one submission (v5n + exact/anchor xy): about +0.0004 to +0.0009 expected.

**3. Lap-vote A1 (`LAPDEDUP=1 LAPBIN=25`) folded into a full v5n rebuild.**
- *Mechanism.* Each independent lap gets one kNN vote, so laps with several overlapping database clips are no longer over-counted (18 % of covering laps have two or more) [pipeline_scan §7].
- *Evidence.* A1 OOF +0.0002 to +0.0004, CI above 0 [§27]. A1-level changes have realised 0.84–1.5× on LB (v5m: A1 OOF +0.0043 gave +0.0036 LB).
- *Gain.* +0.0001 to +0.0004. *Hours.* 5–7: A1 rerun → path_audio → frame_align for changed rows only → stack with v5n flags → post.
- *Test.* Paired OOF and holdout against v5n with `addon_eval.py`.
- *Risk.* Rebuild overhead under the 30-minute job cap. Do it only if ideas 1 and 2 are done by the evening of 8 Dec.

I have no further idea that I can defend above +0.0003 within 2.5 days.
- Unseen circuits: the RATE-from-curvature model is worth about 0.0001.
- The lap-seam edge offers no usable anchor: there is no seam pile-up on Miami, and São Paulo has only one start at 0 m [probe].
- Seen shape: likely near its label-noise floor (F3).

If more time were available, the open lever is the test-only-lap shift itself (F2). Find out whether test-only laps are other cars or drivers; for example, cluster clips by the static cockpit band (helmet, halo, mount). If they are, add mount-invariant alignment (a vertical-shift search in `frame_align` NCC). That is too large to build before 9 Dec.

**Final selection.** Pick v5n plus (v5n + ideas 1–2) if they pass quick checks 1 and 2. Both are tied to the same public evidence, so there is no reason to keep v5m.

## 5. Quick checks (each under an hour)

1. **Interior-anchoring bug** (`anchor_seen.py` val mode). With `PATH_ANCHOR=1`, log each inside point's along-track error against the truth. If the median is well above 1 m (it should be about 0 m), the `dq` formula is wrong and the §21 verdict against anchoring is void. The fix and rerun belong to idea 2.
2. **Exact-row path ceiling and frame convention.** Run `overlap_labels.py` validation on linked train pairs, split by coverage (≥ 95 %). Score map-lookup points against copied telemetry xy, and check fraction_end at `n_frames/50` against `duration_s` on the 12 % of clips with n_samples frames. Confirms idea 1 and catches a possible 1-sample end bias on exact rows.
3. **Dutch drive 9 circuit identity.**
   - Why it matters: the 110 clips have the lowest yaw-fit gain, and 24 % of them prefer a shift above 40 m [trackB_log §5]. If they belong to Miami, the Dutch mean loses about 0.25, which is −0.011 LB.
   - Run it: compare the drive's mean MegaLoc or PE-core descriptor with the other Dutch and Miami components, using fragment-level style similarity.
   - Validate it: use the two simulated triples, where the circuit is known.
   - Act on it: re-examine the drive only if it clusters with Miami.
