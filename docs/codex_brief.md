# Brief: independent review of the F1-SLAM pipeline (read-only)

You are a senior ML / computer-vision reviewer. Find (a) anything **wrong** in the pipeline and (b) where a
**decisive LB improvement** is still possible in the 7 days left. Ground every claim in a file:line, a logged number,
or label it a hypothesis. A few high-confidence, high-value findings beat a long list.

**Token budget: be economical.** Do not read whole large files. Use `rg -n` to locate, then `sed -n 'a,bp'` for the
lines you need. Do not open `output/research/*.md` beyond their headings unless a specific idea needs it. Do not read
`CV_Project_5.pdf` (summary below). Skip `hpc/*.sbatch` except the two named. Stop exploring once you can support
your top findings. Final report at most ~1,800 words.

## 1. Competition (summary)

- Input: a 5–15 s F1 onboard clip (video + audio). Output per clip: `track`, `fraction_start`, `fraction_end` (lap
  fractions 0..1) and six map points x1,y1..x6,y6 at 0.25..0.75 of the clip.
- Metric (`src/metric.py`, 77 lines; read it): per clip `track_ok·(0.10 + 0.25 s_start + 0.15 s_span + 0.50 s_path)`;
  s_start = 1 − e/100 m, s_span = 1 − e/60 m (raw, non-circular fraction differences), s_path = 1 − (similarity-fit
  RMSE / path length)/0.20. Score = mean over the 23 test circuits, each weighted equally.
- Train 15,240 clips on 20 circuits with telemetry. Test 10,440: 7,108 on the 20 seen circuits, 3,332 on 3 unseen
  circuits (Dutch, Miami, São Paulo; maps given) = 3/23 of the score.
- Rules: no external data; pretrained models, audio, and copying labels between train/test clips sharing footage are
  allowed. Kaggle closes 9 Dec 2026; 1–3 LB submissions per day; private LB decides.
- Compute: data only on an HPC cluster (A100 + 24-core CPU, jobs killed after ~30 min). You cannot run on data here.

## 2. Standing

- Best public LB **0.92012** (v5m). Gates: seen OOF 0.9390, holdout 0.9387. Latest A1 session self-training: 0.91985.
- **Read `docs/pipeline_scan.md` first** (≈150 lines, our numbers). Key result: 84 % of seen test rows are test-only
  laps (no train lap from that session); their frame-alignment affinity is far lower (median aff1 0.79 vs 0.91 OOF;
  18.5 % below 0.70 vs 0.8 %). Re-weighting OOF by aff1 predicts ≈ 0.916 on them vs 0.939 OOF, which explains most of
  the gate→LB gap. Audio/alignment-driven steps realised only 25–58 % on LB; the visual A1 swap ≥ 100 %.

## 2b. Already covered: do NOT redo this

We ran a five-stream literature survey before building (`output/research/A–E`, ~3,800 lines) and many experiments
since. **Do not re-survey literature or re-propose any item below** unless you can point to a concrete flaw in how we
did it (file:line or a logged number). New ideas, or a specific fix to how we did one of these, are what we want.

- Survey conclusions already adopted: retrieval over pose regression; off-the-shelf VPR descriptors (MegaLoc, BoQ,
  DINOv2/AnyLoc); sequence decoding on the 1-D lap (HMM / SeqSLAM-style); classify fraction rather than regress;
  motion used as metric speed + yaw rate, not full SLAM; map matching of yaw/heading for the unseen circuits;
  open-set by max-score + geometry; train-footage overlap groups and exact-footage label copying; metric-aware
  decoding (an explicit Bayes decoder was no better than argmax); no clip crosses the lap line.
- Localiser (Track A): MegaLoc PCA-512 + PE-core fused A1, kNN K=64, HMM REFINE=2, chain decoding. A third backbone
  in the fusion scored worse on the pilot (0.9083 vs 0.9110). Test-session self-training of A1 (§25): LB −0.0003.
- Seen refinements already in v5m: audio-shaped path points (path_audio), start/end refit, RATE, frame alignment at
  1/2/4 s windows, HGB end + path stacker, seam fix, 638 exact rows, partial-footage anchors.
- Dead or negative: blending seen span with audio distance (v4b, LB −0.0023); per-clip yaw refinement of start/span
  (§10); a better audio speed model (oracle telemetry speed ceiling ≤ +0.002, §9); audio target from xy
  displacement (§23); visual path points via frame_align `QPTS=1` (no fold gain); map-point shift on seen rows;
  reverting the stacker on low-aff1 test clips (cand_B, LB −0.0003).
- Unseen chain already built: whole-drive audio matching, pseudo-label drive refinement, test-audio scale fix,
  per-circuit yaw lags, unseen residual stacker.
- The low test-only aff1 is already known (trackB_log §24). What is new in `pipeline_scan.md` is the aff1
  re-weighting estimate and the loss breakdown.

## 3. Where to look (in order; read selectively)

1. `docs/pipeline_scan.md` (all), `HANDOFF.md` §5–§8 (pipeline steps, LB history, next steps).
2. `docs/trackB_log.md`: Status table (top), §12–§14, §17, §20–§21, §24–§25, "Running now"/"Next". Skim other
   section headings (`rg -n '^## ' docs/trackB_log.md`). `docs/holdout_log.md` (29 lines).
3. Seen pipeline code: `src/a1_knn.py`, `src/a1_hmm.py`, `src/chain_a1.py`, `analysis/path_audio.py`,
   `src/frame_align.py`, `analysis/end_stack.py`, `analysis/seam_fix.py`, `src/anchor_seen.py`,
   `analysis/merge_anchor_rows.py`; orchestration `hpc/v5m_burst.sbatch`, `hpc/rebuild_v4e_v4j.sh`.
4. Unseen pipeline (only after seen): `src/drive_match.py`, `src/drive_refine.py`, `analysis/unseen_stack.py`.
5. Validation: `src/gate.py`, `splits/folds.csv` header and how folds are built (lap-held-out; check whether
   session/race-weekend holdout is possible from train metadata referenced in code).

## 4. Questions we most want answered

- Is the test-only (low-aff1) shift real and the main lever? What is the most transferable way to raise those
  clips: aff1-gated fallback from alignment/audio corrections to the visual A1 estimate, session-held-out stacker
  training, better visual localisation for cross-session frames, or something else?
- Is there a validation proxy that would have predicted the 25–58 % transfer (session holdout, aff1 reweighting)?
- Correctness: leakage, train/test feature mismatches in `end_stack.py`/`path_audio.py`, lap-seam handling beyond
  crossing rows, stale `/scratch/pa2753` defaults that could leak into a run, anything degrading test rows silently.
- Legitimate metric exploitation: span vs start trade-offs, hedging near the lap line, s_path shape-only nature.
- What is dead and should stop.

## 5. Report format (final message, Markdown)

1. **Bugs / wrong things** — file:line, why, expected impact.
2. **Top improvements, ranked by expected LB gain** — mechanism, why it transfers to test-only laps / unseen
   circuits, evidence, gain range (LB points), cost (GPU/CPU hours), risk, first experiment with pass/fail rule.
3. **Underrated weak areas.**
4. **Stop doing.**
5. **7-day plan**: ≤ 5 experiments in priority order with cost and decision rule, plus which two submissions to
   select as finals.

No external data. Be specific to this code base; generic advice needs a concrete mechanism and a number.
