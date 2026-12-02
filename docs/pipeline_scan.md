# Pipeline weak-spot scan (v5m, 2026-12-02, revised after an independent audit)

What the v5m pipeline loses on seen circuits, where, and what we can and cannot say about the LB gap. Numbers come
from a rerun of the v5m end stacker on unchanged v5m inputs with per-clip OOF diagnostics on (burst job 52647,
`OOF_OUT` in `analysis/end_stack.py`; it reprinted the frozen v5m holdout 0.9387, so no new holdout look), then
`analysis/scan_diag.py` (output `/scratch/ss20288/f1/work/scan/scan_diag_v5m_v2.txt`). OOF = 13,066 seen train
clips, 5 lap-held-out folds. Scores are track-weighted like the metric unless marked "per-clip". OOF rows are before
`seam_fix`.

Revision note: the first version of this doc (commit 617ec9b) claimed the gate→LB gap was "mostly a seen-circuit
test-only-session problem" and that the LB arithmetic implied unseen ≈ 0.90. An independent audit (and the Codex
review, `docs/codex_review.md`) showed that claim rested on a confounded estimator and an unconstrained residual. This
version states what the numbers support and drops the rest. Lap-position and speed bands now use the *true*
fractions; v1 used predicted ones, which selected on error.

## 1. What is measured, and what is not

**Measured.**
- Seen OOF 0.9390 (path_audio base 0.9333, stacker +0.0057). Holdout 0.9387. Public LB 0.92012 (public = 50 % of
  test, PLAN.md:166).
- Seen test rows: 638 exact-footage, 519 anchored, 5,951 neither ("non-exact, non-anchored"). We have no session ID
  (trackB_log §24), so "from another session" is a hypothesis, not a label. The 5,951 rows carry 0.7355 of total LB
  weight (Codex, from the committed CSVs).
- The frame-alignment affinity aff1 is much lower on those 5,951 rows: median 0.792 vs 0.912 OOF (trackB_log §24
  already had this). 18.5 % are below 0.70 (1,103 rows, 15.5 % of all seen test rows) vs 0.8 % of OOF (98 clips).
  It is lower on all 20 tracks.

**Scenario, not a finding: aff1 reweighting.** Weight OOF scores by aff1 band to the 5,951 rows' aff1 mix:

| aff1 band | OOF n | OOF score (per-clip) | test n | test share |
|---|---|---|---|---|
| ≤ 0.60 | 29 | 0.785 | 267 | 4.5 % |
| 0.60–0.70 | 69 | 0.879 | 836 | 14.1 % |
| 0.70–0.75 | 129 | 0.911 | 834 | 14.0 % |
| 0.75–0.80 | 425 | 0.927 | 1,251 | 21.0 % |
| 0.80–0.85 | 1,225 | 0.934 | 1,250 | 21.0 % |
| 0.85–0.90 | 3,403 | 0.938 | 920 | 15.5 % |
| 0.90–0.95 | 5,997 | 0.942 | 512 | 8.6 % |
| > 0.95 | 1,789 | 0.944 | 81 | 1.4 % |

| variant | estimate | lap-bootstrap 95 % |
|---|---|---|
| per-clip, all OOF | 0.9163 | [0.906, 0.924] |
| per-clip, OOF without gross failures (e_start > 100 m) | 0.9208 | [0.913, 0.927] |
| track-weighted, 3 coarse bands per track, all OOF | 0.9227 | – |
| same, without gross failures | 0.9257 | – |

Why it is only a scenario:
- aff1 is the best NCC within ±30 m of the A1-predicted position (`src/frame_align.py:136-168`). OOF queries search a
  database that holds other laps of their own recording; test rows may not. Low aff1 on OOF is mostly localisation
  failure (the worst OOF clips have aff1 0.28–0.34 and km errors). Low aff1 on test may partly be appearance shift.
  The largest drops are night/twilight races (Abu Dhabi, Singapore, Las Vegas) and United States/Mexico City.
- Two thirds of the estimated drop comes from the two bands ≤ 0.70, which rest on 98 OOF clips.

**The LB arithmetic does not apportion the gap.** U = (23·0.92012 − 20·S)/3, so dU/dS = −6.67. With the
non-exact rows at 0.906–0.927 (the range above) and exact + anchored rows at ~0.94–0.97 (anchored ≈ 0.937 on
holdout, holdout_log; exact unsourced), seen S ≈ 0.913–0.931 and implied unseen U ≈ 0.85–0.96. Earlier residuals
point lower for unseen (v4a: implied ≈ 0.83 vs sim 0.879, holdout_log; v3: half the sim gain realised), and the
unseen sim uses train-lap audio, so if test-only sessions are harder, unseen should land *below* the sim too.
Conclusion: we cannot tell from LB arithmetic whether seen or unseen holds most of the gap.

**Why gates over-predict the LB: several measured causes, not one.** From the v4m attribution (trackB_log §24):
bookkeeping (folds vs holdout, ≈ −0.0021), exact-footage dilution (≈ −0.0010), a real seen shortfall in path_audio
and the stacker (≈ −0.0055; audio shape noise explains about half of path_audio's), unseen chain at ≈ 75 % (up to
−0.0014), and −0.002…−0.003 unexplained. Counter-examples to any single rule: v5m missed the fold gate (+0.0003 vs
+0.005) and realised ≥ 100 % on LB (one LB delta, ≈ 12× its fold estimate); v4b passed both gates and lost on LB.

Size per unit (arithmetic only): +0.01 on the 5,951 non-exact seen rows ≈ +0.0074 LB; +0.01 on all three unseen
circuits ≈ +0.0013 LB.

## 2. Where the seen OOF loss is

| term | loss (track-weighted) | share |
|---|---|---|
| track miss | 0.0000 | 0 % |
| start (0.25·(1−s_start)) | 0.0143 | 23.5 % |
| span (0.15·(1−s_span)) | 0.0157 | 25.8 % |
| path (0.50·(1−s_path)) | 0.0309 | 50.7 % |

Medians: e_start 3.92 m, e_span 4.79 m, e_path (RMSE/length) 0.0112. Per metre, start and span cost the same score
(0.25/100 = 0.15/60 = 0.0025 per m); span carries more loss because its errors are larger. s_path = 1 − e_path/0.20
is shape-only (similarity fit with scale, no reflection; length = six-point true path, floor 5 m). The path term is
half the loss; the means, not the medians, add up to that.

## 3. Per track (OOF)

Flat: 0.931 (Singapore) to 0.950 (Bahrain); no seen track is broken. Lowest: Singapore, Belgian, Italian, Azerbaijan,
Monaco (0.931–0.935). Monaco has the worst path (s_path 0.917); Italian, Belgian, Singapore the worst span (s_span
0.858–0.885). aff1 drop on test by track: Abu Dhabi 0.27 (test median 0.63), United States 0.19, Singapore 0.18,
Mexico City 0.18, Las Vegas 0.16 … Hungarian/British 0.05. Across tracks, OOF score vs aff1 drop r = −0.21 (n = 20,
not significant). corr(clip score, aff1) on OOF = 0.23 (≈ 5 % of variance).

## 4. Bands (OOF, true fractions)

- **True speed:** < 30 m/s 0.926 (s_path 0.909, e_path 0.015; 1,244 clips), 30–80 m/s 0.939–0.942, > 80 m/s 0.933
  (e_start 6.4 m; 162 clips). Slow clips lose on path shape, fast clips on start.
- **Duration:** flat (0.938–0.941).
- **True lap position:** 0.939–0.942 across most of the lap; 0.80–0.95 0.935; 0.95–0.98 0.925 (50 clips, driven by
  s_path 0.906, not start). No train clip starts after 0.98. v1's "last 5 % scores 0.894" was a selection artefact of
  binning on predicted fractions before `seam_fix`; there is no evidence for a seam-hedging campaign (v5m fixed 2–3
  crossing rows).
- **aff1:** 0.85 below 0.70 (98 clips), 0.923 at 0.70–0.80, 0.944 above 0.95.

## 5. Tails

- Score < 0.6: 0.13 % of clips, 1.1 % of loss. < 0.8: 0.87 %, 4.2 %. < 0.9: 8.9 %, 20.7 %. About 80 % of the OOF
  loss is in clips scoring 0.9+: a broad precision problem, not outliers.
- e_start > 25 m: 1.4 %; e_span > 20 m: 2.8 %; e_path > 0.05: 0.5 %.
- Worst clips: gross localisation failures (Belgian e_start 1.7–6.4 km, aff1 0.28–0.34; Japanese 3.2 km), a seam
  case (Australian, fixed later by `seam_fix`), and Las Vegas path-shape failures (e_path 0.13–0.17).

## 6. The stacker by aff1

OOF stacker gain (per clip): aff1 ≤ 0.8 +0.0037, 0.8–0.9 +0.0058, > 0.9 +0.0061. On LB, reverting the stacker on
1,973 test clips with aff1 < 0.75 cost 0.0003 (≈ 0.0012 per affected clip; at clip-noise level, holdout_log). So the
stacker still helps a little on low-aff1 test clips; gating it by aff1 is not worth building (trackB_log §24).

## 7. Code and process risks

Day-1 checks (`analysis/day1_checks.py`, output `/scratch/ss20288/f1/work/scan/day1_checks_run1.txt`, 2026-12-02):

- **Validation leak: real but negligible.** `speed_profiles` (`src/a1_hmm.py:42`) uses all train telemetry, held-out
  laps included (`chain_a1.py:145`); the end stacker's profile (`analysis/end_stack.py:59`) excludes holdout but not
  each OOF lap's own fold. Leaving a fold's laps out moves the 5 m-bin median speed by 0.14 % (median; p90 0.9 %) and
  100 m transit times by 0.13 % (p90 0.7 %). Worst tracks: Monaco, Mexico City, Canadian, Qatar (p90 3–8 % in sparse
  bins). The HMM transition sd is 12 % of the step (`CV=0.12`), so this cannot move gates measurably. No rebuild.
- **Path timing: a real 20 ms mismatch, small cost.** Telemetry runs t = 0 … duration_s exactly (last t_s =
  duration_s on all 15,240 clips), so `end_stack.py` (true path points and path targets, lines 226 and 281) and
  `path_audio.py` holdout (line 165) place the truth at q·(duration_s + 0.02), while the gate, A1, chain and the
  path_audio OOF check use q·duration_s. Points placed by one convention score e_path 0.00078 (median, p90 0.0013)
  against the other, i.e. 0.004 s_path, 0.002 clip score, if the error were alone; added to the typical 0.011 path
  error it is far smaller. The stacker's path head therefore learns a ~20 ms forward bias. Test durations agree:
  (audio length − 1)·0.02 = n_frames/50 on all 10,440 test clips; on train n_frames/50 exceeds duration_s by 0.02 s
  on 14.7 % of clips. **Fixed** (truth at q·duration_s in `end_stack.py` and path_audio holdout; path-head targets via
  `PATH_TARGET_DT`, default 0). A/B on v5m inputs (job 52734): folds 0.9389 → 0.9390, holdout 0.9386 → 0.9386: score-
  neutral, not submitted (holdout_log). The old-target run reproduces `sub_v5m.csv` byte for byte.
- **frame_align top-K counts clips, not laps: modest.** Across tracks, a position is covered by a median of 42 laps
  and 1.18 database clips per covering lap; 18 % of covering laps have ≥ 2 overlapping clips (0 % Hungarian, 34–37 %
  Azerbaijan / Las Vegas). aff1 (top-1) is unaffected; the top-K averaged surfaces can give one lap 2 of K votes.
  Same structure applies to A1's kNN (Codex's "votes by independent lap" idea).
- Stale `/scratch/pa2753` defaults: `src/frame_align.py:30-35`, `src/drive_refine.py:311,360`, analysis scripts,
  many `hpc/*.sbatch`, `src/sift_ends.py` on origin/track-b. v5m overrides them (`hpc/align_split_burst.sbatch:50`).
- `drive_refine` is not deterministic run to run; the 638-row exact threshold is tight.
- Many LB diagnostics have been spent on the public half; private may not follow.

## 8. Open questions (not decided)

1. A validation proxy for the non-exact test rows. There is no session ID, so session-held-out folds need a proxy
   (group_id, appearance clustering, or Codex's backtest: a proxy must reproduce the past LB deltas path_audio
   +0.0016, stacker +0.0037, visual +0.0036, not just the absolute LB).
2. Whether low test aff1 means worse localisation or just different appearance: compare A1 confidence and test↔test
   pair consistency by aff1 band.
3. Path shape (half the loss), worst on slow clips, Monaco and Las Vegas.
4. Whether unseen circuits sit below their sim; per-circuit evidence is only available through LB probes.
