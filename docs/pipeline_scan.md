# Pipeline weak-spot scan (v5m, 2026-12-02)

What the v5m pipeline loses, where, and why the LB sits 0.019 below our gates. Numbers come from a rerun of the v5m end
stacker on the unchanged v5m inputs with per-clip OOF diagnostics on (burst job 52647, `OOF_OUT` in
`analysis/end_stack.py`; it reprinted the frozen v5m holdout 0.9387, so no new holdout look), then
`analysis/scan_diag.py` (output `/scratch/ss20288/f1/work/scan/scan_diag_v5m.txt`). OOF = 13,066 seen train clips,
5 lap-held-out folds, track-weighted like the metric. OOF rows are before `seam_fix` (the final step).

## 1. Headline

- Seen OOF 0.9390 (path_audio base 0.9333, stacker +0.0057). Holdout 0.9387. Public LB 0.92012.
- **The LB gap is mostly a seen-circuit problem, not an unseen one.** 84 % of the seen test rows (5,951 of 7,108) are
  *test-only* laps: no train lap from the same session. Their frame-alignment affinity aff1 (best-lap match quality
  in `src/frame_align.py`) has median 0.792 vs 0.912 on OOF. 18.5 % of them sit below 0.70; only 0.8 % of OOF does.
- Re-weighting the OOF score by aff1 band to the test-only aff1 mix gives **≈ 0.916** for test-only seen clips (OOF
  0.939). With the 638 exact rows (~0.98) and 519 anchored rows (~0.94), seen ≈ 0.923, and
  0.92012 = (20·S + 3·U)/23 then implies unseen U ≈ 0.90, in line with the unseen sim (0.905). The gate–LB gap is
  explained without assuming the unseen circuits are broken.
- Caveat: test aff1 is measured against train laps from other sessions, so a low test aff1 may partly be session
  appearance rather than localisation error. The reweighting assumes the OOF aff1→score curve holds on test.

| aff1 band | OOF score | OOF share | test-only share |
|---|---|---|---|
| ≤ 0.60 | 0.785 | 0.2 % | 4.5 % |
| 0.60–0.70 | 0.879 | 0.5 % | 14.0 % |
| 0.70–0.75 | 0.911 | 1.0 % | 14.0 % |
| 0.75–0.80 | 0.927 | 3.3 % | 21.0 % |
| 0.80–0.85 | 0.934 | 9.4 % | 21.0 % |
| 0.85–0.90 | 0.938 | 26.0 % | 15.5 % |
| 0.90–0.95 | 0.942 | 45.9 % | 8.6 % |
| > 0.95 | 0.944 | 13.7 % | 1.4 % |

Our folds hold out whole laps, but the held-out lap's *session* (same race weekend, same car/camera/light) is still
in train. The folds therefore validate almost entirely on the top three bands, while the test mass is in the middle
and bottom bands. This is why gates over-predict the LB by 2–4×.

Size of the prize: seen tracks are 20/23 of the score and test-only clips ~84 % of each seen track, so every +0.01 on
test-only seen clips is ≈ +0.0073 LB. Closing half the 0.023 gap would be ≈ +0.008 LB. One unseen circuit is
1/23 of the score: +0.01 on all three unseen circuits is ≈ +0.0013 LB.

## 2. Where the seen OOF loss is

| term | loss (track-weighted) | share |
|---|---|---|
| track miss | 0.0000 | 0 % (track id is solved on seen) |
| start (0.25·(1−s_start)) | 0.0143 | 23.5 % |
| span (0.15·(1−s_span)) | 0.0157 | 25.8 % |
| path (0.50·(1−s_path)) | 0.0309 | 50.7 % |

Medians: e_start 3.92 m, e_span 4.79 m, e_path (RMSE/length) 0.0112. Mean s_span ≈ 0.895 is the lowest term:
span carries a 60 m scale vs 100 m for start, so a 5 m span error costs as much score as an 8 m start error.
s_path = 1 − e_path/0.20: the median path costs 0.056 s_path = 0.028 score, half of all loss. It is a shape error
(Umeyama similarity fit with scale, no reflection; length = six-point true path, floor 5 m), so only the shape of the
six points matters, not their position or scale.

## 3. Per track (OOF, sorted)

Flat: 0.931 (Singapore) to 0.950 (Bahrain). No seen track is broken. Lowest five: Singapore 0.931, Belgian 0.932,
Italian 0.933, Azerbaijan 0.935, Monaco 0.935. Monaco has the worst path (s_path 0.917, slow, tight corners: the
shape is hard), Italian/Belgian/Singapore the worst span (s_span 0.858–0.885; Monza and Spa are fast, so a timing
error becomes many metres).

Test-only aff1 drop by track (OOF median − test-only median): Abu Dhabi 0.27 (test-only aff1 0.63!), United States
0.19, Singapore 0.18, Mexico City 0.18, Las Vegas 0.16, Spanish 0.16 ... Hungarian/British 0.05. Correlation of OOF
track score with aff1 drop is −0.21 over tracks: OOF does not tell us which tracks suffer on test.

## 4. Bands (OOF)

- **Speed** (pred span / duration): < 30 m/s 0.925 (s_path 0.91, pit/slow corners), 30–80 m/s 0.938–0.943,
  > 80 m/s 0.933 (e_start 6.7 m: a timing error at high speed is many metres).
- **Duration:** flat (0.938–0.941). Short clips have better span, worse path.
- **Lap position:** start fraction in the last 5 % of the lap 0.894 (50 clips), 0.8–0.95 0.935, elsewhere 0.938–0.942.
  The metric compares raw fractions, so near the lap line a wrong side costs the whole lap (`analysis/seam_fix.py`
  only fixes rows that *cross* the line).
- **aff1:** 0.85 below 0.70, 0.923 at 0.70–0.80, 0.944 above 0.95 (table above). corr(clip score, aff1) = +0.23.

## 5. Tails

- Score < 0.6: 0.13 % of clips, 1.1 % of loss. < 0.8: 0.87 %, 4.2 %. < 0.9: 8.9 %, 20.7 %.
  80 % of the OOF loss is spread across clips scoring 0.9+: a broad precision problem, not outliers.
- e_start > 25 m: 1.4 %; e_span > 20 m: 2.8 %; e_path > 0.05: 0.5 %.
- Worst clips are gross localisation failures (Belgian e_start 1.7–6.4 km, aff1 0.28–0.34; Japanese 3.2 km) and one
  seam case (Australian e_start 5.2 km, e_span 5.2 km, fixed later by `seam_fix`). Las Vegas has several path-shape
  failures at low speed (e_path 0.13–0.17).
- On test-only clips the gross-failure rate is likely much higher: 4.5 % have aff1 ≤ 0.60, where OOF scores 0.785.

## 6. The stacker on low-aff1 clips

OOF stacker gain by aff1: ≤ 0.8 +0.0037, 0.8–0.9 +0.0058, > 0.9 +0.0061. The LB diagnostic B (holdout_log
2026-12-01) found the stacker worth only ≈ +0.0003 on 1,973 test-only clips with aff1 < 0.75. The stacker features
(alignment and audio) are least informative exactly where test mass is.

## 7. LB transfer history (from HANDOFF §5, trackB_log §24)

- Visual A1 swap (v5m): ≥ 100 % of the gate realised. Unseen chain: 75–115 %.
- path_audio, end stacker, RATE: 25–58 %. These rely on audio speed and frame alignment, which degrade on test-only
  sessions (test audio reads ~2 % long; aff1 0.79).
- Session self-training of A1 (sess, trackB_log §25): 0.91985, −0.0003. Re-uses lap-level errors; the test-side pair
  check was blind to lap-common-mode shifts.

## 8. Code and process risks found

- Stale defaults to the teammate's scratch (`/scratch/pa2753/f1`): `src/frame_align.py:30-35` (OOF_CSV, HO_PARQUET,
  TEST_CSV = `sub_v4c_drive_refine.csv`, speed npz), `src/drive_refine.py:311,360` (REF_DIR, TEST_REF),
  `analysis/path_decomp.py`, `analysis/path_align_check.py`, many `hpc/*.sbatch`, and `src/sift_ends.py` on
  origin/track-b. The v5m runs override all of these (`hpc/align_split_burst.sbatch:50`), but a run that misses one
  env var silently reads stale inputs if that path is readable.
- `drive_refine` is not deterministic run to run (noted in trackB_log); unseen rows can shift between rebuilds.
- Exact-footage threshold (638 rows) is razor-thin: a small change in the overlap score moves rows in or out.
- Gates: the submission gate (+0.005 folds, +0.003 holdout) is met by steps that realise 25–58 % on LB, and
  missed by nothing that realised fully. The gate measures the wrong distribution (section 1).
- Many LB diagnostics (A, B, bracket subs) tune choices to the public split; the private LB may not follow.
- Metric details worth exploiting carefully: raw (non-circular) fraction differences; span = fe − fs raw; s_path is
  scale- and rotation-invariant (only shape counts); every clip on a correct track gets 0.10 for free.

## 9. What this suggests (for the reviewer to test, not decided)

1. Build a validation proxy that matches test-only laps: hold out whole *sessions* (all laps of a race weekend
   session on a track) rather than laps, or re-weight OOF by test aff1 as above. Re-gate past steps on it.
2. Make the seen pipeline robust on low-aff1 clips: fall back toward A1/visual estimates when alignment is weak,
   gate the audio and alignment corrections by aff1, retrain the stacker with session-held-out folds.
3. Attack the visual localiser on low-aff1 test-only clips: they are 18.5 % of seen test rows below 0.70.
4. Path shape (50 % of loss) on slow clips and Monaco/Las Vegas.
5. Lap-line hedging for starts in the last/first ~2 % of the lap.
