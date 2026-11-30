# Research context: F1 onboard localization (Kaggle, NYU CS-GY 6643 project 5)

## OFFICIAL METRIC AND FACTS (Kaggle page, published 2026-11-30 — supersedes anything below)
- Kaggle: https://www.kaggle.com/competitions/f-1-slam-cs-gy-6643-fall26
- Clip score = track * (0.10 + 0.25*s_start + 0.15*s_span + 0.50*s_path); track in {0,1} exact
  match; a wrong track zeroes the clip (track id gates 100% of the score). Final = mean over clips
  ("track-weighed mean" wording, unclear if per-track weighting).
- e_start = L*|start_pred - start_true| (NOT circular), s_start = max(0, 1 - e_start/100 m).
- e_span = L*|(end_pred-start_pred) - (end_true-start_true)|, s_span = max(0, 1 - e_span/60 m).
- Path: 6 points at 25..75% of duration, similarity (rotation+scale+translation) fit onto truth;
  e_path = RMSE(fitted, true) / max(true path length, 5 m); s_path = max(0, 1 - e_path/0.20).
- Organiser's "reasonable zero-shot baseline" (6.4 m start, 8.5% path, 9 m span) scores 0.75.
- 23 circuits in the data (24 maps): 2025_saudi_arabian NEVER appears (never predict it).
  Held-out circuits that appear ONLY in test: Dutch (Netherlands), Miami, São Paulo
  (São Paulo map file uses decomposed ã; the id is NFC "2025_são_paulo").
- All clips are from QUALIFYING laps, fixed forward camera; 23 weekends, 29 sessions,
  20 drivers + 1 substitute. Test telemetry hidden. Public LB = 50% of test, private = 50%.
- Rules: no external data; pretrained models / student-teacher allowed.

Date: 2026-11-30. Kaggle page not public yet (exact metric formula pending). Facts below are
from the dataset card and our own EDA of meta.tar.gz (analysis/eda1-3.py).

## Task
25,680 clips of F1 2025 onboard (driver POV) video, 1920x1080, 50 fps, H.264, pinhole, f = 980 px.
15,240 train clips (labels), 10,440 validation clips (no labels, Kaggle test). Clip length 5-15 s
(median 8.2 s), median speed 172 km/h, median 385 m per clip.
Per validation clip predict:
- track id (10% of score): exact match, 24 possible circuits.
- fraction_start + span (40%): "how far along the lap the clip starts, and how much of the lap it
  covers, both in metres along the reference map".
- path (50%): 6 points at 25/35/45/55/65/75% of the clip duration, any units/frame; compared after
  a free rotation, scale and translation (similarity / Procrustes alignment).
Rules: NO external data. Pretrained models, student-teacher, any training method allowed.
Compute: NYU burst HPC, A100 40 GB (1-2 per job), 3 Slurm accounts; ~288 GB video.

## Labels available for training clips
- train.csv: track, fraction_start, fraction_end, duration.
- train_telemetry.csv: per frame (50 Hz): t, x, y (metres, first-frame frame, +x forward, +y left),
  speed m/s, heading deg (unwrapped, + left), track_fraction.
- tracks/<track>.csv: 1,001-point reference racing line per circuit (canonical frame, start/finish
  at origin, +x along track). fraction == normalised arc length along this polyline (max
  deviation 1e-4). Lap lengths 3.27 km (Monaco) to 6.95 km (Spa).

## Key EDA findings (verified)
1. The training telemetry path IS the reference map arc: telemetry x,y vs map interpolated at the
   same track_fraction agree to ~0.9 m RMS after a rigid transform (scale 1.0004, no reflection;
   300 random clips; worst tracks Spanish 2.2 m, US 1.8 m). Path length / map span = 1.0007 +- 0.001.
   track_fraction is linear in travelled distance (relative non-linearity 1e-5).
   => Everything scored is a deterministic function of (track, fraction(t) for t in the clip).
   The path points are map positions at fraction(0.25T), ..., fraction(0.75T).
2. 4 circuits have a map but ZERO training clips: 2025_dutch, 2025_saudi_arabian, 2025_miami,
   2025_são_paulo. Validation may contain them (open-set / zero-shot on appearance; only the map
   geometry is known).
3. Train track counts are very unbalanced: Las Vegas 2,255, Qatar 2,103, China 1,317 ... Austria 245.
4. Train clips are overlapping windows of the same source recordings (same laps):
   1,129,199 telemetry samples (track, fraction, speed) are shared exactly by >= 2 clips;
   2,456 groups of clips share an exact fraction_end; 1.76 M overlapping clip pairs.
   => validation clips are likely cut from the same recordings too (near-duplicate frames between
   train and validation are plausible but unverified until videos are on disk).
   => random K-fold CV leaks; CV must be grouped by recording/lap.
5. Coverage of the lap by training clips is uneven: most tracks have 1-5 bins of 5% of the lap
   with no training clip at all; depth elsewhere up to 370 clips.
6. Speed at the same lap position varies across clips (median relative std 8%; Qatar 10.9 m/s,
   Emilia-Romagna 0.85 m/s) - laps differ (qualifying/race/fuel/traffic/safety car).
7. Sample submission: track "unknown", all numbers -1 (no information).
8. Several night/dusk races (Bahrain, Saudi, Qatar, Singapore, Las Vegas, Abu Dhabi) - large
   appearance change vs day tracks.

## Problem decomposition we are researching
(a) Appearance-based localization: which track, and where on it (fraction), from frames -
    place recognition / retrieval against 6.7 M labelled train frames, or direct regression.
(b) Motion: ego-motion / speed / yaw from monocular video (visual odometry) - gives span (distance
    travelled) and path shape, and is the only signal for unseen tracks.
(c) Geometry-to-map matching: align a VO trajectory (curvature/heading profile) to the 24 known
    racing lines to identify track + position, incl. the 4 unseen tracks.
(d) Learning formulation: video backbones, circular/ordinal position regression, fusion.
(e) Data-structure exploitation: grouped CV, joint/transductive inference across test clips,
    near-duplicate matching, open-set handling, metric-aware decoding.

## Research protocol (from the 3 skill packages - follow it)
- academic-research-plugin literature-survey: decompose into 3-5+ queries, run
  `~/cv-kaggle/f1/.venv/bin/python ~/claude-skill-repos/academic-research-plugin/lib/paper_search.py
  --query '<q>' --sources arxiv --date-start 2012-01 --max-results 20 --output json`
  (arXiv needs field syntax: abs:"..." AND abs:"..."; S2 is rate-limited, DBLP bot-checks: do not
  bypass). Add seminal papers via targeted search. Cluster into themes, find gaps, cross-domain
  transfers, 2-3 concrete proposals with feasibility, weaknesses, landing plan, fallback.
- academic-research-skills deep-research (three-way-scan / lit-review): per paper WHY / HOW / WHAT
  + method weaknesses with provenance labels [author-acknowledged, <locator>] or [reader-inferred];
  never claim weaknesses for papers you only saw the abstract of ("not assessed (read scope:
  abstract_only)"). Evidence tiers: peer-reviewed > preprint > gray literature.
  IRON RULE: every reference must be verified to exist (open its arXiv abs page / venue page /
  repo). If you cannot verify it, it does not go in. No "vibe citing".
- scientific-agent-skills literature-review / scientific-critical-thinking: record every search
  string, date and result count (search log); separate what a paper shows from what we infer;
  note the evidence's applicability to OUR setting (onboard F1, 50 fps, 5-15 s clips, no external
  data, A100 40 GB, ~2-3 weeks).
