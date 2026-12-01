# Holdout looks (frozen 15%, fold = -1)

| date | change | est-LB folds | est-LB holdout | submitted |
|---|---|---|---|---|
| 2026-12-01 | A1 + overlap (baseline, holdout not yet scored) | 0.80 (seen 0.9226) | — | yes: LB 0.79866 |
| 2026-12-01 | + unseen-circuit geometry (open-set + fragments + HMM) | 0.893 (seen 0.9226, unseen sim 0.693) | seen part unchanged → same +0.093 | yes: LB 0.87327 |
| 2026-12-01 | v3: A1 REFINE=2 + audio-blended geometry (GEO_W 0.5) + pseudo-label refine, v2 assignment kept (`src/gate.py`) | +0.0070 (CI +0.0062…+0.0078; seen 0.9226→0.9236, unseen sim 0.694→0.741) | +0.0070 (seen 0.9218→0.9217, unseen sim holdout laps 0.688→0.742) | yes: LB 0.87686 (+0.0036 vs v2; about half the estimated gain, so implied unseen-test gain ≈ +0.027 vs +0.047 in sim) |
| 2026-12-01 | v4a: v3 + unseen circuits by whole-drive matching (`src/drive_match.py`: stitch clips by frame matches + audio distance, rigid yaw-curvature fit per drive; 3,323/3,332 clips in 21 drives; 651 circuit changes vs v3; São Paulo 1,750 vs organiser 1,747) | +0.0180 (CI +0.0173…+0.0186; seen unchanged, unseen sim 0.741→0.879) | not valid yet: LOCO audio had no holdout-lap speeds (holdout clips fell back to v2 geometry); rerun pending | yes: LB 0.90625 (+0.0294 vs v3, above estimate; implied unseen-test ≈0.83 with seen 0.918) |
| 2026-12-01 | v4b: v4a + seen span = 0.6·A1 + 0.4·0.995·audio distance (`analysis/build_v4.py`, SPAN_W=0.6) | +0.0023 (seen OOF 0.9226→0.9252, CI +0.0023…+0.0029, ×20/23) | +0.0030 (seen holdout 0.9217→0.9252) | yes: LB 0.90392 (−0.0023 vs v4a). Test audio runs long: audio/A1 span median 1.017 on test seen clips (|diff| med 14.4 m) vs 1.000 on holdout (7.7 m) → audio domain shift on test; blend reverted |
