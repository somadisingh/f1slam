# Holdout looks (frozen 15%, fold = -1)

| date | change | est-LB folds | est-LB holdout | submitted |
|---|---|---|---|---|
| 2026-12-01 | A1 + overlap (baseline, holdout not yet scored) | 0.80 (seen 0.9226) | — | yes: LB 0.79866 |
| 2026-12-01 | + unseen-circuit geometry (open-set + fragments + HMM) | 0.893 (seen 0.9226, unseen sim 0.693) | seen part unchanged → same +0.093 | yes: LB 0.87327 |
| 2026-12-01 | v3: A1 REFINE=2 + audio-blended geometry (GEO_W 0.5) + pseudo-label refine, v2 assignment kept (`src/gate.py`) | +0.0070 (CI +0.0062…+0.0078; seen 0.9226→0.9236, unseen sim 0.694→0.741) | +0.0070 (seen 0.9218→0.9217, unseen sim holdout laps 0.688→0.742) | yes: LB 0.87686 (+0.0036 vs v2; about half the estimated gain, so implied unseen-test gain ≈ +0.027 vs +0.047 in sim) |
| 2026-12-01 | test↔test chains (A1 chain Viterbi path + geometry chains + chained pseudo-refine) vs v3 | +0.0025 (CI +0.0017…+0.0033; seen 0.9236→0.9257, unseen sim 0.741→0.746) | +0.0034 (seen 0.9217→0.9245) | no: below the +0.005 fold bar; held to combine |
