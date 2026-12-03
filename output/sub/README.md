# Track B submission files

Every file is a full Kaggle submission (10,440 rows: clip_id, track, fraction_start, fraction_end, x1..y6). For details see `docs/trackB_log.md` (status table) and `docs/holdout_log.md`.

| File | What | LB / expected |
|---|---|---|
| `sub_v5n_shape_only.csv` (md5 bfd48757…) | ablation: v5m + telemetry path shape (w = 1) only, i.e. v5n without SPAN_MODE=2 and SIFT. Only the six path points of 5,936 seen non-exact, non-anchored rows move; start/end, unseen, exact and anchored rows identical to v5m. trackB_log §29 | **LB 0.92066**: shape alone +0.00054 over v5m (150 % of holdout est-LB +0.00036); so span2 + SIFT = +0.00085 (0.92151 − 0.92066, 144 % of +0.00059) |
| **`sub_v5n_span2_sift_shape.csv`** (md5 7dd9321f…) | v5m + three stacker-level add-ons on seen rows: `SPAN_MODE=2` (direct span residual), SIFT end features, telemetry path shape (w = 1, post-processing of the six path points). Built on the Torch reproduction of v5m with v5m's own anchor rows pinned; differs from v5m in 5,951 seen non-exact rows only (unseen, 638 exact and 519 anchored rows identical). trackB_log §29 | **LB 0.92151** (best; +0.00139 over v5m, 143 % of holdout est-LB +0.00097; expected ≈ 0.9205) |
| `sub_v4m_anchor.csv` (md5 47725776…) | v4l + partial train-footage anchors on 514 seen rows (start/end blended with frame-matched train positions, §21) + seam fix | LB 0.91649 (expected ≈ 0.924) |
| `sub_v4e_seen_v4a_unseen.csv` (64fabe53…) | diagnostic: v4e seen rows (path_audio shape + end refit), 638 exact-footage rows and all unseen rows as in v4a. LB − 0.90625 = path_audio step | **LB 0.90783** (gates ≈ 0.912–0.913) |
| `sub_v4h_seen_v4a_unseen.csv` (ff106835…) | diagnostic: v4h seen rows (+ end stacker with 3 frame-alignment runs), unseen rows as in v4a. LB − previous = stacker step | **LB 0.91157** (gates ≈ 0.919) |
| `sub_v4m_seen_v4a_unseen.csv` (cf6ab1f0…) | diagnostic: v4m seen rows (+ RATE, seam fix, anchors), unseen rows as in v4a. LB − previous = those three; 0.91649 − this = unseen chain v4a → v4m | **LB 0.91251** (gates ≈ 0.920) |
| `sub_cand_A_v4m_ends_v4a_path.csv` (cf259055…) | diagnostic: v4m, but x1..y6 of the 6,470 seen non-exact rows taken from v4a (start/end, unseen rows and the 638 exact rows stay v4m). Splits the seen gain into ends vs audio-shaped path points (§24) | **LB 0.91330** (expected 0.9131): path points worth +0.0032, ~52 % of holdout; ends similar. Keep path points |
| `sub_cand_B_v4m_stack_revert_aff075.csv` (c4c4f752…) | diagnostic: v4m, but the 1,973 seen clips that are not exact-footage, not anchor-blended and have mean frame-align affinity aff1 < 0.75 get fraction_start/end and x1..y6 from the pre-stack rows (`sub_v4r_pa.csv`, md5 07efc580…). Tests whether the end stacker hurts on test-only clips outside the holdout's aff1 range (§24) | **LB 0.91620** (−0.0003 vs v4m): stacker worth ≈ +0.0003 on those clips, weaker but not harmful. No aff1 gate |
| `sub_v4l_rate_lagc_seam.csv` (4084128f…) | seen path points via learned distance → fraction rate (§18) + per-circuit yaw lags on unseen (§19) + lap-seam fix (§20), on top of v4k | expected ≈ 0.924 |
| `sub_v4k_ftlag_stack.csv` (b160e1ae…) | v4h seen + unseen rows with the yaw lag fixed upstream, fine-tuned test audio, unseen stacker on top (§16) | expected ≈ 0.923–0.924 |
| `sub_v4k0_ftlag.csv` (02d77294…) | v4k without the unseen stacker | expected ≈ 0.922 |
| `sub_v4j_unseenstack.csv` (7ad1ba6f…) | v4h_ts + unseen rows corrected for the yaw-model lag (unseen residual stacker, §15) | expected ≈ 0.923 |
| `sub_v4h_ts.csv` (2831ab91…) | v4h + unseen rows rebuilt with test audio ×1/1.0225 (§14) | expected ≈ 0.921 |
| `sub_v4h_endstack3.csv` (3fb9b612…) | v4g stacker + three frame-alignment runs (§13) | expected ≈ 0.920 |
| `sub_v4g_endstack.csv` (10457633…) | v4f + seen residual end stacker (§13) | expected ≈ 0.919 |
| `sub_v4f_unseen_pseudo.csv` (9921eae8…) | v4e + unseen pseudo-label kNN refinement (§8) | expected ≈ 0.913 |
| `sub_v4e_pathaudio_ends.csv` (67aa5161…) | v4c + audio-shaped path points and start/end refit (§7) | expected ≈ 0.912 |
| `sub_v4d_pathaudio.csv` (b2535566…) | v4c + audio-shaped path points (§6) | not submitted |
| `sub_v4c_drive_refine.csv` (74f0efb8…) | v4a + per-clip refinement in drives | not submitted |
| `sub_v4b_drive_span06.csv` (0137d5b0…) | v4a + seen span blended with audio distance | 0.90392 |
| `sub_v4a_drive.csv` (9430af55…) | v3 + whole-drive matching for unseen circuits | 0.90625 |
