# Unseen circuits (Dutch, Miami, São Paulo): code behind `inputs/unseen_rows_v4m.csv`

3,332 test clips come from circuits with no training video (about 13 % of the score). Their rows are produced by the
chain below and shipped as a frozen input (`inputs/unseen_rows_v4m.csv`); `run.sh` only joins them in. This folder holds
the exact versions of the scripts that made them. It is self-contained: `a1_hmm.py`, `chain_a1.py`, `metric.py`,
`submission.py` here are the versions these scripts were run with (the seen pipeline's own copies are in `src/`).
Every script's docstring gives its usage and options; `docs/trackB_log.md` gives the numbers for every step.

No circuit labels or coordinates are entered by hand: the circuit of every drive comes from the map fit, and every
position from the audio-distance / yaw fit to the map, then the refinement and the stacker below. (`geo_assign.py`
can take the organiser's published São Paulo clip count as a constraint; it only matters for the 9 clips that sit in
no drive.)

## Steps, in order

| Step | Script | What it does | Log |
|---|---|---|---|
| 1. Open set | `openset.py` | Flags test clips whose frames have no good match among the seen circuits (top-1 kNN similarity, threshold fitted on simulated unseen triples) | trackB_log §1 |
| 2. Groups | `unseen_cluster.py` | Groups the flagged clips by place recognition among themselves | §1 |
| 3. Yaw | `flow_feats.py` → `motion_reg.py` | Farneback flow-grid features per clip, HistGB regressor for yaw rate (trained on train telemetry) | §1 |
| 4. Geometry | `geo_match.py` → `geo_assign.py` | Per-clip HMM of yaw against map curvature × speed profile; fragment → circuit assignment (fallback for clips in no drive) | §1 |
| 5. Drives | `drive_match.py` | Stitches overlapping clips into drives (frame kNN + audio distance), fits each drive to a map in one rigid FFT correlation; per-circuit yaw lag `YAW_LAGS` (§19) | §1, §5, §16, §19 |
| 6. Refine | `drive_refine.py` (uses `pseudo_refine.py`) | Pseudo-label kNN re-localisation of every clip among the other clips of its circuit, audio-shape fit, two rounds | §8, §16 |
| 7. Lag choice | `lag_sel.py` | Picks each unseen circuit's yaw lag from test-time data (apex statistic), mapped by a fit on the simulated circuits: Dutch 0.15 s, Miami 0.21 s, São Paulo 0.30 s | §19 |
| 8. Stacker | `unseen_stack.py` | Residual HGB on start / end / path points, trained on the simulated unseen triples (no track id), applied at a = 0.5 | §15, §16 |

Audio speed for these clips is the fine-tuned test audio (`src/audio_adapt.py`, `audio_adapt_test_speed.npz`).
The stacker output (`unseen_ft_lagc_a05.csv`) went through the lap-seam fix of `src/assemble.py`; the result is
`inputs/unseen_rows_v4m.csv`, unchanged in every later build (v4m … v5r).

## Validation

Every step was gated on two simulated triples of seen circuits (hungarian / singapore / british and
japanese / canadian / bahrain): their video, audio and yaw models were trained without the triple, and they were run
through the same chain as the test circuits. Drive matching picked the right circuit for 62 of 62 simulated drives.
Simulated score: geometry 0.689 → drives 0.879 → refinement 0.892 → lag fix + stacker 0.905.

## Typical commands (Torch, 16 CPUs)

```bash
MODE=test python -u -I unseen/drive_match.py <data> <bundle> <speed_dir> <out>      # bundle: A1 features, groups, geo_res.pkl
YAW_LAGS=... TEST_SCALE=1.0 python -u -I unseen/drive_refine.py <data> <bundle> <speed_dir> <out>
python -u -I unseen/unseen_stack.py <data> <speed_dir> <sim_run_dirs> <drive_test.csv> <out.csv>
```
