# Track B diagnostic probes

One-off analysis scripts behind the findings logged in `docs/trackB_log.md` (audio target, timing/lag,
span/path floors, error breakdown, and visual end placement). Most run on Torch against
`/scratch/pa2753/f1`; `lg_solve.py` / `loc_combo.py` / `shape_burst.py` run on burst.

| script | question |
|---|---|
| noise_floor.py, knot_noise.py | does smoothing / knot noise in the xy truth limit s_path? |
| oracle_lag.py, speed_lag.py, lag_per_clip.py | s_path from integrated speed_mps vs xy displacement; global and per-clip time shift |
| audio_vs_xy.py, speed_curve.py | how audio shape errors relate to speed_mps vs xy-displacement; ratio vs accel / yaw rate |
| shape_oracle.py, shape_burst.py, xy_shape_check.py | map-free / map-based shape A/B for audio targets (speed, xy) |
| span_floor.py, span_audio.py | span error floor from oracle speed vs integrated audio |
| breakdown.py | per-term holdout score breakdown and headroom |
| sync_probe.py, err_vs_speed.py, dt_probe.py | audio/speed/xy sync lags; end error vs speed; shared per-clip time offset |
| geo_end_probe.py | SIFT end placement against other laps near the prior |
| lg_end_probe.py, lg_extract.py, lg_solve.py | DISK+LightGlue variant (CPU crop extraction on Torch, GPU matching on burst) |
| loc_combo.py | combined SIFT+LightGlue curves with lap consensus |
| wrap_audit.py | PLAN §12.3: telemetry heading sign vs map curvature, map `fraction` vs arc length, bin spacing L/n vs DS, per circuit |
| vo_yaw.py, vo_yaw.sbatch | PLAN §12 L1: essential-matrix VO yaw rate on 200 train clips vs telemetry and the HGB flow-yaw model (killed: residual 2.3× HGB) |
| vo_dbg.py | L1 follow-up: median horizontal SIFT flow vs VO correlation with the true heading change on 3 clips |
