"""Error budget under the OFFICIAL metric (src/metric.py), track assumed correct.

Scenarios (all use the reference map polyline for positions):
  oracle_frac : true fraction at the 6 times, true start/end           -> ceiling of a map-based decoder
  true_se_prof: true start/end, timing from per-track mean speed profile rescaled to the true span
  true_se_const: true start/end, constant speed timing
  start_prior : true start, end from integrating the mean speed profile (no motion information)
  straight    : straight line path, true start/end
  telemetry_xy: the true telemetry xy (sanity: path score 1)
Run: .venv/bin/python -I analysis/eda5_budget.py data/meta
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from metric import clip_scores, path_error  # noqa: E402

META = Path(sys.argv[1])
tr = pd.read_csv(META / "train.csv").set_index("clip_id")
tel = pd.read_csv(META / "train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m", "speed_mps", "track_fraction"])
maps = {}
for f in (META / "tracks").glob("*.csv"):
    m = pd.read_csv(f); xy = m[["x_m", "y_m"]].to_numpy()
    maps[m.track.iloc[0]] = (m.fraction.to_numpy(), xy, np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())
tel = tel.merge(tr[["track"]], left_on="clip_id", right_index=True)
NB = 1000
tel["b"] = np.minimum((tel.track_fraction * NB).astype(int), NB - 1)
prof = {t: g.groupby("b").speed_mps.mean().reindex(range(NB)).interpolate(limit_direction="both").to_numpy()
        for t, g in tel.groupby("track")}


def map_xy(t, f):
    fr, xy, _ = maps[t]
    return np.c_[np.interp(f, fr, xy[:, 0]), np.interp(f, fr, xy[:, 1])]


def integrate(t, f0, T, dt=0.02):
    L = maps[t][2]; f = [f0]
    for _ in range(int(round(T / dt))):
        f.append(f[-1] + prof[t][min(int(f[-1] * NB), NB - 1)] * dt / L)
    return np.arange(len(f)) * dt, np.array(f)


qs = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
rng = np.random.default_rng(0)
ids = set(rng.choice(tr.index.to_numpy(), 2000, replace=False))
res = {k: [] for k in ["oracle_frac", "true_se_prof", "true_se_const", "start_prior", "straight", "telemetry_xy"]}
for cid, g in tel[tel.clip_id.isin(ids)].groupby("clip_id"):
    r = tr.loc[cid]; t = r.track; T = r.duration_s; L = maps[t][2]
    tt = g.t_s.to_numpy(); full = g[["x_m", "y_m"]].to_numpy()
    six = np.c_[np.interp(qs * T, tt, full[:, 0]), np.interp(qs * T, tt, full[:, 1])]
    tl = np.linalg.norm(np.diff(full, axis=0), axis=1).sum()
    span_t = r.fraction_end - r.fraction_start

    def add(k, path6, fs, fe):
        res[k].append((L * abs(fs - r.fraction_start), L * abs((fe - fs) - span_t), path_error(path6, six, tl)))

    add("telemetry_xy", six, r.fraction_start, r.fraction_end)
    add("oracle_frac", map_xy(t, np.interp(qs * T, tt, g.track_fraction)), r.fraction_start, r.fraction_end)
    add("true_se_const", map_xy(t, r.fraction_start + qs * span_t), r.fraction_start, r.fraction_end)
    ts, fg = integrate(t, r.fraction_start, T)
    fr = r.fraction_start + (fg - fg[0]) * span_t / max(fg[-1] - fg[0], 1e-9)
    add("true_se_prof", map_xy(t, np.interp(qs * T, ts, fr)), r.fraction_start, r.fraction_end)
    add("start_prior", map_xy(t, np.interp(qs * T, ts, fg)), r.fraction_start, fg[-1])
    add("straight", np.c_[qs, np.zeros(6)], r.fraction_start, r.fraction_end)

print(f"{'scenario':15s} {'score':>6s} {'s_start':>7s} {'s_span':>7s} {'s_path':>7s} | med e_span m | med e_path %  p90 e_path %")
for k, v in res.items():
    a = np.array(v)
    s, p = clip_scores(np.ones(len(a)), a[:, 0], a[:, 1], a[:, 2])
    print(f"{k:15s} {s.mean():6.3f} {p['s_start'].mean():7.3f} {p['s_span'].mean():7.3f} {p['s_path'].mean():7.3f} |"
          f" {np.median(a[:, 1]):10.1f} | {100 * np.median(a[:, 2]):10.2f} {100 * np.quantile(a[:, 2], .9):10.2f}")
