"""Stream E, part 3: probe the OFFICIAL metric with simple decoders on training clips.

Implements (our reading of) the Kaggle formula from CONTEXT.md:
  clip = track * (0.10 + 0.25*s_start + 0.15*s_span + 0.50*s_path)
  s_start = max(0, 1 - L*|fs_pred - fs_true| / 100 m)          (NOT circular)
  s_span  = max(0, 1 - L*|span_pred - span_true| / 60 m)
  s_path  = max(0, 1 - RMSE(simfit(pred)->true) / max(len_true, 5 m) / 0.20)
Assumptions (flagged): len_true = polyline length through the 6 true points; similarity fit =
least-squares rotation+scale+translation WITHOUT reflection (Umeyama-style).
Decoders compared for s_path (track assumed correct):
  straight  : 6 equally spaced collinear points (track-agnostic, no information)
  map_const : map arc from the true start with CONSTANT speed (true span) -> isolates speed profile
  map_true  : map arc at the true fractions (upper bound of map-based decoding)
  map_off50 / map_off100 : map_true shifted along the lap by 50 / 100 m (localisation error)
  tel_true  : telemetry x,y (sanity, should be ~1)
Also: s_start under start errors and span-relative-error sensitivity.
Run: .venv/bin/python -I output/research/E_scripts/metric_probe.py data/meta
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

META = Path(sys.argv[1])
tr = pd.read_csv(META / "train.csv").set_index("clip_id")
maps = {}
for f in (META / "tracks").glob("*.csv"):
    m = pd.read_csv(f)
    xy = m[["x_m", "y_m"]].to_numpy()
    maps[f.stem] = (m.fraction.to_numpy(), xy, np.hypot(*np.diff(xy, axis=0).T).sum())

rng = np.random.default_rng(0)
ids = rng.choice(tr.index.to_numpy(), 2000, replace=False)
tel = pd.read_csv(META / "train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m", "track_fraction"])
tel = tel[tel.clip_id.isin(ids)]
Q = np.array([.25, .35, .45, .55, .65, .75])


def simfit_rmse(P, T):
    mp, mt = P.mean(0), T.mean(0)
    A, B = P - mp, T - mt
    U, S, Vt = np.linalg.svd(A.T @ B)
    d = np.sign(np.linalg.det(U @ Vt)); D = np.diag([1, d])
    R = U @ D @ Vt
    na = (A ** 2).sum()
    s = (S * np.diag(D)).sum() / na if na > 1e-12 else 0.0
    return np.sqrt((((s * A @ R) - B) ** 2).sum(1).mean())


def s_path(P, T):
    ln = max(np.hypot(*np.diff(T, axis=0).T).sum(), 5.0)
    return max(0.0, 1 - simfit_rmse(P, T) / ln / 0.20)


def mapxy(trk, f):
    fr, xy, _ = maps[trk]
    f = np.clip(f, 0, 1)
    return np.c_[np.interp(f, fr, xy[:, 0]), np.interp(f, fr, xy[:, 1])]


rows = []
for cid, g in tel.groupby("clip_id"):
    trk = tr.loc[cid, "track"]; L = maps[trk][2]
    t = g.t_s.to_numpy(); T_dur = t[-1]
    tq = Q * T_dur
    fq = np.interp(tq, t, g.track_fraction.to_numpy())
    T = np.c_[np.interp(tq, t, g.x_m), np.interp(tq, t, g.y_m)]
    fs, fe = tr.loc[cid, "fraction_start"], tr.loc[cid, "fraction_end"]
    r = dict(track=trk, L=L)
    r["straight"] = s_path(np.c_[Q, 0 * Q], T)
    r["map_const"] = s_path(mapxy(trk, fs + Q * (fe - fs)), T)
    r["map_true"] = s_path(mapxy(trk, fq), T)
    r["map_off50"] = s_path(mapxy(trk, fq + 50 / L), T)
    r["map_off100"] = s_path(mapxy(trk, fq + 100 / L), T)
    r["tel_true"] = s_path(T, T)
    r["len_true_m"] = np.hypot(*np.diff(T, axis=0).T).sum()
    r["curv_deg"] = abs(np.degrees(np.arctan2(*(T[-1] - T[-2])[::-1]) - np.arctan2(*(T[1] - T[0])[::-1])))
    rows.append(r)
R = pd.DataFrame(rows)
cols = ["straight", "map_const", "map_true", "map_off50", "map_off100", "tel_true"]
print("s_path (n=%d clips): mean / median / share==0" % len(R))
for c in cols:
    print(f"  {c:11s} {R[c].mean():.3f} {R[c].median():.3f} {(R[c] == 0).mean():.3f}")
print("straight-line s_path by true-path curvature quartile:")
R["cq"] = pd.qcut(R.curv_deg.clip(upper=360), 4, labels=False, duplicates="drop")
print(R.groupby("cq")[["straight", "map_const", "map_off100"]].mean().round(3).to_string())
print("true middle-50%% path length (m): median %.0f, 5%% %.0f" % (R.len_true_m.median(), R.len_true_m.quantile(.05)))

# start / span tolerances in lap fraction
Ls = pd.Series({k: v[2] for k, v in maps.items()})
print("\nlap length range (m): %.0f - %.0f; 100 m = %.2f%% - %.2f%% of lap; 60 m = %.2f%% - %.2f%%"
      % (Ls.min(), Ls.max(), 100 * 100 / Ls.max(), 100 * 100 / Ls.min(), 100 * 60 / Ls.max(), 100 * 60 / Ls.min()))
span_m = (tr.fraction_end - tr.fraction_start) * tr.track.map(Ls)
for rel in [0.02, 0.05, 0.10, 0.15]:
    s = np.maximum(0, 1 - rel * span_m / 60)
    print(f"span relative error {rel:.0%}: mean s_span {s.mean():.3f}")
print("clips crossing start/finish line in train: %d" % (tr.fraction_end < tr.fraction_start).sum())

# Bayes decision illustration: bimodal start posterior, triangular kernel (100 m)
x = np.linspace(-400, 400, 1601)
for sep in [80, 150, 250]:
    post = 0.6 * np.exp(-0.5 * ((x + sep / 2) / 20) ** 2) + 0.4 * np.exp(-0.5 * ((x - sep / 2) / 20) ** 2)
    post /= post.sum()
    exp_s = np.array([(post * np.maximum(0, 1 - np.abs(c - x) / 100)).sum() for c in x])
    mean = (post * x).sum()
    print(f"bimodal start posterior, modes {sep} m apart: E[s] at mean={np.interp(mean, x, exp_s):.3f}, "
          f"at major mode={np.interp(-sep / 2, x, exp_s):.3f}, at optimum({x[exp_s.argmax()]:.0f} m)={exp_s.max():.3f}")
