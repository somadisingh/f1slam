"""EDA pass 4: oracle-style error budget on train labels.

Questions:
 Q1. Given the TRUE track and fraction_start, how well does a per-track speed-profile prior
     (mean speed at each lap position, leave-one-group-out approximated by leave-clip-out on a
     coarse grid) predict fraction_end, i.e. span in metres?
 Q2. Given TRUE fraction_start/end, how wrong are the 6 path points if we take the map arc and
     assume (a) constant speed, (b) the per-track mean speed profile, for timing?
     Error = RMS over 6 points after similarity (Procrustes) alignment of pred onto truth, in metres,
     and normalised by the truth's RMS radius (scale-free).
 Q3. Path from a straight line (no turning) - the trivial baseline - for reference.
Run: .venv/bin/python -I analysis/eda4.py data/meta
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

META = Path(sys.argv[1])
tr = pd.read_csv(META / "train.csv").set_index("clip_id")
tel = pd.read_csv(META / "train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m", "speed_mps", "track_fraction"])
maps = {}
for f in (META / "tracks").glob("*.csv"):
    m = pd.read_csv(f)
    xy = m[["x_m", "y_m"]].to_numpy()
    maps[m.track.iloc[0]] = (m.fraction.to_numpy(), xy, np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())

# per-track mean speed profile on a 1000-bin fraction grid
tel = tel.merge(tr[["track"]], left_on="clip_id", right_index=True)
NB = 1000
tel["b"] = np.minimum((tel.track_fraction * NB).astype(int), NB - 1)
prof = {}
for t, g in tel.groupby("track"):
    s = g.groupby("b").speed_mps.mean().reindex(range(NB))
    s = s.interpolate(limit_direction="both")  # fill uncovered bins
    prof[t] = s.to_numpy()


def advance(t, f0, dur):
    """integrate the mean speed profile from f0 for dur seconds -> f1"""
    L = maps[t][2]
    f, tt, dt = f0, 0.0, 0.02
    while tt < dur - 1e-9:
        v = prof[t][min(int(f * NB), NB - 1)]
        f += v * dt / L
        tt += dt
    return f


def sim_err(P, Q):
    """similarity-align P onto Q; RMS residual (m) and normalised by Q's RMS radius"""
    mp, mq = P.mean(0), Q.mean(0)
    A, B = P - mp, Q - mq
    U, S, Vt = np.linalg.svd(A.T @ B)
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.diag([1, d]); R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / max((A ** 2).sum(), 1e-12)
    r = np.sqrt(((s * A @ R - B) ** 2).sum(1).mean())
    return r, r / np.sqrt((B ** 2).sum(1).mean())


def map_xy(t, f):
    fr, xy, _ = maps[t]
    return np.c_[np.interp(f, fr, xy[:, 0]), np.interp(f, fr, xy[:, 1])]


rng = np.random.default_rng(0)
ids = rng.choice(tr.index.to_numpy(), 1500, replace=False)
qs = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
rows = []
tg = tel[tel.clip_id.isin(ids)].groupby("clip_id")
for cid, g in tg:
    r = tr.loc[cid]; t = r.track; T = r.duration_s; L = maps[t][2]
    tt = g.t_s.to_numpy()
    gt = np.c_[np.interp(qs * T, tt, g.x_m), np.interp(qs * T, tt, g.y_m)]
    gt_f = np.interp(qs * T, tt, g.track_fraction)
    # Q1 span from prior
    f1_hat = advance(t, r.fraction_start, T)
    span_err_m = (f1_hat - r.fraction_end) * L
    # Q2a constant speed timing on true arc
    fa = r.fraction_start + qs * (r.fraction_end - r.fraction_start)
    ea = sim_err(map_xy(t, fa), gt)
    # Q2b mean-profile timing, rescaled to hit the true end
    fgrid = [r.fraction_start]
    for k in range(int(round(T / 0.02))):
        fgrid.append(fgrid[-1] + prof[t][min(int(fgrid[-1] * NB), NB - 1)] * 0.02 / L)
    fgrid = np.array(fgrid)
    fgrid = r.fraction_start + (fgrid - fgrid[0]) * (r.fraction_end - r.fraction_start) / max(fgrid[-1] - fgrid[0], 1e-9)
    fb = np.interp(qs * T, np.arange(len(fgrid)) * 0.02, fgrid)
    eb = sim_err(map_xy(t, fb), gt)
    # Q2c exact fractions at the 6 times (pure racing-line deviation)
    ec = sim_err(map_xy(t, gt_f), gt)
    # Q3 straight line
    ed = sim_err(np.c_[qs, np.zeros(6)], gt)
    # Q4 prior-only span + true start (what a perfect localiser of the start gets)
    fe = r.fraction_start + qs * (f1_hat - r.fraction_start)
    ee = sim_err(map_xy(t, fe), gt)
    rows.append(dict(track=t, dur=T, span_m=(r.fraction_end - r.fraction_start) * L, span_err_m=span_err_m,
                     path_const=ea[0], path_const_n=ea[1], path_prof=eb[0], path_prof_n=eb[1],
                     path_truefrac=ec[0], path_truefrac_n=ec[1], path_line=ed[0], path_line_n=ed[1],
                     path_priorspan=ee[0], path_priorspan_n=ee[1]))
o = pd.DataFrame(rows)
pd.set_option("display.width", 220)
print("Q1 span error from per-track mean speed profile given true start (m):")
print(o.span_err_m.describe().round(1).to_dict(), " |abs| median", o.span_err_m.abs().median().round(1),
      " rel |err|/span median", (o.span_err_m.abs() / o.span_m).median().round(3))
print("\nQ2/Q3 path RMS after similarity alignment, metres (and normalised by truth radius):")
for c in ["path_truefrac", "path_const", "path_prof", "path_priorspan", "path_line"]:
    print(f"  {c:15s} median {o[c].median():7.2f} m  p90 {o[c].quantile(.9):7.2f} m   norm median {o[c+'_n'].median():.4f} p90 {o[c+'_n'].quantile(.9):.4f}")
print("\nper-track span |err| median (m):\n", o.groupby("track").span_err_m.apply(lambda s: s.abs().median()).round(1).to_string())
