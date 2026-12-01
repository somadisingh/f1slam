"""Physics speed profile from map geometry (for circuits without telemetry: Dutch, Miami, São Paulo).

Quasi-steady-state lap model on the reference racing line (5 m resolution):
  curvature k(s) = d(heading)/ds, smoothed over SMOOTH m;
  cornering limit  v_c(s) = sqrt(a_lat(v) / |k|) with a_lat = c0 + c1 v^2 (downforce), solved by fixed point,
  capped at vmax;
  forward pass  (acceleration)  v_{i+1}^2 <= v_i^2 + 2 ds * a_acc(v),  a_acc = a0 * (1 - v / vmax);
  backward pass (braking)        v_i^2     <= v_{i+1}^2 + 2 ds * a_brk(v), a_brk = b0 + b1 v^2.
Closed lap: passes run twice around. Parameters are fitted to the median telemetry speed of the seen circuits
(Nelder-Mead on the median absolute relative error) and checked leave-one-circuit-out.
Usage: python -I src/speed_from_map.py <data_dir> [out.npz]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from submission import TRACKS, track_csv  # noqa: E402

DS = 5.0


def resample(data, t):
    m = pd.read_csv(track_csv(data, t))
    xy = m[["x_m", "y_m"]].to_numpy()
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    L = s[-1]
    n = int(L // DS)
    ss = np.linspace(0, L, n, endpoint=False)
    return np.c_[np.interp(ss, s, xy[:, 0]), np.interp(ss, s, xy[:, 1])], L


def curvature(xy, smooth=30.0):
    d = np.diff(np.r_[xy, xy[:1]], axis=0)
    th = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    k = np.gradient(th) / DS
    w = max(1, int(smooth / DS))
    kern = np.ones(w) / w
    kk = np.r_[k[-w:], k, k[:w]]
    return np.convolve(kk, kern, "same")[w:-w], th


def profile(k, p):
    c0, c1, a0, b0, b1, vmax = p
    v = np.full(len(k), vmax)
    ak = np.abs(k) + 1e-9
    for _ in range(4):  # a_lat depends on v (downforce): fixed point
        v = np.minimum(vmax, np.sqrt((c0 + c1 * v ** 2) / ak))
    vc = v.copy()
    n = len(k)
    v = vc.copy()
    for _ in range(2):  # forward (accel), closed lap
        for i in range(n):
            j = (i + 1) % n
            v[j] = min(v[j], np.sqrt(v[i] ** 2 + 2 * DS * max(a0 * (1 - v[i] / vmax), 0)))
    for _ in range(2):  # backward (braking)
        for i in range(n - 1, -1, -1):
            j = (i + 1) % n
            v[i] = min(v[i], np.sqrt(v[j] ** 2 + 2 * DS * (b0 + b1 * v[j] ** 2)))
    return v


def main():
    DATA = Path(sys.argv[1])
    out = sys.argv[2] if len(sys.argv) > 2 else None
    tr = pd.read_csv(DATA / "train.csv", usecols=["clip_id", "track"]).set_index("clip_id").track
    tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "speed_mps", "track_fraction"])
    tel["track"] = tr.reindex(tel.clip_id).to_numpy()
    geo, med = {}, {}
    for t in TRACKS:
        xy, L = resample(DATA, t)
        k, th = curvature(xy)
        geo[t] = (k, L)
        g = tel[tel.track == t]
        if len(g):
            b = np.minimum((g.track_fraction.to_numpy() * len(k)).astype(int), len(k) - 1)
            m = pd.Series(g.speed_mps.to_numpy()).groupby(b).median()
            med[t] = (m.index.to_numpy(), m.to_numpy())
    seen = sorted(med)

    def loss(p, tracks):
        if min(p) <= 0:
            return 9.0
        e = []
        for t in tracks:
            v = profile(geo[t][0], p)
            idx, m = med[t]
            e.append(np.abs(v[idx] - m) / m)
        return float(np.median(np.concatenate(e)))

    p0 = np.array([25.0, 0.004, 12.0, 20.0, 0.004, 95.0])
    fit = minimize(loss, p0, args=(seen,), method="Nelder-Mead", options=dict(maxiter=600, xatol=1e-4, fatol=1e-5))
    p = fit.x
    print("params c0 c1 a0 b0 b1 vmax:", np.round(p, 4), f"| median rel err all seen {fit.fun:.4f}")
    # leave-one-circuit-out
    rows = []
    for t in seen:
        others = [s for s in seen if s != t]
        f = minimize(loss, p, args=(others,), method="Nelder-Mead", options=dict(maxiter=200))
        v = profile(geo[t][0], f.x)
        idx, m = med[t]
        rel = (v[idx] - m) / m
        lap_t_true = np.sum(DS / np.interp(np.arange(len(v)), idx, m))
        lap_t_pred = np.sum(DS / v)
        rows.append((t, np.median(np.abs(rel)), np.mean(rel), lap_t_pred / lap_t_true - 1))
    r = pd.DataFrame(rows, columns=["track", "med_abs_rel", "bias", "lap_time_err"]).set_index("track")
    print(r.round(3).to_string())
    print(f"LOCO: median |rel err| {r.med_abs_rel.median():.3f}; mean bias {r.bias.mean():+.3f}; "
          f"lap-time err median {r.lap_time_err.abs().median():.3f}")
    if out:
        np.savez(out, params=p, **{f"v_{t}": profile(geo[t][0], p) for t in TRACKS},
                 **{f"k_{t}": geo[t][0] for t in TRACKS}, **{f"L_{t}": geo[t][1] for t in TRACKS})
        print("saved", out)


if __name__ == "__main__":
    main()
