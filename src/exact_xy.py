"""Same-lap telemetry xy for the exact-footage rows of a submission.

An exact-footage test row shares its video with a train clip `donor` (src/overlap_detect.py) from the same lap. Its
fraction_start/end are the donor's, but its six path points are map lookups. The lap's own telemetry xy at the same
instants is the truth up to a similarity transform (which the metric removes), so it is copied instead.

Instants: on the lap's telemetry (same-lap train clips joined where their footage overlaps), the time t0 where the
fraction equals fs and t1 where it equals fe; point k is at t0 + q_k (t1 - t0), q = 0.25..0.75. The lap xy is moved
into the map frame by a similarity fit onto map(track_fraction). Rows whose six instants are not all covered keep
their points.

usage: python -I src/exact_xy.py <data> <in.csv> <exact_footage_638.csv> <overlap_detect.csv> <out.csv>
"""
import glob
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

QS = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
N = lambda s: unicodedata.normalize("NFC", s)


def load_maps(data):
    maps = {}
    for f in glob.glob(f"{data}/tracks/*.csv"):
        m = pd.read_csv(f).sort_values("fraction")
        maps[N(m.track.iloc[0])] = (m.fraction.to_numpy(), m[["x_m", "y_m"]].to_numpy())
    return maps


def map_at(maps, track, f):
    fr, xy = maps[track]
    f = np.mod(f, 1.0)
    fr2 = np.r_[fr, 1.0]
    xy2 = np.r_[xy, xy[:1]]
    return np.c_[np.interp(f, fr2, xy2[:, 0]), np.interp(f, fr2, xy2[:, 1])]


def load_tel(data):
    tel = pd.read_csv(f"{data}/train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m", "track_fraction"])
    out = {}
    for cid, g in tel.groupby("clip_id", sort=False):
        g = g.sort_values("t_s")
        f = np.unwrap(g.track_fraction.to_numpy() * 2 * np.pi) / (2 * np.pi)  # monotone across the lap seam
        out[cid] = (g.t_s.to_numpy(), g[["x_m", "y_m"]].to_numpy(), f)
    return out


def donor_frame(maps, track, d):
    """Similarity transform taking donor telemetry xy into the map frame."""
    t, xy, f = d
    target = map_at(maps, track, f)
    # similarity_fit(P, Q) returns P fitted onto Q
    mu_p, mu_q = xy.mean(0), target.mean(0)
    P, Q = xy - mu_p, target - mu_q
    U, S, Vt = np.linalg.svd(P.T @ Q)  # minimise |s P R - Q|, row vectors
    D = np.array([1.0, np.sign(np.linalg.det(U @ Vt)) or 1.0])
    R = (U * D) @ Vt
    s = (S * D).sum() / (P ** 2).sum()
    return lambda pts: s * (pts - mu_p) @ R + mu_q


def copy_points(maps, track, d, fs, fe):
    """Six points from donor xy; None where an instant falls outside the donor clip. Returns (pts_map_frame, mask)."""
    t, xy, f = d
    # bring fs/fe onto the donor's unwrapped fraction scale
    def lift(x):
        k = np.round(f[0] - x)
        return x + k
    a = lift(fs)
    b = a + np.mod(fe - fs, 1.0)
    if not (f[0] - 1e-9 <= a <= f[-1] + 1e-9):
        return None, None
    t0 = np.interp(a, f, t)
    t1 = np.interp(b, f, t) if b <= f[-1] + 1e-9 else np.nan
    if not np.isfinite(t1):
        return None, None
    ts = t0 + QS * (t1 - t0)
    ok = (ts >= t[0] - 1e-9) & (ts <= t[-1] + 1e-9)
    pts = np.c_[np.interp(ts, t, xy[:, 0]), np.interp(ts, t, xy[:, 1])]
    return donor_frame(maps, track, d)(pts), ok


def merge_lap(tel, ids):
    """Join same-lap clips into telemetry segments on one time axis and one xy frame.

    Clips are joined where their fraction ranges overlap (shared footage): the time offset comes from a common
    fraction, the xy frame from a rigid fit on the shared instants. Returns a list of (t, xy, f, member_ids)."""
    clips = sorted(ids, key=lambda c: tel[c][2][0])
    segs = []
    for c in clips:
        t, xy, f = tel[c]
        placed = False
        for s in segs:
            T, XY, F, mem = s
            k = np.round(F[0] - f[0])
            f2 = f + k
            lo, hi = max(F[0], f2[0]), min(F[-1], f2[-1])
            if hi - lo <= 1e-4:
                continue
            fm = np.linspace(lo, hi, 20)
            dt = np.median(np.interp(fm, F, T) - np.interp(fm, f2, t))
            t2 = t + dt
            m = (t2 >= T[0]) & (t2 <= T[-1])
            if m.sum() < 3:
                continue
            P = xy[m]
            Q = np.c_[np.interp(t2[m], T, XY[:, 0]), np.interp(t2[m], T, XY[:, 1])]
            mp, mq = P.mean(0), Q.mean(0)
            U, S, Vt = np.linalg.svd((P - mp).T @ (Q - mq))
            D = np.array([1.0, np.sign(np.linalg.det(U @ Vt)) or 1.0])
            R = (U * D) @ Vt
            xy2 = (xy - mp) @ R + mq
            new = ~m
            T2 = np.r_[T, t2[new]]
            o = np.argsort(T2, kind="stable")
            s[0], s[1], s[2] = T2[o], np.r_[XY, xy2[new]][o], np.r_[F, f2[new]][o]
            mem.append(c)
            placed = True
            break
        if not placed:
            segs.append([t.copy(), xy.copy(), f.copy(), [c]])
    return [tuple(s) for s in segs]


def build(data, inp, exact, overlap, out):
    maps = load_maps(data)
    tel = load_tel(data)
    sub = pd.read_csv(inp)
    ex = pd.read_csv(exact).set_index("clip_id")
    od = pd.read_csv(overlap).set_index("clip_id")
    fo = pd.read_csv(Path(__file__).resolve().parents[1] / "splits/folds.csv").set_index("clip_id")
    idx = sub.set_index("clip_id").index
    n_copy = n_none = 0
    for cid in ex.index:
        i = idx.get_loc(cid)
        r = sub.iloc[i]
        dn = od.loc[cid, "best"]
        trk = N(r.track)
        lap = fo.index[(fo.lap_id == fo.loc[dn, "lap_id"]) & (fo.track.map(N) == N(fo.loc[dn, "track"]))]
        segs = [s for s in merge_lap(tel, list(lap)) if dn in s[3]]
        pts, ok = seg_copy(maps, trk, segs, r.fraction_start, r.fraction_end)
        if pts is None:
            n_none += 1
            continue
        n_copy += 1
        for k in range(6):
            sub.iat[i, sub.columns.get_loc(f"x{k + 1}")] = pts[k, 0]
            sub.iat[i, sub.columns.get_loc(f"y{k + 1}")] = pts[k, 1]
    print(f"exact rows: {n_copy} copied, {n_none} unchanged (six instants not covered by the donor's lap)")
    sub.to_csv(out, index=False, float_format="%.6f")


def seg_copy(maps, track, segs, fs, fe):
    """Try each merged segment; return (pts, ok) from the first whose time range covers all six instants."""
    for T, XY, F, _ in segs:
        pts, ok = copy_points(maps, track, (T, XY, F), fs, fe)
        if pts is not None and ok.all():
            return pts, ok
    return None, None


if __name__ == "__main__":
    build(*sys.argv[1:6])
