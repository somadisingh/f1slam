"""Same-lap telemetry xy for exact-footage rows (audit idea 1, docs/audit_research_opus.md).

An exact-footage test row shares its video with a train clip `donor` from the same lap. Its fraction_start/end are
copied from the donor, but its six path points are map lookups. The donor's own telemetry xy at the same instants is
the truth up to a similarity transform (which the metric removes), so we copy that instead.

Instants: the donor time t0 where its track_fraction equals fs and t1 where it equals fe; point k is at
t0 + q_k (t1 - t0), q = 0.25..0.75. Donor xy is moved into the map frame by a similarity fit of the donor's whole
telemetry onto map(track_fraction), so rows that are only partly covered can mix copied and map points.

  python analysis/exact_xy_copy.py val     # single donor;  valm: same-lap clips joined, query left out
                                          # train pairs from the same lap: map lookup vs copied xy
  python analysis/exact_xy_copy.py build IN.csv OUT.csv   # apply to the 638 exact rows of a submission
"""
import glob
import sys
import unicodedata

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from metric import path_error, similarity_fit  # noqa: E402

QS = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
N = lambda s: unicodedata.normalize("NFC", s)


def load_maps():
    maps = {}
    for f in glob.glob("data/meta/tracks/*.csv"):
        m = pd.read_csv(f).sort_values("fraction")
        maps[N(m.track.iloc[0])] = (m.fraction.to_numpy(), m[["x_m", "y_m"]].to_numpy())
    return maps


def map_at(maps, track, f):
    fr, xy = maps[track]
    f = np.mod(f, 1.0)
    fr2 = np.r_[fr, 1.0]
    xy2 = np.r_[xy, xy[:1]]
    return np.c_[np.interp(f, fr2, xy2[:, 0]), np.interp(f, fr2, xy2[:, 1])]


def load_tel():
    tel = pd.read_csv("data/meta/train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m", "track_fraction"])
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


def s_path(pred, true):
    tl = np.linalg.norm(np.diff(true, axis=0), axis=1).sum()
    return max(0.0, 1 - path_error(pred, true, tl) / 0.2)


def val():
    maps = load_maps()
    tel = load_tel()
    tr = pd.read_csv("data/meta/train.csv").set_index("clip_id")
    tr["track"] = tr.track.map(N)
    folds = pd.read_csv("splits/folds.csv").set_index("clip_id")
    tr = tr.join(folds[["lap_id"]])
    rows = []
    for (trk, lap), g in tr.groupby(["track", "lap_id"]):
        ids = list(g.index)
        for q in ids:
            tq, xyq, fq = tel[q]
            T = tr.loc[q, "duration_s"]
            true = np.c_[np.interp(QS * T, tq, xyq[:, 0]), np.interp(QS * T, tq, xyq[:, 1])]
            fs, fe = tr.loc[q, "fraction_start"], tr.loc[q, "fraction_end"]
            for dn in ids:
                if dn == q:
                    continue
                d = tel[dn]
                pts, ok = copy_points(maps, trk, d, fs, fe)
                if pts is None or not ok.all():
                    continue
                # current exact-row method: map lookup at donor fractions of the same instants
                t, xy, f = d
                a = fs + np.round(f[0] - fs)
                t0 = np.interp(a, f, t)
                t1 = np.interp(a + np.mod(fe - fs, 1), f, t)
                fmap = np.interp(t0 + QS * (t1 - t0), t, f)
                mp = map_at(maps, trk, fmap)
                # sanity: same lap really? donor xy at the query's instants vs truth, after similarity
                rows.append(dict(q=q, donor=dn, track=trk, sp_map=s_path(mp, true), sp_copy=s_path(pts, true),
                                 dT=(t1 - t0) - T))
                break
    r = pd.DataFrame(rows)
    print(f"{len(r)} query clips with a fully covering same-lap donor")
    print(r[["sp_map", "sp_copy", "dT"]].describe().round(4).to_string())
    per = r.groupby("track")[["sp_map", "sp_copy"]].mean()
    print(per.round(4).to_string())
    print("copy worse than map on", (r.sp_copy < r.sp_map - 0.01).mean().round(4), "of pairs")
    r.to_csv("/private/tmp/claude-501/s/517768796207/scratchpad/exact_xy_val.csv", index=False)


def build(inp, out):
    """Copy same-lap xy into the exact-footage rows of a submission (all six instants must be covered)."""
    maps = load_maps()
    tel = load_tel()
    sub = pd.read_csv(inp)
    ex = pd.read_csv("releases/exact_footage_638.csv").set_index("clip_id")
    od = pd.read_csv("releases/overlap_detect.csv").set_index("clip_id")
    fo = pd.read_csv("splits/folds.csv").set_index("clip_id")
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
    best = (None, None)
    for T, XY, F, mem in segs:
        pts, ok = copy_points(maps, track, (T, XY, F), fs, fe)
        if pts is not None and ok.all():
            return pts, ok
    return best


def val_merged():
    maps = load_maps()
    tel = load_tel()
    tr = pd.read_csv("data/meta/train.csv").set_index("clip_id")
    tr["track"] = tr.track.map(N)
    tr = tr.join(pd.read_csv("splits/folds.csv").set_index("clip_id")[["lap_id"]])
    rows = []
    for (trk, lap), g in tr.groupby(["track", "lap_id"]):
        ids = list(g.index)
        for q in ids:
            others = [c for c in ids if c != q]
            if not others:
                continue
            fs, fe = tr.loc[q, "fraction_start"], tr.loc[q, "fraction_end"]
            single = any(copy_points(maps, trk, tel[c], fs, fe)[0] is not None for c in others)
            segs = merge_lap(tel, others)
            pts, ok = seg_copy(maps, trk, segs, fs, fe)
            if pts is None:
                continue
            tq, xyq, fq = tel[q]
            Tq = tr.loc[q, "duration_s"]
            true = np.c_[np.interp(QS * Tq, tq, xyq[:, 0]), np.interp(QS * Tq, tq, xyq[:, 1])]
            fmap = np.interp(QS * Tq, tq, fq)
            rows.append(dict(track=trk, single=single, sp_map=s_path(map_at(maps, trk, fmap), true),
                             sp_copy=s_path(pts, true)))
    r = pd.DataFrame(rows)
    print(r.groupby("single")[["sp_map", "sp_copy"]].agg(["count", "mean", "min"]).round(4).to_string())
    print("merged-only, copy worse than map by >0.01:", ((r.sp_copy < r.sp_map - 0.01) & ~r.single).sum())


# Tried and dropped: copying only the covered instants of partly covered rows (rest from the map), timed by a
# linear fraction guess: train s_path 0.869 vs 0.981 for map points, because the test clip duration is unknown here.

if __name__ == "__main__":
    {"val": val, "valm": val_merged, "build": build}[sys.argv[1]](*sys.argv[2:])
