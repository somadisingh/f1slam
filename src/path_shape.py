"""Telemetry path shape for the seen-circuit test rows (post-processing of the stacker's six path points).

The six path points are map-line lookups at predicted fractions. The metric (src/metric.py) fits a similarity transform,
so only their shape counts, and the car's line differs from the map line. Each row's six points are mapped back to
fractions on the map line; at those fractions every train lap of the track that covers them (one clip per lap, never a
holdout lap) gives six xy points in its own frame, similarity-fitted onto the map's six points. The per-point median of
the fits replaces the row's points. Rows with fewer than MIN_DON donors, and rows of unseen circuits, keep their points.
Only train telemetry is used.

usage: python -I src/path_shape.py <data> <rows.csv> <out.csv> [workers]
  rows.csv: clip_id, track, fraction_start, fraction_end, x1..y6 (the stacker's test submission)
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metric import similarity_fit  # noqa: E402
from submission import track_csv  # noqa: E402

DATA, INP, OUT = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
WORKERS = int(sys.argv[4]) if len(sys.argv) > 4 else 16
MIN_DON = 3
W = 1.0  # weight of the donor shape against the map shape
COLS = [c for k in range(1, 7) for c in (f"x{k}", f"y{k}")]

tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
fo = pd.read_csv(Path(__file__).resolve().parents[1] / "splits/folds.csv").set_index("clip_id")
tr["fold"] = fo.fold.reindex(tr.index)
tr["lap"] = tr.track + ":" + fo.lap_id.reindex(tr.index).astype(str)
ROWS = pd.read_csv(INP).set_index("clip_id")
TEL = {}  # per track, filled in the parent before the fork (shared copy-on-write)


def mapline(t):
    m = pd.read_csv(track_csv(DATA, t))
    f, xy = m.fraction.to_numpy(), m[["x_m", "y_m"]].to_numpy()
    fd = np.linspace(0, 1, 20001)
    return fd, np.c_[np.interp(fd, f, xy[:, 0], period=1), np.interp(fd, f, xy[:, 1], period=1)]


def map6(fd, xyd, f6):
    f = np.mod(f6, 1)
    return np.c_[np.interp(f, fd, xyd[:, 0]), np.interp(f, fd, xyd[:, 1])]


def recover(fd, xyd, p6, fs, fe):
    """Fractions (unwrapped, window from fs - 0.02) of six map-line points: coarse, then refined nearest-point search."""
    span = (fe - fs) % 1
    offs = np.linspace(0, span + 0.04, 4001)
    base = fs - 0.02
    wxy = map6(fd, xyd, base + offs)
    out = []
    for pt in p6:
        j = int(np.argmin(((wxy - pt) ** 2).sum(1)))
        fine = np.linspace(offs[max(j - 2, 0)], offs[min(j + 2, 4000)], 801)
        fxy = map6(fd, xyd, base + fine)
        out.append(base + fine[int(np.argmin(((fxy - pt) ** 2).sum(1)))])
    return np.array(out)


def run(t):
    fd, xyd = mapline(t)
    clips = {}
    for c, x in TEL[t].groupby("clip_id"):
        u = np.unwrap(x.track_fraction.to_numpy() * 2 * np.pi) / (2 * np.pi)
        xy = x[["x_m", "y_m"]].to_numpy()
        if np.any(np.diff(u) <= 0):  # stationary samples: keep strictly increasing fractions for interpolation
            keep = np.r_[True, np.diff(u) > 0]
            u, xy = u[keep], xy[keep]
        clips[c] = (u, xy)
    meta = tr.loc[list(clips)]
    lo = pd.Series({c: v[0][0] for c, v in clips.items()})
    hi = pd.Series({c: v[0][-1] for c, v in clips.items()})
    out, nd = {}, {}
    for c, r in ROWS[ROWS.track == t].iterrows():
        p6 = r[COLS].to_numpy(float).reshape(6, 2)
        f6 = recover(fd, xyd, p6, r.fraction_start, r.fraction_end)
        m6 = map6(fd, xyd, f6)
        ok = (meta.fold != -1) & (lo <= f6.min()) & (hi >= f6.max())
        don = meta[ok].groupby("lap").head(1).index  # one clip per lap
        nd[c] = len(don)
        if len(don) < MIN_DON:
            continue
        fits = [similarity_fit(np.c_[np.interp(f6, clips[d][0], clips[d][1][:, 0]),
                                     np.interp(f6, clips[d][0], clips[d][1][:, 1])], m6) for d in don]
        out[c] = (m6 + W * (np.median(np.array(fits), 0) - m6)).reshape(-1)
    print(f"  {t}: {len(nd)} rows, fallback {sum(n < MIN_DON for n in nd.values())}", flush=True)
    return out, nd


if __name__ == "__main__":
    tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m", "track_fraction"])
    tel["track"] = tr.track.reindex(tel.clip_id).to_numpy()
    TEL.update({t: g.drop(columns="track") for t, g in tel.groupby("track")})
    del tel
    with Pool(WORKERS) as pool:
        res = pool.map(run, [t for t in sorted(tr.track.unique()) if t in set(ROWS.track)])
    nds = pd.Series({c: n for _, nd in res for c, n in nd.items()})
    upd = pd.DataFrame({c: v for o, _ in res for c, v in o.items()}, index=COLS).T
    new = ROWS.copy()
    new.loc[upd.index, COLS] = upd.to_numpy()
    new.reset_index().to_csv(OUT, index=False, float_format="%.6f")
    print(f"{len(nds)} seen rows, donors median {nds.median():.0f}, reshaped {len(upd)}; wrote {OUT}")
