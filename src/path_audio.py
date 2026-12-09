"""Audio-shaped path points and ends for seen-circuit rows (the stacker's input rows).

A1 places the six path points from its per-frame appearance posterior; the along-track spacing between them is the
main path error. The audio speed model (src/audio_speed.py) gives the within-clip distance profile D(t)/D(T); only
its shape is used, so its global scale bias cancels. Distance driven is turned into track fraction through a learned
per-location rate g(f) = d(fraction * L) / d(distance) (racing line vs map line; median over train telemetry in 2 m
bins, holdout laps excluded and, for OOF rows, the clip's own fold excluded).

Fit: [fs, f25..f75, fe] ~ c0 + c1 * [0, profile, 1] by least squares (A1 values, fractions unwrapped near fs).
New path = W * fit + (1 - W) * A1; new ends = WF * fit + (1 - WF) * A1. Rows whose fitted span disagrees with A1's by
more than MAXDEV keep their A1 values.

  python -I src/path_audio.py oof     <data> <a1_oof.csv>         <speed_folds.npz> <out.csv>
  python -I src/path_audio.py holdout <data> <a1_holdout.parquet> <test_speed.npz>  <out.csv>
  python -I src/path_audio.py test    <data> <a1_test.csv>        <test_speed.npz>  <out.csv>   (seen circuits only)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metric import score  # noqa: E402
from submission import track_csv, track_length  # noqa: E402

QS = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
W, WF, WE, MAXDEV = 0.7, 0.5, 1.0, 0.15  # path weight, end weight, LS weight of the two end anchors, max |c1/span - 1|
UNSEEN = {"2025_dutch", "2025_miami", "2025_são_paulo"}
COLS = [c for k in range(1, 7) for c in (f"x{k}", f"y{k}")]
FOLDS = Path(__file__).resolve().parents[1] / "splits/folds.csv"
mode, DATA, INP, SPEED, OUT = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]

_maps = {}


def mp(t):
    if t not in _maps:
        m = pd.read_csv(track_csv(DATA, t))
        f, xy = m.fraction.to_numpy(), m[["x_m", "y_m"]].to_numpy()
        if f[-1] < 1:
            f, xy = np.r_[f, 1.0], np.r_[xy, xy[:1]]
        fd = np.linspace(0, 1, 20001)
        _maps[t] = (f, xy, fd, np.c_[np.interp(fd, f, xy[:, 0]), np.interp(fd, f, xy[:, 1])])
    return _maps[t]


def m2xy(t, fr):
    f, xy, _, _ = mp(t)
    fr = np.mod(fr, 1)
    return np.c_[np.interp(fr, f, xy[:, 0]), np.interp(fr, f, xy[:, 1])]


def proj(t, p, fs, fe):
    """Map xy points to unwrapped fractions near [fs, fe]."""
    _, _, fd, xyd = mp(t)
    w = fe - fs
    base = np.linspace(fs - 0.3 * w - 0.002, fe + 0.3 * w + 0.002, 3000)
    c = np.mod(base, 1)
    cx = np.c_[np.interp(c, fd, xyd[:, 0]), np.interp(c, fd, xyd[:, 1])]
    return np.array([base[np.argmin(((cx - q) ** 2).sum(1))] for q in p])


def load_speed(p):
    z = np.load(p)
    off, speed, ids = z["offsets"], z["speed"], z["clip_ids"]  # each npz key access decompresses the whole array
    return {c: speed[off[i]:off[i + 1]].astype(np.float64) for i, c in enumerate(ids)}


_G, _TEL, _LEN = {}, None, {}
RBIN = 2.0


def rate(t, excl):
    """g(f) per 2 m bin for track t from train telemetry without holdout laps and without fold `excl`."""
    global _TEL
    key = (t, excl)
    if key not in _G:
        if _TEL is None:
            tr_ = pd.read_csv(DATA / "train.csv").set_index("clip_id")
            fo_ = pd.read_csv(FOLDS).set_index("clip_id")
            _TEL = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "track_fraction", "speed_mps"])
            _TEL["track"] = _TEL.clip_id.map(tr_.track)
            _TEL["fold"] = _TEL.clip_id.map(fo_.fold)
        if t not in _LEN:
            _LEN[t] = track_length(DATA, t)
        Lt = _LEN[t]
        g = _TEL[(_TEL.track == t) & (_TEL.fold != -1) & (_TEL.fold != excl)]
        nb = int(np.ceil(Lt / RBIN))
        num, den = np.zeros(nb), np.zeros(nb)
        for _, x in g.groupby("clip_id"):
            u = np.unwrap(x.track_fraction.to_numpy() * 2 * np.pi) / (2 * np.pi)
            v = x.speed_mps.to_numpy()
            b = np.minimum((np.mod(u[:-1], 1) * nb).astype(int), nb - 1)
            np.add.at(num, b, np.diff(u) * Lt)
            np.add.at(den, b, 0.5 * (v[1:] + v[:-1]) * np.diff(x.t_s.to_numpy()))
        gr = pd.Series(np.where(den > 50, num / np.maximum(den, 1e-6), np.nan)).interpolate(limit_direction="both").to_numpy()
        k = 5
        _G[key] = np.convolve(np.r_[gr[-k:], gr, gr[:k]], np.ones(2 * k + 1) / (2 * k + 1), "same")[k:-k]
    return _G[key]


def profile(v, t, fs, excl):
    """Normalised map distance at the six path instants: audio speed -> map metres through the per-location rate."""
    gr = rate(t, excl)
    nb, Lt = len(gr), _LEN[t]
    f, M = fs, np.zeros(len(v) + 1)
    for i, vi in enumerate(v):
        dm = gr[min(int(np.mod(f, 1) * nb), nb - 1)] * max(vi, 1.0) * 0.02
        f += dm / Lt
        M[i + 1] = M[i] + dm
    tt = np.arange(len(v) + 1) * 0.02
    return np.interp(QS * tt[-1], tt, M) / max(M[-1], 1e-6)


def reshape(t, fs, fe, fa, v, excl=None):
    """fs < fe and the A1 path fractions fa unwrapped near fs. Returns new xy (6, 2), fs, fe (mod 1), or Nones."""
    pr = profile(v, t, fs, excl)
    x, y = np.r_[0.0, pr, 1.0], np.r_[fs, fa, fe]
    w = np.r_[WE, np.ones(6), WE]
    c1, c0 = np.polyfit(x, y, 1, w=np.sqrt(w))
    span = fe - fs
    dev = abs(c1 / span - 1) if span > 0 else np.inf
    if not np.isfinite(dev) or dev > MAXDEV:
        return None, None, None
    xy = m2xy(t, W * (c0 + c1 * pr) + (1 - W) * fa)
    return xy, (WF * c0 + (1 - WF) * fs) % 1, (WF * (c0 + c1) + (1 - WF) * fe) % 1


def truth_points(ids, dur):
    """Six true path points and the full telemetry path per train clip (for scoring)."""
    tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m"])
    tp = {}
    for cid, g in tel[tel.clip_id.isin(ids)].groupby("clip_id"):
        T = dur[cid]
        tp[cid] = (np.c_[np.interp(QS * T, g.t_s, g.x_m), np.interp(QS * T, g.t_s, g.y_m)], g[["x_m", "y_m"]].to_numpy())
    return tp


def report(base, new):
    tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
    L = {t: track_length(DATA, t) for t in tr.track.unique()}
    tp = truth_points(base.index, tr.duration_s)
    s0, o0 = score(base, tr.loc[base.index], L, tp)
    s1, o1 = score(new, tr.loc[base.index], L, tp)
    print(f"{mode}: track-weighted {s0:.4f} -> {s1:.4f} ({s1 - s0:+.4f}); s_path {o0.s_path.mean():.4f} -> "
          f"{o1.s_path.mean():.4f}")


sp = load_speed(SPEED)
n = 0
if mode == "holdout":
    h = pd.read_parquet(INP)
    base = h[["track", "fraction_start", "fraction_end"] + COLS]
    new = base.copy()
    for cid, r in h.iterrows():
        if cid not in sp:
            continue
        fs = r.fraction_start
        fa = fs + ((r[[f"f{int(q * 100)}" for q in QS]].to_numpy(float) - fs + 0.5) % 1 - 0.5)
        xy, nfs, nfe = reshape(r.track, fs, fs + (r.fraction_end - fs) % 1, fa, sp[cid])
        if xy is not None:
            new.loc[cid, COLS] = xy.reshape(-1)
            new.loc[cid, ["fraction_start", "fraction_end"]] = [nfs, nfe]
            n += 1
    report(base, new)
    new.to_csv(OUT, float_format="%.7f")
else:
    rows = pd.read_csv(INP).set_index("clip_id")
    if mode == "oof":
        rows = rows[rows.fold >= 0]
    new = rows if mode == "test" else rows[["track", "fraction_start", "fraction_end"] + COLS].copy()
    base = new.copy()
    for cid, r in base.iterrows():
        if cid not in sp or (mode == "test" and r.track in UNSEEN) or (mode == "oof" and len(sp[cid]) < 10):
            continue
        fs = r.fraction_start
        fe = fs + (r.fraction_end - fs) % 1
        fa = proj(r.track, r[COLS].to_numpy(float).reshape(6, 2), fs, fe)
        xy, nfs, nfe = reshape(r.track, fs, fe, fa, sp[cid], int(rows.at[cid, "fold"]) if mode == "oof" else None)
        if xy is not None:
            new.loc[cid, COLS] = xy.reshape(-1)
            new.loc[cid, ["fraction_start", "fraction_end"]] = [nfs, nfe]
            n += 1
    if mode == "oof":
        report(base, new)
        new.assign(fold=rows.fold).to_csv(OUT, float_format="%.7f")
    else:
        new.reset_index().to_csv(OUT, index=False, float_format="%.6f")
print(f"{mode}: reshaped {n} of {len(new)} rows -> {OUT}")
