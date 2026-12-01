"""Audio-shaped path points for seen-circuit rows.

A1 places the six path points from its per-frame appearance posterior; the along-track spacing between them is the
main path error (map positions at the true fractions give s_path 0.984 vs A1 0.918). The audio speed model gives the
within-clip distance profile D(t)/D(T); its global scale bias cancels because only the shape is used.

Anchored fit: f6_A1 ~ c0 + c1 * prof (least squares), then f6 = W * fit + (1 - W) * f6_A1. Fractions are unwrapped
around fraction_start. Only path points change; track, fraction_start and fraction_end stay as given.

usage:
  python analysis/path_audio.py holdout <data> <holdout.parquet> <test_speed.npz>
  python analysis/path_audio.py build <data> <sub.csv> <test_speed.npz> <out.csv> [rows: seen|all]
  python analysis/path_audio.py oof <data> <a1_oof_predictions.csv> <speed_folds.npz> <folds.csv>
    (fold check: OOF A1 rows with x1..y6, fold-trained audio speeds; lap-bootstrap 95 % CI, est-LB = 20/23 x gain)
env ROWS_OUT (oof / holdout: write the new rows), FSFE=1 (fit fs/fe too; WF weight of fitted ends, WE LS weight of end anchors), W (default 0.7), MAXDEV (max |c1 - 1| allowed, default 0.15: larger means the shapes disagree; keep A1).
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from metric import score  # noqa: E402
from submission import track_csv  # noqa: E402
from speed_from_map import resample  # noqa: E402

QS = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
W = float(os.environ.get("W", "0.7"))
MAXDEV = float(os.environ.get("MAXDEV", "0.15"))
FSFE = os.environ.get("FSFE", "0") == "1"  # also fit start/end: anchors fs (prof 0) and fe (prof 1) join the six points
WF = float(os.environ.get("WF", "0.5"))  # weight of the fitted fs/fe vs A1's
WE = float(os.environ.get("WE", "1.0"))  # LS weight of the two end anchors relative to a path point
UNSEEN = {"2025_dutch", "2025_miami", "2025_são_paulo"}
COLS = [c for k in range(1, 7) for c in (f"x{k}", f"y{k}")]
mode, DATA = sys.argv[1], Path(sys.argv[2])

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
    off = z["offsets"]
    return {c: z["speed"][off[i]:off[i + 1]].astype(np.float64) for i, c in enumerate(z["clip_ids"])}


def profile(v):
    tt = np.arange(len(v) + 1) * 0.02
    D = np.r_[0.0, np.cumsum(v) * 0.02]
    return np.interp(QS * tt[-1], tt, D) / max(D[-1], 1e-6)


def reshape(t, fs, fe, fa, v):
    """fa: A1 path fractions (unwrapped near fs). Returns new xy (6,2) and the fitted scale c1."""
    pr = profile(v)
    c1, c0 = np.polyfit(pr, fa, 1)
    span = fa[-1] - fa[0]
    dev = abs(c1 * (pr[-1] - pr[0]) / span - 1) if span > 0 else np.inf
    if not np.isfinite(dev) or dev > MAXDEV:
        return None, dev
    return m2xy(t, W * (c0 + c1 * pr) + (1 - W) * fa), dev


def reshape_ends(t, fs, fe, fa, v):
    """Like reshape, but the fit also uses fs and fe (unwrapped, fe > fs) and returns new (fs, fe) mod 1 too."""
    pr = profile(v)
    x, y = np.r_[0.0, pr, 1.0], np.r_[fs, fa, fe]
    w = np.r_[WE, np.ones(6), WE]
    c1, c0 = np.polyfit(x, y, 1, w=np.sqrt(w))
    span = fe - fs
    dev = abs(c1 / span - 1) if span > 0 else np.inf
    if not np.isfinite(dev) or dev > MAXDEV:
        return None, None, None, dev
    xy = m2xy(t, W * (c0 + c1 * pr) + (1 - W) * fa)
    return xy, (WF * c0 + (1 - WF) * fs) % 1, (WF * (c0 + c1) + (1 - WF) * fe) % 1, dev


def unwrap_near(f, ref):
    return ref + ((np.asarray(f) - ref + 0.5) % 1 - 0.5)


if mode == "holdout":
    h = pd.read_parquet(sys.argv[3])
    sp = load_speed(sys.argv[4])
    tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
    tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m"])
    tel = tel[tel.clip_id.isin(h.index)]
    tp = {}
    for cid, g in tel.groupby("clip_id"):
        T = g.t_s.iloc[-1] + 0.02
        tp[cid] = (np.c_[np.interp(QS * T, g.t_s, g.x_m), np.interp(QS * T, g.t_s, g.y_m)], g[["x_m", "y_m"]].to_numpy())
    L = {t: resample(DATA, t)[1] for t in h.track.unique()}
    L.update({t: resample(DATA, t)[1] for t in tr.track.unique()})
    new = h[["track", "fraction_start", "fraction_end"] + COLS].copy()
    devs, n = [], 0
    for cid, r in h.iterrows():
        if cid not in sp or r.track in UNSEEN:
            continue
        fa = unwrap_near(r[[f"f{int(q * 100)}" for q in QS]].to_numpy(float), r.fraction_start)
        if FSFE:
            fs = r.fraction_start
            xy, nfs, nfe, dev = reshape_ends(r.track, fs, fs + (r.fraction_end - fs) % 1, fa, sp[cid])
        else:
            xy, dev = reshape(r.track, r.fraction_start, None, fa, sp[cid])
        devs.append(dev)
        if xy is not None:
            new.loc[cid, COLS] = xy.reshape(-1)
            if FSFE:
                new.loc[cid, ["fraction_start", "fraction_end"]] = [nfs, nfe]
            n += 1
    truth = tr.loc[h.index]
    s0, o0 = score(h[["track", "fraction_start", "fraction_end"] + COLS], truth, L, tp)
    s1, o1 = score(new, truth, L, tp)
    print(f"holdout W={W} MAXDEV={MAXDEV}: reshaped {n}/{len(h)}; dev median {np.median(devs):.3f}")
    print(f"  score {s0:.4f} -> {s1:.4f} ({s1 - s0:+.4f}); s_path {o0.s_path.mean():.4f} -> {o1.s_path.mean():.4f}")
    # lap bootstrap CI of the track-weighted gain
    fo = pd.read_csv(DATA.parent / "repo/splits/folds.csv").set_index("clip_id")
    dlt = pd.DataFrame(dict(d=(o1.score - o0.score).to_numpy(), track=o0.track.to_numpy(),
                            lap=fo.reindex(h.index).lap_id.astype(str).to_numpy()))
    grp = {k: g for k, g in dlt.groupby("lap")}
    laps = np.array(list(grp))
    rng = np.random.default_rng(0)
    bs = [pd.concat([grp[l] for l in rng.choice(laps, len(laps))]).groupby("track").d.mean().mean() for _ in range(300)]
    print(f"  track-weighted gain CI90 [{np.percentile(bs, 5):+.4f}, {np.percentile(bs, 95):+.4f}]")
    print("  per track gain:", o1.groupby("track").score.mean().sub(o0.groupby("track").score.mean()).round(4).to_dict())
    if os.environ.get("ROWS_OUT"):
        new.to_csv(os.environ["ROWS_OUT"], float_format="%.7f")
elif mode == "build":
    sub = pd.read_csv(sys.argv[3]).set_index("clip_id")
    sp = load_speed(sys.argv[4])
    out, rows = sys.argv[5], (sys.argv[6] if len(sys.argv) > 6 else "seen")
    devs, n = [], 0
    for cid, r in sub.iterrows():
        if cid not in sp or (rows == "seen" and r.track in UNSEEN):
            continue
        fs = r.fraction_start
        fe = fs + (r.fraction_end - fs) % 1
        fa = proj(r.track, r[COLS].to_numpy(float).reshape(6, 2), fs, fe)
        if FSFE:
            xy, nfs, nfe, dev = reshape_ends(r.track, fs, fe, fa, sp[cid])
        else:
            xy, dev = reshape(r.track, fs, fe, fa, sp[cid])
        devs.append(dev)
        if xy is not None:
            sub.loc[cid, COLS] = xy.reshape(-1)
            if FSFE:
                sub.loc[cid, ["fraction_start", "fraction_end"]] = [nfs, nfe]
            n += 1
    sub.reset_index().to_csv(out, index=False, float_format="%.6f")
    print(f"build W={W} MAXDEV={MAXDEV}: reshaped {n} rows of {len(sub)}; dev median {np.median(devs):.3f} "
          f"p90 {np.percentile(devs, 90):.3f}; wrote {out}")
elif mode == "oof":
    o = pd.read_csv(sys.argv[3]).set_index("clip_id")
    sp = load_speed(sys.argv[4])
    fo = pd.read_csv(sys.argv[5]).set_index("clip_id")
    tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
    o = o[o.fold >= 0]
    tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m"])
    tel = tel[tel.clip_id.isin(o.index)]
    tp = {}
    for cid, g in tel.groupby("clip_id"):
        T = tr.at[cid, "duration_s"]
        tp[cid] = (np.c_[np.interp(QS * T, g.t_s, g.x_m), np.interp(QS * T, g.t_s, g.y_m)], g[["x_m", "y_m"]].to_numpy())
    L = {t: resample(DATA, t)[1] for t in tr.track.unique()}
    base = o[["track", "fraction_start", "fraction_end"] + COLS].copy()
    new = base.copy()
    devs, n = [], 0
    for cid, r in base.iterrows():
        if cid not in sp or len(sp[cid]) < 10:
            continue
        fs = r.fraction_start
        fe = fs + (r.fraction_end - fs) % 1
        fa = proj(r.track, r[COLS].to_numpy(float).reshape(6, 2), fs, fe)
        if FSFE:
            xy, nfs, nfe, dev = reshape_ends(r.track, fs, fe, fa, sp[cid])
        else:
            xy, dev = reshape(r.track, fs, fe, fa, sp[cid])
        devs.append(dev)
        if xy is not None:
            new.loc[cid, COLS] = xy.reshape(-1)
            if FSFE:
                new.loc[cid, ["fraction_start", "fraction_end"]] = [nfs, nfe]
            n += 1
    truth = tr.loc[base.index]
    s0, o0 = score(base, truth, L, tp)
    s1, o1 = score(new, truth, L, tp)
    print(f"OOF W={W} MAXDEV={MAXDEV}: reshaped {n}/{len(base)}; dev median {np.median(devs):.3f}")
    print(f"  seen track-weighted {s0:.4f} -> {s1:.4f} ({s1 - s0:+.4f}); s_path {o0.s_path.mean():.4f} -> "
          f"{o1.s_path.mean():.4f}; est-LB {20 / 23 * (s1 - s0):+.4f}")
    dlt = pd.DataFrame(dict(d=(o1.score - o0.score).to_numpy(), track=o0.track.to_numpy(),
                            lap=fo.reindex(base.index).lap_id.astype(str).to_numpy()))
    grp = {k: g for k, g in dlt.groupby("lap")}
    laps = np.array(list(grp))
    rng = np.random.default_rng(0)
    bs = [pd.concat([grp[l] for l in rng.choice(laps, len(laps))]).groupby("track").d.mean().mean() for _ in range(300)]
    print(f"  track-weighted gain lap-bootstrap 95% CI [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]")
    print("  per fold gain:", o1.score.groupby(o.fold).mean().sub(o0.score.groupby(o.fold).mean()).round(4).to_dict())
    print("  per track gain:", o1.groupby("track").score.mean().sub(o0.groupby("track").score.mean()).round(4).to_dict())
    if os.environ.get("SAVE"):
        o1.to_csv(os.environ["SAVE"])
    if os.environ.get("ROWS_OUT"):
        new.assign(fold=o.fold).to_csv(os.environ["ROWS_OUT"], float_format="%.7f")
