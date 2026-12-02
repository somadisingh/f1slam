"""Path shape from other laps' telemetry (Codex review idea 1, docs/codex_review.md). CPU only, read-only.

Our six path points are map-line lookups at predicted fractions. The metric (src/metric.py) fits a similarity
transform, so only the six points' shape counts; at TRUE fractions the map line still loses 0.014 s_path
(trackB_log section 17: the car's line differs from the map line). Idea: at the six fractions, take the xy of other
train laps that cover them (each lap in its own frame), similarity-fit each lap's six points onto the map's six
points, and use the per-point median as the shape (shrunk toward the map by w).

Donors: train clips on the same track from OTHER folds (never the query's lap or fold, never holdout laps), one clip
per lap, covering all six fractions. Fewer than MIN_DON donors -> map shape.

Stage 1 (true fractions): all non-holdout train clips, six fractions from their own telemetry at q * duration_s.
Stage 2 (predicted fractions): the v5m OOF rows (end_stack OOF_OUT file); each final point lies on the map line, so its
fraction is recovered by nearest map point within the clip's predicted window; the shape is rebuilt there.
Codex pass rule: >= +0.004 s_path at true fractions, then >= +0.003 at predicted fractions with a positive
lap-bootstrap lower bound.

usage: python -I analysis/path_shape_tel.py <data> <oof_diag.csv> [out.csv]
env: MIN_DON (3), WS ("0.25:0.5:0.75:1.0"), THREADS (24)
"""
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from metric import path_error, similarity_fit  # noqa: E402
from submission import track_csv  # noqa: E402

DATA, DIAG = Path(sys.argv[1]), sys.argv[2]
OUTF = sys.argv[3] if len(sys.argv) > 3 else None
QS = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
MIN_DON = int(os.environ.get("MIN_DON", 3))
WS = [float(w) for w in os.environ.get("WS", "0.25:0.5:0.75:1.0").split(":")]
COLS = [c for k in range(1, 7) for c in (f"x{k}", f"y{k}")]

tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
fo = pd.read_csv(Path(__file__).resolve().parents[1] / "splits/folds.csv").set_index("clip_id")
tr["fold"] = fo.fold.reindex(tr.index)
tr["lap"] = tr.track + ":" + fo.lap_id.reindex(tr.index).astype(str)
diag = pd.read_csv(DIAG).set_index("clip_id")


def mapline(t):
    m = pd.read_csv(track_csv(DATA, t))
    f, xy = m.fraction.to_numpy(), m[["x_m", "y_m"]].to_numpy()
    fd = np.linspace(0, 1, 20001)
    return fd, np.c_[np.interp(fd, f, xy[:, 0], period=1), np.interp(fd, f, xy[:, 1], period=1)]


def map6(fd, xyd, f6):
    f = np.mod(f6, 1)
    return np.c_[np.interp(f, fd, xyd[:, 0]), np.interp(f, fd, xyd[:, 1])]


def s_path(pred6, true6):
    ln = np.linalg.norm(np.diff(true6, axis=0), axis=1).sum()
    return float(np.clip(1 - path_error(pred6, true6, ln) / 0.20, 0, 1))


TEL = {}  # per track, filled once in the parent before the fork (shared copy-on-write)


def work(t):
    tel = TEL[t]
    fd, xyd = mapline(t)
    clips = {}
    for c, x in tel.groupby("clip_id"):
        u = np.unwrap(x.track_fraction.to_numpy() * 2 * np.pi) / (2 * np.pi)
        if np.any(np.diff(u) <= 0):  # stationary samples: keep strictly increasing fractions for interpolation
            keep = np.r_[True, np.diff(u) > 0]
            u, xx = u[keep], x[["x_m", "y_m"]].to_numpy()[keep]
        else:
            xx = x[["x_m", "y_m"]].to_numpy()
        T = x.t_s.iloc[-1]
        clips[c] = dict(u=u, xy=xx, f6=np.interp(QS * T, x.t_s, np.unwrap(x.track_fraction.to_numpy() * 2 * np.pi) / (2 * np.pi)),
                        t6=np.c_[np.interp(QS * T, x.t_s, x.x_m), np.interp(QS * T, x.t_s, x.y_m)])
    meta = tr.loc[list(clips)]
    lo = pd.Series({c: v["u"][0] for c, v in clips.items()})
    hi = pd.Series({c: v["u"][-1] for c, v in clips.items()})

    def shape(f6, qfold, qlap):
        """donor-median shape at fractions f6 (map frame) and the donor count."""
        m6 = map6(fd, xyd, f6)
        ok = (meta.fold != qfold) & (meta.fold != -1) & (meta.lap != qlap) & (lo <= f6.min()) & (hi >= f6.max())
        don = meta[ok].groupby("lap").head(1).index  # one clip per lap
        if len(don) < MIN_DON:
            return m6, m6, len(don)
        fits = []
        for d in don:
            v = clips[d]
            p = np.c_[np.interp(f6, v["u"], v["xy"][:, 0]), np.interp(f6, v["u"], v["xy"][:, 1])]
            fits.append(similarity_fit(p, m6))
        return m6, np.median(np.array(fits), 0), len(don)

    rows = []
    for c, v in clips.items():
        if meta.at[c, "fold"] == -1:
            continue
        qf, ql = meta.at[c, "fold"], meta.at[c, "lap"]
        r = dict(clip_id=c, track=t, fold=qf, lap=ql)
        m6, med, n = shape(v["f6"], qf, ql)
        r["n_don"] = n
        r["true_map"] = s_path(m6, v["t6"])
        for w in WS:
            r[f"true_w{w}"] = s_path(m6 + w * (med - m6), v["t6"])
        if c in diag.index:  # stage 2: predicted fractions of the v5m OOF row
            dr = diag.loc[c]
            p6 = dr[COLS].to_numpy(float).reshape(6, 2)
            fs, fe = dr.fraction_start, dr.fraction_end
            span = (fe - fs) % 1
            win = np.mod(fs - 0.02 + np.linspace(0, span + 0.04, 4001), 1)
            wxy = map6(fd, xyd, win)
            pf = np.array([win[np.argmin(((wxy - pt) ** 2).sum(1))] for pt in p6])
            pf = fs - 0.02 + np.mod(pf - (fs - 0.02), 1)  # unwrap to the window
            pm6, pmed, pn = shape(pf, qf, ql)
            r["pred_n_don"] = pn
            r["pred_v5m"] = s_path(p6, v["t6"])
            r["pred_map"] = s_path(pm6, v["t6"])
            r["proj_err_m"] = float(np.sqrt(((pm6 - p6) ** 2).sum(1)).max())
            for w in WS:
                r[f"pred_w{w}"] = s_path(pm6 + w * (pmed - pm6), v["t6"])
        rows.append(r)
    print(f"  {t}: {len(rows)} clips", flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    tracks = sorted(tr.track.unique())
    _tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m", "track_fraction"])
    _tel["track"] = tr.track.reindex(_tel.clip_id).to_numpy()
    TEL.update({t: g.drop(columns="track") for t, g in _tel.groupby("track")})
    del _tel
    with Pool(int(os.environ.get("THREADS", 24))) as pool:
        d = pd.concat(pool.map(work, tracks))
    if OUTF:
        d.to_csv(OUTF, index=False)
    rng = np.random.default_rng(0)

    def tw(s, dd):
        return s.groupby(dd.track).mean().mean()

    def report(stage, base, cands, dd):
        dd = dd.dropna(subset=[base])
        grp = {k: g for k, g in dd.groupby("lap")}
        laps = np.array(list(grp))
        print(f"\n== {stage}: {len(dd)} clips, track-weighted s_path; base = {base} {tw(dd[base], dd):.4f} ==")
        for c in cands:
            delta = tw(dd[c], dd) - tw(dd[base], dd)
            bs = []
            for _ in range(200):
                b = pd.concat([grp[x] for x in rng.choice(laps, len(laps))])
                bs.append(tw(b[c], b) - tw(b[base], b))
            print(f"  {c:14s} {tw(dd[c], dd):.4f}  delta {delta:+.4f}  lap-bootstrap 95% [{np.percentile(bs, 2.5):+.4f}, "
                  f"{np.percentile(bs, 97.5):+.4f}]")

    print(f"donors per clip (true fractions): median {d.n_don.median():.0f}, share < {MIN_DON}: {(d.n_don < MIN_DON).mean():.1%}")
    report("stage 1, TRUE fractions", "true_map", [f"true_w{w}" for w in WS], d)
    best = max(WS, key=lambda w: tw(d[f"true_w{w}"], d))
    print("\n  per track at w =", best)
    pt = d.groupby("track").agg(n=("true_map", "size"), map=("true_map", "mean"), tel=(f"true_w{best}", "mean"),
                                don=("n_don", "median"))
    pt["delta"] = pt.tel - pt["map"]
    print(pt.round(4).to_string())
    if "pred_v5m" in d:
        p = d.dropna(subset=["pred_v5m"])
        print(f"\nstage 2 check: max |v5m point - map point at recovered fraction| median {p.proj_err_m.median():.3f} m, "
              f"p99 {p.proj_err_m.quantile(.99):.3f} m (should be ~0)")
        report("stage 2, PREDICTED fractions (v5m OOF rows)", "pred_v5m", ["pred_map"] + [f"pred_w{w}" for w in WS], p)
