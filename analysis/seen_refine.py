"""Seen circuits: refine start and span with yaw-rate vs map curvature, A1 as the prior.

For each seen row (track known), the drive along the track is modelled as
    pos(t) = fs*L + dl + b * span_A1 * prof(t),   prof = audio distance shape D(t)/D(T)
with speed v(t) = b * span_A1 * prof'(t). Flow-predicted yaw rate y ~ N(kappa(pos) * v, SIG^2).
Priors: dl ~ N(0, R_SD m), b ~ N(1, R_SB). Grid search over dl (+-R_DMAX, 1 m) and b (0.90..1.10, 0.005).
Path points come from pos at QS (audio-shaped, as path_audio.py with W=1).

Yaw model: HistGB on flow grid features (same as src/drive_match.py), trained on all flow clips with telemetry
except the frozen holdout (fold -1), so the holdout check is clean.

usage:
  python analysis/seen_refine.py <data> <bundle> <flow_dir> <speed npz> <out_dir> holdout <holdout.parquet>
  python analysis/seen_refine.py <data> <bundle> <flow_dir> <speed npz> <out_dir> build <sub.csv> <out.csv>
env R_SD (8), R_SB (0.03), R_DMAX (30), SIG (0.18), GAIN_MIN (0: minimum per-sample LL gain to accept)
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from metric import score  # noqa: E402
from speed_from_map import curvature, resample  # noqa: E402
from submission import track_csv  # noqa: E402

DATA, BD, FD, SPF, OUT = map(Path, sys.argv[1:6])
MODE = sys.argv[6]
OUT.mkdir(parents=True, exist_ok=True)
QS = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
COLS = [c for k in range(1, 7) for c in (f"x{k}", f"y{k}")]
UNSEEN = {"2025_dutch", "2025_miami", "2025_são_paulo"}
R_SD, R_SB = float(os.environ.get("R_SD", 8)), float(os.environ.get("R_SB", 0.03))
R_DMAX, SIG = float(os.environ.get("R_DMAX", 30)), float(os.environ.get("SIG", 0.18))
GAIN_MIN = float(os.environ.get("GAIN_MIN", 0))
DL = np.arange(-R_DMAX, R_DMAX + 1e-9, 1.0)
BB = np.round(np.arange(0.90, 1.1001, 0.005), 4)

tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
fo = pd.read_csv(DATA.parent / "repo/splits/folds.csv").set_index("clip_id")


def lnpz(p):
    z = np.load(p)
    return {k: z[k] for k in z.files}


# ---------------- yaw model (cached)
yc = OUT / "yaw_model_preds.npz"
seen = [lnpz(p) for p in sorted(FD.glob("shard_*.npz"))]
fs_ids = np.concatenate([s["clip_ids"] for s in seen])
fs_off = np.concatenate([[0], np.cumsum(np.concatenate([np.diff(s["offsets"]) for s in seen]))])
fs_t = np.concatenate([s["t"] for s in seen])
if yc.exists():
    yhat = np.load(yc)["yaw"]
else:
    srcs = [lnpz(BD / "flow_train_shard_0.npz"), lnpz(BD / "flow_geo_shard_0.npz")]
    tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "heading_deg"])
    H = {c: (g.t_s.to_numpy(), np.unwrap(np.deg2rad(g.heading_deg.to_numpy()))) for c, g in tel.groupby("clip_id")}
    Fs, ys = [], []
    for s in srcs:
        for i, c in enumerate(s["clip_ids"]):
            if s["split"][i] != 0 or c not in H or fo.fold.get(c, -1) == -1:
                continue
            a, b = s["offsets"][i], s["offsets"][i + 1]
            tt, hh = H[c]
            ti = s["t"][a:b]
            ys.append((np.interp(ti + 0.1, tt, hh) - np.interp(ti - 0.1, tt, hh)) / 0.2)
            Fs.append(s["F"][a:b].astype(np.float32))
    F, y = np.concatenate(Fs), np.concatenate(ys)
    print(f"yaw train: {len(F)} samples", flush=True)
    m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.08, max_leaf_nodes=63, l2_regularization=1.0).fit(F, y)
    yhat = m.predict(np.concatenate([s["F"] for s in seen]).astype(np.float32)).astype(np.float32)
    np.savez(yc, yaw=yhat)
YAW = {c: (fs_t[fs_off[i]:fs_off[i + 1]].astype(np.float64), yhat[fs_off[i]:fs_off[i + 1]].astype(np.float64))
       for i, c in enumerate(fs_ids)}
print(f"yaw for {len(YAW)} clips", flush=True)

z = np.load(SPF)
SPD = {c: z["speed"][z["offsets"][i]:z["offsets"][i + 1]].astype(np.float64) for i, c in enumerate(z["clip_ids"])}

KM, L, MP = {}, {}, {}


def trk(t):
    if t not in KM:
        xy, Lt = resample(DATA, t)
        KM[t], L[t] = curvature(xy)[0], Lt
        m = pd.read_csv(track_csv(DATA, t))
        f, p = m.fraction.to_numpy(), m[["x_m", "y_m"]].to_numpy()
        if f[-1] < 1:
            f, p = np.r_[f, 1.0], np.r_[p, p[:1]]
        MP[t] = (f, p)
    return KM[t], L[t]


def m2xy(t, fr):
    f, p = MP[t]
    fr = np.mod(fr, 1)
    return np.c_[np.interp(fr, f, p[:, 0]), np.interp(fr, f, p[:, 1])]


def refine(c, t, fs, fe):
    k, Lc = trk(t)
    span = ((fe - fs) % 1) * Lc
    v = SPD[c]
    tt = np.arange(len(v) + 1) * 0.02
    D = np.r_[0.0, np.cumsum(v) * 0.02]
    T = tt[-1]
    prof = D / max(D[-1], 1e-6)
    ty, y = YAW[c]
    m = ty < T
    ty, y = ty[m], y[m]
    pr_t = np.interp(ty, tt, prof)
    vr = np.interp(ty, (np.arange(len(v)) + 0.5) * 0.02, v) / max(D[-1], 1e-6)   # prof'(t)
    xb = np.arange(len(k) + 1) * (Lc / len(k))
    kk = np.r_[k, k[0]]
    pos = fs * Lc + DL[:, None, None] + BB[None, :, None] * span * pr_t[None, None, :]
    kp = np.interp(pos % Lc, xb, kk)
    vel = BB[None, :, None] * span * vr[None, None, :]
    ll = -0.5 * ((y - kp * vel) ** 2).sum(-1) / SIG ** 2
    i0, j0 = int(np.argmin(np.abs(DL))), int(np.argmin(np.abs(BB - 1)))
    lp = ll - 0.5 * (DL[:, None] / R_SD) ** 2 - 0.5 * ((BB[None, :] - 1) / R_SB) ** 2
    i, j = np.unravel_index(lp.argmax(), lp.shape)
    gain = (ll[i, j] - ll[i0, j0]) / max(len(y), 1)
    dl, b = float(DL[i]), float(BB[j])
    s0 = fs * Lc + dl
    sp = b * span
    f6 = (s0 + sp * np.interp(QS * T, tt, prof)) / Lc
    return dict(fs=(s0 / Lc) % 1, fe=((s0 + sp) / Lc) % 1, xy=m2xy(t, f6), dl=dl, b=b, gain=gain, n=len(y))


def run(df, fs_col, fe_col):
    new = df[["track", "fraction_start", "fraction_end"] + COLS].copy()
    info = []
    for c, r in df.iterrows():
        if r.track in UNSEEN or c not in YAW or c not in SPD or len(YAW[c][0]) < 5:
            continue
        o = refine(c, r.track, r[fs_col], r[fe_col])
        info.append(dict(clip_id=c, track=r.track, dl=o["dl"], b=o["b"], gain=o["gain"], n=o["n"]))
        if o["gain"] >= GAIN_MIN:
            new.loc[c, ["fraction_start", "fraction_end"]] = [o["fs"], o["fe"]]
            new.loc[c, COLS] = o["xy"].reshape(-1)
    return new, pd.DataFrame(info).set_index("clip_id")


if MODE == "holdout":
    h = pd.read_parquet(sys.argv[7])
    tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m"])
    tel = tel[tel.clip_id.isin(h.index)]
    tp = {}
    for c, g in tel.groupby("clip_id"):
        T = g.t_s.iloc[-1] + 0.02
        tp[c] = (np.c_[np.interp(QS * T, g.t_s, g.x_m), np.interp(QS * T, g.t_s, g.y_m)], g[["x_m", "y_m"]].to_numpy())
    for t in set(h.track) | set(tr.track):
        trk(t)
    truth = tr.loc[h.index]
    # baseline = A1 start/end with audio-shaped path (W=1), so the gain is start/span only
    base = h[["track", "fraction_start", "fraction_end"] + COLS].copy()
    for c, r in base.iterrows():
        if r.track in UNSEEN or c not in SPD:
            continue
        v = SPD[c]; tt = np.arange(len(v) + 1) * 0.02; D = np.r_[0.0, np.cumsum(v) * 0.02]
        k_, Lc = trk(r.track)
        span = (r.fraction_end - r.fraction_start) % 1
        base.loc[c, COLS] = m2xy(r.track, r.fraction_start + span * np.interp(QS * tt[-1], tt, D) / D[-1]).reshape(-1)
    new, info = run(h, "fraction_start", "fraction_end")
    s0, o0 = score(base, truth, L, tp)
    s1, o1 = score(new, truth, L, tp)
    ok = o0.ok.astype(bool)
    print(f"holdout R_SD={R_SD} R_SB={R_SB} SIG={SIG} GAIN_MIN={GAIN_MIN}: refined {len(info)}/{len(h)}")
    print(f"  base (A1 ends + audio path) {s0:.4f} -> {s1:.4f} ({s1 - s0:+.4f})")
    for p in ("s_start", "s_span", "s_path"):
        print(f"  {p} {o0[p].mean():.4f} -> {o1[p].mean():.4f}")
    print(f"  e_start med {o0.e_start[ok].median():.2f} -> {o1.e_start[ok].median():.2f}; "
          f"e_span med {o0.e_span[ok].median():.2f} -> {o1.e_span[ok].median():.2f}")
    dlt = pd.DataFrame(dict(d=(o1.score - o0.score).to_numpy(), track=o0.track.to_numpy(),
                            lap=fo.reindex(h.index).lap_id.astype(str).to_numpy()))
    grp = {k: g for k, g in dlt.groupby("lap")}
    laps = np.array(list(grp))
    rng = np.random.default_rng(0)
    bs = [pd.concat([grp[l] for l in rng.choice(laps, len(laps))]).groupby("track").d.mean().mean() for _ in range(300)]
    print(f"  gain CI90 [{np.percentile(bs, 5):+.4f}, {np.percentile(bs, 95):+.4f}]")
    print("  per track:", o1.groupby("track").score.mean().sub(o0.groupby("track").score.mean()).round(4).to_dict())
    info.join(o1[["e_start", "e_span"]]).to_csv(OUT / f"holdout_info_sd{R_SD}_sb{R_SB}.csv")
elif MODE == "build":
    sub = pd.read_csv(sys.argv[7]).set_index("clip_id")
    new, info = run(sub, "fraction_start", "fraction_end")
    new.reset_index().to_csv(sys.argv[8], index=False, float_format="%.6f")
    info.to_csv(OUT / "test_info.csv")
    print(f"build: refined {len(info)} rows; dl med |{info.dl.abs().median():.1f}| m, b med {info.b.median():.3f}; "
          f"wrote {sys.argv[8]}")
