"""Residual stacker for seen-circuit start/end: predict the signed start and end errors (metres) of a row set from
features available at test time, then subtract a shrunk prediction.

Why: A1's ends are pulled toward the median-speed behaviour of its HMM. On v2 OOF the signed end error correlates
-0.39 with the car's true speed / median speed at the end (start +0.22), and errors at the same predicted lap position
share a small bias across laps (corr 0.14-0.21). Both are learnable from the row itself, the map's median speed
profile and the audio speed *shape* (the audio scale is biased on test, so only optional, normalised per track).

Features: track, fs, fe, duration, predicted span, median-profile span for the same duration from fs and the ratio,
median speed / acceleration / curvature at fs and fe, audio speed shape at the ends (first / last 0.4 s over the clip
mean) against the median profile's shape, optional per-track-normalised audio distance ratio (AUD=1).
Model: HistGradientBoosting (absolute error: the metric is linear in |error|), targets clipped to +-25 m.
OOF: trained on the other folds (fold column of the rows). Holdout / test: trained on all OOF rows.
usage: python analysis/end_stack.py <data> <oof_rows.csv> <speed_folds.npz> <ho_rows.csv> <test_speed.npz>
           [<test_rows.csv> <out.csv>]
  rows = analysis/path_audio.py ROWS_OUT output (clip_id, track, fraction_start, fraction_end, x1..y6 [, fold])
env A (shrink list, default 0.5:0.75:1.0), AUD (0/1), FIT (audio-line residual features, default 1), NOISE_TR
    (OOF training audio noise "lap_sd:clip_sd"), ALIGN (frame_align output dir -> alignment features), ALIGN_KS, PATH_STACK (1: also the six path points), NOISE (holdout audio noise "lap_sd:clip_sd"), BEST_A (shrink used for the written test rows, default 0.75), OOF_OUT / HO_OUT (per-clip fold / holdout diagnostics csv)
"""
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from metric import score  # noqa: E402
from submission import track_csv  # noqa: E402
from speed_from_map import resample  # noqa: E402

DATA = Path(sys.argv[1])
OOF_ROWS, SP_OOF, HO_ROWS, SP_TEST = sys.argv[2:6]
TEST_ROWS, OUT = (sys.argv[6], sys.argv[7]) if len(sys.argv) > 7 else (None, None)
AS = [float(a) for a in os.environ.get("A", "0.5:0.75:1.0").split(":")]
AUD = os.environ.get("AUD", "0") == "1"
BEST_A = float(os.environ.get("BEST_A", "0.75"))
PATH_TARGET_DT = float(os.environ.get("PATH_TARGET_DT", "0"))
# DONOR (opt-in): ":"-separated donor_path.py tables (clip_id, n_don, fd0..5, fq0..5); adds per-point path features
# p_dd (donor-timing fraction minus the row's point, m), p_dq (donor IQR, m), p_dn (donor laps).
DON = pd.concat([pd.read_csv(f) for f in os.environ["DONOR"].split(":")]).drop_duplicates("clip_id", keep="last").set_index("clip_id") if os.environ.get("DONOR") else None
# SPAN_MODE (Codex review section 3): 0 = separate start / end residual models (v5m); 1 = end shift = start shift +
# a direct signed span-residual model (span error = end error - start error); 2 = mean of the two end shifts
SPAN_MODE = int(os.environ.get("SPAN_MODE", "0"))  # path-head training targets at q * (duration_s + dt)
FIT = os.environ.get("FIT", "1") == "1"  # audio-line residual features
PATH = os.environ.get("PATH_STACK", "0") == "1"  # also correct the six path points (along-track signed errors)
ALIGN = os.environ.get("ALIGN")  # src/frame_align.py output dir: alignment deltas become features
ALIGN_KS = [int(k) for k in os.environ.get("ALIGN_KS", "1:3:5:10:20").split(":")]
NOISE_TR = [float(x) for x in os.environ.get("NOISE_TR", "0:0").split(":")]  # train-time audio noise for the ad feature
# src/sift_ends.py outputs (dirs of shard_*.csv, ":"-separated; later dirs override earlier ones per (role, clip, end)):
# SIFT-matched end position as a delta (m) against the current end, plus its inlier / lap-count confidence
SIFT = os.environ.get("SIFT")
QS = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
COLS = [c for k in range(1, 7) for c in (f"x{k}", f"y{k}")]
BIN = 2.0

tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
fo = pd.read_csv(Path(__file__).resolve().parents[1] / "splits/folds.csv").set_index("clip_id")
NOISE = [float(x) for x in os.environ.get("NOISE", "0:0").split(":")]  # holdout audio noise (lap sd, clip sd)
tracks = sorted(tr.track.unique())
L = {t: resample(DATA, t)[1] for t in tracks}
tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "track_fraction", "speed_mps", "x_m", "y_m"])
tel["track"] = tel.clip_id.map(tr.track)

# ---------------- median speed profile, cumulative median time, curvature per track
PROF = {}
_ho = set(fo.index[fo.fold == -1])  # holdout laps stay out of the profile, so the holdout check is clean
for t, g in tel[~tel.clip_id.isin(_ho)].groupby("track"):
    nb = int(np.ceil(L[t] / BIN))
    b = np.minimum((g.track_fraction.to_numpy() % 1 * nb).astype(int), nb - 1)
    v = pd.Series(g.speed_mps.to_numpy()).groupby(b).median().reindex(range(nb))
    v = v.interpolate(limit_direction="both").to_numpy()
    v = np.maximum(v, 5.0)
    tc = np.r_[0.0, np.cumsum(BIN / v)]  # time to reach bin edge k
    m = pd.read_csv(track_csv(DATA, t))
    f, xy = m.fraction.to_numpy(), m[["x_m", "y_m"]].to_numpy()
    s = (np.arange(nb) + 0.5) / nb
    px, py = np.interp(s, f, xy[:, 0], period=1), np.interp(s, f, xy[:, 1], period=1)
    hd = np.unwrap(np.arctan2(np.gradient(np.r_[py, py[:10]])[:nb], np.gradient(np.r_[px, px[:10]])[:nb]))
    k = 5
    curv = (np.roll(hd, -k) - np.roll(hd, k)) / (2 * k * BIN)
    curv = (curv + np.pi / (k * BIN)) % (2 * np.pi / (k * BIN)) - np.pi / (k * BIN)
    PROF[t] = (nb, v, tc, curv)


def at(t, fr, arr):
    nb = PROF[t][0]
    return arr[np.minimum((np.mod(fr, 1) * nb).astype(int), nb - 1)]


def med_span(t, fs, T):
    """Distance (m) the median-speed car covers in T seconds from fs; and median time for a given distance."""
    nb, v, tc, _ = PROF[t]
    tc2 = np.r_[tc, tc[-1] + tc[1:]]  # two laps
    s0 = np.mod(fs, 1) * nb
    t0 = np.interp(s0, np.arange(len(tc2)), tc2)
    s1 = np.interp(t0 + T, tc2, np.arange(len(tc2)))
    return (s1 - s0) * BIN


def med_time(t, fs, span_m):
    nb, v, tc, _ = PROF[t]
    tc2 = np.r_[tc, tc[-1] + tc[1:]]
    s0 = np.mod(fs, 1) * nb
    return np.interp(s0 + span_m / BIN, np.arange(len(tc2)), tc2) - np.interp(s0, np.arange(len(tc2)), tc2)


MAPS = {}


def mp(t):
    if t not in MAPS:
        m = pd.read_csv(track_csv(DATA, t))
        f, xy = m.fraction.to_numpy(), m[["x_m", "y_m"]].to_numpy()
        fd = np.linspace(0, 1, 20001)
        MAPS[t] = (fd, np.c_[np.interp(fd, f, xy[:, 0], period=1), np.interp(fd, f, xy[:, 1], period=1)])
    return MAPS[t]


def proj(t, p, fs, fe):
    """Map xy points to unwrapped fractions near [fs, fe] (as in analysis/path_audio.py)."""
    fd, xyd = mp(t)
    w = fe - fs
    base = np.linspace(fs - 0.3 * w - 0.002, fe + 0.3 * w + 0.002, 3000)
    c = np.mod(base, 1)
    cx = np.c_[np.interp(c, fd, xyd[:, 0]), np.interp(c, fd, xyd[:, 1])]
    return np.array([base[np.argmin(((cx - q) ** 2).sum(1))] for q in p])


def prof(v):
    tt = np.arange(len(v) + 1) * 0.02
    D = np.r_[0.0, np.cumsum(v) * 0.02]
    return np.interp(QS * tt[-1], tt, D) / max(D[-1], 1e-6)


def load_speed(p, split=None):
    z = np.load(p)
    off = z["offsets"]
    sp = z["split"] if "split" in z.files else None
    return {c: z["speed"][off[i]:off[i + 1]].astype(np.float64) for i, c in enumerate(z["clip_ids"])
            if split is None or sp is None or sp[i] == split}


FA = {}


def feats(rows, sp, dur):
    out = []
    for cid, r in rows.iterrows():
        t = r.track
        fs, fe = r.fraction_start, r.fraction_end
        T = dur[cid]
        span = ((fe - fs) % 1) * L[t]
        ms = med_span(t, fs, T)
        mt = med_time(t, fs, span)
        nb, v, tc, curv = PROF[t]
        d = dict(clip_id=cid, trk=tracks.index(t), fs=fs, fe=fe, T=T, span=span, ms=ms, r_a1=span / max(ms, 1),
                 r_t=mt / T, v_s=at(t, fs, v), v_e=at(t, fe, v), k_s=at(t, fs, curv), k_e=at(t, fe, curv),
                 a_s=at(t, fs + 20 / L[t], v) - at(t, fs - 20 / L[t], v),
                 a_e=at(t, fe + 20 / L[t], v) - at(t, fe - 20 / L[t], v))
        vbar = ms / T
        a = sp.get(cid)
        if PATH:
            fe_u = fs + (fe - fs) % 1
            fa = proj(t, r[COLS].to_numpy(float).reshape(6, 2), fs, fe_u)
            res6 = np.full(6, np.nan)
            if a is not None and len(a) > 40:
                pr = prof(a)
                x, y = np.r_[0.0, pr, 1.0], np.r_[fs, fa, fe_u]
                c1, c0 = np.polyfit(x, y, 1)
                res6 = ((fa - (c0 + c1 * pr)) * L[t])
            FA[cid] = (fa, res6)
        if a is not None and len(a) > 40:
            am = a.mean()
            d.update(as_s=a[:20].mean() / am / (d["v_s"] / vbar), as_e=a[-20:].mean() / am / (d["v_e"] / vbar),
                     ad=a.sum() * 0.02 / max(span, 1))
            if FIT:  # residuals of the ends / path points against the audio-shape line through all eight anchors
                fe_u = fs + (fe - fs) % 1
                fa = proj(t, r[COLS].to_numpy(float).reshape(6, 2), fs, fe_u)
                pr = prof(a)
                x, y = np.r_[0.0, pr, 1.0], np.r_[fs, fa, fe_u]
                c1, c0 = np.polyfit(x, y, 1)
                res = (y - (c0 + c1 * x)) * L[t]
                d.update(fr_s=res[0], fr_e=res[-1], fr_sd=res[1:-1].std(), fr_25=res[1], fr_75=res[-2],
                         fr_c1=c1 * L[t] / max(span, 1))
        out.append(d)
    f = pd.DataFrame(out).set_index("clip_id")
    if "ad" in f:  # per-track normalisation removes the track-level audio scale bias
        f["ad"] = f.ad / f.groupby("trk").ad.transform("median")
    return f


ALS = []  # one table per alignment run (ALIGN may list several dirs separated by ":")
if ALIGN:
    for d in ALIGN.split(":"):
        a = pd.concat([pd.read_csv(f) for f in sorted(Path(d).glob("align_*.csv"))]).drop_duplicates(["clip_id", "role"])
        ALS.append(a.set_index(["role", "clip_id"]))


def add_align(f, rows, role):
    """Alignment deltas (m) against the current ends, with the alignment's confidence columns."""
    Lv = rows.track.map(L).to_numpy()
    for n, AL in enumerate(ALS):
        p = "al_" if n == 0 else f"al{n}_"
        a = AL.loc[role].reindex(rows.index) if role in AL.index.get_level_values(0) else pd.DataFrame(index=rows.index)
        for K in ALIGN_KS:
            for se, col in (("s", "fraction_start"), ("e", "fraction_end")):
                c = f"f{se}_k{K}"
                v = a[c].to_numpy() if c in a else np.full(len(rows), np.nan)
                f[f"{p}{se}{K}"] = ((v - rows[col].to_numpy() + 0.5) % 1 - 0.5) * Lv
        for c in ["aff1", "affmed", "n_laps"] + [f"pk_k{K}" for K in ALIGN_KS] + [f"pke_k{K}" for K in ALIGN_KS]:
            f[f"{p}{c}"] = a[c].to_numpy() if c in a else np.nan
        if PATH and "fq0_k1" in a:  # path-point windows (frame_align QPTS=1): delta vs the row's point i
            for i in range(6):
                fa = np.array([FA[c][0][i] if c in FA else np.nan for c in rows.index])
                for K in ALIGN_KS:
                    f[f"{p}q{i}_d{K}"] = ((a[f"fq{i}_k{K}"].to_numpy() - fa + 0.5) % 1 - 0.5) * Lv
                    f[f"{p}q{i}_p{K}"] = a[f"pq{i}_k{K}"].to_numpy()
    return f


SIF = None
if SIFT:
    SIF = pd.concat([pd.concat([pd.read_csv(f) for f in sorted(Path(d).glob("shard_*.csv"))]).assign(_o=n)
                     for n, d in enumerate(SIFT.split(":"))])
    SIF = SIF.sort_values("_o").drop_duplicates(["role", "clip_id", "end"], keep="last").set_index(["role", "end", "clip_id"])


def add_sift(f, rows, role):
    """SIFT end match vs the current ends: signed delta (m, seam-unwrapped), its spread across laps and inlier count."""
    if SIF is None:
        return f
    Lv = rows.track.map(L).to_numpy()
    for se, col, en in (("s", "fraction_start", "start"), ("e", "fraction_end", "end")):
        key = (role, en)
        a = SIF.loc[key].reindex(rows.index) if key in SIF.index.droplevel(2) else pd.DataFrame(index=rows.index)
        okk = a.get("ok", pd.Series(0, index=rows.index)).fillna(0).to_numpy() > 0
        g = lambda c: a[c].to_numpy(float) if c in a else np.full(len(rows), np.nan)
        f[f"sf_d{se}"] = np.where(okk, ((g("sift_frac") - rows[col].to_numpy() + 0.5) % 1 - 0.5) * Lv, np.nan)
        f[f"sf_m{se}"] = np.where(okk, ((g("sift_med") - rows[col].to_numpy() + 0.5) % 1 - 0.5) * Lv, np.nan)
        f[f"sf_n{se}"] = np.where(okk, g("n_inl"), np.nan)
        f[f"sf_l{se}"] = np.where(okk, g("nlap"), np.nan)
    return f


def errs(rows):
    t = tr.loc[rows.index]
    Lv = rows.track.map(L).to_numpy()
    es = Lv * ((rows.fraction_start - t.fraction_start + 0.5) % 1 - 0.5)
    ee = Lv * ((rows.fraction_end - t.fraction_end + 0.5) % 1 - 0.5)
    return es.to_numpy(), ee.to_numpy()


def true_paths(ids):
    g = tel[tel.clip_id.isin(ids)]
    tp = {}
    for cid, x in g.groupby("clip_id"):
        T = x.t_s.iloc[-1]  # = duration_s (telemetry runs 0..duration_s); the metric places the six points at q * duration_s
        tp[cid] = (np.c_[np.interp(QS * T, x.t_s, x.x_m), np.interp(QS * T, x.t_s, x.y_m)], x[["x_m", "y_m"]].to_numpy())
    return tp


HP = dict(max_iter=int(os.environ.get("ITER", 300)), learning_rate=float(os.environ.get("LR", 0.05)),
          max_leaf_nodes=int(os.environ.get("LEAF", 31)))


NBAG = int(os.environ.get("NBAG", "1"))  # opt-in: average NBAG fits with feature subsampling MAXF (seeds 0..NBAG-1)
MAXF = float(os.environ.get("MAXF", "1.0"))


class Bag:
    def __init__(self):
        self.ms = [HistGradientBoostingRegressor(loss="absolute_error", **HP, min_samples_leaf=40, l2_regularization=1.0,
                                                 categorical_features=[0], max_features=MAXF, random_state=k)
                   for k in range(NBAG)]

    def fit(self, X, y, **kw):
        for m in self.ms:
            m.fit(X, y, **kw)
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.ms], 0)


def model():
    if NBAG > 1 or MAXF < 1:
        return Bag()
    return HistGradientBoostingRegressor(loss="absolute_error", **HP,
                                         min_samples_leaf=40, l2_regularization=1.0, categorical_features=[0],
                                         random_state=0)


def shift(f, d):
    """f - d, kept on the same side of the lap seam (the metric compares raw fractions, so a wrap costs ~L)."""
    g = f - d
    return np.where((g >= 0) & (g < 1), g, f)


def apply(rows, ps, pe, a):
    new = rows.copy()
    Lv = rows.track.map(L).to_numpy()
    new["fraction_start"] = shift(rows.fraction_start.to_numpy(), a * ps / Lv)
    new["fraction_end"] = shift(rows.fraction_end.to_numpy(), a * pe / Lv)
    return new


def pfeats(F, rows):
    """Long format: one row per (clip, path point) with the clip features + point features."""
    out = []
    qc = [c for c in F.columns if re.match(r"^al\d*_q\d_", c)]
    for i in range(6):
        g = F.drop(columns=qc)
        for c in qc:  # this point's alignment columns under a point-independent name
            m = re.match(r"^(al\d*_)q(\d)_(\w+)$", c)
            if int(m.group(2)) == i:
                g[f"{m.group(1)}qp_{m.group(3)}"] = F[c].to_numpy()
        fa = np.array([FA[c][0][i] for c in rows.index])
        Lv = rows.track.map(L).to_numpy()
        g["qi"] = i
        g["p_f"] = np.mod(fa, 1)
        g["p_res"] = [FA[c][1][i] for c in rows.index]
        g["p_ds"] = (fa - rows.fraction_start.to_numpy()) * Lv
        g["p_v"] = [at(t, f, PROF[t][1]) for t, f in zip(rows.track, fa)]
        g["p_k"] = [at(t, f, PROF[t][3]) for t, f in zip(rows.track, fa)]
        if DON is not None:
            dn = DON.reindex(rows.index)
            g["p_dd"] = (dn[f"fd{i}"].to_numpy() - fa) * Lv
            g["p_dq"] = dn[f"fq{i}"].to_numpy() * Lv
            g["p_dn"] = dn.n_don.to_numpy()
        out.append(g)
    return pd.concat(out)


def true_fa(rows):
    g = tel[tel.clip_id.isin(rows.index)]
    out = {}
    for cid, x in g.groupby("clip_id"):
        T = x.t_s.iloc[-1] + PATH_TARGET_DT  # last t_s = duration_s; PATH_TARGET_DT=0.02 reproduces v5m's old 20 ms-late targets
        u = np.unwrap(x.track_fraction.to_numpy() * 2 * np.pi) / (2 * np.pi)
        out[cid] = np.interp(QS * T, x.t_s, u)
    return out


def path_err(rows):
    tf = true_fa(rows)
    e = np.full((6, len(rows)), np.nan)
    for j, c in enumerate(rows.index):
        if c in tf:
            e[:, j] = ((FA[c][0] - tf[c] + 0.5) % 1 - 0.5) * L[rows.track.iloc[j]]
    return e.reshape(-1)  # point-major, same order as pfeats


def apply_path(rows, pp, a):
    """pp: predicted along-track errors (m), point-major (6 * n)."""
    new = rows.copy()
    pp = pp.reshape(6, -1)
    xy = []
    for j, (c, t) in enumerate(zip(rows.index, rows.track)):
        fa = FA[c][0] - a * pp[:, j] / L[t]
        fd, xyd = mp(t)
        f = np.mod(fa, 1)
        xy.append(np.c_[np.interp(f, fd, xyd[:, 0]), np.interp(f, fd, xyd[:, 1])].reshape(-1))
    new[COLS] = np.array(xy)
    return new


def desc(o):
    return (f"e_start med {o.e_start.median():.2f} clip-mean {o.e_start.clip(0, 100).mean():.2f} | "
            f"e_span med {o.e_span.median():.2f} clip-mean {o.e_span.clip(0, 60).mean():.2f}")


def report(name, rows, ps, pe, tp, truth, pp=None, out_env="OOF_OUT"):
    s0, o0 = score(rows[["track", "fraction_start", "fraction_end"] + COLS], truth.loc[rows.index], L, tp)
    print(f"{name}: base {s0:.4f}  {desc(o0)}", flush=True)
    lap = fo.reindex(rows.index).lap_id.astype(str).to_numpy()
    variants = [(f"a={a}", apply(rows, ps, pe, a)) for a in AS]
    if pp is not None:
        variants += [(f"path a={a}", apply_path(rows, pp, a)) for a in AS]
        variants += [(f"ends+path a={a}", apply_path(apply(rows, ps, pe, a), pp, a)) for a in AS]
    for a, new in variants:
        s1, o1 = score(new[["track", "fraction_start", "fraction_end"] + COLS], truth.loc[rows.index], L, tp)
        d = pd.DataFrame(dict(d=(o1.score - o0.score).to_numpy(), track=o0.track.to_numpy(), lap=lap))
        grp = {k: g for k, g in d.groupby("lap")}
        laps = np.array(list(grp))
        rng = np.random.default_rng(0)
        bs = [pd.concat([grp[x] for x in rng.choice(laps, len(laps))]).groupby("track").d.mean().mean() for _ in range(200)]
        print(f"  {a}: {s1:.4f} ({s1 - s0:+.4f}, lap-bootstrap 95% [{np.percentile(bs, 2.5):+.4f}, "
              f"{np.percentile(bs, 97.5):+.4f}])  {desc(o1)} | s_path {o1.s_path.mean():.4f}", flush=True)
        if "fold" in rows:
            print("     per fold:", o1.score.groupby(rows.fold.to_numpy()).mean().sub(
                o0.score.groupby(rows.fold.to_numpy()).mean()).round(4).to_dict(), flush=True)
        # opt-in diagnostics (OOF only, so the holdout stays frozen): per-clip rows and metric terms of the variant
        # used for the written rows, before (base) and after the stacker
        # (HO_OUT: the same per-clip table for the holdout rows, opt-in; the holdout is never used for fitting)
        if os.environ.get(out_env) and (out_env == "HO_OUT" or "fold" in rows) and a == f"ends+path a={BEST_A}":
            o0.add_prefix("base_").join(o1).join(new[["fraction_start", "fraction_end"] + COLS]) \
                .to_csv(os.environ[out_env])
            print(f"     wrote per-clip {name} diagnostics to {os.environ[out_env]}", flush=True)


oof = pd.read_csv(OOF_ROWS).set_index("clip_id")
oof = oof[oof.track.isin(tracks)]
ho = pd.read_csv(HO_ROWS).set_index("clip_id")
ho = ho[ho.track.isin(tracks)]
dur = tr.duration_s.to_dict()
spo = load_speed(SP_OOF)
if NOISE_TR[0] > 0 or NOISE_TR[1] > 0:
    rng = np.random.default_rng(2)
    lpo = fo.lap_id.astype(str).to_dict()
    elo = {x: rng.normal(0, NOISE_TR[0]) for x in set(lpo.values())}
    spo = {c: v * (1 + elo.get(lpo.get(c), 0)) * (1 + rng.normal(0, NOISE_TR[1])) for c, v in spo.items()}
    print(f"OOF (training) audio noise lap {NOISE_TR[0]} clip {NOISE_TR[1]}", flush=True)
F = add_sift(add_align(feats(oof, spo, dur), oof, "oof"), oof, "oof")
if not AUD:
    F = F.drop(columns=[c for c in ["ad"] if c in F])
es, ee = errs(oof)
ok = (np.abs(es) < 60) & (np.abs(ee) < 60) & (oof.track.to_numpy() == tr.loc[oof.index].track.to_numpy())
ys, ye = np.clip(es, -25, 25), np.clip(ee, -25, 25)
print(f"OOF rows {len(oof)}, features {list(F.columns)}", flush=True)

ps, pe = np.zeros(len(oof)), np.zeros(len(oof))
fold = oof.fold.to_numpy()
for k in np.unique(fold):
    trn, tst = (fold != k) & ok, fold == k
    ps[tst] = model().fit(F[trn], ys[trn]).predict(F[tst])
    pe[tst] = model().fit(F[trn], ye[trn]).predict(F[tst])
yd = np.clip(ee - es, -25, 25)  # signed span error (m)


def span_end(ps_, pe_, pd_):
    return pe_ if SPAN_MODE == 0 else ps_ + pd_ if SPAN_MODE == 1 else 0.5 * (pe_ + ps_ + pd_)


if SPAN_MODE:
    pdd = np.zeros(len(oof))
    for k in np.unique(fold):
        trn, tst = (fold != k) & ok, fold == k
        pdd[tst] = model().fit(F[trn], yd[trn]).predict(F[tst])
    print(f"SPAN_MODE {SPAN_MODE}: OOF span pred corr {np.corrcoef(pdd[ok], (ee - es)[ok])[0, 1]:.3f}; implied by "
          f"separate models {np.corrcoef((pe - ps)[ok], (ee - es)[ok])[0, 1]:.3f}", flush=True)
    pe = span_end(ps, pe, pdd)
    md_ = model().fit(F[ok], yd[ok])
print(f"OOF pred corr: start {np.corrcoef(ps[ok], es[ok])[0, 1]:.3f}  end {np.corrcoef(pe[ok], ee[ok])[0, 1]:.3f}", flush=True)
pp = mp_ = None
if PATH:
    PF = pfeats(F, oof)
    ep = path_err(oof)
    okp = np.tile(ok, 6) & np.isfinite(ep) & (np.abs(ep) < 60)
    yp = np.clip(np.nan_to_num(ep), -25, 25)
    pp = np.zeros(len(PF))
    fold6 = np.tile(fold, 6)
    for k in np.unique(fold):
        trn, tst = (fold6 != k) & okp, fold6 == k
        pp[tst] = model().fit(PF[trn], yp[trn]).predict(PF[tst])
    print(f"OOF path pred corr {np.corrcoef(pp[okp], ep[okp])[0, 1]:.3f}; |err| med {np.median(np.abs(ep[okp])):.2f} m", flush=True)
    mp_ = model().fit(PF[okp], yp[okp])
report("OOF (fold CV)", oof, ps, pe, true_paths(oof.index), tr, pp)

ms_, me_ = model().fit(F[ok], ys[ok]), model().fit(F[ok], ye[ok])
sph = load_speed(SP_TEST, 0)
if NOISE[0] > 0 or NOISE[1] > 0:  # test-like audio: speeds x (1 + e_lap)(1 + e_clip)
    rng = np.random.default_rng(1)
    lp = fo.lap_id.astype(str).to_dict()
    el = {x: rng.normal(0, NOISE[0]) for x in set(lp.values())}
    sph = {c: v * (1 + el.get(lp.get(c), 0)) * (1 + rng.normal(0, NOISE[1])) for c, v in sph.items()}
    print(f"holdout audio noise lap {NOISE[0]} clip {NOISE[1]}", flush=True)
Fh = add_sift(add_align(feats(ho, sph, dur), ho, "ho"), ho, "ho")[F.columns]
psh, peh = ms_.predict(Fh), me_.predict(Fh)
if SPAN_MODE:
    peh = span_end(psh, peh, md_.predict(Fh))
report("holdout", ho, psh, peh, true_paths(ho.index), tr,
       mp_.predict(pfeats(Fh, ho)) if PATH else None, out_env="HO_OUT")

if TEST_ROWS:
    sub = pd.read_csv(TEST_ROWS).set_index("clip_id")
    seen = sub.track.isin(tracks)
    te = sub[seen]
    spt = load_speed(SP_TEST, 1)
    dte = {c: (len(v) - 1) * 0.02 for c, v in spt.items()}  # no test.csv: duration from the 50 Hz audio speed length (train: len - 1 = 50 x duration)
    te = te[te.index.isin(list(dte))]
    Ft = add_sift(add_align(feats(te, spt, dte), te, "test"), te, "test")[F.columns]
    pst, pet = ms_.predict(Ft), me_.predict(Ft)
    if SPAN_MODE:
        pet = span_end(pst, pet, md_.predict(Ft))
    new = apply(te, pst, pet, BEST_A)
    if PATH:
        new = apply_path(new, mp_.predict(pfeats(Ft, te)), BEST_A)
    sub.loc[new.index, ["fraction_start", "fraction_end"] + COLS] = new[["fraction_start", "fraction_end"] + COLS]
    sub.reset_index().to_csv(OUT, index=False, float_format="%.6f")
    d = np.abs(((new.fraction_start - te.fraction_start + 0.5) % 1 - 0.5) * te.track.map(L))
    print(f"test: moved {len(te)} seen rows, start shift median {d.median():.2f} m p90 {d.quantile(0.9):.2f} m; wrote {OUT}")
