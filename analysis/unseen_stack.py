"""Residual stacker for unseen-circuit rows (src/drive_refine.py output), trained on the simulated unseen triples.

The seen-circuit stacker (analysis/end_stack.py) learns A1's end bias from the circuit's own telemetry. Unseen
circuits have none, so this one only uses the map (physics speed profile from src/speed_from_map.py with geo_match's
PHYS, curvature), the clip's audio speed shape and the row itself. No track id: the model must transfer across
circuits. Training rows: the refined rows of the two simulated triples (drive_refine SAVE_REFS=1, one or more sim
runs with test-like audio noise). Check: leave-one-circuit-out over the six sim circuits (the held-out circuit's rows
never enter training), scored with the competition metric on the sim truth.
Targets: signed start / end errors (m), optional six along-track path-point errors (m). Correction = row - a * pred,
seam-safe (the metric compares raw fractions).
usage: python analysis/unseen_stack.py <data> <speed_dir> <run_dir[:run_dir...]> [<test_rows.csv> <out.csv>]
env  NOISES  per run "lap_sd:clip_sd:seed" separated by "/" ("0:0:0" = clean), same order as the run dirs
     EVAL    indices of the runs scored in the check (default "0")
     VN, RND refined rows to use (default aud12_fit, 2)
     A       shrink list (default 0.5:0.75:1.0); BEST_A shrink for the written test rows (default 0.75)
     PATH_STACK 1: also the six path points; TEST_SCALE audio scale for test clips (default 0.978, as in v4h_ts)
     CONST   1: replace the model by the median training error (a single along-track shift per target)
"""
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geo_match import PHYS  # noqa: E402
from metric import score  # noqa: E402
from speed_from_map import curvature, profile, resample  # noqa: E402
from submission import track_csv  # noqa: E402

DATA, SD = Path(sys.argv[1]), Path(sys.argv[2])
RUNS = [Path(p) for p in sys.argv[3].split(":")]
TEST_ROWS, OUT = (sys.argv[4], sys.argv[5]) if len(sys.argv) > 5 else (None, None)
NOISES = [[float(x) for x in s.split(":")] for s in os.environ.get("NOISES", "0.02:0.03:0").split("/")]
EVAL = [int(i) for i in os.environ.get("EVAL", "0").split(":")]
VN, RND = os.environ.get("VN", "aud12_fit"), int(os.environ.get("RND", 2))
AS = [float(a) for a in os.environ.get("A", "0.5:0.75:1.0").split(":")]
BEST_A = float(os.environ.get("BEST_A", "0.75"))
PATH = os.environ.get("PATH_STACK", "0") == "1"
TS = float(os.environ.get("TEST_SCALE", "0.978"))
QS = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
COLS = [c for k in range(1, 7) for c in (f"x{k}", f"y{k}")]
UNSEEN = ["2025_dutch", "2025_miami", "2025_são_paulo"]
assert len(NOISES) == len(RUNS)

tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
fo = pd.read_csv(Path(__file__).resolve().parents[1] / "splits/folds.csv").set_index("clip_id")


# ---------------- map: physics speed profile, cumulative time, curvature (no telemetry)
PROF, L, MAPS = {}, {}, {}


def prep(t):
    if t in PROF:
        return
    xy, Lt = resample(DATA, t)
    k = curvature(xy)[0]
    v = np.maximum(profile(k, PHYS), 5.0)
    nb = len(v)
    b = Lt / nb
    PROF[t] = (nb, b, v, np.r_[0.0, np.cumsum(b / v)], k)
    L[t] = Lt
    m = pd.read_csv(track_csv(DATA, t))
    f, p = m.fraction.to_numpy(), m[["x_m", "y_m"]].to_numpy()
    fd = np.linspace(0, 1, 20001)
    MAPS[t] = (fd, np.c_[np.interp(fd, f, p[:, 0], period=1), np.interp(fd, f, p[:, 1], period=1)])


def at(t, fr, arr):
    nb = PROF[t][0]
    return arr[np.minimum((np.mod(fr, 1) * nb).astype(int), nb - 1)]


def phys_span(t, fs, T):
    nb, b, v, tc, _ = PROF[t]
    tc2 = np.r_[tc, tc[-1] + tc[1:]]
    s0 = np.mod(fs, 1) * nb
    t0 = np.interp(s0, np.arange(len(tc2)), tc2)
    return (np.interp(t0 + T, tc2, np.arange(len(tc2))) - s0) * b


def phys_time(t, fs, span_m):
    nb, b, v, tc, _ = PROF[t]
    tc2 = np.r_[tc, tc[-1] + tc[1:]]
    s0 = np.mod(fs, 1) * nb
    return np.interp(s0 + span_m / b, np.arange(len(tc2)), tc2) - np.interp(s0, np.arange(len(tc2)), tc2)


def proj(t, p, fs, fe):
    fd, xyd = MAPS[t]
    w = fe - fs
    base = np.linspace(fs - 0.3 * w - 0.002, fe + 0.3 * w + 0.002, 3000)
    c = np.mod(base, 1)
    cx = np.c_[np.interp(c, fd, xyd[:, 0]), np.interp(c, fd, xyd[:, 1])]
    return np.array([base[np.argmin(((cx - q) ** 2).sum(1))] for q in p])


def aprof(v):
    tt = np.arange(len(v) + 1) * 0.02
    D = np.r_[0.0, np.cumsum(v) * 0.02]
    return np.interp(QS * tt[-1], tt, D) / max(D[-1], 1e-6)


# ---------------- audio speeds (sim: LOCO speeds with each run's noise, as in src/drive_match.py)
def load(name):
    z = np.load(SD / name)
    off, speed, ids = z["offsets"], z["speed"], z["clip_ids"]  # each npz key access decompresses the whole array
    sp = z["split"] if "split" in z.files else None
    return {c: speed[off[i]:off[i + 1]].astype(np.float64) for i, c in enumerate(ids)
            if name != "test_speed.npz" or sp is None or sp[i] == 1}


BASE_SPD = {}
for nm in ("speed_loco0.npz", "speed_loco1.npz"):
    BASE_SPD.update(load(nm))
TEST_SPD = {c: v * TS for c, v in load("test_speed.npz").items()}


def noisy(lap_sd, clip_sd, seed):
    spd = dict(BASE_SPD)
    if lap_sd > 0 or clip_sd > 0:  # same draw order as drive_match: lap factors, then train clips in sorted order
        rng = np.random.default_rng(int(seed))
        lap = fo.lap_id
        lapf = {l: 1 + lap_sd * rng.standard_normal() for l in sorted(lap.astype(str).unique())}
        keys = sorted(set(BASE_SPD) | set(TEST_SPD))
        for c in keys:
            if c in tr.index:
                spd[c] = spd[c] * lapf[str(lap.get(c, c))] * (1 + clip_sd * rng.standard_normal())
    return spd


# ---------------- rows and features
def sim_rows(run):
    R = pickle.load(open(run / "sim_refined_rows.pkl", "rb"))[(VN, RND)]
    out = []
    for g in R:
        for c, r in g.items():
            prep(r["track"])
            fs = r["fs"]
            fa = fs + ((np.asarray(r["f6"]) - fs + 0.25) % 1 - 0.25)
            out.append(dict(clip_id=c, track=r["track"], fraction_start=fs, fraction_end=r["fe"], **{f"fa{i}": fa[i] for i in range(6)}))
    return pd.DataFrame(out).set_index("clip_id")


def test_rows(p):
    d = pd.read_csv(p, index_col="clip_id")
    d = d[d.track.isin(UNSEEN)].copy()
    fa = []
    for c, r in d.iterrows():
        prep(r.track)
        fe_u = r.fraction_start + (r.fraction_end - r.fraction_start) % 1
        fa.append(proj(r.track, r[COLS].to_numpy(float).reshape(6, 2), r.fraction_start, fe_u))
    fa = np.array(fa)
    for i in range(6):
        d[f"fa{i}"] = fa[:, i]
    return d


FCOLS = None


def feats(rows, spd):
    out = []
    for cid, r in rows.iterrows():
        t = r.track
        nb, b, v, tc, k = PROF[t]
        fs, fe = r.fraction_start, r.fraction_end
        fe_u = fs + (fe - fs) % 1
        a = spd.get(cid)
        T = (len(a) - 1) * 0.02
        span = (fe_u - fs) * L[t]
        ms = phys_span(t, fs, T)
        mt = phys_time(t, fs, span)
        vbar = ms / T
        d = dict(clip_id=cid, Lt=L[t], T=T, span=span, ms=ms, r_a1=span / max(ms, 1), r_t=mt / T,
                 v_s=at(t, fs, v), v_e=at(t, fe, v), k_s=at(t, fs, k), k_e=at(t, fe, k),
                 a_s=at(t, fs + 20 / L[t], v) - at(t, fs - 20 / L[t], v),
                 a_e=at(t, fe + 20 / L[t], v) - at(t, fe - 20 / L[t], v),
                 kmax_s=max(abs(at(t, fs + o / L[t], k)) for o in range(-40, 41, 10)),
                 kmax_e=max(abs(at(t, fe + o / L[t], k)) for o in range(-40, 41, 10)))
        am = a.mean()
        fa = r[[f"fa{i}" for i in range(6)]].to_numpy(float)
        pr = aprof(a)
        x, y = np.r_[0.0, pr, 1.0], np.r_[fs, fa, fe_u]
        c1, c0 = np.polyfit(x, y, 1)
        res = (y - (c0 + c1 * x)) * L[t]
        d.update(am=am, am_v=am / vbar, as_s=a[:20].mean() / am / (d["v_s"] / vbar),
                 as_e=a[-20:].mean() / am / (d["v_e"] / vbar), ad=a.sum() * 0.02 / max(span, 1),
                 fr_s=res[0], fr_e=res[-1], fr_sd=res[1:-1].std(), fr_25=res[1], fr_75=res[-2],
                 fr_c1=c1 * L[t] / max(span, 1))
        for i in range(6):  # path-point features (used by the path model)
            d[f"p_res{i}"] = res[i + 1]
            d[f"p_v{i}"] = at(t, fa[i], v)
            d[f"p_k{i}"] = at(t, fa[i], k)
        out.append(d)
    f = pd.DataFrame(out).set_index("clip_id")
    f["ad_n"] = f.ad / f.groupby(rows.track.reindex(f.index).to_numpy()).ad.transform("median").to_numpy()
    return f


END_F = ["Lt", "T", "span", "ms", "r_a1", "r_t", "v_s", "v_e", "k_s", "k_e", "a_s", "a_e", "kmax_s", "kmax_e", "am",
         "am_v", "as_s", "as_e", "ad", "ad_n", "fr_s", "fr_e", "fr_sd", "fr_25", "fr_75", "fr_c1"]


def pfeats(F):
    out = []
    for i in range(6):
        g = F[END_F].copy()
        g["qi"] = i
        g["p_res"], g["p_v"], g["p_k"] = F[f"p_res{i}"].to_numpy(), F[f"p_v{i}"].to_numpy(), F[f"p_k{i}"].to_numpy()
        out.append(g)
    return pd.concat(out)


def errs(rows):
    t = tr.loc[rows.index]
    Lv = rows.track.map(L).to_numpy()
    es = Lv * ((rows.fraction_start - t.fraction_start + 0.5) % 1 - 0.5)
    ee = Lv * ((rows.fraction_end - t.fraction_end + 0.5) % 1 - 0.5)
    return es.to_numpy(), ee.to_numpy()


tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "track_fraction", "x_m", "y_m"])
SIMT = set()


def truth(ids):
    g = tel[tel.clip_id.isin(ids)]
    tp, tf = {}, {}
    for cid, x in g.groupby("clip_id"):
        T = x.t_s.iloc[-1] + 0.02
        tp[cid] = (np.c_[np.interp(QS * T, x.t_s, x.x_m), np.interp(QS * T, x.t_s, x.y_m)], x[["x_m", "y_m"]].to_numpy())
        u = np.unwrap(x.track_fraction.to_numpy() * 2 * np.pi) / (2 * np.pi)
        tf[cid] = np.interp(QS * T, x.t_s, u)
    return tp, tf


def path_err(rows, tf):
    e = np.full((6, len(rows)), np.nan)
    for j, c in enumerate(rows.index):
        fa = rows.loc[c, [f"fa{i}" for i in range(6)]].to_numpy(float)
        e[:, j] = ((fa - tf[c] + 0.5) % 1 - 0.5) * L[rows.track.iloc[j]]
    return e.reshape(-1)


def model():
    return HistGradientBoostingRegressor(loss="absolute_error", max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                         min_samples_leaf=40, l2_regularization=1.0, random_state=0)


def shift(f, d):
    g = f - d
    return np.where((g >= 0) & (g < 1), g, f)


def to_sub(rows, ps=None, pe=None, pp=None, a=0.0):
    new = rows[["track", "fraction_start", "fraction_end"]].copy()
    Lv = rows.track.map(L).to_numpy()
    if ps is not None:
        new["fraction_start"] = shift(rows.fraction_start.to_numpy(), a * ps / Lv)
        new["fraction_end"] = shift(rows.fraction_end.to_numpy(), a * pe / Lv)
    fa = rows[[f"fa{i}" for i in range(6)]].to_numpy(float)
    if pp is not None:
        fa = fa - a * pp.reshape(6, -1).T / Lv[:, None]
    xy = []
    for j, t in enumerate(rows.track):
        fd, xyd = MAPS[t]
        f = np.mod(fa[j], 1)
        xy.append(np.c_[np.interp(f, fd, xyd[:, 0]), np.interp(f, fd, xyd[:, 1])].reshape(-1))
    new[COLS] = np.array(xy)
    return new


def tw(rows, tp):
    s, per = score(rows, tr.loc[rows.index], L, tp)
    return per.groupby("track").score.mean()


CONST = os.environ.get("CONST", "0") == "1"  # 1: no model, the training median error (one global shift per target)


def fit_predict(Ftr, ytr, Fte):
    y = np.clip(ytr, -40, 40)
    if CONST:
        return np.full(len(Fte), np.median(y))
    m = model().fit(Ftr, y)
    return m.predict(Fte)


# ---------------- data
runs = []
for run, nz in zip(RUNS, NOISES):
    rows = sim_rows(run)
    spd = noisy(*nz)
    F = feats(rows, spd)
    runs.append((rows, F))
    T_tr = tr.duration_s.reindex(rows.index).to_numpy()
    print(f"{run.name}: {len(rows)} rows, noise {nz}; T(audio) - duration med {np.median(F['T'].to_numpy() - T_tr):.3f} s",
          flush=True)
ids = runs[0][0].index
tp, tf = truth(ids)
TRKS = sorted(runs[0][0].track.unique())
for rows, F in runs:
    es, ee = errs(rows)
    F["y_s"], F["y_e"] = es, ee
    F["trk"] = rows.track.to_numpy()
    if PATH:
        F[[f"y_p{i}" for i in range(6)]] = path_err(rows, tf).reshape(6, -1).T

# ---------------- leave-one-circuit-out check
for ei in EVAL:
    rows, F = runs[ei]
    ps, pe = np.zeros(len(rows)), np.zeros(len(rows))
    pp = np.zeros((6, len(rows)))
    for h in TRKS:
        te = (F.trk == h).to_numpy()
        Ftr = pd.concat([g[g.trk != h] for _, g in runs])
        ps[te] = fit_predict(Ftr[END_F], Ftr.y_s, F.loc[te, END_F])
        pe[te] = fit_predict(Ftr[END_F], Ftr.y_e, F.loc[te, END_F])
        if PATH:
            Ptr = pfeats(Ftr)
            yp = np.concatenate([Ftr[f"y_p{i}"].to_numpy() for i in range(6)])
            pp[:, te] = fit_predict(Ptr, yp, pfeats(F[te])).reshape(6, -1)
    es, ee = F.y_s.to_numpy(), F.y_e.to_numpy()
    print(f"== eval run {RUNS[ei].name}: LOCO pred corr start {np.corrcoef(ps, es)[0, 1]:.3f} end {np.corrcoef(pe, ee)[0, 1]:.3f}"
          + (f" path {np.corrcoef(pp.reshape(-1), np.concatenate([F[f'y_p{i}'] for i in range(6)]))[0, 1]:.3f}" if PATH else ""),
          flush=True)
    base = tw(to_sub(rows), tp)
    print(f"base sim track-wtd {base.mean():.4f}  |e_start| med {np.median(np.abs(es)):.2f} |e_end| med {np.median(np.abs(ee)):.2f}")
    for a in AS:
        for name, kw in (("ends", dict(ps=ps, pe=pe)), ("ends+path", dict(ps=ps, pe=pe, pp=pp if PATH else None))):
            if name == "ends+path" and not PATH:
                continue
            new = tw(to_sub(rows, a=a, **kw), tp)
            d = new - base
            print(f"  {name} a={a}: {new.mean():.4f} ({d.mean():+.4f}; per track "
                  + " ".join(f"{t[5:9]} {d[t]:+.4f}" for t in TRKS) + f"; LB x3/23 {d.mean() * 3 / 23:+.4f})", flush=True)

# ---------------- test
if TEST_ROWS:
    trows = test_rows(TEST_ROWS)
    Ft = feats(trows, TEST_SPD)
    Fall = pd.concat([F for _, F in runs])
    ps = fit_predict(Fall[END_F], Fall.y_s, Ft[END_F])
    pe = fit_predict(Fall[END_F], Fall.y_e, Ft[END_F])
    pp = None
    if PATH:
        yp = np.concatenate([Fall[f"y_p{i}"].to_numpy() for i in range(6)])
        pp = fit_predict(pfeats(Fall), yp, pfeats(Ft))
    new = to_sub(trows, ps, pe, pp, a=BEST_A)
    print(f"test: {len(new)} unseen rows, start shift med {np.median(np.abs(BEST_A * ps)):.2f} m p90 "
          f"{np.percentile(np.abs(BEST_A * ps), 90):.2f}; feature medians test vs sim:", flush=True)
    print(pd.DataFrame({"sim": Fall[END_F].median(), "test": Ft[END_F].median()}).round(3).T.to_string())
    new.index.name = "clip_id"
    new.to_csv(OUT)
    print(f"wrote {OUT}")
