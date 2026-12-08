"""Unseen circuits by whole drives: stitch overlapping clips, then place each drive on a map in one rigid fit.

Per clip: distance driven d(t) from the audio speed model (src/audio_speed.py, 50 Hz), yaw rate every 0.2 s from the
flow-grid regressor (same HistGB as src/geo_match.py).
  1. Stitch (analysis/stitch_probe.py): frame kNN among the pooled clips (A1 MegaLoc PCA-512, 5 fps, cosine >= SIM);
     each matched pair gives p_j - p_i = d_i(t_a) - d_j(t_b); robust per-pair median, connected components, least
     squares for clip starts p (metres, drive coordinates), outlier edges dropped.
  2. Rigid map fit per component and candidate circuit c: every yaw sample k sits at drive position s_k = p_i + d_i(t)
     with audio speed v_k; emission yaw_k ~ N(kappa_c(o + a s_k) v_k, SIG^2). The log-likelihood for every offset o
     (5 m bins) is a circular cross-correlation (FFT); a = scale in SCALES (absorbs audio distance bias).
  3. Each component takes its best circuit (summed over the fragment it belongs to when FRAG=1) and offset; every
     clip gets fs = (o + a p_i) / L, fe = fs + a D_i / L, f6 from a d_i(q T). Clips without audio speed or outside
     components of >= MINC clips keep the geometry result (geo_res.pkl, fragment argmax) with the audio span.
Validation: the two simulated triples (yaw model and audio speeds both trained without the triple's circuits).
Usage: env/bin/python -u -I src/drive_match.py <data_dir> <bundle_dir> <speed_dir> <out_dir>
"""
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metric import score  # noqa: E402
from speed_from_map import curvature, resample  # noqa: E402
from submission import TRACKS, track_csv  # noqa: E402

DATA, BD, SD, OUT = map(Path, sys.argv[1:5])
OUT.mkdir(parents=True, exist_ok=True)
DS = 5.0
K, SIM, MINM, MAD_MAX, RES_MAX = 10, float(os.environ.get("SIM", 0.80)), 3, 15.0, 25.0
SIG = float(os.environ.get("SIG", 0.18))
MINC = int(os.environ.get("MINC", 3))
KAPPA = float(os.environ.get("KAPPA", 0.995))  # driven distance -> racing-line metres
_SR = float(os.environ.get("SCALE_RANGE", "0.03")); _SS = float(os.environ.get("SCALE_STEP", "0.01"))
SCALES = np.round(np.arange(1 - _SR, 1 + _SR + 1e-9, _SS), 4)
QS = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
UNSEEN = ["2025_dutch", "2025_miami", "2025_são_paulo"]
TRIPLES = [("2025_hungarian", "2025_singapore", "2025_british"), ("2025_japanese", "2025_canadian", "2025_bahrain")]

tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
# BINFIX=1 (PLAN 12.3 audit): the resampled map has n = L // DS bins of L / n m, not DS m, so an offset bin o sits at
# o * L / n, not o * DS (up to L - n DS = 4.75 m off on spanish, 2.6 m on dutch); and the map's `fraction` column is not
# exactly arc length / L (up to 3.8 m on hungarian). BINFIX=1 bins and places with L / n and maps arc length to `fraction`.
# YSIGN=-1 flips the yaw sign (sanity check: the fit must not be sign-blind). Defaults keep the old behaviour.
_BF = os.environ.get("BINFIX", "0")  # 1 = both fixes, bins = bin spacing only, frac = fraction mapping only
BINFIX = _BF in ("1", "frac")
YSIGN = float(os.environ.get("YSIGN", "1"))
# ROBUST=1 (PLAN 12 L3): Student-t emission (nu = ROB_NU, scale ROB_S) instead of Gaussian. In fit_component it is done
# by IRLS on top of the FFT correlation (Gaussian argmax -> t weights -> weighted argmax, ROB_IT times) and the offset
# is scored with the t log-likelihood; refine_clip uses the t log-likelihood directly. Default off.
ROBUST = os.environ.get("ROBUST", "0") == "1"
ROB_NU, ROB_IT = float(os.environ.get("ROB_NU", "4")), int(os.environ.get("ROB_IT", "2"))
ROB_S = float(os.environ.get("ROB_S", os.environ.get("SIG", "0.18")))


def tll(r):
    return float(-0.5 * (ROB_NU + 1) * np.log1p((r / ROB_S) ** 2 / ROB_NU).sum())
KM, L, maps, DSC, A2F = {}, {}, {}, {}, {}
for t in TRACKS:
    xy, Lt = resample(DATA, t)
    KM[t], L[t] = curvature(xy)[0], Lt
    DSC[t] = Lt / len(KM[t]) if _BF in ("1", "bins") else DS
    m = pd.read_csv(track_csv(DATA, t))
    maps[t] = (m.fraction.to_numpy(), m[["x_m", "y_m"]].to_numpy())
    _s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(maps[t][1], axis=0), axis=1))]
    A2F[t] = (_s / _s[-1], maps[t][0])


def a2f(t, x):
    """Lap fraction from arc-length fraction x in [0, 1) (identity unless BINFIX=1)."""
    if not BINFIX:
        return x
    u, f = A2F[t]
    return np.interp(x, u, f)


def load_npz(p):
    z = np.load(p)
    return {k: z[k] for k in z.files}


# ---------------- yaw (cached)
yc = OUT / "yaw.npz"
fg = load_npz(BD / "flow_geo_shard_0.npz")
if yc.exists():
    yaw_g = np.load(yc)["yaw"]
else:
    ft = load_npz(BD / "flow_train_shard_0.npz")
    tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "heading_deg"])
    tel = tel[tel.clip_id.isin(set(ft["clip_ids"]))]
    H = {c: (g.t_s.to_numpy(), np.unwrap(np.deg2rad(g.heading_deg.to_numpy()))) for c, g in tel.groupby("clip_id")}
    off, t_ = ft["offsets"], ft["t"]
    y = np.full(len(t_), np.nan, np.float32)
    for i, c in enumerate(ft["clip_ids"]):
        if c in H:
            tt, hh = H[c]
            ti = t_[off[i]:off[i + 1]]
            y[off[i]:off[i + 1]] = (np.interp(ti + 0.1, tt, hh) - np.interp(ti - 0.1, tt, hh)) / 0.2
    F = ft["F"].astype(np.float32)
    trk = np.repeat(tr.track.reindex(ft["clip_ids"]).to_numpy(), np.diff(off))
    simc = [c for tri in TRIPLES for c in tri]
    ok = np.isfinite(y)
    hp = dict(max_iter=400, learning_rate=0.08, max_leaf_nodes=63, l2_regularization=1.0)
    m_sim = HistGradientBoostingRegressor(**hp).fit(F[ok & ~np.isin(trk, simc)], y[ok & ~np.isin(trk, simc)])
    m_full = HistGradientBoostingRegressor(**hp).fit(F[ok], y[ok])
    Fg = fg["F"].astype(np.float32)
    is_tr = np.repeat(np.isin(fg["clip_ids"], tr.index), np.diff(fg["offsets"]))
    yaw_g = np.where(is_tr, m_sim.predict(Fg), m_full.predict(Fg)).astype(np.float32)
    np.savez(yc, yaw=yaw_g)
    del F, Fg
print("yaw ready", flush=True)
# The yaw model lags: its yaw at t matches the telemetry heading rate at t - 0.15...0.2 s on 4 of the 6 sim circuits
# (docs/trackB_log.md section 15). YAW_LAG (s) moves the yaw time stamps back by that much before the map fit.
_YL = float(os.environ.get("YAW_LAG", "0"))
# YAW_LAGS "track=lag:track=lag" overrides YAW_LAG per candidate circuit (in the fit and the per-clip refine)
LAGS = {k: float(v) for k, v in (x.split("=") for x in os.environ.get("YAW_LAGS", "").split(":") if x)}


def xlag(circ):
    """Extra yaw time shift (s) for a candidate circuit on top of the global YAW_LAG already in YAW."""
    return LAGS.get(circ, _YL) - _YL
YAW = {c: (fg["t"][fg["offsets"][i]:fg["offsets"][i + 1]] - _YL, YSIGN * yaw_g[fg["offsets"][i]:fg["offsets"][i + 1]])
       for i, c in enumerate(fg["clip_ids"])}

# ---------------- audio speed -> distance d(t)
SPD = {}
for name in ("speed_loco0.npz", "speed_loco1.npz", "test_speed.npz"):
    z = load_npz(SD / name)
    for i, c in enumerate(z["clip_ids"]):
        if name == "test_speed.npz" and z["split"][i] != 1:
            continue
        v = z["speed"][z["offsets"][i]:z["offsets"][i + 1]].astype(np.float64)
        SPD[c] = v
print(f"audio speeds for {len(SPD)} clips", flush=True)
# Test-like audio noise for the simulation (train clips only): test audio distances look noisier than the LOCO sim audio
# (seen test clips: per-track audio/A1 span medians spread ~2 %, per-clip robust sd ~16 m vs ~10 m on holdout), so the
# sim can be rerun with speed x (1 + e_lap) x (1 + e_clip), e ~ N(0, NOISE_LAP / NOISE_CLIP), laps from splits/folds.csv.
_NL, _NC = float(os.environ.get("NOISE_LAP", "0")), float(os.environ.get("NOISE_CLIP", "0"))
if _NL > 0 or _NC > 0:
    _rng = np.random.default_rng(int(os.environ.get("NOISE_SEED", "0")))
    _lap = pd.read_csv(Path(__file__).resolve().parents[1] / "splits/folds.csv").set_index("clip_id").lap_id
    _lapf = {l: 1 + _NL * _rng.standard_normal() for l in sorted(_lap.astype(str).unique())}
    _n = 0
    for c in sorted(SPD):
        if c in tr.index:
            SPD[c] = SPD[c] * _lapf[str(_lap.get(c, c))] * (1 + _NC * _rng.standard_normal())
            _n += 1
    print(f"sim audio noise: lap sd {_NL}, clip sd {_NC}, seed {os.environ.get('NOISE_SEED', '0')} on {_n} clips", flush=True)
# Test-only laps read long (f1slam-b7, docs/trackB_log.md): audio mean speed = 0.934 * true + 4.41 m/s on seen test
# clips whose lap the model never heard (median +2.25 %). Sim: NOISE_BIAS (global, e.g. 0.0225) and / or NOISE_SHRINK
# "a:b" (clip mean m -> a*m + b) on train clips. Test: TEST_SCALE multiplies every test clip's speed (e.g. 1/1.0225),
# TEST_SHRINK "a:b" undoes the shrink per test clip.
_NB, _NS = float(os.environ.get("NOISE_BIAS", "0")), os.environ.get("NOISE_SHRINK", "")
_TS = float(os.environ.get("TEST_SCALE", "1"))
_TK = os.environ.get("TEST_SHRINK", "")  # "a:b": undo the shrink per test clip, mean m -> (m - b) / a
if _NB or _NS or _TS != 1 or _TK:
    _sa, _sb = (float(x) for x in _NS.split(":")) if _NS else (1.0, 0.0)
    _ta, _tb = (float(x) for x in _TK.split(":")) if _TK else (1.0, 0.0)
    for c in sorted(SPD):
        m = max(SPD[c].mean(), 1.0)
        if c in tr.index:
            SPD[c] = SPD[c] * (1 + _NB) * (_sa * m + _sb) / m
        else:
            SPD[c] = SPD[c] * _TS * max((m - _tb) / _ta, 1.0) / m
    print(f"audio bias: sim x(1+{_NB}), sim shrink '{_NS}', test x{_TS}, test unshrink '{_TK}'", flush=True)


# JSCALE=1 (PLAN 14.2 C3, Codex audit idea 4): the stitcher keeps every frame match (not one median offset per pair)
# and solves clip starts p_i and distance scales b_i = 1 + e_i jointly: p_i + b_i d_i(t_a) = p_j + b_j d_j(t_b), match
# sd JS_SM m, prior e_i ~ N(0, JS_SB) (also fixes the global scale, which the drive fit's `a` keeps absorbing).
# BS[c] = b_c then scales the clip's audio distance and speed everywhere downstream (fit, place, refine, drive_refine).
JSCALE = os.environ.get("JSCALE", "0") == "1"
JS_SB, JS_SM = float(os.environ.get("JS_SB", "0.03")), float(os.environ.get("JS_SM", "4"))
JS_CLIP = float(os.environ.get("JS_CLIP", "0.08"))
JS_WP = float(os.environ.get("JS_WP", "0.25"))  # match weight n_pair^-JS_WP: a pair counts as n^(1-2 JS_WP) matches
BS = {}


def dist_fn(c, raw=False):
    b = 1.0 if raw else BS.get(c, 1.0)
    v = SPD[c] * b
    tt = np.arange(len(v) + 1) * 0.02
    return tt, np.r_[0.0, np.cumsum(v) * 0.02] * KAPPA, v


# ---------------- embeddings
E = load_npz(BD / "a1_features_unseen_and_sim.npz")
eoff = E["offsets"]
n_fr = dict(zip(E["clip_ids"], E["n_frames"]))
geo = pickle.load(open(BD / "geo_res.pkl", "rb"))


def stitch(ids):
    """Components + clip starts p (metres) among clips ids (all with audio speed)."""
    cidx = {c: i for i, c in enumerate(E["clip_ids"])}
    rows = [cidx[c] for c in ids]
    sel = np.concatenate([np.arange(eoff[r], eoff[r + 1]) for r in rows])
    fclip = np.repeat(np.arange(len(ids)), [eoff[r + 1] - eoff[r] for r in rows])
    X = E["emb"][sel].astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    ft = E["frame_idx"][sel] / 50.0
    dd = np.empty(len(sel))
    for k, c in enumerate(ids):
        m = fclip == k
        tt, D, _ = dist_fn(c, raw=True)
        dd[m] = np.interp(ft[m], tt, D)
    nb_j, nb_s = np.zeros((len(X), K), np.int64), np.zeros((len(X), K), np.float32)
    for a in range(0, len(X), 2048):
        S = X[a:a + 2048] @ X.T
        S[fclip[a:a + 2048, None] == fclip[None, :]] = -1
        j = np.argpartition(-S, K, axis=1)[:, :K]
        nb_j[a:a + 2048] = j
        nb_s[a:a + 2048] = np.take_along_axis(S, j, 1)
        del S
    qi = np.repeat(np.arange(len(X)), K)
    qj = nb_j.ravel()
    ok = nb_s.ravel() >= SIM
    qi, qj = qi[ok], qj[ok]
    ci, cj = fclip[qi], fclip[qj]
    o = dd[qi] - dd[qj]
    df = pd.DataFrame(dict(i=np.minimum(ci, cj), j=np.maximum(ci, cj), o=np.where(ci < cj, o, -o)))
    agg = df.groupby(["i", "j"]).o.agg(["median", "count", lambda x: np.median(np.abs(x - np.median(x)))])
    agg.columns = ["o", "n", "mad"]
    agg = agg[(agg.n >= MINM) & (agg.mad <= MAD_MAX)].reset_index()
    n = len(ids)
    for it in range(3):
        A = coo_matrix((np.ones(len(agg)), (agg.i, agg.j)), shape=(n, n))
        ncomp, lab = connected_components(A, directed=False)
        p = np.zeros(n)
        for comp in range(ncomp):
            mem = np.where(lab == comp)[0]
            if len(mem) == 1:
                continue
            idx = pd.Series(np.arange(len(mem)), index=mem)
            e = agg[agg.i.isin(mem)]
            M = np.zeros((len(e) + 1, len(mem)))
            r = np.zeros(len(e) + 1)
            M[np.arange(len(e)), idx[e.i].to_numpy()] = -1
            M[np.arange(len(e)), idx[e.j].to_numpy()] = 1
            r[:len(e)] = e.o
            M[-1, 0] = 1
            p[mem] = np.linalg.lstsq(M, r, rcond=None)[0]
        if it < 2:
            agg = agg[np.abs(p[agg.j] - p[agg.i] - agg.o) <= RES_MAX]
    if JSCALE:
        p = joint_scale(ids, lab, p, agg, dd, qi, qj, fclip)
    return lab, p


def joint_scale(ids, lab, p0, agg, dd, qi, qj, fclip):
    """C3: per-clip distance scales from the kept frame matches (see JSCALE). Sets BS, returns the new starts p."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import lsqr
    ci, cj = fclip[qi], fclip[qj]
    a_, b_ = np.minimum(ci, cj), np.maximum(ci, cj)
    # orient every match as (i < j): d_i at the i-side frame, d_j at the j-side frame
    di = np.where(ci < cj, dd[qi], dd[qj])
    dj = np.where(ci < cj, dd[qj], dd[qi])
    keep = agg.set_index(["i", "j"])
    key = pd.MultiIndex.from_arrays([a_, b_])
    inpair = key.isin(keep.index)
    a_, b_, di, dj, key = a_[inpair], b_[inpair], di[inpair], dj[inpair], key[inpair]
    med, mad, npair = (keep.reindex(key)[k].to_numpy() for k in ("o", "mad", "n"))
    # pair median o = d_i - d_j; drop matches far from their pair's median
    ok = np.abs((di - dj) - med) <= np.maximum(3 * mad, 5.0)
    a_, b_, di, dj, npair = a_[ok], b_[ok], di[ok], dj[ok], npair[ok]
    w = npair ** -JS_WP  # adjacent frames are correlated: a pair counts as about sqrt(n) matches at 0.25
    p = p0.copy()
    e_all = np.zeros(len(ids))
    for comp in np.unique(lab):
        mem = np.where(lab == comp)[0]
        if len(mem) < 2:
            continue
        loc = np.full(len(ids), -1)
        loc[mem] = np.arange(len(mem))
        sel = (loc[a_] >= 0) & (loc[b_] >= 0)
        if sel.sum() < 3:
            continue
        ia, ib, xa, xb, ww = loc[a_[sel]], loc[b_[sel]], di[sel], dj[sel], w[sel]
        n = len(mem)
        for _ in range(3):
            m = len(ia)
            # unknowns [p (n), e (n)]; row: (p_i - p_j) + e_i d_i - e_j d_j = d_j - d_i ... sign: p_i + (1+e_i) d_i = p_j + (1+e_j) d_j
            rows = np.repeat(np.arange(m), 4)
            cols = np.c_[ia, ib, n + ia, n + ib].ravel()
            vals = (np.c_[np.ones(m), -np.ones(m), xa, -xb] * (ww / JS_SM)[:, None]).ravel()
            A = csr_matrix((vals, (rows, cols)), shape=(m + n + 1, 2 * n))
            A = A.tolil()
            for k in range(n):
                A[m + k, n + k] = 1.0 / JS_SB
            A[m + n, 0] = 1e3  # gauge: first clip's start fixed at 0
            rhs = np.r_[(xb - xa) * ww / JS_SM, np.zeros(n), 0.0]
            sol = lsqr(A.tocsr(), rhs, atol=1e-10, btol=1e-10, iter_lim=20000)[0]
            pc, ec = sol[:n], np.clip(sol[n:], -JS_CLIP, JS_CLIP)
            res = (pc[ia] + (1 + ec[ia]) * xa) - (pc[ib] + (1 + ec[ib]) * xb)
            good = np.abs(res) <= 3 * JS_SM
            if good.all():
                break
            ia, ib, xa, xb, ww = ia[good], ib[good], xa[good], xb[good], ww[good]
        # keep the old start frame: shift so the component's mean start is unchanged
        p[mem] = pc - pc.mean() + p0[mem].mean()
        e_all[mem] = ec
    for k, c in enumerate(ids):
        BS[c] = 1.0 + e_all[k]
    print(f"[jscale] {len(ids)} clips: e sd {e_all.std():.4f}, |e| p90 {np.quantile(np.abs(e_all), 0.9):.4f}, "
          f"{(np.abs(e_all) >= JS_CLIP - 1e-9).sum()} clipped", flush=True)
    return p


def fit_component(ids, p, cands):
    """Log-likelihood over offsets for each circuit and scale; returns {c: (ll_best, o_m, a)} and the ll curves."""
    s_all, y_all, v_all, keep = [], [], [], []
    for c, pi in zip(ids, p):
        if c not in YAW:
            continue
        t, y = YAW[c]
        tt, D, v = dist_fn(c)
        keep.append((pi, t, tt, D, v))
        s_all.append(pi + np.interp(t, tt, D))
        y_all.append(y)
        v_all.append(np.interp(t, (np.arange(len(v)) + 0.5) * 0.02, v))
    s, y, v = np.concatenate(s_all), np.concatenate(y_all).astype(np.float64), np.concatenate(v_all)
    s0 = s.min()
    s = s - s0
    s_base, v_base = s, v
    out = {}
    for c in cands:
        dx = xlag(c)
        if dx:  # this circuit's own lag: positions and speeds at t - dx
            s = np.concatenate([pi + np.interp(t - dx, tt, D) for pi, t, tt, D, _ in keep]) - s0
            v = np.concatenate([np.interp(t - dx, (np.arange(len(vv)) + 0.5) * 0.02, vv) for _, t, _, _, vv in keep])
        else:
            s, v = s_base, v_base
        k = KM[c]
        nb = len(k)
        best = (-np.inf, 0.0, 1.0)
        for a in SCALES:
            b = np.round(a * s / DSC[c]).astype(int) % nb
            Ab = np.bincount(b, y * v, nb)
            Bb = np.bincount(b, v * v, nb)
            # sum_k (y - k[o+b] v)^2 = const - 2 sum_b A[b] k[o+b] + sum_b B[b] k[o+b]^2  (circular correlation)
            corr = np.fft.ifft(np.conj(np.fft.fft(Ab)) * np.fft.fft(k)).real
            corr2 = np.fft.ifft(np.conj(np.fft.fft(Bb)) * np.fft.fft(k * k)).real
            ll = -0.5 * ((y * y).sum() - 2 * corr + corr2) / SIG ** 2
            o = int(ll.argmax())
            lo = float(ll[o])
            if ROBUST:
                for _ in range(ROB_IT):
                    r = y - k[(o + b) % nb] * v
                    w = (ROB_NU + 1) / (ROB_NU + (r / ROB_S) ** 2)
                    Aw, Bw = np.bincount(b, w * y * v, nb), np.bincount(b, w * v * v, nb)
                    cw = np.fft.ifft(np.conj(np.fft.fft(Aw)) * np.fft.fft(k)).real
                    cw2 = np.fft.ifft(np.conj(np.fft.fft(Bw)) * np.fft.fft(k * k)).real
                    o = int((2 * cw - cw2).argmax())
                lo = tll(y - k[(o + b) % nb] * v)
            if lo > best[0]:
                best = (lo, o * DSC[c], a)
        out[c] = best
    return out, s_base, s0


REFINE = os.environ.get("REFINE", "0") == "1"
R_DL = np.arange(-float(os.environ.get("R_DMAX", "40")), float(os.environ.get("R_DMAX", "40")) + 1e-9, 2.5)
R_B = np.round(np.arange(0.95, 1.0501, 0.01), 3)
R_SD, R_SB = float(os.environ.get("R_SD", "15")), float(os.environ.get("R_SB", "0.02"))


def refine_clip(c, choice, start, a, tt, D):
    """Per-clip shift dl (m) and distance scale b around the drive placement: clip yaw vs map curvature x speed,
    Gaussian priors keep the clip near its stitched position (R_SD m) and scale near 1 (R_SB)."""
    t, y = YAW[c]
    t = t - xlag(choice)
    y = y.astype(np.float64)
    _, _, v = dist_fn(c)
    vt = np.interp(t, (np.arange(len(v)) + 0.5) * 0.02, v)
    dt = np.interp(t, tt, D)
    k, Lc = KM[choice], L[choice]
    xb = np.arange(len(k) + 1) * (Lc / len(k))
    kk = np.r_[k, k[0]]
    pos = (start + R_DL[:, None, None] + a * R_B[None, :, None] * dt[None, None, :]) % Lc
    kp = np.interp(pos, xb, kk)
    if ROBUST:
        ll = -0.5 * (ROB_NU + 1) * np.log1p(((y - kp * vt) / ROB_S) ** 2 / ROB_NU).sum(-1)
    else:
        ll = -0.5 * ((y - kp * vt) ** 2).sum(-1) / SIG ** 2
    ll += -0.5 * (R_DL[:, None] / R_SD) ** 2 - 0.5 * ((R_B[None, :] - 1) / R_SB) ** 2
    i, j = np.unravel_index(ll.argmax(), ll.shape)
    return float(R_DL[i]), float(R_B[j])


def place(ids, p, choice, fit, s0):
    """Rows for clips of one component given its circuit choice."""
    ll, o, a = fit[choice]
    Lc = L[choice]
    p = p - s0
    rows = {}
    for c, pi in zip(ids, p):
        tt, D, _ = dist_fn(c)
        T = n_fr[c] / 50.0
        dl, bs = refine_clip(c, choice, o + a * pi, a, tt, D) if REFINE and c in YAW else (0.0, 1.0)
        pos = o + a * pi + dl + a * bs * np.interp(np.r_[0.0, QS * T, T], tt, D)
        rows[c] = dict(track=choice, fs=a2f(choice, (pos[0] % Lc) / Lc), fe=a2f(choice, (pos[-1] % Lc) / Lc),
                       f6=a2f(choice, (pos[1:7] % Lc) / Lc))
    return rows


def geo_row(c, choice):
    g = geo[c][choice]
    Lc = L[choice]
    r = dict(track=choice, fs=g["fs"], fe=g["fs"], f6=np.asarray(g["f6"]))
    if c in SPD:
        tt, D, _ = dist_fn(c)
        r["fe"] = (g["fs"] + D[-1] / Lc) % 1
    else:
        r["fe"] = g["fe"]
    return r


def to_df(rows):
    out = []
    for c, r in rows.items():
        fr, xy = maps[r["track"]]
        d = dict(clip_id=c, track=r["track"], fraction_start=r["fs"], fraction_end=r["fe"])
        for j, f in enumerate(r["f6"]):
            d[f"x{j + 1}"], d[f"y{j + 1}"] = np.interp(f, fr, xy[:, 0]), np.interp(f, fr, xy[:, 1])
        out.append(d)
    return pd.DataFrame(out).set_index("clip_id")


def run_pool(ids_all, cands, groups=None, truth=None):
    """Full pipeline on one pool. groups: clip -> fragment id (circuit decision pooled per fragment)."""
    ids_sp = [c for c in ids_all if c in SPD and c in geo]
    lab, p = stitch(ids_sp)
    comps = {}
    for k, c in enumerate(ids_sp):
        comps.setdefault(lab[k], []).append(k)
    fits, info = {}, []
    for comp, mem in comps.items():
        if len(mem) < MINC:
            continue
        ids = [ids_sp[k] for k in mem]
        fit, s, s0 = fit_component(ids, p[mem], cands)
        fits[comp] = (ids, p[mem], fit, s0)
        geo_ll = {c: sum(geo[x][c]["ll"] for x in ids) for c in cands}
        info.append(dict(comp=comp, n=len(ids), extent=s.max(), **{f"ll_{c[5:]}": fit[c][0] for c in cands},
                         drive=max(fit, key=lambda c: fit[c][0]), scale=fit[max(fit, key=lambda c: fit[c][0])][2], geo=max(geo_ll, key=geo_ll.get),
                         true=None if truth is None else pd.Series(truth.reindex(ids).track).mode().iloc[0]))
    info = pd.DataFrame(info)
    # circuit decision: per component, optionally pooled over fragments (drive LL normalised per component)
    choice = {}
    for _, r in info.iterrows():
        choice[r.comp] = r.drive
    if groups is not None and os.environ.get("FRAG", "0") == "1":
        fr_of = {comp: pd.Series(groups.reindex(fits[comp][0])).mode().iloc[0] for comp in fits}
        for fgid in set(fr_of.values()):
            cs = [comp for comp in fits if fr_of[comp] == fgid]
            tot = {c: sum(fits[comp][2][c][0] - max(v[0] for v in fits[comp][2].values()) for comp in cs) for c in cands}
            for comp in cs:
                choice[comp] = max(tot, key=tot.get)
    rows = {}
    for comp, (ids, pp, fit, s0) in fits.items():
        rows.update(place(ids, pp, choice[comp], fit, s0))
    # fallback clips: geometry fragment argmax (as v2) with the audio span
    rest = [c for c in ids_all if c not in rows and c in geo]
    if groups is not None:
        for g_, cl in pd.Series(groups.reindex(rest).values, index=rest).groupby(groups.reindex(rest).values):
            tot = {c: sum(geo[x][c]["ll"] for x in cl.index) for c in cands}
            best = max(tot, key=tot.get)
            for x in cl.index:
                rows[x] = geo_row(x, best)
    for x in rest:
        if x not in rows:
            o = geo[x]
            rows[x] = geo_row(x, max(o, key=lambda c: o[c]["ll"]))
    return rows, info, fits


def sim_eval():
    tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m"])
    res = []
    for gi, tri in enumerate(TRIPLES):
        ids = [c for c in E["clip_ids"] if c in tr.index and tr.at[c, "track"] in tri]
        gfile = BD / f"sim_groups_{gi}.csv"
        groups = pd.read_csv(gfile).set_index("clip_id").group
        rows, info, fits = run_pool(ids, tri, groups, tr)
        info.to_csv(OUT / f"sim{gi}_components.csv", index=False)
        incomp = {c for f in fits.values() for c in f[0]}
        w = info.n / info.n.sum()
        print(f"== triple {gi} {tri}: {len(ids)} clips, {len(info)} components (>= {MINC}) holding {len(incomp)} clips; "
              f"comp circuit acc drive {(info.drive == info.true).mean():.3f} (clip-w {(w * (info.drive == info.true)).sum():.3f}), "
              f"geo {(info.geo == info.true).mean():.3f} (clip-w {(w * (info.geo == info.true)).sum():.3f})", flush=True)
        pred = to_df(rows)
        tp = {}
        for cid, g in tel[tel.clip_id.isin(pred.index)].groupby("clip_id"):
            full = g[["x_m", "y_m"]].to_numpy()
            T = tr.at[cid, "duration_s"]
            tp[cid] = (np.c_[np.interp(QS * T, g.t_s, full[:, 0]), np.interp(QS * T, g.t_s, full[:, 1])], full)
        s, per = score(pred, tr, L, tp)
        per["incomp"] = per.index.isin(incomp)
        per.assign(label="drive").drop(columns="incomp").to_parquet(OUT / f"sim_per_drive_{gi}.parquet")
        ok = per.ok
        print(f"   drive pipeline score {s:.4f}; circuit acc {ok.mean():.3f}; in-comp clips: acc {per.ok[per.incomp].mean():.3f}, "
              f"e_start med {per.e_start[ok & per.incomp].median():.1f} m, s_start {per.s_start[ok & per.incomp].mean():.3f}, "
              f"s_span {per.s_span[ok & per.incomp].mean():.3f}, s_path {per.s_path[ok & per.incomp].mean():.3f}; "
              f"fallback clips: acc {per.ok[~per.incomp].mean():.3f}, e_start med {per.e_start[ok & ~per.incomp].median():.1f} m",
              flush=True)
        print("   per circuit:", per.groupby("track").agg(acc=("ok", "mean"), sc=("score", "mean")).round(3).to_dict(),
              flush=True)
        # oracle circuit for components: placement quality alone
        orows = dict(rows)
        for comp, (cids, pp, fit, s0) in fits.items():
            orows.update(place(cids, pp, pd.Series(tr.track.reindex(cids)).mode().iloc[0], fit, s0))
        so, pero = score(to_df(orows), tr, L, tp)
        ic = pero.index.isin(incomp) & pero.ok
        print(f"   oracle-circuit components: score {so:.4f}; in-comp e_start med {pero.e_start[ic].median():.1f} m, "
              f"p90 {pero.e_start[ic].quantile(0.9):.1f} m, s_start {pero.s_start[ic].mean():.3f}, "
              f"s_span {pero.s_span[ic].mean():.3f}", flush=True)
        res.append(s)
    print(f"== both triples: drive pipeline {np.mean(res):.4f}", flush=True)


def test_run():
    ids = [c for c, s in zip(E["clip_ids"], E["split"]) if s == 1]
    groups = pd.read_csv(BD / "unseen_groups.csv").set_index("clip_id").group
    rows, info, fits = run_pool(ids, UNSEEN, groups)
    info.to_csv(OUT / "test_components.csv", index=False)
    pred = to_df(rows)
    pred.to_csv(OUT / "drive_test.csv")
    print(f"[test] {len(pred)} clips, {len(info)} components; per circuit {pred.track.value_counts().to_dict()} "
          f"(São Paulo expected 1,747)", flush=True)


def diag_pool(ids_all, cands, tag):
    """Per drive: is the clip-level yaw fit at the drive placement good, or do clips prefer another offset?"""
    _, info, fits = run_pool(ids_all, cands)
    sh = np.arange(-300, 301, 5.0)
    out = []
    for comp, (ids, pp, fit, s0) in fits.items():
        ch = max(fit, key=lambda c: fit[c][0])
        ll_, o, a = fit[ch]
        k, Lc = KM[ch], L[ch]
        xb = np.arange(len(k) + 1) * (Lc / len(k)); kk = np.r_[k, k[0]]
        for c, pi in zip(ids, pp - s0):
            if c not in YAW:
                continue
            t, y = YAW[c]; y = y.astype(np.float64)
            tt, D, v = dist_fn(c)
            vt = np.interp(t, (np.arange(len(v)) + 0.5) * 0.02, v)
            pos = (o + a * (pi + np.interp(t, tt, D)))[None, :] + sh[:, None]
            ll = -0.5 * ((y - np.interp(pos % Lc, xb, kk) * vt) ** 2).sum(-1) / SIG ** 2
            l0 = -0.5 * (y ** 2).sum() / SIG ** 2
            j = int(ll.argmax())
            out.append(dict(comp=comp, clip=c, n_s=len(y), gain=(ll[60] - l0) / len(y), best_shift=sh[j],
                            better=(ll[j] - ll[60])))
    d = pd.DataFrame(out)
    g = d.groupby("comp").agg(n=("clip", "size"), gain=("gain", "median"),
                              far=("best_shift", lambda x: float((np.abs(x) > 40).mean())),
                              med_shift=("best_shift", "median"), better=("better", "median"))
    print(f"[diag {tag}] per drive: median per-sample LL gain over straight-line, share of clips preferring |shift|>40 m")
    print(g.round(2).to_string(), flush=True)
    d.to_csv(OUT / f"diag_{tag}.csv", index=False)


if os.environ.get("MODE") == "diag":
    for gi, tri in enumerate(TRIPLES):
        ids = [c for c in E["clip_ids"] if c in tr.index and tr.at[c, "track"] in tri]
        diag_pool(ids, list(tri), f"sim{gi}")
    diag_pool([c for c, s in zip(E["clip_ids"], E["split"]) if s == 1], UNSEEN, "test")
if os.environ.get("MODE", "sim") in ("sim", "both"):
    sim_eval()
if os.environ.get("MODE", "sim") in ("test", "both"):
    test_run()
