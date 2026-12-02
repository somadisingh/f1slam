"""A1 step 4: per-track HMM over 5 m lap bins on top of the cached kNN; OOF / holdout / test predictions.

Per sampled frame (5 fps) the K neighbours give an emission density over (track, bin):
  w_j = softmax(BETA * sim_j) over the K neighbours;  dens(k, b) = sum_{j: track_j = k} w_j N(b; bin(frac_j), SIG)
  log e(k, b) = log(EPS / B_all + (1 - EPS) * dens(k, b))       (B_all = bins of all seen tracks: a shared floor)
Transition between sampled frames (dt seconds): advance by D bins, D ~ N(v(b) dt / BIN, (CV * mu + S0)^2), D >= 0,
with v(b) the median train speed at that lap position (holes interpolated). No start/finish crossing.
Track posterior: forward log-likelihood per candidate track, softmax with temperature TEMP.
Path for a track: Viterbi bins -> metres at the sampled times -> extended to T = n_frames / 50 with the speed
profile; fs = position at t = 0, fe = position at T; f25..f75 = fractions at 0.25T..0.75T; x/y from the map.
fs_sd_m from the forward-backward marginal at t = 0; span_sd_m = heuristic (0.03 * span + 3 m).
Outputs (contract, PLAN section 4): <out>/{oof,holdout,test}.parquet, submission.csv, eval_*.csv.
Usage: env/bin/python -u -I src/a1_hmm.py <emb_dir> <data_dir> <out_dir> [desc=emb] [workers=11] [key=val ...]
"""
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metric import score  # noqa: E402
from submission import TRACKS, track_csv, write  # noqa: E402

P = dict(BIN=5.0, BETA=50.0, SIG=1.5, EPS=0.1, CV=0.12, S0=0.6, TEMP=1.0, MIN_MASS=0.02, MAX_TRACKS=4, REFINE=0, WIN=15.0,
         LAPDEDUP=0, LAPBIN=25.0, RRG=0.0, RRONLY=0)
# LAPDEDUP=1 (Codex review idea 2): neighbours from one reference lap within one LAPBIN-metre bin count once (the
# max-weight one). Needs A1_LAPFILE = npz with nbr_lap (analysis/knn_lapid.py). Default 0 = unchanged behaviour.
# RRG > 0: local-feature re-ranking (analysis/rerank_lf.py, env A1_RRFILE): logit += RRG * log1p(SIFT inliers);
# RRONLY=1: in verified frames only the verified candidates vote. Defaults 0 = unchanged behaviour.
QS = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
G = {}  # globals shared with workers (fork)


def load_maps(data):
    maps = {}
    for t in TRACKS:
        m = pd.read_csv(track_csv(data, t))
        xy = m[["x_m", "y_m"]].to_numpy()
        L = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
        maps[t] = (m.fraction.to_numpy(), xy, L)
    return maps


def speed_profiles(data, maps, seen):
    tel = pd.read_csv(data / "train_telemetry.csv", usecols=["clip_id", "speed_mps", "track_fraction"])
    tr = pd.read_csv(data / "train.csv", usecols=["clip_id", "track"]).set_index("clip_id").track
    tel["track"] = tr.reindex(tel.clip_id).to_numpy()
    prof = {}
    for t in seen:
        L = maps[t][2]
        nb = int(np.ceil(L / P["BIN"]))
        g = tel[tel.track == t]
        b = np.minimum((g.track_fraction.to_numpy() * L / P["BIN"]).astype(int), nb - 1)
        med = pd.Series(g.speed_mps.to_numpy()).groupby(b).median()
        v = np.interp(np.arange(nb), med.index.to_numpy(), med.to_numpy())  # holes: linear interpolation
        prof[t] = v
    return prof


def logT(t, dt):
    v = G["prof"][t]
    mu = v * dt / P["BIN"]
    sd = P["CV"] * mu + P["S0"]
    Dmax = int(np.ceil(mu.max() + 4 * sd.max()))
    d = np.arange(Dmax + 1)
    lt = -0.5 * ((d[None] - mu[:, None]) / sd[:, None]) ** 2
    lt -= np.logaddexp.reduce(lt, axis=1, keepdims=True)  # normalise over D for each source bin
    return lt  # (nb, Dmax+1): log p(D | source bin)


def decode_track(le, times, t):
    """le: (n, nb) log emissions. Returns forward loglik, viterbi bins, t=0 marginal."""
    n, nb = le.shape
    lts = {}
    fwd = le[0] - np.log(nb)
    vit = fwd.copy()
    alpha0, bps = fwd.copy(), []
    for i in range(1, n):
        dt = round(times[i] - times[i - 1], 3)
        if dt not in lts:
            lts[dt] = logT(t, dt)
        lt = lts[dt]
        D = lt.shape[1]
        # candidates: dest b' from source b'-d
        F = np.full((D, nb), -np.inf)
        V = np.full((D, nb), -np.inf)
        for d in range(D):
            F[d, d:] = fwd[:nb - d] + lt[:nb - d, d]
            V[d, d:] = vit[:nb - d] + lt[:nb - d, d]
        fwd = np.logaddexp.reduce(F, axis=0) + le[i]
        bp = V.argmax(0)
        vit = V[bp, np.arange(nb)] + le[i]
        bps.append(bp)
    ll = np.logaddexp.reduce(fwd)
    # Viterbi backtrack
    b = int(vit.argmax())
    path = [b]
    for bp in reversed(bps):
        b = b - int(bp[b])
        path.append(b)
    path = np.array(path[::-1])
    # backward pass for the t=0 marginal
    beta = np.zeros(nb)
    for i in range(n - 1, 0, -1):
        lt = lts[round(times[i] - times[i - 1], 3)]
        D = lt.shape[1]
        nxt = beta + le[i]
        B = np.full((D, nb), -np.inf)
        for d in range(D):
            B[d, :nb - d] = lt[:nb - d, d] + nxt[d:]
        beta = np.logaddexp.reduce(B, axis=0)
    g0 = alpha0 + beta
    g0 = np.exp(g0 - g0.max())
    g0 /= g0.sum()
    return ll, path, g0


def refine(pos, times, tt, ii, jj, nf, w, L, t):
    """Continuous trajectory instead of 5 m bins: p(t) = a + s * d(t), where d(t) is the distance covered under the
    track's median speed profile starting at the Viterbi start. Observations: weighted mean of the neighbours'
    exact positions within WIN m of the Viterbi bin at each frame; weighted least squares on (d, y), one reweighting
    pass dropping residuals > 3 x MAD. Returns positions (m) at times tt."""
    v = G["prof"][t]
    # distance-vs-time under the speed profile from the Viterbi start, on a fine grid
    tg = np.arange(0, tt[-1] + 0.02, 0.02)
    d = np.zeros(len(tg))
    p = pos[0]
    for i in range(1, len(tg)):
        step = v[min(max(int(p / P["BIN"]), 0), len(v) - 1)] * 0.02
        d[i] = d[i - 1] + step
        p += step
    dt_obs = np.interp(times, tg, d)
    y, wy, dd = [], [], []
    for i in range(len(times)):
        m = ii == i
        if not m.any():
            continue
        pm = nf[i, jj[m]] * L
        wm = w[i, jj[m]]
        near = np.abs(pm - pos[i]) < P["WIN"]
        if near.sum() == 0 or wm[near].sum() <= 0:
            continue
        y.append((pm[near] * wm[near]).sum() / wm[near].sum())
        wy.append(wm[near].sum())
        dd.append(dt_obs[i])
    if len(y) < 3:
        return np.interp(tt, times, pos, right=pos[-1] + v[min(int(pos[-1] / P["BIN"]), len(v) - 1)] * (tt[-1] - times[-1]))
    y, wy, dd = map(np.asarray, (y, wy, dd))
    for _ in range(2):
        A = np.c_[np.ones_like(dd), dd] * np.sqrt(wy)[:, None]
        a, s_ = np.linalg.lstsq(A, y * np.sqrt(wy), rcond=None)[0]
        r = y - (a + s_ * dd)
        mad = np.median(np.abs(r)) + 1e-6
        keep = np.abs(r) < 3 * 1.4826 * mad + 1.0
        if keep.all():
            break
        y, wy, dd = y[keep], wy[keep], dd[keep]
        if len(y) < 3:
            break
    s_ = float(np.clip(s_, 0.7, 1.3))
    return a + s_ * np.interp(tt, tg, d)


def lap_dedup(w, nt, nf, nl):
    """Zero all but the max-weight neighbour in each (frame, reference lap, LAPBIN bin); unknown laps (< 0) untouched."""
    ii, jj = np.nonzero((nl >= 0) & (w > 0))
    if not len(ii):
        return w
    b = np.floor(nf[ii, jj] * G["Lk"][nt[ii, jj]] / P["LAPBIN"]).astype(np.int64)
    key = (ii.astype(np.int64) << 36) | (nl[ii, jj].astype(np.int64) << 13) | b  # lap code < 2^23, bins < 2^13
    o = np.lexsort((-w[ii, jj], key))
    ks = key[o]
    drop = o[np.r_[False, ks[1:] == ks[:-1]]]
    w = w.copy()
    w[ii[drop], jj[drop]] = 0
    return w / w.sum(1, keepdims=True)


def decode_clip(c):
    lo, hi = G["off"][c], G["off"][c + 1]
    nt, nf, ns = G["nt"][lo:hi], G["nf"][lo:hi], G["ns"][lo:hi].astype(np.float64)
    times = G["fidx"][lo:hi] / 50.0
    T = G["nframes"][c] / 50.0
    if "rr" in G:
        ns = ns + P["RRG"] * np.log1p(G["rr"][lo:hi].astype(np.float64)) / P["BETA"]
        if P["RRONLY"]:
            nt = np.where(G["rrv"][lo:hi, None] & ~G["rrc"][lo:hi], -1, nt)
    w = np.exp(P["BETA"] * (ns - ns.max(1, keepdims=True)))
    w[nt < 0] = 0
    w /= w.sum(1, keepdims=True)
    if P["LAPDEDUP"]:
        w = lap_dedup(w, nt, nf, G["nl"][lo:hi])
    mass = {k: w[nt == k].sum() / len(w) for k in np.unique(nt[nt >= 0])}
    cands = sorted([k for k, m in mass.items() if m >= P["MIN_MASS"]], key=lambda k: -mass[k])[:P["MAX_TRACKS"]]
    out = {}
    for k in cands:
        t = TRACKS[k]
        fr, xy, L = G["maps"][t]
        nb = int(np.ceil(L / P["BIN"]))
        dens = np.zeros((len(times), nb))
        sel = nt == k
        ii, jj = np.nonzero(sel)
        cb = nf[ii, jj] * L / P["BIN"]
        R = int(np.ceil(3 * P["SIG"]))
        for o in range(-R, R + 1):
            bb = np.floor(cb).astype(int) + o
            ok = (bb >= 0) & (bb < nb)
            kern = np.exp(-0.5 * ((bb + 0.5 - cb) / P["SIG"]) ** 2) / (np.sqrt(2 * np.pi) * P["SIG"])
            np.add.at(dens, (ii[ok], bb[ok]), w[ii[ok], jj[ok]] * kern[ok])
        le = np.log(P["EPS"] / G["B_all"] + (1 - P["EPS"]) * dens)
        ll, path, g0 = decode_track(le, times, t)
        pos = (path + 0.5) * P["BIN"]
        tt = np.r_[times, T] if T > times[-1] else times
        v_end = G["prof"][t][min(path[-1], nb - 1)]
        pv = np.r_[pos, pos[-1] + v_end * (T - times[-1])] if T > times[-1] else pos
        pv = np.maximum.accumulate(np.clip(pv, 0, L))
        if P["REFINE"]:  # 1: refined trajectory for everything; 2: refined for the path only (fs/fe from Viterbi)
            pr = np.maximum.accumulate(np.clip(refine(pos, times, tt, ii, jj, nf, w, L, t), 0, L))
            pp = pr if P["REFINE"] == 1 else pv
        else:
            pr = pp = pv
        fs, fe = pp[0] / L, np.interp(T, tt, pp) / L
        f6 = np.interp(QS * T, tt, pr) / L
        centres = (np.arange(nb) + 0.5) * P["BIN"]
        m0 = (g0 * centres).sum()
        sd0 = np.sqrt((g0 * (centres - m0) ** 2).sum())
        out[k] = dict(ll=ll, fs=fs, fe=fe, f6=f6, fs_sd_m=sd0, span_m=(fe - fs) * L)
        if G.get('TRAJ'):  # chain decoding (src/chain_a1.py)
            out[k].update(tt=tt, pp=pp, pr=pr, L=L)
    return c, out


def main():
    E, DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    desc = sys.argv[4] if len(sys.argv) > 4 else "emb"
    workers = int(sys.argv[5]) if len(sys.argv) > 5 else 11
    for kv in sys.argv[6:]:
        k, v = kv.split("=")
        P[k] = type(P[k])(v)
    print("params", P, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    z = np.load(E / "a1_frames.npz")
    kn = np.load(E / f"a1_knn_{desc}.npz")
    G.update(off=z["offsets"], fidx=z["frame_idx"], nframes=z["n_frames"], nt=kn["nbr_track"], nf=kn["nbr_frac"],
             ns=kn["nbr_sim"])
    ids, split, cfold = z["clip_ids"], z["split"], kn["clip_fold"]
    maps = load_maps(DATA)
    seen = sorted({TRACKS[k] for k in np.unique(z["frame_track"]) if k >= 0})
    G["maps"], G["prof"] = maps, speed_profiles(DATA, maps, seen)
    if P["LAPDEDUP"]:
        G["nl"] = np.load(os.environ["A1_LAPFILE"])["nbr_lap"]
        G["Lk"] = np.array([maps[t][2] for t in TRACKS])
        assert G["nl"].shape == G["nt"].shape and P["LAPBIN"] >= 2.0
    if P["RRG"] or P["RRONLY"]:
        rr = np.load(os.environ["A1_RRFILE"])
        G.update(rr=rr["inl"], rrc=rr["cand"], rrv=rr["ver"])
        assert G["rr"].shape == G["nt"].shape
    G["B_all"] = sum(int(np.ceil(maps[t][2] / P["BIN"])) for t in seen)
    print(f"{len(ids)} clips, seen tracks {len(seen)}, B_all {G['B_all']}, {time.time() - t0:.0f}s", flush=True)

    res = {}
    with get_context("fork").Pool(workers) as pool:  # workers inherit G
        for i, (c, out) in enumerate(pool.imap_unordered(decode_clip, range(len(ids)), chunksize=16)):
            res[c] = out
            if i % 5000 == 0:
                print(f"  decoded {i}/{len(ids)} {time.time() - t0:.0f}s", flush=True)

    rows = []
    for c in range(len(ids)):
        out = res[c]
        r = dict(clip_id=ids[c], fold=int(cfold[c]))
        lls = np.array([out[k]["ll"] if k in out else -np.inf for k in range(len(TRACKS))])
        if np.isfinite(lls).any():
            p = np.exp((lls - lls.max()) / P["TEMP"])
            p /= p.sum()
        else:
            p = np.zeros(len(TRACKS))
        for k, t in enumerate(TRACKS):
            r[f"p_{t}"] = p[k]
            r[f"fs_{t}"] = out[k]["fs"] if k in out else np.nan
            r[f"fe_{t}"] = out[k]["fe"] if k in out else np.nan
        top = int(np.argmax(p)) if p.sum() > 0 else None
        if top is not None and top in out:
            o = out[top]
            r.update(track=TRACKS[top], fraction_start=o["fs"], fraction_end=o["fe"], fs_sd_m=o["fs_sd_m"],
                     span_sd_m=0.03 * o["span_m"] + 3.0, **{f"f{int(q * 100)}": f for q, f in zip(QS, o["f6"])})
            fr, xy, L = maps[TRACKS[top]]
            for j, f in enumerate(o["f6"]):
                r[f"x{j + 1}"], r[f"y{j + 1}"] = np.interp(f, fr, xy[:, 0]), np.interp(f, fr, xy[:, 1])
        rows.append(r)
    df = pd.DataFrame(rows).set_index("clip_id")
    print(f"assembled {len(df)} rows, {time.time() - t0:.0f}s; clips without any candidate: "
          f"{df.track.isna().sum()}", flush=True)

    # evaluation on OOF folds and holdout
    tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
    tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m"])
    L = {t: maps[t][2] for t in TRACKS}
    for name, mask in (("oof", (df.fold >= 0) & (df.fold <= 4)), ("holdout", df.fold == -1)):
        d = df[mask].copy()
        d.to_parquet(OUT / f"{name}.parquet")
        if name == "holdout":
            print("holdout predictions saved (not scored here; frozen until final selection)", flush=True)
            continue
        tp = {}
        tg = tel[tel.clip_id.isin(d.index)]
        for cid, g in tg.groupby("clip_id"):
            full = g[["x_m", "y_m"]].to_numpy()
            tt = g.t_s.to_numpy()
            T = tr.at[cid, "duration_s"]
            tp[cid] = (np.c_[np.interp(QS * T, tt, full[:, 0]), np.interp(QS * T, tt, full[:, 1])], full)
        pred = d.copy()
        pred["track"] = pred.track.fillna("none")
        for col in ["fraction_start", "fraction_end"] + [f"{a}{j}" for j in range(1, 7) for a in "xy"]:
            pred[col] = pred[col].fillna(0.0)
        s, per = score(pred, tr, L, tp)
        per["fold"] = d.fold
        per.to_csv(OUT / f"eval_{name}.csv")
        okm = per.ok
        print(f"[{name}] score {s:.4f} | track acc {okm.mean():.4f} | on correct track: start err median "
              f"{per.e_start[okm].median():.1f} m p90 {per.e_start[okm].quantile(.9):.1f} m; span err median "
              f"{per.e_span[okm].median():.1f} m; path err median {per.e_path[okm].median():.4f}; "
              f"s_start {per.s_start[okm].mean():.3f} s_span {per.s_span[okm].mean():.3f} "
              f"s_path {per.s_path[okm].mean():.3f}", flush=True)
        fs_ = per.groupby("fold").score.mean()
        print("  per fold:", fs_.round(4).to_dict(), f"mean {fs_.mean():.4f} +- {fs_.std() / np.sqrt(len(fs_)):.4f}")
        pt = per.groupby("track").agg(n=("score", "size"), score=("score", "mean"), acc=("ok", "mean"),
                                      start_med=("e_start", "median"))
        print(pt.round(3).to_string(), flush=True)
    d = df[df.fold == 99].copy()
    d.to_parquet(OUT / "test.parquet")
    sub = d[["track", "fraction_start", "fraction_end"] + [f"{a}{j}" for j in range(1, 7) for a in "xy"]].copy()
    print(f"test clips with no seen-track candidate (fallback needed): {int(sub.track.isna().sum())}", flush=True)
    sub["track"] = sub.track.fillna("2025_las_vegas")  # placeholder; open-set handling is A4 / Track B
    sub = sub.fillna(0.0)
    if not len(sub):
        print("no test clips in this run; submission not written", flush=True)
        return
    warns = write(sub.reset_index(), pd.read_csv(DATA / "sample_submission.csv"), OUT / "submission.csv")
    print("submission warnings:", warns, flush=True)
    print(f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
