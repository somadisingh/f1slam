"""Pseudo-label kNN self-refinement on top of whole-drive matching (src/drive_match.py, REFINE=1 R_SD=15).

1. Drive placements (fs, f25..f75, fe per clip, circuit fixed) come from drive_match.run_pool.
2. Every 5 fps frame of every clip gets a pseudo lap position from its clip's current trajectory (interpolated in
   audio distance between the knots). Each clip is re-localised among the OTHER clips' frames of the same circuit
   (kNN K=32 computed once, the neighbours do not depend on the labels) with a Viterbi decode over 5 m bins in a frame
   rotated so that the clip sits away from the lap seam. Speed prior: 'phys' = map speed profile as in
   src/pseudo_refine.py, 'audio' = the clip's own audio distance (scaled by the drive-estimated scale).
   Path modes: 'vit' = Viterbi positions, 'fit' = robust fit pos = a + s*D(t) on the audio distance shape
   (fs, fe from the fit, f25..f75 = 0.7 fit + 0.3 Viterbi).
3. Rounds and blends final = w*refined + (1-w)*drive are scored on the two simulated triples (truth only for scoring).
If the best sim variant beats the drive baseline by GATE, the same variant is run on the test pool.
Usage: env/bin/python -u -I src/drive_refine.py <data_dir> <bundle_dir> <speed_dir> <out_dir>
env (lists may use ':' instead of ',' for sbatch --export): VARIANTS (comma list name), GATE, BASE (published sim score), SIM_ONLY, TEST_REF (drive_ref15 drive_test.csv),
     CAPS (sim: comma list of max start moves in metres, 0 = no cap; a clip moving further keeps its drive row),
     CAP (test), BEST (test: force "variant,rounds,w" instead of the best sim one)
"""
import os
import sys
import pickle
import time
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("REFINE", "1")
os.environ.setdefault("R_SD", "15")
os.environ["MODE"] = "none"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import a1_hmm  # noqa: E402
import drive_match as dm  # noqa: E402
from geo_match import PHYS  # noqa: E402
from metric import score  # noqa: E402
from speed_from_map import curvature, profile, resample  # noqa: E402

DATA, BD, SD, OUT = dm.DATA, dm.BD, dm.SD, dm.OUT
QS, TRIPLES, UNSEEN, L, E = dm.QS, dm.TRIPLES, dm.UNSEEN, dm.L, dm.E
BIN, K, BETA, SIG, EPS, S0 = 5.0, 32, 50.0, 1.5, 0.1, 0.6
MARG = 300.0
TRK = list(dm.TRACKS)
BASE = float(os.environ.get("BASE", 0.8846))
GATE = float(os.environ.get("GATE", 0.003))
CAPS = [float(x) for x in os.environ.get("CAPS", "0").replace(":", ",").split(",")]
CAP = float(os.environ.get("CAP", "0"))
W = int(os.environ.get("WORKERS", 16))
torch.set_num_threads(W)

# name: (speed prior, cv, path mode)
VARIANTS = {
    "phys_vit": ("phys", 0.12, "vit"),
    "phys_fit": ("phys", 0.12, "fit"),
    "aud06_vit": ("audio", 0.06, "vit"),
    "aud06_fit": ("audio", 0.06, "fit"),
    "aud12_fit": ("audio", 0.12, "fit"),
}
SEL = os.environ.get("VARIANTS", ",".join(VARIANTS)).replace(":", ",").split(",")

PROF = {}
for t in TRK:
    xy, Lt = resample(DATA, t)
    v = profile(curvature(xy)[0], PHYS)
    nb = int(np.ceil(Lt / BIN))
    PROF[t] = np.r_[v, np.full(max(0, nb - len(v)), v[-1])][:nb]

CIDX = {c: i for i, c in enumerate(E["clip_ids"])}
G = {}


def wdiff(d):
    return (d + 0.5) % 1.0 - 0.5


# ---------------- trajectories
def knots(c, o):
    """distance knots (m of audio distance) and unwrapped absolute position knots (m) of a drive row."""
    Lc = L[o["track"]]
    T = dm.n_fr[c] / 50.0
    tt, D, _ = dm.dist_fn(c)
    kd = np.interp(np.r_[0.0, QS * T, T], tt, D)
    f = np.r_[o["fs"], np.asarray(o["f6"]), o["fe"]]
    f = np.unwrap(f * 2 * np.pi) / (2 * np.pi)
    return kd, f * Lc


def build(rows):
    """Frame table of the clips of rows (in order)."""
    clips = list(rows)
    idx = np.array([CIDX[c] for c in clips])
    eo = E["offsets"]
    lens = eo[idx + 1] - eo[idx]
    off = np.r_[0, np.cumsum(lens)]
    sel = np.concatenate([np.arange(eo[i], eo[i + 1]) for i in idx])
    X = E["emb"][sel].astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    trk = np.array([rows[c]["track"] for c in clips])
    fclip = np.repeat(np.arange(len(clips)), lens)
    fidx = E["frame_idx"][sel]
    # kNN among other clips' frames of the same circuit
    nbr = np.zeros((len(sel), K), np.int64)
    nsim = np.zeros((len(sel), K), np.float32)
    ftr = trk[fclip]
    for t in np.unique(trk):
        r = np.where(ftr == t)[0]
        Xr = torch.from_numpy(X[r])
        fc = torch.from_numpy(fclip[r])
        for b in range(0, len(r), 2048):
            S = Xr[b:b + 2048] @ Xr.T
            S[fc[b:b + 2048][:, None] == fc[None]] = -2.0
            s, j = S.topk(K, dim=1)
            nbr[r[b:b + 2048]] = r[j.numpy()]
            nsim[r[b:b + 2048]] = s.numpy()
    return dict(clips=clips, off=off, fidx=fidx, fclip=fclip, trk=trk, nbr=nbr, nsim=nsim)


def pseudo(F, traj):
    """Per-frame pseudo fraction (m position / L) from the clip trajectories {clip: (kd, P knots, track)}."""
    pf = np.empty(len(F["fidx"]), np.float64)
    for k, c in enumerate(F["clips"]):
        kd, P, t = traj[c]
        tt, D, _ = dm.dist_fn(c)
        lo, hi = F["off"][k], F["off"][k + 1]
        pos = np.interp(np.interp(F["fidx"][lo:hi] / 50.0, tt, D), kd, P)
        pf[lo:hi] = (pos % L[t]) / L[t]
    return pf


# ---------------- decode
def vit_audio(le, mus, cv):
    n, nb = le.shape
    vit = le[0].copy()
    bps = []
    for i in range(1, n):
        mu = mus[i]
        sd = cv * mu + S0
        Dm = int(np.ceil(mu + 4 * sd))
        d = np.arange(Dm + 1)
        lt = -0.5 * ((d - mu) / sd) ** 2
        lt -= np.logaddexp.reduce(lt)
        V = np.full((Dm + 1, nb), -np.inf)
        for dd in d:
            V[dd, dd:] = vit[:nb - dd] + lt[dd]
        bp = V.argmax(0)
        vit = V[bp, np.arange(nb)] + le[i]
        bps.append(bp)
    b = int(vit.argmax())
    path = [b]
    for bp in reversed(bps):
        b = b - int(bp[b])
        path.append(b)
    return np.array(path[::-1])


def robust_fit(x, y):
    a, s = y[0], 1.0
    for _ in range(3):
        A = np.c_[np.ones_like(x), x]
        a, s = np.linalg.lstsq(A, y, rcond=None)[0]
        r = y - (a + s * x)
        mad = np.median(np.abs(r)) + 1e-6
        keep = np.abs(r) < 3 * 1.4826 * mad + 1.0
        if keep.all() or keep.sum() < 4:
            break
        x, y = x[keep], y[keep]
    return a, float(np.clip(s, 0.9, 1.1))


def decode(k):
    F = G["F"]
    c, t = F["clips"][k], F["trk"][k]
    speed, cv, pmode = G["var"]
    Lc = L[t]
    nb = int(np.ceil(Lc / BIN))
    lo, hi = F["off"][k], F["off"][k + 1]
    times = F["fidx"][lo:hi] / 50.0
    T = dm.n_fr[c] / 50.0
    kd, Pk, _ = G["traj"][c]
    r = (Pk[0] - MARG) % Lc
    ns = F["nsim"][lo:hi].astype(np.float64)
    nf = G["pf"][F["nbr"][lo:hi]]
    w = np.exp(BETA * (ns - ns.max(1, keepdims=True)))
    w /= w.sum(1, keepdims=True)
    cb = ((nf * Lc - r) % Lc) / BIN
    ii = np.repeat(np.arange(len(times)), K)
    cbf, wf = cb.ravel(), w.ravel()
    dens = np.zeros((len(times), nb))
    R = int(np.ceil(3 * SIG))
    for o in range(-R, R + 1):
        bb = np.floor(cbf).astype(int) + o
        ok = (bb >= 0) & (bb < nb)
        kern = np.exp(-0.5 * ((bb + 0.5 - cbf) / SIG) ** 2) / (np.sqrt(2 * np.pi) * SIG)
        np.add.at(dens, (ii[ok], bb[ok]), wf[ok] * kern[ok])
    le = np.log(EPS / G["B_all"][k] + (1 - EPS) * dens)
    tt, D, _ = dm.dist_fn(c)
    Dt = np.interp(times, tt, D)
    DT = D[-1] if T >= tt[-1] else float(np.interp(T, tt, D))
    scale = (Pk[-1] - Pk[0]) / max(kd[-1], 1.0)
    prof = np.roll(PROF[t], -int(round(r / BIN)))
    if speed == "phys":
        a1_hmm.G["prof"] = {t: prof}
        a1_hmm.G["maps"] = {t: (None, None, Lc)}
        _, path, _ = a1_hmm.decode_track(le, times, t)
    else:
        mus = np.r_[0.0, np.diff(Dt)] * scale / BIN
        path = vit_audio(le, mus, cv)
    pos = (path + 0.5) * BIN
    # extension to t = 0 and t = T
    if speed == "phys":
        ext0, ext1 = 0.0, prof[min(path[-1], len(prof) - 1)] * max(T - times[-1], 0)
    else:
        ext0, ext1 = -scale * Dt[0], scale * (DT - Dt[-1])
    tk = np.r_[0.0, times, max(T, times[-1])]
    pv = np.maximum.accumulate(np.clip(np.r_[pos[0] + ext0, pos, pos[-1] + ext1], 0, Lc))
    qs_t = QS * T
    vit6 = np.interp(qs_t, tk, pv)
    fs, fe, f6 = pv[0], pv[-1], vit6
    if pmode == "fit" and len(times) >= 4:
        a, s = robust_fit(Dt, pos)
        fit = lambda tq: a + s * np.interp(tq, tt, D)  # noqa: E731
        fs, fe, f6 = fit(0.0), fit(T), 0.7 * fit(qs_t) + 0.3 * vit6
    P = np.r_[fs, f6, fe] + r
    P = np.maximum.accumulate(P)
    return c, (kd, P, t)


def run_round(F, traj, var):
    G.update(F=F, traj=traj, var=var, pf=pseudo(F, traj))
    nbs = {t: sum(int(np.ceil(L[x] / BIN)) for x in set(F["trk"])) for t in set(F["trk"])}
    G["B_all"] = [nbs[t] for t in F["trk"]]
    with get_context("fork").Pool(W) as pool:
        res = dict(pool.imap_unordered(decode, range(len(F["clips"])), chunksize=8))
    return res


# ---------------- scoring
def rows_from_traj(traj):
    rows = {}
    for c, (kd, P, t) in traj.items():
        f = (P % L[t]) / L[t]
        rows[c] = dict(track=t, fs=f[0], fe=f[-1], f6=f[1:7])
    return rows


def blend(drive, ref, w, cap=0.0):
    rows = {}
    for c, d in drive.items():
        r = ref[c]
        if cap > 0 and abs(wdiff(r["fs"] - d["fs"])) * L[d["track"]] > cap:
            rows[c] = dict(track=d["track"], fs=d["fs"], fe=d["fe"], f6=np.asarray(d["f6"]))
            continue
        mix = lambda a, b: (a + w * wdiff(b - a)) % 1.0  # noqa: E731
        rows[c] = dict(track=d["track"], fs=mix(d["fs"], r["fs"]), fe=mix(d["fe"], r["fe"]),
                       f6=mix(np.asarray(d["f6"]), np.asarray(r["f6"])))
    return rows


def sim_inputs():
    tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m"])
    tp_all = {}
    for cid, g in tel.groupby("clip_id"):
        tp_all[cid] = (g.t_s.to_numpy(), g[["x_m", "y_m"]].to_numpy())
    return dm.tr, tp_all


def score_rows(rows, tr, tp_all):
    pred = dm.to_df(rows)
    tp = {}
    for cid in pred.index:
        tt, full = tp_all[cid]
        T = tr.at[cid, "duration_s"]
        tp[cid] = (np.c_[np.interp(QS * T, tt, full[:, 0]), np.interp(QS * T, tt, full[:, 1])], full)
    return score(pred, tr, L, tp)


def summarize(label, pers, scs):
    per = pd.concat(pers)
    ok = per.ok
    pt = per.groupby("track")[["s_start", "s_span", "s_path", "score"]].mean()
    print(f"[{label}] sim {np.mean(scs):.4f} (triples {scs[0]:.4f}/{scs[1]:.4f}; track-wtd {pt.score.mean():.4f}) "
          f"s_start {pt.s_start.mean():.3f} s_span {pt.s_span.mean():.3f} s_path {pt.s_path.mean():.3f} | "
          f"e_start med {per.e_start[ok].median():.1f} e_span med {per.e_span[ok].median():.1f} "
          f"acc {ok.mean():.3f}", flush=True)
    return np.mean(scs)


REFS = {}


def main():
    t0 = time.time()
    tr, tp_all = sim_inputs()
    drive, Fs = [], []
    for gi, tri in enumerate(TRIPLES):
        ids = [c for c in E["clip_ids"] if c in tr.index and tr.at[c, "track"] in tri]
        groups = pd.read_csv(BD / f"sim_groups_{gi}.csv").set_index("clip_id").group
        rows, info, fits = dm.run_pool(ids, tri, groups, tr)
        drive.append(rows)
        print(f"drive placement triple {gi}: {len(rows)} clips {time.time() - t0:.0f}s", flush=True)
    pickle.dump(drive, open(OUT / "sim_drive_rows.pkl", "wb"))
    res = {}
    # baseline
    pers, scs = [], []
    for gi in range(2):
        s, per = score_rows(drive[gi], tr, tp_all)
        pers.append(per)
        scs.append(s)
    base = summarize("drive baseline", pers, scs)
    for gi in range(2):  # cross-check against the stored per-clip scores
        ref = pd.read_parquet(Path(os.environ.get("REF_DIR", "/scratch/pa2753/f1/preds/drive_ref15")) / f"sim_per_drive_{gi}.parquet")
        print(f"  stored score triple {gi}: {ref.groupby('track').score.mean().mean():.4f}", flush=True)
    if abs(base - BASE) > 0.002 and not os.environ.get("NO_BASE_CHECK"):
        print(f"baseline {base:.4f} does not reproduce {BASE}; stop", flush=True)
        return
    Fsim = [build(drive[gi]) for gi in range(2)]
    print(f"kNN done {time.time() - t0:.0f}s", flush=True)
    best = (base, None)
    outs = {}
    for vn in SEL:
        var = VARIANTS[vn]
        trajs = [{c: knots(c, o) + (o["track"],) for c, o in drive[gi].items()} for gi in range(2)]
        trajs = [{c: (a, b, t) for c, (a, b, t) in tj.items()} for tj in trajs]
        for rnd in (1, 2):
            refs = []
            for gi in range(2):
                new = run_round(Fsim[gi], trajs[gi], var)
                trajs[gi] = {c: new[c] for c in Fsim[gi]["clips"]}
                refs.append(rows_from_traj(trajs[gi]))
            REFS[(vn, rnd)] = refs
            for w in (1.0, 0.5):
                for cap in CAPS:
                    pers, scs = [], []
                    for gi in range(2):
                        s, per = score_rows(blend(drive[gi], refs[gi], w, cap), tr, tp_all)
                        pers.append(per)
                        scs.append(s)
                    nmv = sum(abs(wdiff(refs[gi][c]["fs"] - d["fs"])) * L[d["track"]] > cap
                              for gi in range(2) for c, d in drive[gi].items()) if cap > 0 else 0
                    sc = summarize(f"{vn} r{rnd} w{w} cap{cap:g} (kept {nmv})", pers, scs)
                    outs[(vn, rnd, w, cap)] = sc
                    if sc > best[0]:
                        best = (sc, (vn, rnd, w))
            print(f"  ({time.time() - t0:.0f}s)", flush=True)
    print("best", best, "gain over drive", best[0] - base, flush=True)
    pickle.dump(outs, open(OUT / "sim_variant_scores.pkl", "wb"))
    if os.environ.get("SAVE_REFS"):  # refined sim rows per (variant, round), for a stacker trained on the sim
        pickle.dump(REFS, open(OUT / "sim_refined_rows.pkl", "wb"))
    if os.environ.get("SIM_ONLY") or best[1] is None or best[0] - BASE < GATE:
        print("gate not passed or SIM_ONLY; no test run", flush=True)
        return
    vn, rnd, w = best[1]
    if os.environ.get("BEST"):
        vn, rnd, w = os.environ["BEST"].replace(":", ",").split(",")
        rnd, w = int(rnd), float(w)
    print(f"gate passed: running test with {best[1]}", flush=True)
    ids = [c for c, s in zip(E["clip_ids"], E["split"]) if s == 1]
    groups = pd.read_csv(BD / "unseen_groups.csv").set_index("clip_id").group
    rows, info, fits = dm.run_pool(ids, UNSEEN, groups)
    ref15 = pd.read_csv(os.environ.get("TEST_REF", "/scratch/pa2753/f1/preds/drive_ref15/drive_test.csv"), index_col="clip_id")
    dtest = dm.to_df(rows)
    cols = list(ref15.columns)
    d = dtest.reindex(ref15.index)[cols]
    print("test drive rows vs drive_ref15: track equal", (d.track == ref15.track).mean(),
          "max |dxy|", float(np.abs(d.drop(columns="track").to_numpy() - ref15.drop(columns="track").to_numpy()).max()), flush=True)
    F = build(rows)
    traj = {c: knots(c, o) + (o["track"],) for c, o in rows.items()}
    var = VARIANTS[vn]
    for _ in range(rnd):
        new = run_round(F, traj, var)
        traj = {c: new[c] for c in F["clips"]}
    out = dm.to_df(blend(rows, rows_from_traj(traj), w, CAP)).reindex(ref15.index)[cols]
    print(f"test variant {vn} r{rnd} w{w} cap {CAP:g}", flush=True)
    out.index.name = "clip_id"
    out.to_csv(OUT / "drive_test.csv")
    print(f"wrote {OUT / 'drive_test.csv'} {out.shape}", flush=True)


if __name__ == "__main__":
    main()
