"""Probe 3: metric fine alignment by zoom zero-crossing against same-car laps.

Query clip q (train, fold 0), coarse init = truth + N(0, 6 m) offset, scale N(1, 2 %). Lap selection + coarse position:
top-K laps by thumbnail affinity (cached gray 96x24 NCC, as align_probe2). Fine: for NK query frames spread over the clip,
and each selected lap, ORB keypoints on the scenery band (full-res band downscaled x0.5) of the query frame and of the
lap's frames within +-WIN m of the coarse position; partial-affine RANSAC -> zoom s_j. log s is ~linear in the position
difference near 0 -> zero crossing = query position on that lap (sub-frame). Per query frame: median over laps.
Clip: robust line fit est(k) = a + b * D(k) (D = telemetry distance shape here) -> start/end errors.
usage: python align_probe3.py <data> <folds.csv> <tracks> <n_query> <thumb cache> <out.csv>
env K (5), NK (8), WIN (12)
"""
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd

DATA, FOLDS, TRACKS, NQ, CACHE, OUT = Path(sys.argv[1]), sys.argv[2], sys.argv[3].split(","), int(sys.argv[4]), Path(sys.argv[5]), sys.argv[6]
K, NK, WIN = int(os.environ.get("K", 5)), int(os.environ.get("NK", 8)), float(os.environ.get("WIN", 12))
BAND, CX, CY = 0.46, 960 * 0.5, 540 * 0.5
DLc = np.arange(-30, 30.01, 0.5)
BSc = np.round(np.arange(0.96, 1.0401, 0.005), 4)
cv2.setNumThreads(1)


def frames(cid, idx):
    """Full-res band (downscaled x0.5, gray) for frame indices idx."""
    want = set(int(i) for i in idx)
    out = {}
    c = av.open(str(DATA / "train" / f"{cid}.mp4"))
    s = c.streams.video[0]
    s.thread_type = "AUTO"
    for i, fr in enumerate(c.decode(s)):
        if i in want:
            g = fr.to_ndarray(format="gray")
            b = g[: int(BAND * g.shape[0])]
            out[i] = cv2.resize(b, (b.shape[1] // 2, b.shape[0] // 2), interpolation=cv2.INTER_AREA)
        if i > max(want):
            break
    c.close()
    return out


ORB = None


def feats(img):
    global ORB
    if ORB is None:
        ORB = cv2.ORB_create(nfeatures=2500, scaleFactor=1.2, nlevels=8, fastThreshold=10)
    kp, de = ORB.detectAndCompute(img, None)
    return np.array([k.pt for k in kp], np.float32), de


def zoom(fa, fb):
    (pa, da), (pb, db) = fa, fb
    if da is None or db is None or len(da) < 20 or len(db) < 20:
        return np.nan, 0
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    m = bf.knnMatch(da, db, k=2)
    good = [a for a, b in (x for x in m if len(x) == 2) if a.distance < 0.8 * b.distance]
    if len(good) < 15:
        return np.nan, len(good)
    A = pa[[g.queryIdx for g in good]]
    B = pb[[g.trainIdx for g in good]]
    M, inl = cv2.estimateAffinePartial2D(A, B, method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=2000)
    if M is None or inl is None or inl.sum() < 12:
        return np.nan, 0 if inl is None else int(inl.sum())
    return float(np.log(np.sqrt(M[0, 0] ** 2 + M[1, 0] ** 2))), int(inl.sum())


def job(args):
    """One query: returns per (k, lap) position estimates."""
    q, kq, p_coarse_k, laps = args  # laps: list of (cid, positions array pcm)
    fq = frames(q, kq)
    Fq = {k: feats(fq[k]) for k in kq if k in fq}
    res = []
    for cid, pcm in laps:
        need = {}
        for k, pk in zip(kq, p_coarse_k):
            j = np.where(np.abs(pcm - pk) < WIN)[0]
            if len(j) >= 3:
                need[k] = j
        if not need:
            continue
        allj = np.unique(np.concatenate(list(need.values())))
        fc = frames(cid, allj)
        Fc = {}
        for k, j in need.items():
            if k not in Fq:
                continue
            zs = []
            for jj in j:
                if jj not in fc:
                    continue
                if jj not in Fc:
                    Fc[jj] = feats(fc[jj])
                z, ni = zoom(Fq[k], Fc[jj])
                if np.isfinite(z):
                    zs.append((pcm[jj], z, ni))
            if len(zs) < 3:
                continue
            a = np.array(zs)
            # robust linear fit z = c0 + c1 * (pos - pk); zero crossing
            pk = p_coarse_k[list(kq).index(k)]
            x, y, w = a[:, 0] - pk, a[:, 1], np.sqrt(a[:, 2])
            for _ in range(3):
                c1, c0 = np.polyfit(x, y, 1, w=w)
                r = y - (c0 + c1 * x)
                w = np.sqrt(a[:, 2]) / np.maximum(1, np.abs(r) / (1.5 * np.median(np.abs(r)) + 1e-4))
            if c1 <= 0:  # zoom must grow when the lap frame is further ahead
                continue
            x0 = -c0 / c1
            if abs(x0) > WIN:
                continue
            res.append((k, cid, pk + x0, c1, len(zs)))
    return q, res


tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
fo = pd.read_csv(FOLDS).set_index("clip_id")
tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "speed_mps", "track_fraction"])
sys.path.insert(0, str(Path(FOLDS).resolve().parents[1] / "src"))
from speed_from_map import resample  # noqa: E402

rng = np.random.default_rng(0)
rows = []
for t in TRACKS:
    L = resample(DATA, t)[1]
    ids = tr.index[tr.track == t]
    P = {}
    for cid, gg in tel[tel.clip_id.isin(ids)].groupby("clip_id"):
        f = np.unwrap(gg.track_fraction.to_numpy() * 2 * np.pi) / (2 * np.pi)
        P[cid] = (f * L, np.r_[0, np.cumsum(gg.speed_mps.to_numpy()[:-1]) * 0.02])
    X = {c: np.load(CACHE / f"{c}_gray_96x24.npy") for c in ids if (CACHE / f"{c}_gray_96x24.npy").exists()}
    lap = fo.lap_id.reindex(ids).astype(str)
    q_ids = rng.choice([c for c in ids if c in X and fo.at[c, "fold"] == 0], NQ, replace=False)
    jobs, meta = [], {}
    for q in q_ids:
        pq, dq = P[q]
        xq = X[q].astype(np.float32)
        n = min(len(xq), len(pq))
        off, sc = rng.normal(0, 6), 1 + rng.normal(0, 0.02)
        p0 = pq[0] + off
        ks = np.arange(0, n, 2)
        pos = p0 + DLc[:, None, None] + (sc * BSc)[None, :, None] * dq[ks][None, None, :]
        lo, hi = pos.min() - 5, pos.max() + 5
        cand = []
        for c in X:
            if lap[c] == lap[q] or c not in P:
                continue
            pc = P[c][0]
            m = min(len(pc), len(X[c]))
            pcm = pc[:m] + L * np.round((p0 - pc[:m]) / L)
            inw = (pcm > lo) & (pcm < hi)
            if inw.sum() < 20:
                continue
            j = np.where(inw)[0]
            pj = pcm[j]
            if np.any(np.diff(pj) <= 0):
                continue
            S = xq[ks] @ X[c][j].astype(np.float32).T
            val = np.full(pos.shape, np.nan)
            for ki in range(len(ks)):
                pk = pos[:, :, ki]
                val[:, :, ki] = np.where((pk >= pj[0]) & (pk <= pj[-1]), np.interp(pk, pj, S[ki]), np.nan)
            cov = np.isfinite(val).mean(-1)
            if cov.max() < 0.5:
                continue
            sl = np.where(cov >= 0.5, np.nanmean(val, -1), np.nan)
            cand.append((np.nanmax(sl), c, np.nan_to_num(sl, nan=np.nanmin(sl)), pcm))
        cand.sort(key=lambda x: -x[0])
        sel = cand[:max(K, 10)]
        surf = np.mean([s for _, _, s, _ in sel], 0)
        i, jb = np.unravel_index(surf.argmax(), surf.shape)
        a0, b0 = p0 + DLc[i], sc * BSc[jb]
        kq = np.linspace(3, n - 4, NK).astype(int)
        pk = a0 + b0 * dq[kq]
        jobs.append((q, kq, pk, [(c, pcm) for _, c, _, pcm in cand[:K]]))
        meta[q] = dict(t=t, pq=pq, dq=dq, n=n, off=off, a0=a0, b0=b0, kq=kq, L=L)
    with Pool(31) as pool:
        for q, res in pool.imap_unordered(job, jobs):
            m = meta[q]
            pq, dq, n, kq = m["pq"], m["dq"], m["n"], m["kq"]
            rec = dict(track=t, clip=q, init_start=m["off"], coarse_start=m["a0"] - pq[0],
                       coarse_end=m["a0"] + m["b0"] * dq[n - 1] - pq[n - 1], n_est=len(res))
            if len(res) >= 4:
                r = pd.DataFrame(res, columns=["k", "lap", "pos", "slope", "nz"])
                per_k = r.groupby("k").pos.median()
                ferr = per_k.to_numpy() - pq[per_k.index.to_numpy()]
                rec["frame_err_med"] = float(np.median(np.abs(ferr)))
                D, y = dq[per_k.index.to_numpy()], per_k.to_numpy()
                if len(y) >= 3:
                    w = np.ones(len(y))
                    for _ in range(4):
                        A = np.c_[np.ones_like(D), D] * w[:, None]
                        c = np.linalg.lstsq(A, y * w, rcond=None)[0]
                        rr = y - (c[0] + c[1] * D)
                        w = 1 / np.maximum(1, np.abs(rr) / 1.5)
                    rec["fine_start"] = c[0] - pq[0]
                    rec["fine_end"] = c[0] + c[1] * dq[n - 1] - pq[n - 1]
            rows.append(rec)
            print(f"  {t} {q[:8]} est {rec['n_est']} coarse start {rec['coarse_start']:+.1f} fine start "
                  f"{rec.get('fine_start', np.nan):+.2f} frame err {rec.get('frame_err_med', np.nan):.2f} | coarse end "
                  f"{rec['coarse_end']:+.1f} fine end {rec.get('fine_end', np.nan):+.2f}", flush=True)
D = pd.DataFrame(rows)
D.to_csv(OUT, index=False)
for t, g in D.groupby("track"):
    print(f"== {t} K={K} NK={NK} WIN={WIN}: n {len(g)} (fine ok {g.fine_start.notna().sum()}) | init |start| med "
          f"{g.init_start.abs().median():.1f} | coarse |start| {g.coarse_start.abs().median():.2f} |end| {g.coarse_end.abs().median():.2f} | "
          f"fine |start| med {g.fine_start.abs().median():.2f} p75 {g.fine_start.abs().quantile(.75):.1f} p90 {g.fine_start.abs().quantile(.9):.1f} "
          f"|end| med {g.fine_end.abs().median():.2f} p90 {g.fine_end.abs().quantile(.9):.1f} | per-frame med {g.frame_err_med.median():.2f}", flush=True)
