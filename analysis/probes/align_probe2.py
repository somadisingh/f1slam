"""Probe 2: clip-level alignment. Query clip positions p(k) = p_init + dl + b * D(k) (D = distance shape); for every other
lap's clip covering the stretch, similarity of each query frame to that lap's frames is interpolated at p(k) and summed
over k -> S_lap(dl, b). Laps are combined by summing per-lap z-scored surfaces (robust to bad laps). Argmax -> start/end.
Descriptors: gray thumbnail of the scenery band, per-frame NCC; optional vertical-shift max (pitch differences).
usage: python align_probe2.py <data> <folds.csv> <tracks> <n_query> <out.csv> [thumb cache dir]
env QSTEP (2), DESC (gray|grad), TW/TH (96/24), SHAPE (tel|audio: audio uses preds/audio_speed/speed_folds.npz)
"""
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd

DATA, FOLDS = Path(sys.argv[1]), sys.argv[2]
TRACKS, NQ, OUT = sys.argv[3].split(","), int(sys.argv[4]), sys.argv[5]
CACHE = Path(sys.argv[6]) if len(sys.argv) > 6 else None
TW, TH = int(os.environ.get("TW", 96)), int(os.environ.get("TH", 24))
BAND, QSTEP, DESC, SHAPE = 0.46, int(os.environ.get("QSTEP", 2)), os.environ.get("DESC", "gray"), os.environ.get("SHAPE", "tel")
DL = np.arange(-40, 40.01, 0.5)
BS = np.round(np.arange(0.96, 1.0401, 0.005), 4)


def desc(img):
    b = img[: int(BAND * img.shape[0])]
    s = cv2.resize(b, (TW, TH), interpolation=cv2.INTER_AREA).astype(np.float32)
    if DESC == "grad":
        gx, gy = cv2.Sobel(s, cv2.CV_32F, 1, 0), cv2.Sobel(s, cv2.CV_32F, 0, 1)
        s = np.sqrt(gx ** 2 + gy ** 2)
    return s.reshape(-1)


def thumbs(cid):
    f = CACHE / f"{cid}_{DESC}_{TW}x{TH}.npy" if CACHE else None
    if f is not None and f.exists():
        return cid, np.load(f)
    try:
        c = av.open(str(DATA / "train" / f"{cid}.mp4"))
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        x = np.stack([desc(fr.to_ndarray(format="gray")) for fr in c.decode(s)])
        c.close()
        x -= x.mean(1, keepdims=True)
        x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-6
        x = x.astype(np.float16)
        if f is not None:
            np.save(f, x)
        return cid, x
    except Exception as e:  # noqa: BLE001
        print("FAIL", cid, e, flush=True)
        return cid, None


tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
fo = pd.read_csv(FOLDS).set_index("clip_id")
tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "speed_mps", "track_fraction"])
sys.path.insert(0, str(Path(FOLDS).resolve().parents[1] / "src"))
from speed_from_map import resample  # noqa: E402

AUD = {}
if SHAPE == "audio":
    z = np.load(Path(DATA).parent / "preds/audio_speed/speed_folds.npz")
    AUD = {c: z["speed"][z["offsets"][i]:z["offsets"][i + 1]].astype(np.float64) for i, c in enumerate(z["clip_ids"])}
if CACHE:
    CACHE.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
rows = []
for t in TRACKS:
    L = resample(DATA, t)[1]
    ids = tr.index[tr.track == t]
    P = {}
    for cid, gg in tel[tel.clip_id.isin(ids)].groupby("clip_id"):
        f = np.unwrap(gg.track_fraction.to_numpy() * 2 * np.pi) / (2 * np.pi)
        P[cid] = (f * L, np.r_[0, np.cumsum(gg.speed_mps.to_numpy()[:-1]) * 0.02])
    with Pool(31) as pool:
        X = dict(r for r in pool.imap_unordered(thumbs, list(ids), chunksize=4) if r[1] is not None)
    lap = fo.lap_id.reindex(ids).astype(str)
    q_ids = rng.choice([c for c in ids if c in X and fo.at[c, "fold"] == 0], NQ, replace=False)
    cand = [c for c in ids if c in X]
    for q in q_ids:
        pq, dq = P[q]
        if SHAPE == "audio" and q in AUD:
            v = AUD[q]
            dq = np.r_[0, np.cumsum(v[:-1]) * 0.02][: len(pq)]
            dq = dq * (P[q][1][-1] / max(dq[-1], 1)) if False else dq
        xq = X[q].astype(np.float32)
        n = min(len(xq), len(pq), len(dq))
        off, sc = rng.normal(0, 6), 1 + rng.normal(0, 0.02)
        p0 = pq[0] + off
        ks = np.arange(0, n, QSTEP)
        # predicted positions on grid: (nDL, nB, nk)
        pos = p0 + DL[:, None, None] + (sc * BS)[None, :, None] * dq[ks][None, None, :]
        lo, hi = pos.min() - 5, pos.max() + 5
        surfs, affs, nl = [], [], 0
        for c in cand:
            if lap[c] == lap[q]:
                continue
            pc, _ = P[c]
            m = min(len(pc), len(X[c]))
            # bring candidate positions near the query (unwrap mod L)
            pcm = pc[:m] + L * np.round((p0 - pc[:m]) / L)
            inw = (pcm > lo) & (pcm < hi)
            if inw.sum() < 20:
                continue
            j = np.where(inw)[0]
            S = xq[ks] @ X[c][j].astype(np.float32).T  # (nk, nj)
            pj = pcm[j]
            if np.any(np.diff(pj) <= 0):
                o = np.argsort(pj); pj, S = pj[o], S[:, o]
            # coverage mask: only k whose positions fall inside this lap's covered range
            val = np.full(pos.shape, np.nan)
            for ki in range(len(ks)):
                pk = pos[:, :, ki]
                ok = (pk >= pj[0]) & (pk <= pj[-1])
                val[:, :, ki] = np.where(ok, np.interp(pk, pj, S[ki]), np.nan)
            cov = np.isfinite(val).mean(-1)
            if cov.max() < 0.5:
                continue
            sl = np.nanmean(val, -1)
            sl = np.where(cov >= 0.5, sl, np.nan)
            mu, sd = np.nanmean(sl), np.nanstd(sl) + 1e-6
            surfs.append(np.nan_to_num(sl, nan=np.nanmin(sl)))
            affs.append(np.nanmax(sl))  # lap affinity: best mean NCC over the grid (same camera -> high)
            nl += 1
        if nl < 3:
            continue
        order = np.argsort(-np.array(affs))
        rec = dict(track=t, clip=q, nlaps=nl, init_off=off, e_start_init=off, e_end_init=p0 + sc * dq[n - 1] - pq[n - 1],
                   aff_top=affs[order[0]], aff_med=float(np.median(affs)))
        for K in (1, 3, 5, 10, 20, 0):
            sel = order[:K] if K else order
            surf = np.mean([surfs[i] for i in sel], 0)
            i, jb = np.unravel_index(surf.argmax(), surf.shape)
            st = p0 + DL[i]
            en = st + sc * BS[jb] * dq[n - 1]
            rec[f"e_start_k{K}"], rec[f"e_end_k{K}"] = st - pq[0], en - pq[n - 1]
        rows.append(rec)
        print(f"  {t} {q[:8]} laps {nl} aff top {rec['aff_top']:.3f} med {rec['aff_med']:.3f} | start err k1 {rec['e_start_k1']:+.1f} "
              f"k5 {rec['e_start_k5']:+.1f} k20 {rec['e_start_k20']:+.1f} all {rec['e_start_k0']:+.1f} (init {off:+.1f})", flush=True)
D = pd.DataFrame(rows)
D.to_csv(OUT, index=False)
for t, g in D.groupby("track"):
    print(f"== {t} [{DESC} {TW}x{TH} q{QSTEP} {SHAPE}]: n {len(g)} init |start| med {g.e_start_init.abs().median():.1f} "
          f"|end| {g.e_end_init.abs().median():.1f}", flush=True)
    for K in (1, 3, 5, 10, 20, 0):
        a, b = g[f"e_start_k{K}"].abs(), g[f"e_end_k{K}"].abs()
        print(f"   top-{K or 'all'} laps: |start| med {a.median():.2f} p75 {a.quantile(.75):.1f} p90 {a.quantile(.9):.1f}; "
              f"|end| med {b.median():.2f} p90 {b.quantile(.9):.1f}", flush=True)
