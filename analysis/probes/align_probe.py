"""Feasibility probe: fine alignment of a clip's frames to other laps' frames (telemetry positions) by thumbnail NCC.

Train-vs-train on a few tracks. Query frames (10 fps) are matched against frames (50 fps) of all OTHER laps of the same
track inside a window around a coarse position (truth + simulated A1-like error: clip offset N(0, 6 m), scale N(1, 2 %)).
Per lap: best NCC frame (parabolic sub-frame) -> position; per query frame: weighted median over laps.
Clip start: robust fit p(t) = a + b * D(t) with D = telemetry cumulative distance (oracle shape) -> start error.
usage: python align_probe.py <data> <folds.csv> <tracks comma> <n_query per track> <out.csv>
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd

DATA, FOLDS = Path(sys.argv[1]), sys.argv[2]
TRACKS, NQ, OUT = sys.argv[3].split(","), int(sys.argv[4]), sys.argv[5]
TW, TH, BAND = 96, 24, 0.46
WIN, QSTEP = 40.0, 5


def thumbs(cid):
    try:
        c = av.open(str(DATA / "train" / f"{cid}.mp4"))
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        out = []
        for fr in c.decode(s):
            g = fr.to_ndarray(format="gray")
            b = g[: int(BAND * g.shape[0])]
            out.append(cv2.resize(b, (TW, TH), interpolation=cv2.INTER_AREA))
        c.close()
        x = np.stack(out).astype(np.float32).reshape(len(out), -1)
        x -= x.mean(1, keepdims=True)
        x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-6
        return cid, x.astype(np.float16)
    except Exception as e:  # noqa: BLE001
        print("FAIL", cid, e, flush=True)
        return cid, None


tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
fo = pd.read_csv(FOLDS).set_index("clip_id")
tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "speed_mps", "track_fraction"])
sys.path.insert(0, str(Path(FOLDS).resolve().parents[1] / "src"))
from speed_from_map import resample  # noqa: E402

rng = np.random.default_rng(0)
rows = []
for t in TRACKS:
    L = resample(DATA, t)[1]
    ids = tr.index[tr.track == t]
    g = tel[tel.clip_id.isin(ids)]
    P = {}
    for cid, gg in g.groupby("clip_id"):
        f = np.unwrap(gg.track_fraction.to_numpy() * 2 * np.pi) / (2 * np.pi)
        P[cid] = (f * L, np.r_[0, np.cumsum(gg.speed_mps.to_numpy()[:-1]) * 0.02])
    with Pool(31) as pool:
        TH_ = dict(r for r in pool.imap_unordered(thumbs, list(ids), chunksize=4) if r[1] is not None)
    print(f"{t}: decoded {len(TH_)} clips, L {L:.0f} m", flush=True)
    lap = fo.lap_id.reindex(ids).astype(str)
    q_ids = rng.choice([c for c in ids if c in TH_ and fo.at[c, "fold"] == 0], NQ, replace=False)
    # candidate frames: all clips, positions mod L
    cand = [c for c in ids if c in TH_]
    for q in q_ids:
        pq, dq = P[q]
        xq = TH_[q]
        n = min(len(xq), len(pq))
        off, sc = rng.normal(0, 6), 1 + rng.normal(0, 0.02)
        p0 = pq[0] + off
        est_res = []
        for k in range(0, n, QSTEP):
            pc_est = p0 + sc * dq[k]
            per_lap = []
            for c in cand:
                if lap[c] == lap[q]:
                    continue
                pc, _ = P[c]
                m = min(len(pc), len(TH_[c]))
                d = (pc[:m] - pc_est + L / 2) % L - L / 2
                j = np.where(np.abs(d) < WIN)[0]
                if len(j) < 5:
                    continue
                s = TH_[c][j].astype(np.float32) @ xq[k].astype(np.float32)
                i = int(s.argmax())
                if i == 0 or i == len(j) - 1:
                    continue
                y0, y1, y2 = s[i - 1], s[i], s[i + 1]
                den = y0 - 2 * y1 + y2
                frac = 0.5 * (y0 - y2) / den if den < 0 else 0.0
                dj = d[j]
                pos = pc_est + dj[i] + frac * (dj[i + 1] - dj[i])
                per_lap.append((pos, y1))
            if len(per_lap) < 3:
                continue
            a = np.array(per_lap)
            top = a[np.argsort(-a[:, 1])[: max(3, len(a) // 2)]]
            est = np.median(top[:, 0])
            est_res.append((k, est, pq[k], len(a), top[:, 1].mean()))
        if len(est_res) < 5:
            continue
        e = np.array(est_res)
        kk = e[:, 0].astype(int)
        err = (e[:, 1] - e[:, 2] + L / 2) % L - L / 2
        # robust start fit with oracle shape: est = a + b*D
        D = dq[kk]
        y = e[:, 2] + err  # unwrapped estimate near truth
        w = np.ones(len(y))
        for _ in range(5):
            A = np.c_[np.ones_like(D), D] * w[:, None]
            coef = np.linalg.lstsq(A, y * w, rcond=None)[0]
            r = y - (coef[0] + coef[1] * D)
            w = 1 / np.maximum(1, np.abs(r) / 2.0)
        e_start = coef[0] - pq[0]
        e_end = coef[0] + coef[1] * dq[n - 1] - pq[n - 1]
        rows.append(dict(track=t, clip=q, n_frames=len(e), med_abs_frame_err=np.median(np.abs(err)),
                         p90_frame_err=np.percentile(np.abs(err), 90), e_start=e_start, e_end=e_end,
                         init_off=off, init_scale=sc, n_laps=np.median(e[:, 3]), ncc=np.median(e[:, 4])))
        r_ = rows[-1]
        print(f"  {t} {q[:8]} frames {r_['n_frames']} |frame err| med {r_['med_abs_frame_err']:.2f} p90 {r_['p90_frame_err']:.1f} "
              f"start err {e_start:+.2f} end err {e_end:+.2f} (init off {off:+.1f}) laps {r_['n_laps']:.0f} ncc {r_['ncc']:.2f}", flush=True)
D = pd.DataFrame(rows)
D.to_csv(OUT, index=False)
for t, g in D.groupby("track"):
    print(f"== {t}: n {len(g)} |frame err| med {g.med_abs_frame_err.median():.2f} m; |start err| med {g.e_start.abs().median():.2f} m "
          f"p90 {g.e_start.abs().quantile(.9):.1f}; |end err| med {g.e_end.abs().median():.2f}; init |off| med {g.init_off.abs().median():.1f}")
