"""PLAN 12 L1: essential-matrix visual-odometry yaw rate vs telemetry heading rate, against the HGB flow-yaw model.
Clips: sim-circuit train clips present in flow_geo_shard_0 (HGB yaw there is held out: m_sim excludes sim circuits),
plus a few clips from 2 other circuits. Pairs of frames 5 apart (0.1 s), 960x540, SIFT on the band y .07-.47,
Lowe 0.75, matches with flow < MINFLOW px dropped (car-fixed pixels), findEssentialMat RANSAC 1 px, recoverPose,
yaw = rotation about the camera's vertical axis. Out: work/vo/vo_yaw.pkl + printed pass/kill stats.
Usage: vo_yaw.py [NPROC] [NPER]"""
import os, sys, pickle, time
import numpy as np, pandas as pd, cv2
from multiprocessing import Pool
R = "/scratch/pa2753/f1"
NPROC = int(sys.argv[1]) if len(sys.argv) > 1 else 32
NPER = int(sys.argv[2]) if len(sys.argv) > 2 else 30
STEP, MINFLOW, Y0, Y1 = 5, float(os.environ.get("MINFLOW", 0.4)), 0.07, 0.47
SIM = ["2025_hungarian", "2025_singapore", "2025_british", "2025_japanese", "2025_canadian", "2025_bahrain"]
EXTRA = ["2025_monaco", "2025_italian"]
cv2.setNumThreads(1)


def one(args):
    cid, f_px = args
    cap = cv2.VideoCapture(f"{R}/data/train/{cid}.mp4")
    f = f_px * 0.5
    K = np.array([[f, 0, 480.0], [0, f, 270.0], [0, 0, 1]])
    sift = cv2.SIFT_create(nfeatures=1500)
    mask = np.zeros((540, 960), np.uint8); mask[int(Y0 * 540):int(Y1 * 540)] = 255
    bf = cv2.BFMatcher()
    prev, i, out = None, 0, []
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % STEP == 0:
            _, fr = cap.retrieve()
            g = cv2.cvtColor(cv2.resize(fr, (960, 540), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            kp, de = sift.detectAndCompute(g, mask)
            if prev is not None:
                yaw, nin, nm = np.nan, 0, 0
                kp0, de0 = prev
                if de is not None and de0 is not None and len(kp) > 8 and len(kp0) > 8:
                    ms = [m for m, n in (x for x in bf.knnMatch(de0, de, k=2) if len(x) == 2) if m.distance < 0.75 * n.distance]
                    p0 = np.float32([kp0[m.queryIdx].pt for m in ms]); p1 = np.float32([kp[m.trainIdx].pt for m in ms])
                    if len(ms):
                        keep = np.linalg.norm(p1 - p0, axis=1) >= MINFLOW
                        p0, p1 = p0[keep], p1[keep]
                    nm = len(p0)
                    if nm >= 15:
                        try:
                            E, inl = cv2.findEssentialMat(p0, p1, K, cv2.RANSAC, 0.999, 1.0)
                        except cv2.error:
                            E = None
                        if E is not None and E.shape[0] >= 3 and E.shape[1] == 3:
                            try:
                                n_, Rm, t, pm = cv2.recoverPose(E[:3], p0, p1, K, mask=inl)
                            except cv2.error:
                                pm = np.zeros(1)
                            nin = int((pm > 0).sum())
                            if nin >= 15:
                                yaw = float(np.arctan2(Rm[0, 2], Rm[2, 2]))
                out.append((i * 0.02, yaw, nin, nm))
            prev = (kp, de)
        i += 1
    return cid, np.array(out, dtype=np.float64)


if __name__ == "__main__":
    tr = pd.read_csv(f"{R}/data/train.csv").set_index("clip_id")
    fg = np.load(f"{R}/bundle/flow_geo_shard_0.npz")
    fids = fg["clip_ids"]; off = fg["offsets"]; ft = fg["t"]
    yaw_g = np.load(f"{R}/preds/drive_lagc/yaw.npz")["yaw"]
    rng = np.random.default_rng(0)
    pick = []
    for c in SIM:
        ids = [x for x in fids if x in tr.index and tr.at[x, "track"] == c]
        pick += list(rng.choice(ids, min(NPER, len(ids)), replace=False))
    for c in EXTRA:
        ids = tr.index[tr.track == c].to_numpy()
        pick += list(rng.choice(ids, 10, replace=False))
    print(f"{len(pick)} clips", flush=True)
    pk = f"{R}/work/vo/vo_yaw_{MINFLOW}.pkl"
    if os.path.exists(pk):
        VO = pickle.load(open(pk, "rb"))
    else:
        t0 = time.time()
        with Pool(NPROC) as p:
            VO = dict(p.imap_unordered(one, [(c, tr.at[c, "focal_px"]) for c in pick], chunksize=1))
        pickle.dump(VO, open(pk, "wb"))
        print(f"extracted in {time.time() - t0:.0f}s", flush=True)
    tel = pd.read_csv(f"{R}/data/train_telemetry.csv")
    tel = tel[tel.clip_id.isin(set(pick))]
    from speed_from_map import curvature, resample  # noqa
    D = __import__("pathlib").Path(f"{R}/data")
    KM = {}
    for c in SIM + EXTRA:
        xy, L = resample(D, c); KM[c] = (curvature(xy)[0], L)
    gi = {c: i for i, c in enumerate(fids)}
    rows, fails = [], []
    LAGS = np.round(np.arange(-0.4, 0.401, 0.02), 2)
    per = {}
    for cid, g in tel.groupby("clip_id"):
        a = VO[cid]
        if len(a) < 5:
            continue
        fails.append(np.isnan(a[:, 1]).mean())
        tt = g.t_s.to_numpy(); hh = np.unwrap(np.deg2rad(g.heading_deg.to_numpy()))
        k, L = KM[tr.at[cid, "track"]]
        kv = np.interp((g.track_fraction.to_numpy() % 1) * L, np.arange(len(k)) * L / len(k), k, period=L) * g.speed_mps.to_numpy()
        tv = a[:, 0] + 0.05  # pair midpoint
        yv = np.nan_to_num(a[:, 1])  # failed pair -> 0 increment
        cum = np.r_[0, np.cumsum(yv)]; tc = np.r_[a[0, 0] - 0.1, a[:, 0]]
        hgb = None
        if cid in gi:
            j = gi[cid]; hgb = (ft[off[j]:off[j + 1]], yaw_g[off[j]:off[j + 1]])
        ts = np.arange(0.3, tt[-1] - 0.3, 0.2)
        ts = ts[(ts > tc[0] + 0.1) & (ts < tc[-1] - 0.1)]
        def vrate(t, d=0.0):
            return (np.interp(t - d + 0.1, tc, cum) - np.interp(t - d - 0.1, tc, cum)) / 0.2
        truth = (np.interp(ts + 0.1, tt, hh) - np.interp(ts - 0.1, tt, hh)) / 0.2
        kvs = np.interp(ts, tt, kv)
        per[cid] = (tr.at[cid, "track"], ts, truth, kvs, vrate, hgb)
    # global sign of VO yaw
    allv = np.concatenate([p[4](p[1]) for p in per.values()]); allt = np.concatenate([p[2] for p in per.values()])
    sgn = np.sign(np.corrcoef(allv, allt)[0, 1]); print(f"VO sign {sgn:+.0f}; pair fail frac mean {np.mean(fails):.3f} med {np.median(fails):.3f}", flush=True)
    res = []
    for cid, (trk, ts, truth, kvs, vrate, hgb) in per.items():
        v = sgn * vrate(ts)
        r = dict(cid=cid, track=trk, n=len(ts), vo=np.std(v - truth), vo_bias=np.mean(v - truth),
                 vo_scale=np.polyfit(truth, v, 1)[0] if len(ts) > 3 else np.nan)
        if hgb is not None:
            hy = np.interp(ts, hgb[0], hgb[1])
            r["hgb"] = np.std(hy - truth)
        res.append(r)
    res = pd.DataFrame(res)
    both = res.dropna(subset=["hgb"])
    print(f"residual sd (rad/s) on {len(both)} clips with HGB: VO med {both.vo.median():.4f} mean {both.vo.mean():.4f} | "
          f"HGB med {both.hgb.median():.4f} mean {both.hgb.mean():.4f} | VO/HGB pooled "
          f"{np.sqrt((both.vo ** 2 * both.n).sum() / (both.hgb ** 2 * both.n).sum()):.3f}", flush=True)
    print(res.groupby("track").agg(vo=("vo", "median"), hgb=("hgb", "median"), scale=("vo_scale", "median"), n=("cid", "size")).round(4).to_string(), flush=True)
    # per-circuit best lag vs truth and vs k*v
    print("per-circuit best lag (s): track  VO~truth  VO~kv  HGB~truth  HGB~kv", flush=True)
    lagrow = {}
    for trk in SIM + EXTRA:
        cl = [p for p in per.values() if p[0] == trk]
        if not cl:
            continue
        out = []
        for ref in (2, 3):
            cc = [np.corrcoef(np.concatenate([sgn * p[4](p[1], d) for p in cl]), np.concatenate([p[ref] for p in cl]))[0, 1] for d in LAGS]
            out.append(LAGS[int(np.argmax(cc))])
        hc = [p for p in cl if p[5] is not None]
        for ref in (2, 3):
            if hc:
                cc = [np.corrcoef(np.concatenate([np.interp(p[1] - d, p[5][0], p[5][1]) for p in hc]), np.concatenate([p[ref] for p in hc]))[0, 1] for d in LAGS]
                out.append(LAGS[int(np.argmax(cc))])
            else:
                out.append(np.nan)
        lagrow[trk] = out
        print(f"  {trk} {out}", flush=True)
    lr = pd.DataFrame(lagrow, index=["vo_t", "vo_kv", "hgb_t", "hgb_kv"]).T.loc[[c for c in SIM if c in lagrow]]
    print("spread over 6 sim circuits (max-min):", (lr.max() - lr.min()).round(3).to_dict(), flush=True)
    res.to_csv(f"{R}/work/vo/vo_yaw_res_{MINFLOW}.csv", index=False)
