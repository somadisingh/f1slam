"""Probe: place holdout clip ends by full-res SIFT matching of the end frame vs other laps' frames near the prior.
Per ref lap: inlier count n_j and radial log-scale rho_j (query vs ref, about the FOE) for ref frames within +-W m of
the prior; estimates = parabolic peak of n_j, zero crossing of rho_j. Error vs truth (m). Usage: geo_end_probe.py N_CLIPS"""
import sys, glob, numpy as np, pandas as pd, cv2
from multiprocessing import Pool
D = "/scratch/pa2753/f1/data"; R = "/scratch/pa2753/f1"
tr = pd.read_csv(f"{D}/train.csv").set_index("clip_id")
fo = pd.read_csv(f"{R}/repo/splits/folds.csv").set_index("clip_id")
L = {}
for f in glob.glob(f"{D}/tracks/*.csv"):
    m = pd.read_csv(f); xy = m[["x_m", "y_m"]].to_numpy()
    L[m.track.iloc[0]] = np.linalg.norm(np.diff(np.r_[xy, xy[:1]], axis=0), axis=1).sum()
pr = pd.read_csv(f"{R}/preds/end_stack/ho_rows_v4r1.csv").set_index("clip_id")
tel = pd.read_csv(f"{D}/train_telemetry.csv", usecols=["clip_id", "track_fraction"])
FR = {c: g.to_numpy() for c, g in tel.groupby("clip_id").track_fraction}
W, NLAP, Y0, Y1 = 30.0, 5, 0.07, 0.47
sift = cv2.SIFT_create(nfeatures=1500)
def frames(path, idx):
    c = cv2.VideoCapture(path); out = {}; idx = sorted(set(idx)); c.set(1, idx[0]); k = idx[0]
    while k <= idx[-1]:
        ok, f = c.read()
        if not ok: break
        if k in idx: out[k] = f
        k += 1
    return out
def feat(f):
    g = cv2.cvtColor(cv2.resize(f, (960, 540)), cv2.COLOR_BGR2GRAY)[int(540 * Y0):int(540 * Y1)]
    kp, d = sift.detectAndCompute(g, None)
    return np.float32([k.pt for k in kp]), d
bf = cv2.BFMatcher()
def match(a, b):
    (pa, da), (pb, db) = a, b
    if da is None or db is None or len(da) < 10 or len(db) < 10: return 0, np.nan
    mm = [m for m, n in bf.knnMatch(da, db, k=2) if m.distance < 0.75 * n.distance]
    if len(mm) < 12: return len(mm) // 2, np.nan
    q = pa[[m.queryIdx for m in mm]]; r = pb[[m.trainIdx for m in mm]]
    F, inl = cv2.findFundamentalMat(q, r, cv2.FM_RANSAC, 2.0, 0.99)
    if inl is None: return 0, np.nan
    inl = inl.ravel() > 0; q, r = q[inl], r[inl]
    c = np.array([480, 0.22 * 540 - 540 * Y0])  # rough FOE in crop coords
    dq, dr = np.linalg.norm(q - c, axis=1), np.linalg.norm(r - c, axis=1)
    ok = (dq > 60) & (dr > 60)
    return int(inl.sum()), (np.median(np.log(dq[ok] / dr[ok])) if ok.sum() >= 8 else np.nan)
def one(args):
    c, end = args
    k = tr.at[c, "track"]; Lk = L[k]; n = len(FR[c])
    p_true = (tr.at[c, "fraction_end" if end else "fraction_start"]) * Lk
    p_pri = pr.at[c, "fraction_end" if end else "fraction_start"] * Lk
    qi = n - 1 if end else 0
    qd = frames(f"{D}/train/{c}.mp4", [max(qi - 3, 0), qi])
    if not qd: return None
    qf = feat(qd[max(qd)] if end else qd[min(qd)])
    cands = [r for r in tr.index[(tr.track == k)] if fo.at[r, "fold"] >= 0]
    rng = np.random.default_rng(abs(hash(c)) % 2**32); rng.shuffle(cands)
    ests = []
    for r in cands:
        P = FR[r] * Lk; P = p_pri + ((P - p_pri + Lk / 2) % Lk - Lk / 2)
        j = np.where(np.abs(P - p_pri) <= W)[0]
        if len(j) < 20 or j[0] == 0 or j[-1] == len(P) - 1: continue
        fr = frames(f"{D}/train/{r}.mp4", list(j))
        res = np.array([match(qf, feat(fr[i])) if i in fr else (0, np.nan) for i in j], float)
        nj, rho = res[:, 0], res[:, 1]; Pj = P[j]
        b = int(nj.argmax())
        if nj[b] < 15: continue
        if 0 < b < len(nj) - 1:
            a0, a1, a2 = nj[b - 1], nj[b], nj[b + 1]; den = a0 - 2 * a1 + a2
            off = 0.5 * (a0 - a2) / den if den < 0 else 0.0
            pk = np.interp(b + off, np.arange(len(Pj)), Pj)
        else: pk = Pj[b]
        # zero crossing of rho near the peak (rho > 0: query ahead of ref -> query position > ref position)
        s = np.where(np.isfinite(rho) & (nj >= 0.3 * nj[b]))[0]
        zc = np.nan
        if len(s) >= 4:
            A = np.polyfit(Pj[s], rho[s], 1, w=nj[s])
            if A[0] < 0: zc = -A[1] / A[0]  # rho decreases as ref moves ahead
        ests.append((pk, zc, nj[b]))
        if len(ests) >= NLAP: break
    if not ests: return None
    E = np.array(ests); w = E[:, 2]
    zcv = E[np.isfinite(E[:, 1]), 1]
    return dict(clip=c, track=k, end=end, prior=p_pri - p_true, peak_med=np.median(E[:, 0]) - p_true,
                peak_w=np.average(E[:, 0], weights=w) - p_true, zc_med=(np.median(zcv) - p_true) if len(zcv) else np.nan,
                nlap=len(E), ninl=np.median(w))
if __name__ == "__main__":
    N = int(sys.argv[1])
    ho = [c for c in pr.index if c in FR]
    rng = np.random.default_rng(0); sel = rng.choice(ho, N, replace=False)
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 16) as p:
        rows = [r for r in p.map(one, [(c, e) for c in sel for e in (False, True)], chunksize=1) if r]
    d = pd.DataFrame(rows); d.to_csv(f"{R}/work/geo_end_probe.csv", index=False)
    print(len(d), "ends; median |err| m:")
    for col in ("prior", "peak_med", "peak_w", "zc_med"):
        print(f"  {col:9s} {d[col].abs().median():.2f}  p75 {d[col].abs().quantile(.75):.2f}  bias {d[col].median():+.2f}")
    print("median laps", d.nlap.median(), "median inliers", d.ninl.median())
