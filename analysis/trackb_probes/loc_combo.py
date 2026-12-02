"""Better-localiser probe on pre-extracted crops (lg_tasks.pkl): per ref lap, SIFT and DISK+LightGlue inlier curves
over ref position; estimators = per-curve parabolic peak, curve-product peak, lap consensus (median with MAD rejection),
inlier-weighted. Prints median |err| vs v4r1 prior by speed band. Usage: loc_combo.py PKL OUTCSV"""
import sys, pickle, numpy as np, pandas as pd, cv2
sys.argv, args = sys.argv[:1], sys.argv[1:]
import importlib.util
spec = importlib.util.spec_from_file_location("lg", "/scratch/pa2753/f1/work/lg_solve.py"); lg = importlib.util.module_from_spec(spec)
sys.argv = ["x"]; spec.loader.exec_module(lg)
sift = cv2.SIFT_create(2000); bf = cv2.BFMatcher()
def sift_n(da, db):
    ka, a = da; kb, b = db
    if a is None or b is None or len(a) < 8 or len(b) < 8: return 0
    m = [x for x, y in (p for p in bf.knnMatch(a, b, k=2) if len(p) == 2) if x.distance < 0.8 * y.distance]
    if len(m) < 12: return len(m) // 2
    pa = np.float32([ka[x.queryIdx].pt for x in m]); pb = np.float32([kb[x.trainIdx].pt for x in m])
    F, inl = cv2.findFundamentalMat(pa, pb, cv2.FM_RANSAC, 2.0, 0.99)
    return int(inl.sum()) if inl is not None else 0
def peak(P, n):
    b = int(n.argmax())
    if 0 < b < len(n) - 1:
        a0, a1, a2 = n[b - 1], n[b], n[b + 1]; den = a0 - 2 * a1 + a2
        return np.interp(b + (0.5 * (a0 - a2) / den if den < 0 else 0.0), np.arange(len(P)), P)
    return P[b]
def consensus(x, w):
    x, w = np.asarray(x), np.asarray(w)
    if len(x) < 3: return np.average(x, weights=w)
    med = np.median(x); mad = np.median(np.abs(x - med)) + 0.5
    k = np.abs(x - med) <= 2.5 * mad
    return np.average(x[k], weights=w[k])
rows = []
for t in pickle.load(open(args[0], "rb")):
    q = lg.dec(t["q"]); (fq,), hw = lg.feats([q]); sq = sift.detectAndCompute(q, None)
    E = []
    for P, imgs in t["refs"]:
        ims = [lg.dec(x) for x in imgs]; fr, _ = lg.feats(ims)
        nl = np.array([lg.match(fq, f, hw)[0] for f in fr], float)
        ns = np.array([sift_n(sq, sift.detectAndCompute(im, None)) for im in ims], float)
        if max(nl.max(), 0) < 20 and ns.max() < 15: continue
        prod = (nl / max(nl.max(), 1)) * (ns / max(ns.max(), 1))
        E.append((peak(P, nl), nl.max(), peak(P, ns), ns.max(), peak(P, prod), prod.max()))
    if not E: continue
    E = np.array(E); pt = t["p_true"]
    r = dict(clip=t["clip"], end=t["end"], v=t["v"], prior=t["p_pri"] - pt)
    for nm, ci, wi in [("lg", 0, 1), ("sift", 2, 3), ("prod", 4, 5)]:
        r[nm + "_w"] = np.average(E[:, ci], weights=E[:, wi] + 1e-6) - pt
        r[nm + "_med"] = np.median(E[:, ci]) - pt
        r[nm + "_cons"] = consensus(E[:, ci], E[:, wi] + 1e-6) - pt
    r["both_cons"] = consensus(np.r_[E[:, 0], E[:, 2]], np.r_[E[:, 1] / E[:, 1].max(), E[:, 3] / max(E[:, 3].max(), 1)] + 1e-6) - pt
    rows.append(r)
d = pd.DataFrame(rows); d.to_csv(args[1], index=False)
cols = [c for c in d.columns if c not in ("clip", "end", "v")]
d["vb"] = pd.cut(d.v, [0, 40, 65, 100])
print(len(d), "ends; median |err| m")
print(d.groupby("vb", observed=True)[cols].agg(lambda x: x.abs().median()).round(2).T.to_string())
print("all:", d[cols].abs().median().round(2).to_dict())
for c in cols[1:]:
    b = min((((1 - w) * d.prior + w * d[c]).abs().median(), w) for w in (0.2, 0.3, 0.4, 0.5, 0.6))
    lo = d[d.v <= 40]; bl = min((((1 - w) * lo.prior + w * lo[c]).abs().median(), w) for w in (0.3, 0.5, 0.7))
    print(f"{c:10s} best blend all {b[0]:.2f} (w{b[1]})  <=40 {bl[0]:.2f} (w{bl[1]})  corr {d[['prior', c]].corr().iloc[0, 1]:.2f}")
