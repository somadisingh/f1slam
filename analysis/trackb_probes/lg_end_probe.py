"""Probe: DISK+LightGlue end placement on holdout clips (GPU). Same protocol as geo_end_probe (5 non-holdout ref laps,
+-W m around v4r1 prior). Estimators: inlier-count parabolic peak; zero crossing of similarity log-scale vs ref position.
Usage: lg_end_probe.py N_CLIPS N_WORKERS"""
import sys, glob, numpy as np, pandas as pd, cv2, torch, kornia.feature as KF
from multiprocessing import Pool
D = "/scratch/pa2753/f1/data"; R = "/scratch/pa2753/f1"
tr = pd.read_csv(f"{D}/train.csv").set_index("clip_id")
fo = pd.read_csv(f"{R}/repo/splits/folds.csv").set_index("clip_id")
L = {}
for f in glob.glob(f"{D}/tracks/*.csv"):
    m = pd.read_csv(f); xy = m[["x_m", "y_m"]].to_numpy()
    L[m.track.iloc[0]] = np.linalg.norm(np.diff(np.r_[xy, xy[:1]], axis=0), axis=1).sum()
pr = pd.read_csv(f"{R}/preds/end_stack/ho_rows_v4r1.csv").set_index("clip_id")
tel = pd.read_csv(f"{D}/train_telemetry.csv", usecols=["clip_id", "track_fraction", "speed_mps"])
FR = {c: g.track_fraction.to_numpy() for c, g in tel.groupby("clip_id")}
V = {c: g.speed_mps.to_numpy() for c, g in tel.groupby("clip_id")}
W, NLAP, MAXF, Y0, Y1 = 30.0, 5, 50, 0.07, 0.47
def crop(f): return cv2.cvtColor(cv2.resize(f, (960, 540)), cv2.COLOR_BGR2GRAY)[int(540 * Y0):int(540 * Y1)]
def frames(path, idx):
    c = cv2.VideoCapture(path); out = {}; idx = sorted(set(idx)); c.set(1, idx[0]); k = idx[0]
    while k <= idx[-1]:
        ok, f = c.read()
        if not ok: break
        if k in idx: out[k] = crop(f)
        k += 1
    return out
def load(args):
    c, end = args
    k = tr.at[c, "track"]; Lk = L[k]; n = len(FR[c])
    p_pri = pr.at[c, "fraction_end" if end else "fraction_start"] * Lk
    qi = n - 1 if end else 0
    qd = frames(f"{D}/train/{c}.mp4", [max(qi - 3, 0), qi])
    if not qd: return None
    q = qd[max(qd)] if end else qd[min(qd)]
    cands = [r for r in tr.index[tr.track == k] if fo.at[r, "fold"] >= 0]
    rng = np.random.default_rng(abs(hash(c)) % 2**32); rng.shuffle(cands); refs = []
    for r in cands:
        P = FR[r] * Lk; P = p_pri + ((P - p_pri + Lk / 2) % Lk - Lk / 2)
        j = np.where(np.abs(P - p_pri) <= W)[0]
        if len(j) < 20 or j[0] == 0 or j[-1] == len(P) - 1: continue
        j = j[np.linspace(0, len(j) - 1, min(MAXF, len(j))).round().astype(int)]
        fr = frames(f"{D}/train/{r}.mp4", list(j)); j = np.array([i for i in j if i in fr])
        refs.append((P[j], np.stack([fr[i] for i in j])))
        if len(refs) >= NLAP: break
    p_true = tr.at[c, "fraction_end" if end else "fraction_start"] * Lk
    return dict(clip=c, track=k, end=end, p_pri=p_pri, p_true=p_true, v=V[c][qi], q=q, refs=refs)
dev = "cuda"
disk = KF.DISK.from_pretrained("depth").to(dev).eval(); lg = KF.LightGlueMatcher("disk").to(dev).eval()
@torch.inference_mode()
def feats(imgs):
    x = torch.from_numpy(np.stack(imgs)).float().div(255).to(dev)[:, None].repeat(1, 3, 1, 1)
    H = x.shape[2] // 8 * 8; x = x[:, :, :H]
    out = []
    for b in range(0, len(x), 16):
        out += disk(x[b:b + 16], n=1024, pad_if_not_divisible=True)
    return out, (H, x.shape[3])
@torch.inference_mode()
def match(fa, fb, hw):
    lafa = KF.laf_from_center_scale_ori(fa.keypoints[None], torch.ones(1, len(fa.keypoints), 1, 1, device=dev))
    lafb = KF.laf_from_center_scale_ori(fb.keypoints[None], torch.ones(1, len(fb.keypoints), 1, 1, device=dev))
    hw_t = torch.tensor(hw, device=dev)
    _, idx = lg(fa.descriptors, fb.descriptors, lafa, lafb, hw1=hw_t, hw2=hw_t)
    if len(idx) < 12: return len(idx) // 2, np.nan
    a = fa.keypoints[idx[:, 0]].cpu().numpy(); b = fb.keypoints[idx[:, 1]].cpu().numpy()
    M, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if M is None: return 0, np.nan
    F, inf = cv2.findFundamentalMat(a, b, cv2.FM_RANSAC, 2.0, 0.99)
    n = int(inf.sum()) if inf is not None else 0
    return n, -np.log(np.hypot(M[0, 0], M[1, 0]))  # >0: query features bigger than ref -> query ahead
def solve(t):
    (fq,), hw = feats([t["q"]]); ests = []
    for P, imgs in t["refs"]:
        fr, _ = feats(list(imgs))
        res = np.array([match(fq, f, hw) for f in fr], float); nj, rho = res[:, 0], res[:, 1]
        b = int(nj.argmax())
        if nj[b] < 20: continue
        if 0 < b < len(nj) - 1:
            a0, a1, a2 = nj[b - 1], nj[b], nj[b + 1]; den = a0 - 2 * a1 + a2
            pk = np.interp(b + (0.5 * (a0 - a2) / den if den < 0 else 0.0), np.arange(len(P)), P)
        else: pk = P[b]
        s = np.where(np.isfinite(rho) & (nj >= 0.4 * nj[b]) & (np.abs(P - pk) < 12))[0]; zc = np.nan
        if len(s) >= 4:
            A = np.polyfit(P[s], rho[s], 1, w=nj[s])
            if A[0] < 0: zc = np.clip(-A[1] / A[0], pk - 10, pk + 10)
        ests.append((pk, zc, nj[b]))
    if not ests: return None
    E = np.array(ests); w = E[:, 2]; z = E[np.isfinite(E[:, 1])]
    pt = t["p_true"]
    return dict(clip=t["clip"], track=t["track"], end=t["end"], v=t["v"], prior=t["p_pri"] - pt,
                peak_w=np.average(E[:, 0], weights=w) - pt, peak_med=np.median(E[:, 0]) - pt,
                zc_med=(np.median(z[:, 1]) - pt) if len(z) else np.nan, nlap=len(E), ninl=np.median(w))
if __name__ == "__main__":
    N, NW = int(sys.argv[1]), int(sys.argv[2])
    ho = [c for c in pr.index if c in FR]
    sel = np.random.default_rng(0).choice(ho, N, replace=False)
    rows = []
    with Pool(NW) as p:
        for t in p.imap_unordered(load, [(c, e) for c in sel for e in (False, True)]):
            if t and t["refs"]:
                r = solve(t)
                if r: rows.append(r)
    d = pd.DataFrame(rows); d.to_csv(f"{R}/work/lg_end_probe.csv", index=False)
    d["vb"] = pd.cut(d.v, [0, 40, 65, 100])
    print(len(d), "ends; median |err| m by speed band:")
    print(d.groupby("vb", observed=True)[["prior", "peak_w", "peak_med", "zc_med"]].agg(lambda x: x.abs().median()).round(2).to_string())
    print("all:", d[["prior", "peak_w", "peak_med", "zc_med"]].abs().median().round(2).to_dict())
    for w in (0.3, 0.5): print(f"blend prior/peak_w {w}:", round(((1 - w) * d.prior + w * d.peak_w).abs().median(), 2))
    print("corr prior,peak_w", round(d[["prior", "peak_w"]].corr().iloc[0, 1], 3), "median inliers", d.ninl.median())
