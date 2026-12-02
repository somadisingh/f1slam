"""Burst side: DISK+LightGlue on pre-extracted crops (lg_extract.py pickle). Usage: lg_solve.py PKL OUTCSV"""
import sys, pickle, numpy as np, pandas as pd, cv2, torch, kornia.feature as KF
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
def dec(b): return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_GRAYSCALE)
def solve(t):
    (fq,), hw = feats([dec(t["q"])]); ests = []
    for P, imgs in t["refs"]:
        fr, _ = feats([dec(x) for x in imgs])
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
    T = pickle.load(open(sys.argv[1], "rb")); rows = [r for r in map(solve, T) if r]
    d = pd.DataFrame(rows); d.to_csv(sys.argv[2], index=False)
    d["vb"] = pd.cut(d.v, [0, 40, 65, 100])
    print(len(d), "ends; median |err| m by speed band:")
    print(d.groupby("vb", observed=True)[["prior", "peak_w", "peak_med", "zc_med"]].agg(lambda x: x.abs().median()).round(2).to_string())
    print("all:", d[["prior", "peak_w", "peak_med", "zc_med"]].abs().median().round(2).to_dict())
    for w in (0.3, 0.5): print(f"blend prior/peak_w {w}:", round(((1 - w) * d.prior + w * d.peak_w).abs().median(), 2))
    print("corr prior,peak_w", round(d[["prior", "peak_w"]].corr().iloc[0, 1], 3), "median inliers", d.ninl.median())
