"""Stream C feasibility test: can a noisy VO-like heading profile identify (track, start, span)
against the 24 reference racing lines?  CPU-only, ~minutes.

Method (sliding-window heading-profile matching, rotation invariant):
  map:   periodic cubic spline of the 1,001-pt racing line -> heading theta(s) every DS metres,
         unwrapped, extended over two laps so windows may wrap the start/finish line.
  clip:  heading(t) and distance(t)=int speed dt from telemetry (stand-in for VO output),
         corrupted by a VO-like noise model (distance scale error, white heading noise,
         heading random walk, constant yaw-rate bias), resampled every DS metres.
  score: for every track, every start index i, every distance-scale hypothesis k:
         A) 'demean'  : MSE of (theta[i:i+n] - h) after removing the best constant offset
                        (= free rotation of the path)
         B) 'detrend' : additionally remove the best linear trend (absorbs a yaw-rate bias)
         computed in O(N log N) per (track, k) with FFT cross-correlation + cumulative sums.
  decode: argmin over (track, i, k)  -> track, start metres, span = n_k * DS.
Seen tracks: real telemetry of 600 train clips (30 per track, 20 tracks).
Unseen tracks (dutch, saudi, miami, sao paulo) + all 24: synthetic clips cut from the map itself
with lengths drawn from the train-length distribution (telemetry path == map arc, EDA finding 1).
"""
import numpy as np, pandas as pd, glob, os, sys, json, time
from scipy.interpolate import CubicSpline
from scipy.signal import fftconvolve
from multiprocessing import Pool

DS = 2.0
TRACKS = "/Users/somaditya/cv-kaggle/f1/data/meta/tracks"
SUB = "/Users/somaditya/cv-kaggle/f1/output/research/C_scripts/clip_subset.pkl"
OUT = "/Users/somaditya/cv-kaggle/f1/output/research/C_scripts/results"
UNSEEN = ["2025_dutch", "2025_saudi_arabian", "2025_miami", "2025_são_paulo"]
QS = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
SCALES = np.round(np.arange(0.80, 1.2001, 0.02), 3)

NOISE = {  # sigma_scale (fraction), white heading (deg/sample@2m), random walk (deg/sqrt(100m)), yaw-rate bias (deg/100m, sd)
    "clean":    (0.00, 0.0, 0.0, 0.0),
    "mild":     (0.02, 1.0, 1.0, 0.5),
    "moderate": (0.05, 2.0, 3.0, 2.0),
    "severe":   (0.10, 5.0, 8.0, 5.0),
}


def load_maps():
    maps = {}
    for f in sorted(glob.glob(f"{TRACKS}/*.csv")):
        d = pd.read_csv(f)
        name = d.track.iloc[0]
        xy = d[["x_m", "y_m"]].to_numpy(float)
        seg = np.hypot(*np.diff(xy, axis=0).T)
        s = np.r_[0, np.cumsum(seg)]
        L = s[-1]
        xy[-1] = xy[0]
        cs = CubicSpline(s, xy, bc_type="periodic")
        N = int(np.floor(L / DS))
        sg = np.arange(N) * (L / N)            # exact periodic grid, step ~DS
        dx, dy = cs(sg, 1).T
        th = np.unwrap(np.arctan2(dy, dx))
        turn = np.unwrap(np.r_[th, np.arctan2(dy[0], dx[0])])[-1] - th[0]  # total turning (+-2pi)
        ext = np.r_[th, th + turn]
        maps[name] = dict(L=L, N=N, step=L / N, th=th, ext=ext, cs=cs,
                          c1=np.r_[0, np.cumsum(ext)], c2=np.r_[0, np.cumsum(ext ** 2)],
                          cj=np.r_[0, np.cumsum(np.arange(len(ext)) * ext)])
    return maps


def observe(dist, head_rad, cfg, rng):
    """Resample to DS grid in *observed* distance, then add heading noise on that grid."""
    ss, sw, srw, sb = NOISE[cfg]
    k = 1.0 + rng.normal(0, ss)
    d_obs = dist * k
    g = np.arange(0, d_obs[-1], DS)
    h = np.interp(g, d_obs, head_rad)
    n = len(g)
    if sw > 0:
        h = h + np.deg2rad(sw) * rng.normal(size=n)
    if srw > 0:
        h = h + np.deg2rad(srw) * np.sqrt(DS / 100.0) * np.cumsum(rng.normal(size=n))
    if sb > 0:
        h = h + np.deg2rad(rng.normal(0, sb)) * g / 100.0
    return g, h, k


def score_all(maps, g_obs, h_obs, scales):
    """Return dict track -> (best_mse_demean[k, i], best_mse_detrend[k, i]) minimised later."""
    res = {}
    for name, m in maps.items():
        N, step, ext = m["N"], m["step"], m["ext"]
        A = np.full((len(scales), N), np.inf)
        B = np.full((len(scales), N), np.inf)
        for ki, k in enumerate(scales):
            # hypothesis: true distance = observed / k ; resample on the map's grid step
            dtrue_end = g_obs[-1] / k
            n = int(np.floor(dtrue_end / step)) + 1
            if n < 8 or n > N:
                continue
            gt = np.arange(n) * step * k             # where in observed distance each map sample lies
            h = np.interp(gt, g_obs, h_obs)
            hc = h - h.mean()
            sh2 = (hc ** 2).sum()
            cross = fftconvolve(ext[: N + n - 1], hc[::-1], mode="valid")[:N]  # sum_j theta[i+j] hc_j
            i = np.arange(N)
            s1 = m["c1"][i + n] - m["c1"][i]
            s2 = m["c2"][i + n] - m["c2"][i]
            mse_a = (s2 - s1 ** 2 / n - 2 * cross + sh2) / n
            # detrend: residual r_j = theta[i+j] - h_j ; remove a + b*(j - jbar)
            j = np.arange(n); jbar = j.mean(); sjj = ((j - jbar) ** 2).sum()
            sjt = (m["cj"][i + n] - m["cj"][i]) - i * s1           # sum_j j*theta[i+j]
            sjr = sjt - jbar * s1 - ((j - jbar) * h).sum()
            mse_b = mse_a - sjr ** 2 / sjj / n
            A[ki] = mse_a
            B[ki] = mse_b
        res[name] = (A, B)
    return res


def decode(maps, res, scales, which):
    best = (np.inf, None, None, None)
    per_track = {}
    for name, (A, B) in res.items():
        M = A if which == 0 else B
        ki, i = np.unravel_index(np.argmin(M), M.shape)
        per_track[name] = M[ki, i]
        if M[ki, i] < best[0]:
            best = (M[ki, i], name, i, ki)
    return best, per_track


def procrustes_err(P, Q):
    """Normalised RMS residual after best similarity transform mapping P onto Q (Umeyama)."""
    P = P - P.mean(0); Q = Q - Q.mean(0)
    U, S, Vt = np.linalg.svd(P.T @ Q)
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.diag([1, d])
    R = U @ D @ Vt
    sc = (S * np.diag(D)).sum() / (P ** 2).sum()
    r = sc * P @ R - Q
    return float(np.sqrt((r ** 2).sum(1).mean() / (Q ** 2).sum(1).mean()))


def circ_err(a, b, L):
    d = abs(a - b) % L
    return min(d, L - d)


MAPS = None


def _init():
    global MAPS
    MAPS = load_maps()


def run_clip(args):
    item, cfg, seed = args
    maps = MAPS
    rng = np.random.default_rng(seed)
    g, h, k_true = observe(item["dist"], item["head"], cfg, rng)
    scales = np.array([1.0]) if cfg == "clean" else SCALES
    res = score_all(maps, g, h, scales)
    out = dict(track=item["track"], cfg=cfg, length=item["dist"][-1], turn=item["turn"],
               k_true=k_true, src=item["src"])
    tm = maps[item["track"]]
    true_pts = tm["cs"]((item["s0"] + item["dq"]) % tm["L"])
    dq_obs = item["dq"] * k_true
    vx = np.r_[0, np.cumsum(DS * np.cos(h[:-1]))]; vy = np.r_[0, np.cumsum(DS * np.sin(h[:-1]))]
    vo_pts = np.c_[np.interp(dq_obs, g, vx), np.interp(dq_obs, g, vy)]
    out["path_err_vo"] = procrustes_err(vo_pts, true_pts)
    for wi, w in enumerate(["demean", "detrend"]):
        (mse, tr, i, ki), per = decode(maps, res, scales, wi)
        m = maps[tr]
        start = i * m["step"]
        span = (np.floor(g[-1] / scales[ki] / m["step"])) * m["step"]
        order = sorted(per, key=per.get)
        out[w] = dict(pred=tr, ok=tr == item["track"], top3=item["track"] in order[:3],
                      start_err=circ_err(start, item["s0"], maps[item["track"]]["L"]) if tr == item["track"] else np.nan,
                      span_err=abs(span - item["dist"][-1]),
                      path_err_snap=procrustes_err(m["cs"]((start + dq_obs / scales[ki]) % m["L"]), true_pts),
                      margin=float(np.log(per[order[1]] / per[order[0]])))
    return out


def total_turn(dist, head):
    """Total absolute turning (deg) of the heading profile sampled every 10 m (robust to sample jitter)."""
    g = np.arange(0, dist[-1], 10.0)
    return float(np.rad2deg(np.abs(np.diff(np.interp(g, dist, head))).sum()))


def build_items(maps, rng):
    d = pd.read_pickle(SUB)
    sel, tel = d["sel"], d["tel"]
    items = []
    for cid, t in tel.groupby("clip_id"):
        r = sel[sel.clip_id == cid].iloc[0]
        t = t.sort_values("t_s")
        v = t.speed_mps.to_numpy(); tt = t.t_s.to_numpy()
        dist = np.r_[0, np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(tt))]
        head = np.deg2rad(t.heading_deg.to_numpy())
        L = maps[r.track]["L"]
        dq = np.interp(QS * tt[-1], tt, dist)
        items.append(dict(track=r.track, dist=dist, head=head, s0=r.fraction_start * L, dq=dq,
                          turn=total_turn(dist, head), src="telemetry"))
    lens = np.array([it["dist"][-1] for it in items])
    # synthetic clips from the maps (all 24 tracks; the 4 unseen ones are the point)
    for name, m in maps.items():
        for _ in range(30 if name in UNSEEN else 10):
            Lc = rng.choice(lens)
            s0 = rng.uniform(0, m["L"])
            sd = np.arange(0, Lc, 0.5)
            dx, dy = m["cs"]((s0 + sd) % m["L"], 1).T
            head = np.unwrap(np.arctan2(dy, dx))
            items.append(dict(track=name, dist=sd, head=head - head[0], s0=s0, dq=QS * sd[-1],
                              turn=total_turn(sd, head), src="map_synth"))
    return items


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    maps = load_maps()
    print({k: round(v["L"]) for k, v in maps.items()})
    rng = np.random.default_rng(1)
    items = build_items(maps, rng)
    print("items", len(items), "telemetry", sum(i["src"] == "telemetry" for i in items))
    cfgs = sys.argv[1:] or list(NOISE)
    jobs = [(it, c, 1000 * ci + ii) for ci, c in enumerate(cfgs) for ii, it in enumerate(items)]
    with Pool(8, initializer=_init) as p:
        rows = p.map(run_clip, jobs, chunksize=8)
    flat = []
    for r in rows:
        for w in ["demean", "detrend"]:
            flat.append(dict(track=r["track"], cfg=r["cfg"], src=r["src"], length=r["length"], turn=r["turn"],
                             k_true=r["k_true"], path_err_vo=r["path_err_vo"], method=w, **r[w]))
    df = pd.DataFrame(flat)
    df.to_csv(f"{OUT}/feasibility_rows.csv", index=False)
    print("elapsed %.0f s" % (time.time() - t0))
