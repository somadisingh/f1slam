"""Stream C, v2 feasibility under the OFFICIAL metric (published 2026-11-30).

Changes vs c1_feasibility.py (which is kept unchanged for the v1 numbers):
  * candidate set = 23 maps (2025_saudi_arabian never appears -> removed);
  * test-only (unseen) circuits = dutch, miami, sao paulo;
  * clips never cross the start/finish line (train.csv: 0/15,240 have end < start, none start > 0.99)
    -> windows that wrap are disallowed, synthetic clips are cut inside one lap;
  * official clip score:  track_ok * (0.10 + 0.25*s_start + 0.15*s_span + 0.50*s_path)
      s_start = max(0, 1 - |start_pred - start_true| [m, NOT circular] / 100)
      s_span  = max(0, 1 - |span_pred - span_true| [m] / 60)
      s_path  = max(0, 1 - e/0.20),  e = RMSE(similarity-fit(pred) -> true) / max(L_true, 5 m)
      L_true  = polyline length of the 6 true points (ASSUMPTION; the alternative 'whole clip length'
                roughly halves e and is reported as s_path_alt).
  * decoders:
      D0  max-product: argmin MSE over (track, start, scale); start/span at the argmin; path = VO.
      D1  Bayes: posterior p(k, scale, i) ~ exp(-n*MSE/(2 tau^2)); track = argmax_k P(k)*E[score | k]
          (E from the triangle-kernel-smoothed posteriors), start = argmax of posterior convolved with the
          100 m triangle, span = argmax of span posterior convolved with the 60 m triangle,
          path = map-snapped if >= 80% of within-track mass lies within +-50 m of the chosen start, else VO.
      ORACLE-TRACK: D1 restricted to the true track (what geometry gives once appearance names the track).
"""
import numpy as np, pandas as pd, os, sys, time
from multiprocessing import Pool
from scipy.signal import fftconvolve
from scipy.special import logsumexp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c1_feasibility as c1

OUT = c1.OUT
EXCLUDE = "2025_saudi_arabian"
UNSEEN = ["2025_dutch", "2025_miami", "2025_são_paulo"]
TAUS_DEG = [2.0, 4.0, 8.0]
W = dict(track=0.10, start=0.25, span=0.15, path=0.50)


def load_maps23():
    return {k: v for k, v in c1.load_maps().items() if k != EXCLUDE}


def score_grid(maps, g_obs, h_obs, scales, which):
    """track -> (MSE[scale, i] with wrapping windows = inf, n[scale])"""
    res = {}
    for name, m in maps.items():
        N, step, ext = m["N"], m["step"], m["ext"]
        M = np.full((len(scales), N), np.inf)
        ns = np.zeros(len(scales), int)
        for ki, k in enumerate(scales):
            n = int(np.floor(g_obs[-1] / k / step)) + 1
            if n < 8 or n > N:
                continue
            ns[ki] = n
            gt = np.arange(n) * step * k
            h = np.interp(gt, g_obs, h_obs)
            hc = h - h.mean()
            cross = fftconvolve(ext[: N + n - 1], hc[::-1], mode="valid")[:N]
            i = np.arange(N)
            s1 = m["c1"][i + n] - m["c1"][i]
            s2 = m["c2"][i + n] - m["c2"][i]
            mse = (s2 - s1 ** 2 / n - 2 * cross + (hc ** 2).sum()) / n
            if which == "detrend":
                j = np.arange(n); jbar = j.mean(); sjj = ((j - jbar) ** 2).sum()
                sjt = (m["cj"][i + n] - m["cj"][i]) - i * s1
                sjr = sjt - jbar * s1 - ((j - jbar) * h).sum()
                mse = mse - sjr ** 2 / sjj / n
            mse[N - n + 1:] = np.inf                      # no start/finish crossing
            M[ki] = np.maximum(mse, 0)
        res[name] = (M, ns)
    return res


def tri_conv(p, half_bins):
    """Expected triangle score sum_j p_j max(0, 1-|c-j|/half) for every candidate c (non-circular)."""
    k = np.maximum(0, 1 - np.abs(np.arange(-half_bins, half_bins + 1)) / half_bins)
    return np.convolve(p, k, mode="same")


def path_err(P, Q, denom):
    P0 = P - P.mean(0); Q0 = Q - Q.mean(0)
    U, S, Vt = np.linalg.svd(P0.T @ Q0)
    D = np.diag([1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    sc = (S * np.diag(D)).sum() / max((P0 ** 2).sum(), 1e-12)
    r = sc * P0 @ R - Q0
    return float(np.sqrt((r ** 2).sum(1).mean()) / max(denom, 5.0))


def s_lin(e, zero):
    return max(0.0, 1.0 - e / zero)


MAPS = None


def _init():
    global MAPS
    MAPS = load_maps23()


def evaluate(maps, res, scales, g, h, item, k_true, tau_deg, restrict=None, mode="bayes"):
    tm = maps[item["track"]]
    true_pts = tm["cs"](item["s0"] + item["dq"])
    seg = np.diff(true_pts, axis=0); Ltrue6 = np.hypot(*seg.T).sum()
    span_true = item["dist"][-1]
    dq_obs = item["dq"] * k_true
    vx = np.r_[0, np.cumsum(c1.DS * np.cos(h[:-1]))]; vy = np.r_[0, np.cumsum(c1.DS * np.sin(h[:-1]))]
    vo_pts = np.c_[np.interp(dq_obs, g, vx), np.interp(dq_obs, g, vy)]
    names = [restrict] if restrict else list(res)
    tau2 = np.deg2rad(tau_deg) ** 2
    if mode == "max":
        best = min(names, key=lambda t: res[t][0].min())
        M = res[best][0]; ki, i = np.unravel_index(np.argmin(M), M.shape)
        m = maps[best]
        start = i * m["step"]; span = g[-1] / scales[ki]
        use_snap = False
    else:
        logZ, info = {}, {}
        for t in names:
            M, ns = res[t]
            lp = -ns[:, None] * M / (2 * tau2)
            lZ = logsumexp(lp)
            p = np.exp(lp - lZ)
            m = maps[t]
            p_i = p.sum(0)
            es = tri_conv(p_i, int(round(100 / m["step"])))
            span_vals = g[-1] / scales
            p_s = p.sum(1)
            esp = np.array([(p_s * np.maximum(0, 1 - np.abs(v - span_vals) / 60)).sum() for v in span_vals])
            ic, kc = int(np.argmax(es)), int(np.argmax(esp))
            half = int(round(50 / m["step"]))
            conc = p_i[max(0, ic - half): ic + half + 1].sum()
            logZ[t] = lZ; info[t] = (ic, span_vals[kc], es[ic], esp[kc], conc)
        names_arr = list(logZ)
        lz = np.array([logZ[t] for t in names_arr]); Pk = np.exp(lz - logsumexp(lz))
        exp_score = np.array([W["track"] + W["start"] * info[t][2] + W["span"] * info[t][3] + W["path"] * 0.9
                              for t in names_arr])
        best = names_arr[int(np.argmax(Pk * exp_score))]
        ic, span, _, _, conc = info[best]
        m = maps[best]; start = ic * m["step"]
        use_snap = conc >= 0.8
    ok = best == item["track"]
    snap_pts = m["cs"](np.minimum(start + dq_obs * span / g[-1], m["L"]))
    p_vo = path_err(vo_pts, true_pts, Ltrue6)
    p_sn = path_err(snap_pts, true_pts, Ltrue6)
    p_use = p_sn if use_snap else p_vo
    s_start = s_lin(abs(start - item["s0"]), 100) if ok else 0
    s_span = s_lin(abs(span - span_true), 60) if ok else 0
    s_path = s_lin(p_use, 0.20) if ok else 0
    s_path_alt = s_lin(p_use * Ltrue6 / max(span_true, 5), 0.20) if ok else 0
    score = ok * (W["track"] + W["start"] * s_start + W["span"] * s_span + W["path"] * s_path)
    score_alt = ok * (W["track"] + W["start"] * s_start + W["span"] * s_span + W["path"] * s_path_alt)
    return dict(ok=ok, s_start=s_start, s_span=s_span, s_path=s_path, score=score, score_alt=score_alt,
                e_start=abs(start - item["s0"]) if ok else np.nan, e_span=abs(span - span_true),
                e_path_vo=p_vo, e_path_snap=p_sn, snapped=use_snap)


def run_clip(args):
    item, cfg, seed = args
    maps = MAPS
    rng = np.random.default_rng(seed)
    g, h, k_true = c1.observe(item["dist"], item["head"], cfg, rng)
    scales = np.array([1.0]) if cfg == "clean" else c1.SCALES
    rows = []
    for which in ["demean", "detrend"]:
        res = score_grid(maps, g, h, scales, which)
        base = dict(track=item["track"], src=item["src"], cfg=cfg, method=which, turn=item["turn"],
                    length=item["dist"][-1])
        rows.append(dict(base, decoder="D0_max", tau=np.nan, **evaluate(maps, res, scales, g, h, item, k_true, 4.0, mode="max")))
        for tau in TAUS_DEG:
            rows.append(dict(base, decoder="D1_bayes", tau=tau, **evaluate(maps, res, scales, g, h, item, k_true, tau)))
        rows.append(dict(base, decoder="oracle_track", tau=4.0,
                         **evaluate(maps, res, scales, g, h, item, k_true, 4.0, restrict=item["track"])))
    return rows


def build_items(maps, rng):
    d = pd.read_pickle(c1.SUB)
    sel, tel = d["sel"], d["tel"]
    items = []
    for cid, t in tel.groupby("clip_id"):
        r = sel[sel.clip_id == cid].iloc[0]
        t = t.sort_values("t_s")
        v = t.speed_mps.to_numpy(); tt = t.t_s.to_numpy()
        dist = np.r_[0, np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(tt))]
        head = np.deg2rad(t.heading_deg.to_numpy())
        L = maps[r.track]["L"]
        items.append(dict(track=r.track, dist=dist, head=head, s0=r.fraction_start * L,
                          dq=np.interp(c1.QS * tt[-1], tt, dist), turn=c1.total_turn(dist, head), src="telemetry"))
    lens = np.array([it["dist"][-1] for it in items])
    for name, m in maps.items():
        for _ in range(30 if name in UNSEEN else 10):
            Lc = rng.choice(lens)
            s0 = rng.uniform(0, m["L"] - Lc - 1)          # clips stay inside one lap
            sd = np.arange(0, Lc, 0.5)
            dx, dy = m["cs"](s0 + sd, 1).T
            head = np.unwrap(np.arctan2(dy, dx))
            items.append(dict(track=name, dist=sd, head=head - head[0], s0=s0, dq=c1.QS * sd[-1],
                              turn=c1.total_turn(sd, head), src="map_synth"))
    return items


if __name__ == "__main__":
    t0 = time.time()
    maps = load_maps23()
    items = build_items(maps, np.random.default_rng(1))
    cfgs = sys.argv[1:] or list(c1.NOISE)
    jobs = [(it, c, 1000 * ci + ii) for ci, c in enumerate(cfgs) for ii, it in enumerate(items)]
    with Pool(8, initializer=_init) as p:
        rows = p.map(run_clip, jobs, chunksize=8)
    df = pd.DataFrame([r for rr in rows for r in rr])
    df["group"] = np.where(df.src == "telemetry", "seen_telemetry",
                           np.where(df.track.isin(UNSEEN), "unseen3_synth", "seen_synth"))
    df.to_csv(f"{OUT}/official_rows.csv", index=False)
    order = [c for c in c1.NOISE if c in cfgs]
    t = df.groupby(["cfg", "method", "decoder", "tau", "group"], dropna=False).agg(
        n=("score", "size"), track_acc=("ok", "mean"), score=("score", "mean"), score_alt=("score_alt", "mean"),
        s_start=("s_start", "mean"), s_span=("s_span", "mean"), s_path=("s_path", "mean"),
        snapped=("snapped", "mean")).round(3)
    t = t.reindex(order, level=0)
    txt = "```\n" + t.to_string() + "\n```"
    # path: VO vs snapped (official normalisation), correct-track rows of oracle decoder
    o = df[(df.decoder == "oracle_track")]
    pt = o.groupby(["cfg", "method"]).agg(e_vo_med=("e_path_vo", "median"), e_snap_med=("e_path_snap", "median"),
                                          s_vo=("e_path_vo", lambda e: np.maximum(0, 1 - e / 0.2).mean()),
                                          s_snap=("e_path_snap", lambda e: np.maximum(0, 1 - e / 0.2).mean())).round(4)
    txt += "\n\nPath (oracle track): official e = RMSE/len6, s = max(0,1-e/0.2)\n```\n" + pt.reindex(order, level=0).to_string() + "\n```"
    open(f"{OUT}/official_summary.md", "w").write(txt)
    print(txt)
    print("elapsed %.0f s" % (time.time() - t0))
