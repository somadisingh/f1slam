"""Geometry map-matching for circuits without training video (Track B4).

Per clip: yaw rate every 0.2 s from the learned flow-grid regressor (src/motion_reg.py features). Per candidate
circuit: 5 m bins along the racing line with curvature k(s) and a physics speed profile v(s)
(src/speed_from_map.py, parameters fitted on the seen circuits). HMM over bins:
  transition  D ~ N(v(s) dt / 5, (CV v dt / 5 + S0)^2), D >= 0      (no start/finish crossing)
  emission    yaw_obs ~ N(k(s) v(s), SIG^2)
Forward log-likelihood -> circuit evidence; Viterbi -> positions -> fs, fe, f25..f75 (T = n_frames / 50).
Fragments (groups of clips at the same place from src/unseen_cluster.py) pool their clips' evidence; each fragment
takes the circuit with the highest summed log-likelihood.
Validation ("sim"): two triples of seen circuits play the unseen ones -- yaw model retrained without those 6
circuits; candidates = the triple's 3 maps; scored with the official metric (track-weighted).
Usage: env/bin/python -u -I src/geo_match.py <data_dir> <flow_train_dir> <flow_geo_dir> <clips.csv>
         <openset_dir> <out_dir>
"""
import os
import pickle
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metric import score  # noqa: E402
from speed_from_map import curvature, profile, resample  # noqa: E402
from submission import TRACKS, track_csv  # noqa: E402

PHYS = np.array([32.1029, 0.005, 16.2825, 10.0806, 0.0035, 98.5758])  # fitted locally (LOCO 4.4 %)
DS, CV, S0, SIG = 5.0, 0.15, 0.6, 0.18
QS = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
UNSEEN = ["2025_dutch", "2025_miami", "2025_são_paulo"]
W_AUDIO = float(os.environ.get("GEO_W", "0"))  # weight of the per-step audio speed in the transition mean
SPEED = os.environ.get("GEO_SPEED")  # parquet clip_id, t, v from src/speed_predict.py
TRIPLES = [("2025_hungarian", "2025_singapore", "2025_british"), ("2025_japanese", "2025_canadian", "2025_bahrain")]
G = {}


def load_flow(d):
    sh = [np.load(p) for p in sorted(Path(d).glob("shard_*.npz"))]
    ids = np.concatenate([s["clip_ids"] for s in sh])
    lens = np.concatenate([np.diff(s["offsets"]) for s in sh])
    return ids, np.concatenate([[0], np.cumsum(lens)]), np.concatenate([s["t"] for s in sh]), \
        np.concatenate([s["F"] for s in sh]).astype(np.float32)


def yaw_targets(ids, off, t, data):
    tel = pd.read_csv(data / "train_telemetry.csv", usecols=["clip_id", "t_s", "heading_deg"])
    tel = tel[tel.clip_id.isin(set(ids))]
    H = {c: (g.t_s.to_numpy(), np.unwrap(np.deg2rad(g.heading_deg.to_numpy()))) for c, g in tel.groupby("clip_id")}
    y = np.full(len(t), np.nan, np.float32)
    for i, c in enumerate(ids):
        if c in H:
            tt, hh = H[c]
            ti = t[off[i]:off[i + 1]]
            y[off[i]:off[i + 1]] = (np.interp(ti + 0.1, tt, hh) - np.interp(ti - 0.1, tt, hh)) / 0.2
    return y


def decode(yaw, times, circ, vobs=None):
    k, v = G["k"][circ], G["v"][circ]
    nb = len(k)
    mu_y = k * v
    le = -0.5 * ((yaw[:, None] - mu_y[None]) / SIG) ** 2  # (n, nb)
    dt = 0.2
    mu = v * dt / DS
    sd = CV * mu + S0
    vmax_obs = 0.0 if vobs is None else float(np.max(vobs)) * dt / DS
    Dm = int(np.ceil(max(mu.max(), vmax_obs) + 4 * sd.max()))
    d = np.arange(Dm + 1)

    def trans(i):
        """log p(D | source bin) for the step into frame i; audio speed blended in when available."""
        m = mu if vobs is None else (W_AUDIO * vobs[i] + (1 - W_AUDIO) * v) * dt / DS
        s_ = CV * m + S0
        lt_ = -0.5 * ((d[None] - m[:, None]) / s_[:, None]) ** 2
        return lt_ - np.logaddexp.reduce(lt_, axis=1, keepdims=True)

    lt = trans(0)
    fwd = le[0] - np.log(nb)
    vit = fwd.copy()
    bps = []
    for i in range(1, len(yaw)):
        if vobs is not None:
            lt = trans(i)
        F = np.full((Dm + 1, nb), -np.inf)
        V = np.full((Dm + 1, nb), -np.inf)
        for dd in range(Dm + 1):
            F[dd, dd:] = fwd[:nb - dd] + lt[:nb - dd, dd]
            V[dd, dd:] = vit[:nb - dd] + lt[:nb - dd, dd]
        fwd = np.logaddexp.reduce(F, axis=0) + le[i]
        bp = V.argmax(0)
        vit = V[bp, np.arange(nb)] + le[i]
        bps.append(bp)
    b = int(vit.argmax())
    path = [b]
    for bp in reversed(bps):
        b -= int(bp[b])
        path.append(b)
    return float(np.logaddexp.reduce(fwd)), np.array(path[::-1])


def clip_job(args):
    cid, yaw, times, nframes, cands = args[:5]
    vobs = args[5] if len(args) > 5 else None
    out = {}
    for c in cands:
        ll, path = decode(yaw, times, c, vobs)
        L, v = G["L"][c], G["v"][c]
        pos = (path + 0.5) * DS
        T = nframes / 50.0
        w = 0.0 if vobs is None else W_AUDIO
        v0 = w * (vobs[0] if vobs is not None else 0) + (1 - w) * v[path[0]]
        v1 = w * (vobs[-1] if vobs is not None else 0) + (1 - w) * v[path[-1]]
        p0 = pos[0] - v0 * times[0]
        pe = pos[-1] + v1 * (T - times[-1])
        tt = np.r_[0.0, times, T]
        pp = np.maximum.accumulate(np.clip(np.r_[p0, pos, pe], 0, L))
        out[c] = dict(ll=ll, fs=pp[0] / L, fe=pp[-1] / L, f6=np.interp(QS * T, tt, pp) / L)
        if isinstance(cid, tuple):  # a chain (GEO_CHAIN): keep the trajectory for its members
            out[c].update(tt=tt, pp=pp, L=L)
    return cid, out


def chain_jobs(jobs, pairs_csv):
    """GEO_CHAIN: clips sharing exact footage (same lap, frame offsets from src/overlap_match.py) are decoded as one
    chain. Each member's yaw (and audio speed) is put on the chain's 0.2 s grid (mean over members covering a grid
    time); the chain job id is the tuple of (clip_id, start frame) of its members."""
    from collections import defaultdict, deque
    J = {j[0]: j for j in jobs}
    pr = pd.read_csv(pairs_csv)
    adj = defaultdict(list)
    for a, b, o in zip(pr.clip_a, pr.clip_b, pr.offset):
        if a in J and b in J and tuple(J[a][4]) == tuple(J[b][4]):
            adj[a].append((b, o)); adj[b].append((a, -o))
    pos, out, nch = {}, [], 0
    for j in jobs:
        s = j[0]
        if s in pos:
            continue
        if s not in adj:
            out.append(j)
            continue
        pos[s] = 0
        comp, q = [s], deque([s])
        while q:
            x = q.popleft()
            for y, o in adj[x]:
                if y not in pos:
                    pos[y] = pos[x] - o
                    comp.append(y); q.append(y)
        lo = min(pos[c] for c in comp)
        mem = {c: pos[c] - lo for c in comp}
        span = max(p + J[c][3] for c, p in mem.items())
        tg = 0.02 + 0.2 * np.arange(int((span / 50.0 - 0.02) / 0.2) + 1)
        has_v = all(len(J[c]) > 5 for c in comp)
        ys, vs, n = np.zeros(len(tg)), np.zeros(len(tg)), np.zeros(len(tg))
        for c, p in mem.items():
            yaw, times = J[c][1], J[c][2] + p / 50.0
            m = (tg >= times[0] - 0.1) & (tg <= times[-1] + 0.1)
            ys[m] += np.interp(tg[m], times, yaw)
            if has_v:
                vs[m] += np.interp(tg[m], times, J[c][5])
            n[m] += 1
        k = n > 0
        if not k.all():  # a gap would break the fixed 0.2 s step: keep the longest covered run
            idx = np.flatnonzero(k)
            runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
            r = max(runs, key=len)
            k = np.zeros(len(tg), bool); k[r] = True
        job = (tuple(sorted(mem.items())), ys[k] / n[k], tg[k], int(span), J[s][4])
        if has_v:
            job = job + (vs[k] / n[k],)
        out.append(job)
        nch += 1
    print(f"chains: {nch} chains covering {len(pos)} clips; {len(out) - nch} single clips", flush=True)
    return out


def expand_chains(res, nfr):
    out = {}
    for cid, o in res.items():
        if not isinstance(cid, tuple):
            out[cid] = o
            continue
        for c, p in cid:
            s0, T = p / 50.0, nfr[c] / 50.0
            out[c] = {k: dict(ll=d["ll"] / len(cid), fs=np.interp(s0, d["tt"], d["pp"]) / d["L"],
                              fe=np.interp(s0 + T, d["tt"], d["pp"]) / d["L"],
                              f6=np.interp(s0 + QS * T, d["tt"], d["pp"]) / d["L"]) for k, d in o.items()}
    return out


def rows_from(res, choice, maps):
    rows = []
    for cid, out in res.items():
        c = choice[cid]
        o = out[c]
        fr, xy = maps[c]
        r = dict(clip_id=cid, track=c, fraction_start=o["fs"], fraction_end=o["fe"])
        for j, f in enumerate(o["f6"]):
            r[f"x{j + 1}"], r[f"y{j + 1}"] = np.interp(f, fr, xy[:, 0]), np.interp(f, fr, xy[:, 1])
        rows.append(r)
    return pd.DataFrame(rows).set_index("clip_id")


def main():
    DATA, FT, FG, CLIPS, OS, OUT = map(Path, sys.argv[1:7])
    OUT.mkdir(parents=True, exist_ok=True)
    G["k"], G["v"], G["L"] = {}, {}, {}
    maps = {}
    for t in TRACKS:
        xy, L = resample(DATA, t)
        k, _ = curvature(xy)
        G["k"][t], G["v"][t], G["L"][t] = k, profile(k, PHYS), L
        m = pd.read_csv(track_csv(DATA, t))
        maps[t] = (m.fraction.to_numpy(), m[["x_m", "y_m"]].to_numpy())
    nfr = pd.read_csv(CLIPS).set_index("clip_id").n_frames
    tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
    # yaw models
    ids_t, off_t, t_t, F_t = load_flow(FT)
    y_t = yaw_targets(ids_t, off_t, t_t, DATA)
    trk_t = np.repeat(tr.track.reindex(ids_t).to_numpy(), np.diff(off_t))
    simc = [c for tri in TRIPLES for c in tri]
    ok = np.isfinite(y_t)
    hp = dict(max_iter=400, learning_rate=0.08, max_leaf_nodes=63, l2_regularization=1.0)
    m_sim = HistGradientBoostingRegressor(**hp).fit(F_t[ok & ~np.isin(trk_t, simc)], y_t[ok & ~np.isin(trk_t, simc)])
    m_full = HistGradientBoostingRegressor(**hp).fit(F_t[ok], y_t[ok])
    print("yaw models fitted", flush=True)
    ids_g, off_g, t_g, F_g = load_flow(FG)
    is_train = np.array([c in tr.index for c in ids_g])
    yaw_g = np.where(np.repeat(is_train, np.diff(off_g)), m_sim.predict(F_g), m_full.predict(F_g))
    spd = {}
    if SPEED and W_AUDIO > 0:
        sp = pd.read_parquet(SPEED)
        spd = {c: (g.t.to_numpy(), g.v.to_numpy()) for c, g in sp.groupby("clip_id")}
        print(f"audio speed for {len(spd)} clips, W={W_AUDIO}", flush=True)
    jobs = []
    for i, c in enumerate(ids_g):
        sl = slice(off_g[i], off_g[i + 1])
        if off_g[i + 1] - off_g[i] < 3:
            continue
        if is_train[i]:
            trk = tr.at[c, "track"]
            cands = next(tri for tri in TRIPLES if trk in tri)
        else:
            cands = UNSEEN
        job = (c, yaw_g[sl], t_g[sl], int(nfr[c]), cands)
        if SPEED and W_AUDIO > 0 and c in spd:
            ts, vs = spd[c]
            job = job + (np.interp(t_g[sl], ts, vs),)
        jobs.append(job)
    if os.environ.get("GEO_CHAIN"):
        jobs = chain_jobs(jobs, os.environ["GEO_CHAIN"])
    with get_context("fork").Pool(20) as pool:
        res = dict(pool.imap_unordered(clip_job, jobs, chunksize=8))
    if os.environ.get("GEO_CHAIN"):
        res = expand_chains(res, nfr)
    print(f"decoded {len(res)} clips", flush=True)
    pickle.dump(res, open(OUT / "geo_res.pkl", "wb"))
    # ---- sim evaluation
    tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m"])
    L = {t: G["L"][t] for t in TRACKS}
    for gi, tri in enumerate(TRIPLES):
        sim = {c: o for c, o in res.items() if c in tr.index and tr.at[c, "track"] in tri}
        clip_choice = {c: max(o, key=lambda k: o[k]["ll"]) for c, o in sim.items()}
        gfile = OS / f"sim_groups_{gi}.csv"
        frag_choice = dict(clip_choice)
        if gfile.exists():
            gr = pd.read_csv(gfile).set_index("clip_id").group
            for g_, cl in gr[gr.index.isin(sim.keys())].groupby(gr[gr.index.isin(sim.keys())]):
                tot = {c: sum(sim[x][c]["ll"] for x in cl.index) for c in tri}
                best = max(tot, key=tot.get)
                for x in cl.index:
                    frag_choice[x] = best
        for name, ch in (("clip-level", clip_choice), ("fragment-level", frag_choice)):
            pred = rows_from(sim, ch, maps)
            tp = {}
            for cid, g in tel[tel.clip_id.isin(pred.index)].groupby("clip_id"):
                full = g[["x_m", "y_m"]].to_numpy()
                T = tr.at[cid, "duration_s"]
                tp[cid] = (np.c_[np.interp(QS * T, g.t_s, full[:, 0]), np.interp(QS * T, g.t_s, full[:, 1])], full)
            s, per = score(pred, tr, L, tp)
            okk = per.ok
            print(f"[sim {tri} {name}] score (track-weighted over the 3) {s:.4f}, circuit acc {okk.mean():.3f}, "
                  f"start err med {per.e_start[okk].median():.0f} m, s_start {per.s_start[okk].mean():.3f}, "
                  f"s_span {per.s_span[okk].mean():.3f}, s_path {per.s_path[okk].mean():.3f}", flush=True)
            print("    per circuit:", per.groupby("track").agg(acc=("ok", "mean"), sc=("score", "mean")).round(3).to_dict(),
                  flush=True)
    # ---- test
    te = {c: o for c, o in res.items() if c not in tr.index}
    choice = {c: max(o, key=lambda k: o[k]["ll"]) for c, o in te.items()}
    gr = pd.read_csv(OS / "unseen_groups.csv").set_index("clip_id").group
    for g_, cl in gr[gr.index.isin(te.keys())].groupby(gr[gr.index.isin(te.keys())]):
        tot = {c: sum(te[x][c]["ll"] for x in cl.index) for c in UNSEEN}
        best = max(tot, key=tot.get)
        for x in cl.index:
            choice[x] = best
    pred = rows_from(te, choice, maps)
    pred.to_csv(OUT / "geo_test.csv")
    print("[test] clips per circuit:", pred.track.value_counts().to_dict(), "(São Paulo expected 1,747)", flush=True)


if __name__ == "__main__":
    main()
