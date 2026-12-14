"""Self-refinement of unseen-circuit placements with pseudo-labels (after src/geo_match.py + src/geo_assign.py).

Geometry gives each unseen clip a circuit and a noisy trajectory (fs, f25..f75, fe). Clips from different laps pass
the same places, so: per circuit, every sampled frame (5 fps MegaLoc PCA-512) of every clip gets a pseudo lap
position by interpolating its clip's trajectory; then each clip is re-localised exactly like A1 (kNN among the
OTHER clips' frames of the same circuit + the A1 HMM, with the physics speed profile as the transition prior).
Averaging many neighbours' independent errors should shrink per-clip position noise. Repeated ROUNDS times.
Validation: the two simulated triples (initial placements from the same geometry pipeline), scored with the
official metric before and after each round.
Usage: env/bin/python -u -I src/pseudo_refine.py <data_dir> <emb_dir> <geo_dir> <openset_dir> <out_dir>
"""
import os
import pickle
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a1_hmm  # noqa: E402
from chain_a1 import build_arrays, components, member_preds  # noqa: E402
from geo_assign import frag_stats, search  # noqa: E402
from geo_match import PHYS, QS, TRIPLES, rows_from  # noqa: E402
from metric import score  # noqa: E402
from speed_from_map import curvature, profile, resample  # noqa: E402
from submission import TRACKS  # noqa: E402

K, ROUNDS = 32, 2
CHAIN = os.environ.get("REFINE_CHAIN")  # pairs_same.csv: decode clips sharing footage as one chain (src/chain_a1.py)
PAIRS = None


def knots(o, T):
    return np.r_[0.0, QS * T, T], np.r_[o["fs"], o["f6"], o["fe"]]


def refine_round(preds, z, pos_of, maps, prof):
    """preds: {clip_id: dict(track, fs, fe, f6)}. Returns new preds after one kNN+HMM round."""
    ids_all, off_all, fidx_all, emb, nfr_all = z
    clips = list(preds)
    idx = np.array([pos_of[c] for c in clips])
    lens = off_all[idx + 1] - off_all[idx]
    off = np.r_[0, np.cumsum(lens)]
    rows = np.concatenate([np.arange(off_all[i], off_all[i + 1]) for i in idx])
    fidx = fidx_all[rows]
    fclip = np.repeat(np.arange(len(clips)), lens)
    # pseudo fraction per frame
    pf = np.empty(len(rows), np.float32)
    for k, c in enumerate(clips):
        T = nfr_all[idx[k]] / 50.0
        kt, kf = knots(preds[c], T)
        pf[off[k]:off[k + 1]] = np.interp(fidx[off[k]:off[k + 1]] / 50.0, kt, kf)
    trk = np.array([TRACKS.index(preds[c]["track"]) for c in clips])
    ftrk = np.repeat(trk, lens)
    X = torch.from_numpy(emb[rows].astype(np.float32))
    nt = np.full((len(rows), K), -1, np.int16)
    nf = np.full((len(rows), K), np.nan, np.float32)
    ns = np.zeros((len(rows), K), np.float16)
    for t in np.unique(trk):
        r = np.where(ftrk == t)[0]
        Xr = X[r]
        fc = torch.from_numpy(fclip[r])
        for b in range(0, len(r), 2048):
            S = Xr[b:b + 2048] @ Xr.T
            S[fc[b:b + 2048][:, None] == fc[None]] = -2.0  # never the clip itself
            s, j = S.topk(K, dim=1)
            j = r[j.numpy()]
            nt[r[b:b + 2048]], nf[r[b:b + 2048]], ns[r[b:b + 2048]] = t, pf[j], s.numpy().astype(np.float16)
    a1_hmm.G.update(off=off, fidx=fidx, nframes=nfr_all[idx], nt=nt, nf=nf, ns=ns, maps=maps, prof=prof,
                    B_all=sum(int(np.ceil(maps[TRACKS[t]][2] / 5.0)) for t in np.unique(trk)))
    with get_context("fork").Pool(20) as pool:
        res = dict(pool.imap_unordered(a1_hmm.decode_clip, range(len(clips)), chunksize=8))
    new = {}
    for k, c in enumerate(clips):
        o = res[k].get(trk[k])
        new[c] = dict(track=preds[c]["track"], fs=o["fs"], fe=o["fe"], f6=o["f6"]) if o else preds[c]
    if CHAIN:  # chains of clips on the same (predicted) circuit replace their members' single-clip decodes
        ci = {c: k for k, c in enumerate(clips)}
        pr_ = PAIRS[PAIRS.clip_a.isin(ci) & PAIRS.clip_b.isin(ci)]
        pr_ = pr_[[preds[a]["track"] == preds[b]["track"] for a, b in zip(pr_.clip_a, pr_.clip_b)]]
        comps = components(pr_, set(ci))
        a1_hmm.G.update(build_arrays(comps, ci, off, fidx, nfr_all[idx], nt, nf, ns), TRAJ=True)
        with get_context("fork").Pool(20) as pool:
            cres = dict(pool.imap_unordered(a1_hmm.decode_clip, range(len(comps)), chunksize=4))
        zc = {"n_frames": nfr_all[idx]}
        mp = member_preds(comps, cres, zc, ci, maps, path="pp")
        for c, r in mp.items():
            if r["track"] == preds[c]["track"]:
                new[c] = dict(track=r["track"], fs=r["fraction_start"], fe=r["fraction_end"],
                              f6=np.array([r[f"f{int(q * 100)}"] for q in QS]))
        a1_hmm.G["TRAJ"] = False
    return new


def to_df(preds, maps):
    rows = []
    for c, o in preds.items():
        fr, xy, _ = maps[o["track"]]
        r = dict(clip_id=c, track=o["track"], fraction_start=o["fs"], fraction_end=o["fe"])
        for j, f in enumerate(o["f6"]):
            r[f"x{j + 1}"], r[f"y{j + 1}"] = np.interp(f, fr, xy[:, 0]), np.interp(f, fr, xy[:, 1])
        rows.append(r)
    return pd.DataFrame(rows).set_index("clip_id")


def main():
    global PAIRS
    DATA, E, GD, OS, OUT = map(Path, sys.argv[1:6])
    if CHAIN:
        PAIRS = pd.read_csv(CHAIN)
    OUT.mkdir(parents=True, exist_ok=True)
    zz = np.load(E / "a1_frames.npz")
    ids_all = zz["clip_ids"]
    z = (ids_all, zz["offsets"], zz["frame_idx"], zz["emb"], zz["n_frames"])
    pos_of = {c: i for i, c in enumerate(ids_all)}
    maps = a1_hmm.load_maps(DATA)
    prof = {}
    for t in TRACKS:
        xy, L = resample(DATA, t)
        v = profile(curvature(xy)[0], PHYS)
        nb = int(np.ceil(maps[t][2] / 5.0))
        prof[t] = np.r_[v, np.full(max(0, nb - len(v)), v[-1])][:nb]
    res = pickle.load(open(GD / "geo_res.pkl", "rb"))
    tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
    tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m"])
    L = {t: maps[t][2] for t in TRACKS}

    def evaluate(preds, label):
        pred = to_df(preds, maps)
        tp = {}
        for cid, g in tel[tel.clip_id.isin(pred.index)].groupby("clip_id"):
            full = g[["x_m", "y_m"]].to_numpy()
            T = tr.at[cid, "duration_s"]
            tp[cid] = (np.c_[np.interp(QS * T, g.t_s, full[:, 0]), np.interp(QS * T, g.t_s, full[:, 1])], full)
        s, per = score(pred, tr, L, tp)
        per.assign(label=label).to_parquet(OUT / f"sim_per_{label.replace(' ', '_')}_{gi_[0]}.parquet")
        ok = per.ok
        print(f"  [{label}] score {s:.4f}, circuit acc {ok.mean():.3f}, start med {per.e_start[ok].median():.1f} m, "
              f"span med {per.e_span[ok].median():.1f} m, s_start {per.s_start[ok].mean():.3f}, "
              f"s_span {per.s_span[ok].mean():.3f}, s_path {per.s_path[ok].mean():.3f}", flush=True)
        return s

    gi_ = [0]
    for gi, tri in enumerate(TRIPLES):
        gi_[0] = gi
        sim = {c: o for c, o in res.items() if c in tr.index and tr.at[c, "track"] in tri}
        gr = pd.read_csv(OS / f"sim_groups_{gi}.csv").set_index("clip_id").group
        gr = gr[gr.index.isin(sim.keys())]
        # circuit assignment: from this run's geometry, or held fixed from another run (ASSIGN_GD = its geo dir),
        # so that only the positions change -- mirrors the test set, where the assignment is unchanged
        ag = Path(os.environ["ASSIGN_GD"]) if os.environ.get("ASSIGN_GD") else None
        res_a = pickle.load(open(ag / "geo_res.pkl", "rb")) if ag else res
        sim_a = {c: res_a[c] for c in sim if c in res_a}
        F = frag_stats(sim_a, gr[gr.index.isin(sim_a.keys())], list(tri), L)
        a = search(F, list(tri), {})
        preds = {x: dict(track=a[f], **{k: sim[x][a[f]][k] for k in ("fs", "fe", "f6")}) for f in F for x in F[f]["clips"]}
        print(f"[sim {tri}]", flush=True)
        evaluate(preds, "geometry")
        for r in range(ROUNDS):
            preds = refine_round(preds, z, pos_of, maps, prof)
            evaluate(preds, f"refined round {r + 1}")
    # test
    if os.environ.get("SIM_ONLY"):
        return
    geo = pd.read_csv(GD / "geo_test_assigned.csv").set_index("clip_id")
    preds = {c: dict(track=geo.at[c, "track"], **{k: res[c][geo.at[c, "track"]][k] for k in ("fs", "fe", "f6")})
             for c in geo.index}
    for r in range(ROUNDS):
        preds = refine_round(preds, z, pos_of, maps, prof)
    out = to_df(preds, maps)
    out.to_csv(OUT / "geo_test_refined.csv")
    print(f"[test] refined {len(out)} clips -> {OUT / 'geo_test_refined.csv'}", flush=True)


if __name__ == "__main__":
    main()
