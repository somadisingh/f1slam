"""Chain decoding for A1: clips that share exact footage (same lap, known frame offsets) are decoded as one longer
virtual clip, then each member reads its fraction_start / fraction_end / six points off the chain trajectory.

Links: work/overlap/pairs_same.csv (clip_a, clip_b, offset: frame t of a <-> frame t + offset of b). Components are
built separately among train clips (validation; linked train clips share a lap, hence a fold, so the cached kNN
already excludes their own lap) and among test clips (test chains never include train clips: those are handled by
the overlap branch, which takes priority in make_submission).
Super-clip: every member's sampled frames shifted onto the chain timeline, sorted, near-duplicates (< 0.02 s apart)
dropped; decoded with a1_hmm.decode_clip (same P, incl. REFINE); the chain's track = argmax chain likelihood.
Validation: OOF clips in train chains, scored before (single-clip A1) and after; printed track-weighted.
Usage: env/bin/python -u -I src/chain_a1.py <emb_dir> <data_dir> <a1_pred_dir> <pairs_same.csv> <out_dir> <desc>
       <workers> [P overrides k=v ...]
Writes <out_dir>/{oof,holdout,test}.parquet (= a1_pred_dir's with chain members overridden) and eval_oof.csv.
"""
import os
import sys
import time
from collections import defaultdict, deque
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a1_hmm  # noqa: E402
from a1_hmm import G, P, QS, load_maps, speed_profiles  # noqa: E402
from metric import score  # noqa: E402
from submission import TRACKS  # noqa: E402


def components(pairs, allowed):
    adj = defaultdict(list)
    for a, b, o in zip(pairs.clip_a, pairs.clip_b, pairs.offset):
        if a in allowed and b in allowed:
            adj[a].append((b, o)); adj[b].append((a, -o))
    pos, comps = {}, []
    for s in adj:
        if s in pos:
            continue
        pos[s] = 0
        comp, q = [s], deque([s])
        while q:
            x = q.popleft()
            for y, o in adj[x]:
                if y not in pos:
                    pos[y] = pos[x] - o  # chain frame of y's frame 0
                    comp.append(y); q.append(y)
        lo = min(pos[c] for c in comp)
        comps.append({c: pos[c] - lo for c in comp})
    return comps


def build(comps, ci, z, kn):
    """Super-clip arrays for the decoder."""
    return build_arrays(comps, ci, z["offsets"], z["frame_idx"], z["n_frames"], kn["nbr_track"], kn["nbr_frac"],
                        kn["nbr_sim"], kn.get("nbr_lap"))


def build_arrays(comps, ci, off_all, fidx_all, nfr, NT, NF, NS, NL=None):
    off, fidx, nframes, nt, nf, ns, nl = [0], [], [], [], [], [], []
    for comp in comps:
        rows, t = [], []
        for c, p in comp.items():
            i = ci[c]
            r = np.arange(off_all[i], off_all[i + 1])
            rows.append(r); t.append(fidx_all[r] + p)
        rows, t = np.concatenate(rows), np.concatenate(t)
        o = np.argsort(t, kind="stable")
        rows, t = rows[o], t[o]
        keep = np.r_[True, np.diff(t) >= 1]  # < 0.02 s apart -> same instant
        rows, t = rows[keep], t[keep]
        fidx.append(t); nt.append(NT[rows]); nf.append(NF[rows]); ns.append(NS[rows])
        if NL is not None:
            nl.append(NL[rows])
        nframes.append(max(p + nfr[ci[c]] for c, p in comp.items()))
        off.append(off[-1] + len(rows))
    out = dict(off=np.array(off), fidx=np.concatenate(fidx), nframes=np.array(nframes), nt=np.concatenate(nt),
               nf=np.concatenate(nf), ns=np.concatenate(ns))
    if NL is not None:
        out["nl"] = np.concatenate(nl)
    return out


def member_preds(comps, res, z, ci, maps, path=None):
    out = {}
    for j, comp in enumerate(comps):
        o = res[j]
        if not o:
            continue
        k = max(o, key=lambda k: o[k]["ll"])
        d = o[k]
        tt, pp, pr, L = d["tt"], d["pp"], d["pr"], d["L"]
        fr, xy, _ = maps[TRACKS[k]]
        for c, p in comp.items():
            s0, T = p / 50.0, z["n_frames"][ci[c]] / 50.0
            fs, fe = np.interp(s0, tt, pp) / L, np.interp(s0 + T, tt, pp) / L
            f6 = np.interp(s0 + QS * T, tt, pp if (path or os.environ.get("CHAIN_PATH")) == "pp" else pr) / L
            r = dict(track=TRACKS[k], fraction_start=fs, fraction_end=fe)
            for q, f in zip(QS, f6):
                r[f"f{int(q * 100)}"] = f
            for i, f in enumerate(f6):
                r[f"x{i + 1}"], r[f"y{i + 1}"] = np.interp(f, fr, xy[:, 0]), np.interp(f, fr, xy[:, 1])
            out[c] = r
    return out


def evaluate(pred, tr, tel, L, label):
    tp = {}
    for cid, g in tel[tel.clip_id.isin(pred.index)].groupby("clip_id"):
        full = g[["x_m", "y_m"]].to_numpy()
        T = tr.at[cid, "duration_s"]
        tp[cid] = (np.c_[np.interp(QS * T, g.t_s, full[:, 0]), np.interp(QS * T, g.t_s, full[:, 1])], full)
    p = pred.copy()
    p["track"] = p.track.fillna("none")
    for col in ["fraction_start", "fraction_end"] + [f"{a}{j}" for j in range(1, 7) for a in "xy"]:
        p[col] = p[col].fillna(0.0)
    s, per = score(p, tr, L, tp)
    ok = per.ok
    print(f"  [{label}] score {s:.4f} (n {len(per)}), acc {ok.mean():.4f}, start med {per.e_start[ok].median():.1f} m, "
          f"span med {per.e_span[ok].median():.1f} m, s_start {per.s_start[ok].mean():.3f}, "
          f"s_span {per.s_span[ok].mean():.3f}, s_path {per.s_path[ok].mean():.3f}", flush=True)
    return per


def main():
    E, DATA, A1, PAIRS, OUT = map(Path, sys.argv[1:6])
    desc, workers = sys.argv[6], int(sys.argv[7])
    for kv in sys.argv[8:]:
        k, v = kv.split("=")
        P[k] = type(P[k])(v)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    zz, kk = np.load(E / "a1_frames.npz"), np.load(E / f"a1_knn_{desc}.npz")  # read only what is needed, once
    z = {k: zz[k] for k in ("clip_ids", "split", "offsets", "frame_idx", "n_frames", "frame_track")}
    kn = {k: kk[k] for k in ("nbr_track", "nbr_frac", "nbr_sim", "clip_fold")}
    if P["LAPDEDUP"]:
        kn["nbr_lap"] = np.load(os.environ["A1_LAPFILE"])["nbr_lap"]
    ids, split, cfold = z["clip_ids"], z["split"], kn["clip_fold"]
    ci = {c: i for i, c in enumerate(ids)}
    maps = load_maps(DATA)
    seen = sorted({TRACKS[k] for k in np.unique(z["frame_track"]) if k >= 0})
    pairs = pd.read_csv(PAIRS)
    tr_ok = {c for c, f in zip(ids, cfold) if 0 <= f <= 4}
    ho = {c for c, f in zip(ids, cfold) if f == -1}
    te = {c for c, s in zip(ids, split) if s == 1}
    comps_tr, comps_ho, comps_te = components(pairs, tr_ok), components(pairs, ho), components(pairs, te)
    print(f"chains: OOF {len(comps_tr)} ({sum(map(len, comps_tr))} clips), test {len(comps_te)} "
          f"({sum(map(len, comps_te))} clips), {time.time() - t0:.0f}s", flush=True)
    G.clear()
    G.update(maps=maps, prof=speed_profiles(DATA, maps, seen), TRAJ=True, Lk=np.array([maps[t][2] for t in TRACKS]),
             B_all=sum(int(np.ceil(maps[t][2] / P["BIN"])) for t in seen))
    preds = {}
    for name, comps in (("oof", comps_tr), ("holdout", comps_ho), ("test", comps_te)):
        G.update(build(comps, ci, z, kn))
        with get_context("fork").Pool(workers) as pool:
            res = dict(pool.imap_unordered(a1_hmm.decode_clip, range(len(comps)), chunksize=8))
        preds.update(member_preds(comps, res, z, ci, maps))
        print(f"  decoded {name} chains, {time.time() - t0:.0f}s", flush=True)
    cols = ["track", "fraction_start", "fraction_end"] + [f"f{int(q * 100)}" for q in QS] + \
        [f"{a}{j}" for j in range(1, 7) for a in "xy"]
    ch_all = pd.DataFrame.from_dict(preds, orient="index")[cols]
    if os.environ.get("CHAIN_PATH") == "single":  # chain start / end, each clip's own path points
        cols = ["track", "fraction_start", "fraction_end"]
    ch = ch_all
    tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
    tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m"])
    L = {t: maps[t][2] for t in TRACKS}
    for name in ("oof", "holdout", "test"):
        d = pd.read_parquet(A1 / f"{name}.parquet")
        m = d.index.isin(ch.index)
        if name == "oof":
            print(f"[oof] chain members {m.sum()} / {len(d)}", flush=True)
            evaluate(d[m], tr, tel, L, "linked, single-clip A1")
            evaluate(ch.loc[d.index[m]], tr, tel, L, "linked, chain")
        new = d.copy()
        for c in cols:
            if c in new.columns:
                new.loc[m, c] = ch.loc[d.index[m], c].values
        new["chain"] = m
        new.to_parquet(OUT / f"{name}.parquet")
        if name == "oof":
            per = evaluate(new, tr, tel, L, "all OOF, with chains")
            per["fold"] = new.fold
            per.to_csv(OUT / "eval_oof.csv")
    print(f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
