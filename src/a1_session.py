"""Session adaptation of A1 (seen circuits): pseudo-labelled frames of OTHER clips in the query's own pool join the
cached kNN neighbour lists; src/a1_hmm.py and src/chain_a1.py then run unchanged on the merged lists.

Why: test-only laps behave like unseen sessions (docs/trackB_log.md section 24: aff1 0.79 vs 0.91 holdout), and visual
A1 gains transfer to the LB in full (v5m). Frames of other laps from the same session may match a query better than
any train frame does.

Pools (a query only sees pseudo frames from its own pool, never from its own lap or exact-footage chain):
  oof fold f -> other laps of fold f, pseudo positions from OOF rows. This is a no-harm simulation: those laps share
                sessions with the train database, so it measures the cost of label noise, not the session gain.
  holdout    -> other holdout laps, pseudo positions from holdout rows (not scored here)
  test       -> other seen test clips outside the query's chain, pseudo positions from the test rows (e.g. v5m)
Only confident clips give pseudo frames (aff1 >= AFF_MIN and A1 track posterior >= PMIN; test rows listed in
FORCE_CSVS always qualify). Pseudo neighbours are searched only among frames of the query clip's predicted track.
Pseudo frame position: knots (0, .25T .. .75T, T) -> (fs, f25 .. f75, fe), the path points projected onto the map
near [fs, fe], unwrapped and made monotone, linear in time between knots.
Merge: per query frame the K2 best pseudo neighbours, sim - DELTA, join its K train neighbours; the top K are kept.

Usage: env/bin/python -u -I src/a1_session.py <emb_dir> <data_dir> <a1_pred_dir> <align_dir> <oof_rows.csv>
         <ho_rows.csv> <test_rows.csv> <pairs_same.csv> <out_emb_dir>
  a1_pred_dir: oof/holdout/test.parquet with p_<track> (track posterior); align_dir: frame_align csvs (aff1, role)
env: K2 (16), DELTA (0.0), AFF_MIN (0.85), PMIN (0.99), POOLS (oof,ho,test), FORCE_CSVS (':'-separated csvs with
     clip_id: test clips that always give pseudo frames, e.g. exact-footage and anchored rows), EXTRA_PAIRS (':'-separated
     csvs with clip_a, clip_b: more exact-footage links used for the chain exclusion), THREADS (24)
Writes <out_emb_dir>/a1_knn_emb.npz (same keys as src/a1_knn.py), a symlink to a1_frames.npz, pseudo_clips.csv.
"""
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a1_hmm import load_maps  # noqa: E402
from submission import PATH_COLS, TRACKS  # noqa: E402

E, DATA, A1, ALIGN, OOF_R, HO_R, TE_R, PAIRS, OUT = sys.argv[1:10]
E, DATA, A1, ALIGN, OUT = map(Path, (E, DATA, A1, ALIGN, OUT))
K2 = int(os.environ.get("K2", 16))
DELTA = float(os.environ.get("DELTA", 0.0))
AFF_MIN = float(os.environ.get("AFF_MIN", 0.85))
PMIN = float(os.environ.get("PMIN", 0.99))
POOLS = os.environ.get("POOLS", "oof,ho,test").split(",")
FORCE = [p for p in os.environ.get("FORCE_CSVS", "").split(":") if p]
EXTRA = [p for p in os.environ.get("EXTRA_PAIRS", "").split(":") if p]
torch.set_num_threads(int(os.environ.get("THREADS", 24)))
QS = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
TI = {t: i for i, t in enumerate(TRACKS)}
OUT.mkdir(parents=True, exist_ok=True)
t0 = time.time()
print(f"K2 {K2} DELTA {DELTA} AFF_MIN {AFF_MIN} PMIN {PMIN} POOLS {POOLS} FORCE {FORCE} EXTRA {EXTRA}", flush=True)

z = np.load(E / "a1_frames.npz")
ids, split, off, fidx, nfr = z["clip_ids"], z["split"], z["offsets"], z["frame_idx"], z["n_frames"]
X = z["emb"]
kn = np.load(E / "a1_knn_emb.npz")
nt, nf, ns, cfold = kn["nbr_track"].copy(), kn["nbr_frac"].copy(), kn["nbr_sim"].copy(), kn["clip_fold"]
K = nt.shape[1]
pos = {c: i for i, c in enumerate(ids)}
maps = load_maps(DATA)
print(f"{len(ids)} clips, {len(X)} frames, K {K}, {time.time() - t0:.0f}s", flush=True)

fo = pd.read_csv(Path(__file__).resolve().parents[1] / "splits/folds.csv").set_index("clip_id")
lap = fo.lap_id.astype(str)

# ---------------------------------------------------------------- confidence: aff1 (frame_align) and A1 track posterior
al = pd.concat([pd.read_csv(f, usecols=["clip_id", "role", "aff1"]) for f in sorted(ALIGN.glob("align_*.csv"))])
aff = al.set_index("clip_id").aff1
assert aff.index.is_unique, "duplicate clip in align files"
pt = {}
for name in ("oof", "holdout", "test"):
    d = pd.read_parquet(A1 / f"{name}.parquet")
    if "clip_id" in d.columns:
        d = d.set_index("clip_id")
    pc = [c for c in d.columns if c.startswith("p_")]
    pt.update(d[pc].max(axis=1).to_dict())
pt = pd.Series(pt)


seen_tracks = set(TRACKS[k] for k in np.unique(z["frame_track"]) if k >= 0)
rows = {}
for k, p in (("oof", OOF_R), ("ho", HO_R), ("test", TE_R)):
    d = pd.read_csv(p).set_index("clip_id")
    rows[k] = d[d.track.isin(seen_tracks)]
    print(f"{k} rows: {len(rows[k])} on seen tracks (of {len(d)})", flush=True)
force = set()
for p in FORCE:
    force |= set(pd.read_csv(p, usecols=["clip_id"]).clip_id)


def frame_fracs(c, r):
    """Pseudo track fraction of every sampled frame of clip c from its row r (fs, six xy points, fe)."""
    fr, xy, L = maps[r.track]
    fs, fe = float(r.fraction_start), float(r.fraction_end)
    span = (fe - fs) % 1.0
    d = np.linspace(-0.3 * span - 0.002, span * 1.3 + 0.002, 3000)   # offsets from fs (unwrapped)
    cand = np.mod(fs + d, 1.0)
    cx = np.c_[np.interp(cand, fr, xy[:, 0]), np.interp(cand, fr, xy[:, 1])]
    p = r[PATH_COLS].to_numpy(float).reshape(6, 2)
    dk = np.array([d[np.argmin(((cx - q) ** 2).sum(1))] for q in p])
    kn_t = np.r_[0.0, QS, 1.0]
    kn_d = np.maximum.accumulate(np.clip(np.r_[0.0, dk, span], 0.0, span))
    i = pos[c]
    T = nfr[i] / 50.0
    t = fidx[off[i]:off[i + 1]] / 50.0
    return np.mod(fs + np.interp(t / T, kn_t, kn_d), 1.0).astype(np.float32)


# ---------------------------------------------------------------- groups: lap (train) or exact-footage chain (test)
def chain_groups(clips):
    adj = defaultdict(set)
    ps = [pd.read_csv(PAIRS, usecols=["clip_a", "clip_b"])] + [pd.read_csv(p, usecols=["clip_a", "clip_b"]) for p in EXTRA]
    cs = set(clips)
    for pp in ps:
        for a, b in zip(pp.clip_a, pp.clip_b):
            if a in cs and b in cs:
                adj[a].add(b); adj[b].add(a)
    g, n = {}, 0
    for s in clips:
        if s in g:
            continue
        stack = [s]; g[s] = n
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if v not in g:
                    g[v] = n; stack.append(v)
        n += 1
    return g


diag = []
for pool in POOLS:
    R = rows[pool]
    if pool == "oof":
        parts = [(f"oof{f}", R[R.fold == f]) for f in range(5)]
    else:
        parts = [(pool, R)]
    for pname, Rp in parts:
        Rp = Rp[Rp.index.isin(pos)]
        if pool == "test":
            grp = chain_groups(list(Rp.index))
        else:
            codes = {l: j for j, l in enumerate(pd.unique(lap.reindex(Rp.index).to_numpy()))}
            grp = {c: codes[lap[c]] for c in Rp.index}
        conf = (aff.reindex(Rp.index).fillna(0).to_numpy() >= AFF_MIN) & (pt.reindex(Rp.index).fillna(0).to_numpy() >= PMIN)
        if pool == "test":
            conf |= Rp.index.isin(force)
        src = Rp[conf]
        for t in sorted(Rp.track.unique()):
            qc = Rp.index[Rp.track == t]
            dc = src.index[src.track == t]
            if len(dc) == 0:
                continue
            qf = np.concatenate([np.arange(off[pos[c]], off[pos[c] + 1]) for c in qc])
            qg = np.concatenate([np.full(off[pos[c] + 1] - off[pos[c]], grp[c]) for c in qc])
            df_ = np.concatenate([np.arange(off[pos[c]], off[pos[c] + 1]) for c in dc])
            dg = np.concatenate([np.full(off[pos[c] + 1] - off[pos[c]], grp[c]) for c in dc])
            dfrac = np.concatenate([frame_fracs(c, src.loc[c]) for c in dc])
            D = torch.from_numpy(X[df_].astype(np.float32))
            dgt = torch.from_numpy(dg)
            k2 = min(K2, len(df_))
            for b in range(0, len(qf), 2048):
                qq = qf[b:b + 2048]
                S = torch.from_numpy(X[qq].astype(np.float32)) @ D.T
                S[torch.from_numpy(qg[b:b + 2048])[:, None] == dgt[None, :]] = -np.inf
                s2, j2 = S.topk(k2, dim=1)
                s2 = s2.numpy() - DELTA
                j2 = j2.numpy()
                ok = np.isfinite(s2)
                # merge with the K train neighbours, keep the top K
                at = np.concatenate([nt[qq], np.where(ok, TI[t], -1).astype(np.int16)], 1)
                af = np.concatenate([nf[qq], np.where(ok, dfrac[j2], np.nan).astype(np.float32)], 1)
                as_ = np.concatenate([ns[qq].astype(np.float32), np.where(ok, s2, -np.inf)], 1)
                top1_train = ns[qq, 0].astype(np.float32)
                o = np.argsort(-as_, axis=1, kind="stable")[:, :K]
                r_ = np.arange(len(qq))[:, None]
                nt[qq], nf[qq], ns[qq] = at[r_, o], af[r_, o], as_[r_, o].astype(np.float16)
                diag.append(pd.DataFrame(dict(pool=pname, track=t, s_train=top1_train, s_pseudo=np.where(ok[:, 0], s2[:, 0] + DELTA, np.nan),
                                              n_pseudo_in_k=(o >= K).sum(1))))
        print(f"  {pname}: {len(Rp)} query clips, {conf.sum()} pseudo clips ({conf.mean():.2f}), {time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(dict(clip_id=src.index, pool=pname)).to_csv(OUT / f"pseudo_clips_{pname}.csv", index=False)

np.savez(OUT / "a1_knn_emb.npz", nbr_track=nt, nbr_frac=nf, nbr_sim=ns, clip_fold=cfold)
lk = OUT / "a1_frames.npz"
if not lk.exists():
    lk.symlink_to((E / "a1_frames.npz").resolve())
dg = pd.concat(diag)
dg["pseudo_wins"] = dg.s_pseudo > dg.s_train
print("per pool: top-1 train sim, top-1 pseudo sim (medians), share of frames where pseudo top-1 beats train top-1, "
      "mean pseudo neighbours in the merged top-K", flush=True)
print(dg.groupby("pool").agg(s_train=("s_train", "median"), s_pseudo=("s_pseudo", "median"), pseudo_wins=("pseudo_wins", "mean"),
                             n_pseudo=("n_pseudo_in_k", "mean")).round(4).to_string(), flush=True)
print(f"done {time.time() - t0:.0f}s", flush=True)
