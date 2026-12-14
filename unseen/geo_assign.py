"""Constrained fragment -> circuit assignment for the unseen circuits (after src/geo_match.py).

Per fragment f and circuit c: evidence LL(f, c) = sum of its clips' forward log-likelihoods, and the stretch of
track it occupies on c: [q10 of clip starts, q90 of clip ends] (metres). Objective:
  sum_f LL(f, c_f)  -  LAM * sum over same-circuit fragment pairs of overlap(m)/100   (one region = one fragment)
subject to optional clip-count constraints (São Paulo = 1,747 test clips, published by the organiser).
Local search: start from argmax, single moves + pair swaps until no improvement; 30 random restarts.
Validation: the two simulated triples (count constraint on one circuit, using its true count).
Usage: env/bin/python -u -I src/geo_assign.py <geo_dir> <openset_dir> <data_dir> <out_dir>
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from geo_match import QS, TRIPLES, UNSEEN, rows_from  # noqa: E402
from metric import score  # noqa: E402
from submission import TRACKS, track_csv  # noqa: E402

LAM, TOL = 5.0, 40
rng = np.random.default_rng(0)


def frag_stats(res, groups, cands, L):
    F = {}
    for g, cl in groups.groupby(groups):
        cl = [c for c in cl.index if c in res]
        if not cl:
            continue
        ll = {c: sum(res[x][c]["ll"] for x in cl) for c in cands}
        iv = {c: (np.quantile([res[x][c]["fs"] for x in cl], .1) * L[c],
                  np.quantile([res[x][c]["fe"] for x in cl], .9) * L[c]) for c in cands}
        F[g] = dict(clips=cl, n=len(cl), ll=ll, iv=iv)
    return F


def objective(assign, F, counts):
    obj = sum(F[f]["ll"][c] for f, c in assign.items())
    keys = list(assign)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = keys[i], keys[j]
            c = assign[a]
            if c != assign[b]:
                continue
            (s1, e1), (s2, e2) = F[a]["iv"][c], F[b]["iv"][c]
            ov = max(0.0, min(e1, e2) - max(s1, s2))
            obj -= LAM * ov / 100
    for c, (target, tol) in counts.items():
        n = sum(F[f]["n"] for f, cc in assign.items() if cc == c)
        if abs(n - target) > tol:
            obj -= 1e9 * (1 + abs(n - target))  # hard constraint
    return obj


def search(F, cands, counts):
    best_a, best_o = None, -np.inf
    for r in range(30):
        a = {f: (max(F[f]["ll"], key=F[f]["ll"].get) if r == 0 else rng.choice(cands)) for f in F}
        o = objective(a, F, counts)
        improved = True
        while improved:
            improved = False
            for f in F:
                for c in cands:
                    if c == a[f]:
                        continue
                    old = a[f]; a[f] = c
                    o2 = objective(a, F, counts)
                    if o2 > o + 1e-9:
                        o, improved = o2, True
                    else:
                        a[f] = old
            fs = list(F)
            for i in range(len(fs)):
                for j in range(i + 1, len(fs)):
                    x, y = fs[i], fs[j]
                    if a[x] == a[y]:
                        continue
                    a[x], a[y] = a[y], a[x]
                    o2 = objective(a, F, counts)
                    if o2 > o + 1e-9:
                        o, improved = o2, True
                    else:
                        a[x], a[y] = a[y], a[x]
        if o > best_o:
            best_a, best_o = dict(a), o
    return best_a


def main():
    GD, OS, DATA, OUT = map(Path, sys.argv[1:5])
    OUT.mkdir(parents=True, exist_ok=True)
    res = pickle.load(open(GD / "geo_res.pkl", "rb"))
    tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
    maps, L = {}, {}
    for t in TRACKS:
        m = pd.read_csv(track_csv(DATA, t))
        xy = m[["x_m", "y_m"]].to_numpy()
        maps[t] = (m.fraction.to_numpy(), xy)
        L[t] = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
    tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m"])
    for gi, tri in enumerate(TRIPLES):
        sim = {c: o for c, o in res.items() if c in tr.index and tr.at[c, "track"] in tri}
        gr = pd.read_csv(OS / f"sim_groups_{gi}.csv").set_index("clip_id").group
        gr = gr[gr.index.isin(sim.keys())]
        F = frag_stats(sim, gr, list(tri), L)
        true_n = tr.track.reindex(list(sim)).value_counts()
        for label, counts in (("no count", {}), (f"count({tri[0]})", {tri[0]: (int(true_n[tri[0]]), TOL)})):
            a = search(F, list(tri), counts)
            choice = {x: a[f] for f in F for x in F[f]["clips"]}
            pred = rows_from(sim, choice, maps)
            tp = {}
            for cid, g in tel[tel.clip_id.isin(pred.index)].groupby("clip_id"):
                full = g[["x_m", "y_m"]].to_numpy()
                T = tr.at[cid, "duration_s"]
                tp[cid] = (np.c_[np.interp(QS * T, g.t_s, full[:, 0]), np.interp(QS * T, g.t_s, full[:, 1])], full)
            s, per = score(pred, tr, L, tp)
            print(f"[sim {gi} {label}] score {s:.4f}, circuit acc {per.ok.mean():.3f}", flush=True)
    te = {c: o for c, o in res.items() if c not in tr.index}
    gr = pd.read_csv(OS / "unseen_groups.csv").set_index("clip_id").group
    gr = gr[gr.index.isin(te.keys())]
    F = frag_stats(te, gr, UNSEEN, L)
    a = search(F, UNSEEN, {"2025_são_paulo": (1747, TOL)})
    choice = {x: a[f] for f in F for x in F[f]["clips"]}
    pred = rows_from(te, choice, maps)
    pred.to_csv(OUT / "geo_test_assigned.csv")
    print("[test] clips per circuit:", pred.track.value_counts().to_dict(), flush=True)
    print("[test] fragments:", {f: (F[f]["n"], a[f].replace("2025_", "")) for f in F}, flush=True)


if __name__ == "__main__":
    main()
