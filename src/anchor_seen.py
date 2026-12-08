"""Partial train-footage anchors for seen test rows.

A seen test clip that shares only part of its footage with a train clip (start or end, too little for the 3-probe
detector in src/overlap_detect.py) still has some frames that match train frames almost exactly (NCC >= TH on the
96x24 thumbnails of src/thumbs.py). Each such frame gives an exact track fraction at that clip time (train telemetry).
Per clip: residuals r_k = f_anchor(t_k) - f_base(t_k) where f_base(t) = fs + span * shape(t), shape = audio cumulative
distance (D(t)/D(T)). Robust median shift; when inliers cover >= SPREAD of the clip also refit the span by LSQ
(f = c0 + c1 shape), kept only within +-MAXSPAN of the base span. Path points move along the map by the same change
in fraction at their times (keeps the base row's lateral detail).

val:  train clips as pseudo-test (DB = all train frames of the track except the clip itself, so only other clips of
      the same lap can match at NCC >= TH). Base rows = A1 OOF (bundle/a1_oof_predictions_v2.csv), speeds = fold OOF.
test: seen test rows of BASE not in the exact-footage set (overlap_detect score >= 0.995); DB = all train frames.
Usage: python -u -I src/anchor_seen.py <data> <thumbs_dir> <base_rows.csv> <speed.npz> <out_dir> val|test
       env OVERLAP (overlap_detect.csv, test), TH 0.995, STEP 5, MINA 3, TOL_M 15, SPREAD 0.5, MAXSPAN 0.15,
       VAL_PER_TRACK 250
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metric import clip_scores, path_error  # noqa: E402
from submission import track_csv  # noqa: E402

DATA, TD, BASE, SPEED, OUT, MODE = (Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4], Path(sys.argv[5]),
                                    sys.argv[6])
TH = float(os.environ.get("TH", "0.995"))
STEP = int(os.environ.get("STEP", "5"))
MINA = int(os.environ.get("MINA", "3"))
TOL_M = float(os.environ.get("TOL_M", "15"))
SPREAD = float(os.environ.get("SPREAD", "0.5"))
MAXSPAN = float(os.environ.get("MAXSPAN", "0.15"))
VPT = int(os.environ.get("VAL_PER_TRACK", "250"))
QS = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
UNSEEN = {"2025_dutch", "2025_miami", "2025_são_paulo"}
OUT.mkdir(parents=True, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
dt = torch.float16 if dev == "cuda" else torch.float32

tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
fo = pd.read_csv(Path(__file__).resolve().parents[1] / "splits/folds.csv").set_index("clip_id")
lap = (tr.track + "_" + fo.lap_id.reindex(tr.index).astype(str))
tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m", "track_fraction"])
TEL = {c: g for c, g in tel.groupby("clip_id")}
z = np.load(SPEED)
SPD = {c: z["speed"][z["offsets"][i]:z["offsets"][i + 1]].astype(np.float64) for i, c in enumerate(z["clip_ids"])}
MAP = {}


def mapxy(t):
    if t not in MAP:
        m = pd.read_csv(track_csv(DATA, t)).sort_values("fraction")
        f = np.r_[m.fraction.to_numpy(), 1.0 + m.fraction.iloc[0]]
        xy = np.r_[m[["x_m", "y_m"]].to_numpy(), m[["x_m", "y_m"]].to_numpy()[:1]]
        seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        MAP[t] = (f, xy, seg.sum())
    return MAP[t]


def at(t, fr):
    f, xy, _ = mapxy(t)
    fr = np.mod(fr - f[0], 1.0) + f[0]
    return np.c_[np.interp(fr, f, xy[:, 0]), np.interp(fr, f, xy[:, 1])]


def project(t, pts):
    """Fraction of the nearest point on the polyline map (segment projection)."""
    f, xy, _ = mapxy(t)
    a, b = xy[:-1], xy[1:]
    d = b - a
    out = []
    for p in pts:
        u = np.clip(((p - a) * d).sum(1) / ((d * d).sum(1) + 1e-12), 0, 1)
        e = np.linalg.norm(a + u[:, None] * d - p, axis=1)
        k = e.argmin()
        out.append(f[k] + u[k] * (f[k + 1] - f[k]))
    return np.mod(np.array(out), 1.0)


def wrap(x):
    return (x + 0.5) % 1.0 - 0.5


def norm(x):
    x = x.astype(np.float32)
    x -= x.mean(1, keepdims=True)
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-6
    return x


def shape_fn(c, n):
    T = n / 50.0
    v = SPD.get(c)
    if v is None or len(v) < 10:
        return lambda t: np.clip(np.asarray(t) / T, 0, 1)
    D = np.r_[0.0, np.cumsum(v) * 0.02]
    tt = np.arange(len(D)) * 0.02
    return lambda t: np.interp(t, tt, D) / D[-1]


def train_db(t):
    ids = [c for c in tr.index[tr.track == t] if (TD / "train" / f"{c}.npy").exists()]
    X, owner, frac = [], [], []
    for i, c in enumerate(ids):
        x = np.load(TD / "train" / f"{c}.npy")
        X.append(norm(x))
        owner.append(np.full(len(x), i, np.int32))
        g = TEL[c]
        fu = np.unwrap(g.track_fraction.to_numpy() * 2 * np.pi) / (2 * np.pi)
        frac.append(np.mod(np.interp(np.arange(len(x)) / 50.0, g.t_s.to_numpy(), fu), 1.0))
    return ids, torch.from_numpy(np.concatenate(X)).to(dev, dt), np.concatenate(owner), np.concatenate(frac)


def match(X, owner_db, Q, qowner=None, chunk=60000, qb=8192):
    """Best DB frame per query; if qowner given (DB owner index of the query's own clip), that clip is masked."""
    best = np.full(len(Q), -2.0, np.float32)
    arg = np.zeros(len(Q), np.int64)
    od = torch.from_numpy(owner_db).to(dev)
    for qa in range(0, len(Q), qb):
        q = torch.from_numpy(Q[qa:qa + qb]).to(dev, dt)
        qo = None if qowner is None else torch.from_numpy(qowner[qa:qa + qb]).to(dev)
        bq = torch.full((len(q),), -2.0, device=dev)
        aq = torch.zeros(len(q), dtype=torch.long, device=dev)
        for a in range(0, len(X), chunk):
            S = (X[a:a + chunk] @ q.T).float()
            if qo is not None:
                S.masked_fill_(od[a:a + chunk, None] == qo[None, :], -2.0)
            m, i = S.max(0)
            up = m > bq
            bq = torch.where(up, m, bq)
            aq = torch.where(up, i + a, aq)
        best[qa:qa + qb], arg[qa:qa + qb] = bq.cpu().numpy(), aq.cpu().numpy()
    return best, arg


def fit_clip(c, t, n, base, tq, fa):
    """base: dict fs, fe, x1..y6. tq anchor times (s), fa anchor fractions. Returns new row dict + info or None."""
    T = n / 50.0
    sh = shape_fn(c, n)
    fs, span = base["fs"], (base["fe"] - base["fs"]) % 1.0
    L = mapxy(t)[2]
    r = wrap(fa - (fs + span * sh(tq)))
    med = np.median(r)
    inl = np.abs(wrap(r - med)) * L < TOL_M
    if inl.sum() < MINA:
        return None
    tq, r = tq[inl], r[inl]
    med = np.median(r)
    spread = (tq.max() - tq.min()) / T
    nfs, nspan, mode = fs + med, span, "shift"
    if spread >= SPREAD:
        y = fs + span * sh(tq) + r  # unwrapped anchor fractions near the base curve
        A = np.c_[np.ones(len(tq)), sh(tq)]
        c0, c1 = np.linalg.lstsq(A, y, rcond=None)[0]
        if abs(c1 / span - 1) <= MAXSPAN:
            nfs, nspan, mode = c0, c1, "span"
    # path points: move along the map by the change in fraction at their times
    old = np.c_[[base[f"x{i}"] for i in range(1, 7)], [base[f"y{i}"] for i in range(1, 7)]]
    po = project(t, old)
    dq = (nfs + nspan * sh(QS * T)) - (fs + span * sh(QS * T))
    new = old + at(t, po + dq) - at(t, po)
    row = dict(clip_id=c, fraction_start=nfs % 1.0, fraction_end=(nfs + nspan) % 1.0)
    for i in range(6):
        row[f"x{i + 1}"], row[f"y{i + 1}"] = new[i, 0], new[i, 1]
    info = dict(clip_id=c, track=t, n_anchor=int(inl.sum()), spread=spread, mode=mode, shift_m=med * L,
                dspan_m=(nspan - span) * L, resid_m=float(np.median(np.abs(r - med)) * L))
    return row, info


KAPPA = 0.995


def dist_fn(c, n, span_m):
    """Cumulative driven distance (m) at time t: audio if available, else uniform with the base span."""
    T = n / 50.0
    v = SPD.get(c)
    if v is None or len(v) < 10:
        return lambda t: span_m * np.clip(np.asarray(t) / T, 0, 1)
    D = np.r_[0.0, np.cumsum(v) * 0.02 * KAPPA]
    tt = np.arange(len(D)) * 0.02
    return lambda t: np.interp(t, tt, D)


def fit_clip2(c, t, n, base, tq, fa, rel, sb, path_anchor=True, win=0.5):
    """Blend base start/end (sd sb m) with anchor-implied start/end (sd 1 + rel * distance from anchor)."""
    T = n / 50.0
    L = mapxy(t)[2]
    fs, span = base["fs"], (base["fe"] - base["fs"]) % 1.0
    sh = shape_fn(c, n)
    r = wrap(fa - (fs + span * sh(tq)))
    med = np.median(r)
    inl = np.abs(wrap(r - med)) * L < TOL_M
    if inl.sum() < MINA:
        return None
    tq, fa = tq[inl], fa[inl]
    D = dist_fn(c, n, span * L)
    DT = float(D(T))
    m0 = tq <= tq.min() + win
    st_a = fs + np.median(wrap(fa[m0] - D(tq[m0]) / L - fs))
    sd0 = 1.0 + rel * float(D(tq.min()))
    m1 = tq >= tq.max() - win
    en_a = fs + span + np.median(wrap(fa[m1] + (DT - D(tq[m1])) / L - (fs + span)))
    sd1 = 1.0 + rel * (DT - float(D(tq.max())))
    w0, w1 = sb ** 2 / (sb ** 2 + sd0 ** 2), sb ** 2 / (sb ** 2 + sd1 ** 2)
    nfs = fs + w0 * (st_a - fs)
    nfe = fs + span + w1 * (en_a - (fs + span))
    nspan = nfe - nfs
    tqs = QS * T
    target = nfs + nspan * sh(tqs)
    old = np.c_[[base[f"x{i}"] for i in range(1, 7)], [base[f"y{i}"] for i in range(1, 7)]]
    po = project(t, old)
    dq = target - (fs + span * sh(tqs))  # outside the anchors: keep the base shape, move with the new ends
    if path_anchor:
        o = np.argsort(tq)
        fu = fs + span * sh(tq[o]) + wrap(fa[o] - (fs + span * sh(tq[o])))
        inside = (tqs >= tq.min()) & (tqs <= tq.max())
        # inside the anchors: put the point on the anchor fraction itself. The old code shifted the point's own
        # fraction po by (anchor - shape model), which lands on the anchor only if po already equals the model.
        dq = np.where(inside, wrap(np.interp(tqs, tq[o], fu) - po), dq)
    new = old + at(t, po + dq) - at(t, po)
    row = dict(clip_id=c, fraction_start=nfs % 1.0, fraction_end=nfe % 1.0)
    for i in range(6):
        row[f"x{i + 1}"], row[f"y{i + 1}"] = new[i, 0], new[i, 1]
    info = dict(clip_id=c, track=t, n_anchor=int(inl.sum()), spread=(tq.max() - tq.min()) / T, w0=w0, w1=w1,
                dstart_m=(nfs - fs) * L, dend_m=(nfe - fs - span) * L)
    return row, info


def anchors_for(ids_q, t, X, owner_db, frac_db, qowner_of=None):
    """Probes every STEP frames of each query clip; returns {clip: (tq, fa, ncc)} for frames with NCC >= TH."""
    Q, qc, qt, qo = [], [], [], []
    root = TD / ("train" if qowner_of is not None else "test")
    for c in ids_q:
        x = np.load(root / f"{c}.npy")
        idx = np.arange(0, len(x), STEP)
        Q.append(norm(x[idx]))
        qc += [c] * len(idx)
        qt.append(idx / 50.0)
        if qowner_of is not None:
            qo.append(np.full(len(idx), qowner_of[c], np.int32))
    Q, qc, qt = np.concatenate(Q), np.array(qc), np.concatenate(qt)
    best, arg = match(X, owner_db, Q, None if qowner_of is None else np.concatenate(qo))
    ok = best >= TH
    out = {}
    for c in np.unique(qc[ok]):
        m = ok & (qc == c)
        out[c] = (qt[m], frac_db[arg[m]], best[m], owner_db[arg[m]])
    # 3-probe median score (as src/overlap_detect.py) to tell full-footage clips apart
    med3 = {}
    starts = np.r_[0, np.cumsum([len(np.arange(0, len(np.load(root / f'{c}.npy', mmap_mode='r')), STEP))
                                 for c in ids_q])]
    for k, c in enumerate(ids_q):
        b = best[starts[k]:starts[k + 1]]
        n = len(b)
        med3[c] = float(np.median(b[[min(n - 1, int(p * n)) for p in (0.2, 0.5, 0.8)]]))
    return out, med3


def true_row(c):
    g = TEL[c]
    T = tr.at[c, "duration_s"]
    p6 = np.c_[np.interp(QS * T, g.t_s, g.x_m), np.interp(QS * T, g.t_s, g.y_m)]
    return p6, np.linalg.norm(np.diff(p6, axis=0), axis=1).sum()


def eval_rows(rows_df, base_df):
    res = []
    for c, r in rows_df.iterrows():
        t = tr.at[c, "track"]
        L = mapxy(t)[2]
        p6, plen = true_row(c)
        fs_t, fe_t = tr.at[c, "fraction_start"], tr.at[c, "fraction_end"]
        sp_t = (fe_t - fs_t) % 1
        for tag, rr in (("base", base_df.loc[c]), ("anchor", r)):
            es = abs(wrap(rr.fraction_start - fs_t)) * L
            esp = abs((rr.fraction_end - rr.fraction_start) % 1 - sp_t) * L
            ep = path_error(np.c_[[rr[f"x{i}"] for i in range(1, 7)], [rr[f"y{i}"] for i in range(1, 7)]], p6, plen)
            s, _ = clip_scores(np.array([1.0]), np.array([es]), np.array([esp]), np.array([ep]))
            res.append(dict(clip_id=c, track=t, var=tag, e_start=es, e_span=esp, e_path=ep, score=float(s[0])))
    return pd.DataFrame(res)


def collect(base):
    ANC, med3_all, anc_err = {}, {}, []
    rng = np.random.default_rng(0)
    if MODE == "test":
        ov = pd.read_csv(os.environ["OVERLAP"]).set_index("clip_id").score
        cand = base[~base.track.isin(UNSEEN)]
        cand = cand[ov.reindex(cand.index).fillna(0) < 0.995]
    else:
        cand = base[base.index.isin(tr.index)]
    for t in sorted(cand.track.unique()):
        ids_q = [c for c in cand.index[cand.track == t]]
        if MODE == "val":
            ids_q = list(rng.choice(ids_q, min(VPT, len(ids_q)), replace=False))
        ids, X, owner_db, frac_db = train_db(t)
        pos = {c: i for i, c in enumerate(ids)}
        if MODE == "val":
            ids_q = [c for c in ids_q if c in pos and (TD / "train" / f"{c}.npy").exists()]
            anc, med3 = anchors_for(ids_q, t, X, owner_db, frac_db, qowner_of=pos)
        else:
            ids_q = [c for c in ids_q if (TD / "test" / f"{c}.npy").exists()]
            anc, med3 = anchors_for(ids_q, t, X, owner_db, frac_db)
        med3_all.update(med3)
        for c, (tq, fa, ncc, own) in anc.items():
            n = len(np.load((TD / ("train" if MODE == "val" else "test") / f"{c}.npy"), mmap_mode="r"))
            if MODE == "val":  # anchor error vs telemetry, and same-lap check
                g = TEL[c]
                fu = np.unwrap(g.track_fraction.to_numpy() * 2 * np.pi) / (2 * np.pi)
                ft = np.interp(tq, g.t_s.to_numpy(), fu)
                same = np.array([lap[ids[o]] == lap[c] for o in own])
                for e, s_ in zip(np.abs(wrap(fa - ft)) * mapxy(t)[2], same):
                    anc_err.append(dict(track=t, err_m=e, same_lap=s_))
            ANC[c] = (t, n, tq, fa)
        print(f"{t}: {len(ids_q)} query clips, {len(anc)} with anchors", flush=True)
        del X
        torch.cuda.empty_cache() if dev == "cuda" else None
    keys = sorted(ANC)
    np.savez(OUT / f"anchors_{MODE}.npz", clip_ids=np.array(keys), track=np.array([ANC[c][0] for c in keys]),
             n=np.array([ANC[c][1] for c in keys]), offsets=np.r_[0, np.cumsum([len(ANC[c][2]) for c in keys])],
             tq=np.concatenate([ANC[c][2] for c in keys]), fa=np.concatenate([ANC[c][3] for c in keys]),
             med3=np.array([med3_all[c] for c in keys]))
    return ANC, med3_all, anc_err


def bd_of(b):
    return dict(fs=b.fraction_start, fe=b.fraction_end, **{k: b[k] for k in b.index if k[0] in "xy" and k[1:].isdigit()})


def fit_all(ANC, base, rel, sb, pa):
    rows, infos = [], []
    for c, (t, n, tq, fa) in ANC.items():
        res = fit_clip2(c, t, n, bd_of(base.loc[c]), tq, fa, rel, sb, pa)
        if res is not None:
            rows.append(res[0])
            infos.append(res[1])
    return pd.DataFrame(rows).set_index("clip_id"), pd.DataFrame(infos).set_index("clip_id")


def main():
    base = pd.read_csv(BASE).set_index("clip_id")
    if MODE == "val":
        base = base.rename(columns={"fs": "fraction_start", "fe": "fraction_end"})
    p = OUT / f"anchors_{MODE}.npz"
    if p.exists() and os.environ.get("REUSE", "1") == "1":
        z = np.load(p)
        o = z["offsets"]
        ANC = {c: (z["track"][i], int(z["n"][i]), z["tq"][o[i]:o[i + 1]], z["fa"][o[i]:o[i + 1]])
               for i, c in enumerate(z["clip_ids"])}
        med3_all = dict(zip(z["clip_ids"], z["med3"]))
        print(f"reused {p}: {len(ANC)} clips with anchors")
    else:
        ANC, med3_all, anc_err = collect(base)
        if MODE == "val":
            A = pd.DataFrame(anc_err)
            A.to_csv(OUT / "anchor_err_val.csv", index=False)
            print("anchor frame error vs telemetry (m):", A.err_m.describe(percentiles=[.5, .9, .99]).round(2).to_dict())
            print("same-lap share of matches:", round(A.same_lap.mean(), 4))
    if MODE == "val":
        part = [c for c in ANC if med3_all[c] < 0.995]
        print(f"partial-overlap clips with anchors: {len(part)}; full: {len(ANC) - len(part)}")
        best = None
        for rel in (0.01, 0.02, 0.03, 0.05, 0.08):
            for sb in (3.0, 5.0, 8.0):
                for pa in (False, True):
                    R, I = fit_all(ANC, base, rel, sb, pa)
                    E = eval_rows(R, base)
                    E["part"] = E.clip_id.map(lambda c: med3_all[c] < 0.995)
                    g = E.groupby(["part", "var"])[["e_start", "e_span", "e_path", "score"]].agg(
                        {"e_start": "median", "e_span": "median", "e_path": "median", "score": "mean"})
                    d = g.xs(True).loc["anchor", "score"] - g.xs(True).loc["base", "score"]
                    df_ = g.xs(False).loc["anchor", "score"] - g.xs(False).loc["base", "score"]
                    print(f"rel {rel} sb {sb} path {pa}: partial d={d:+.4f} full d={df_:+.4f}", flush=True)
                    if best is None or d > best[0]:
                        best = (d, rel, sb, pa, g, E)
        d, rel, sb, pa, g, E = best
        print(f"BEST partial rel {rel} sb {sb} path {pa}: d={d:+.4f}\n{g.round(4).to_string()}")
        E.to_csv(OUT / "anchor_eval_val.csv", index=False)
        print("per-track partial delta:\n" + E[E.part].pivot_table(index="track", columns="var", values="score")
              .assign(d=lambda x: x.anchor - x.base).round(4).to_string())
    else:
        rel, sb, pa = float(os.environ.get("REL", "0.03")), float(os.environ.get("SB", "5")), \
            os.environ.get("PATH_ANCHOR", "1") == "1"
        R, I = fit_all(ANC, base, rel, sb, pa)
        I["med3"] = I.index.map(med3_all)
        I.to_csv(OUT / "anchor_info_test.csv")
        print(I[["n_anchor", "spread", "w0", "w1", "dstart_m", "dend_m", "med3"]].describe().round(3).to_string())
        R.to_csv(OUT / "seen_anchor_rows.csv")
        print(f"test (rel {rel} sb {sb} path {pa}): {len(R)} anchored rows of {len(med3_all)} candidates")


main()
