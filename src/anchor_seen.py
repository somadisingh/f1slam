"""Partial train-footage anchors for seen test rows.

A seen test clip that shares only part of its footage with a train clip (too little for the 3-probe detector in
src/overlap_detect.py) still has frames that match train frames almost exactly (NCC >= TH on the 96x24 thumbnails of
src/thumbs.py). Each such frame gives an exact track fraction at that clip time (train telemetry). Per clip, the
anchor-implied start and end (carried from the first / last anchors by the audio distance) are blended with the base
row's (base sd SB m, anchor sd 1 + REL * distance from the anchor); the six path points move along the map by the
change of the base curve fs + span * D(t) / D(T) at their times.

Candidates: seen test rows of the base not in the exact-footage set (overlap_detect score >= 0.995); DB = all train
frames of the row's track.
Usage: python -u -I src/anchor_seen.py <data> <thumbs_dir> <base.csv> <speed.npz> <overlap_detect.csv> <out_rows.csv>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from submission import track_csv  # noqa: E402

DATA, TD, BASE, SPEED, OVERLAP, OUT = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6]
TH = 0.995  # frame NCC for an anchor
STEP = 5  # probe every 5th query frame
MINA = 3  # anchors needed after the inlier test
TOL_M = 15.0  # inlier tolerance around the median residual (m)
REL, SB = 0.02, 3.0  # anchor sd growth per metre of extrapolation, base end sd (m)
KAPPA = 0.995  # audio distance scale
QS = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
UNSEEN = {"2025_dutch", "2025_miami", "2025_são_paulo"}
COLS = [c for k in range(1, 7) for c in (f"x{k}", f"y{k}")]
dev = "cuda" if torch.cuda.is_available() else "cpu"
dt = torch.float16 if dev == "cuda" else torch.float32

tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "track_fraction"])
TEL = {c: (g.t_s.to_numpy(), g.track_fraction.to_numpy()) for c, g in tel.groupby("clip_id")}
del tel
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
    shapes = [np.load(TD / "train" / f"{c}.npy", mmap_mode="r").shape for c in ids]
    X = np.empty((sum(n for n, _ in shapes), shapes[0][1]), np.float32)  # filled in place: no second copy
    owner, frac, a = [], [], 0
    for i, c in enumerate(ids):
        x = np.load(TD / "train" / f"{c}.npy")
        X[a:a + len(x)] = norm(x)
        a += len(x)
        owner.append(np.full(len(x), i, np.int32))
        ts, tf = TEL[c]
        fu = np.unwrap(tf * 2 * np.pi) / (2 * np.pi)
        frac.append(np.mod(np.interp(np.arange(len(x)) / 50.0, ts, fu), 1.0))
    return ids, torch.from_numpy(X).to(dev, dt), np.concatenate(owner), np.concatenate(frac)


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


def dist_fn(c, n, span_m):
    """Cumulative driven distance (m) at time t: audio if available, else uniform with the base span."""
    T = n / 50.0
    v = SPD.get(c)
    if v is None or len(v) < 10:
        return lambda t: span_m * np.clip(np.asarray(t) / T, 0, 1)
    D = np.r_[0.0, np.cumsum(v) * 0.02 * KAPPA]
    tt = np.arange(len(D)) * 0.02
    return lambda t: np.interp(t, tt, D)


def fit_clip(c, t, n, base, tq, fa, rel=REL, sb=SB, win=0.5):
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
    dq = target - (fs + span * sh(tqs))  # keep the base shape, move with the new ends
    new = old + at(t, po + dq) - at(t, po)
    row = dict(clip_id=c, fraction_start=nfs % 1.0, fraction_end=nfe % 1.0)
    for i in range(6):
        row[f"x{i + 1}"], row[f"y{i + 1}"] = new[i, 0], new[i, 1]
    return row


def anchors_for(ids_q, X, owner_db, frac_db):
    """Probes every STEP frames of each test clip; returns {clip: (tq, fa)} for frames with NCC >= TH."""
    Q, qc, qt = [], [], []
    for c in ids_q:
        x = np.load(TD / "test" / f"{c}.npy")
        idx = np.arange(0, len(x), STEP)
        Q.append(norm(x[idx]))
        qc += [c] * len(idx)
        qt.append(idx / 50.0)
    Q, qc, qt = np.concatenate(Q), np.array(qc), np.concatenate(qt)
    best, arg = match(X, owner_db, Q)
    ok = best >= TH
    return {c: (qt[ok & (qc == c)], frac_db[arg[ok & (qc == c)]]) for c in np.unique(qc[ok])}


base = pd.read_csv(BASE).set_index("clip_id")
ov = pd.read_csv(OVERLAP).set_index("clip_id").score
cand = base[~base.track.isin(UNSEEN)]
cand = cand[ov.reindex(cand.index).fillna(0) < 0.995]
rows = []
for t in sorted(cand.track.unique()):
    ids_q = [c for c in cand.index[cand.track == t] if (TD / "test" / f"{c}.npy").exists()]
    ids, X, owner_db, frac_db = train_db(t)
    anc = anchors_for(ids_q, X, owner_db, frac_db)
    for c, (tq, fa) in anc.items():
        n = len(np.load(TD / "test" / f"{c}.npy", mmap_mode="r"))
        b = base.loc[c]
        bd = dict(fs=b.fraction_start, fe=b.fraction_end, **{k: b[k] for k in COLS})
        r = fit_clip(c, t, n, bd, tq, fa)
        if r is not None:
            rows.append(r)
    print(f"{t}: {len(ids_q)} candidates, {len(anc)} with anchors", flush=True)
    del X
R = pd.DataFrame(rows).set_index("clip_id")
R.to_csv(OUT)
print(f"{len(R)} anchored rows of {len(cand)} candidates; wrote {OUT}")
