"""Fine frame alignment of seen-circuit clips to other laps' frames (positions from telemetry).

Per query clip (track known, A1 start/end as the initial guess, audio distance shape D(t)) and per end, a window of
SEG seconds: positions of its frames are modelled as p(k) = p_end + dl + b * sc * (D(k) - D(k_end)), sc = A1 span / D(T),
dl in +-30 m, b in 0.96..1.04. For every train clip of the track covering the stretch (other laps only), the NCC
between the query's frame thumbnails (src/thumbs.py: 96x24 gray scenery band) and that lap's frames, interpolated at
p(k) and averaged over k, gives a surface S_lap(dl, b). Laps are ranked by their best value (same car / same camera ->
high); the mean surface of the top-K laps is maximised -> aligned start and end. Results for several K become stacker
features (src/end_stack.py).
Database exclusions: OOF queries (fold >= 0) skip their own lap and all holdout laps; holdout queries skip all
holdout laps; test queries use every train clip.
Usage: python -u -I src/frame_align.py <data_dir> <thumbs_dir> <a1_dir> <oof_speed.npz> <test_speed.npz> <seg_s>
                                       <out_dir> <track> <chunk k> <n chunks>
  a1_dir: a1_oof.csv, a1_holdout.parquet, a1_test.csv (src/a1_rows.py)
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from submission import track_length  # noqa: E402

DATA, TD, A1 = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
SP_OOF, SP_TEST, SEG, OUT, T = sys.argv[4], sys.argv[5], float(sys.argv[6]), Path(sys.argv[7]), sys.argv[8]
CK, NCK = int(sys.argv[9]), int(sys.argv[10])
QSTEP = 2  # every 2nd frame of a window
KS = (1, 3, 5, 10, 20)
DL = np.arange(-30, 30.01, 0.5)
BS = np.round(np.arange(0.96, 1.0401, 0.005), 4)
OUT.mkdir(parents=True, exist_ok=True)
t0 = time.time()


def load_speed(p, split=None):
    z = np.load(p)
    off = z["offsets"]
    sp = z["split"] if "split" in z.files else None
    return {c: z["speed"][off[i]:off[i + 1]].astype(np.float64) for i, c in enumerate(z["clip_ids"])
            if split is None or sp is None or sp[i] == split}


def norm(x):
    x = x.astype(np.float32)
    x -= x.mean(1, keepdims=True)
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-6
    return x


L = track_length(DATA, T)
tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
fo = pd.read_csv(Path(__file__).resolve().parents[1] / "splits/folds.csv").set_index("clip_id")
lap = fo.lap_id.astype(str)
fold = fo.fold

# ---------------- queries
oof = pd.read_csv(A1 / "a1_oof.csv").set_index("clip_id")
oof = oof[(oof.fold >= 0) & (oof.track == T)]
ho = pd.read_parquet(A1 / "a1_holdout.parquet")
ho = ho[ho.track == T]
te = pd.read_csv(A1 / "a1_test.csv").set_index("clip_id")
te = te[te.track == T]
Q = [(c, "oof", r.fraction_start, r.fraction_end) for c, r in oof.iterrows()] + \
    [(c, "ho", r.fraction_start, r.fraction_end) for c, r in ho.iterrows()] + \
    [(c, "test", r.fraction_start, r.fraction_end) for c, r in te.iterrows()]
Q = sorted(Q)[CK::NCK]
sp_oof, sp_ho, sp_te = load_speed(SP_OOF), load_speed(SP_TEST, 0), load_speed(SP_TEST, 1)  # test npz: split 0 = holdout

# ---------------- database: train clips of the track
ids = tr.index[tr.track == T]
tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "track_fraction"])
tel = tel[tel.clip_id.isin(ids)]
DB = {}
for c, g in tel.groupby("clip_id"):
    f = TD / "train" / f"{c}.npy"
    if not f.exists():
        continue
    x = np.load(f)
    pc = np.unwrap(g.track_fraction.to_numpy() * 2 * np.pi) / (2 * np.pi) * L
    m = min(len(pc), len(x))
    pc = pc[:m]
    if np.any(np.diff(pc) <= 0):
        o = np.argsort(pc)
        pc, x = pc[o], x[:m][o]
    DB[c] = (pc, norm(x[:m]).astype(np.float16), lap.get(c, c), fold.get(c, 0))
print(f"{T} chunk {CK}/{NCK}: {len(Q)} queries, database {len(DB)} clips, L {L:.0f} m ({time.time() - t0:.0f} s)", flush=True)

rows = []
for qi, (q, role, fs, fe) in enumerate(Q):
    sp = {"oof": sp_oof, "ho": sp_ho, "test": sp_te}[role].get(q)
    f = TD / ("test" if role == "test" else "train") / f"{q}.npy"
    rec = dict(clip_id=q, role=role, track=T, fs_a1=fs, fe_a1=fe)
    if sp is None or not f.exists():
        rows.append(rec)
        continue
    xq = norm(np.load(f))
    D = np.r_[0.0, np.cumsum(sp) * 0.02]
    n = min(len(xq), len(D))
    span = ((fe - fs) % 1) * L
    if n < 20 or D[n - 1] < 5 or span < 5:
        rows.append(rec)
        continue
    sc = span / D[n - 1]
    p0 = fs * L
    pe = p0 + span
    nf = min(n, int(SEG * 50))  # separate short windows at the start and the end: the audio shape error is tiny there
    segs = [(np.arange(0, nf, QSTEP), p0, 0.0), (np.arange(n - nf, n, QSTEP), pe, D[n - 1])]
    grids = [base + DL[:, None, None] + (sc * BS)[None, :, None] * (D[ks] - d0)[None, None, :] for ks, base, d0 in segs]
    lo = min(g.min() for g in grids) - 3
    hi = max(g.max() for g in grids) + 3
    allk = np.unique(np.concatenate([ks for ks, _, _ in segs]))
    kidx = [np.searchsorted(allk, ks) for ks, _, _ in segs]
    Xk = xq[allk]
    qlap = lap.get(q, q)
    assert role == "test" or q in lap.index, f"query id lost for {role} query: {q!r}"  # guards the own-lap exclusion
    ns = len(segs)
    surfs, affs = [[] for _ in range(ns)], [[] for _ in range(ns)]  # each window ranks its own laps
    for c, (pc, xc, cl, cf) in DB.items():
        if role != "test" and (cf == -1 or cl == qlap):
            continue
        pcm = pc + L * np.round((p0 - pc) / L)
        j = np.where((pcm > lo) & (pcm < hi))[0]
        if len(j) < 20:
            continue
        pj = pcm[j]
        if np.any(np.diff(pj) <= 0):
            continue
        S = Xk @ xc[j].astype(np.float32).T
        for si, (g, ki) in enumerate(zip(grids, kidx)):
            val = np.full(g.shape, np.nan, np.float32)
            for a_, k in enumerate(ki):
                pk = g[:, :, a_]
                ok = (pk >= pj[0]) & (pk <= pj[-1])
                if ok.any():
                    val[:, :, a_][ok] = np.interp(pk[ok], pj, S[k])
            cov = np.isfinite(val).mean(-1)
            if cov.max() < 0.5:
                continue
            with np.errstate(all="ignore"):
                sl = np.where(cov >= 0.5, np.nanmean(val, -1), np.nan)
            affs[si].append(np.nanmax(sl))
            surfs[si].append(np.nan_to_num(sl, nan=np.nanmin(sl)))
    rec.update(n_laps=min(len(x) for x in affs))
    if all(len(x) >= 1 for x in affs):
        orders = [np.argsort(-np.array(x)) for x in affs]
        rec.update(aff1=float(np.mean([affs[si][o[0]] for si, o in enumerate(orders)])),
                   affmed=float(np.mean([np.median(x) for x in affs])))
        for K in KS:
            res = []
            for si in range(ns):
                surf = np.mean([surfs[si][i] for i in orders[si][:K]], 0)
                i, b = np.unravel_index(surf.argmax(), surf.shape)
                res.append((DL[i], BS[b], float(surf.max() - np.median(surf))))
            rec[f"fs_k{K}"] = ((p0 + res[0][0]) / L) % 1
            rec[f"fe_k{K}"] = ((pe + res[1][0]) / L) % 1
            rec[f"pk_k{K}"] = res[0][2]
            rec[f"pke_k{K}"] = res[1][2]
    rows.append(rec)
    if qi % 50 == 0:
        print(f"  {qi}/{len(Q)} ({time.time() - t0:.0f} s)", flush=True)
pd.DataFrame(rows).to_csv(OUT / f"align_{T}_{CK}.csv", index=False)
print(f"done {len(rows)} rows ({time.time() - t0:.0f} s)", flush=True)
