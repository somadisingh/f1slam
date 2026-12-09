"""SIFT end placement features for the end stacker (src/end_stack.py).

For each clip end (first / last frame) match the frame against frames of other train laps of the same circuit within
+-W m of a prior position, take the parabolic peak of the inlier-count curve per ref lap and the inlier-weighted mean
over up to NLAP laps. Output is the matched position as a track fraction, unwrapped near the prior.

Roles and priors (pre-stack path_audio rows, src/path_audio.py):
  oof  : OOF rows (fold >= 0); refs exclude the same (track, group_id) and all holdout laps
  ho   : holdout rows; refs exclude all holdout laps
  test : test rows (seen circuits only); refs = any train lap

usage: python -I src/sift_ends.py <data> <oof_rows.csv> <ho_rows.csv> <test_rows.csv> <out_dir> <shard> <nshard>
           [nproc] [only.csv]
  only.csv (role, clip_id, end) restricts the task list. The shipped features are two passes: priors from an earlier
  A1 (dir 1), then the fused-A1 rows for the ends whose centre moved (dir 2, overrides dir 1 in the stacker).
"""
import os, sys, glob, time, numpy as np, pandas as pd, cv2
from multiprocessing import Pool

D, OOF, HO, TEST, OUT = sys.argv[1:6]
W, NLAP, Y0, Y1, MAXF, MIN_INL = 30.0, 5, 0.07, 0.47, 120, 15

tr = pd.read_csv(f"{D}/train.csv").set_index("clip_id")
fo = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../splits/folds.csv")).set_index("clip_id")
L = {}
for f in glob.glob(f"{D}/tracks/*.csv"):
    m = pd.read_csv(f); xy = m[["x_m", "y_m"]].to_numpy()
    L[m.track.iloc[0]] = np.linalg.norm(np.diff(np.r_[xy, xy[:1]], axis=0), axis=1).sum()
PRI = {k: pd.read_csv(f).set_index("clip_id") for k, f in zip(("oof", "ho", "test"), (OOF, HO, TEST))}
PRI["test"] = PRI["test"][PRI["test"].track.isin(tr.track.unique())]
tel = pd.read_csv(f"{D}/train_telemetry.csv", usecols=["clip_id", "track_fraction"])
FR = {c: g.to_numpy() for c, g in tel.groupby("clip_id").track_fraction}
del tel
TRK_CLIPS = {k: list(g.index) for k, g in tr.groupby("track")}

sift = cv2.SIFT_create(nfeatures=1500)
bf = cv2.BFMatcher()


def frames(path, idx):
    c = cv2.VideoCapture(path); out = {}; idx = sorted(set(idx)); c.set(1, idx[0]); k = idx[0]; want = set(idx)
    while k <= idx[-1]:
        ok, f = c.read()
        if not ok: break
        if k in want: out[k] = f
        k += 1
    return out


def feat(f):
    g = cv2.cvtColor(cv2.resize(f, (960, 540)), cv2.COLOR_BGR2GRAY)[int(540 * Y0):int(540 * Y1)]
    kp, d = sift.detectAndCompute(g, None)
    return np.float32([k.pt for k in kp]), d


def match(a, b):
    (pa, da), (pb, db) = a, b
    if da is None or db is None or len(da) < 10 or len(db) < 10: return 0
    mm = [p[0] for p in bf.knnMatch(da, db, k=2) if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(mm) < 12: return len(mm) // 2
    q = pa[[m.queryIdx for m in mm]]; r = pb[[m.trainIdx for m in mm]]
    _, inl = cv2.findFundamentalMat(q, r, cv2.FM_RANSAC, 2.0, 0.99)
    return 0 if inl is None else int(inl.sum())


def query_frame(role, c, end):
    path = f"{D}/{'validation' if role == 'test' else 'train'}/{c}.mp4"
    if role == "test":
        n = int(cv2.VideoCapture(path).get(cv2.CAP_PROP_FRAME_COUNT))
    else:
        n = len(FR[c])
    if not end:
        qd = frames(path, [0]); return qd.get(0)
    for back in (4, 30, 90):  # some videos are a few frames shorter than their telemetry / frame count
        qd = frames(path, list(range(max(n - back, 0), n)))
        if qd: return qd[max(qd)]
    return None


def refs_for(role, c, k):
    cands = TRK_CLIPS[k]
    if role == "oof":
        g = fo.at[c, "group_id"]
        cands = [r for r in cands if fo.at[r, "fold"] >= 0 and fo.at[r, "group_id"] != g]
    elif role == "ho":
        cands = [r for r in cands if fo.at[r, "fold"] >= 0]
    return [r for r in cands if r != c and r in FR]


def one(task):
    role, c, end = task
    row = dict(clip_id=c, role=role, end="end" if end else "start", sift_frac=np.nan, sift_med=np.nan,
               n_inl=0.0, nlap=0, ok=0)
    try:
        pr = PRI[role]; k = pr.at[c, "track"]; Lk = L[k]
        p_pri = pr.at[c, "fraction_end" if end else "fraction_start"] * Lk
        qf_img = query_frame(role, c, end)
        if qf_img is None: return row
        qf = feat(qf_img)
        cands = refs_for(role, c, k)
        rng = np.random.default_rng(int(c[:8], 16) + int(end)); rng.shuffle(cands)
        ests = []
        for r in cands:
            P = FR[r] * Lk; P = p_pri + ((P - p_pri + Lk / 2) % Lk - Lk / 2)
            j = np.where(np.abs(P - p_pri) <= W)[0]
            if len(j) < 20 or j[0] == 0 or j[-1] == len(P) - 1: continue
            j = j[::int(np.ceil(len(j) / MAXF))]
            fr = frames(f"{D}/train/{r}.mp4", list(j))
            nj = np.array([match(qf, feat(fr[i])) if i in fr else 0 for i in j], float); Pj = P[j]
            b = int(nj.argmax())
            if nj[b] < MIN_INL: continue
            if 0 < b < len(nj) - 1:
                a0, a1, a2 = nj[b - 1], nj[b], nj[b + 1]; den = a0 - 2 * a1 + a2
                off = 0.5 * (a0 - a2) / den if den < 0 else 0.0
                pk = np.interp(b + off, np.arange(len(Pj)), Pj)
            else:
                pk = Pj[b]
            ests.append((pk, nj[b]))
            if len(ests) >= NLAP: break
        if not ests: return row
        E = np.array(ests)
        row.update(sift_frac=np.average(E[:, 0], weights=E[:, 1]) / Lk, sift_med=np.median(E[:, 0]) / Lk,
                   n_inl=float(np.median(E[:, 1])), nlap=len(E), ok=1)
    except Exception as e:  # keep the shard alive; row stays ok=0
        print("ERR", role, c, end, repr(e), flush=True)
    return row


def tasks():
    T = []
    for role in ("ho", "test", "oof"):
        for c in sorted(PRI[role].index):
            if role != "test" and c not in FR: continue
            T += [(role, c, False), (role, c, True)]
    if len(sys.argv) > 9:
        keep = set(pd.read_csv(sys.argv[9]).apply(lambda r: (r.role, r.clip_id, r.end == "end"), axis=1))
        T = [t for t in T if t in keep]
    return T


if __name__ == "__main__":
    sh, nsh = int(sys.argv[6]), int(sys.argv[7]); npr = int(sys.argv[8]) if len(sys.argv) > 8 else 16
    os.makedirs(OUT, exist_ok=True); out = f"{OUT}/shard_{sh:03d}.csv"
    if os.path.exists(out): print("exists", out); sys.exit(0)
    T = tasks()[sh::nsh]; t0 = time.time(); rows = []
    print(f"shard {sh}/{nsh}: {len(T)} ends", flush=True)
    with Pool(npr) as p:
        for i, r in enumerate(p.imap_unordered(one, T, chunksize=1)):
            rows.append(r)
            if (i + 1) % 100 == 0: print(f"{i + 1}/{len(T)} {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(out + ".tmp", index=False); os.replace(out + ".tmp", out)
    print("done", out, f"{time.time() - t0:.0f}s ok={np.mean([r['ok'] for r in rows]):.3f}", flush=True)
