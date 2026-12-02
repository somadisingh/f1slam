"""Local-feature re-ranking of A1 kNN candidates, OOF pilot (Codex review: seen localisation first). CPU only.

A1's kNN ranks database frames by global-descriptor similarity only. Here each query frame's top M candidates (distinct
reference lap and 25 m bin, as in a1_hmm LAPDEDUP) are verified with SIFT on the scenery band: ratio-test matches,
static matches dropped (|shift| < 1.5 px: halo, TV graphics), fundamental-matrix RANSAC, inlier count. a1_hmm then adds
RRG * log1p(inliers) to the candidate's softmax logit (a1_hmm.py RRG / RRONLY, env A1_RRFILE).

Steps (each resumable; outputs under <out>):
  plan   pick N_CLIPS random OOF clips; candidates per query frame -> plan.npz, plan_clips.csv
  feat   SIFT on every needed frame (query + candidate), shard k of n over the clips that hold them -> feats/<clip>.npz
  match  inliers per (query frame, candidate), shard k of n over the pilot clips -> match_<k>.npz
  merge  N x K int16 inliers (0 = not verified) + candidate mask -> rr_inl.npz; frame-level diagnostics
usage:
  python -I analysis/rerank_lf.py plan  <emb_dir> <lap.npz> <data_dir> <out>     env N_CLIPS (600) M (8) SEED (0)
  python -I analysis/rerank_lf.py feat  <emb_dir> <data_dir> <out> <k> <n>       env WORKERS (24)
  python -I analysis/rerank_lf.py match <emb_dir> <out> <k> <n>                  env WORKERS (24)
  python -I analysis/rerank_lf.py merge <emb_dir> <data_dir> <out> <n>
"""
import os
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

W, H, BAND, NFEAT, RATIO, STATIC, FTHR = 960, 540, 248, 400, 0.8, 1.5, 1.5
LAPBIN = 25.0


def frames_meta(E):
    z = np.load(E / "a1_frames.npz")
    m = {k: z[k] for k in ("clip_ids", "split", "offsets", "frame_idx", "frame_track", "frame_frac")}
    m["row_clip"] = np.repeat(np.arange(len(m["clip_ids"])), np.diff(m["offsets"]))
    return m


def track_lengths(data):
    from a1_hmm import load_maps
    from submission import TRACKS
    maps = load_maps(data)
    return np.array([maps[t][2] for t in TRACKS])


# ----------------------------------------------------------------------------------------------------------- plan
def plan(E, LAPF, DATA, OUT):
    N, M, SEED = int(os.environ.get("N_CLIPS", 600)), int(os.environ.get("M", 8)), int(os.environ.get("SEED", 0))
    z = frames_meta(E)
    kn = np.load(E / "a1_knn_emb.npz")
    lf = np.load(LAPF)
    nt, nf, cf = kn["nbr_track"], kn["nbr_frac"], kn["clip_fold"]
    nl, nfr = lf["nbr_lap"], lf["nbr_frame"]
    Lk = track_lengths(DATA)
    pool = np.where((cf >= 0) & (cf <= 4))[0]
    pick = np.sort(np.random.default_rng(SEED).choice(pool, N, replace=False))
    off = z["offsets"]
    q = np.concatenate([np.arange(off[c], off[c + 1]) for c in pick])
    cand = np.full((len(q), M), -1, np.int64)
    slot = np.full((len(q), M), -1, np.int16)
    for i, r in enumerate(q):
        seen, m = set(), 0
        for j in range(nt.shape[1]):  # neighbours are sorted by similarity (torch.topk)
            if nt[r, j] < 0 or nfr[r, j] < 0:
                continue
            key = (int(nl[r, j]), int(nf[r, j] * Lk[nt[r, j]] / LAPBIN))
            if key in seen:
                continue
            seen.add(key)
            cand[i, m], slot[i, m] = nfr[r, j], j
            m += 1
            if m == M:
                break
    np.savez(OUT / "plan.npz", clips=pick, q=q, cand=cand, slot=slot)
    pd.DataFrame({"clip_id": z["clip_ids"][pick]}).to_csv(OUT / "plan_clips.csv", index=False)
    need = np.unique(np.r_[q, cand[cand >= 0]])
    print(f"plan: {N} clips, {len(q)} query frames, candidates per frame mean {(cand >= 0).sum(1).mean():.2f}; "
          f"{len(need)} frames to describe in {len(np.unique(z['row_clip'][need]))} clips", flush=True)


# ----------------------------------------------------------------------------------------------------------- feat
G = {}


def feat_one(c):
    import av
    import cv2
    cv2.setNumThreads(1)
    cid = G["ids"][c]
    dst = G["out"] / "feats" / f"{cid}.npz"
    if dst.exists():
        return 0
    rows = G["by_clip"][c]
    want = {int(G["fidx"][r]): int(r) for r in rows}
    last = max(want)
    sift = cv2.SIFT_create(nfeatures=NFEAT)
    got_rows, cnt, xy, de = [], [], [], []
    try:
        with av.open(str(G["data"] / ("train" if G["split"][c] == 0 else "validation") / f"{cid}.mp4")) as cont:
            s = cont.streams.video[0]
            s.thread_type = "NONE"
            for n, f in enumerate(cont.decode(s)):
                if n in want:
                    g = f.reformat(width=W, height=H, format="gray").to_ndarray()[:BAND]
                    kp, d = sift.detectAndCompute(g, None)
                    k = 0 if d is None else len(kp)
                    got_rows.append(want[n]); cnt.append(k)
                    if k:
                        xy.append(np.array([p.pt for p in kp], np.float32)); de.append(np.clip(d, 0, 255).astype(np.uint8))
                if n >= last:
                    break
    except Exception as e:  # noqa: BLE001
        print(f"FAIL {cid}: {e}", flush=True)
        return -1
    tmp = dst.with_name(dst.stem + ".tmp.npz")
    np.savez(tmp, rows=np.array(got_rows, np.int64), cnt=np.array(cnt, np.int32),
             xy=np.concatenate(xy) if xy else np.zeros((0, 2), np.float32),
             desc=np.concatenate(de) if de else np.zeros((0, 128), np.uint8))
    tmp.rename(dst)
    return 1


def feat(E, DATA, OUT, k, n):
    z = frames_meta(E)
    p = np.load(OUT / "plan.npz")
    need = np.unique(np.r_[p["q"], p["cand"][p["cand"] >= 0]])
    rc = z["row_clip"][need]
    clips = np.unique(rc)
    by_clip = {c: need[rc == c] for c in clips}
    (OUT / "feats").mkdir(exist_ok=True)
    G.update(ids=z["clip_ids"], split=z["split"], fidx=z["frame_idx"], by_clip=by_clip, out=OUT, data=DATA)
    mine = clips[k::n]
    with get_context("fork").Pool(int(os.environ.get("WORKERS", 24))) as pool:
        r = list(pool.imap_unordered(feat_one, mine, chunksize=4))
    print(f"feat shard {k}/{n}: {len(mine)} clips, new {r.count(1)}, skipped {r.count(0)}, failed {r.count(-1)}",
          flush=True)


# ----------------------------------------------------------------------------------------------------------- match
def load_feats(path):
    f = np.load(path)
    o = np.r_[0, np.cumsum(f["cnt"])]
    xy, de = f["xy"], f["desc"].astype(np.float32)
    return {int(r): (xy[o[i]:o[i + 1]], de[o[i]:o[i + 1]]) for i, r in enumerate(f["rows"])}


def verify(a, b, bf):
    import cv2
    (xa, da), (xb, db) = a, b
    if len(da) < 8 or len(db) < 8:
        return 0, 0, np.nan
    mm = bf.knnMatch(da, db, k=2)
    good = [m[0] for m in mm if len(m) == 2 and m[0].distance < RATIO * m[1].distance]
    if len(good) < 8:
        return 0, len(good), np.nan
    pa = np.float32([xa[m.queryIdx] for m in good])
    pb = np.float32([xb[m.trainIdx] for m in good])
    mov = np.hypot(*(pa - pb).T) >= STATIC
    pa, pb = pa[mov], pb[mov]
    if len(pa) < 8:
        return 0, len(good), np.nan
    try:
        F, mask = cv2.findFundamentalMat(pa, pb, cv2.USAC_MAGSAC, FTHR, 0.999, 2000)
    except cv2.error:  # degenerate sample (OpenCV 5.1 USAC asserts instead of returning None)
        mask = None
    if mask is None:
        return 0, len(good), np.nan
    k = mask.ravel().astype(bool)
    ls = np.nan
    if k.sum() >= 8:  # relative zoom of the candidate vs the query on the inliers: a camera further along sees it larger
        try:
            A, _ = cv2.estimateAffinePartial2D(pa[k], pb[k], method=cv2.RANSAC, ransacReprojThreshold=3.0)
        except cv2.error:
            A = None
        if A is not None and np.hypot(A[0, 0], A[1, 0]) > 0:
            ls = float(np.log(np.hypot(A[0, 0], A[1, 0])))
    return int(k.sum()), len(good), ls


def match_one(c):
    import cv2
    cv2.setNumThreads(1)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    ids, rc, q, cand = G["ids"], G["row_clip"], G["q"], G["cand"]
    sel = np.where(rc[q] == c)[0]
    cache = {}

    def get(row):
        cc = rc[row]
        if cc not in cache:
            p = G["out"] / "feats" / f"{ids[cc]}.npz"
            cache[cc] = load_feats(p) if p.exists() else {}
        return cache[cc].get(int(row))

    inl = np.zeros((len(sel), cand.shape[1]), np.int16)
    nrat = np.zeros_like(inl)
    lsc = np.full(inl.shape, np.nan, np.float32)
    for a, i in enumerate(sel):
        fq = get(q[i])
        if fq is None:
            continue
        for m, r in enumerate(cand[i]):
            if r < 0:
                continue
            fc = get(r)
            if fc is not None:
                inl[a, m], nrat[a, m], lsc[a, m] = verify(fq, fc, bf)
    return sel, inl, nrat, lsc


def match(E, OUT, k, n):
    z = frames_meta(E)
    p = np.load(OUT / "plan.npz")
    G.update(ids=z["clip_ids"], row_clip=z["row_clip"], q=p["q"], cand=p["cand"], out=OUT)
    mine = p["clips"][k::n]
    sel, inl, nrat, lsc = [], [], [], []
    with get_context("fork").Pool(int(os.environ.get("WORKERS", 24))) as pool:
        for s_, i_, r_, l_ in pool.imap_unordered(match_one, mine):
            sel.append(s_); inl.append(i_); nrat.append(r_); lsc.append(l_)
    np.savez(OUT / f"match_{k}.npz", sel=np.concatenate(sel), inl=np.concatenate(inl), nrat=np.concatenate(nrat),
             lsc=np.concatenate(lsc))
    print(f"match shard {k}/{n}: {len(mine)} clips", flush=True)


# ----------------------------------------------------------------------------------------------------------- merge
def merge(E, DATA, OUT, n):
    z = frames_meta(E)
    kn = np.load(E / "a1_knn_emb.npz")
    p = np.load(OUT / "plan.npz")
    q, cand, slot = p["q"], p["cand"], p["slot"]
    inl = np.zeros(cand.shape, np.int16)
    nrat = np.zeros(cand.shape, np.int16)
    lsc = np.full(cand.shape, np.nan, np.float32)
    for k in range(n):
        m = np.load(OUT / f"match_{k}.npz")
        inl[m["sel"]], nrat[m["sel"]], lsc[m["sel"]] = m["inl"], m["nrat"], m["lsc"]
    N, K = kn["nbr_track"].shape
    full = np.zeros((N, K), np.int16)
    fls = np.full((N, K), np.nan, np.float16)
    cm = np.zeros((N, K), bool)
    ver = np.zeros(N, bool)
    ii, mm = np.nonzero(slot >= 0)
    full[q[ii], slot[ii, mm]] = inl[ii, mm]
    fls[q[ii], slot[ii, mm]] = lsc[ii, mm]
    cm[q[ii], slot[ii, mm]] = True
    ver[q] = True
    np.savez(OUT / "rr_inl.npz", inl=full, lsc=fls, cand=cm, ver=ver)
    print(f"merged: {len(q)} verified query frames, {int(cm.sum())} candidates; inliers median "
          f"{np.median(inl[slot >= 0]):.0f}, share 0: {(inl[slot >= 0] == 0).mean():.3f}", flush=True)
    # frame-level check: position error of each candidate (same track as the query) against the query's own truth
    Lk = track_lengths(DATA)
    ft, ff = z["frame_track"][q], z["frame_frac"][q]
    nt, nf, ns = kn["nbr_track"], kn["nbr_frac"], kn["nbr_sim"]
    js = np.maximum(slot, 0).astype(int)
    ct, cf, cs = nt[q[:, None], js], nf[q[:, None], js], ns[q[:, None], js].astype(np.float64)
    valid = slot >= 0
    err = np.where(ct == ft[:, None], np.abs((cf - ff[:, None] + 0.5) % 1 - 0.5) * Lk[np.maximum(ct, 0)], np.inf)
    err[~valid] = np.nan
    print("\n== inliers by candidate position error (same track; different track = inf) ==")
    for lo, hi in ((0, 5), (5, 15), (15, 50), (50, 1e9), (np.inf, np.inf)):
        s = valid & (err >= lo) & ((err < hi) if np.isfinite(hi) else np.isinf(err))
        if s.any():
            print(f"  err {lo:>5}-{hi:<8}: n {int(s.sum()):7d}  inliers mean {inl[s].mean():6.1f} median "
                  f"{np.median(inl[s]):5.0f}  ratio matches mean {nrat[s].mean():6.1f}")
    print("\n== frame-level pick: argmax of 50*sim + g*log1p(inliers) over the M candidates ==")
    for g in (0, 0.5, 1, 2, 4, 8, 1e6):
        sc = np.where(valid, 50 * cs + g * np.log1p(inl), -np.inf)
        b = sc.argmax(1)
        e = err[np.arange(len(q)), b]
        ok = valid.any(1)
        print(f"  g {g:>7g}: picked within 10 m {np.mean(e[ok] < 10):.4f}, within 25 m {np.mean(e[ok] < 25):.4f}, "
              f"median err {np.median(e[ok & np.isfinite(e)]):.2f} m")
    # signed along-track offset of the candidate (candidate - query, m) vs its log zoom
    sgn = np.where(ct == ft[:, None], ((cf - ff[:, None] + 0.5) % 1 - 0.5) * Lk[np.maximum(ct, 0)], np.nan)
    ok2 = valid & np.isfinite(lsc) & (np.abs(sgn) < 50) & (np.abs(lsc) < 1)
    if ok2.sum() > 20:
        b1 = np.polyfit(lsc[ok2], sgn[ok2], 1)
        print(f"\n== zoom: corr(log scale, signed offset) {np.corrcoef(lsc[ok2], sgn[ok2])[0, 1]:+.3f} on {int(ok2.sum())} "
              f"same-track candidates within 50 m; offset ~ {b1[0]:.1f} * log s + {b1[1]:.1f} m; |log s| has scale "
              f"{np.nanmedian(np.abs(lsc[ok2])):.4f}")
        for lo, hi in ((0, 5), (5, 15), (15, 50)):
            s_ = ok2 & (np.abs(sgn) >= lo) & (np.abs(sgn) < hi)
            print(f"  |offset| {lo}-{hi} m: median |log s| {np.median(np.abs(lsc[s_])):.4f}")
        res = sgn[ok2] - np.polyval(b1, lsc[ok2])
        print(f"  offset residual after the zoom fit: median |.| {np.median(np.abs(res)):.2f} m vs raw "
              f"{np.median(np.abs(sgn[ok2])):.2f} m")
        for h in (0.5, 1, 2, 4):  # pick: penalise predicted |offset| from zoom
            pen = np.where(np.isfinite(lsc) & (np.abs(lsc) < 1), np.abs(np.polyval(b1, np.nan_to_num(lsc))), 25.0)
            sc = np.where(valid, 50 * cs + np.log1p(inl) - h * pen / 10, -np.inf)
            e = err[np.arange(len(q)), sc.argmax(1)]
            print(f"  pick 50 sim + log1p(inl) - {h} * |zoom offset| / 10 m: within 10 m {np.mean(e[valid.any(1)] < 10):.4f}")
    best = np.nanmin(np.where(valid, err, np.nan), 1)
    print(f"  oracle (best of M): within 10 m {np.mean(best[np.isfinite(best)] < 10):.4f}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "plan":
        plan(Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]), Path(sys.argv[5]))
    elif cmd == "feat":
        feat(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]))
    elif cmd == "match":
        match(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
    elif cmd == "merge":
        merge(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), int(sys.argv[5]))
