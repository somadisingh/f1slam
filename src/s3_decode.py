"""S3 (PLAN §11): frame kNN against labelled train frames -> track + fraction(t) -> start, end, 6 path points from the map.

Per query clip (frames at t_j = frame_idx / 50 s, K nearest train frames each, with track k_n, fraction f_n, sim s_n):
  1. candidate tracks = top-3 by sum_j max_n{s_n : k_n = k}
  2. per candidate, fit the trajectory f(t) = tau_k^-1(tau_k(a) + s * t), where tau_k(f) is the time to reach fraction f
     at the track's mean telemetry speed profile (database clips only) and s is a speed factor; objective
     sum_j max_n s_n * tri(|f_n - f(t_j)| * L_k, 25 m); coarse grid (10 m x 9 speeds) then fine (1 m x 13 speeds)
  3. track = candidate with the best objective; start = a, end = f(T), path = map(f(q T)) for q = 0.25 ... 0.75
T = n_frames / 50 (equals duration_s for the 88 % of clips with n_samples - 1 frames).

Usage:
  env/bin/python -u -I src/s3_decode.py <emb_dir> <meta_dir> <folds.csv> <out_dir> oof   # 5-fold OOF score
  env/bin/python -u -I src/s3_decode.py <emb_dir> <meta_dir> <folds.csv> <out_dir> test  # submission.csv
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metric import score  # noqa: E402
from submission import write  # noqa: E402

K, KER_M, NB, FPS = 32, 25.0, 1000, 50.0
QS = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
GRID = np.linspace(0, 1, NB + 1)
S_COARSE = np.linspace(0.70, 1.30, 13)


# ---------------------------------------------------------------- data
def load_emb(d):
    parts = [np.load(p) for p in sorted(Path(d).glob("emb_*.npz"))]
    clips, fidx, desc, owner = [], [], [], []
    off = 0
    for z in parts:
        o = z["offsets"]
        for i, cid in enumerate(z["clip_ids"]):
            clips.append(dict(clip_id=str(cid), split=int(z["split"][i]), n_frames=int(z["n_frames"][i]),
                              lo=off + int(o[i]), hi=off + int(o[i + 1])))
        fidx.append(z["frame_idx"]); desc.append(z["desc"]); off += int(o[-1])
    return pd.DataFrame(clips).set_index("clip_id"), np.concatenate(fidx), np.concatenate(desc)


def load_maps(meta):
    maps = {}
    for f in (Path(meta) / "tracks").glob("*.csv"):
        m = pd.read_csv(f); xy = m[["x_m", "y_m"]].to_numpy()
        maps[m.track.iloc[0]] = (m.fraction.to_numpy(), xy, np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())
    return maps


def tau_tables(tel, tracks_of, db_clips, maps):
    """tau_k on GRID from the mean speed profile of database clips (no query-fold telemetry)."""
    t = tel[tel.clip_id.isin(db_clips)]
    t = t.assign(track=t.clip_id.map(tracks_of), b=np.minimum((t.track_fraction * NB).astype(int), NB - 1))
    out = {}
    for k, g in t.groupby("track"):
        v = g.groupby("b").speed_mps.mean().reindex(range(NB)).interpolate(limit_direction="both").to_numpy()
        L = maps[k][2]
        out[k] = np.concatenate([[0], np.cumsum(L / NB / np.maximum(v, 5.0))])
    return out


# ---------------------------------------------------------------- decoder (worker side)
G = {}


def winit(g):
    G.update(g)


def traj(tau, a, s, t):
    """f(t) for hypotheses a (H,), s (H,) at times t (m,) -> (H, m)."""
    return np.interp(np.interp(a, GRID, tau)[:, None] + s[:, None] * t[None, :], tau, GRID)


def fit(tau, L, t, nf, w):
    def obj(a, s):
        f = traj(tau, a, s, t)  # (H, m)
        d = np.abs(nf[None] - f[:, :, None]) * L  # (H, m, K)
        return (np.clip(1 - d / KER_M, 0, None) * w[None]).max(-1).sum(-1)

    a0 = np.arange(0, 1, 10.0 / L)
    A, S = np.repeat(a0, len(S_COARSE)), np.tile(S_COARSE, len(a0))
    sc = np.concatenate([obj(A[i:i + 1500], S[i:i + 1500]) for i in range(0, len(A), 1500)])
    best = None
    for b in np.argsort(-sc)[:3]:
        a1 = np.clip(A[b] + np.arange(-12, 13) / L, 0, 1)
        s1 = S[b] + np.linspace(-0.04, 0.04, 13)
        AA, SS = np.repeat(a1, len(s1)), np.tile(s1, len(a1))
        v = obj(AA, SS); i = int(np.argmax(v))
        if best is None or v[i] > best[0]:
            best = (float(v[i]), float(AA[i]), float(SS[i]))
    return best


def decode(args):
    cid, t, T, nk, nf, ns = args
    vote = {k: np.where(nk == k, ns, 0).max(1).sum() for k in np.unique(nk)}
    cands = sorted(vote, key=vote.get, reverse=True)[:3]
    res = []
    for k in cands:
        tau, L = G["tau"][k], G["maps"][k][2]
        v, a, s = fit(tau, L, t, nf, np.where(nk == k, ns, 0.0))
        res.append((v, k, a, s))
    v, k, a, s = max(res)
    f = traj(G["tau"][k], np.array([a]), np.array([s]), np.r_[QS * T, T])[0]
    fr, xy, _ = G["maps"][k]
    six = np.c_[np.interp(f[:6], fr, xy[:, 0]), np.interp(f[:6], fr, xy[:, 1])]
    tv = np.array([vote[c] for c in cands])
    return dict(clip_id=cid, track=k, fraction_start=a, fraction_end=f[6], speed_factor=s, fit=v,
                vote_margin=float(tv[0] - (tv[1] if len(tv) > 1 else 0)) / max(len(t), 1),
                top_sim=float(ns.max()), **{f"{c}{i + 1}": six[i, j] for i in range(6) for j, c in enumerate("xy")})


# ---------------------------------------------------------------- kNN
@torch.no_grad()
def knn(q, db):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.float16 if dev == "cuda" else torch.float32
    dbt = torch.from_numpy(db).to(dev, dt)
    S, I = [], []
    for i in range(0, len(q), 4096):
        s = torch.from_numpy(q[i:i + 4096]).to(dev, dt) @ dbt.T
        v, j = s.float().topk(K, dim=1)
        S.append(v.cpu().numpy()); I.append(j.cpu().numpy())
    return np.concatenate(S), np.concatenate(I)


def run(qclips, dbmask, emb, fidx, desc, frame_track, frame_frac, tau, maps, workers):
    db_idx = np.flatnonzero(dbmask)
    qi = np.concatenate([np.arange(emb.lo[c], emb.hi[c]) for c in qclips])
    sim, nn = knn(desc[qi], desc[db_idx])
    nn = db_idx[nn]
    jobs, p = [], 0
    for c in qclips:
        n = emb.hi[c] - emb.lo[c]
        sl = slice(p, p + n); p += n
        jobs.append((c, fidx[emb.lo[c]:emb.hi[c]] / FPS, emb.n_frames[c] / FPS,
                     frame_track[nn[sl]], frame_frac[nn[sl]], sim[sl]))
    with Pool(workers, initializer=winit, initargs=(dict(tau=tau, maps=maps),)) as pool:
        return pd.DataFrame(pool.map(decode, jobs, chunksize=16)).set_index("clip_id")


def main():
    EMB, META, FOLDS, OUT, MODE = sys.argv[1:6]
    workers = int(sys.argv[6]) if len(sys.argv) > 6 else 16
    OUT = Path(OUT); OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    emb, fidx, desc = load_emb(EMB)
    tr = pd.read_csv(Path(META) / "train.csv").set_index("clip_id")
    folds = pd.read_csv(FOLDS).set_index("clip_id")
    maps = load_maps(META)
    tel = pd.read_csv(Path(META) / "train_telemetry.csv", engine="pyarrow",
                      usecols=["clip_id", "t_s", "x_m", "y_m", "speed_mps", "track_fraction"])
    print(f"loaded {len(emb)} clips, {len(desc)} frames, {len(tel)} telemetry rows in {time.time() - t0:.0f}s", flush=True)

    # per-frame labels for train frames
    tel_frac = {c: g.track_fraction.to_numpy() for c, g in tel.groupby("clip_id", sort=False)}
    frame_track = np.full(len(desc), "", dtype=object); frame_frac = np.full(len(desc), np.nan)
    frame_fold = np.full(len(desc), -9)
    for c, r in emb[emb.split == 0].iterrows():
        fr = tel_frac[c]; ix = fidx[r.lo:r.hi]
        frame_frac[r.lo:r.hi] = fr[np.minimum(ix, len(fr) - 1)]
        frame_track[r.lo:r.hi] = tr.track[c]; frame_fold[r.lo:r.hi] = folds.fold[c]
    is_train = frame_fold != -9

    if MODE == "test":
        tau = tau_tables(tel, tr.track, set(tr.index), maps)
        q = list(emb.index[emb.split == 1])
        pred = run(q, is_train, emb, fidx, desc, frame_track, frame_frac, tau, maps, workers)
        pred.to_parquet(OUT / "test.parquet")
        sample = pd.read_csv(Path(META) / "sample_submission.csv")
        sub = sample[["clip_id"]].merge(pred.reset_index(), on="clip_id", how="left")
        miss = sub.track.isna()
        print(f"clips without embeddings (fallback rows): {int(miss.sum())}")
        sub.loc[miss, "track"] = pred.track.mode()[0]
        sub.loc[miss, ["fraction_start", "fraction_end"]] = [0.5, 0.52]
        for i in range(6):
            sub.loc[miss, f"x{i + 1}"] = float(i); sub.loc[miss, f"y{i + 1}"] = 0.0
        print("warnings:", write(sub, sample, str(OUT / "submission.csv")))
        print(pred.track.value_counts().to_string())
        print(f"test done in {(time.time() - t0) / 60:.1f} min")
        return

    # OOF over the 5 folds; the frozen holdout (fold -1) is neither query nor database
    L = {k: m[2] for k, m in maps.items()}
    preds = []
    for f in range(5):
        dbm = is_train & (frame_fold != f) & (frame_fold != -1)
        db_clips = set(folds.index[(folds.fold != f) & (folds.fold != -1)])
        tau = tau_tables(tel, tr.track, db_clips, maps)
        q = [c for c in emb.index[emb.split == 0] if folds.fold[c] == f]
        p = run(q, dbm, emb, fidx, desc, frame_track, frame_frac, tau, maps, workers).assign(fold=f)
        preds.append(p)
        print(f"fold {f}: {len(q)} clips, track acc {(p.track == tr.track[p.index]).mean():.4f}, "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)
    pred = pd.concat(preds)
    pred.to_parquet(OUT / "oof.parquet")

    truth_paths = {}
    for c, g in tel[tel.clip_id.isin(pred.index)].groupby("clip_id"):
        tt, full = g.t_s.to_numpy(), g[["x_m", "y_m"]].to_numpy()
        T = tr.duration_s[c]
        truth_paths[c] = (np.c_[np.interp(QS * T, tt, full[:, 0]), np.interp(QS * T, tt, full[:, 1])], full)
    final, per = score(pred, tr, L, truth_paths)
    per = per.join(folds[["lap_id"]]).join(pred[["fold", "top_sim", "vote_margin"]])
    per.to_parquet(OUT / "oof_scores.parquet")
    laps = per.groupby(["track", "lap_id"]).score.agg(["sum", "count"])
    rng = np.random.default_rng(0); bs = []
    for _ in range(500):
        s = laps.sample(len(laps), replace=True, random_state=int(rng.integers(1 << 31)))
        bs.append(s["sum"].sum() / s["count"].sum())
    print(f"\nOOF score {final:.4f} (lap bootstrap SE {np.std(bs):.4f}), n={len(per)}")
    print(per[["ok", "s_start", "s_span", "s_path", "score"]].mean().to_string())
    print("median e_start m", per.e_start[per.ok].median(), " median e_span m", per.e_span[per.ok].median(),
          " median e_path %", 100 * per.e_path[per.ok].median())
    print("\nper fold:\n", per.groupby("fold").score.mean().to_string())
    print("\nper track:\n", per.groupby("track")[["ok", "score", "e_start"]].agg(
        {"ok": "mean", "score": "mean", "e_start": "median"}).sort_values("score").to_string())
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
