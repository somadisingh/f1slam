"""Feasibility probe: can clips of an unseen circuit be stitched into long drives by frame matching among themselves?

Simulation on train: all train clips of 3 hidden circuits (pooled, circuit unknown to the method) play the open-set
test clips. Frame descriptors: A1 MegaLoc PCA-512 at 5 fps from the Track-B bundle (a1_features_unseen_and_sim.npz),
the same features the real unseen pipeline uses.
  1. Frame kNN among the pooled clips (other clips only), cosine >= SIM.
  2. Clip pair edge: each matched frame pair (clip i at t_a, clip j at t_b) says
       p_j - p_i = d_i(t_a) - d_j(t_b)        (p = clip start position in metres along the lap, d(t) = distance driven)
     edge offset = median over the pair's matches; kept if >= MINM matches and MAD <= MAD_MAX metres.
  3. Connected components; least squares for p per component, drop edges with residual > RES_MAX, re-solve (x2).
Reported against telemetry truth: matched-frame position error, component purity (one circuit), relative start
error after removing each component's offset, and lap coverage of each component vs a single clip.
d(t) variants: "oracle" (telemetry distance) and "const" (constant speed = true mean speed x (1 + N(0, 0.10))),
the second mimicking a physics/flow speed estimate.
Usage: python -u -I analysis/stitch_probe.py <data_dir> <bundle_npz> <out_dir> <track1,track2,track3>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from submission import TRACKS, track_csv  # noqa: E402

DATA, NPZ, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
HIDDEN = sys.argv[4].split(",")
K, SIM, MINM, MAD_MAX, RES_MAX, BIN = 10, 0.80, 3, 15.0, 25.0, 10.0
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)

tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
L = {}
for t in HIDDEN:
    xy = pd.read_csv(track_csv(DATA, t))[["x_m", "y_m"]].to_numpy()
    L[t] = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())


def wrap(x, Lc):
    return (x + Lc / 2) % Lc - Lc / 2


# ---- bundle features of the hidden circuits' train clips
z = np.load(NPZ)
off, ftr, ffr = z["offsets"], z["frame_track"], z["frame_frac"]
hid_idx = [TRACKS.index(t) for t in HIDDEN]
cl = np.where((z["split"] == 0) & np.isin(ftr[off[:-1]], hid_idx))[0]
ids = z["clip_ids"][cl]
sel = np.concatenate([np.arange(off[i], off[i + 1]) for i in cl])
fclip = np.repeat(np.arange(len(cl)), np.diff(off)[cl])
X = z["emb"][sel].astype(np.float32)
X /= np.linalg.norm(X, axis=1, keepdims=True)
trk = np.array([TRACKS[t] for t in ftr[off[cl]]])
Lf = np.array([L[t] for t in trk])[fclip]
pos_true = ffr[sel].astype(np.float64) * Lf
fs = tr.fraction_start.reindex(ids).to_numpy()
fe = tr.fraction_end.reindex(ids).to_numpy()
dur = tr.duration_s.reindex(ids).to_numpy()
fps = tr.fps.reindex(ids).to_numpy()
Lc = np.array([L[t] for t in trk])
p0_true = fs * Lc
ft = z["frame_idx"][sel] / fps[fclip]
d_oracle = wrap(pos_true - p0_true[fclip], Lf)
d_oracle = np.where(d_oracle < -50, d_oracle + Lf, d_oracle)
vbar = ((fe - fs) % 1) * Lc / dur * (1 + rng.normal(0, 0.10, len(cl)))
d_const = vbar[fclip] * ft
clip_len = ((fe - fs) % 1) * Lc
print(f"hidden {HIDDEN}: {len(ids)} clips, {len(X)} frames; per circuit {pd.Series(trk).value_counts().to_dict()}; "
      f"lap m {{{', '.join(f'{k}: {v:.0f}' for k, v in L.items())}}}; single-clip length median "
      f"{np.median(clip_len):.0f} m", flush=True)

# ---- frame kNN among pooled clips (exclude own clip), chunked cosine top-K
nb_j, nb_s = np.zeros((len(X), K), np.int64), np.zeros((len(X), K), np.float32)
for a in range(0, len(X), 2048):
    S = X[a:a + 2048] @ X.T
    S[fclip[a:a + 2048, None] == fclip[None, :]] = -1
    j = np.argpartition(-S, K, axis=1)[:, :K]
    nb_j[a:a + 2048] = j
    nb_s[a:a + 2048] = np.take_along_axis(S, j, 1)
    del S
qi = np.repeat(np.arange(len(X)), K)
qj = nb_j.ravel()
ok = nb_s.ravel() >= SIM
qi, qj = qi[ok], qj[ok]
same_c = trk[fclip[qi]] == trk[fclip[qj]]
err = np.abs(wrap(pos_true[qi] - pos_true[qj], Lf[qi]))
print(f"frame matches (sim >= {SIM}): {len(qi)} ({len(qi) / len(X):.1f}/frame); same circuit {same_c.mean():.4f}; "
      f"|dpos| median {np.median(err[same_c]):.1f} m, <10 m {(err[same_c] < 10).mean():.3f}, "
      f"<25 m {(err[same_c] < 25).mean():.3f}", flush=True)


def stitch(d, label):
    ci, cj = fclip[qi], fclip[qj]
    o = d[qi] - d[qj]  # p_j - p_i
    df = pd.DataFrame(dict(i=np.minimum(ci, cj), j=np.maximum(ci, cj), o=np.where(ci < cj, o, -o)))
    agg = df.groupby(["i", "j"]).o.agg(["median", "count", lambda x: np.median(np.abs(x - np.median(x)))])
    agg.columns = ["o", "n", "mad"]
    agg = agg[(agg.n >= MINM) & (agg.mad <= MAD_MAX)].reset_index()
    n = len(ids)
    for it in range(3):
        A = coo_matrix((np.ones(len(agg)), (agg.i, agg.j)), shape=(n, n))
        ncomp, lab = connected_components(A, directed=False)
        p = np.zeros(n)
        for c in range(ncomp):
            mem = np.where(lab == c)[0]
            if len(mem) == 1:
                continue
            idx = pd.Series(np.arange(len(mem)), index=mem)
            e = agg[agg.i.isin(mem)]
            M = np.zeros((len(e) + 1, len(mem)))
            r = np.zeros(len(e) + 1)
            M[np.arange(len(e)), idx[e.i].to_numpy()] = -1
            M[np.arange(len(e)), idx[e.j].to_numpy()] = 1
            r[:len(e)] = e.o
            M[-1, 0] = 1  # anchor
            p[mem] = np.linalg.lstsq(M, r, rcond=None)[0]
        if it < 2:
            agg = agg[np.abs(p[agg.j] - p[agg.i] - agg.o) <= RES_MAX]
    rows = []
    for c in range(ncomp):
        mem = np.where(lab == c)[0]
        tc = pd.Series(trk[mem]).value_counts()
        maj = tc.index[0]
        mm = mem[trk[mem] == maj]
        Lm = L[maj]
        rel = wrap(p[mm] - p0_true[mm], Lm)
        rel = wrap(rel - np.median(rel), Lm)
        cov = np.zeros(int(Lm // BIN) + 1, bool)  # true lap coverage of the component's clips
        for m in mm:
            b0, nb = int(p0_true[m] // BIN), int(clip_len[m] // BIN) + 1
            cov[(b0 + np.arange(nb)) % len(cov)] = True
        rows.append(dict(comp=c, n=len(mem), purity=tc.iloc[0] / len(mem), track=maj,
                         rel_err_med=np.median(np.abs(rel)), rel_err_p90=np.quantile(np.abs(rel), 0.9),
                         cover_m=cov.sum() * BIN, frac_lap=cov.mean()))
    R = pd.DataFrame(rows).sort_values("n", ascending=False)
    R.to_csv(OUT / f"components_{label}.csv", index=False)
    big = R[R.n >= 5]
    w = big.n / big.n.sum()
    print(f"[{label}] edges {len(agg)}, components {ncomp} (singletons {(R.n == 1).sum()}); "
          f">=5 clips: {len(big)} comps holding {big.n.sum()}/{n} clips; purity (clip-weighted) "
          f"{(big.purity * w).sum():.4f}; rel start err clip-weighted median {(big.rel_err_med * w).sum():.1f} m, "
          f"p90 {(big.rel_err_p90 * w).sum():.1f} m; lap coverage clip-weighted {(big.frac_lap * w).sum():.2f} "
          f"({(big.cover_m * w).sum():.0f} m)", flush=True)
    print(R.head(12).round(3).to_string(index=False), flush=True)


stitch(d_oracle, "oracle")
stitch(d_const, "const")
