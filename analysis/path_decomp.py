"""Where does the seen s_path loss come from? Holdout clips, path points re-placed under combinations of
true / predicted ends and true / audio / median-profile / constant-speed interior shape."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "/scratch/pa2753/f1/repo/src")
from metric import score
from speed_from_map import resample
from submission import track_csv
DATA = Path("/scratch/pa2753/f1/data")
QS = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75]); BIN = 2.0
COLS = [c for k in range(1, 7) for c in (f"x{k}", f"y{k}")]
tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
fo = pd.read_csv("/scratch/pa2753/f1/repo/splits/folds.csv").set_index("clip_id")
ho = pd.read_csv(sys.argv[1], index_col="clip_id")
z = np.load(sys.argv[2]); off = z["offsets"]
SP = {c: z["speed"][off[i]:off[i + 1]].astype(float) for i, c in enumerate(z["clip_ids"]) if z["split"][i] == 0}
tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "track_fraction", "speed_mps", "x_m", "y_m"])
tel["track"] = tel.clip_id.map(tr.track)
hos = set(fo.index[fo.fold == -1])
L, MAPS, PROF = {}, {}, {}
for t in ho.track.unique():
    L[t] = resample(DATA, t)[1]
    m = pd.read_csv(track_csv(DATA, t)); f, xy = m.fraction.to_numpy(), m[["x_m", "y_m"]].to_numpy()
    fd = np.linspace(0, 1, 40001)
    MAPS[t] = (fd, np.c_[np.interp(fd, f, xy[:, 0], period=1), np.interp(fd, f, xy[:, 1], period=1)])
    g = tel[(tel.track == t) & ~tel.clip_id.isin(hos)]
    nb = int(np.ceil(L[t] / BIN))
    b = np.minimum((g.track_fraction.to_numpy() % 1 * nb).astype(int), nb - 1)
    v = pd.Series(g.speed_mps.to_numpy()).groupby(b).median().reindex(range(nb)).interpolate(limit_direction="both").to_numpy()
    v = np.maximum(v, 5.0)
    PROF[t] = (nb, np.r_[0.0, np.cumsum(BIN / v)])
def xy_at(t, q):
    fd, xyd = MAPS[t]; q = np.mod(q, 1)
    return np.c_[np.interp(q, fd, xyd[:, 0]), np.interp(q, fd, xyd[:, 1])]
def proj(t, p, fs, fe):
    w = fe - fs; base = np.linspace(fs - 0.3 * w - 0.002, fe + 0.3 * w + 0.002, 4000)
    cx = xy_at(t, base)
    return np.array([base[np.argmin(((cx - q) ** 2).sum(1))] for q in p])
def aprof(v):
    tt = np.arange(len(v) + 1) * 0.02; D = np.r_[0.0, np.cumsum(v) * 0.02]
    return np.interp(QS * tt[-1], tt, D) / max(D[-1], 1e-6)
def mprof(t, fs, fe):
    """median-speed car from fs to fe, time-rescaled: fraction of the span covered at QS of the time"""
    nb, tc = PROF[t]; tc2 = np.r_[tc, tc[-1] + tc[1:]]; k = np.arange(len(tc2))
    s0, s1 = np.mod(fs, 1) * nb, np.mod(fs, 1) * nb + (fe - fs) * nb
    t0, t1 = np.interp(s0, k, tc2), np.interp(s1, k, tc2)
    s = np.interp(t0 + QS * (t1 - t0), tc2, k)
    return (s - s0) / max(s1 - s0, 1e-9)
ids = [c for c in ho.index if c in SP]
g = tel[tel.clip_id.isin(ids)]
TF, TP = {}, {}
for c, x in g.groupby("clip_id"):
    T = x.t_s.iloc[-1] + 0.02
    u = np.unwrap(x.track_fraction.to_numpy() * 2 * np.pi) / (2 * np.pi)
    TF[c] = (u[0], np.interp(T - 0.02, x.t_s, u), np.interp(QS * T, x.t_s, u))
    TP[c] = (np.c_[np.interp(QS * T, x.t_s, x.x_m), np.interp(QS * T, x.t_s, x.y_m)], x[["x_m", "y_m"]].to_numpy())
ids = [c for c in ids if c in TF]
rows = {k: [] for k in ["A_current", "B_trueEnds_audio", "C_trueEnds_median", "D_trueEnds_const", "E_predEnds_trueShape", "F_truth", "G_predEnds_audio", "H_predEnds_median"]}
for c in ids:
    r = ho.loc[c]; t = r.track
    fs_p = r.fraction_start; fe_p = fs_p + (r.fraction_end - fs_p) % 1
    fs_t, fe_t, tf = TF[c]
    # align true unwrapped fractions to the predicted lap copy
    k = np.round(fs_p - fs_t); fs_t, fe_t, tf = fs_t + k, fe_t + k, tf + k
    a = aprof(SP[c]); sh_t = (tf - fs_t) / max(fe_t - fs_t, 1e-9)
    cur = proj(t, r[COLS].to_numpy(float).reshape(6, 2), fs_p, fe_p)
    F = {"A_current": cur, "B_trueEnds_audio": fs_t + (fe_t - fs_t) * a, "C_trueEnds_median": fs_t + (fe_t - fs_t) * mprof(t, fs_t, fe_t),
         "D_trueEnds_const": fs_t + (fe_t - fs_t) * QS, "E_predEnds_trueShape": fs_p + (fe_p - fs_p) * sh_t, "F_truth": tf,
         "G_predEnds_audio": fs_p + (fe_p - fs_p) * a, "H_predEnds_median": fs_p + (fe_p - fs_p) * mprof(t, fs_p, fe_p)}
    for n, fa in F.items():
        d = dict(clip_id=c, track=t, fraction_start=r.fraction_start, fraction_end=r.fraction_end)
        p = xy_at(t, fa)
        for j in range(6): d[f"x{j+1}"], d[f"y{j+1}"] = p[j]
        rows[n].append(d)
print(f"{len(ids)} holdout clips")
for n, rr in rows.items():
    p = pd.DataFrame(rr).set_index("clip_id")
    s, per = score(p, tr, L, TP)
    pt = per.groupby("track")[["s_path"]].mean()
    print(f"{n:24s} s_path track-wtd {pt.s_path.mean():.4f}  clip-mean {per.s_path.mean():.4f}")
