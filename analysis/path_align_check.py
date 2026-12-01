"""Holdout: path points straight from the path-point frame alignment (align_seg2q fq{i}_k{K}) vs current rows."""
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "/scratch/pa2753/f1/repo/src")
from metric import score
from speed_from_map import resample
from submission import track_csv
DATA = Path("/scratch/pa2753/f1/data")
QS = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
COLS = [c for k in range(1, 7) for c in (f"x{k}", f"y{k}")]
tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
ho = pd.read_csv(sys.argv[1], index_col="clip_id")
role = sys.argv[3] if len(sys.argv) > 3 else "ho"
al = pd.concat([pd.read_csv(f) for f in glob.glob(sys.argv[2] + "/align_*.csv")])
al = al[al.role == role].drop_duplicates("clip_id").set_index("clip_id").reindex(ho.index)
tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "track_fraction", "x_m", "y_m"])
tel = tel[tel.clip_id.isin(ho.index)]
L, MAPS = {}, {}
for t in ho.track.unique():
    L[t] = resample(DATA, t)[1]
    m = pd.read_csv(track_csv(DATA, t)); f, xy = m.fraction.to_numpy(), m[["x_m", "y_m"]].to_numpy()
    fd = np.linspace(0, 1, 40001)
    MAPS[t] = (fd, np.c_[np.interp(fd, f, xy[:, 0], period=1), np.interp(fd, f, xy[:, 1], period=1)])
def xy_at(t, q):
    fd, xyd = MAPS[t]; q = np.mod(q, 1)
    return np.c_[np.interp(q, fd, xyd[:, 0]), np.interp(q, fd, xyd[:, 1])]
def proj(t, p, fs, fe):
    w = fe - fs; base = np.linspace(fs - 0.3 * w - 0.002, fe + 0.3 * w + 0.002, 4000)
    cx = xy_at(t, base)
    return np.array([base[np.argmin(((cx - q) ** 2).sum(1))] for q in p])
TP, TF = {}, {}
for c, x in tel.groupby("clip_id"):
    T = x.t_s.iloc[-1] + 0.02
    u = np.unwrap(x.track_fraction.to_numpy() * 2 * np.pi) / (2 * np.pi)
    TF[c] = np.interp(QS * T, x.t_s, u)
    TP[c] = (np.c_[np.interp(QS * T, x.t_s, x.x_m), np.interp(QS * T, x.t_s, x.y_m)], x[["x_m", "y_m"]].to_numpy())
ids = [c for c in ho.index if c in TP]
cur = {}
for c in ids:
    r = ho.loc[c]; fs = r.fraction_start; fe = fs + (r.fraction_end - fs) % 1
    cur[c] = proj(r.track, r[COLS].to_numpy(float).reshape(6, 2), fs, fe)
def rows(fn):
    out = []
    for c in ids:
        r = ho.loc[c]; fa = fn(c, r)
        d = dict(clip_id=c, track=r.track, fraction_start=r.fraction_start, fraction_end=r.fraction_end)
        p = xy_at(r.track, fa)
        for j in range(6): d[f"x{j+1}"], d[f"y{j+1}"] = p[j]
        out.append(d)
    return pd.DataFrame(out).set_index("clip_id")
def sp(p):
    s, per = score(p, tr, L, TP)
    return per.groupby("track").s_path.mean().mean()
def aq(c, K):
    a = al.loc[c, [f"fq{i}_k{K}" for i in range(6)]].to_numpy(float)
    return cur[c] + ((a - cur[c] + 0.5) % 1 - 0.5)
print(f"{len(ids)} {role} clips; current s_path {sp(rows(lambda c, r: cur[c])):.4f}")
for K in (1, 3, 5, 10, 20):
    if f"fq0_k{K}" not in al: continue
    ok = np.isfinite(al[f"fq0_k{K}"]).mean()
    e_cur = np.median([np.abs((cur[c] - TF[c] + 0.5) % 1 - 0.5).mean() * L[ho.at[c, "track"]] for c in ids])
    e_al = np.median([np.abs((aq(c, K) - TF[c] + 0.5) % 1 - 0.5).mean() * L[ho.at[c, "track"]] for c in ids if np.isfinite(aq(c, K)).all()])
    res = [f"K={K} (finite {ok:.2f}; along-track |err| med cur {e_cur:.2f} m, align {e_al:.2f} m):"]
    for w in (1.0, 0.75, 0.5, 0.25):
        f = lambda c, r, w=w: (cur[c] + w * ((aq(c, K) - cur[c] + 0.5) % 1 - 0.5)) if np.isfinite(aq(c, K)).all() else cur[c]
        res.append(f"w{w} {sp(rows(f)):.4f}")
    print(" ".join(res), flush=True)
