"""Oracle shape check on holdout clips (true ends): where do the 6 interior points lose vs the true fractions?
A speed integral shape (telemetry speed), B xy-displacement integral shape, C true fractions, D xy truth itself."""
import sys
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
fo = pd.read_csv("/scratch/pa2753/f1/repo/splits/folds.csv").set_index("clip_id")
ho = fo.index[fo.fold == -1]
tel = pd.read_csv(DATA / "train_telemetry.csv")
tel = tel[tel.clip_id.isin(ho)]
MAPS, L = {}, {}
def xy_at(t, q):
    if t not in MAPS:
        m = pd.read_csv(track_csv(DATA, t)); f, xy = m.fraction.to_numpy(), m[["x_m", "y_m"]].to_numpy()
        fd = np.linspace(0, 1, 40001)
        MAPS[t] = (fd, np.c_[np.interp(fd, f, xy[:, 0], period=1), np.interp(fd, f, xy[:, 1], period=1)])
        L[t] = resample(DATA, t)[1]
    fd, xyd = MAPS[t]; q = np.mod(q, 1)
    return np.c_[np.interp(q, fd, xyd[:, 0]), np.interp(q, fd, xyd[:, 1])]
rows = {k: [] for k in ["A_speed", "B_disp", "C_truefrac", "D_truexy", "E_speedInt_heading", "F_dispInt_heading"]}
TP, stats = {}, []
for c, x in tel.groupby("clip_id"):
    t = tr.at[c, "track"]
    tt = x.t_s.to_numpy(); T = tt[-1] + 0.02
    u = np.unwrap(x.track_fraction.to_numpy() * 2 * np.pi) / (2 * np.pi)
    xy = x[["x_m", "y_m"]].to_numpy()
    tq = QS * T
    txy = np.c_[np.interp(tq, tt, xy[:, 0]), np.interp(tq, tt, xy[:, 1])]
    TP[c] = (txy, xy)
    fs, fe = u[0], u[-1]
    tf = np.interp(tq, tt, u)
    Ds = np.r_[0, np.cumsum(x.speed_mps.to_numpy()[:-1] * np.diff(tt))]
    Dd = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    sA = np.interp(tq, tt, Ds) / Ds[-1]; sB = np.interp(tq, tt, Dd) / Dd[-1]
    xy_at(t, 0.0)
    # heading-integrated: car path = integral of v * map tangent at the true fraction
    hd = np.deg2rad(x.heading_deg.to_numpy())
    F = {"A_speed": xy_at(t, fs + (fe - fs) * sA), "B_disp": xy_at(t, fs + (fe - fs) * sB), "C_truefrac": xy_at(t, tf), "D_truexy": txy}
    fm = xy_at(t, u); tan = np.gradient(fm, axis=0); tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-9)
    for name, D in (("E_speedInt_heading", Ds), ("F_dispInt_heading", Dd)):
        dD = np.diff(D, prepend=0.0)
        P = np.cumsum(tan * dD[:, None], axis=0)
        F[name] = np.c_[np.interp(tq, tt, P[:, 0]), np.interp(tq, tt, P[:, 1])]
    stats.append(dict(clip_id=c, track=t, ratio=Ds[-1] / Dd[-1], mapspan=(fe - fs) * L[t] / Dd[-1],
                      e_A=np.abs((fs + (fe - fs) * sA - tf) * L[t]).mean(), e_B=np.abs((fs + (fe - fs) * sB - tf) * L[t]).mean()))
    for n, p in F.items():
        d = dict(clip_id=c, track=t, fraction_start=tr.at[c, "fraction_start"], fraction_end=tr.at[c, "fraction_end"])
        for j in range(6): d[f"x{j+1}"], d[f"y{j+1}"] = p[j]
        rows[n].append(d)
st = pd.DataFrame(stats)
print(len(st), "holdout clips")
print("speed-int / xy-disp ratio: median %.4f IQR %.4f-%.4f" % (st.ratio.median(), st.ratio.quantile(.25), st.ratio.quantile(.75)))
print("map span / xy-disp: median %.4f IQR %.4f-%.4f" % (st.mapspan.median(), st.mapspan.quantile(.25), st.mapspan.quantile(.75)))
print("along-track |err| per point (m): speed shape median %.2f, disp shape %.2f" % (st.e_A.median(), st.e_B.median()))
for n, rr in rows.items():
    p = pd.DataFrame(rr).set_index("clip_id")
    s, per = score(p, tr, L, TP)
    print(f"{n:22s} s_path track-wtd {per.groupby('track').s_path.mean().mean():.4f}")
