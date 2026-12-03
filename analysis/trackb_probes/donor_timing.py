"""Probe: timing from other laps' telemetry (no audio).
For each OOF/holdout clip with TRUE fs (and fe): donors = same track, other fold, not holdout, other lap, one clip per lap,
covering the window. Donor time-of-fraction t_d(f).
 (a) interior: fractions at q*T from donor relative time profile between true fs and fe -> along-track |err| per point.
 (b) span: fe from fs and T via donor median pace (t_d(fe) - t_d(fs) = T, also pace-scaled variants) -> |err| m.
usage: donor_timing.py NPROC"""
import sys
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, "/scratch/pa2753/f1/repo_b/src")
from speed_from_map import resample
R = "/scratch/pa2753/f1"
D = f"{R}/data"
QS = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
tr = pd.read_csv(f"{D}/train.csv").set_index("clip_id")
fo = pd.read_csv(f"{R}/repo_b/splits/folds.csv").set_index("clip_id")
tr["fold"] = fo.fold.reindex(tr.index); tr["lap"] = tr.track + ":" + fo.lap_id.reindex(tr.index).astype(str)
TEL = {}


def work(t):
    L = resample(__import__("pathlib").Path(D), t)[1]
    C = {}
    for c, x in TEL[t].groupby("clip_id"):
        u = np.unwrap(x.track_fraction.to_numpy() * 2 * np.pi) / (2 * np.pi)
        tt = x.t_s.to_numpy()
        k = np.r_[True, np.diff(u) > 0]
        C[c] = (u[k], tt[k])
    meta = tr.loc[list(C)]
    lo = pd.Series({c: v[0][0] for c, v in C.items()}); hi = pd.Series({c: v[0][-1] for c, v in C.items()})
    out = []
    for c, (u, tt) in C.items():
        T = tt[-1]; fs, fe = u[0], u[-1]; f6 = np.interp(QS * T, tt, u)
        qf, ql = meta.at[c, "fold"], meta.at[c, "lap"]
        # shift donors by whole laps so fs falls in [lo, hi): fractions are unwrapped per clip, compare mod 1
        ok = (meta.fold != qf) & (meta.fold != -1) & (meta.lap != ql)
        cand = meta[ok].index
        rel6, dts, durs = [], [], []
        for d in cand:
            du, dt = C[d]
            sh = np.floor(fs - du[0])  # align laps
            a, b = fs - sh, fe - sh
            if a < du[0] or b > du[-1]:
                sh += 1; a, b = fs - sh, fe - sh
                if a < du[0] or b > du[-1]:
                    continue
            ta, tb = np.interp([a, b], du, dt)
            if tb - ta <= 0:
                continue
            fg = np.linspace(a, b, 400); tg = np.interp(fg, du, dt)
            rel6.append(np.interp(QS, (tg - ta) / (tb - ta), fg) + sh)
            dts.append(tb - ta)
            # (b) fe from fs and T on this donor (needs coverage up to ta + T)
            if ta + T <= dt[-1]:
                durs.append(np.interp(ta + T, dt, du) + sh)
        if len(rel6) < 3:
            continue
        # keep one per lap
        rel6 = np.array(rel6); durs = np.array(durs) if len(durs) else np.array([np.nan])
        p6 = np.median(rel6, 0)
        lin6 = fs + QS * (fe - fs)
        out.append(dict(clip_id=c, track=t, fold=qf, n=len(rel6), T=T, span_m=(fe - fs) * L,
                        **{f"e_don{i}": (p6[i] - f6[i]) * L for i in range(6)},
                        **{f"e_lin{i}": (lin6[i] - f6[i]) * L for i in range(6)},
                        pace=T / np.median(dts), fe_don=(np.nanmedian(durs) - fe) * L, n_fe=int(np.isfinite(durs).sum())))
    print(t, len(out), flush=True)
    return pd.DataFrame(out)


if __name__ == "__main__":
    te = pd.read_csv(f"{D}/train_telemetry.csv", usecols=["clip_id", "t_s", "track_fraction"])
    te["track"] = tr.track.reindex(te.clip_id).to_numpy()
    TEL.update({t: g for t, g in te.groupby("track")}); del te
    with Pool(int(sys.argv[1])) as p:
        d = pd.concat(p.map(work, sorted(TEL)))
    d.to_csv(f"{R}/work/addons2/donor_timing.csv", index=False)
    E = lambda p: np.abs(d[[f"e_{p}{i}" for i in range(6)]].to_numpy())
    print("clips", len(d), "donors med", d.n.median())
    print("interior |err| m (true ends): donor med %.2f mean %.2f | linear med %.2f mean %.2f" % (np.median(E("don")), E("don").mean(), np.median(E("lin")), E("lin").mean()))
    for g, x in d.groupby(d.fold == -1):
        print(" holdout" if g else " oof", "donor med %.2f lin med %.2f" % (np.median(np.abs(x[[f"e_don{i}" for i in range(6)]].to_numpy())), np.median(np.abs(x[[f"e_lin{i}" for i in range(6)]].to_numpy()))))
    print("fe from fs+T via donor pace: |err| med %.2f m p90 %.2f (n_fe>=3: %d)" % (d.fe_don.abs().median(), d.fe_don.abs().quantile(.9), (d.n_fe >= 3).sum()))
    print("pace T/median donor dt: quantiles", d.pace.quantile([.05, .25, .5, .75, .95]).round(3).tolist())
