"""Holdout v4r1: start/end error vs speed at that end. Error ~ v => time-like (sync); flat => spatial."""
import glob, numpy as np, pandas as pd
D = "/scratch/pa2753/f1/data"; R = "/scratch/pa2753/f1"
tr = pd.read_csv(f"{D}/train.csv").set_index("clip_id")
L = {}
for f in glob.glob(f"{D}/tracks/*.csv"):
    m = pd.read_csv(f); xy = m[["x_m", "y_m"]].to_numpy()
    L[m.track.iloc[0]] = np.linalg.norm(np.diff(np.r_[xy, xy[:1]], axis=0), axis=1).sum()
for fn in ("ho_rows_v4r1.csv",):
    pr = pd.read_csv(f"{R}/preds/end_stack/{fn}").set_index("clip_id")
    tel = pd.read_csv(f"{D}/train_telemetry.csv", usecols=["clip_id", "speed_mps"]); tel = tel[tel.clip_id.isin(pr.index)]
    g = tel.groupby("clip_id").speed_mps
    v0, v1 = g.first(), g.last()
    rows = []
    for c in pr.index:
        Lk = L[tr.at[c, "track"]]
        for e, v in (("fraction_start", v0[c]), ("fraction_end", v1[c])):
            d = (pr.at[c, e] - tr.at[c, e]) * Lk; d = (d + Lk / 2) % Lk - Lk / 2
            rows.append(dict(v=v, err=d))
    d = pd.DataFrame(rows); d["vb"] = pd.cut(d.v, [0, 30, 45, 60, 70, 80, 100])
    t = d.groupby("vb", observed=True).agg(n=("err", "size"), med_abs=("err", lambda x: x.abs().median()), bias=("err", "median"))
    t["med_abs_over_v_ms"] = d.groupby("vb", observed=True).apply(lambda x: (x.err.abs() / x.v).median() * 1000)
    print(fn); print(t.round(2).to_string())
