"""Holdout v4r1: are end errors a per-clip time offset? tau = err/v at start and end; corr(tau_s, tau_e).
Also per-lap sharing of tau (if train.csv has a lap/session key)."""
import glob, numpy as np, pandas as pd
D = "/scratch/pa2753/f1/data"; R = "/scratch/pa2753/f1"
tr = pd.read_csv(f"{D}/train.csv").set_index("clip_id"); print(list(tr.columns))
L = {}
for f in glob.glob(f"{D}/tracks/*.csv"):
    m = pd.read_csv(f); xy = m[["x_m", "y_m"]].to_numpy()
    L[m.track.iloc[0]] = np.linalg.norm(np.diff(np.r_[xy, xy[:1]], axis=0), axis=1).sum()
pr = pd.read_csv(f"{R}/preds/end_stack/ho_rows_v4r1.csv").set_index("clip_id")
tel = pd.read_csv(f"{D}/train_telemetry.csv", usecols=["clip_id", "speed_mps"]); tel = tel[tel.clip_id.isin(pr.index)]
g = tel.groupby("clip_id").speed_mps; v0, v1 = g.apply(lambda s: s.iloc[:10].mean()), g.apply(lambda s: s.iloc[-10:].mean())
def err(c, e):
    Lk = L[tr.at[c, "track"]]; d = (pr.at[c, e] - tr.at[c, e]) * Lk; return (d + Lk / 2) % Lk - Lk / 2
d = pd.DataFrame(dict(es=[err(c, "fraction_start") for c in pr.index], ee=[err(c, "fraction_end") for c in pr.index],
                      vs=v0[pr.index].to_numpy(), ve=v1[pr.index].to_numpy()), index=pr.index)
d["ts"], d["te"] = d.es / d.vs, d.ee / d.ve
print("corr(es,ee)", round(d[["es", "ee"]].corr().iloc[0, 1], 3), " corr(ts,te)", round(d[["ts", "te"]].corr().iloc[0, 1], 3))
fast = d[(d.vs > 50) & (d.ve > 50)]
print("both-fast n", len(fast), "corr(ts,te)", round(fast[["ts", "te"]].corr().iloc[0, 1], 3))
# if tau shared: correct end with -ve*ts (oracle ts) -> how much end error drops
print("med|ee|", round(d.ee.abs().median(), 2), " med|ee - ve*ts|", round((d.ee - d.ve * d.ts).abs().median(), 2))
for k in [c for c in tr.columns if any(s in c.lower() for s in ("lap", "session", "video", "source", "driver", "group"))]:
    d[k] = tr.loc[d.index, k]
    gr = d.groupby(k).ts; within = gr.transform(lambda x: x - x.mean()) if gr.size().max() > 1 else None
    if within is not None:
        m = gr.transform("size") > 1
        print(k, "groups>1:", (gr.size() > 1).sum(), " var ts", round(d.ts[m].var(), 4), " within-group var", round(within[m].var(), 4))
