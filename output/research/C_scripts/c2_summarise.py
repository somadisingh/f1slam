"""Summarise feasibility_rows.csv into tables (printed + results/summary.md)."""
import pandas as pd, numpy as np
OUT = "/Users/somaditya/cv-kaggle/f1/output/research/C_scripts/results"
UNSEEN = ["2025_dutch", "2025_saudi_arabian", "2025_miami", "2025_são_paulo"]
df = pd.read_csv(f"{OUT}/feasibility_rows.csv")
df["unseen"] = df.track.isin(UNSEEN)
df["len_bin"] = pd.cut(df.length, [0, 250, 400, 600, 2000], labels=["<250m", "250-400m", "400-600m", ">600m"])
df["turn_bin"] = pd.cut(df.turn, [-1, 20, 60, 150, 1e4], labels=["<20deg", "20-60deg", "60-150deg", ">150deg"])


def agg(g):
    ok = g.ok.astype(bool)
    se = g.start_err[ok]
    return pd.Series(dict(n=len(g), track_acc=ok.mean(), top3=g.top3.astype(bool).mean(),
                          start_med_m=se.median(), start_le20m=(g.start_err <= 20).sum() / len(g),
                          start_le50m=(g.start_err <= 50).sum() / len(g),
                          span_med_m=g.span_err.median(), span_rel_med=(g.span_err / g.length).median()))


lines = []
def show(title, t):
    s = f"\n### {title}\n" + "```\n" + t.round(3).to_string() + "\n```"
    print(s); lines.append(s)

order = ["clean", "mild", "moderate", "severe"]
tel = df[df.src == "telemetry"]
show("Telemetry clips (20 seen tracks, 600 clips): by noise x method",
     tel.groupby(["cfg", "method"]).apply(agg, include_groups=False).reindex(order, level=0))
syn = df[df.src == "map_synth"]
show("Map-synthesised clips: unseen 4 tracks vs seen 20, by noise x method",
     syn.groupby(["cfg", "method", "unseen"]).apply(agg, include_groups=False).reindex(order, level=0))
best = df[df.method == "detrend"]
show("All clips, method=detrend: by noise x turning content",
     best.groupby(["cfg", "turn_bin"], observed=True).apply(agg, include_groups=False).reindex(order, level=0))
show("All clips, method=detrend: by noise x clip length",
     best.groupby(["cfg", "len_bin"], observed=True).apply(agg, include_groups=False).reindex(order, level=0))
# selective accuracy: keep the most confident X% by log-MSE margin
rows = []
for (cfg, m), g in df.groupby(["cfg", "method"]):
    g = g.sort_values("margin", ascending=False)
    for cov in [0.25, 0.5, 0.75, 1.0]:
        h = g.iloc[: max(1, int(cov * len(g)))]
        rows.append(dict(cfg=cfg, method=m, coverage=cov, track_acc=h.ok.mean(),
                         start_le50m=(h.start_err <= 50).mean()))
show("Selective accuracy by top-1/top-2 track margin (all clips)",
     pd.DataFrame(rows).set_index(["cfg", "method", "coverage"]).reindex(order, level=0))
show("Per-track accuracy (detrend, moderate)",
     best[best.cfg == "moderate"].groupby("track").apply(agg, include_groups=False))
open(f"{OUT}/summary.md", "w").write("\n".join(lines))
# path component: Procrustes (similarity) normalised RMS error of the 6 scored points
rows = []
for (cfg, m), g in df.groupby(["cfg", "method"]):
    r = dict(cfg=cfg, method=m, vo_med=g.path_err_vo.median(), snap_med=g.path_err_snap.median(),
             vo_mean=g.path_err_vo.mean(), snap_mean=g.path_err_snap.mean())
    for thr in [0.1, 0.3, 0.5]:
        hyb = np.where(g.margin > thr, g.path_err_snap, g.path_err_vo)
        r[f"hybrid_mean_m>{thr}"] = hyb.mean()
    rows.append(r)
show("Path: normalised Procrustes RMS error of 6 points (VO path vs map-snapped vs margin-gated hybrid)",
     pd.DataFrame(rows).set_index(["cfg", "method"]).reindex(order, level=0))
open(f"{OUT}/summary.md", "w").write("\n".join(lines))
