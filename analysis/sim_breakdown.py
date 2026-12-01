"""Where does the unseen-circuit geometry pipeline lose points? Simulation triples, Track-B bundle (geo_res.pkl).
Per clip, three circuit choices: oracle (true circuit), per-clip argmax LL, fragment-pooled argmax LL (sim_groups).
Score components via src/metric.py; track-weighted means per triple.
Usage: python -I analysis/sim_breakdown.py <data_dir> <bundle_dir>
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from metric import clip_scores, path_error  # noqa: E402
from submission import track_csv  # noqa: E402

DATA, B = Path(sys.argv[1]), Path(sys.argv[2])
TRIPLES = [("2025_hungarian", "2025_singapore", "2025_british"), ("2025_japanese", "2025_canadian", "2025_bahrain")]
QS = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
res = pickle.load(open(B / "geo_res.pkl", "rb"))
tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m"])
maps, L = {}, {}
for t in sum(TRIPLES, ()):
    m = pd.read_csv(track_csv(DATA, t))
    maps[t] = m
    L[t] = float(np.hypot(np.diff(m.x_m), np.diff(m.y_m)).sum())


def map_xy(t, f):
    m = maps[t]
    f = np.asarray(f) % 1
    return np.c_[np.interp(f, m.fraction, m.x_m), np.interp(f, m.fraction, m.y_m)]


for k, tri in enumerate(TRIPLES):
    g = pd.read_csv(B / f"sim_groups_{k}.csv")
    g = g[g.clip_id.isin(tr.index) & g.clip_id.isin(res)]
    g["track"] = tr.track.reindex(g.clip_id).values
    g = g[g.track.isin(tri)]
    T = tel[tel.clip_id.isin(set(g.clip_id))].groupby("clip_id")
    frag_ll = {f: {c: sum(res[x][c]["ll"] for x in d.clip_id) for c in tri} for f, d in g.groupby("group")}
    rows = []
    for cid, grp, tt in g[["clip_id", "group", "track"]].itertuples(index=False):
        r = res[cid]
        tl = T.get_group(cid)
        dur = tr.at[cid, "duration_s"]
        true6 = np.c_[np.interp(QS * dur, tl.t_s, tl.x_m), np.interp(QS * dur, tl.t_s, tl.y_m)]
        tlen = np.hypot(*np.diff(true6, axis=0).T).sum()
        fs_t, fe_t = tr.at[cid, "fraction_start"], tr.at[cid, "fraction_end"]
        out = dict(clip_id=cid, track=tt, group=grp)
        for mode, c in (("oracle", tt), ("clip", max(r, key=lambda c: r[c]["ll"])),
                        ("frag", max(frag_ll[grp], key=frag_ll[grp].get))):
            p = r[c]
            Lc = L[tt]
            es = abs(((p["fs"] - fs_t) + 0.5) % 1 - 0.5) * Lc
            esp = abs(((p["fe"] - p["fs"]) % 1) - ((fe_t - fs_t) % 1)) * Lc
            ep = path_error(map_xy(c, p["f6"]), true6, tlen)
            s, comp = clip_scores(c == tt, es, esp, ep)
            out.update({f"{mode}_ok": c == tt, f"{mode}_score": float(s), f"{mode}_es": es, f"{mode}_esp": esp,
                        f"{mode}_sstart": float(comp["s_start"]), f"{mode}_sspan": float(comp["s_span"]),
                        f"{mode}_spath": float(comp["s_path"])})
        rows.append(out)
    D = pd.DataFrame(rows)
    tw = lambda col: D.groupby("track")[col].mean().mean()  # noqa: E731
    print(f"== triple {k} {[t.replace('2025_', '') for t in tri]}: {len(D)} clips, {D.group.nunique()} fragments")
    for mode in ("oracle", "clip", "frag"):
        print(f"  {mode:6s} score {tw(f'{mode}_score'):.4f}  circuit ok {tw(f'{mode}_ok'):.3f}  "
              f"s_start {tw(f'{mode}_sstart'):.3f} s_span {tw(f'{mode}_sspan'):.3f} s_path {tw(f'{mode}_spath'):.3f}  "
              f"e_start med {D[f'{mode}_es'].median():.0f} m (<25 m {(D[f'{mode}_es'] < 25).mean():.2f}, "
              f">100 m {(D[f'{mode}_es'] > 100).mean():.2f})  e_span med {D[f'{mode}_esp'].median():.0f} m")
    print("  per track (frag):", D.groupby("track").agg(ok=("frag_ok", "mean"), score=("frag_score", "mean"),
                                                         oracle=("oracle_score", "mean")).round(3).to_dict("index"))
