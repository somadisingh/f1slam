"""Does audio speed help the unseen-circuit geometry pipeline? Simulation triples, Track-B bundle (geo_res.pkl)
plus leave-circuits-out audio speeds (speed_loco.npz from src/audio_speed.py loco; the first two LOCO groups are
exactly the simulation triples, so the audio model never heard these circuits).

Circuit = fragment-pooled argmax LL (as the LB v2 pipeline). Variants per clip:
  base  : geo_res fs, fe, f6
  span  : fe <- fs + K * D_audio / L_c            (D_audio = driven distance from audio speed)
  path  : span + f6 <- fs + K * d_audio(q*T) / L_c (cumulative audio distance at the six path times)
  blend : span with fe-fs = w * geo span + (1 - w) * audio span, w = 0.25
K = 0.995 (median metric-span / driven-distance ratio over train; racing line vs centre line).
Usage: python -I analysis/sim_audio.py <data_dir> <bundle_dir> <speed_loco.npz>
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from metric import clip_scores, path_error  # noqa: E402
from submission import track_csv  # noqa: E402

DATA, B, SPS = Path(sys.argv[1]), Path(sys.argv[2]), [Path(a) for a in sys.argv[3:]]
TRIPLES = [("2025_hungarian", "2025_singapore", "2025_british"), ("2025_japanese", "2025_canadian", "2025_bahrain")]
QS = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
K, W, DT = 0.995, 0.25, 0.02
res = pickle.load(open(B / "geo_res.pkl", "rb"))
tr = pd.read_csv(DATA / "train.csv").set_index("clip_id")
tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m"])
speed = {}
for SP in SPS:
    z = np.load(SP)
    ids, off, spd = z["clip_ids"], z["offsets"], z["speed"].astype(np.float64)
    speed.update({c: spd[off[i]:off[i + 1]] for i, c in enumerate(ids)})
maps, L = {}, {}
for t in sum(TRIPLES, ()):
    m = pd.read_csv(track_csv(DATA, t))
    maps[t] = m
    L[t] = float(np.hypot(np.diff(m.x_m), np.diff(m.y_m)).sum())


def map_xy(t, f):
    m = maps[t]
    f = np.asarray(f) % 1
    return np.c_[np.interp(f, m.fraction, m.x_m), np.interp(f, m.fraction, m.y_m)]


VARS = ("base", "span", "blend", "path")
allD = []
for k, tri in enumerate(TRIPLES):
    g = pd.read_csv(B / f"sim_groups_{k}.csv")
    g = g[g.clip_id.isin(tr.index) & g.clip_id.isin(res) & g.clip_id.isin(speed)]
    g["track"] = tr.track.reindex(g.clip_id).values
    g = g[g.track.isin(tri)]
    if g.empty:
        print(f"== triple {k}: no clips with speeds, skipped")
        continue
    T = tel[tel.clip_id.isin(set(g.clip_id))].groupby("clip_id")
    frag_ll = {f: {c: sum(res[x][c]["ll"] for x in d.clip_id) for c in tri} for f, d in g.groupby("group")}
    rows = []
    for cid, grp, tt in g[["clip_id", "group", "track"]].itertuples(index=False):
        c = max(frag_ll[grp], key=frag_ll[grp].get)
        p = res[cid][c]
        tl = T.get_group(cid)
        dur = tr.at[cid, "duration_s"]
        true6 = np.c_[np.interp(QS * dur, tl.t_s, tl.x_m), np.interp(QS * dur, tl.t_s, tl.y_m)]
        tlen = np.hypot(*np.diff(true6, axis=0).T).sum()
        fs_t, fe_t = tr.at[cid, "fraction_start"], tr.at[cid, "fraction_end"]
        v = speed[cid]
        cum = np.r_[0.0, np.cumsum(v) * DT]
        tg = np.arange(len(cum)) * DT
        d_aud = cum[-1]
        span_geo = (p["fe"] - p["fs"]) % 1
        span_aud = K * d_aud / L[c]
        f6_aud = p["fs"] + K * np.interp(QS * dur, tg, cum) / L[c]
        preds = {"base": (p["fs"], p["fe"], p["f6"]),
                 "span": (p["fs"], p["fs"] + span_aud, p["f6"]),
                 "blend": (p["fs"], p["fs"] + W * span_geo + (1 - W) * span_aud, p["f6"]),
                 "path": (p["fs"], p["fs"] + span_aud, f6_aud)}
        out = dict(clip_id=cid, track=tt, ok=c == tt,
                   d_err=d_aud - (((fe_t - fs_t) % 1) * L[tt]))
        for name, (fs, fe, f6) in preds.items():
            es = abs(((fs - fs_t) + 0.5) % 1 - 0.5) * L[tt]
            esp = abs(((fe - fs) % 1) - ((fe_t - fs_t) % 1)) * L[tt]
            ep = path_error(map_xy(c, f6), true6, tlen)
            s, comp = clip_scores(c == tt, es, esp, ep)
            out.update({f"{name}_score": float(s), f"{name}_esp": esp,
                        f"{name}_sspan": float(comp["s_span"]), f"{name}_spath": float(comp["s_path"])})
        rows.append(out)
    D = pd.DataFrame(rows)
    allD.append(D)
    tw = lambda col: D.groupby("track")[col].mean().mean()  # noqa: E731
    print(f"== triple {k} {[t.replace('2025_', '') for t in tri]}: {len(D)} clips, circuit ok {tw('ok'):.3f}, "
          f"|audio dist - true span| median {D.d_err.abs().median():.1f} m (bias {D.d_err.median():+.1f} m)")
    for name in VARS:
        print(f"  {name:5s} score {tw(f'{name}_score'):.4f}  s_span {tw(f'{name}_sspan'):.3f}  "
              f"s_path {tw(f'{name}_spath'):.3f}  e_span med {D[f'{name}_esp'].median():.1f} m")
D = pd.concat(allD)
tw = lambda col: D.groupby("track")[col].mean().mean()  # noqa: E731
print("== both triples (6 circuits, track-weighted)")
for name in VARS:
    print(f"  {name:5s} score {tw(f'{name}_score'):.4f}  (delta vs base {tw(f'{name}_score') - tw('base_score'):+.4f})")
print("  per track:", D.groupby("track")[[f"{n}_score" for n in VARS]].mean().round(3).to_dict("index"))
