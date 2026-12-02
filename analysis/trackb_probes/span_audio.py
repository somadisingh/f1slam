"""Holdout: span error of integrated audio distance, speed-target vs xy-target (true span = (fe-fs)*L).
Per-track scale from OOF speed_folds where available (speed target) else from holdout median (labelled)."""
import glob, numpy as np, pandas as pd
D = "/scratch/pa2753/f1/data"; R = "/scratch/pa2753/f1"
tr = pd.read_csv(f"{D}/train.csv").set_index("clip_id")
fo = pd.read_csv(f"{R}/repo/splits/folds.csv").set_index("clip_id"); ho = fo.index[fo.fold == -1]
L = {}
for f in glob.glob(f"{D}/tracks/*.csv"):
    m = pd.read_csv(f); xy = m[["x_m", "y_m"]].to_numpy()
    L[m.track.iloc[0]] = np.linalg.norm(np.diff(np.r_[xy, xy[:1]], axis=0), axis=1).sum()
span = pd.Series({c: ((tr.at[c, "fraction_end"] - tr.at[c, "fraction_start"]) % 1) * L[tr.at[c, "track"]] for c in ho})
trk = tr.loc[ho, "track"]
tw = lambda e: pd.Series(np.clip(1 - e / 60, 0, 1), index=e.index).groupby(trk).mean().mean()
for n in ("audio_speed", "audio_sp1", "audio_xy", "audio_adapt"):
    try: z = np.load(f"{R}/preds/{n}/test_speed.npz", allow_pickle=True)
    except Exception as ex: print(n, ex); continue
    o = z["offsets"]; ids = z["clip_ids"]; hs = set(ho)
    dist = pd.Series({c: z["speed"][o[i]:o[i + 1]].astype(float).sum() * tr.at[c, "duration_s"] / (o[i + 1] - o[i])
                      for i, c in enumerate(ids) if c in hs})
    if len(dist) < 100: print(n, "few holdout", len(dist)); continue
    s = span[dist.index]; e = (dist - s).abs()
    # 2-fold cross scale by track (split holdout by clip hash) to avoid self-fit
    h = np.array([hash(c) % 2 for c in dist.index]); es = e.copy()
    for k in (0, 1):
        sc = (s[h != k] / dist[h != k]).groupby(trk[dist.index][h != k]).median()
        es[h == k] = (dist[h == k] * trk[dist.index][h == k].map(sc) - s[h == k]).abs()
    print(f"{n:12s} n {len(e)} raw med {e.median():.2f} s_span {tw(e):.4f} | xscaled med {es.median():.2f} s_span {tw(es):.4f} ratio med {(dist/s).median():.4f}")
