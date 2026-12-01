"""Where does the test audio distance shift come from?

Compares audio distance (0.995 x integrated predicted speed, final audio model) against the A1 span on seen test
rows (v3 submission) and on holdout (A1 holdout predictions and true spans), with per-clip mel level, spread and
spectral tilt, per track. Run from /scratch/pa2753/f1:
  env/bin/python -I repo/analysis/audio_adapt_diag.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "repo/src")
from speed_from_map import resample  # noqa: E402

D = Path("data")
z = np.load("preds/audio_speed/test_speed.npz")
dist = {c: float(z["speed"][z["offsets"][i]:z["offsets"][i + 1]].astype(np.float64).sum() * 0.02)
        for i, c in enumerate(z["clip_ids"])}
sub = pd.read_csv("bundle/v3_bundle/sub_v3_a1r2_overlap_geo05ref.csv").set_index("clip_id")
ho = pd.read_parquet("bundle/v3_bundle/a1_v3_refine2/holdout.parquet")
op = pd.read_csv("bundle/openset_test.csv").set_index("clip_id")
ex = pd.read_csv("preds/end_stack/overlap_detect.csv").set_index("clip_id")
tr = pd.read_csv(D / "train.csv").set_index("clip_id")
L = {t: resample(D, t)[1] for t in tr.track.unique()}

lev = {}
for k in range(8):
    a = np.load(f"work/audio/audio_{k}.npz")
    m, off = a["mel"], a["offsets"]
    for i, c in enumerate(a["clip_ids"]):
        x = m[off[i]:off[i + 1]].astype(np.float32)
        lev[c] = (x.mean(), x.std(), x[:, :32].mean() - x[:, 96:].mean())


def frame(df, name):
    r = df[df.track.isin(L)].copy()
    r["span"] = [((fe - fs) % 1) * L[t] for fs, fe, t in zip(r.fraction_start, r.fraction_end, r.track)]
    r["aud"] = 0.995 * r.index.map(dist)
    r["lv"], r["sd"], r["tilt"] = zip(*[lev.get(c, (np.nan,) * 3) for c in r.index])
    r = r.dropna(subset=["aud"])
    r["ratio"] = r.aud / r.span
    r["set"] = name
    return r


unseen = op.reindex(sub.index).unseen.fillna(True).astype(bool)
t = frame(sub[~unseen], "test")
print("exact-footage columns:", list(ex.columns)[:6])
h = frame(ho, "holdout")
ht = tr.loc[h.index]
h["span_true"] = [((fe - fs) % 1) * L[k] for fs, fe, k in zip(ht.fraction_start, ht.fraction_end, ht.track)]
h["ratio_true"] = h.aud / h.span_true
a = pd.concat([t, h])
print(a.groupby("set")[["ratio", "lv", "sd", "tilt", "span"]].median().round(4))
print("holdout ratio vs TRUE span: median", round(h.ratio_true.median(), 4),
      "IQR", h.ratio_true.quantile([.25, .75]).round(4).tolist())
for s, g in a.groupby("set"):
    print(s, "ratio IQR", g.ratio.quantile([.25, .75]).round(4).tolist(), "|aud-span| med", round((g.aud - g.span).abs().median(), 1),
          "corr(ratio, lv/sd/tilt/span):", [round(g.ratio.corr(g[c]), 3) for c in ("lv", "sd", "tilt", "span")])
print(a.groupby(["track", "set"]).ratio.median().unstack().round(3).assign(n_test=t.groupby("track").size()))
for c in ("lv", "sd", "tilt"):
    print(c, "test 5/50/95", t[c].quantile([.05, .5, .95]).round(2).tolist(),
          "holdout", h[c].quantile([.05, .5, .95]).round(2).tolist())
sc = [c for c in ex.columns if "score" in c or "ncc" in c]
if sc:
    e = t.join(ex[sc[0]], how="inner")
    e = e[e[sc[0]] >= 0.995]
    print(f"exact-footage test rows: {len(e)}  ratio median {e.ratio.median():.4f} IQR {e.ratio.quantile([.25, .75]).round(4).tolist()} "
          f"|aud-span| med {(e.aud - e.span).abs().median():.1f}")
