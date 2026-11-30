"""Diagnostic: telemetry heading vs map tangent heading at the same track_fraction (model mismatch floor)."""
import numpy as np, pandas as pd, sys
sys.path.insert(0, "/Users/somaditya/cv-kaggle/f1/output/research/C_scripts")
from c1_feasibility import load_maps, SUB
maps = load_maps(); d = pd.read_pickle(SUB); sel, tel = d["sel"], d["tel"]
rms, lag = [], []
for cid, t in list(tel.groupby("clip_id"))[:600]:
    tr = sel[sel.clip_id == cid].track.iloc[0]; m = maps[tr]
    s = t.track_fraction.to_numpy() * m["L"]
    dx, dy = m["cs"](s % m["L"], 1).T
    th = np.unwrap(np.arctan2(dy, dx)); h = np.deg2rad(t.heading_deg.to_numpy())
    r = (h - h.mean()) - (th - th.mean())
    rms.append(np.rad2deg(np.sqrt((r ** 2).mean())))
rms = np.array(rms)
print("telemetry-vs-map heading residual RMS (deg): median %.2f p75 %.2f p90 %.2f max %.1f" % tuple(np.percentile(rms, [50, 75, 90, 100])))
