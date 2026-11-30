"""EDA pass 2: clip overlap structure (shared source recordings) and telemetry checks.

Run: .venv/bin/python -I analysis/eda2.py data/meta
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

META = Path(sys.argv[1])
tr = pd.read_csv(META / "train.csv")

# ---- 1. exact-shared boundaries: clips cut from the same recording?
for col in ["fraction_start", "fraction_end"]:
    vc = tr.groupby(["track", col]).size()
    print(f"{col}: unique {len(vc)} / {len(tr)}; groups with >=2 clips: {(vc >= 2).sum()}, max group {vc.max()}")
# sub-windows: clip B inside clip A on same track
n_nested = n_overlap = 0
pairs = []
for t, g in tr.groupby("track"):
    a = g[["fraction_start", "fraction_end"]].to_numpy()
    ids = g.clip_id.to_numpy()
    s, e = a[:, 0], a[:, 1]
    ov = (s[:, None] < e[None, :]) & (s[None, :] < e[:, None])
    np.fill_diagonal(ov, False)
    n_overlap += ov.sum() // 2
    same_end = np.isclose(e[:, None], e[None, :], atol=0, rtol=0)
    same_start = np.isclose(s[:, None], s[None, :], atol=0, rtol=0)
    np.fill_diagonal(same_end, False); np.fill_diagonal(same_start, False)
    n_nested += (same_end | same_start).sum() // 2
print("overlapping clip pairs (same track):", n_overlap, " pairs sharing an exact boundary:", n_nested)

# ---- 2. telemetry
tel = pd.read_csv(META / "train_telemetry.csv")
print("\ntelemetry", tel.shape, tel.columns.tolist())
print(tel.describe().T)
cnt = tel.groupby("clip_id").size()
chk = tr.set_index("clip_id").n_samples.reindex(cnt.index)
print("rows per clip == n_samples:", (cnt == chk).mean())
first = tel.groupby("clip_id").first()
print("first-frame x,y,heading all zero:", np.abs(first[["x_m", "y_m", "heading_deg", "t_s"]]).max().to_dict())
first_last = tel.groupby("clip_id").track_fraction.agg(["first", "last"])
j = tr.set_index("clip_id").join(first_last)
print("train.csv fraction_start == telemetry first:", np.abs(j.fraction_start - j["first"]).max(),
      " end:", np.abs(j.fraction_end - j["last"]).max())

# exact shared telemetry samples between clips (same recording -> same values)
key = tel.round({"track_fraction": 9, "speed_mps": 6})
dup = key.merge(tr[["clip_id", "track"]], on="clip_id")
grp = dup.groupby(["track", "track_fraction", "speed_mps"]).clip_id.nunique()
print("telemetry (track,fraction,speed) tuples shared by >=2 clips:", (grp >= 2).sum(), "of", len(grp))

# path integration consistency: does speed*dt along heading reproduce x,y?
def integ(g):
    t = g.t_s.to_numpy(); v = g.speed_mps.to_numpy(); h = np.radians(g.heading_deg.to_numpy())
    dt = np.diff(t)
    vm = 0.5 * (v[1:] + v[:-1]); hm = 0.5 * (h[1:] + h[:-1])
    x = np.concatenate([[0], np.cumsum(vm * np.cos(hm) * dt)])
    y = np.concatenate([[0], np.cumsum(vm * np.sin(hm) * dt)])
    d = np.hypot(np.diff(g.x_m), np.diff(g.y_m))
    hd = np.degrees(np.arctan2(np.diff(g.y_m), np.diff(g.x_m)))
    return pd.Series(dict(
        integ_err_end=np.hypot(x[-1] - g.x_m.iloc[-1], y[-1] - g.y_m.iloc[-1]),
        path_len=d.sum(),
        speed_len=(vm * dt).sum(),
        heading_vs_motion_deg=np.nanmedian(np.abs(((hd - g.heading_deg.to_numpy()[1:]) + 180) % 360 - 180)),
        total_turn_deg=g.heading_deg.iloc[-1],
        dt_unique=len(np.unique(np.round(dt, 4))),
    ))

rng = np.random.default_rng(0)
sample_ids = rng.choice(tr.clip_id.to_numpy(), 400, replace=False)
st = tel[tel.clip_id.isin(sample_ids)].groupby("clip_id").apply(integ, include_groups=False)
print("\nintegration check on 400 clips:\n", st.describe().T)

# arc length along map vs telemetry path length
maps = {}
for f in (META / "tracks").glob("*.csv"):
    m = pd.read_csv(f); xy = m[["x_m", "y_m"]].to_numpy()
    maps[m.track.iloc[0]] = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
jj = tr.set_index("clip_id").loc[st.index]
st["map_span_m"] = (jj.fraction_end - jj.fraction_start) * jj.track.map(maps)
st["ratio_path_over_mapspan"] = st.path_len / st.map_span_m
print(st.ratio_path_over_mapspan.describe())

# is track_fraction linear in cumulative distance inside a clip?
def lin(g):
    d = np.concatenate([[0], np.cumsum(np.hypot(np.diff(g.x_m), np.diff(g.y_m)))])
    f = g.track_fraction.to_numpy()
    if d[-1] < 1: return np.nan
    A = np.vstack([d, np.ones_like(d)]).T
    coef, res, *_ = np.linalg.lstsq(A, f, rcond=None)
    return np.abs(A @ coef - f).max() / max(f[-1] - f[0], 1e-9)
r = tel[tel.clip_id.isin(sample_ids[:100])].groupby("clip_id").apply(lin, include_groups=False)
print("max relative nonlinearity fraction-vs-distance:", r.describe().to_dict())
