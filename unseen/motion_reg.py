"""Learned yaw-rate and speed from dense-flow grid features, validated leave-circuits-out.

Targets at each pair mid-time t (train telemetry): yaw rate = [heading(t+0.1) - heading(t-0.1)] / 0.2 s (rad/s,
unwrapped), speed = speed_mps(t). Model: sklearn HistGradientBoostingRegressor (one per target) on the 288 flow
features. CV: GroupKFold over circuits (5 groups), so a model never sees the circuit it predicts.
Reports per-pair R^2 / correlation and per-clip errors after integrating over the clip (pairs every 0.2 s):
total heading change (deg) and distance (%). Fits a final model on all clips -> <out>/motion_models.pkl.
Usage: env/bin/python -u -I src/motion_reg.py <flow_dir> <data_dir> <out_dir>
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

FD, DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
sh = [np.load(p) for p in sorted(FD.glob("shard_*.npz"))]
ids = np.concatenate([s["clip_ids"] for s in sh])
lens = np.concatenate([np.diff(s["offsets"]) for s in sh])
t = np.concatenate([s["t"] for s in sh])
F = np.concatenate([s["F"] for s in sh]).astype(np.float32)
clip = np.repeat(np.arange(len(ids)), lens)
tr = pd.read_csv(DATA / "train.csv", usecols=["clip_id", "track"]).set_index("clip_id").track
tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "heading_deg", "speed_mps"])
tel = tel[tel.clip_id.isin(set(ids))]
H = {c: (g.t_s.to_numpy(), np.unwrap(np.deg2rad(g.heading_deg.to_numpy())), g.speed_mps.to_numpy())
     for c, g in tel.groupby("clip_id")}
yaw = np.full(len(t), np.nan, np.float32)
spd = np.full(len(t), np.nan, np.float32)
for i, c in enumerate(ids):
    if c not in H:
        continue
    tt, hh, vv = H[c]
    m = clip == i
    ti = t[m]
    yaw[m] = (np.interp(ti + 0.1, tt, hh) - np.interp(ti - 0.1, tt, hh)) / 0.2
    spd[m] = np.interp(ti, tt, vv)
ok = np.isfinite(yaw)
F, yaw, spd, clip, t = F[ok], yaw[ok], spd[ok], clip[ok], t[ok]
track = tr.reindex(ids[clip]).to_numpy()
print(f"pairs {len(F)}, clips {len(np.unique(clip))}, tracks {len(set(track))}, features {F.shape[1]}", flush=True)

gkf = GroupKFold(n_splits=5)
pred_y, pred_v = np.zeros(len(F)), np.zeros(len(F))
for k, (a, b) in enumerate(gkf.split(F, groups=track)):
    my = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.08, max_leaf_nodes=63, l2_regularization=1.0)
    mv = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.08, max_leaf_nodes=63, l2_regularization=1.0)
    my.fit(F[a], yaw[a]); mv.fit(F[a], spd[a])
    pred_y[b], pred_v[b] = my.predict(F[b]), mv.predict(F[b])
    print(f"  fold {k}: held-out tracks {sorted(set(track[b]))}", flush=True)


def r2(y, p):
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


print(f"[leave-circuits-out] yaw rate: R2 {r2(yaw, pred_y):.3f}, corr {np.corrcoef(yaw, pred_y)[0, 1]:.3f}, "
      f"MAE {np.rad2deg(np.abs(yaw - pred_y).mean()):.2f} deg/s (sd of truth {np.rad2deg(yaw.std()):.1f})")
print(f"[leave-circuits-out] speed: R2 {r2(spd, pred_v):.3f}, MAE {np.abs(spd - pred_v).mean():.2f} m/s, "
      f"rel MAE {np.mean(np.abs(spd - pred_v) / spd):.3f}")
df = pd.DataFrame(dict(c=clip, y=yaw, py=pred_y, v=spd, pv=pred_v, tr=track))
agg = df.groupby("c").agg(tr=("tr", "first"), dh=("y", "sum"), pdh=("py", "sum"), d=("v", "sum"), pd_=("pv", "sum"))
agg[["dh", "pdh"]] *= np.rad2deg(0.2)
agg[["d", "pd_"]] *= 0.2
e_h = (agg.pdh - agg.dh).abs()
e_d = (agg.pd_ / agg.d - 1).abs()
print(f"per clip (sampled 0.2 s): heading change |true| median {agg.dh.abs().median():.1f} deg, error median "
      f"{e_h.median():.1f} deg p90 {e_h.quantile(.9):.1f}; distance error median {e_d.median():.3f} p90 {e_d.quantile(.9):.3f}")
print(agg.assign(eh=e_h, ed=e_d).groupby("tr")[["eh", "ed"]].median().round(3).to_string())
my = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.08, max_leaf_nodes=63, l2_regularization=1.0).fit(F, yaw)
mv = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.08, max_leaf_nodes=63, l2_regularization=1.0).fit(F, spd)
pickle.dump(dict(yaw=my, speed=mv), open(OUT / "motion_models.pkl", "wb"))
print("saved", OUT / "motion_models.pkl")
