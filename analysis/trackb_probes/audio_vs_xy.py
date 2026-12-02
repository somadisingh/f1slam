"""Holdout: does the audio speed (trained on speed_mps) follow the xy progression or the speed_mps integral
where those two disagree? Normalised distance profiles at the 6 path times, minus a straight line."""
import numpy as np, pandas as pd
D = "/scratch/pa2753/f1/data"
tr = pd.read_csv(f"{D}/train.csv").set_index("clip_id")
fo = pd.read_csv("/scratch/pa2753/f1/repo/splits/folds.csv").set_index("clip_id")
ho = set(fo.index[fo.fold == -1])
tel = pd.read_csv(f"{D}/train_telemetry.csv"); tel = tel[tel.clip_id.isin(ho)]
z = np.load("/scratch/pa2753/f1/preds/audio_speed/test_speed.npz", allow_pickle=True)
ids = list(z["clip_ids"]); off = z["offsets"]; sp = z["speed"].astype(np.float32)
ix = {c: i for i, c in enumerate(ids)}
QS = np.array([.25, .35, .45, .55, .65, .75])
R = []
for c, x in tel.groupby("clip_id"):
    if c not in ix: continue
    i = ix[c]; a = sp[off[i]:off[i + 1]]
    t = x.t_s.to_numpy(); xy = x[["x_m", "y_m"]].to_numpy(); v = x.speed_mps.to_numpy(); T = tr.at[c, "duration_s"]
    Dx = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    Dv = np.r_[0, np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(t))]
    ta = np.arange(len(a)) * 0.02
    Da = np.r_[0, np.cumsum(a[:-1] * 0.02)]
    qx = np.interp(QS * T, t, Dx) / np.interp(T, t, Dx)
    qv = np.interp(QS * T, t, Dv) / np.interp(T, t, Dv)
    qa = np.interp(QS * T, ta, Da) / np.interp(T, ta, Da)
    L = Dx[-1]
    R.append(np.c_[(qv - qx) * L, (qa - qx) * L, (qa - qv) * L])
R = np.concatenate(R)
v, a, av = R[:, 0], R[:, 1], R[:, 2]
print("n points", len(R))
print("|speed - xy| med %.2f m, |audio - xy| med %.2f m, |audio - speed| med %.2f m" % (np.median(abs(v)), np.median(abs(a)), np.median(abs(av))))
b = np.polyfit(v, a, 1)
print("regress (audio-xy) on (speed-xy): slope %.3f  (1 = audio copies speed_mps, 0 = audio follows xy)" % b[0])
print("corr(speed-xy, audio-xy) %.3f" % np.corrcoef(v, a)[0, 1])
