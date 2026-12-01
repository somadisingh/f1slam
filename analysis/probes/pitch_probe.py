"""Probe: harmonic-salience pitch on train clips vs telemetry speed. Where is the engine fundamental, how sharp is it?"""
import sys
from pathlib import Path
import av
import numpy as np
import pandas as pd

DATA = Path(sys.argv[1]); N = int(sys.argv[2])
SR, WIN, NFFT = 16000, 1024, 4096
F0 = np.exp(np.arange(np.log(60), np.log(1000), 0.005))
H = 16
f = np.fft.rfftfreq(NFFT, 1 / SR)
M = np.zeros((len(f), len(F0)), np.float32)
for j, f0 in enumerate(F0):
    for h in range(1, H + 1):
        fh = f0 * h
        if fh > 7800:
            break
        k = fh / (SR / NFFT); k0 = int(k); a = k - k0
        M[k0, j] += (1 - a) * 0.92 ** (h - 1); M[k0 + 1, j] += a * 0.92 ** (h - 1)
M /= M.sum(0, keepdims=True)
win = np.hanning(WIN).astype(np.float32)
tr = pd.read_csv(DATA / "train.csv")
tel = pd.read_csv(DATA / "train_telemetry.csv", usecols=["clip_id", "t_s", "speed_mps"])
rng = np.random.default_rng(1)
rows = []
for cid in rng.choice(tr.clip_id, N, replace=False):
    c = av.open(str(DATA / "train" / f"{cid}.mp4")); a = c.streams.audio[0]
    rs = av.AudioResampler(format="flt", layout="mono", rate=SR)
    x = np.concatenate([o.to_ndarray().reshape(-1) for fr in c.decode(a) for o in rs.resample(fr)]); c.close()
    v = tel[tel.clip_id == cid].speed_mps.to_numpy()
    n = len(v)
    cen = (np.arange(n) * 0.02 * SR).astype(int)
    xp = np.pad(x, (WIN, WIN))
    fr = xp[cen[:, None] + WIN - WIN // 2 + np.arange(WIN)[None]] * win
    P = np.abs(np.fft.rfft(fr, NFFT, axis=1)) ** 2
    Lg = np.log(P + 1e-8)
    Lg -= np.median(Lg, 1, keepdims=True)
    S = Lg @ M
    j = S.argmax(1)
    f0 = F0[j]
    rows.append(pd.DataFrame(dict(clip=cid, v=v, f0=f0, sal=S.max(1) - np.median(S, 1))))
d = pd.concat(rows)
print("f0 argmax quantiles", np.percentile(d.f0, [5, 25, 50, 75, 95]).round(0))
d["ratio"] = d.f0 / d.v
print("f0/v quantiles", np.percentile(d.ratio, [5, 25, 50, 75, 95]).round(2))
# local consistency: 0.1 s steps, small changes only (same gear, no octave jump)
out = []
for cid, g in d.groupby("clip"):
    lf, lv = np.log(g.f0.to_numpy()), np.log(g.v.to_numpy())
    dl, dv = lf[5:] - lf[:-5], lv[5:] - lv[:-5]
    ok = np.abs(dl) < 0.05
    out.append(pd.DataFrame(dict(dl=dl[ok], dv=dv[ok])))
o = pd.concat(out)
print(f"0.1 s steps with |dlog f0|<5%: {len(o)}; corr(dlog f0, dlog v) {np.corrcoef(o.dl, o.dv)[0,1]:.3f}; "
      f"median |dlog f0 - dlog v| {np.median(np.abs(o.dl - o.dv))*100:.2f}% vs median |dlog v| {np.median(np.abs(o.dv))*100:.2f}%")
print("octave-ish jumps share", np.mean([np.mean(np.abs(np.diff(np.log(g.f0.to_numpy()))) > 0.3) for _, g in d.groupby("clip")]).round(3))
