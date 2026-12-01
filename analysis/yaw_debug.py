"""Compare yaw-signal variants on a few train clips: correlation of image dx with true heading change.
Variants: A phase-corr raw (median-subtracted) dt=0.1 s; B phase-corr on Sobel-x of the band, dt=0.04 s;
C Farneback flow, median horizontal flow over pixels with high temporal std (moving scenery), dt=0.04 s;
D same as C but band = rows 25-45 % (horizon strip).
Usage: env/bin/python -I analysis/yaw_debug.py <data_dir> <clip_list> [n]
"""
import sys
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd

D, LIST = Path(sys.argv[1]), sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 40
ids = Path(LIST).read_text().split()[::max(1, 600 // N)][:N]
tel = pd.read_csv(D / "train_telemetry.csv", usecols=["clip_id", "t_s", "heading_deg"])
tel = tel[tel.clip_id.isin(ids)]
H = {c: (g.t_s.to_numpy(), np.unwrap(np.deg2rad(g.heading_deg.to_numpy()))) for c, g in tel.groupby("clip_id")}
W, HH = 640, 360
res = {k: ([], []) for k in "ABCD"}
for c in ids:
    fr = []
    with av.open(str(D / "train" / f"{c}.mp4")) as cont:
        s = cont.streams.video[0]
        for n, f in enumerate(cont.decode(s)):
            if n % 2 == 0:
                fr.append(f.reformat(width=W, height=HH, format="gray").to_ndarray())
    fr = np.stack(fr).astype(np.float32)  # 25 fps
    tt, hh = H[c]
    band = fr[:, :150]
    std = band.std(0)
    mov = std > np.quantile(std, 0.5)
    med = np.median(band, 0)
    win = cv2.createHanningWindow((W, 150), cv2.CV_32F)
    sob = np.stack([cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3) for b in band])
    for i in range(0, len(fr) - 5, 5):
        t_mid = (i + 1) * 2 / 50.0
        # A: dt = 0.2 s here (i, i+5 frames at 25 fps) median-subtracted
        (sx, _), _ = cv2.phaseCorrelate(band[i] - med, band[i + 5] - med, win)
        res["A"][0].append(sx)
        res["A"][1].append(np.interp((i + 5) * 0.04, tt, hh) - np.interp(i * 0.04, tt, hh))
        (sx, _), _ = cv2.phaseCorrelate(sob[i], sob[i + 1], win)
        res["B"][0].append(sx)
        res["B"][1].append(np.interp((i + 1) * 0.04, tt, hh) - np.interp(i * 0.04, tt, hh))
        fl = cv2.calcOpticalFlowFarneback(band[i].astype(np.uint8), band[i + 1].astype(np.uint8), None,
                                          0.5, 3, 21, 3, 5, 1.1, 0)
        res["C"][0].append(np.median(fl[..., 0][mov]))
        res["C"][1].append(res["B"][1][-1])
        hz = slice(int(0.25 * HH), int(0.45 * HH))
        fl2 = cv2.calcOpticalFlowFarneback(fr[i][hz].astype(np.uint8), fr[i + 1][hz].astype(np.uint8), None,
                                           0.5, 3, 21, 3, 5, 1.1, 0)
        st2 = fr[:, hz].std(0)
        res["D"][0].append(np.median(fl2[..., 0][st2 > np.quantile(st2, 0.5)]))
        res["D"][1].append(res["B"][1][-1])
for k, (x, y) in res.items():
    x, y = np.array(x), np.array(y)
    ok = np.isfinite(x)
    g = np.polyfit(y[ok], x[ok], 1)[0]
    print(f"{k}: n {ok.sum()}, corr {np.corrcoef(x[ok], y[ok])[0, 1]:.3f}, gain px/rad {g:.1f} "
          f"(expected {980 / 3:.0f}), x sd {x[ok].std():.2f}")
