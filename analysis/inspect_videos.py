"""Inspect extracted clips on HPC: container metadata vs labels, decode speed, contact sheets.

Usage (HPC): env/bin/python -I analysis/inspect_videos.py /scratch/ss20288/f1/data /scratch/ss20288/f1/inspect
Writes: meta_probe.csv, sheet_<k>.jpg (one row per clip: frames at 0, 25, 50, 75, 100 %), summary to stdout.
"""
import sys
import time
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd

D = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
tr = pd.read_csv(D / "train.csv")
have = {p.stem for p in (D / "train").glob("*.mp4")}
tr = tr[tr.clip_id.isin(have)]
print("extracted train clips available:", len(tr))

# one clip per track (up to 2), plus a random sample for metadata
rng = np.random.default_rng(0)
pick = tr.groupby("track").head(2)
probe_ids = list(pick.clip_id) + list(tr.sample(min(60, len(tr)), random_state=0).clip_id)
rows = []
for cid in dict.fromkeys(probe_ids):
    p = D / "train" / f"{cid}.mp4"
    with av.open(str(p)) as c:
        s = c.streams.video[0]
        t0 = time.time(); n = 0
        for _ in c.decode(s):
            n += 1
        dt = time.time() - t0
        rows.append(dict(clip_id=cid, codec=s.codec_context.name, w=s.codec_context.width, h=s.codec_context.height,
                         pix=s.codec_context.pix_fmt, fps=float(s.average_rate), frames_meta=s.frames, frames_dec=n,
                         bitrate_kbps=(c.bit_rate or 0) / 1e3, size_mb=p.stat().st_size / 1e6,
                         audio=len(c.streams.audio), decode_fps=n / dt, gop=None))
m = pd.DataFrame(rows).rename(columns={"fps": "fps_container"}).merge(tr[["clip_id", "track", "n_samples", "duration_s"]], on="clip_id")
m["frames_minus_nsamples"] = m.frames_dec - m.n_samples
m.to_csv(OUT / "meta_probe.csv", index=False)
pd.set_option("display.width", 200)
print(m[["codec", "w", "h", "pix", "fps_container", "frames_dec", "n_samples", "frames_minus_nsamples", "bitrate_kbps", "size_mb", "audio", "decode_fps"]].describe(include="all").T, flush=True)


NS = tr.set_index("clip_id").n_samples


def frames_at(cid, fracs):
    n = int(NS[cid])
    want = [min(int(round(q * (n - 1))), n - 1) for q in fracs]
    got, last = {}, None
    with av.open(str(D / "train" / f"{cid}.mp4")) as c:
        for i, f in enumerate(c.decode(video=0)):
            if i in want:
                got[i] = f.to_ndarray(format="rgb24")
            last = f
            if len(got) == len(set(want)):
                break
    for i in want:  # container may hold fewer frames than n_samples
        if i not in got:
            got[i] = last.to_ndarray(format="rgb24")
    return [got[i] for i in want]


fr = [0, .25, .5, .75, 1.0]
tw, th = 384, 216
sheets, k = [], 0
for i, r in enumerate(pick.itertuples()):
    ims = frames_at(r.clip_id, fr)
    row = np.concatenate([cv2.resize(im, (tw, th)) for im in ims], axis=1)
    label = f"{r.track} f={r.fraction_start:.3f}-{r.fraction_end:.3f} {r.duration_s:.1f}s"
    cv2.putText(row, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    sheets.append(row)
    if len(sheets) == 8:
        cv2.imwrite(str(OUT / f"sheet_{k}.jpg"), cv2.cvtColor(np.concatenate(sheets), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80]); k += 1; sheets = []
if sheets:
    cv2.imwrite(str(OUT / f"sheet_{k}.jpg"), cv2.cvtColor(np.concatenate(sheets), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
# full-res single frame for overlay inspection
im = frames_at(pick.clip_id.iloc[0], [0.5])[0]
cv2.imwrite(str(OUT / "fullres_example.jpg"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
# per-pixel temporal std over a few clips -> static overlay / car-body mask
acc = []
for cid in pick.clip_id.iloc[:12]:
    ims = frames_at(cid, np.linspace(0, 1, 9))
    acc.append(np.std(np.stack([cv2.resize(x, (480, 270)).astype(np.float32) for x in ims]), axis=0).mean(-1))
st = np.mean(acc, 0)
cv2.imwrite(str(OUT / "temporal_std.jpg"), np.clip(st * 3, 0, 255).astype(np.uint8))
print("static (std<4) fraction of image:", float((st < 4).mean()))
print("sheets written:", sorted(p.name for p in OUT.glob("*.jpg")))
