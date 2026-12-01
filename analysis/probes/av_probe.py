"""Container/stream metadata probe: train vs test (validation) clips. Is test audio stretched/shifted vs video?"""
import sys
from pathlib import Path
import av
import numpy as np
import pandas as pd

DATA = Path(sys.argv[1]); N = int(sys.argv[2]); OUT = sys.argv[3]
rng = np.random.default_rng(0)
rows = []
for split in ("train", "validation"):
    files = sorted((DATA / split).glob("*.mp4"))
    for p in rng.choice(files, N, replace=False):
        c = av.open(str(p))
        v, a = c.streams.video[0], c.streams.audio[0]
        r = dict(split=split, clip_id=p.stem, v_frames=v.frames, v_rate=float(v.average_rate), v_tb=str(v.time_base),
                 v_start=float(v.start_time * v.time_base) if v.start_time is not None else np.nan,
                 v_dur=float(v.duration * v.time_base) if v.duration else np.nan,
                 a_rate=a.rate, a_ch=a.channels, a_tb=str(a.time_base), a_codec=a.codec_context.name,
                 a_start=float(a.start_time * a.time_base) if a.start_time is not None else np.nan,
                 a_dur=float(a.duration * a.time_base) if a.duration else np.nan,
                 a_frames=a.frames, c_dur=c.duration / 1e6 if c.duration else np.nan,
                 a_bitrate=a.bit_rate, v_bitrate=v.bit_rate, encoder=str(c.metadata.get("encoder", "")))
        ns, pts = 0, []
        for fr in c.decode(a):
            ns += fr.samples
        c.close()
        r["a_samples"] = ns
        r["a_dur_dec"] = ns / a.rate
        rows.append(r)
df = pd.DataFrame(rows)
df["a_minus_v"] = df.a_dur_dec - df.v_dur
df["a_over_v"] = df.a_dur_dec / df.v_dur
df.to_csv(OUT, index=False)
pd.set_option("display.width", 200)
for col in ["v_rate", "a_rate", "a_ch", "a_codec", "encoder", "v_tb", "a_tb"]:
    print(col, df.groupby("split")[col].agg(lambda s: s.value_counts().head(3).to_dict()).to_dict())
print(df.groupby("split")[["v_frames", "v_dur", "a_dur_dec", "a_minus_v", "a_over_v", "v_start", "a_start", "a_bitrate", "v_bitrate"]].median().T)
print(df.groupby("split")[["a_minus_v", "a_over_v"]].describe().T)
