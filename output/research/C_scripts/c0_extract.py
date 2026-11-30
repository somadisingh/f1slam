"""Extract a stratified subset of train clips (heading/speed/fraction) to an npz cache."""
import numpy as np, pandas as pd, sys
META = "/Users/somaditya/cv-kaggle/f1/data/meta"
OUT = "/Users/somaditya/cv-kaggle/f1/output/research/C_scripts/clip_subset.pkl"
rng = np.random.default_rng(0)
tr = pd.read_csv(f"{META}/train.csv")
# 30 clips per track (stratified), cap by availability
sel = pd.concat([d.sample(min(len(d), 30), random_state=0) for _, d in tr.groupby("track")])
ids = set(sel.clip_id)
chunks = []
for ch in pd.read_csv(f"{META}/train_telemetry.csv", usecols=["clip_id","t_s","speed_mps","heading_deg","track_fraction"],
                      chunksize=2_000_000, engine="c"):
    chunks.append(ch[ch.clip_id.isin(ids)])
tel = pd.concat(chunks)
pd.to_pickle({"sel": sel, "tel": tel}, OUT)
print(len(sel), len(tel), sel.track.nunique())
