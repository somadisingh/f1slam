"""v4 submission: v3 rows, unseen-circuit rows replaced by drive matching (src/drive_match.py).
Optional SPAN_W (e.g. 0.6): seen rows get span = w * A1 span + (1 - w) * 0.995 * audio distance (test_speed.npz).
Usage: env/bin/python -I analysis/build_v4.py <data> <v3_sub.csv> <drive_test.csv> <test_speed.npz> <out.csv>
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from speed_from_map import resample  # noqa: E402
from submission import write  # noqa: E402

DATA, V3, DR, SP, OUT = map(Path, sys.argv[1:6])
v3 = pd.read_csv(V3).set_index("clip_id")
dr = pd.read_csv(DR).set_index("clip_id")
sub = v3.copy()
sub.loc[dr.index, dr.columns] = dr
print(f"unseen rows replaced {len(dr)}; changed circuit {(v3.loc[dr.index].track != dr.track).sum()}")
w = os.environ.get("SPAN_W")
if w:
    w = float(w)
    z = np.load(SP)
    D = {c: z["speed"][z["offsets"][i]:z["offsets"][i + 1]].astype(np.float64).sum() * 0.02 * 0.995
         for i, c in enumerate(z["clip_ids"]) if z["split"][i] == 1}
    seen = sub.index.difference(dr.index)
    n = 0
    for t, g in sub.loc[seen].groupby("track"):
        L = resample(DATA, t)[1]
        ids = [c for c in g.index if c in D]
        fs, fe = g.loc[ids, "fraction_start"], g.loc[ids, "fraction_end"]
        span = ((fe - fs) % 1) * L
        new = w * span + (1 - w) * np.array([D[c] for c in ids])
        sub.loc[ids, "fraction_end"] = ((fs + new / L) % 1).to_numpy()
        n += len(ids)
    print(f"span blend w={w} on {n} seen rows")
sample = pd.read_csv(DATA / "sample_submission.csv")
write(sub.reset_index(), sample, OUT)
print("wrote", OUT, len(sub))
