"""Blend two row tables (end_stack / path_shape_tel outputs or submissions): circular average of the fractions,
linear average of x1..y6. Rows whose track differs keep table A.

usage: python -I analysis/blend_rows.py A.csv B.csv w OUT.csv     (OUT = (1-w)*A + w*B)

Used for v5q (trackB_log §38): v5n stack rows blended 50/50 with the lap-vote A1 rebuild (work/o2), then post.sh and
exact_xy_copy.py as for v5p.
"""
import sys

import numpy as np
import pandas as pd

a = pd.read_csv(sys.argv[1]).set_index("clip_id")
b = pd.read_csv(sys.argv[2]).set_index("clip_id").reindex(a.index)
w = float(sys.argv[3])
o = a.copy()
same = (a.track == b.track).to_numpy() if "track" in a and "track" in b else np.ones(len(a), bool)
for c in ["fraction_start", "fraction_end"]:
    d = ((b[c] - a[c] + 0.5) % 1) - 0.5
    o[c] = np.where(same, (a[c] + w * d) % 1, a[c])
for k in range(1, 7):
    for c in (f"x{k}", f"y{k}"):
        o[c] = np.where(same, (1 - w) * a[c] + w * b[c], a[c])
print("rows", len(o), "track differs", int((~same).sum()))
o.reset_index().to_csv(sys.argv[4], index=False)
