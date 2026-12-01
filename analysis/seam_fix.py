"""Train clips never cross the lap line (0 of 15,240 have fraction_end < fraction_start; they pile up just after /
before it), and the metric compares raw fractions, so a predicted row that crosses the line loses its start and span
terms. Move each crossing row to the side holding most of it, keeping its span; path points unchanged.
usage: python seam_fix.py <in.csv> <out.csv>"""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "repo/src")
from submission import validate
src, out = sys.argv[1:3]
d = pd.read_csv(src)
bad = d.fraction_end < d.fraction_start
EPS = 1e-5
for i in d.index[bad]:
    fs, fe = d.at[i, "fraction_start"], d.at[i, "fraction_end"]
    a, b = 1 - fs, fe  # before / after the line (fractions)
    span = a + b
    if b >= a:
        d.at[i, "fraction_start"], d.at[i, "fraction_end"] = EPS, min(span + EPS, 1 - EPS)
    else:
        d.at[i, "fraction_start"], d.at[i, "fraction_end"] = max(1 - EPS - span, EPS), 1 - EPS
    print(f"{d.at[i, 'clip_id']} {d.at[i, 'track']}: ({fs:.6f}, {fe:.6f}) -> ({d.at[i, 'fraction_start']:.6f}, {d.at[i, 'fraction_end']:.6f})")
d.to_csv(out, index=False, float_format="%.6f")
errs = validate(pd.read_csv(out), pd.read_csv("data/sample_submission.csv"))
print(f"fixed {bad.sum()} rows; validator:", errs if errs else "OK")
