"""PLAN 14.2 C3: move v5o's unseen rows by the change JSCALE makes to the refined drive rows.

base.csv and c3.csv are drive_refine test rows (aud12_fit r2 w1.0) built on burst by the same pipeline, without and with
JSCALE=1 (hpc/c3_test.sbatch). The production unseen rows (LOCO-trained stacker on Torch) cannot be rebuilt here, so
each v5o unseen row gets the delta c3 - base: start / end fractions (seam-safe difference) and the six xy points.
A row keeps its v5o values when base, c3 and v5o disagree on the circuit, or when the moved row would cross the lap line.

  python analysis/c3_merge.py IN.csv base.csv c3.csv OUT.csv
"""
import sys

import numpy as np
import pandas as pd

inp, fb, fc, out = sys.argv[1:5]
sub = pd.read_csv(inp)
b = pd.read_csv(fb, index_col="clip_id")
c = pd.read_csv(fc, index_col="clip_id")
ids = b.index.intersection(c.index).intersection(sub.clip_id)
wd = lambda d: (d + 0.5) % 1.0 - 0.5  # noqa: E731
pos = pd.Series(np.arange(len(sub)), index=sub.clip_id)
P = [f"{a}{k}" for k in range(1, 7) for a in "xy"]
n_trk = n_seam = n_ok = 0
dstart, dspan = [], []
for cid in ids:
    i = pos[cid]
    r = sub.iloc[i]
    if not (r.track == b.at[cid, "track"] == c.at[cid, "track"]):
        n_trk += 1
        continue
    dfs = wd(c.at[cid, "fraction_start"] - b.at[cid, "fraction_start"])
    dfe = wd(c.at[cid, "fraction_end"] - b.at[cid, "fraction_end"])
    fs, fe = r.fraction_start + dfs, r.fraction_end + dfe
    if fe < fs and not r.fraction_end < r.fraction_start or not (0 <= fs < 1 and 0 <= fe < 1):
        n_seam += 1
        continue
    sub.iat[i, sub.columns.get_loc("fraction_start")] = fs
    sub.iat[i, sub.columns.get_loc("fraction_end")] = fe
    for p in P:
        sub.iat[i, sub.columns.get_loc(p)] = r[p] + (c.at[cid, p] - b.at[cid, p])
    dstart.append(dfs)
    dspan.append(dfe - dfs)
    n_ok += 1
print(f"{len(ids)} unseen rows: {n_ok} moved, {n_trk} kept (circuit differs), {n_seam} kept (seam)")
print(f"|d start| median {np.median(np.abs(dstart)):.5f} frac, d span median {np.median(dspan):+.5f} "
      f"mean |d span| {np.mean(np.abs(dspan)):.5f}")
sub.to_csv(out, index=False, float_format="%.6f")
