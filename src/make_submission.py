"""Combine model outputs into one Kaggle submission (first fusion rule, before Phase F calibration).

Priority per test clip:
  1. overlap branch (exact shared footage with train), if coverage >= COV_MIN  [src/overlap_labels.py]
  1b. geometry map-matching for clips flagged as unseen circuits (optional 6th arg)  [src/geo_assign.py]
  2. A1 appearance localiser (MegaLoc kNN + HMM)                              [src/a1_hmm.py, test.parquet]
  3. fallback for clips A1 could not place: the most common test track by A1 and the lap midpoint, straight path
Prints where each row came from. Usage:
  python -I src/make_submission.py <a1_test.parquet> <overlap_test.csv> <sample_submission.csv> <out.csv> [cov_min] [geo_test.csv]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from submission import COLS, PATH_COLS, write  # noqa: E402

A1, OVL, SAMPLE, OUT = sys.argv[1:5]
COV_MIN = float(sys.argv[5]) if len(sys.argv) > 5 else 0.8
GEO = sys.argv[6] if len(sys.argv) > 6 else None
smp = pd.read_csv(SAMPLE)
a1 = pd.read_parquet(A1) if A1 != "none" else pd.DataFrame(columns=["track"])
ov = pd.read_csv(OVL).set_index("clip_id")
sub = pd.DataFrame(index=smp.clip_id)
src = pd.Series("fallback", index=sub.index)
a1_ok = a1.track.notna() if "track" in a1 else pd.Series(False, index=a1.index)
for c in COLS[1:]:
    sub[c] = a1.loc[a1_ok, c].reindex(sub.index) if c in a1 else np.nan
src[a1.index[a1_ok].intersection(sub.index)] = "A1"
use = ov.index[(ov.coverage >= COV_MIN)].intersection(sub.index)
for c in COLS[1:]:
    sub.loc[use, c] = ov.loc[use, c]
src[use] = "overlap"
if GEO:
    geo = pd.read_csv(GEO).set_index("clip_id")
    g_use = geo.index.intersection(sub.index).difference(use)
    for c in COLS[1:]:
        sub.loc[g_use, c] = geo.loc[g_use, c]
    src[g_use] = "geometry"
miss = sub.track.isna()
if miss.any():
    top = sub.track.value_counts().index[0] if sub.track.notna().any() else "2025_las_vegas"
    sub.loc[miss, "track"] = top
    sub.loc[miss, ["fraction_start", "fraction_end"]] = [0.5, 0.52]
    sub.loc[miss, PATH_COLS] = np.c_[np.arange(6), np.zeros(6)].ravel()
print("rows by source:", src.value_counts().to_dict())
warns = write(sub.reset_index(), smp, OUT)
print("written", OUT, "| warnings:", warns)
