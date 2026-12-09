"""A1 rows in the format the seen pipeline reads, from one A1 prediction dir (src/chain_a1.py output).

  <out>/a1_oof.csv          13,066 OOF rows: clip_id, fold, track, fraction_start, fraction_end, x1..y6
  <out>/a1_holdout.parquet  2,174 holdout rows indexed by clip_id (track, fs, fe, x1..y6, f25..f75)
  <out>/a1_test.csv         10,440 test rows in sample_submission order: A1 rows, the train-footage overlap copy
                            (src/overlap_labels.py, coverage >= 0.8) and the unseen-circuit rows taken verbatim
Usage: python -I src/a1_rows.py <a1_pred_dir> <data_dir> <test_overlap_labels.csv> <unseen_rows.csv> <out_dir>
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from submission import COLS, validate  # noqa: E402

A1, DATA, OVL, UNSEEN, OUT = map(Path, sys.argv[1:6])
OUT.mkdir(parents=True, exist_ok=True)
FC = ["f25", "f35", "f45", "f55", "f65", "f75"]

oof = pd.read_parquet(A1 / "oof.parquet").reset_index()
assert len(oof) == 13066 and oof[COLS[1:]].notna().all().all()
oof[["clip_id", "fold"] + COLS[1:]].to_csv(OUT / "a1_oof.csv", index=False)

ho = pd.read_parquet(A1 / "holdout.parquet")
assert len(ho) == 2174 and ho[COLS[1:] + FC].notna().all().all()
ho[COLS[1:] + FC].to_parquet(OUT / "a1_holdout.parquet")

smp = pd.read_csv(DATA / "sample_submission.csv")
sub = pd.read_parquet(A1 / "test.parquet").reindex(smp.clip_id)[COLS[1:]]
ov = pd.read_csv(OVL).set_index("clip_id")
use = ov.index[ov.coverage >= 0.8].intersection(sub.index)
sub.loc[use, COLS[1:]] = ov.loc[use, COLS[1:]]
u = pd.read_csv(UNSEEN).set_index("clip_id")
sub.loc[u.index, COLS[1:]] = u[COLS[1:]]
assert not sub.isna().any().any()
sub = sub.reset_index()
sub[COLS].to_csv(OUT / "a1_test.csv", index=False, float_format="%.6f")
print(f"test: A1 {len(sub)}, overlap copy {len(use)}, unseen {len(u)}; validator:",
      validate(pd.read_csv(OUT / "a1_test.csv"), smp) or "OK")
