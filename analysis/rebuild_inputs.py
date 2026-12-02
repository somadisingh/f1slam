"""A1-dependent inputs for hpc/rebuild_v4e_v4j.sh from one A1 prediction dir (src/a1_hmm.py / src/chain_a1.py output).

  <out>/a1_oof.csv          13,066 OOF rows: clip_id, fold, track, fraction_start, fraction_end, x1..y6
  <out>/a1_holdout.parquet  2,174 holdout rows indexed by clip_id (track, fs, fe, x1..y6, f25..f75)
  <out>/a1_test.csv         10,440 test rows in sample_submission order: A1 rows, train-footage overlap copy (cov >= 0.8)
                            as in make_submission, and every clip v4j puts on an unseen circuit taken verbatim from v4j
                            (the rebuild replaces those rows with v4j's anyway; this keeps the circuit check in `assemble`)
Usage: env/bin/python -I analysis/rebuild_inputs.py <a1_pred_dir> <data_dir> <overlap_test.csv> <v4j.csv> <out_dir>
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from submission import COLS, PATH_COLS, validate  # noqa: E402

A1, DATA, OVL, V4J, OUT = map(Path, sys.argv[1:6])
OUT.mkdir(parents=True, exist_ok=True)
FC = ["f25", "f35", "f45", "f55", "f65", "f75"]

oof = pd.read_parquet(A1 / "oof.parquet")
if "clip_id" not in oof.columns:
    oof = oof.reset_index().rename(columns={"index": "clip_id"})
oof = oof[(oof.fold >= 0) & (oof.fold <= 4)]
assert len(oof) == 13066 and oof[COLS[1:]].notna().all().all(), (len(oof), oof[COLS[1:]].isna().sum().to_dict())
oof[["clip_id", "fold"] + COLS[1:]].to_csv(OUT / "a1_oof.csv", index=False)

ho = pd.read_parquet(A1 / "holdout.parquet")
if "clip_id" in ho.columns:
    ho = ho.set_index("clip_id")
assert len(ho) == 2174 and ho[COLS[1:] + FC].notna().all().all()
ho[COLS[1:] + FC].to_parquet(OUT / "a1_holdout.parquet")

smp = pd.read_csv(DATA / "sample_submission.csv")
te = pd.read_parquet(A1 / "test.parquet")
if "clip_id" in te.columns:
    te = te.set_index("clip_id")
sub = te.reindex(smp.clip_id)[COLS[1:]]
ov = pd.read_csv(OVL).set_index("clip_id")
use = ov.index[ov.coverage >= 0.8].intersection(sub.index)
sub.loc[use, COLS[1:]] = ov.loc[use, COLS[1:]]
j = pd.read_csv(V4J).set_index("clip_id")
seen = set(pd.read_csv(DATA / "train.csv").track)
uns = j.index[~j.track.isin(seen)]
sub.loc[uns, COLS[1:]] = j.loc[uns, COLS[1:]]
miss = sub.track.isna()
print(f"test: A1 {len(te)}, overlap copy {len(use)}, v4j unseen {len(uns)}, missing {miss.sum()}", flush=True)
sub.loc[miss, COLS[1:]] = j.loc[sub.index[miss], COLS[1:]]   # clips A1 could not place: keep v4j's row
sub = sub.reset_index()
assert not sub.isna().any().any()
sub[COLS].to_csv(OUT / "a1_test.csv", index=False, float_format="%.6f")
print("validator:", validate(pd.read_csv(OUT / "a1_test.csv"), smp) or "OK")
seen_rows = ~sub.track.isin(j.loc[uns, "track"].unique()) & ~sub.clip_id.isin(uns)
print(f"seen test rows {seen_rows.sum()}; track agrees with v4j on {(sub.set_index('clip_id').track == j.track.reindex(sub.clip_id).values).mean():.4f}")
