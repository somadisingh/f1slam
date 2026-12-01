#!/bin/bash
#SBATCH -J f1a_chains
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH -t 1:00:00
#SBATCH -o /scratch/pa2753/f1/logs/f1a_chains_%j.out
# Test<->test exact-footage chains on seen circuits (src/test_chains.py).
R=/scratch/pa2753/f1
cd $R
OUT=${OUT:-$R/preds/test_chains}
mkdir -p $OUT
env/bin/python -I - <<'PY'
import pandas as pd
s = pd.read_csv("bundle/v3_bundle/sub_v3_a1r2_overlap_geo05ref.csv")
op = pd.read_csv("bundle/openset_test.csv").set_index("clip_id")
u = op.unseen.reindex(s.clip_id).fillna(True).astype(bool).to_numpy()
s.loc[~u, ["clip_id", "track"]].to_csv("preds/test_chains/rows.csv", index=False)
PY
env/bin/python -u -I repo/src/test_chains.py work/thumbs_u8 $OUT/rows.csv $OUT
