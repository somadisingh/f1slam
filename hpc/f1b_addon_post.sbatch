#!/bin/bash
#SBATCH -J f1b_apost
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 1:00:00
#SBATCH -o /scratch/pa2753/f1/work/addons/logs/post_%x_%j.out
# Build an add-on candidate submission from a stacker test csv with work/v5m_torch/post.sh (assemble -> seam -> anchors -> merge -> seam).
# usage (race): bash repo_b/hpc/race_submit.sh cpu repo_b/hpc/f1b_addon_post.sbatch <name> <stacker csv rel. to work/addons> [anchor rows csv]
#   writes work/addons/out_<name>/sub_v5m.csv (+ final.csv), and diffstats vs v5m and vs the Torch base (work/v5m_torch/sub_v5m_torch.csv)
set -euo pipefail
R=/scratch/pa2753/f1; A=$R/work/addons; W=$R/work/v5m_torch
N=${1:?name}; STK=$A/${2:?stacker csv}
[ -n "${3:-}" ] && export ANCHOR_ROWS=$R/$3   # optional: anchor-rows csv rel. to $R (v5m exact: repo_b/output/a1_mlpe/v5m_anchor_rows_v5l.csv)
cd $R
bash $W/post.sh $STK $A/out_$N
$R/env/bin/python -I - $A/out_$N/sub_v5m.csv $R/repo_b/output/a1_mlpe/v5m_sub_v5m.csv $W/sub_v5m_torch.csv $W/exact_footage_638.csv $R/data/train.csv <<'PYEOF'
import sys, numpy as np, pandas as pd
a, v, b, ex, tr = [pd.read_csv(f) for f in sys.argv[1:5]] + [pd.read_csv(sys.argv[5])]
a, v, b = a.set_index("clip_id"), v.set_index("clip_id"), b.set_index("clip_id")
ex = set(ex.clip_id) if "clip_id" in ex else set(ex.iloc[:, 0])
cols = [c for c in v.columns if c != "track"]
seen = v.track.isin(set(tr.track))
print("rows", len(a), "same order/cols vs v5m:", list(a.index) == list(v.index), list(a.columns) == list(v.columns), "NaN", int(a.isna().sum().sum()))
for nm, ref in (("v5m", v), ("torch-base", b)):
    d = (a[cols] - ref.loc[a.index, cols]).abs().max(axis=1)
    m = d > 1e-6
    print(f"vs {nm}: changed rows {int(m.sum())}; unseen changed {int((m & ~seen.reindex(a.index)).sum())}; exact-638 changed {int((m & a.index.isin(ex)).sum())}")
PYEOF
