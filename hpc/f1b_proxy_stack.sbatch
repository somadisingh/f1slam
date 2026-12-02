#!/bin/bash
#SBATCH -J f1b_proxy
#SBATCH -c 24
#SBATCH --mem 40G
#SBATCH -t 2:30:00
#SBATCH -o /scratch/pa2753/f1/logs/proxy_%x_%j.out
# Shift-proxy inputs (trackB_log proxy section): re-run the v4h-recipe end stacker (same settings as rebuild_v4e_v4j.sh
# step_end_stack: ITER=600 LR=0.03 LEAF=63 PATH_STACK=1 BEST_A=1.0 A=1.0, Torch align_seg{2,1,4}full) on three row sets with a
# COPY of end_stack.py patched only to dump the final OOF and holdout rows it already computes (OOF_DUMP / HO_DUMP):
#   v4h  = oof_rows_v4e / ho_rows_v4e   (original A1 + path_audio v4e step)
#   v4r  = oof_rows_v4r / ho_rows_v4r1  (original A1 + path_audio RATE=1; the v4l/v4m seen recipe, no anchors/seam)
#   v5m  = a1_mlpe v5m_oof/ho_rows_v4e  (fused A1 rows, RATE=1) with the ORIGINAL-A1 alignment features (the mlpe alignment
#          runs sit under another user's tree, so this is v5m's stacker on stale alignment: an approximation)
# Output: /scratch/pa2753/f1/work/proxy/stack/{oof,ho}_<tag>.csv
set -euo pipefail
R=/scratch/pa2753/f1; P=$R/preds; W=$R/work/proxy; PY=$R/env/bin/python
mkdir -p $W/stack $W/repo/analysis
ln -sfn $R/repo_b/src $W/repo/src; ln -sfn $R/repo_b/splits $W/repo/splits
$PY -I - <<'PYEOF'
s = open("/scratch/pa2753/f1/repo_b/analysis/end_stack.py").read()
m1 = 'report("OOF (fold CV)", oof, ps, pe, true_paths(oof.index), tr, pp)'
m2 = 'report("holdout", ho, psh, peh, true_paths(ho.index), tr,'
assert s.count(m1) == 1 and s.count(m2) == 1
a1 = '''_n = apply_path(apply(oof, ps, pe, BEST_A), pp, BEST_A) if PATH else apply(oof, ps, pe, BEST_A)
_n.assign(fold=oof.fold).reset_index().to_csv(os.environ["OOF_DUMP"], index=False, float_format="%.6f")
print("dumped OOF rows", flush=True)
'''
a2 = '''_h = apply_path(apply(ho, psh, peh, BEST_A), mp_.predict(pfeats(Fh, ho)), BEST_A) if PATH else apply(ho, psh, peh, BEST_A)
_h.reset_index().to_csv(os.environ["HO_DUMP"], index=False, float_format="%.6f")
print("dumped holdout rows", flush=True)
'''
s = s.replace(m1, a1 + m1).replace(m2, a2 + m2)
open("/scratch/pa2753/f1/work/proxy/repo/analysis/end_stack.py", "w").write(s)
PYEOF
AL=$P/align_seg2full:$P/align_seg1full:$P/align_seg4full
run() { # tag oofrows horows
  (cd $W/repo && env -u NOISE_TR -u NOISE -u ALIGN_KS -u RATE OMP_NUM_THREADS=8 ITER=600 LR=0.03 LEAF=63 AUD=0 FIT=1 PATH_STACK=1 BEST_A=1.0 \
    ALIGN="$AL" A=1.0 PATH_TARGET_DT=0.02 OOF_DUMP=$W/stack/oof_$1.csv HO_DUMP=$W/stack/ho_$1.csv \
    $PY -u -I analysis/end_stack.py $R/data $2 $P/audio_speed/speed_folds.npz $3 $P/audio_speed/test_speed.npz) > $W/stack/log_$1.txt 2>&1
}
run v4h $P/end_stack/oof_rows_v4e.csv $P/end_stack/ho_rows_v4e.csv &
run v4r $P/end_stack/oof_rows_v4r.csv $P/end_stack/ho_rows_v4r1.csv &
run v5m $P/a1_mlpe/v5m_oof_rows_v4e.csv $P/a1_mlpe/v5m_ho_rows_v4e.csv &
wait
ls -la $W/stack
