#!/bin/bash
# Batch wrapper used by race_submit.sh: first copy of each (array) task to start wins and cancels its siblings.
TAG=${SLURM_ARRAY_TASK_ID:-x}
ME=${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}
if ! mkdir "$RACE_DIR/won_$TAG" 2>/dev/null; then echo "race lost (task $TAG), exiting"; exit 0; fi
echo "$ME $SLURM_JOB_ACCOUNT $SLURM_JOB_PARTITION $(hostname)" > "$RACE_DIR/won_$TAG/who"
( sleep 5; for j in $(cat "$RACE_DIR/ids"); do [ "$j" = "$ME" ] && continue
    if [ "$TAG" = x ]; then scancel "$j"; else scancel "${j}_${TAG}"; fi; done ) &
S=$1; shift
bash "$S" "$@"
