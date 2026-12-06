#!/bin/bash
# Long unattended training chain: PPO run (optionally resumed), then evaluation of the final policy.
#   tools/train/run_chain.sh <run_dir> <config> <init_weights|-> <iterations> [resume_checkpoint]
# Writes <run_dir>.status (timestamps), <run_dir>.log (training) and <run_dir>/eval_<opponent>.txt.
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
RUN="$(realpath -m "$1")"; CFG="$(realpath "$2")"; INIT="$3"; ITERS="$4"; RESUME="${5:-}"
PY="$ROOT/.venv/bin/python"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
STATUS="$RUN.status"
args=(--config "$CFG" --run "$RUN" --iterations "$ITERS")
[ "$INIT" != "-" ] && args+=(--init "$(realpath "$INIT")")
[ -n "$RESUME" ] && args+=(--resume "$(realpath "$RESUME")")
cd "$ROOT/train"
echo "[$(date -Is)] training started: ${args[*]}" >> "$STATUS"
"$PY" -m slop_train.ppo "${args[@]}" >> "$RUN.log" 2>&1
rc=$?
echo "[$(date -Is)] training finished (exit $rc)" >> "$STATUS"
[ $rc -ne 0 ] && { echo "[$(date -Is)] aborted, see $RUN.log" >> "$STATUS"; exit $rc; }
W=$(ls "$RUN"/checkpoints/latest/policy_step*.pt | head -1)
for opp in heuristic random idle; do
  "$PY" -W ignore -m slop_train.evaluate --weights "$W" --opponent "$opp" --games 10 --device cuda \
      > "$RUN/eval_$opp.txt" 2>/dev/null
  echo "[$(date -Is)] eval vs $opp done" >> "$STATUS"
done
echo "[$(date -Is)] all done, weights $W" >> "$STATUS"
