#!/bin/bash
# DAgger rounds after another run releases the GPU, then evaluation of the final student.
#   tools/train/dagger_chain.sh <dagger_dir> <rounds> <games_per_round> [wait_for_status_file]
# The optional status file is polled until it contains "all done" or "aborted" (no pgrep).
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$(realpath -m "$1")"; ROUNDS="$2"; GAMES="$3"; WAIT="${4:-}"
[ -n "$WAIT" ] && WAIT="$(realpath -m "$WAIT")"
PY="$ROOT/.venv/bin/python"
STATUS="$OUT.status"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$ROOT/train"
if [ -n "$WAIT" ]; then
  echo "[$(date -Is)] waiting for $WAIT" >> "$STATUS"
  until grep -qE "all done|aborted" "$WAIT" 2>/dev/null; do sleep 60; done
fi
echo "[$(date -Is)] dagger started" >> "$STATUS"
"$PY" -W ignore -m slop_train.dagger --out "$OUT" --rounds "$ROUNDS" --games "$GAMES" \
    --collect-device cuda >> "$OUT.log" 2>&1
rc=$?
echo "[$(date -Is)] dagger finished (exit $rc)" >> "$STATUS"
[ $rc -ne 0 ] && { echo "[$(date -Is)] aborted, see $OUT.log" >> "$STATUS"; exit $rc; }
for opp in idle heuristic random; do
  "$PY" -W ignore -m slop_train.evaluate --weights "$OUT/policy.pt" --opponent "$opp" --games 6 --device cuda \
      > "$OUT/eval_$opp.txt" 2>/dev/null
  echo "[$(date -Is)] eval vs $opp done" >> "$STATUS"
done
echo "[$(date -Is)] all done" >> "$STATUS"
