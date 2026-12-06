#!/bin/bash
# Experiment B (second machine): a stronger behaviour-cloning teacher (48 demo games, 12 epochs)
# followed by anchored PPO with more games against the heuristic bot (configs/ppo_heur.json).
#   tools/train/exp_b.sh            # runs detached; progress in runs/ppo_b.status
# Compare with experiment A (runs/ppo2 on the laptop: 24 demo games, configs/ppo_anchor.json).
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
mkdir -p runs
if [ "${1:-}" != "--foreground" ]; then
  setsid nohup "$0" --foreground > runs/exp_b.out 2>&1 < /dev/null &
  echo "started in background; follow with:  tail -f runs/ppo_b.status"
  exit 0
fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
STATUS="runs/ppo_b.status"
if [ ! -f runs/bc48/policy.pt ]; then
  echo "[$(date -Is)] behaviour cloning started (48 games)" >> "$STATUS"
  (cd train && ../.venv/bin/python -m slop_train.bc --episodes 48 --epochs 12 --seed 11 --out ../runs/bc48) \
      >> runs/bc48.log 2>&1 || { echo "[$(date -Is)] BC failed, see runs/bc48.log" >> "$STATUS"; exit 1; }
  echo "[$(date -Is)] behaviour cloning finished" >> "$STATUS"
fi
exec tools/train/run_chain.sh runs/ppo_b train/configs/ppo_heur.json runs/bc48/policy.pt 3000
