#!/usr/bin/env bash
# When v1d's training finishes: quick table matches v1d vs v1c at the shorter
# depths, then serve all of v1d (replacing v1d-mix, which borrows v1c's 35bb
# and shorter), restarting the server only after 10 quiet minutes (no
# /api/act request), so no hand is cut off.
set -uo pipefail
cd ~/Workspace/heads-up-poker-ai-engine/repo/cfr
source ./box_env.sh
LOG=$HU_HOME/logs/train-v1d.log
t() { echo "[$(date +%T)] $*"; }
t "waiting for v1d's training to finish"
until grep -q "=== v1d: all depths done" "$LOG"; do
  if ! pgrep -f "train_all.sh v1d" >/dev/null; then
    grep -q "=== v1d: all depths done" "$LOG" && break
    t "training stopped without finishing; leaving the server alone"; exit 1
  fi
  sleep 60
done
for d in s200 s140 s100 s70 s50 s24 s12; do
  [ -f "$HU_HOME/strategies/v1d/$d/probs.u8" ] || { t "missing v1d/$d; leaving the server alone"; exit 1; }
done
t "training done; table matches v1d vs v1c at the shorter depths"
for st in 70bb 50bb 35bb 25bb 12bb 6bb; do
  ./target/release/hu eval --run v1d --vs run:v1c --deals 20000 --stacks $st --seed 2 --save "$HU_HOME/evals/v1d" --tag table 2>&1 | grep " vs "
done
t "waiting for 10 quiet minutes"
while [ $(( $(date +%s) - $(stat -c %Y "$HU_HOME/logs/decisions.jsonl") )) -lt 600 ]; do sleep 30; done
echo v1d > "$HU_HOME/current_run"
pm2 restart hu-engine >/dev/null
for i in $(seq 1 30); do sleep 2; curl -sf localhost:8790/api/health >/dev/null && break; done
curl -s localhost:8790/api/health; echo
t "=== now serving v1d"
