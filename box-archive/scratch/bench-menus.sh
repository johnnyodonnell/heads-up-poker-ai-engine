#!/usr/bin/env bash
# Training speed of candidate menus at 100bb, same schedule (target 1B
# iterations, so rates compare at equal iteration counts); each run is
# stopped after 7 minutes and its files deleted. Session 2026-11-19.
set -u
cd ~/Workspace/heads-up-poker-ai-engine/repo/cfr && source ./box_env.sh
for m in ${MENUS:-lean cap wide wide-river}; do
  rm -rf $HU_HOME/runs/bench-$m $HU_HOME/strategies/bench-$m
  echo "=== menu $m"
  timeout 420 ./target/release/hu train --run bench-$m --abs a10k --stack 200 --menu $m --iters 1000000000 2>&1 | grep -E "decision nodes|%"
  rm -rf $HU_HOME/runs/bench-$m $HU_HOME/strategies/bench-$m
done
echo bench done
