#!/usr/bin/env bash
cd ~/Workspace/heads-up-poker-ai-engine/repo/cfr && source ./box_env.sh
H=$HU_HOME/tmp/hu-line
for L in 0.1 0.25 0.5; do
  $H eval --run v1c --live river --opp-line $L --vs maniac,minbet --stacks 200bb --deals 2000 2>&1 | grep " vs " | sed "s/^/line $L /"
  $H eval --run v1c --live river --opp-line $L --vs run:v1c --stacks 200bb --deals 10000 2>&1 | grep " vs " | sed "s/^/line $L /"
done
echo "=== line done"
