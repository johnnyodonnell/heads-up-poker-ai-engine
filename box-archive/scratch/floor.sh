#!/usr/bin/env bash
cd ~/Workspace/heads-up-poker-ai-engine/repo/cfr && source ./box_env.sh
H=$HU_HOME/tmp/hu-floor
for F in 0.05 0.2; do
  $H eval --run v1c --live river --opp-floor $F --vs minbet,maniac --stacks 200bb --deals 10000 2>&1 | sed "s/^/floor $F /"
  $H eval --run v1c --live river --opp-floor $F --vs run:v1c --stacks 200bb --deals 20000 2>&1 | sed "s/^/floor $F /"
done
echo "=== floor done"
