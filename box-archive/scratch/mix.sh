#!/usr/bin/env bash
cd ~/Workspace/heads-up-poker-ai-engine/repo/cfr && source ./box_env.sh
H=$HU_HOME/tmp/hu-mix
$H eval --run v1c --vs maniac,minbet --stacks 200bb --deals 2000 2>&1 | grep " vs " | sed "s/^/table /"
for M in 0 0.1 0.25; do
  $H eval --run v1c --live river --opp-mix $M --vs maniac,minbet --stacks 200bb --deals 2000 2>&1 | grep " vs " | sed "s/^/mix $M /"
  $H eval --run v1c --live river --opp-mix $M --vs run:v1c --stacks 200bb --deals 10000 2>&1 | grep " vs " | sed "s/^/mix $M /"
done
echo "=== mix done"
