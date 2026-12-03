#!/usr/bin/env bash
# Finish the trimmed turn phase after the running turn-safe vs RUNS match.
cd ~/Workspace/heads-up-poker-ai-engine/repo/cfr
while kill -0 1628848 2>/dev/null; do sleep 30; done
PANEL_PHASES=none ./panel.sh >/dev/null 2>&1   # no-op; keeps the env sourced the same way
source ./box_env.sh
S=$HU_HOME/evals/panel
for args in "table" "turn-safe --live turn"; do
  set -- $args
  tag=$1; shift
  ./target/release/hu eval --run v1c --vs maniac,minbet --deals 2000 --stacks 200bb --save "$S" --tag "$tag" "$@" 2>&1 | grep " vs "
done
echo "=== panel done"
