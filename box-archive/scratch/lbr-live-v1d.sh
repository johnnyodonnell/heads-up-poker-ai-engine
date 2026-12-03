#!/usr/bin/env bash
# LBR against v1d with live turn (what the app serves), on the same deals as
# v1c's live-turn run (seed 5, 2,000 deals, LBR on the flop/turn/river).
# It yields to people playing: paused (SIGSTOP) while the server has had a
# request in the last 10 minutes, resumed after 10 quiet minutes.
set -uo pipefail
cd ~/Workspace/heads-up-poker-ai-engine/repo/cfr
source ./box_env.sh
D=$HU_HOME/logs/decisions.jsonl
L=$HU_HOME/evals/lbr
quiet() { [ $(( $(date +%s) - $(stat -c %Y "$D") )) -ge 600 ]; }
t() { echo "[$(date +%T)] $*"; }
until quiet; do sleep 30; done
t "start"
./target/release/hu lbr --run v1d --live turn --deals 2000 --stacks full --seed 5 --save "$L" --tag turn-v1d &
pid=$!
paused=0
while kill -0 $pid 2>/dev/null; do
  if quiet; then
    if [ $paused = 1 ]; then kill -CONT $pid; paused=0; t "resumed"; fi
  else
    if [ $paused = 0 ]; then kill -STOP $pid; paused=1; t "paused: someone is playing"; fi
  fi
  sleep 15
done
wait $pid; rc=$?
python3 $HU_HOME/tmp/lbrcmp.py "$L/turn--lbr234--100bb-2000-5.lbr" "$L/turn-v1d--lbr234--100bb-2000-5.lbr"
t "=== lbr done (exit $rc)"
