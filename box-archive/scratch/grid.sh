#!/usr/bin/env bash
# Grid of range-estimation hedges, scored on a Slumbot log (table-only calibration).
cd ~/Workspace/heads-up-poker-ai-engine/repo/cfr && source ./box_env.sh
LOG=$1
run() {
  out=$(./target/release/hu slumbot-diag --run v1c --street flop --log $LOG --hands 10000 --table-only $1 2>&1)
  f=$(echo "$out" | grep "^Flop start" | sed -E 's/.*score ([-+0-9.]+).*/\1/')
  t=$(echo "$out" | grep "^Turn start" | sed -E 's/.*score ([-+0-9.]+).*/\1/')
  r=$(echo "$out" | grep "^River start" | sed -E 's/.*score ([-+0-9.]+).*/\1/')
  rp=$(echo "$out" | grep "^River start" | sed -E 's/.*<0.1: *([0-9.]+)%  surprise ([-+0-9.]+).*range ~([0-9]+).*/pit<.1 \1% surprise \2 range \3/')
  printf "%-52s flop %s  turn %s  river %s  | river %s\n" "$1" "$f" "$t" "$r" "$rp"
}
export -f run; export LOG
for fl in 0 0.02 0.05 0.1 0.2; do for sz in "" "--opp-sizes"; do for te in 1 0.7 0.5 0.35; do for mx in 0 0.1 0.25; do
  echo "--opp-floor $fl $sz --opp-temper $te --opp-mix $mx"
done; done; done; done | xargs -P 18 -I{} bash -c 'run "{}"'
