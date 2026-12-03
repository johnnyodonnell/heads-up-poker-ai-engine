#!/usr/bin/env bash
# v1d's 100bb checkpoint, table only (70bb trains meanwhile): LBR and table
# matches on the same seeds and deals as v1c's saved runs (evals/lbr, evals/round2).
set -uo pipefail
cd ~/Workspace/heads-up-poker-ai-engine/repo/cfr
source ./box_env.sh
HU=./target/release/hu
L=$HU_HOME/evals/lbr
S=$HU_HOME/evals/v1d
mkdir -p "$S"
t() { echo "[$(date +%T)] $*"; }
t "lbr flop/turn/river"; $HU lbr --run v1d --live off --deals 2000 --stacks full --seed 5 --save "$L" --tag v1d
t "lbr every street";    $HU lbr --run v1d --live off --streets 1234 --deals 2000 --stacks full --seed 5 --save "$L" --tag v1d
t "table vs v1c";        $HU eval --run v1d --vs run:v1c --deals 50000 --stacks full --seed 2 --save "$S" --tag table
t "table vs probes";     $HU eval --run v1d --vs station,maniac,nit,shover,minbet,overbet,random --deals 5000 --stacks full --seed 2 --save "$S" --tag table
t "=== checks done"
