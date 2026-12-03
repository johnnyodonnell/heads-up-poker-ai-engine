#!/usr/bin/env bash
# Tighter paired LBR (every street, table only) for v1c and v1d at 100bb: 10,000 deals, seed 6.
set -uo pipefail
cd ~/Workspace/heads-up-poker-ai-engine/repo/cfr
source ./box_env.sh
L=$HU_HOME/evals/lbr
for r in v1c v1d; do
  echo "[$(date +%T)] $r"
  ./target/release/hu lbr --run $r --live off --streets 1234 --deals 10000 --stacks full --seed 6 --save "$L" --tag $r 2>&1 | grep -v "deals, [0-9]*s$"
done
python3 $HU_HOME/tmp/lbrcmp.py "$L/v1c--lbr1234--100bb-10000-6.lbr" "$L/v1d--lbr1234--100bb-10000-6.lbr"
echo "=== lbr done"
