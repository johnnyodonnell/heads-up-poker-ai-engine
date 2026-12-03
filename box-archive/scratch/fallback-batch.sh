#!/usr/bin/env bash
# Fallback comparison batch (session 2026-11-19): old equity fallback vs range fallback.
set -u
cd ~/Workspace/heads-up-poker-ai-engine/repo/cfr && source ./box_env.sh
D=$HU_HOME/evals/fallback
mkdir -p $D
for fb in equity range; do
  ./target/release/hu lbr --run v1c --deals 10000 --stacks full --seed 6 --streets 1234 --fallback $fb --save $D --tag fb$fb
done
for fb in equity range; do
  ./target/release/hu eval --run v1c --fallback $fb --vs run:v1a,run:v1c,maniac,station,minbet,overbet,shover --deals 20000 --stacks full --seed 6 --save $D --tag fb$fb
done
for x in v1a v1c maniac station minbet overbet shover; do
  ./target/release/hu compare $D/fbequity--vs-${x/v1/run_v1}--100bb-20000-6.txt $D/fbrange--vs-${x/v1/run_v1}--100bb-20000-6.txt 2>&1 | tail -1
done
echo batch done
