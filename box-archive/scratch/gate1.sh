#!/usr/bin/env bash
# Phase 1 gate: live river vs the table (v1c), then the probe bots.
cd ~/Workspace/heads-up-poker-ai-engine/repo/cfr && source ./box_env.sh
H=./target/release/hu
$H eval --run v1c --live river --vs run:v1c --stacks 200bb --deals 20000
$H eval --run v1c --live river --vs run:v1c --stacks full --deals 20000
$H eval --run v1c --live river --vs overbet,minbet,station,maniac --stacks 200bb --deals 10000
$H eval --run v1c --vs overbet,minbet,station,maniac --stacks 200bb --deals 10000
echo "=== gate1 done"
