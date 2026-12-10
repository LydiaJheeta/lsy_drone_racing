#!/usr/bin/env bash
# The G9 -> G11 chain at seeds 1 and 2, SEQUENTIALLY: one training run at a time, nothing beside
# it. Every stage is its own python process, so a stage that dies cannot take the others with it
# and can be re-run on its own afterwards.
#
#   a   G9  seed 1: phase 1c's cell, 20M steps, from scratch, no domain randomization
#   b   G11 seed 1: that G9 warm started for 10M steps with dr=True, k_end ~ U(0.6, 1.0)
#   c   G9  seed 2
#   d   G11 seed 2
#   e   the 12-cell grid (50 worlds a cell) for all four checkpoints, then seeds.csv: the
#       nominal lap and the grid of every run beside the seed-0 runs already on disk
#
# Each training stage also runs the periodic evaluations every ~4M steps (rl.phase2b.eval_progress:
# 20 seeds nominal through the single-env pipeline, plus d=1 and k_end=0.7 at 20 worlds).
#
# The EVALUATION seed stays 0 everywhere. Only the TRAINING seed changes, so the four new
# checkpoints are judged on exactly the 50 worlds the seed-0 runs were judged on.
#
# START (detached, survives the terminal closing; writes into results/ppo_seeds_<ts>/ unless a
# folder is given as $1):
#
#   cd ~/repos/lsy_drone_racing/project && setsid nohup bash rl/run_seeds.sh > /dev/null 2>&1 &
#
# WATCH:
#
#   tail -f ~/repos/lsy_drone_racing/project/results/ppo_seeds_*/run.log
#   cd ~/repos/lsy_drone_racing/project && env -u PYTHONPATH pixi run -e tests --frozen \
#       python -m rl.seeds status --out_dir=results/ppo_seeds_<ts>
#
# A subset of the stages can be asked for as $2, e.g. `bash rl/run_seeds.sh <dir> e`. Stage b
# needs stage a's checkpoint and stage d needs stage c's; asking for b without a fails loudly
# instead of warm starting from the wrong seed.

set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="$(dirname "$HERE")"
cd "$PROJECT" || exit 1

OUT="${1:-results/ppo_seeds_$(date +%Y%m%d_%H%M%S)}"
STAGES="${2:-abcde}"
mkdir -p "$OUT"
LOG="$OUT/run.log"
STATUS="$OUT/stages.txt"

PY=(env -u PYTHONPATH pixi run -e tests --frozen python -m rl.seeds)

{
  echo "================================================================================"
  echo "seed replication | out_dir=$OUT | stages=$STAGES | pid=$$"
  echo "started  $(date '+%Y-%m-%d %H:%M:%S') | host=$(uname -n) | load=$(cat /proc/loadavg)"
  echo "================================================================================"

  for i in $(seq 1 ${#STAGES}); do
    stage="${STAGES:i-1:1}"
    args=()
    case "$stage" in
      a) args=(train_one --out_dir="$OUT" --family=G9  --seed=1) ;;
      b) args=(train_one --out_dir="$OUT" --family=G11 --seed=1) ;;
      c) args=(train_one --out_dir="$OUT" --family=G9  --seed=2) ;;
      d) args=(train_one --out_dir="$OUT" --family=G11 --seed=2) ;;
      e) args=(main --out_dir="$OUT" --stages=e) ;;
    esac
    if [ ${#args[@]} -eq 0 ]; then
      echo "[skip] unknown stage '$stage'"
      continue
    fi
    echo
    echo "--------------------------------------------------------------------------------"
    echo "=== stage $stage  $(date '+%Y-%m-%d %H:%M:%S')  ->  ${args[*]}"
    echo "--------------------------------------------------------------------------------"
    t0=$SECONDS
    "${PY[@]}" "${args[@]}"
    code=$?
    dt=$((SECONDS - t0))
    if [ "$code" -eq 0 ]; then
      echo "=== stage $stage OK in ${dt}s"
      echo "$stage ok ${dt}s $(date '+%Y-%m-%d %H:%M:%S')" >> "$STATUS"
    else
      echo "=== stage $stage FAILED (exit $code) after ${dt}s -- continuing with the next stage"
      echo "$stage FAILED(exit $code) ${dt}s $(date '+%Y-%m-%d %H:%M:%S')" >> "$STATUS"
    fi
  done

  echo
  echo "================================================================================"
  echo "finished $(date '+%Y-%m-%d %H:%M:%S')"
  echo "stages:"
  cat "$STATUS" 2>/dev/null
  case "$OUT" in /*) echo "results:  $OUT" ;; *) echo "results:  $PROJECT/$OUT" ;; esac
  echo "================================================================================"
} >> "$LOG" 2>&1
