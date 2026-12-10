#!/usr/bin/env bash
# Phase 2b, end to end, SEQUENTIALLY: one stage at a time, and NOTHING runs beside the training.
# Every stage is its own python process, so a stage that dies cannot take the others with it, and
# a stage can be re-run on its own afterwards. Stage d, which runs only after both trainings are
# finished, is parallel over its seeds inside that one process (see below).
#
#   a   train G10: the G9 configuration + domain randomization, from scratch, 30M steps,
#       a checkpoint every ~2M, then the periodic evaluations (nominal / d=1 / k_end=0.7)
#   b   train G11: the same configuration warm-started from the G9 20M checkpoint, 10M steps,
#       then the same periodic evaluations
#   c   the final 12-cell grid (delay x k_end, d=2 included) for G10, G11 AND G9, 50 worlds a cell
#       (G9 comes in through `--extra`, which defaults to rl.phase2b.EXTRA_DEFAULT, so all three
#       policies and both MPC variants are the same 12 cells, measured the same way, in one folder)
#   d   the MPC on the same grid, default weights and rpy_weight_scale=30, 50 seeds a cell,
#       parallel over the seeds (WORKERS processes) and with --t_end=lap: the ramp reaches k_end at
#       the end of the MPC's own measured nominal lap, which is the rule every controller uses here
#   e   summary.csv over everything above
#
# START (detached, survives the terminal closing; writes into results/ppo2b_<ts>/ unless a folder
# is given as $1):
#
#   cd ~/repos/lsy_drone_racing/project && setsid nohup bash rl/run_phase2b.sh > /dev/null 2>&1 &
#
# WATCH:
#
#   tail -f ~/repos/lsy_drone_racing/project/results/ppo2b_*/run.log
#   cd ~/repos/lsy_drone_racing/project && env -u PYTHONPATH pixi run -e tests --frozen \
#       python -m rl.phase2b status --out_dir=results/ppo2b_<ts>
#
# A subset of the stages can be asked for as $2, e.g. `bash rl/run_phase2b.sh <dir> de`.
# The acados solver prints "QP solver returned error status 3" on every infeasible step of
# stage d; that is the MPC failing under the perturbation, not the script failing.

set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="$(dirname "$HERE")"
cd "$PROJECT" || exit 1

OUT="${1:-results/ppo2b_$(date +%Y%m%d_%H%M%S)}"
STAGES="${2:-abcde}"
# Stage d is the only parallel stage, and it runs strictly after the training: one core is left
# for everything else. Stages a-c stay single-process.
WORKERS="${WORKERS:-$(( $(nproc) - 1 ))}"
mkdir -p "$OUT"
LOG="$OUT/run.log"
STATUS="$OUT/stages.txt"

PY=(env -u PYTHONPATH pixi run -e tests --frozen python -m rl.phase2b)

{
  echo "================================================================================"
  echo "phase 2b | out_dir=$OUT | stages=$STAGES | workers(stage d)=$WORKERS | pid=$$"
  echo "started  $(date '+%Y-%m-%d %H:%M:%S') | host=$(uname -n) | load=$(cat /proc/loadavg)"
  echo "================================================================================"

  for i in $(seq 1 ${#STAGES}); do
    stage="${STAGES:i-1:1}"
    args=()
    case "$stage" in
      a) args=(train_and_evaluate --name=G10 --out_dir="$OUT") ;;
      b) args=(train_and_evaluate --name=G11 --out_dir="$OUT") ;;
      c) args=(final_policies --out_dir="$OUT") ;;
      d) args=(final_mpc --out_dir="$OUT" --t_end=lap --workers="$WORKERS") ;;
      e) args=(summary --out_dir="$OUT") ;;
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
