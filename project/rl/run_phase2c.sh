#!/usr/bin/env bash
# Phase 2c, end to end, SEQUENTIALLY: one stage at a time, and NOTHING runs beside the training.
# Every stage is its own python process, so a stage that dies cannot take the others with it, and
# a stage can be re-run on its own afterwards. Stages c and d are parallel over the MPC seeds
# inside their one process, and both run strictly after the training of stage a.
#
#   a   train G12: G11's configuration with dr_k_end_range=(0.45, 1.0) - the ONE change - warm
#       started from G11's 10M checkpoint for another 10M steps, then the periodic evaluations
#   b   the 12-cell grid (delay x k_end) for G12, 50 worlds a cell, so its column slots straight
#       into phase 2b's table
#   c   the two extra k_end columns, 0.5 and 0.45, at d in {0, 1, 2}, for G11, G12 and both MPC
#       variants - the cells below the hover floor (0.8 * k < 0.4258 N at k < 0.53225)
#   d   the speed-robustness front: T_traj in {18.75, 16, 14, 12} x {default, rpy30} for the MPC
#       (a k_end curve at d=0 plus d=1 and d=2 at k_end=1, 8 cells each), and the same k_end
#       curve for G9, G11 and G12. The policies run first: they cost a minute, the MPC an hour
#   e   summary.csv, front.csv, k_at_finish.csv and front.png/front.pdf
#
# Every grid keeps phase 2b's rule: the nominal cell runs first and its measured mean lap time is
# the T_end of that grid's ramp cells, so a faster MPC gets a shorter ramp.
#
# START (detached, survives the terminal closing; writes into results/ppo2c_<ts>/ unless a folder
# is given as $1):
#
#   cd ~/repos/lsy_drone_racing/project && setsid nohup bash rl/run_phase2c.sh > /dev/null 2>&1 &
#
# WATCH:
#
#   tail -f ~/repos/lsy_drone_racing/project/results/ppo2c_*/run.log
#   cd ~/repos/lsy_drone_racing/project && env -u PYTHONPATH pixi run -e tests --frozen \
#       python -m rl.phase2c status --out_dir=results/ppo2c_<ts>
#
# A subset of the stages can be asked for as $2, e.g. `bash rl/run_phase2c.sh <dir> de`.
# The acados solver prints "QP solver returned error status 3" on every infeasible step of
# stages c and d; that is the MPC failing under the perturbation, not the script failing.

set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="$(dirname "$HERE")"
cd "$PROJECT" || exit 1

OUT="${1:-results/ppo2c_$(date +%Y%m%d_%H%M%S)}"
STAGES="${2:-abcde}"
# The MPC stages are the only parallel ones and they run strictly after the training: one core is
# left for everything else. 4 workers is the same wall time as 7 on this machine (4 physical
# cores) for ~3 GB less memory - see phase 2b's FINDINGS, section 6.
WORKERS="${WORKERS:-$(( $(nproc) - 1 ))}"
mkdir -p "$OUT"
LOG="$OUT/run.log"
STATUS="$OUT/stages.txt"

PY=(env -u PYTHONPATH pixi run -e tests --frozen python -m rl.phase2c)

{
  echo "================================================================================"
  echo "phase 2c | out_dir=$OUT | stages=$STAGES | workers(stages c,d)=$WORKERS | pid=$$"
  echo "started  $(date '+%Y-%m-%d %H:%M:%S') | host=$(uname -n) | load=$(cat /proc/loadavg)"
  echo "================================================================================"

  for i in $(seq 1 ${#STAGES}); do
    stage="${STAGES:i-1:1}"
    args=()
    case "$stage" in
      a) args=(train_g12 --out_dir="$OUT") ;;
      b) args=(grid_g12 --out_dir="$OUT") ;;
      c) args=(extra_k --out_dir="$OUT" --workers="$WORKERS") ;;
      d) args=(front --out_dir="$OUT" --workers="$WORKERS") ;;
      e) args=(report --out_dir="$OUT") ;;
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
