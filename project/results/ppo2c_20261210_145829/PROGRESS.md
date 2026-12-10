# Phase 2c: progress note, written mid-run at 2026-12-10 16:45

> **Superseded by `FINDINGS.md` in this directory, written after the run finished at 18:04.**
> This file is kept as it was, as the record of what was known at 16:45 with stage d half done.
> Where the two disagree about what had been run, FINDINGS is the later and correct one.

The run started at 14:58:54 (`setsid nohup bash rl/run_phase2c.sh results/ppo2c_20261210_145829`)
and is **still going**. This file holds what is already measured, so the numbers survive
independently of the session that launched the run. It is not the FINDINGS file: that gets written
once stage e has produced `summary.csv`, `front.csv`, `k_at_finish.csv` and `front.png`/`front.pdf`.

## Where the run is

| stage | what | state |
|---|---|---|
| a | G12: 10M warm start from G11, DR with `k_end ~ U(0.45, 1.0)` | **ok, 1311 s** (15:20:20) |
| b | G12 on the full 12-cell grid, 50 seeds | **ok, 45 s** (15:21:05) |
| c | `k_end` in {0.5, 0.45} x d in {0,1,2} for G11, G12, MPC default, MPC rpy30 | **ok, 1258 s** (15:42:03) |
| d | the speed-robustness front: 3 policy k-curves + 8 MPC points | **running**: policies done, 4 of 8 MPC points done, `mpcT14_default` in progress |
| e | summary, front table, plot | not started |

Stage d began at 15:42. Four MPC points (T=18.75 default/rpy30, T=16 default/rpy30) took 55 min,
so the four remaining ones (T=14 default/rpy30, T=12 default/rpy30) should finish near 17:30, and
T=14/12 run shorter laps, so that is an upper bound rather than a midpoint.

To check without re-reading this file:

    tail -f results/ppo2c_20261210_145829/run.log
    cat  results/ppo2c_20261210_145829/stages.txt
    env -u PYTHONPATH pixi run -e tests --frozen python -m rl.phase2c status --out_dir=results/ppo2c_20261210_145829

If the runner has died before stage e, the stages are idempotent per directory: re-running
`bash rl/run_phase2c.sh results/ppo2c_20261210_145829` skips the grids that already hold a
complete `episodes.csv` and picks up where it stopped.

## Measured

### 1. The cliff is NOT the edge of the domain randomization. It is the hover floor.

G11 trained on `k_end ~ U(0.6, 1.0)` and collapsed at 0.55. G12 widened that to `U(0.45, 1.0)`,
which was the test: if the cliff is the training edge, it should move to about 0.45.

It did not move to 0.45. It moved to **between 0.55 and 0.5**, and stopped there:

| cell | G11 | G12 |
|---|---|---|
| d0, k=0.55 | 13/50 | **49/50** |
| d1, k=0.55 | 0/50 | **50/50** |
| d2, k=0.55 | 0/50 | **50/50** |
| d0, k=0.50 | 0/50 | **0/50** |
| d0, k=0.45 | 0/50 | **0/50** |

Widening the range bought the whole `k=0.55` column and nothing below it. `k=0.5` and `k=0.45`
are 0/50 in **every** cell of **every** controller measured so far: G11, G12, MPC default, MPC
rpy30, and MPC at T=18.75, 16, 14 (the k=0.5 point of each front curve). That is 0 successes out
of 1300+ episodes below k=0.55.

The arithmetic says why. Hover needs 0.4258 N, the ceiling is 0.8 N, so the command scale below
which maximum thrust cannot hold the drone up is `k = 0.4258 / 0.8 = 0.53225`.

* k = 0.55 -> 0.440 N available, 3.3% above hover. G12 flies it, 50/50.
* k = 0.50 -> 0.400 N available, 6.1% **below** hover. Nobody flies it, 0/50.

The cliff sits astride 0.532 with nothing in between, which is what a hard physical floor looks
like and not what a learned limit looks like.

### 2. k(t) at the end of the lap, for successful episodes with k_end < 0.55

**There are none.** Every episode with `k_end` in {0.5, 0.45} failed, for all four controllers, in
all three delay columns. The question as posed has an empty answer set, and that emptiness is the
answer to the question behind it: no controller survives below the hover floor, so none of them is
quietly finishing the lap before the ramp bites.

The nearest live case is `k_end = 0.55`, just above the floor. There the successful G12 laps run
6.48-6.58 s against `T_end = 6.365 s`, so `min(t/T_end, 1) = 1` and **k at the finish line is
exactly 0.55** (0.440 N) in every one of those 149 episodes. G12 flies the last half-second of
those laps with 3.3% of thrust margin over hover.

### 3. Does widening cost speed? Yes, 15.9%.

| | nominal lap | vs G11 |
|---|---|---|
| G11 (`k_end ~ U(0.6, 1.0)`) | 5.492 +- 0.038 s | - |
| G12 (`k_end ~ U(0.45, 1.0)`) | 6.365 +- 0.059 s | **+15.9%** |

For reference G9 (no DR) is 5.27 s and G10 is 6.18 s. G12 is now the slowest policy in the family.
The trade is legible: G12 buys the `k=0.55` column and the d2 column at the price of 0.87 s a lap.

### 4. G12's nominal cell is its worst cell: 21/50. More thrust authority makes it fail.

This is the one result that was not predicted, and it reproduces.

| d0 k=1 | d0 k=0.9 | d0 k=0.8 | d0 k=0.7 | d0 k=0.6 | d0 k=0.55 |
|---|---|---|---|---|---|
| **21/50** [0.29, 0.56] | 49/50 | 50/50 | 50/50 | 49/50 | 49/50 |

Meanwhile `d1 k=1` is 50/50 and `d2 k=1` is 48/50: a one-step command delay *fixes* the cell that
no perturbation at all breaks. Measured details of the 29 failures:

* every single one misses **gate 3 of 5** (`cause = gate`, `n_gates = 3`), none times out;
* their p99 command thrust is 0.789 N against 0.788 N for the 21 that succeed, i.e. both groups
  are pinned at the 0.8 N ceiling, so this is not a cell where failures run out of thrust;
* identical count, 21/50, in `grid_G12` and in `grid_G12_kcurve`, which are two separate
  evaluations of the same seeds, so it is deterministic and not a 50-seed fluke.

### 5. The front, so far (d=0 k-curves, 50 seeds per point)

Critical k = smallest `k_end` on the curve with rate >= 0.9.

| controller | nominal lap | k=1 | 0.9 | 0.8 | 0.7 | 0.6 | 0.5 | critical k | d1 k=1 |
|---|---|---|---|---|---|---|---|---|---|
| G9 | 5.27 s | 50/50 | 50/50 | 42/50 | 0/50 | 0/50 | 0/50 | **0.9** | 3/50 |
| G11 | 5.49 s | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 0/50 | **0.6** | 50/50 |
| G12 | 6.37 s | 21/50 | 49/50 | 50/50 | 50/50 | 49/50 | 0/50 | **0.6** | 50/50 |
| MPC T=18.75 default | 17.12 s | 48/50 | 48/50 | 50/50 | 49/50 | 48/50 | 0/50 | **0.6** | 0/50 |
| MPC T=18.75 rpy30 | 17.12 s | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 0/50 | **0.6** | 46/50 |
| MPC T=16 default | 14.63 s | 44/50 | 43/50 | 45/50 | 43/50 | 47/50 | 0/50 | **0.6** | 0/50 |
| MPC T=16 rpy30 | 14.63 s | 50/50 | 50/50 | 50/50 | 49/50 | 48/50 | 0/50 | **0.6** | 29/50 |
| MPC T=14 default | 12.80 s | 40/50 | partial | - | - | - | - | pending | pending |
| MPC T=14 rpy30, T=12 both | | | | | | | | **not yet run** | |

Two things to say about this table before the plot gets drawn.

**Critical k has collapsed as a discriminator.** Six of the seven finished controllers sit at 0.6,
because 0.6 is the lowest value on the curve that is above the hover floor and 0.5 is below it.
The y axis of the planned front plot therefore mostly measures "did this controller clear the
physical floor", which every controller except G9 does. The variable that actually separates them
is the delay column: 50/50, 50/50, 46/50, 29/50, 3/50, 0/50, 0/50 spans the full range. The second
panel of the plot (d=1 success with CI) is the informative one, and the write-up should lead with
it rather than with critical k.

**Two curves are not monotone**, which is why `critical_k_monotone` and `curve_monotone` were
recorded alongside the literal definition. G12 dips at k=1 (see item 4) and MPC T=16 default
wanders between 0.86 and 0.94 without a trend. For MPC T=16 default the literal critical k is 0.6
while the monotone reading is "none", because its nominal cell is already below 0.9. These are
different claims about the same curve and the plot must not silently pick one.

### 6. Consistency checks that passed

* G11's nominal cell here, 5.492 +- 0.038 s and 50/50, reproduces phase 2b's 5.4924 s to four
  digits, through the new `k_ends` code path.
* MPC default and rpy30 nominal cells reproduce 17.125 s / 48 of 50 and 17.121 s / 50 of 50.
* The four `k_end` values that phase 2b and the T=18.75 front curve share agree within one episode.

## Not measured, still open

* **Why G12 fails at k=1 is a hypothesis, not a result.** The natural reading is that `k_end = 1.0`
  has probability zero under `U(0.45, 1.0)`, so the policy has never flown with full authority and
  has learned to pre-compensate for a scale it now does not get, overshooting gate 3. That is
  consistent with everything above but is not tested. The cheap test is a G12 eval at
  `k_end = 0.99` and `0.95`: if the hypothesis holds, the rate should climb steeply off 1.0.
  A second, independent check is to train G13 on `U(0.45, 1.0]` with an atom at exactly 1.0.
* **The floor is inferred from a 0.53225 crossing, not from a trace.** The argument rests on
  arithmetic plus a 0/1300 boundary, which is strong, but no altitude or thrust trace below k=0.53
  has been examined to confirm the drone is simply sinking. The traces are in the `thrust_traces.npz`
  of each grid.
* **T=14 rpy30 and both T=12 points are not run yet**, so the front has a hole at its fast end,
  which is exactly the end the speed-robustness question is about.
* **Nothing has been run on hardware**, and the delay model is still a fixed integer step count
  rather than a measured latency distribution.
