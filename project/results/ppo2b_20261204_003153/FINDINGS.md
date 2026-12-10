# Phase 2b: PPO with domain randomization (set up 2026-12-04, run 2026-12-10)

This folder is the output directory of `rl/run_phase2b.sh`. Sections 1-6 were written **before**
the run, so that what was decided in advance stays separable from what the numbers then said;
they have not been edited since. Everything under "## Results" was written after the run
finished, from `stages.txt`, `summary.csv` and the five `grid_*/` folders, on 2026-12-10.

Phase 2a (`results/ppo2a_robust_20261203_185643/FINDINGS.md`) measured G9, which was trained with
`perturb=None`: nominally 50/50 laps, but 3/50 at d=1 and 0/50 at k_end=0.7 with the ramp fitted to
its own 5.25 s lap. The hypothesis it left open was that training *with* the perturbation would
recover those cells. This phase tested it, and the answer is yes: see "Conclusions", point 1.

## 1. What domain randomization means here

`rl.vec_perturb.VecThrustDegradeDelay` now draws all three quantities **per episode and per
world**, independently of each other and of the other worlds, at `reset()` and again at each
world's autoreset:

| quantity | distribution | note |
|---|---|---|
| `d` (command delay) | uniform over {0, 1, 2} env steps | `delay_range=(0, 2)`, inclusive |
| `k_end` (thrust scale at the end of the ramp) | `U(0.6, 1.0)` | |
| `T_end` (ramp duration) | `U(4, 8)` s | new: was one fixed value for the whole run |

`k(t) = 1 + (k_end - 1) * min(t / T_end, 1)`, with `t` that world's own time since its last reset,
then constant at `k_end`. The order is unchanged from `project/wrapper.py`: delay, then the thrust
scale, then the clip to the action bounds. The perturbation is on the **command**, never on the
plant, and the observation still carries the raw policy action, so the policy cannot read `k(t)` or
`d` off its own last action (decision 8 of the original brief).

`DR` in `rl/vec_perturb.py` is that table as a dict. `rl.ppo.Args.dr` is **False by default** and
`perturb_of` then returns `None`, i.e. no wrapper is built at all: G1-G9 reproduce unchanged, which
a test asserts twice over (`test_a_run_without_dr_is_reproducible_step_for_step` compares two runs
step for step, `test_the_dr_flag_is_what_puts_the_wrapper_in_the_training_stack` checks the stack).

## 2. The ramp is not synchronized with the lap, and that is accepted

**With `init_mode="segments"` (G6-G11) the k(t) ramp is not aligned with a lap.** Three separate
reasons, all of them deliberate:

1. **The ramp starts at the episode's reset, not at the start line.** 75% of training episodes
   start part-way along the track (`p_nominal=0.25`), so such an episode sees k falling from 1.0
   while the drone is already at, say, gate 3. A nominal lap sees the ramp from the pad. The policy
   therefore meets "k = 0.8 near gate 3" both as "a lap that has been degrading for 3 s" and as "an
   episode that began 1 s ago at gate 3 with a short `T_end`". It cannot tell which.
2. **`T_end ~ U(4, 8) s` is not the lap time.** G9 laps in 5.25 s. An episode with `T_end = 4 s`
   reaches `k_end` before the lap is over and then flies at a constant degraded thrust; one with
   `T_end = 8 s` only ever gets ~2/3 of the way down the ramp. Both are in the training
   distribution on purpose: a single `T_end` tied to the lap time would teach the policy one
   degradation *rate*, and the phase-2a `T_end` discussion is exactly about how much that one
   choice decides.
3. **A segment episode is shorter than a lap**, so it samples a shorter piece of the ramp.

The consequence to keep in mind when reading the results: during training, "time since reset" is
not "time since the start line", so the policy is not being taught a schedule it could clock
against the track. That is the intent - it should be robust to a thrust loss it cannot time - but
it does mean the training distribution of (position on track, k) is **not** the one the final
evaluation applies, where every episode starts on the pad and `T_end` is the policy's own nominal
lap time. The final evaluation is therefore still an out-of-distribution test in that one respect,
and any gain it shows is not an artifact of having trained on exactly that schedule.

## 3. The evaluation grid and `T_end`

The grid is the 12 cells of phase 2a's `mpc_grid`, which are the MPC's own `expB` cells, so the
policy rows and the MPC rows line up: `d` in {0, 1, 2} x `k_end` in {1.0, 0.85, 0.7, 0.55}, 50
trials per cell. d=2 is in it for every `k_end` (the phase-2a *sweep* only had d=2 at `k_end=1`).

**One rule for every controller (changed 2026-12-10, before the run): the ramp reaches `k_end` at
the end of that controller's OWN measured nominal lap.** Concretely:

* the nominal cell (d=0, k_end=1.0) of each grid runs FIRST, and its mean lap time becomes the
  `T_end` of every ramp cell of that grid. It is re-measured per policy, per intermediate
  checkpoint and per MPC variant; nothing is hard-coded. G9's 5.3 s and the MPC's 17.12 s remain
  in the code only as the fallback for a grid whose nominal cell completes no lap at all;
* **for the record: every MPC evaluation of rounds 3 and 4 ran at `T_end = T_traj = 18.75 s`**,
  which is `wrapper.py`'s documented requirement (the ramp must be the reference duration of the
  experiment) and what `expB` and `expF` therefore contain. Because the MPC's lap ends at 17.12 s
  = 91.3% of that ramp, a cell labelled `k_end = 0.7` had only degraded it to
  `1 - 0.3 x 0.913 = 0.726` by the finish. Stage d now runs the MPC at `--t_end=lap`, i.e.
  `T_end = 17.12 s`, so that its `k_end = 0.7` really is 0.70 at the finish, as it is for a
  policy on its own lap. The old reading is still reachable with `--t_end=traj`, and the two must
  not be mixed in one table: the rounds 3-4 numbers are the `traj` reading, the stage-d numbers
  the `lap` one;
* a cell with `k_end = 1.0` has no ramp at all, so its `t_end_mode` is `n/a`.

**G9 is on this grid too** (changed 2026-12-10): stage c evaluates G10, G11 **and** G9, the last
through `final_policies(extra=...)`, which defaults to G9's checkpoint. Phase 2a had already
measured G9 on these 12 cells at the same n=50, but in a different folder and before the thrust
distribution columns existed, and its `T_end` was the rounded 5.3 s rather than its re-measured
lap. Re-running it costs ~1 minute and makes G9, G10, G11, `mpc_default` and `mpc_rpy30` five
columns of 12 identical cells, measured by the same code in one folder.

## 4. Thrust demand: the distribution and the dwell, not the max

Every episode records the thrust the controller **asks for** (the command at index 3, before
`k(t)` and before the clip). `rl.robust.thrust_metrics` is the single definition, used for both
controllers.

**The max and the margin `0.8 / max` were dropped as the headline (changed 2026-12-10): they do
not discriminate.** The MPC commands 0.79999960 N and G9 commands 0.7938 N, so both saturate the
ceiling and both margins read 1.00. (The phase-2a figure of 0.446 N, margin x1.79, is the thrust
the *reference trajectory* requires - diagnosis G - not what the solver commands. Any
"margin = 0.8/max" column in the final report would read 1.00 for every controller.) The two
columns are kept in the CSVs for continuity with the earlier rounds, and the reported metrics are
now, per controller and per cell:

| column | definition |
|---|---|
| `thrust_p50`, `thrust_p90`, `thrust_p99` | percentiles of the commanded thrust, over the POOLED steps of all 50 episodes of the cell |
| `thrust_above_hi_pct` | % of steps strictly above `THRUST_HI = 0.64 N` (80% of the ceiling) |
| `thrust_sat_pct` | % of steps at or above `THRUST_SAT = 0.79 N`, i.e. effectively saturated |
| `thrust_sat_run_max_ms` | the longest UNINTERRUPTED stretch at or above 0.79 N, in ms, over the episodes of the cell |

The last one is the one the share cannot replace: 2% of steps at the ceiling spread over a lap
leaves instantaneous reserve, 2% in one block does not. The percentiles are pooled over the raw
steps and never averaged from per-episode percentiles (an average of percentiles is not a
percentile); the raw traces are kept per grid in `thrust_traces.npz`, so the cell statistics can
be recomputed without re-flying anything. The aggregation is weighted by commanded steps for the
means and the two shares, and is the worst episode for the max and the longest run.

A 4-world smoke run of G9 over the whole grid (`results/_probe_stagec`, 2026-12-10) shows the new
columns separate what the max could not: at d=0, k=1 G9 sits at p50 0.507 / p90 0.771 / p99 0.788
with 34.4% of steps above 0.64 N but only 0.6% at the ceiling and a longest saturated stretch of
60 ms, while at d=0, k_end=0.7 the same policy runs at p50 0.609, 47.0% above 0.64 N, 7.3% at the
ceiling and **320 ms** of unbroken saturation - it is pinned against the limit for a sixth of its
lap. The MPC's figure to compare against (0.8% of steps above 0.64 N at n=1) comes with stage d.

## 5. Stages, and the cost of each

| stage | what | estimate | basis |
|---|---|---|---|
| a | G10: G9 + DR from scratch, 30M steps, checkpoint every ~2M, then 8 evaluation points | 75-90 min | G9's 20M run did 19 996 672 steps in 2578.6 s = 7757 steps/s; a 6-update run at full scale measured 8000-10 000 steps/s with and without DR, i.e. the wrapper's cost is inside the noise |
| b | G11: G9 + DR warm-started from G9-20M (actor, critic, `actor_logstd`), 10M steps, 3 evaluation points | 25-35 min | the same rate |
| c | the 12-cell grid for G10, G11 and G9, 50 worlds a cell | 4-6 min | 12 cells at 8 worlds took 24.5 s including ~8 s of start-up; a 4-world pass over all 12 cells took 21 s; phase 2a's 17 scenarios at 50 worlds took ~55 s. Three policies now, not two |
| d | the MPC on the same grid, default and `rpy_weight_scale=30`, 50 seeds a cell, **7 processes** | 40-55 min | measured 2026-12-10: 42 episodes / 21 920 steps in 83.7 s with 7 workers = **3.82 ms per step**, against 7.25 ms per step serial (speedup **1.9x**). expB's per-cell step counts scaled to 50 seeds give ~231k steps for the default and ~400-500k for the retune, i.e. ~630-730k steps -> 40-46 min, plus the per-worker warm-up and the uncertainty in the retune's never-measured d=2 column |
| e | `summary.csv` | seconds | |
| | **total** | **~2.5-3.2 h** (was 3-4.5 h) | |

One evaluation point is a 20-seed nominal evaluation (23.5 s for G9, up to ~80 s for a policy
whose episodes time out) plus two 20-world rollouts.

Filled in from `stages.txt` when the run finishes.

## 6. Stage d is parallel over the seeds, and it returns the serial rows exactly

Stage d is the only expensive stage that is not training, and it runs strictly after both
trainings, so it may use the machine: `workers = cores - 1 = 7` processes, one (cell, seed)
episode each. **Nothing runs beside the training** - stages stay sequential and a-c stay
single-process.

What makes this safe, and what had to be arranged for it:

* `my_mpc.create_ocp_solver` generates and builds `c_generated_code/` **relative to the working
  directory**, on every controller construction. Two processes sharing a directory would overwrite
  each other's build halfway through, so every worker gets its own directory
  (`<grid>/_workers/SpawnPoolWorker-N/`, named after the pool slot so a re-run reuses the build);
* spawn, not fork, because the parent has jax, torch and acados loaded;
* `imap` keeps the results in task order, so `episodes.csv` is written in the serial order
  whatever the worker count, and the nominal cell still runs first and alone - its lap time is
  what the other 11 cells need for `T_end`.

**The check (`rl.phase2b mpc_parity`, 2026-12-10, in `mpc_parity/`): 4 seeds x 2 cells
(`d0_k1`, the cell that sets `T_end`, and the ramp cell `d1_k0.7`), run serially and with 7
workers. Every value of `episodes.csv` and of `conditions.csv` is identical - 0 differing values
out of 8 rows x ~30 columns - except `wall_s`, the measured wall time of the episode, which is the
one column that may differ (`PARITY_IGNORED`).** 212 unit tests pass (was 194); the new ones cover
the metric definitions, the measured-lap rule, the cell order and the restriction to named cells.

### What the measurement says about the worker count

| workers | 42 episodes, 21 920 steps | per step |
|---|---|---|
| 1 (serial) | ~158 s (from the per-cell serial means) | 7.25 ms |
| 4 | 84.9 s | 3.87 ms |
| 7 | 83.7 s | 3.82 ms |

Two things it is NOT: the acados build (a controller construction costs 1.15 s whether
`c_generated_code/` is already there or the directory is empty - `results/_probe_acados`), and the
one-thread-per-worker environment the pool sets (`OMP/MKL/OPENBLAS_NUM_THREADS=1` plus a
single-threaded `XLA_FLAGS`): a serial run under exactly that environment is as fast as one
without it, 3.4/1.5/2.8 s against 3.4/1.6/2.9 s per episode (`results/_probe_1thread`).

**4 and 7 workers are the same speed**, because this machine has 4 physical cores and 8 threads
(i5-1135G7), and the per-episode wall time grows from 2.6 s to 8.5 s under 7-way load - the
throughput saturates at the physical cores. 7 workers hold ~7.3 GB (1.04 GB each, measured), 4
hold ~4.2 GB; both fit in the 11 GB free. The default is left at `cores - 1 = 7` as asked, since
it is not slower; `WORKERS=4 bash rl/run_phase2b.sh ...` gets the same wall time for 3 GB less.
The ceiling is 1.9x, not 7x, and that is the honest expectation for stage d.

## Results

The subsections below are named after what they hold - the grid, thrust, the
conclusions. They are NOT the paper's research questions R1-R3, which are referred to by
those names elsewhere in this file ("the R1 table") and are a different numbering.

### Outcome 2026-12-10 13:37:56: all five stages OK in 1 h 59 min

The run finished with no failed stage, 26 minutes inside the lower end of the estimate.
`stages.txt`, against what was predicted above:

| stage | measured | predicted | what it produced |
|---|---|---|---|
| a | 3 869 s (64.5 min) | 13:05-13:15 | G10, 30M steps with DR, 8 evaluation points |
| b | 1 302 s (21.7 min) | 13:35-13:50 | G11, 10M warm-started, 3 points |
| c | 107 s (1.8 min) | 13:40-13:56 | the 12-cell grid for G10, G11 and G9 |
| d | **1 859 s (31.0 min)** | 14:25-14:50, i.e. 40-55 min | `mpc_default` 807 s + `mpc_rpy30` 1 050 s, 7 workers |
| e | 3 s | +seconds | `summary.csv`, 93 rows |

Stage d came in at 31 min against the 40-55 min predicted from the 1.9x measurement, so the
parallel estimate was conservative, not optimistic. Nothing else ran on the machine throughout.

#### The `T_end` rule, as measured

Every grid measured its own nominal lap first and imposed it on its 11 ramp cells
(`t_end_mode: lap` in all five `meta.json`):

| controller | measured nominal lap = `T_end` | nominal lap, 50 trials |
|---|---|---|
| `G9` | 5.2712 s | 5.27 +- 0.20 s |
| `G10` | 6.1756 s | 6.18 +- 0.03 s |
| `G11` | 5.4924 s | 5.49 +- 0.04 s |
| `mpc_default` | 17.125 s | 17.12 +- 0.03 s |
| `mpc_rpy30` | 17.1212 s | 17.12 +- 0.02 s |

The `T_end` field of a `k_end = 1.0` row shows the fallback constant, not a value in use: that
cell has no ramp (`t_end_mode: n/a`). The two MPC variants landed 4 ms apart, so the stage-d
cells are comparable to each other as well as to the policies.

#### The grid: successes out of 50 per cell, Wilson 95%

**G9**

| d \ k_end | 1 | 0.85 | 0.7 | 0.55 |
|---|---|---|---|---|
| **0** | 50/50 [0.93, 1.00] | 49/50 [0.90, 1.00] | 0/50 [0.00, 0.07] | 0/50 [0.00, 0.07] |
| **1** | 3/50 [0.02, 0.16] | 0/50 [0.00, 0.07] | 0/50 [0.00, 0.07] | 0/50 [0.00, 0.07] |
| **2** | 0/50 [0.00, 0.07] | 0/50 [0.00, 0.07] | 0/50 [0.00, 0.07] | 0/50 [0.00, 0.07] |

**G10**

| d \ k_end | 1 | 0.85 | 0.7 | 0.55 |
|---|---|---|---|---|
| **0** | 50/50 [0.93, 1.00] | 50/50 [0.93, 1.00] | 50/50 [0.93, 1.00] | 0/50 [0.00, 0.07] |
| **1** | 50/50 [0.93, 1.00] | 50/50 [0.93, 1.00] | 50/50 [0.93, 1.00] | 0/50 [0.00, 0.07] |
| **2** | 48/50 [0.87, 0.99] | 50/50 [0.93, 1.00] | 50/50 [0.93, 1.00] | 0/50 [0.00, 0.07] |

**G11**

| d \ k_end | 1 | 0.85 | 0.7 | 0.55 |
|---|---|---|---|---|
| **0** | 50/50 [0.93, 1.00] | 50/50 [0.93, 1.00] | 50/50 [0.93, 1.00] | 13/50 [0.16, 0.40] |
| **1** | 50/50 [0.93, 1.00] | 50/50 [0.93, 1.00] | 50/50 [0.93, 1.00] | 0/50 [0.00, 0.07] |
| **2** | 48/50 [0.87, 0.99] | 50/50 [0.93, 1.00] | 50/50 [0.93, 1.00] | 0/50 [0.00, 0.07] |

**mpc_default**

| d \ k_end | 1 | 0.85 | 0.7 | 0.55 |
|---|---|---|---|---|
| **0** | 48/50 [0.87, 0.99] | 46/50 [0.81, 0.97] | 49/50 [0.90, 1.00] | 0/50 [0.00, 0.07] |
| **1** | 0/50 [0.00, 0.07] | 1/50 [0.00, 0.10] | 1/50 [0.00, 0.10] | 0/50 [0.00, 0.07] |
| **2** | 0/50 [0.00, 0.07] | 0/50 [0.00, 0.07] | 0/50 [0.00, 0.07] | 0/50 [0.00, 0.07] |

**mpc_rpy30**

| d \ k_end | 1 | 0.85 | 0.7 | 0.55 |
|---|---|---|---|---|
| **0** | 50/50 [0.93, 1.00] | 50/50 [0.93, 1.00] | 50/50 [0.93, 1.00] | 50/50 [0.93, 1.00] |
| **1** | 46/50 [0.81, 0.97] | 46/50 [0.81, 0.97] | 46/50 [0.81, 0.97] | 0/50 [0.00, 0.07] |
| **2** | 0/50 [0.00, 0.07] | 0/50 [0.00, 0.07] | 0/50 [0.00, 0.07] | 0/50 [0.00, 0.07] |

Cells held at a rate of 0.90 or better, and the nominal lap:

| controller | cells >= 0.90 | nominal lap | where it breaks |
|---|---|---|---|
| `G9` | **2/12** | 5.27 s | any delay at all; `gate` misses |
| `G10` | **9/12** | 6.18 s | only `k_end = 0.55`, and there on `obstacle` |
| `G11` | **9/12** | 5.49 s | only `k_end = 0.55`, mostly on `gate` |
| `mpc_default` | **3/12** | 17.12 s | everything from d=1 upwards |
| `mpc_rpy30` | **7/12** | 17.12 s | the whole d=2 column, and `d1_k0.55` |

#### Thrust: the distribution, and what the dwell column buys

The nominal cell and two perturbed cells per controller, pooled over the 50 episodes of the cell:

| controller | cell | p50 | p90 | p99 | >0.64 N | >=0.79 N | longest run | rate |
|---|---|---|---|---|---|---|---|---|
| `G9` | `d0_k1` | 0.512 | 0.771 | 0.790 | 34.6% | 0.9% | **140 ms** | 50/50 |
| `G9` | `d2_k0.7` | 0.641 | 0.770 | 0.785 | 50.1% | 0.4% | **20 ms** | 0/50 |
| `G9` | `d2_k0.55` | 0.724 | 0.786 | 0.792 | 62.7% | 5.3% | **300 ms** | 0/50 |
| `G10` | `d0_k1` | 0.465 | 0.785 | 0.799 | 23.9% | 8.7% | **320 ms** | 50/50 |
| `G10` | `d2_k0.7` | 0.673 | 0.797 | 0.799 | 54.2% | 16.0% | **320 ms** | 50/50 |
| `G10` | `d2_k0.55` | 0.743 | 0.800 | 0.800 | 65.8% | 32.1% | **960 ms** | 0/50 |
| `G11` | `d0_k1` | 0.480 | 0.712 | 0.773 | 20.9% | 0.0% | **20 ms** | 50/50 |
| `G11` | `d2_k0.7` | 0.624 | 0.776 | 0.789 | 47.1% | 0.5% | **200 ms** | 50/50 |
| `G11` | `d2_k0.55` | 0.670 | 0.790 | 0.797 | 57.0% | 9.9% | **640 ms** | 0/50 |
| `mpc_default` | `d0_k1` | 0.464 | 0.493 | 0.587 | 0.8% | 0.1% | **20 ms** | 48/50 |
| `mpc_default` | `d2_k0.7` | 0.557 | 0.800 | 0.800 | 43.0% | 30.0% | **1620 ms** | 0/50 |
| `mpc_default` | `d2_k0.55` | 0.524 | 0.800 | 0.800 | 39.6% | 26.1% | **800 ms** | 0/50 |
| `mpc_rpy30` | `d0_k1` | 0.429 | 0.449 | 0.587 | 0.7% | 0.1% | **20 ms** | 50/50 |
| `mpc_rpy30` | `d2_k0.7` | 0.506 | 0.800 | 0.800 | 34.7% | 21.7% | **1100 ms** | 0/50 |
| `mpc_rpy30` | `d2_k0.55` | 0.507 | 0.800 | 0.800 | 33.9% | 22.0% | **680 ms** | 0/50 |

Three readings the dropped max/margin columns could not have given:

1. **Headroom predicts nothing.** The nominal MPC has by far the most of it - p90 = 0.493 N,
   0.75% of steps above 0.64 N - and it is the controller that collapses first, at d=1. G10 lives
   permanently against the ceiling (p90 = 0.785 N, 8.7% of steps saturated even in its nominal
   cell) and holds 9 of 12 cells. For a trained policy the ceiling is a working point; for the
   MPC, reaching it is a symptom.
2. **A long dwell is sufficient for collapse, but it is not necessary.** All **19** cells whose
   longest unbroken stretch at or above 0.79 N exceeds 600 ms have a success rate of 0.00 or 0.02,
   with no exception; the best anywhere above that threshold is 1/50, in `mpc_default`'s `d1_k0.85`
   and `d1_k0.7`. The best-performing cell that comes closest to the line from below,
   `mpc_rpy30 d0_k0.55`, holds 50/50 at exactly 600 ms. But 11 cells fail with a *short* dwell,
   ten of them G9's delay cells, so the converse does not hold and the dwell is a one-way test:
   sustained saturation means the cell is lost, silence from the dwell column means nothing.
3. **Saturation is not what kills G9.** At d=2, k=1 its longest saturated stretch is 20 ms and
   0.5% of its steps are saturated, and it still loses 50 of 50 episodes - every one of them a
   `gate` miss. That failure is tracking under delay, with nothing to do with the thrust limit,
   which is exactly what a max column reading 1.00 for all five controllers hid for four rounds.

The MPC's perturbed cells are the clearest case: a flat p90 = p99 = 0.800 N with runs of
760-1960 ms is the fingerprint of a solver that has lost the attitude and is commanding full
thrust continuously, not of an aggressive trajectory. In those cells `mpc_default` fails mostly
into the `floor` (38-43 of 50 at d=2), which is what full thrust with a lost attitude looks like.

#### Conclusions: what the numbers say

1. **The hypothesis holds: domain randomization recovers the delay cells.** This phase existed to
   test whether training *with* the perturbation recovers what G9 lost. It does, completely. G9
   goes from 50/50 nominal to **3/50 at d=1** and 0/50 at d=2; G10 and G11 hold **50/50 at d=1 at
   every `k_end` down to 0.7**, and 48/50 at d=2, k=1. The confidence intervals do not touch, so
   this is not sampling noise: [0.02, 0.16] against [0.93, 1.00].
2. **Phase 2a's G9 reproduced exactly, all 12 cells.** The re-run at the re-measured
   `T_end = 5.2712 s` returns cell for cell what phase 2a measured at the rounded 5.3 s: 50/50,
   49/50, 0, 0 on the d=0 row, 3/50 then zeros at d=1, zeros at d=2. The seeds are deterministic
   and the 0.6% change in `T_end` moved nothing, which is a cross-check on the whole new code
   path, thrust traces included.
3. **Phase 2a's conclusion 2 is now reversed.** It read: "on delay the retuned MPC beats the
   policy outright, 18/20 = 90% at d=1 against 3/50 = 6%". With domain randomization the
   comparison at d=1, k=1 is **G10 and G11 at 50/50 = 1.00 against `mpc_rpy30` at 46/50 = 0.92
   and `mpc_default` at 0/50**. The retuned MPC was beating an *unrandomized* policy, not PPO.
4. **G11 is the best controller the project has.** Same 9/12 cells as G10, but a 5.49 s lap
   against 6.18 s, from 10M warm-started steps instead of 30M - a third of the compute. The warm
   start bought back 0.69 s of the 0.90 s that the randomization cost (G9, unrandomized, laps in
   5.27 s), and gave up nothing for it: G11 also holds 13/50 at `d0_k0.55`, where G10 is at 0/50.
   `rl.ppo` with `init_from` G9's checkpoint and `dr=True` for 10M steps is the recipe to keep.
5. **Against the MPC on the same 12 cells: 9/12 and 3x the speed, against 7/12 and 3/12.**
   `mpc_rpy30` is clearly the better MPC (7/12 against 3/12) and is the only controller that holds
   `d0_k0.55` at 50/50, so high attitude weights really do buy ramp tolerance - but both variants
   lose the whole d=2 column, where both policies are at 48-50 of 50. The MPC's 17.12 s lap is the
   duration of its reference spline, not a speed it chose, so the 3x is a property of the design,
   not a tuning deficit.
6. **The cliff at `k_end = 0.55` is the edge of the training support, exactly.** Training drew
   `k_end` from `U(0.6, 1.0)` (section 1), so 0.7 is inside it and **0.55 is outside it** - and
   that is precisely where both policies go from 1.00 to 0.00. Delay, drawn over the full
   {0, 1, 2} in training, generalizes perfectly to d=2 in evaluation; the thrust scale does not
   extrapolate 0.05 below its support. The two policies also fail there in different ways: G10 by
   `obstacle`, 49-50 of 50, G11 by `gate`, 50 of 50 at d>=1 and 23 gate + 14 obstacle at d=0. For
   G10 it is also where the dwell goes to 800-960 ms.
7. **G10 needed nearly all of its 30M steps, and its curve is not monotone.** The 8 intermediate
   evaluation points (`G10/eval_progress.csv`, 20 trials each) read 0/20 in all three scenarios at
   4M, 8M, 12M and 16M; 11/20 nominal at 20M; 20/20 at 24M; then back to 12/20 at 28M; 20/20 at
   30M. Had the budget been 28M the run would have looked like a failure. G11, warm-started, was
   already at 20/20 in all three scenarios at its **first** checkpoint, 4M steps in, and never
   dropped below 19/20 after it - which is the second argument for the warm start, beside the lap
   time.

#### Still open

* **The critical `k_end` is bracketed but not located.** Both policies are at 1.00 for
  `k_end = 0.7` and 0.00 for 0.55 at d>=1, so the collapse is somewhere in between and the grid
  cannot say where. The obvious hypothesis is that it sits at the 0.6 edge of the training
  support; a sweep of `k_end` in {0.65, 0.60, 0.575} at d in {0, 1} would test that directly and
  costs about a minute per policy per cell in stage c. The matching question - whether widening
  the training range to `U(0.5, 1.0)` just moves the cliff down - is one 10M warm-started run.
* **The speed-robustness front** now has three usable points (G9 5.27 s / 2 cells, G11 5.49 s /
  9 cells, G10 6.18 s / 9 cells) and two MPC points, which is enough to plot but not enough to
  claim a frontier shape.
* **Nothing has been run on hardware**, and the delay model is still a fixed integer step count
  rather than a measured latency distribution.

### Status 2026-12-10 11:38:56: the run was started

`setsid nohup bash rl/run_phase2b.sh results/ppo2b_20261204_003153` started at **11:38:56 on
2026-12-10**, into this folder, with the four changes above in `bb9dc48`. Stage a (G10) was
training at ~6 900 steps/s two minutes in, i.e. the rate the estimate assumed (7 757 steps/s for
G9's 20M run). Expected per stage, from that rate:

| stage | expected end |
|---|---|
| a (G10, 30M + 8 evaluation points) | 13:05-13:15 |
| b (G11, 10M warm-started + 3 points) | 13:35-13:50 |
| c (the 12-cell grid for G10, G11, G9) | 13:40-13:56 |
| d (the MPC, both variants, 7 workers) | 14:25-14:50 |
| e (`summary.csv`) | +seconds |

Status: `python -m rl.phase2b status --out_dir=results/ppo2b_20261204_003153`; the live log is
`results/ppo2b_20261204_003153/run.log` and the per-stage outcome lands in `stages.txt`. Nothing
else ran on the machine while the training was running.

The section below is the pre-run state, kept because it says what the old CSVs settle on their
own, and because it is the record that nothing had been attempted before 2026-12-10.

### Status 2026-12-04 10:00: the run had NOT been executed

`rl/run_phase2b.sh` was never started. The evidence, so that this is not mistaken for a crash:

* this folder holds only `FINDINGS.md` - no `run.log`, no `stages.txt`, no `G10/`, no `G11/`,
  no grid folders and no `summary.csv`, and the launcher creates `run.log` as its first act;
* no process of the pipeline exists or existed (`pgrep` for `phase2b`, `run_phase2b`, `rl.ppo`);
* the machine booted at 2026-12-03 23:49 and this folder is stamped 00:32, i.e. the folder is the
  one made by hand before the hand-off, not output;
* **no errors in any log, because no stage ran.** There is nothing to diagnose and nothing to
  re-run: stage a has simply never been attempted.

Everything that depends on the run is therefore still open: the G10 and G11 columns of the R1
table, the training curves, and the whole speed-robustness front, whose critical-k sweep needs
G10 and G11 to exist. What *can* be said from data already on disk is below.

### What the existing CSVs already give (no new simulation)

The G9 column of the R1 table is complete and was measured in phase 2a: 50 trials in each of the
12 cells, `T_end = 5.3 s` (its own lap), in
`results/ppo2a_robust_20261203_185643/mpc_grid/scenarios.csv` - a folder named after the *grid*
it uses, not after the controller; its `meta.json` says `ckpt = G9`, `trained_with_perturbation:
false`.

The MPC columns exist only at **20 seeds and at `T_end = 18.75 s`**, from
`results/grid_20261113_021212/expB` (default) and `results/round4_20261113_152402/expF`
(`rpy_weight_scale=30`, and only for `d` in {0, 1} at `k_end = 1`). Those rows are **not
comparable with the G9 column**, for the reason section 3 gives: the MPC's ramp is spread over
18.75 s and its lap ends at 17.12 s, so a cell labelled `k_end = 0.7` degrades the MPC only to
`1 - 0.3 x 17.12/18.75 = 0.726` by the finish, while the same label takes G9 all the way to 0.70.
This is exactly what stage d at 50 seeds, and the common-`T_end` reading, are for. Reading the
two columns against each other before then would overstate the MPC's thrust robustness.

Thrust demand at the nominal point, from the logs that exist:

| controller | max thrust | share of steps > 0.64 N | margin 0.8 / max | source |
|---|---|---|---|---|
| G9 | 0.7938 N | 34.6% | x1.008 | phase 2a, n=50 |
| MPC default | 0.800000 N | 0.82% | x1.0000 | smoke run, n=1 |
| MPC `rpy=30` | 0.7999999 N | not measured at this threshold | x1.0000 | expF, n=20 |
| G10, G11 | - | - | - | needs stages a-c |

So **the margin does not separate the controllers**: both saturate the 0.8 N ceiling and both have
a margin of 1.00. Only the *share* of steps near the ceiling does (34.6% against 0.8%). Any
"margin = 0.8/max" column in the final report will read 1.00 for every controller and carry no
information; the phase-2a figure of x1.79 was the reference trajectory's requirement, not a
controller's command.

One number for the delay-as-distance reading is available without any simulation: the gate's
half inner opening is 0.225 m (`gate_size = (0.45, 0.45)` in `race_core.py`, and `gate_passed`
tests the drone's centre against it) and the drone's active collision geometry is a sphere of
radius 0.086 m (`col_sphere` in `crazyflow/drones/cf21B_500.xml`; the 0.07 m box has
`contype=0`). The lateral tolerance is therefore **0.225 - 0.086 = 0.139 m**, which a delay of
tau eats entirely at **v = 6.95 m/s for tau = 20 ms (d=1)** and **v = 3.48 m/s for tau = 40 ms
(d=2)**. The per-controller speeds that this must be compared against are not in the logs (no
velocity trace is recorded), so that comparison waits for a recording pass.

Filled in from `stages.txt` when the run finishes.
