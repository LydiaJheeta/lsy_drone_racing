# Phase 2b: PPO with domain randomization (set up 2026-12-04, not yet run)

This folder is the output directory of `rl/run_phase2b.sh`. At the time of writing it holds only
this file: the implementation and the decisions are recorded here **before** the run, so that what
was decided in advance is separable from what the numbers later say. Everything below the line
"## Results" is empty until the stages finish.

Phase 2a (`results/ppo2a_robust_20261203_185643/FINDINGS.md`) measured G9, which was trained with
`perturb=None`: nominally 50/50 laps, but 3/50 at d=1 and 0/50 at k_end=0.7 with the ramp fitted to
its own 5.25 s lap. The hypothesis it left open was that training *with* the perturbation would
recover those cells. This phase tests it.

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

* a **policy** cell uses `T_end` = that policy's own measured mean nominal lap time, re-measured
  per policy and per intermediate checkpoint instead of hard-coding G9's 5.3 s. This is phase 2a's
  `lap` reading, which that phase argued is the comparable stress;
* an **MPC** cell uses `T_end = T_traj = 18.75 s`, as every MPC round did and as `wrapper.py`
  requires. The MPC's measured lap time is 17.12 s, so it finishes at ~91% of the ramp - close
  enough to the whole drop to be comparable, unlike the policy at 28%;
* a cell with `k_end = 1.0` has no ramp at all, so its `t_end_mode` is `n/a`.

## 4. Thrust demand

Every episode records the thrust the controller **asks for** (the mapped command at index 3, before
`k(t)` and before the clip): `thrust_cmd_max`, `thrust_cmd_mean`, and the share of steps above
`THRUST_HI = 0.64 N` = 80% of the 0.8 N ceiling. `rl.robust.thrust_metrics` is the single
definition, used for both controllers.

A smoke run of the MPC path already shows that **the max will not discriminate**: the MPC commands
0.79999960 N, i.e. it also saturates the ceiling (consistent with the recorded fact that the
nominal MPC runs bang-bang). The phase-2a figure of 0.446 N is the thrust the *reference
trajectory* requires (diagnosis G), not what the solver commands. The share of steps above 0.64 N
is the metric that separates them: 0.8% for the MPC at d=0, k=1 against 34.5% for G9.

## 5. Stages, and the cost of each

| stage | what | estimate | basis |
|---|---|---|---|
| a | G10: G9 + DR from scratch, 30M steps, checkpoint every ~2M, then 8 evaluation points | 75-90 min | G9's 20M run did 19 996 672 steps in 2578.6 s = 7757 steps/s; a 6-update run at full scale measured 8000-10 000 steps/s with and without DR, i.e. the wrapper's cost is inside the noise |
| b | G11: G9 + DR warm-started from G9-20M (actor, critic, `actor_logstd`), 10M steps, 3 evaluation points | 25-35 min | the same rate |
| c | the 12-cell grid for G10 and G11, 50 worlds a cell | 2-4 min | 12 cells at 8 worlds took 24.5 s including ~8 s of start-up; phase 2a's 17 scenarios at 50 worlds took ~55 s |
| d | the MPC on the same grid, default and `rpy_weight_scale=30`, 50 seeds a cell | 60-120 min | 8.4 ms of wall time per MPC step (12 episodes, 4521 steps, 37.8 s), and expB's per-cell step counts scaled to 50 seeds give ~231k steps for the default (~32 min); the retune survives more cells, so it costs more (~400-500k steps) and its d=2 column has never been measured, which is where the uncertainty is |
| e | `summary.csv` | seconds | |
| | **total** | **~3-4.5 h** | |

One evaluation point is a 20-seed nominal evaluation (23.5 s for G9, up to ~80 s for a policy
whose episodes time out) plus two 20-world rollouts.

Filled in from `stages.txt` when the run finishes.

## Results

### Status 2026-12-04 10:00: the run has NOT been executed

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
