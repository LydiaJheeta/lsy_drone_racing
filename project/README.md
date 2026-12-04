# project/ — attitude-MPC robustness experiments

Everything here lives outside the upstream repo code; nothing in `lsy_drone_racing/`, `scripts/`,
`config/` or `pixi.lock` is modified.

| File | Purpose |
|---|---|
| `common.py` | env creation (mirrors `scripts/sim.py:60-71`), seeded episode runner, failure diagnosis, `Tee` |
| `diagnose.py` | Step 0: N seeded runs per level, cause of every failure, reproducibility re-runs |
| `logger.py` | `EpisodeLogger`: per-step `.npz` (time, state, **applied** command, next gate) for SINDy |
| `wrapper.py` | `ThrustDegradeDelay`: thrust scaling k(t) + command delay |
| `my_mpc.py` | copy of `attitude_mpc.py` with a `T_traj` argument (default 18.75 s) |
| `run_eval.py` | Step 4: T_traj sweep, nominal vs. wrapped, paired seeds, tables + CSV |
| `round3.py` | Experiment C (delay x cost-weight scale) and D (T_traj x k_end), tables + CSV |
| `round4.py` | Experiment E (noise check), F (rpy vs thrust weights), diagnosis G (reference) |
| `bench_rl_env.py` | steps/s benchmark of the vectorized envs (`VecDroneRaceEnv`, `train_rl`'s stack, the PPO stack) on CPU with random actions |
| `rl/env.py` | `GateProgressRaceEnv`: subclass of `VecDroneRaceEnv` with the gate-progress reward, the 41-float observation and the 3-value action |
| `rl/vec_perturb.py` | `VecThrustDegradeDelay`: per-world command delay + thrust k(t), same semantics as `wrapper.py` |
| `rl/ppo.py` | PPO (core copied from `train_rl.py:557-757`), CSV metrics + `.pt` checkpoints, no wandb |
| `rl/eval_policy.py` | evaluates a checkpoint through the **same** single-env pipeline as the MPC evals |
| `rl/plot_progress.py` | training curves PNG from a run's `progress.csv` |
| `HANDOFF.md` | the brief this round of work was given (verbatim) |
| `config/att_level{0,1}.toml` | copies of `config/level{0,1}.toml` with `control_mode="attitude"`, `render=false` |
| `tests/` | one pytest module per module above |
| `results/` | every run writes to a NEW timestamped folder (`step0_<ts>/`, `eval_<ts>/`, ...) |

## Running

Run from `project/` — acados writes `c_generated_code/` into the working directory (git-ignored).

```bash
cd project
pixi run python diagnose.py --levels="[0,1]" --n_runs=20 --seed0=0     # Step 0
pixi run python run_eval.py                                            # Step 4 (sweep + final)
pixi run python grid.py --exp=A                                        # experiments A, B
pixi run python round3.py --exp=CD                                     # experiments C, D
pixi run python round4.py --exp=GEF                                    # diagnosis G, exp. E, F
pixi run python bench_rl_env.py --pipelines="[race_state,race_attitude]"   # env throughput
```

`--exp=CD` runs both round-3 experiments into one `results/round3_<ts>/` folder; `--exp=C` and
`--exp=D --out_dir=results/round3_<ts>` run them separately into the same folder; `round4.py`
takes any combination of `E`, `F` and `G` the same way and always runs G, then E, then F.

`bench_rl_env.py --pipelines="[train_rl]"` measures the env stack of
`lsy_drone_racing/control/train_rl.py` and needs the `tests` pixi env (`pixi run -e tests --frozen
python ...`), because torch/wandb are only in feature `rl`. See
`results/rlbench_20261113_151905/FINDINGS.md` for the survey of the RL pipeline, the measured
steps/s, and the two reasons `train_rl.py` does not run against crazyflow 0.4.0 as committed.

Tests (never install pytest in the default env; use the `tests` env, locked):

```bash
cd ~/repos/lsy_drone_racing
env -u PYTHONPATH pixi run -e tests --frozen pytest project/tests -q
```

`env -u PYTHONPATH` is needed on machines where a ROS 2 Humble setup script exports `PYTHONPATH`:
pytest otherwise auto-loads ROS's `launch_testing` plugin and crashes on `import lark`.

## Conventions and decisions

* **Attitude command layout is `[roll, pitch, yaw, thrust]`** — thrust is the **last** element
  (index 3) and is the *total* collective thrust in Newtons (4 x per-motor). Evidence:
  `crazyflow/control/mellinger/control.py:677-679` (`cmd[..., :3]`, `cmd[..., 3]`),
  `crazyflow/sim/sim.py:756` (clip of `cmd[..., -1]`), `race_core.py:246-249` (action-space bounds).
  The docstring of `Controller.compute_control` (`[thrust, roll, pitch, yaw]`) is wrong.
  Limits (cf21B_500): thrust in [0.0854, 0.8] N, angles in [-pi/2, pi/2] rad.
* **Success** = `n_gates_passed == 5`. The literal "and not terminated" cannot hold: the env disables
  the drone (-> `terminated=True`) as soon as all gates are passed (`race_core.py:861`).
* **Lap time = `steps / 50`.** `scripts/sim.py` reports `(steps - 1) / 50`, so its numbers are
  **0.02 s smaller** than ours for the same episode.
* **Seeds** are passed as `env.reset(seed=...)` (JAX key `jax.random.key(seed)`). The same seeds are
  used in every condition (paired comparison). Re-running a seed reproduces the episode exactly.
* **Failure causes.** `terminated` is replayed from the pre-step state with the command that was
  *applied* (after any wrapper) to recover the impact position (the env warps disabled drones to
  z=-1): `floor` (z below limit), `out_of_bounds`, else `gate`/`obstacle` (nearest object; the
  gate-vs-obstacle attribution is a geometric heuristic, the contact itself is the env's own check).
  The env **ignores floor contact** (`race_core.py:836-837`), so a crash to the floor never
  terminates: it ends as `timeout` / `trajectory_end`. We therefore log `min_z`, `min_z_airborne`
  (min z after first exceeding 0.15 m) and `final_z`, and report `fall` when a non-terminated
  failure ends below 5 cm or dips below 5 cm after take-off.
* **`T_end` is a REQUIRED keyword-only argument of the wrapper** (round 4). There is no default,
  so a wrong value cannot be passed silently and a misplaced positional argument cannot land in it
  either: both are a `TypeError`.
* **`T_end` is the `T_traj` of the experiment, not a constant.** k(t) falls linearly from 1.0 to
  `k_end` over `T_end` seconds of absolute time, so a fixed `T_end` (the old default of 18 s) meant
  a fast lap (small `T_traj`) ended before k had reached `k_end` and the condition label was a lie.
  `wrapper.set_params(T_end=...)` now exists, `run_eval.py` sets `T_end = T_traj` of each block
  unless `--T_end` is given, and `grid.py`/`round3.py` set it per block. Consequence: the earlier
  `grid_20261113_021212/expB` numbers at T_traj=16 were run with T_end=18 s, i.e. they never
  reached the stated `k_end`; experiment D supersedes them.
* **Cost weights: `my_mpc.py` takes three scale factors** (all default 1.0 = the original
  tuning). The LINEAR_LS cost penalises the commands only through the input block
  `R = u_weight_scale * diag(rpy_weight_scale * [1,1,1], thrust_weight_scale * 50)`
  (roll/pitch/yaw towards 0, thrust towards hover); there is **no** rate-of-change (du) term, so
  there is nothing else to scale. `u_weight_scale` keeps the original 1:1:1:50 ratio (experiment
  C); `rpy_weight_scale` and `thrust_weight_scale` break it so the two can be told apart
  (experiment F). All three are multiplicative.
* **acados gotcha: the generated solver library is dlopen-cached per path.** Every solver in a
  process is loaded from `c_generated_code/lib..._basic_example_mpc.so`; once that file has been
  opened, rebuilding it does not affect a solver created later in the same process, which silently
  keeps the FIRST build's cost matrix. Measured: before the fix, `u_weight_scale=30` reproduced the
  `u_weight_scale=1` trajectory step for step. `create_ocp_solver` therefore pushes `W` into each
  solver instance with `cost_set` after creating it. This never mattered before, because nothing
  but `T_traj` (a Python-side reference, not part of the OCP) used to change between episodes.
* **Gate geometry** (`common._ring_distance`, mirroring the env's own contact check): the opening
  is a square of half-width 0.2 m and the frame material reaches out to half-width 0.36 m, so an
  in-plane offset below 0.2 m goes through the opening. The `ring`/`clearance` numbers of
  `round4.py` are the distance of a point to that frame region: 0 means touching it. Gate ids in
  failure details and in these tables are **0-based** indices into the env's gate arrays.
* **Wrapper order of operations** for step n (t = n/50 s): delay -> thrust *= k(t) -> clip to the
  env's action bounds. While the delay buffer fills (n < d) the *first* command is repeated.
  k(t) falls linearly 1.0 -> `k_end` over `T_end` seconds of **absolute** time and is constant
  afterwards, so for fast laps (short `T_traj`) the drone only sees part of the drop.
* **Logger** sits *inside* the wrapper (directly on the base env) so it stores what the env received.
  `state[1:]` + `final_state` give x_{t+1}. Episodes that end by success (no termination yet) are
  flushed on the next `reset()`/`close()`.
* `my_mpc.py` rebuilds the acados solver every episode (as the original does). Reusing a solver would
  leak warm-start state between episodes and break paired reproducibility.

## PPO (phase 1)

Reinforcement-learning side of the comparison, in `rl/`. It shares nothing with
`lsy_drone_racing/control/train_rl.py` (that file trains a *trajectory-following* env and does not
run against crazyflow 0.4.0 anyway, see `results/rlbench_20261113_151905/FINDINGS.md`); only its
PPO core was copied.

Decisions fixed by the brief:

1. **Own PPO copy.** `rl/ppo.py` is `train_rl.py:557-757` (rollout, GAE, clipped surrogate, clipped
   value loss) with CSV logging and `.pt` checkpoints instead of wandb. `Args` keeps the
   `train_rl.py` hyperparameters, except `num_envs=256` and `num_steps=32`
   (-> `batch_size=8192`, `minibatch_size=1024`).
2. **Subclass, not a patch.** `rl/env.py:GateProgressRaceEnv` subclasses `VecDroneRaceEnv` and
   overrides only `reset`/`step`/the spaces. `race_core.py` is untouched; the subclass was enough
   because everything the reward needs (true gate poses, the pre-step drone position, the autoreset
   mask) is readable from `self.data` *before* `super().step()` runs.
3. **Perturbation on the command.** `rl/vec_perturb.py` scales the commanded thrust and delays the
   command, exactly like `wrapper.py`; the plant is never changed. It is **not** in the phase-1
   training stack (`perturb=None`).

Action (3 values, tanh): `[-1,1]^3 -> [roll, pitch, yaw=0, thrust]`, `roll/pitch = 0.5 * a` rad
(the MPC's limits), thrust linear into `[0.0854, 0.8] N`. Observation: 41 floats, see the
`rl/env.py` docstring for the exact layout and the fixed normalisation constants.

Reward (Song et al. style): `||g - p_{k-1}|| - ||g - p_k|| - 0.01*||omega||`, with `g` the **true**
centre of the target gate **at the start of the step**; `+10` when the lap is completed, `-10` on
any other termination, no terminal term on truncation, and exactly `0` on the autoreset dummy
transition.

```bash
cd project
# training (torch lives only in the `tests` env)
env -u PYTHONPATH pixi run -e tests --frozen python -m rl.ppo train --total_timesteps=2000000
# curves + evaluation of a checkpoint through the MPC eval pipeline (seeds 0-19)
env -u PYTHONPATH pixi run -e tests --frozen python -m rl.plot_progress --run=results/ppo_<ts>
env -u PYTHONPATH pixi run -e tests --frozen python -m rl.eval_policy evaluate \
    --ckpt=results/ppo_<ts>/ckpt_final.pt
# cost of the perturbation wrapper at N=256
env -u PYTHONPATH pixi run -e tests --frozen python bench_rl_env.py \
    --pipelines="[rl_train,rl_train_perturb]" --num_envs="[256]"
```

A training run writes `results/ppo_<ts>/`: `progress.csv` (one row per update: episode reward,
gates, outcome fractions, steps/s of the whole loop and of `env.step` alone, PPO diagnostics),
`meta.json` (arguments + machine load at start and end), `ckpt_*.pt`, `curves.png`.

### What terminates an episode (measured, see the report in `results/ppo_smoke_*/FINDINGS.md`)

`terminated` is `data.disabled_drones` (`race_core.py:747`), which `_disabled_drones`
(`race_core.py:856-866`) sets on: contact with a gate or an obstacle (floor contacts are masked out
at `:843`), `pos > [3, 3, 2.5]`, `pos < [-3, -3, 0]` **unless** the drone is within 2 cm in xy of
its take-off position, and completing the lap (`n_gates_passed >= 5`). `truncated` is
`steps >= 1500` (30 s).

So a crash into the floor **does** terminate the episode (`clip_floor_pos` pins z at -0.001, which
is below `pos_limit_low[2] = 0`), *except* directly over the take-off pad, where the drone rests at
z = -0.001 until the 1500-step truncation. That is the one case where the eval counts a failure
(`run_eval.failure_group` reclassifies it as `fall`) while the reward gives 0 instead of -10.

## PPO phase 1b: flags, extra logging, and the G1-G5 grid

The phase-1 smoke run passed no gate in 5 619 episodes (`results/ppo_smoke_20261113_155144/`).
Phase 1b adds the knobs needed to test why, without changing the phase-1 defaults: every flag below
defaults to the phase-1 behaviour, so `results/ppo_smoke_*` stays reproducible.

### Last action in the observation = the raw policy action

`VecAttitudeAction` now hands the policy's own output down to `GateProgressRaceEnv`
(`set_policy_action`) before mapping it, and that value (clipped to `[-1,1]`, nothing else) is what
slice 38:41 of the observation carries. Previously the observation held the **applied** command
inverse-mapped, which in phase 1 is identical but would leak `k(t)` and the delay `d` to the actor
once the perturbation is switched on (decision 8 of the brief). `tests/test_rl_env.py` asserts with
`k_end=0.7, d=1` that the slice is bit-identical to the unperturbed run while the rest of the
observation does diverge.

### New flags (`rl.ppo.Args`)

| flag | default | meaning |
|---|---|---|
| `gamma` | 0.94 | discount; 0.94 at 50 Hz is a 0.33 s horizon (`train_rl.py` value) |
| `ent_coef` | 0.007 | entropy bonus |
| `init_logstd` | `None` | `None` keeps the `train_rl.py` vector `[-1, -1, 1]` (thrust std `e^1 = 2.72`); a float sets every dimension |
| `gate_bonus` | 0.0 | extra reward per gate passed during a step, on non-terminating steps. **0.0 = the reward of Song et al.**; any other value is a deviation and has to be reported as one |

### New columns in `progress.csv`

`gates_max` (best `n_gates_passed` of the update), `policy_std` (mean `exp(logstd)`),
`frac_cause_gate`, `frac_cause_obstacle`, `frac_cause_floor`, `frac_cause_oob` next to the existing
`frac_success` / `frac_timeout`, and `entropy`, `approx_kl`, `clipfrac`, `explained_var` as before.

The cause of a *successful* episode and of a timeout is exact. The crash causes are a **heuristic**
(`rl.env.classify_termination`): the env warps a disabled drone to `(-1,-1,-1)` before building the
observation, so the position at which the episode ended is gone, and the classifier uses the
pre-step position advanced by one step of its velocity - limits first (`floor`, `out_of_bounds`),
then `gate` vs `obstacle` by whichever object is closer. The authoritative classification stays the
replay in `common.diagnose_termination`, which the eval uses.

`rl/plot_progress.py` draws 8 panels (reward, gates mean/max, success, termination causes, policy
std + entropy, explained variance, KL + clip fraction, steps/s).

### The grid

`rl/phase1b.py` runs the cells in order, each into its own folder, and evaluates the final
checkpoint through the MPC eval pipeline (deterministic, seeds 0-19):

| cell | setting |
|---|---|
| G1 | `gamma=0.99`, `ent_coef=0`, `init_logstd` as is |
| G2 | `gamma=0.99`, `ent_coef=0`, `init_logstd=-1.0` |
| G3 | `gamma=0.995`, `ent_coef=0`, `init_logstd=-1.0` |
| G4 | G2 + `gate_bonus=1.0` (**deviation from the paper's reward**) |
| G5 | G2 + `num_steps=64` (longer rollouts, `batch_size=16384`) |

```bash
cd project
env -u PYTHONPATH pixi run -e tests --frozen python -m rl.phase1b main \
    --exp=G1,G2,G3 --total_timesteps=4000000 --seeds=20
```

It writes `results/ppo1b_<ts>/<cell>/` (`progress.csv`, `meta.json`, `ckpt_*.pt`, `curves.png`,
`eval_final/`) plus `summary.csv` / `summary.json` with one row per cell: the tail-of-training
gates, the cause fractions, `policy_std`, steps/s, the eval result, and a `passes_gates` flag
(mean gates over the last 10 updates > 0.5, or any gate passed, or any eval success).

### Grid results, 2026-11-19 (`results/ppo1b_20261119_152627/`)

4M steps per cell, seed 0, N=256, level 0 nominal, eval of `ckpt_final.pt` deterministic over
seeds 0-19. Machine: 8 CPUs, no GPU, load 0.7-2.8 at the start of each run, nothing else of this
project running (the `other_jobs: ["grid"]` tag in `G1/meta.json` is a false positive: it matches
the `grid.log` file name in the launch command, not another job).

| cell | end of training (tail 10 updates) | causes (tail 10) | std end | explained var | steps/s | eval seeds 0-19 |
|---|---|---|---|---|---|---|
| G1 `gamma=0.99, ent=0` | gates 0.00 (max 1 ever, in 4 of 488 updates), reward +0.41, length 1458 | timeout 97% | 0.070 | 0.50 | 9 480 | 0/20, 18 timeouts at 30 s, 2 gate collisions at ~3.3 s |
| G2 `+ init_logstd=-1` | gates 0.00 (never), reward -11.87, length 1389 | floor 100% | 0.088 | 0.98 | 8 514 | 0/20, 14 floor, 6 timeouts, final z ~0.0 |
| G3 `gamma=0.995, init_logstd=-1` | gates 0.00 (max 1 ever, 4 updates), reward +0.50, length 1500 | timeout 100% | 0.035 | 0.97 | 9 359 | 0/20, 20 timeouts at 30.0 s, final z ~0.95 |

**No cell passes gates** by the criterion of the brief (mean `n_gates_passed` > 0.5 at the end of
training, or any completed lap): the single gate that G1 and G3 ever passed is one episode out of
~5 800 per run. `summary.csv` reports that criterion as `passes_gates` and keeps the weaker "a gate
was passed at least once" signal separately as `any_gate_passed`.

What the three runs converge to instead:

* with `ent_coef = 0` the policy std collapses (1.15 -> 0.03-0.09), i.e. the run ends almost
  deterministic, the opposite of the smoke run where `ent_coef = 0.007` drove the std up to ~1.26;
* G1 and G3 end up **hovering until the 30 s truncation** (episode length 1458/1500 steps, reward
  per episode ~+0.5): truncation carries no terminal term, so "fly up, stay put" is a local optimum
  worth ~0 while any attempt at the gate risks -10;
* G2 ends up **descending to the floor** at 28-30 s (every episode, final z ~0.0), i.e. it takes
  the -10 late rather than early;
* `explained_var` is 0.97-0.98 in G2/G3, so the critic fits those returns well - the failure is in
  what the objective rewards, not in value fitting.

#### G4 and G5 (step F of the brief: run when no cell of G1-G3 passes gates)

| cell | end of training (tail 10) | causes | std end | explained var | steps/s | eval |
|---|---|---|---|---|---|---|
| G4 = G2 + `gate_bonus=1.0` | gates 0.00 (never), reward -11.87, length 1389 | floor 100% | 0.088 | 0.98 | 9 234 | 0/20, 14 floor, 6 timeouts |
| G5 = G2 + `num_steps=64` (244 updates x 16384) | gates 0.00 (never), reward -0.41, length 1384 | gate 13%, timeout 87% | 0.064 | 0.20 | 10 349 | 0/20, 20 timeouts |

**G4 is bit-identical to G2**, and that is the result, not a bug: `gate_bonus` pays per gate passed,
the policy never passes one, so the term is always 0 and - same seed, same reward - the run
reproduces G2 exactly. Checked: `G4/meta.json` records `gate_bonus=1.0`, all 488 metric rows of the
two `progress.csv` agree, and the two final checkpoints hold identical weights. A bonus that only
pays after the behaviour appears cannot bootstrap the behaviour; a *potential-shaped* term (distance
or alignment to the gate plane) would be the thing to test instead.

So **none of G1-G5 passes gates**, and per step F of the brief no 20M-step run was started.

## PPO phase 1c: initialisation along the track, and the crash penalty

Phase 1b showed that with the nominal start the gate-progress reward never produces a single gate
pass in 4M steps. Phase 1c attacks the two things that reading blamed: the +10 is unreachable from
the pad, and the -10 makes trying expensive. New code: `init_mode`/`p_nominal` in `rl/env.py`
(spawn along the track), `crash_penalty` in the reward, the `_nom`/`_seg` split of the training
metrics in `rl/ppo.py`, a spawn evaluation in `rl/eval_policy.py`, and the grid in `rl/phase1c.py`.

### Initial state (`init_mode`)

| `init_mode` | behaviour |
|---|---|
| `"nominal"` (default) | every episode starts on the take-off pad: exactly phase 1a/1b |
| `"segments"` | with probability `p_nominal` the nominal start, otherwise a spawn along the track |

A segment spawn: draw `i` uniformly from the four segments (start -> `gate_sequence[0]`,
`gate_sequence[0]` -> `gate_sequence[1]`, ... -> `gate_sequence[3]`), take the segment's midpoint,
add `U(-0.15, 0.15)` m per axis, raise `z` to at least 0.2 m, and hover there (velocity 0, level
attitude, `ang_vel` 0, yaw of the nominal start). `n_gates_passed` is set to `i`, so the reward,
the two gate slots of the observation and the lap-completion test all refer to gate
`gate_sequence[i]` - the spawned drone is in the same situation as one that flew there itself.

`rl.env.set_spawn_state` writes exactly the fields a reset would have derived from the start
position: `pos`, `vel`, `quat`, `ang_vel`, `n_gates_passed`, `last_drone_pos` (without it
`race_core._update_target_gates` would test the line from the pad to the spawn for a gate crossing
on the first step), and `gates_visited` / `obstacles_visited` recomputed at the spawn with
`sensor_range`. `takeoff_pos` is deliberately **not** moved: it stays the pad, the only place where
`race_core._disabled_drones` waives the floor limit, so a spawned drone can crash on the floor like
any drone in flight. Autoreset runs *inside* `step`, so a world that ended in the previous step is
already back at the pad when `step` returns; the spawn is written on top of that and the
observation is rebuilt from the new state. Nothing outside `project/` is touched.

Rejection sampling: a candidate closer than 0.25 m to an obstacle or to a gate's **collision**
geometry is redrawn. The geometry is read off `envs/assets/gate.xml` and
`envs/assets/obstacle.xml`: the four `col_*` boxes (a square ring, 0.4 m opening, 0.72 m outer,
0.02 m thick) plus the `gate_stand` post below the gate, and the obstacle capsule (radius 0.015,
from `obstacles_pos` down 1.6 m). Distances to those are exact, not a sphere approximation.

**Deviation forced by the track.** On the level-0 track the midpoint of segment 1
(gate 0 -> gate 1, midpoint `(0.775, 0.5, 0.95)`) lies **0.013 m** from the collision frame of
gate 1, which is rotated by 2.35 rad so that its plane cuts across that segment. From there
`U(-0.15, 0.15)` per axis **cannot** reach 0.25 m of clearance: measured over 20 000 draws, the
best attainable is 0.182 m, i.e. the acceptance rate is exactly 0. The two rules of the brief are
mutually unsatisfiable for that one segment. Resolution (decision taken without asking): the
sampler draws up to 200 candidates and, if none is accepted, returns the **roomiest** of them
instead of resampling forever or spawning on top of the frame. Measured consequence, over 200
draws per segment:

| segment | midpoint | clearance of the midpoint | clearance of the accepted spawns | 0.25 m rule |
|---|---|---|---|---|
| 0 (start -> gate 0) | `(-0.50, 0.50, 0.355)` | 0.544 | 0.373 - 0.643 | met |
| 1 (gate 0 -> gate 1) | `(0.775, 0.50, 0.95)` | **0.013** | 0.148 - 0.182 | **not attainable** |
| 2 (gate 1 -> gate 2) | `(0.025, 0.25, 0.95)` | 0.328 | 0.261 - 0.463 | met |
| 3 (gate 2 -> gate 3) | `(-0.50, -0.50, 0.95)` | 0.235 | 0.253 - 0.395 | met |

So for roughly a quarter of the segment spawns the distribution is "roomiest of 200 draws from
midpoint + jitter", not plain "midpoint + jitter"; `SegmentSpawner.n_exhausted` counts those and
the evaluation records every spawn's clearance in `episodes.csv`.

### New flags

| flag | default | meaning |
|---|---|---|
| `init_mode` | `"nominal"` | `"nominal"` or `"segments"` (see above) |
| `p_nominal` | `1.0` | probability of the nominal start when `init_mode="segments"` |
| `crash_penalty` | `10.0` | magnitude of the terminal penalty for a crash (10 = the paper's -10) |

`crash_penalty` scales **only** the crash term; the finish bonus stays `R_SUCCESS = +10`. The
defaults reproduce phase 1b bit for bit (asserted by
`tests/test_rl_spawn.py::test_p_nominal_one_reproduces_the_phase_1b_reset`).

### New columns in `progress.csv`

Every episode metric is written a second and third time with the suffixes `_nom` (episodes that
started on the pad) and `_seg` (episodes spawned along the track), plus `n_episodes_nom` /
`n_episodes_seg`; an empty group is NaN, never 0. Two further columns, in all three groups:

* `gates_gained_mean` / `gates_gained_max`: `n_gates_passed` minus the segment the episode started
  in, i.e. the gates the policy actually flew through. **The plain `gates_mean` is not comparable
  between the two groups**, because a segment spawn starts the counter at `i` (mean 1.5 over the
  four segments) and would read as "1.5 gates" without passing anything.

With `init_mode="nominal"` the `_seg` columns are NaN in every update and `gates_gained_* ==
gates_*`.

### The two evaluations

| | what | how |
|---|---|---|
| eval 1 | from the nominal start, seeds 0-19 | `rl.eval_policy.evaluate`, unchanged from phase 1b |
| eval 2 | from spawns, 20 per segment | `rl.eval_policy.evaluate_spawns` |

Both are deterministic (the policy mean, no sampling) and both run through `common.run_episode`,
so both get the authoritative replay-based failure diagnosis (`common.diagnose_termination`), not
the training-time heuristic. Eval 2 reaches the single-world env through a new optional
`after_reset` hook of `common.run_episode` and `rl.env.spawn_single_env`. Its spawns are drawn
once with a fixed seed (`EVAL_SPAWN_SEED = 12345`), independent of the training seed, so every
checkpoint is judged from identical positions; the episode seeds are `100 * segment + k`. Per
segment it reports the share of episodes that passed their target gate, the mean gates gained, the
number of completed laps and the failure causes of the episodes that did not pass.

### The grid

| cell | setting |
|---|---|
| base (all cells) | phase-1b G2: `gamma=0.99`, `init_logstd=-1`, `num_steps=32`; plus `ent_coef=0.001`, `gate_bonus=0` |
| G6 | `init_mode="segments"`, `p_nominal=0.25`, `crash_penalty=10` |
| G7 | `init_mode="segments"`, `p_nominal=0.25`, `crash_penalty=1` |
| G8 | `init_mode="nominal"`, `crash_penalty=1` |

```bash
cd project
env -u PYTHONPATH pixi run -e tests --frozen python -m rl.phase1c main \
    --exp=G6,G7,G8 --total_timesteps=4000000 --seeds=20 --per_segment=20
```

Deviations from Song et al. 2023, declared for the report: `crash_penalty=1` in G7/G8 instead of
10; `p_nominal=0.25`, i.e. a quarter of the episodes still start on the pad, instead of sampling
the initial state along the whole reference trajectory; no initial-state buffer (spawns come from a
fixed geometric distribution per segment, not from states the policy itself reached); the finish
bonus unchanged at +10.

Criterion for a 20M-step run (`passes_criterion` in `summary.csv`): eval 1 reaches a mean of more
than 0.5 gates or any completed lap (`passes_nominal`), **or** at least half of all 80 spawns pass
their target gate (`passes_spawn`). Candidates are ordered by eval 1 first (successes, then mean
gates) and only then by eval 2.

### Grid results, 2026-12-03 (`results/ppo1c_20261203_155001/`)

4M steps per cell, seed 0, N=256, level 0 nominal. Machine: 8 CPUs, no GPU, nothing else of this
project running. Full report in `results/ppo1c_20261203_155001/FINDINGS.md`.

"gates gained" is `n_gates_passed` minus the segment the episode started in, averaged over the
last 10 updates, split by start type. The plain `gates_mean` is not comparable between the groups.

| cell | gates gained (nominal / segment) | laps in training | causes (tail 10) | std end | expl. var | steps/s | eval 1 (seeds 0-19) | eval 2 (80 spawns) |
|---|---|---|---|---|---|---|---|---|
| G6 segments, crash 10 | 0.00 / 0.00 | 0% | timeout 86%, obstacle 14% | 0.133 | 0.05 | 9 357 | 0/20, gates 0.00, 20 timeouts | 0/80 pass their gate |
| G7 segments, crash 1 | 0.41 / 1.16 | **10.9%** | gate 68%, obstacle 21% | 0.054 | 0.91 | 7 951 | 0/20, gates 0.35, 20 gate collisions | **68/80 = 85%**, 13 laps |
| G8 nominal, crash 1 | 0.58 / - | 0% | obstacle 54%, gate 42% | 0.048 | 1.00 | 10 230 | 0/20, gates **0.55**, 9 gate + 11 obstacle | 11/80 = 14% |

Eval 2 per segment, share passing the target gate and gates gained:

| segment (target gate) | G6 | G7 | G8 |
|---|---|---|---|
| 0 start -> gate 0 | 0/20, +0.00 | 20/20, +1.00 | 11/20, +0.55 |
| 1 gate 0 -> gate 1 | 0/20, +0.00 | 8/20, +0.80 (12 gate collisions) | 0/20, +0.00 |
| 2 gate 1 -> gate 2 | 0/20, +0.00 | 20/20, +1.25 | 0/20, +0.00 |
| 3 gate 2 -> gate 3 | 0/20, +0.00 | 20/20, +1.65, **13 laps** in 3.04-3.20 s | 0/20, +0.00 |

What this measures:

* **the crash penalty is what blocked phase 1b, not the initialisation.** G6 spawns a quarter of
  its episodes 0.4-0.9 m in front of the target gate and still gains 0.00 gates, converging back to
  hovering until truncation like phase-1b G1/G3. G8 keeps the phase-1b nominal start, changes only
  the penalty from 10 to 1, and reaches 0.58 gates gained per episode where every phase-1b cell
  measured 0.00;
* **both together are what produces laps.** Only G7 ever completes one: 10.9% of its training
  episodes and 13 of the 20 segment-3 spawns;
* **hovering stops being the optimum.** Timeouts fall from 86% (G6) to 0.2% (G7) and 0% (G8), and
  gate/obstacle collisions take their place;
* **the gap between spawns and the pad does not close.** G7 passes 85% of spawn gates and 0/20
  nominal episodes, crashing into gate 0 after 1.4 s or gate 1 after 3.6 s: with p_nominal = 0.25
  the take-off phase gets ~15 of ~52 episodes per update;
* **segment 1 is hardest for every cell**, and is also the segment whose spawns sit 0.15-0.18 m
  from the gate-1 frame instead of >= 0.25 m - that confound is unresolved.

### The 20M run (`results/ppo1c20m_20261203_162814/`)

Both G7 and G8 meet the criterion. The brief orders candidates **by eval 1 first**: 0 laps for
both, then 0.55 (G8) against 0.35 (G7) mean gates, so the rule picks **G8**, and the 20M run was
started with G8's setting (2 441 updates, checkpoints every 244 updates = ~2M steps, both
evaluations at the end).

**Read before trusting it:** by every measure other than eval 1's mean gates, G7 is the stronger
cell (the only one that completes laps, 85% vs 14% on eval 2), and the eval-1 difference is one or
two seeds wide. The brief's ordering was followed literally; re-running with G7 is one command.

## PPO phase 1c, part 2: lap accounting, `spawn_mode`, and the 20M runs

### Lap accounting (correction to the tables above)

A **lap** now counts only when the episode started at the nominal start. An episode spawned in
segment `i` that reaches the end of the gate sequence completed the **remaining passes** -
`n_passes - i` of them, i.e. **5 - i** on the default track, not 4 - i, because
`gate_order = [1,2,3,4,2]` flies gate 2 twice - and that is reported separately and never called a
lap. Columns: `train_frac_lap_tail` (nominal episodes only), `eval_laps` (evaluation 1 only),
`train_frac_remaining_tail_seg` and `spawn_remaining_completed` / `spawn_remaining_per_segment`.
The old mixed rate over all episodes survives as `train_frac_success_mixed` for continuity only.

`rl.phase1c.resummarize` and `rl.eval_policy.resummarize_spawns` re-derive this from the stored
`progress.csv` / `episodes.csv` without retraining; both were applied to G6-G8 and to the G8 20M
run.

**The correction matters.** G7's "10.9% of training episodes complete a lap", reported above, was
the *mixed* rate. Split by start type it is **0.0000 from the nominal start** (0 of 2441 updates
had a nominal-start lap in the whole run) and **15.2% of its segment-spawn episodes completing the
remaining passes**. Same for eval 2: G7's 13 "laps" from segment 3 are 13 episodes that completed
the remaining 2 passes from a spawn. **No run of phase 1c has ever completed a lap from the
take-off pad.**

| run | laps (nominal only) | remaining passes completed (spawns) |
|---|---|---|
| G6 4M | 0 training, 0/20 eval 1 | 0/80 |
| G7 4M | 0 training, 0/20 eval 1 | 15.2% in training; 13/80 eval 2 (all segment 3) |
| G8 4M | 0 training, 0/20 eval 1 | (no segment episodes); 0/80 eval 2 |
| G8 20M | 0 training, 0/20 eval 1 | (no segment episodes); 0/80 eval 2 |

### `spawn_mode`: where on the segment the spawn goes

| `spawn_mode` | base point of a spawn |
|---|---|
| `"mid"` (default) | the segment midpoint, as in G6-G8 |
| `"uniform"` | `a + u * (b - a)` with `u ~ U(0.3, 0.7)` |

The jitter (`U(-0.15, 0.15)` per axis), the `z >= 0.2` clamp and the 0.25 m rejection rule are
unchanged. `"mid"` reproduces G6-G8 bit for bit (asserted by a test): `"uniform"` consumes its
extra random number only in that mode, so the two do not share a stream.

Acceptance rate and clearance over **10 000 candidate draws per segment** (one accepted spawn costs
one draw at a 100% acceptance rate):

| segment | `"mid"` acceptance | `"mid"` clearance (min / median / max) | `"uniform"` acceptance | `"uniform"` clearance (min / median / max) |
|---|---|---|---|---|
| 0 start -> gate 0 | 1.0000 | 0.351 / 0.522 / 0.642 | 0.9771 | 0.174 / 0.487 / 0.688 |
| 1 gate 0 -> gate 1 | **0.0000** | 0.000 / 0.051 / **0.182** | **0.0000** | 0.000 / 0.058 / **0.207** |
| 2 gate 1 -> gate 2 | 0.8063 | 0.120 / 0.333 / 0.461 | 0.7365 | 0.000 / 0.334 / 0.635 |
| 3 gate 2 -> gate 3 | 0.5009 | 0.085 / 0.250 / 0.395 | 0.5066 | 0.016 / 0.251 / 0.476 |

Minimum clearance of the spawns actually returned (300-500 `sample()` calls per segment): `"mid"`
0.355 / 0.145 / 0.251 / 0.250, `"uniform"` 0.257 / 0.156 / 0.251 / 0.251 for segments 0-3.

**`"uniform"` does not remove the segment-1 deviation**, and the measurement says why: segment 1
runs **2.0 deg from the frame plane of gate 1 and 2.5 deg from that of gate 0**, i.e. the straight
line between the two gate centres lies *inside* both frame planes. Along that centreline the
clearance never exceeds 0.200 m (reached only at the two gate centres, where the point is in the
0.4 m opening, 0.2 m from its inner edge) and is below 0.02 m over the middle half. Even with
`u ~ U(0, 1)` the best of 200 000 draws is 0.272 m, so the rule is satisfiable there only with
probability ~1e-5. The best-of-`max_tries` fallback therefore still applies to segment 1 in both
modes, and segment 1 remains the one leg whose spawns sit 0.15-0.18 m from a gate frame.

### G8 at 20M (`results/ppo1c20m_20261203_162814/`)

2 441 updates, 20M steps, 2 066 s wall, 9 773 steps/s, checkpoints every 244 updates (~2M).

| ~steps | gates gained (nominal) | max ever | laps | gate | obstacle | timeout | std | expl. var |
|---|---|---|---|---|---|---|---|---|
| 2M | 0.216 | 1 | 0 | 0.64 | 0.17 | 0.00 | 0.1345 | 0.946 |
| 4M | 0.798 | 1 | 0 | 0.20 | 0.76 | 0.00 | 0.0589 | 0.994 |
| 6M | 0.988 | 1 | 0 | 0.01 | 0.98 | 0.00 | 0.0334 | 0.998 |
| 8M | 0.980 | 1 | 0 | 0.03 | 0.96 | 0.00 | 0.0289 | 0.998 |
| 10M | 0.983 | 1 | 0 | 0.02 | 0.98 | 0.00 | 0.0216 | 0.999 |
| 12M | 0.988 | 1 | 0 | 0.01 | 0.99 | 0.00 | 0.0179 | 0.999 |
| 14M | 0.995 | 1 | 0 | 0.00 | 0.99 | 0.00 | 0.0173 | 0.999 |
| 16M | 0.994 | 1 | 0 | 0.01 | 0.99 | 0.00 | 0.0148 | 0.999 |
| 18M | 0.992 | 1 | 0 | 0.01 | 0.99 | 0.00 | 0.0142 | 0.999 |
| 20M | 0.991 | 1 | 0 | 0.01 | 0.99 | 0.00 | 0.0139 | 0.999 |

**It passed 2 gates in zero of 2 441 updates** (~220 000 episodes): `gates_gained_max_nom` is 1
for the whole run. Plateau from ~6M on.

Evaluation 1 on the intermediate checkpoints (20 seeds each, `G8/eval_checkpoints.csv`):

| checkpoint | steps | laps | mean gates | causes |
|---|---|---|---|---|
| ckpt_00488 | 4.00M | 0/20 | 1.00 | obstacle 20 |
| ckpt_00976 | 8.00M | 0/20 | 1.00 | obstacle 20 |
| ckpt_01464 | 11.99M | 0/20 | 1.00 | obstacle 20 |
| ckpt_01952 | 15.99M | 0/20 | 1.00 | obstacle 20 |
| ckpt_final | 20.00M | 0/20 | 1.00 | obstacle 20 |

Identical at every checkpoint: all 20 seeds pass gate 0 and hit **obstacle 1** (at
`(1.0, 0.25, 1.55)`, the pole standing next to gate 1) after 1.80-1.88 s. No lap, so no lap time.
Final std 0.0136, explained variance 0.9996: a deterministic policy with a critic that fits it
perfectly, on a trajectory that ends on an obstacle.

Evaluation 2 (80 spawns, `spawn_mode="mid"`, the same 80 positions as the 4M grid):

| segment (target gate) | passes target | gates gained | remaining passes done | causes |
|---|---|---|---|---|
| 0 start -> gate 0 | 13/20 (0.65) | +0.65 | 0 | gate 7 |
| 1 gate 0 -> gate 1 | 0/20 | +0.00 | 0 | gate 20 |
| 2 gate 1 -> gate 2 | 0/20 | +0.00 | 0 | out_of_bounds 20 |
| 3 gate 2 -> gate 3 | 0/20 | +0.00 | 0 | gate 10, obstacle 5, out_of_bounds 5 |

16.25% overall, against 85% for the 4M G7. Training only on the pad does not transfer to the track.

### G9 at 20M (`results/ppo1c20m_g9_20261203_173005/`) — the track is solved from the pad

G9 = G7 (segments, `p_nominal=0.25`, `crash_penalty=1`, `ent_coef=0.001`, base G2) with
`spawn_mode="uniform"`. 2 441 updates, 20M steps, 2 579 s wall, 7 903 steps/s.

| ~steps | gates gained nominal | gates gained segment | lap rate (nominal) | remaining done (segment) | gate | obstacle | std | expl. var |
|---|---|---|---|---|---|---|---|---|
| 2M | 0.537 | 0.439 | 0.0000 | 0.0023 | 0.68 | 0.22 | 0.136 | 0.892 |
| 4M | 1.413 | 0.792 | 0.0000 | 0.0050 | 0.69 | 0.30 | 0.080 | 0.901 |
| 6M | 1.609 | 0.915 | 0.0025 | 0.0660 | 0.68 | 0.24 | 0.069 | 0.857 |
| 8M | 1.534 | 0.894 | 0.0000 | 0.1004 | 0.71 | 0.20 | 0.077 | 0.891 |
| 10M | 2.636 | 1.293 | 0.2088 | 0.2502 | 0.59 | 0.14 | 0.070 | 0.923 |
| 12M | 3.671 | 2.045 | 0.5763 | 0.5439 | 0.32 | 0.07 | 0.102 | 0.968 |
| 14M | 4.242 | 2.321 | 0.7543 | 0.6219 | 0.25 | 0.07 | 0.108 | 0.968 |
| 16M | 4.526 | 2.814 | 0.8410 | 0.7639 | 0.16 | 0.06 | 0.103 | 0.958 |
| 18M | 4.620 | 3.094 | 0.8754 | 0.8516 | 0.10 | 0.04 | 0.098 | 0.959 |
| 20M | 4.788 | 3.165 | **0.9297** | 0.8837 | 0.09 | 0.02 | 0.096 | 0.969 |

Evaluation 1 on the intermediate checkpoints (`G9/eval_checkpoints.csv`):

| checkpoint | steps | laps | mean gates | causes |
|---|---|---|---|---|
| ckpt_00488 | 4.00M | 0/20 | 2.75 | gate 15, obstacle 5 |
| ckpt_00976 | 8.00M | 0/20 | 1.75 | gate 20 |
| ckpt_01464 | 11.99M | 15/20 | 4.35 | gate 5 |
| ckpt_01952 | 15.99M | 19/20 | 4.95 | obstacle 1 |
| ckpt_final | 20.00M | **20/20** | **5.00** | - |

**No plateau: it is still improving at 20M.** The run is flat up to ~8M (and eval 1 even dips from
2.75 to 1.75 gates between 4M and 8M), then takes off between 8M and 12M. Lap time over the 20
nominal episodes: **5.26 s +- 0.21 s** (5.14-6.18 s). For reference, the attitude MPC does the same
track in 18.75 s of reference duration at a 20/20 success rate, so this policy is ~3.6x faster -
but see the caveats below before using that number.

Evaluation 2 (the same 80 `"mid"` spawns as every other cell):

| segment (target gate) | passes target | gates gained | remaining passes done | causes |
|---|---|---|---|---|
| 0 start -> gate 0 | 20/20 | +5.00 | 20/20 | - |
| 1 gate 0 -> gate 1 | 15/20 | +3.00 | 15/20 | gate 5 |
| 2 gate 1 -> gate 2 | 20/20 | +3.00 | 20/20 | - |
| 3 gate 2 -> gate 3 | 19/20 | +1.90 | 19/20 | gate 1 |

92.5% pass their target gate and 74/80 go on to finish the sequence. Segment 1 is still the weakest
(15/20), the only segment whose spawns sit 0.15-0.18 m from a gate frame.

### G8-20M vs G9-20M (`results/ppo1c_compare_20m/summary.csv`)

Same base, same seed, same 20M steps, same crash penalty 1. The only differences are the
initialisation and the spawn base point.

| | G8 | G9 |
|---|---|---|
| `init_mode` / `p_nominal` | nominal / 1.0 | segments / 0.25 |
| `spawn_mode` | (no spawns) | `"uniform"` |
| gates gained per episode, nominal (tail 10) | 0.99 | **4.88** |
| most gates ever gained from the pad | **1** (0 of 2 441 updates passed 2) | 5 |
| lap rate in training, nominal starts | 0.0000 | **0.9616** |
| remaining passes done, segment episodes | (none) | 0.9123 |
| **eval 1: laps / 20 seeds** | **0/20** | **20/20** |
| eval 1: mean gates | 1.00 | **5.00** |
| eval 1: lap time | - | **5.26 s +- 0.21** |
| eval 1: causes | obstacle 20 (all on obstacle 1, 1.80-1.88 s) | - |
| eval 2: passes target gate | 13/80 = 16.3% | **74/80 = 92.5%** |
| eval 2: remaining passes done | 0/80 | **74/80** |
| std / explained variance at the end | 0.0136 / 0.9996 | 0.0955 / 0.9713 |
| steps/s, wall | 9 773, 2 066 s | 7 903, 2 579 s |

What this measures:

* **spawning along the track is what makes the task learnable at all**, not merely a boost. G8 and
  G9 differ only in the initialisation (and the spawn base point) and the outcome is 0/20 against
  20/20 laps. G8 never passed two gates in ~220 000 episodes;
* **the brief's selection rule picked the wrong cell.** G8 was chosen for the first 20M run because
  its 4M eval 1 was 0.55 mean gates against G7's 0.35 - a one-or-two-seed difference - and it dead
  ends at exactly one gate. The signal that mattered at 4M was eval 2 (85% vs 14%), i.e. the
  spawn performance, not the nominal one;
* **4M was far too short to rank the cells.** G9's eval 1 is *worse* at 8M (1.75 gates) than at 4M
  (2.75) and only takes off after 8M. Any ranking on a 4M budget would have mis-ordered it;
* **G9's std stays at 0.096** while G8's collapses to 0.0136. G8 converged to a single
  deterministic trajectory that ends on an obstacle; G9 kept enough noise to keep exploring;
* **`spawn_mode="uniform"` is not isolated from the comparison.** G9 differs from the 4M G7 in
  two ways at once (20M instead of 4M, and `"uniform"` instead of `"mid"`), so this run does not
  say how much of the gain is the spawn base point. A 20M G7 would settle it and was not run.

Caveats on the 5.26 s lap time, before it goes in the report:

* level 0 only, no perturbation, no delay, deterministic policy, 20 seeds;
* the MPC comparison is not like-for-like: the MPC follows a fixed 18.75 s reference and its lap
  time is that reference's duration, not a speed limit. The honest statement is "the policy flies
  the track in 5.26 s where our MPC reference takes 18.75 s", not "RL is 3.6x better";
* G9 uses `crash_penalty=1` against the paper's 10 and a 0.25/0.75 pad/track start mix, both
  deviations from Song et al. 2023;
* one seed (0). No cross-seed check was run.

## PPO phase 2a: statistics of G9 and robustness without domain randomization

`rl/robust.py` evaluates a trained policy under the same command perturbation every MPC round
used, via `rl.vec_perturb.VecThrustDegradeDelay` with degenerate ranges
(`k_end_range=(k,k)`, `delay_range=(d,d)`), which reproduces `project/wrapper.py`'s
`ThrustDegradeDelay(k_end=k, delay=d)` per world. **G9 was trained with `perturb=None`, so all of
this is zero-shot transfer, not domain randomization.**

```bash
env -u PYTHONPATH pixi run -e tests --frozen python -m rl.eval_policy evaluate \
    --ckpt=results/ppo1c20m_g9_20261203_173005/G9/ckpt_final.pt --seeds=50
env -u PYTHONPATH pixi run -e tests --frozen python -m rl.robust run \
    --ckpt=.../ckpt_final.pt --num_envs=50 --plan=sweep     # delay sweep + both k sweeps
env -u PYTHONPATH pixi run -e tests --frozen python -m rl.robust run \
    --ckpt=.../ckpt_final.pt --num_envs=50 --plan=mpc_grid  # the 12 cells of the MPC's expB
```

The 50 trials of a scenario are the 50 worlds of one vector env. They are independent because
`att_level0.toml` applies `env.disturbances.action` (normal 0.001) and `.dynamics` (uniform +-0.1)
per world; only each world's first episode is recorded, and `rollout` refuses to return a table in
which every world produced the same episode.

### G9, nominal, 50 seeds (`results/ppo2a_eval50/G9_nominal_50/`)

**50/50 laps**, lap rate 1.000 with a Wilson 95% CI of **[0.929, 1.000]**, lap time
**5.254 +- 0.191 s** (min 5.14, max 6.18), 5.00 of 5 gates every seed, no failures. 48 of the 50
seeds land in 5.14-5.36 s; seeds 29 and 17 take 6.14 s and 6.18 s.

### `T_end` has two defensible readings and they disagree

`T_end` is the time over which k falls to `k_end`, and `wrapper.py` requires it to be the
experiment's reference duration. Every MPC round used `T_end = T_traj = 18.75 s`. The policy laps
in 5.25 s, so under the MPC's `T_end` it only ever sees `1 + (k_end-1) * 0.28`:

| k_end | k at the finish, `T_end=18.75` | laps | k at the finish, `T_end=5.3` | laps |
|---|---|---|---|---|
| 0.95 | 0.986 | 50/50 | 0.950 | 50/50 |
| 0.90 | 0.972 | 50/50 | 0.900 | 50/50 |
| 0.80 | 0.944 | 50/50 | 0.800 | **42/50 = 0.84** [0.71, 0.92] |
| 0.70 | 0.916 | 50/50 | 0.700 | **0/50** [0.00, 0.07] |
| 0.60 | 0.888 | 50/50 | 0.600 | **0/50** [0.00, 0.07] |

The left column is an artifact of the time scaling, not robustness. Everything below uses
`T_end=5.3`; both stay in `scenarios.csv` under `t_end_mode`.

### Comparison with the MPC (`results/ppo2a_robust_20261203_185643/`)

| scenario | PPO G9 laps (CI), n=50 | PPO lap time | MPC default, n=20 | MPC retuned rpy_scale=30, n=20 |
|---|---|---|---|---|
| d=0, k=1 | **50/50 = 1.00** [0.93, 1.00] | **5.25 +- 0.19 s** | 20/20 = 1.00, 17.12 s | 20/20 = 1.00, 17.13 s |
| d=1, k=1 | **3/50 = 0.06** [0.02, 0.16] | 5.47 +- 0.06 s | 0/20 = 0.00 | **18/20 = 0.90**, 17.13 s |
| d=2, k=1 | **0/50 = 0.00** [0.00, 0.07] | - | 0/20 = 0.00 | **not measured** |
| d=0, k=0.85 | **49/50 = 0.98** [0.90, 1.00] | 5.27 +- 0.02 s | 19/20 = 0.95 | not measured |
| d=0, k=0.7 | **0/50 = 0.00** [0.00, 0.07] | - | **20/20 = 1.00** | not measured |
| d=0, k=0.55 | **0/50 = 0.00** [0.00, 0.07] | - | **11/20 = 0.55** | not measured |
| d=1, k=0.85/0.7/0.55 | 0/50 each | - | 0/20 / 2/20 / 0/20 | not measured |
| d=2, k=0.85/0.7/0.55 | 0/50 each | - | 0/20 each | not measured |

MPC numbers come from `results/grid_20261113_021212/expB/conditions.csv` (default weights) and
`results/round4_20261113_152402/expF/conditions.csv` (rows `rpy=30, thrust=1`), both n=20 at
T_traj=18.75. **Gaps on the MPC side, deliberately not filled:** expF covers only d in {0,1}, so
`rpy_scale=30` at d=2 does not exist (round 3's expC gives 0/20 at d=2 but with the rpy and thrust
weights scaled together, which round 4 showed is a different setting); the retuned MPC was never
run at any k < 1; and expB predates the `T_end` fix, so its k ramp ended at 18 s of an 18.75 s lap
(~96% of the drop).

### What this measures

* **Nominally perfect, brittle to delay.** 50/50 at d=0 becomes 3/50 at d=1 (one step, 20 ms) and
  0/50 at d=2, with non-overlapping CIs.
* **On delay the retuned MPC wins outright**: 90% at d=1 against the policy's 6%. The MPC's default
  is 0%, so the win is entirely the `rpy_scale=30` retune - a cost-weight change. The policy's
  equivalent would be a retraining run.
* **On thrust loss the MPC is the more robust.** The policy holds k >= 0.85 (49/50) and dies at
  k=0.7 (0/50); the MPC default is still 20/20 at k=0.7 and breaks at k=0.55 (11/20).
* **The mechanism is thrust margin, measured.** G9 commands up to **0.7938 N** of the 0.8 N ceiling
  (mean 0.4893, 34.6% of steps above 0.64 N): margin **x1.008**. The MPC's reference needs max
  0.446 N, margin **x1.79**. The policy buys its 5.25 s lap by flying at the thrust limit, so it
  has no headroom left for k to take. Diagnosis G predicted the MPC's reference goes infeasible at
  k ~ 0.557 and expB measured the break at k=0.55.
* **Every perturbed failure of the policy is a gate collision** (47/47 at d=1, 50/50 at d=2 and at
  k=0.7), with no floor or out-of-bounds. The MPC's d>=1 failures are largely `fall`. The policy
  keeps flying and clips a frame; the MPC drops.
* **The policy degrades more gracefully in gates**: 2.22 of 5 passes at d=1 and 1.60 at d=2,
  against the MPC default's 0.15 and 0.00.

Hypotheses and caveats (one policy, one seed, level 0, deterministic actions, 50 worlds of one env
rather than 50 env seeds) are in
`results/ppo2a_robust_20261203_185643/FINDINGS.md`.

## PPO phase 2b: domain randomization (set up 2026-12-04, not yet run)

Phase 2a measured G9 *as trained* (`perturb=None`) and left one hypothesis open: that training
**with** the perturbation would recover the delay and thrust-loss cells. Phase 2b tests it. The
code is in place and tested; nothing has been run yet beyond smoke tests.

### Domain randomization

`rl.vec_perturb.VecThrustDegradeDelay` draws all three quantities **per episode and per world**,
independently, at `reset()` and again at each world's autoreset (`info["dummy"]`):

| quantity | distribution |
|---|---|
| `d` command delay | uniform over {0, 1, 2} env steps (`delay_range=(0, 2)`, inclusive) |
| `k_end` | `U(0.6, 1.0)` |
| `T_end` ramp duration | `U(4, 8)` s |

The semantics are unchanged (delay, then `thrust *= k(t)`, then clip, on the **command** only).
The new part is `T_end`: it used to be one fixed value for a whole run. The constructor now takes
**exactly one** of `T_end=<float>` (evaluation: one value for every world and episode, as
`wrapper.py` requires) and `T_end_range=(lo, hi)` (training: a draw per episode); passing neither
or both is a `ValueError`. `vec_perturb.DR` is the table above as a dict.

```python
make_train_env(..., perturb={**DR, "seed": 1234})       # randomized
make_train_env(..., perturb=None)                       # phase 1, G1-G9
```

In `rl.ppo`, `Args.dr` is **False by default** and `perturb_of(args)` then returns `None`, so no
wrapper is built at all and the phase-1 runs reproduce unchanged - asserted by
`test_a_run_without_dr_is_reproducible_step_for_step` (two runs compared row by row and weight by
weight) and `test_the_dr_flag_is_what_puts_the_wrapper_in_the_training_stack`. The DR stream has
its own seed (`seed + 10000`), so it is not tied to the env/torch seed.

`train(init_from=<ckpt>)` is the warm start: `load_into` loads the actor, the critic and
`actor_logstd` from a finished checkpoint. The optimizer state is not in the checkpoint and is not
restored, and `global_step` restarts at 0, so the LR annealing covers the new budget.

### The ramp is not synchronized with the lap (accepted)

With `init_mode="segments"` the ramp starts at the episode's reset, and 75% of training episodes
start part-way along the track, so "k = 0.8" reaches the policy at an arbitrary point of the track;
`T_end ~ U(4, 8) s` is also not the 5.25 s lap time, so some episodes reach `k_end` before the lap
ends and others never do. Both are deliberate - the policy should be robust to a thrust loss it
cannot time against the track - but it means the final evaluation (every episode from the pad,
`T_end` = the policy's own lap time) is still out of distribution in that respect, so a gain there
is not an artifact of having trained on exactly that schedule. See
`results/ppo2b_20261204_003153/FINDINGS.md`.

### The runs, the grid and `T_end`

`rl/phase2b.py` drives five stages; `rl/run_phase2b.sh` runs them sequentially, each in its own
process, with one log file.

| stage | what |
|---|---|
| a | **G10**: the G9 cell + DR, from scratch, 30M steps, a checkpoint every 244 updates (~2M steps) |
| b | **G11**: the same, warm-started from the G9 20M checkpoint, 10M steps |
| | in both, at every ~4M steps: nominal (seeds 0-19), d=1 (20 worlds), k_end=0.7 (20 worlds) |
| c | the final grid for G10 and G11, 50 worlds a cell |
| d | the MPC on the same grid, default weights and `rpy_weight_scale=30`, 50 seeds a cell |
| e | `summary.csv` over everything |

The grid is phase 2a's `mpc_grid`, i.e. the MPC's own expB cells, so the rows line up:
`d` in {0, 1, 2} x `k_end` in {1.0, 0.85, 0.7, 0.55}, **d=2 in every column** (the phase-2a sweep
only had d=2 at k=1). Stage d fills the two gaps phase 2a listed and did not run: the retuned MPC
at d=2, and the retuned MPC at any k < 1.

`T_end` per cell: a **policy** cell uses that policy's own measured mean nominal lap time
(re-measured per policy and per intermediate checkpoint, rather than hard-coding G9's 5.3 s); an
**MPC** cell uses `T_traj = 18.75 s` as every MPC round did (its measured lap is 17.12 s, so it
finishes at ~91% of the ramp; `--t_end=lap` runs it at 17.12 s instead). A cell with
`k_end = 1.0` has no ramp, so its `t_end_mode` is `n/a`.

### Thrust demand

Every episode records the thrust the controller **asks for** - the mapped command at index 3,
before `k(t)` and before the clip - as `thrust_cmd_max`, `thrust_cmd_mean` and the share of steps
above `THRUST_HI = 0.64 N` (80% of the 0.8 N ceiling). `rl.robust.thrust_metrics` is the one
definition, used for the policy and for the MPC, so the columns compare. A smoke run shows the
**max does not discriminate**: the MPC also commands 0.79999960 N (it runs bang-bang). Phase 2a's
0.446 N is what the MPC's *reference trajectory* requires, not what the solver commands. The
discriminating number is the share above 0.64 N: **0.8% for the MPC against 34.5% for G9** at
d=0, k=1.

`scenarios.csv`/`conditions.csv` also carry `n_distinct`, the number of distinct `(steps, gates)`
outcomes among the n trials. `rollout`'s `check_distinct` guard (which refuses a table where every
world produced the same episode) now runs on the nominal cell only: it is there to catch shared
per-world disturbances, and in a degraded cell every trial can legitimately fail in the same step,
which must not abort a multi-hour run.

### Running it

```bash
cd ~/repos/lsy_drone_racing/project
setsid nohup bash rl/run_phase2b.sh results/ppo2b_20261204_003153 > /dev/null 2>&1 &

tail -f results/ppo2b_20261204_003153/run.log
env -u PYTHONPATH pixi run -e tests --frozen python -m rl.phase2b status \
    --out_dir=results/ppo2b_20261204_003153
```

A single stage can be re-run on its own, e.g.
`bash rl/run_phase2b.sh results/ppo2b_20261204_003153 d`, or through the module's own entry points
(`train_and_evaluate`, `eval_progress`, `policy_grid`, `final_policies`, `mpc_grid`, `final_mpc`,
`summary`). `policy_grid` takes `--extra='G9=results/.../ckpt_final.pt'` to put an older policy on
exactly the same grid. The acados solver prints `QP solver returned error status 3` on every
infeasible step of stage d; that is the MPC failing under the perturbation, not the script failing.

### Status 2026-12-04: phase 2b is set up and committed, the run has still not happened

`rl/run_phase2b.sh` has never been started. `results/ppo2b_20261204_003153/` holds only
`FINDINGS.md`: no `run.log`, no `stages.txt`, no `G10/` or `G11/`, no `summary.csv`, and no process
of the pipeline exists. No stage failed, because no stage ran. The start command is the one above.

Until it runs, the R1 comparison has only its G9 column, measured in phase 2a over the same 12
cells at 50 trials (`results/ppo2a_robust_20261203_185643/mpc_grid/`, whose `meta.json` names the
G9 checkpoint - the folder is named after the grid, not the controller). The MPC rows that exist
(`expB`, `expF`) are 20 seeds at `T_end = 18.75 s` and are **not comparable with it**: at that
`T_end` the MPC's lap ends at 91% of the ramp, so its `k_end = 0.7` cell is really k = 0.726 at the
finish, while G9's is 0.70. Stage d is what makes the two columns comparable.

Two things that need no simulation and are already settled:

* **the margin `0.8 / max thrust` carries no information.** G9 commands 0.7938 N, the MPC 0.800000
  N; both margins are 1.00. What separates them is the share of steps above 0.64 N: 34.6% against
  0.8%. Phase 2a's x1.79 was the *reference trajectory's* demand, not a controller's command;
* **the gate's lateral tolerance is 0.139 m** = half the inner opening (0.225 m, `gate_size =
  (0.45, 0.45)`, and `gate_passed` tests the drone centre) minus the active collision sphere
  (0.086 m, `col_sphere` in `crazyflow/drones/cf21B_500.xml`; the 0.07 m box is `contype=0`). A
  delay of tau spends all of it at v = 6.95 m/s for tau = 20 ms and v = 3.48 m/s for tau = 40 ms.
