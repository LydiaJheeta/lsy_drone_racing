# PPO phase 1b: why the policy does not pass gates (2026-11-19)

Grid of the phase-1b brief, 4M steps per cell, seed 0, N=256, level 0 nominal, no perturbation.
Eval of `ckpt_final.pt`: deterministic, seeds 0-19, through `common.run_episode` (the MPC eval
pipeline). Full details in `project/README.md` ("PPO phase 1b") and `project/HANDOFF.md`
(section "Ενημέρωση 19/11/2026").

## Reading of the sampler (code, no run needed)

* `actor_mean` ends in `Tanh`, so the mean is in `(-1,1)^3`; `actor_logstd` is a **state-independent
  `nn.Parameter`** initialised to `[-1, -1, 1]` -> std `[0.368, 0.368, 2.718]`.
* The sample is **not** bounded inside `ppo.py`; the clip to `[-1,1]` happens in `map_action`. With
  std 2.718 on thrust, **71%** of thrust samples fall outside `[-1,1]` and are clipped (0.7% for
  roll/pitch), so the smoke run commanded mostly min/max thrust, and the update credits the
  unclipped sample, not the executed command.
* The logged `entropy` is the Gaussian entropy `sum(log sigma) + 4.2568`, a pure function of
  `log_std` (3.2568 at initialisation, matching the smoke run's 3.215). The smoke run's rise to
  4.96 therefore *is* the std rising to ~1.26 per dimension, driven by `ent_coef = 0.007`.

## Grid

| cell | setting | gates (tail 10) | any gate ever | causes (tail 10) | std end | expl. var | steps/s | eval |
|---|---|---|---|---|---|---|---|---|
| G1 | gamma 0.99, ent 0 | 0.00 | 1 episode of 5 846 | timeout 97% | 0.070 | 0.50 | 9 480 | 0/20 (18 timeout, 2 gate) |
| G2 | + init_logstd -1 | 0.00 | never | floor 100% | 0.088 | 0.98 | 8 514 | 0/20 (14 floor, 6 timeout) |
| G3 | gamma 0.995, init_logstd -1 | 0.00 | 1 episode of 5 726 | timeout 100% | 0.035 | 0.97 | 9 359 | 0/20 (20 timeout) |
| G4 | G2 + gate_bonus 1.0 | 0.00 | never | floor 100% | 0.088 | 0.98 | 9 234 | 0/20 (14 floor, 6 timeout) |
| G5 | G2 + num_steps 64 | 0.00 | never | gate 13%, timeout 87% | 0.064 | 0.20 | 10 349 | 0/20 (20 timeout) |

Machine: 8 CPUs, no GPU, load 0.7-2.8 at the start of each run, nothing else of this project
running. 431-493 s wall per cell. (`G1/meta.json` tags `other_jobs: ["grid"]`; that is a false
positive matching the `grid.log` file name of the launch command.)

**No cell passes gates** by the brief's criterion (mean gates > 0.5 at the end, or a completed lap),
so no 20M-step run was started.

## What the runs converge to (measured)

1. **Hovering until truncation** (G1, G3): episode length 1458/1500 steps, reward per episode ~+0.5.
   Truncation carries no terminal term, so "climb and stay" is worth ~0 while approaching a gate
   risks -10.
2. **Descending to the floor at 28-30 s** (G2, G4): every episode, final z ~0.0 - the -10 taken
   late instead of early.
3. **`ent_coef` controls nothing useful here**: 0.007 pushes the std to 1.26 (saturated noise), 0
   collapses it to 0.03-0.09 (no exploration). Both ends fail.
4. **`explained_var` 0.97-0.98** (G2, G3, G4): the critic fits these returns. The failure is in what
   the objective rewards, not in value estimation.
5. **G4 is bit-identical to G2.** `gate_bonus` pays per gate passed and no gate is ever passed, so
   the term is always 0; with the same seed the run reproduces G2 exactly (checked: `gate_bonus=1.0`
   in `meta.json`, all 488 metric rows equal, identical checkpoint weights). A bonus that only pays
   after the behaviour appears cannot bootstrap it.

## Hypotheses, untested

* A **potential-shaped** term that pays before the pass (alignment with the gate normal, or distance
  to the gate plane) is the missing signal; the pure distance-progress term does not distinguish
  "through the opening" from "towards the frame".
* A terminal term on truncation would remove the safety of hovering.
* A curriculum (start near gate 1, or a one-gate track) would make the +10 reachable; that changes
  the scenario and has to be declared in the report.
