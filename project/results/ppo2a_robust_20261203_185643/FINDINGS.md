# Phase 2a: statistics of G9, and its robustness without domain randomization (2026-12-03)

Policy: the final checkpoint of the G9 20M run (`results/ppo1c20m_g9_20261203_173005/G9/
ckpt_final.pt`), deterministic actions, level 0, `att_level0.toml`. **G9 was trained with
`perturb=None`**, so every number below is zero-shot transfer to a perturbation the policy never
saw - not domain randomization.

The perturbation uses `rl.vec_perturb.VecThrustDegradeDelay` with degenerate ranges
(`k_end_range=(k,k)`, `delay_range=(d,d)`), which is the same semantics as the `project/wrapper.py`
used for every MPC round: the command issued `d` steps ago is taken, its thrust multiplied by
`k(t) = 1 + (k_end-1) * min(t/T_end, 1)`, then clipped.

## 1. Nominal, from the take-off pad, 50 seeds

| metric | value |
|---|---|
| laps | **50/50** |
| lap rate, Wilson 95% CI | **1.000, [0.929, 1.000]** |
| lap time mean +- std | **5.254 +- 0.191 s** |
| lap time min / max | **5.14 / 6.18 s** |
| gates | 5.00 of 5, every seed |
| failure causes | none |

Run through the same single-env path as every MPC evaluation (`common.run_episode`, seeds 0-19
extended to 0-49, replay-based failure diagnosis). The distribution is tight with two
outliers: 48 of 50 seeds land in 5.14-5.36 s, and seeds 29 and 17 take 6.14 s and 6.18 s. All 50
still complete the lap, so the std of 0.191 s is driven by those two episodes.

A cross-check against the vectorized path used for section 2 (50 worlds, no perturbation wrapper)
gives 50/50 laps and 5.271 +- 0.198 s, against 5.254 +- 0.191 s here: the two paths agree, and the
per-world disturbances of `att_level0.toml` (`action` normal 0.001, `dynamics` uniform +-0.1) make
the worlds independent trials rather than 50 copies of one.

## 2. `T_end` is a decision that changes the answer

`T_end` is the time over which k falls from 1.0 to `k_end`, and `wrapper.py` requires it to be the
reference duration of the experiment so that one lap sees the whole drop. Every MPC round used
`T_end = T_traj = 18.75 s`. **A policy has no reference trajectory and laps in 5.25 s, so "the same
k scenario" has two readings** and they disagree completely:

| k_end | `T_end=18.75` ("the MPC's scenario") | `T_end=5.3` (the policy's own lap) |
|---|---|---|
| | k seen at the finish / lap rate | k seen at the finish / lap rate |
| 0.99 | 0.997 / **50/50** | 0.990 / **50/50** |
| 0.97 | 0.992 / **50/50** | 0.970 / **50/50** |
| 0.95 | 0.986 / **50/50** | 0.950 / **50/50** |
| 0.90 | 0.972 / **50/50** | 0.900 / **50/50** |
| 0.80 | 0.944 / **50/50** | 0.800 / **42/50 = 0.84 [0.71, 0.92]** |
| 0.70 | 0.916 / **50/50** | 0.700 / **0/50 [0.00, 0.07]** |
| 0.60 | 0.888 / **50/50** | 0.600 / **0/50 [0.00, 0.07]** |

At `T_end=18.75` the policy finishes at t ~ 5.25 s, i.e. 28% of the way down the ramp, so even
`k_end=0.6` only ever applies 0.888. **The 100% column is an artifact of the time scaling, not
robustness.** Everything below therefore uses `T_end=5.3` (the measured lap time), which is what
the MPC saw within *its* own lap. Both are kept in `scenarios.csv` (`t_end_mode` = `mpc` / `lap`)
because the gap between them is the point.

## 3. The policy on the MPC's own grid (`mpc_grid/`)

`results/grid_20261113_021212/expB` measured the MPC over delay x k_end at T_traj=18.75 with
n=20 per cell and default weights. The same 12 cells for the policy, n=50, `T_end=5.3`:

PPO G9, laps out of 50 (Wilson 95% CI):

| d \ k_end | 1.0 | 0.85 | 0.7 | 0.55 |
|---|---|---|---|---|
| **0** | **50/50** [0.93, 1.00] | **49/50** [0.90, 1.00] | 0/50 [0.00, 0.07] | 0/50 [0.00, 0.07] |
| **1** | 3/50 [0.02, 0.16] | 0/50 | 0/50 | 0/50 |
| **2** | 0/50 | 0/50 | 0/50 | 0/50 |

MPC default (expB, n=20, T_traj=T_end=18.75), success out of 20:

| d \ k_end | 1.0 | 0.85 | 0.7 | 0.55 |
|---|---|---|---|---|
| **0** | 20/20 | 19/20 | **20/20** | **11/20** |
| **1** | 0/20 | 0/20 | 2/20 | 0/20 |
| **2** | 0/20 | 0/20 | 0/20 | 0/20 |

## 4. The comparison table

| scenario | PPO G9 laps (CI), n=50 | PPO lap time | MPC default (n=20) | MPC retuned rpy_scale=30 (n=20) |
|---|---|---|---|---|
| d=0, k=1 (nominal) | **50/50 = 1.00** [0.93, 1.00] | **5.25 +- 0.19 s** | 20/20 = 1.00, 17.12 s | 20/20 = 1.00, 17.13 s |
| d=1, k=1 | **3/50 = 0.06** [0.02, 0.16] | 5.47 +- 0.06 s | 0/20 = 0.00 | **18/20 = 0.90**, 17.13 s |
| d=2, k=1 | **0/50 = 0.00** [0.00, 0.07] | - | 0/20 = 0.00 | **not measured** (see below) |
| d=0, k=0.85 | **49/50 = 0.98** [0.90, 1.00] | 5.27 +- 0.02 s | 19/20 = 0.95, 17.12 s | not measured |
| d=0, k=0.7 | **0/50 = 0.00** [0.00, 0.07] | - | **20/20 = 1.00**, 17.13 s | not measured |
| d=0, k=0.55 | **0/50 = 0.00** [0.00, 0.07] | - | **11/20 = 0.55**, 17.13 s | not measured |
| d=1, k=0.85 / 0.7 / 0.55 | 0/50 each | - | 0/20 / 2/20 / 0/20 | not measured |
| d=2, k=0.85 / 0.7 / 0.55 | 0/50 each | - | 0/20 each | not measured |

Provenance and the `n` of each MPC number:

* **MPC default**: `results/grid_20261113_021212/expB/conditions.csv`, 20 seeds per cell,
  T_traj=18.75, `u_weight_scale` not yet introduced (= 1). Its lap time is the duration of the
  MPC's reference spline, not a speed the controller chose.
* **MPC retuned**: `results/round4_20261113_152402/expF/conditions.csv`, rows
  `rpy_weight_scale=30, thrust_weight_scale=1`, 20 seeds, T_traj=18.75, k_end=1.
* **Missing from the MPC side, not run here** (the brief says to note, not to measure):
  * **`rpy_scale=30` at d=2 was never measured.** expF only covers d in {0, 1}. The nearest
    number is round 3's expC with `u_weight_scale=30`, which scales the rpy *and* thrust weights
    together: 0/20 at d=2. That is a different setting from `rpy=30, thrust=1`, and round 4 showed
    that confound was real, so it is not a substitute.
  * **The retuned MPC was never measured at any k < 1**, at any delay.
  * The MPC's k grid is {1.0, 0.85, 0.7, 0.55} and the policy sweep's is
    {0.99, 0.97, 0.95, 0.9, 0.8, 0.7, 0.6}; they meet only at 1.0 and 0.7. Section 3 re-ran the
    policy on the MPC's grid so the rows line up; the MPC was not re-run on the policy's.
  * expB ran with the `T_end`-fixed-at-18 s bug (fixed in round 3). At T_traj=18.75 that means k
    reached `k_end` at 18 s of an 18.75 s lap, i.e. ~96% of the ramp: close enough to the full drop
    that it is comparable to the policy's `T_end=5.3`, but not identical.

## 5. Measured conclusions

1. **The policy is perfect nominally and brittle to delay.** 50/50 laps at d=0 collapses to 3/50 at
   d=1 (one step, 20 ms) and 0/50 at d=2. The CIs do not overlap, so this is not sampling noise.
2. **On delay the retuned MPC beats the policy outright**: 18/20 = 90% at d=1 against 3/50 = 6%.
   The MPC's default is 0%, so this is entirely the `rpy_scale=30` retune. The policy has no
   equivalent knob - its "retune" is a retraining run.
3. **On thrust loss the MPC is the more robust of the two.** The policy's cliff is between
   k=0.85 (49/50) and k=0.7 (0/50); the MPC default still does 20/20 at k=0.7 and only breaks at
   k=0.55 (11/20). The policy tolerates roughly k >= 0.8, the MPC roughly k >= 0.6.
4. **The mechanism is thrust margin, and it is measured.** The policy commands up to **0.7938 N** of
   the 0.8 N ceiling (mean 0.4893 N, 34.6% of steps above 0.64 N): a margin of **x1.008**. The MPC's
   reference needs max **0.446 N**, a margin of **x1.79** (diagnosis G). The policy buys its 5.25 s
   lap by flying at the thrust limit, so it has almost no headroom to give away, while the MPC's
   slower reference has 79%. Consistently, diagnosis G predicted the MPC's reference becomes
   infeasible at k ~ 0.557, and expB measured its failure at exactly k=0.55.
5. **Every perturbed failure of the policy is a gate collision** - 47/47 at d=1, 50/50 at d=2,
   50/50 at k=0.7 - with no floor or out-of-bounds failures. The MPC's d>=1 failures include many
   `fall` (d=1 default: collision 15, fall 5; d=2: collision 5, fall 14, oob 1). The policy keeps
   flying and hits a frame; the MPC falls out of the sky.
6. **The policy degrades more gracefully in gates even where neither completes a lap.** At d=1 it
   still averages 2.22 of 5 passes and at d=2 1.60, against the MPC default's 0.15 and 0.00.
7. **The thrust result is entirely conditional on the `T_end` reading** (section 2). Under the
   MPC's own `T_end=18.75` the policy scores 50/50 at every k down to 0.6, which would be a
   meaningless claim of robustness.

## 6. Hypotheses (not measured)

* That training *with* the perturbation would recover the delay case. Nothing here tests it; the
  d=1 result is zero-shot. The paper's recipe (domain randomization over delay and k) is the
  obvious next experiment.
* That the policy's delay brittleness is because its observation carries the last *raw policy*
  action rather than the applied command (by design, decision 8), so under delay the observation
  is actively wrong about what the drone was last told to do. Untested.
* That a slower policy (a lap-time penalty, or a reward that does not push to the thrust limit)
  would trade lap time for thrust margin and move the k cliff towards the MPC's. Untested.

## 7. Caveats

* One policy from one seed (G9, seed 0). Everything here inherits that.
* Level 0 only, `randomize = false`, no gate/obstacle position randomization.
* Deterministic actions (the distribution mean), not samples.
* The 50 trials of a scenario come from 50 worlds of one vector env at one env seed, not from 50
  independent env seeds. Section 1 cross-checks the nominal cell both ways and they agree, but the
  perturbed cells were only run the vectorized way.
* The policy and the MPC are compared at their own lap times (5.25 s vs 17.12 s). That is the
  honest comparison for robustness - each controller is stressed over its own lap - but it means
  the two columns are not at equal speed, and the policy's lack of thrust margin is partly a
  consequence of the speed it chose.
