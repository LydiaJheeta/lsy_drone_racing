# PPO phase 1c, the two 20M runs: G8 vs G9 (2026-12-03)

Same base (phase-1b G2: gamma 0.99, init_logstd -1, num_steps 32; plus ent_coef 0.001,
gate_bonus 0, crash_penalty 1), same seed 0, same N=256, same 20M steps, level 0 nominal, no
perturbation. The only differences are the initialisation and, for G9, where on the segment a
spawn goes.

* **G8** (`results/ppo1c20m_20261203_162814/G8/`): `init_mode="nominal"` - every episode on the take-off pad.
* **G9** (`results/ppo1c20m_g9_20261203_173005/G9/`): `init_mode="segments"`, `p_nominal=0.25`,
  `spawn_mode="uniform"` - a quarter on the pad, the rest spawned along the track at
  `a + u*(b-a)`, `u ~ U(0.3, 0.7)`, plus `U(-0.15, 0.15)` m per axis.

Lap accounting: a **lap** is an episode that started on the pad and reached the end of the gate
sequence. A segment spawn that reaches the end completed the **remaining `n_passes - i` passes**
(5 - i on this track, because `gate_order = [1,2,3,4,2]` flies gate 2 twice) and is never called
a lap.

## Measured

| | G8 | G9 |
|---|---|---|
| `init_mode` / `p_nominal` | nominal / 1.0 | segments / 0.25 |
| `spawn_mode` | (no spawns) | `"uniform"` |
| gates gained per episode, nominal (tail 10) | 0.99 | **4.88** |
| most gates ever gained from the pad | **1** (2 gates in 0 of 2 441 updates) | 5 |
| lap rate in training, nominal starts | 0.0000 | **0.9616** |
| remaining passes done, segment episodes | (none) | 0.9123 |
| **eval 1 (seeds 0-19): laps** | **0/20** | **20/20** |
| eval 1: mean gates | 1.00 | **5.00** |
| eval 1: lap time | - (no lap) | **5.26 s +- 0.21** (5.14-6.18) |
| eval 1: causes | obstacle 20, all on obstacle 1 at 1.80-1.88 s | - |
| eval 2 (80 "mid" spawns): passes target | 13/80 = 16.3% | **74/80 = 92.5%** |
| eval 2: remaining passes done | 0/80 | **74/80** |
| eval 2 per segment | 13/20, 0/20, 0/20, 0/20 | 20/20, 15/20, 20/20, 19/20 |
| std / explained variance, end | 0.0136 / 0.9996 | 0.0955 / 0.9713 |
| steps/s, wall | 9 773, 2 066 s | 7 903, 2 579 s |

### Evaluation 1 over the run (20 seeds per checkpoint)

| steps | G8 laps | G8 mean gates | G9 laps | G9 mean gates |
|---|---|---|---|---|
| 4M | 0/20 | 1.00 | 0/20 | 2.75 |
| 8M | 0/20 | 1.00 | 0/20 | 1.75 |
| 12M | 0/20 | 1.00 | 15/20 | 4.35 |
| 16M | 0/20 | 1.00 | 19/20 | 4.95 |
| 20M | 0/20 | 1.00 | **20/20** | **5.00** |

## Conclusions (measured)

1. **Spawning along the track is what makes the task learnable, not a speed-up.** The two runs
   differ only in the initialisation and the outcome is 0/20 against 20/20 laps. G8 never passed two
   gates from the pad in ~220 000 episodes.
2. **G8 plateaus at exactly one gate from ~6M on, and the plateau is absolute**: identical eval 1 at
   4M, 8M, 12M, 16M and 20M (1.00 mean gates, all 20 seeds into obstacle 1 at 1.80-1.88 s), std
   collapsed to 0.0136, explained variance 0.9996. A deterministic trajectory that ends on an
   obstacle, fitted perfectly by the critic.
3. **G9 does not plateau and is still improving at 20M** (lap rate 0.88 -> 0.93 over the last 4M).
   It is *flat until ~8M* - eval 1 even falls from 2.75 to 1.75 gates between 4M and 8M - and then
   takes off between 8M and 12M.
4. **Therefore the 4M grid could not rank these settings.** G8 was picked for the first 20M run
   because its 4M eval 1 was 0.55 mean gates against G7's 0.35, a one-or-two-seed difference, and
   it is the setting that dead ends. The 4M signal that pointed the right way was evaluation 2
   (85% for G7 against 14% for G8), i.e. performance from spawns.
5. **Segment 1 stays the weakest leg even for the solved policy** (15/20 against 19-20/20), and it
   is the only segment whose spawns sit 0.15-0.18 m from a gate frame rather than >= 0.25 m,
   because the line gate 0 -> gate 1 lies 2.0 deg from gate 1's frame plane and 2.5 deg from
   gate 0's. The confound is still unresolved.

## Not measured / caveats

* **The comparison does not isolate `spawn_mode`.** G9 differs from the 4M G7 in two ways at once
  (20M instead of 4M, `"uniform"` instead of `"mid"`), so none of this says how much the spawn
  base point contributed. A 20M G7 would settle it and was not run.
* One seed (0) per run. No cross-seed check.
* Level 0 only, no perturbation (`VecThrustDegradeDelay` off), no command delay.
* The 5.26 s lap time is **not** comparable to the MPC's 18.75 s as a speed result: the MPC follows
  a fixed 18.75 s reference, so that number is the reference duration, not the controller's limit.
  The defensible statement is "the policy flies the track in 5.26 s where our MPC reference takes
  18.75 s".
* G9 keeps two deviations from Song et al. 2023: `crash_penalty=1` against 10, and a 0.25/0.75
  pad/track start mix instead of sampling the initial state along the whole trajectory. No
  initial-state buffer.
* Evaluation 2 always uses `spawn_mode="mid"` spawns, including for G9, so that all checkpoints
  are judged from the same 80 positions. G9 was never evaluated from the `"uniform"` distribution
  it trained on.
