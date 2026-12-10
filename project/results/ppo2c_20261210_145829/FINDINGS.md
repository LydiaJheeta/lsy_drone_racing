# Phase 2c: the cliff is the hover floor, and this MPC's reference cannot be sped up

Run on 2026-12-10, 14:58:54 to 18:04:04, three hours five minutes, all five stages OK.
Driver `rl/phase2c.py`, runner `rl/run_phase2c.sh`, 24 tests in `tests/test_rl_phase2c.py`.

Phase 2c asked three things.

1. **Is the collapse at `k_end = 0.55` the edge of the training distribution?** G11 was trained
   with `k_end ~ U(0.6, 1.0)` and died just below 0.6, which is the sort of coincidence that
   usually means the model only knows what it was shown. G12 is the test: the same recipe, warm
   started from G11, 10M more steps, with the range widened to `U(0.45, 1.0)`. If the cliff is the
   training edge it should follow the edge down to about 0.45.
2. **What does the command scale read at the finish line**, for successful episodes below
   `k = 0.532`, where maximum thrust no longer holds hover?
3. **Where is the speed-robustness front?** The MPC's reference duration `T_traj` is its speed
   knob, so T in {18.75, 16, 14, 12} x {default, rpy30} gives eight points of a speed sweep, and
   the three policies give three more.

Everything below is 50 seeds a cell, Wilson 95% score intervals, and the uniform `T_end` rule:
each grid's nominal cell runs first and its measured mean lap becomes the ramp duration for that
grid's other cells, so every controller is degraded over its own lap rather than over a shared
clock.

## Stages

| stage | what | wall | estimated beforehand |
|---|---|---|---|
| a | G12: 10M warm start from G11, `k_end ~ U(0.45, 1.0)` | 1311 s | 22-26 min, **correct** |
| b | G12 on the full 12-cell grid | 45 s | ~45 s, correct |
| c | `k_end` in {0.5, 0.45} x d in {0,1,2}, four controllers | 1258 s | 12-30 min, correct |
| d | the front: 3 policy k-curves + 8 MPC points | **8511 s** | 85-120 min, **under by 18%** |
| e | summary, front table, plot | 9 s | ~1 min, correct |

Stage d ran 142 minutes against a 100-minute central estimate. The estimate was built from a probe
at T=12, where episodes average 336 steps of the 548 a full lap needs because failures end early.
It generalised badly: at T=16 and T=18.75 the MPC succeeds far more often, so its episodes run to
full length. Estimating the slow, reliable points from the fast, failing one biased the whole
projection down. The 2-hour gate the user set was for item 3 alone, which came in at 142 min; had
the estimate been right, it would have been reported and held instead of started.

## Measured

### 1. The cliff does not follow the training range. It stops at the hover floor.

| cell | G11, `U(0.6, 1.0)` | G12, `U(0.45, 1.0)` |
|---|---|---|
| d=0, k=0.55 | 13/50 [0.16, 0.40] | **49/50 [0.90, 1.00]** |
| d=1, k=0.55 | 0/50 [0.00, 0.07] | **50/50 [0.93, 1.00]** |
| d=2, k=0.55 | 0/50 [0.00, 0.07] | **50/50 [0.93, 1.00]** |
| d=0, k=0.50 | 0/50 | 0/50 |
| d=1, k=0.50 | 0/50 | 0/50 |
| d=2, k=0.50 | 0/50 | 0/50 |
| d=0,1,2, k=0.45 | 0/50 each | 0/50 each |

Widening the range bought the entire `k = 0.55` column, including the two delay cells G11 could
not fly at all, and bought **nothing** below it.

Across the whole phase, **1750 episodes were run with `k_end` below 0.5325, spread over 15 grids
and every controller in the study - three policies and the MPC at four speeds and two weightings.
Zero succeeded.** At `k_end = 0.55`, one notch above, 149 of 150 succeeded.

The arithmetic says why this is not a property of any controller. Hover needs 0.4258 N against a
0.8 N ceiling, so the scale below which full thrust cannot hold the drone up is
`k = 0.4258 / 0.8 = 0.53225`.

* k = 0.55 gives 0.440 N, **3.3% above hover**. G12 flies it 149 times out of 150.
* k = 0.50 gives 0.400 N, **6.1% below hover**. Nothing flies it, ever.

A limit that sits astride 0.532 with no transition region, that is identical for a neural policy
and for an acados MPC, and that does not move when the training distribution moves 0.15 past it,
is the physics of the vehicle and not a property of the controller. G11's cliff at 0.55 looked
like the training edge because its training edge happened to sit within 0.07 of the real floor.

### 2. k(t) at the finish line, for successful episodes with `k_end < 0.55`

**The set is empty.** `k_at_finish.csv` has a header and no rows. There are no successful episodes
below 0.55 to report a finishing scale for, in any controller, at any delay.

That emptiness answers the question behind the question. If some runs below the floor had been
finishing, the explanation would have been that the lap ends before the ramp reaches its final
value - that `min(t/T_end, 1) < 1` and the drone never actually flew at the lethal scale. That is
not what happens. Nothing gets through.

The nearest live case is `k_end = 0.55`, just above the floor. G12's successful laps there run
6.484 s (d=0), 6.513 s (d=1) and 6.582 s (d=2) against `T_end = 6.365 s`, so every one of them is
**longer than the ramp**: `min(t/T_end, 1) = 1` and **k at the finish line is exactly 0.55**,
0.440 N, in all 149. G12 flies the last 0.1 to 0.2 s of those laps with 3.3% of margin over hover,
and does not lose a single episode to it.

### 3. Widening the range costs 15.9% of lap time

| policy | domain randomization | nominal lap | vs G11 |
|---|---|---|---|
| G9 | none | 5.271 +- 0.198 s | -4.0% |
| G11 | `k_end ~ U(0.6, 1.0)`, d in {0,1,2}, `T_end ~ U(4,8)` | 5.492 +- 0.038 s | - |
| G10 | as G11, trained from scratch | 6.176 +- 0.030 s | +12.4% |
| **G12** | **as G11 but `k_end ~ U(0.45, 1.0)`** | **6.365 +- 0.059 s** | **+15.9%** |

G12 is now the slowest policy in the family, slower even than G10, which learned the same task
from scratch instead of warm starting. The trade is clean and legible: 0.87 s a lap buys the
`k = 0.55` column, which is the last 3% of thrust above the floor.

Within G12 the perturbations themselves stay cheap - the worst cell costs +4.0% against its own
nominal (d=2, k=1), and `k = 0.55` costs +1.9% to +3.4%. The price of robustness is paid once, in
training, not per episode.

### 4. G12's nominal cell is its worst cell, 21/50, and a one-step delay fixes it

| d=0 | k=1 | k=0.9 | k=0.85 | k=0.8 | k=0.7 | k=0.6 | k=0.55 |
|---|---|---|---|---|---|---|---|
| G12 | **21/50 [0.29, 0.56]** | 49/50 | 50/50 | 50/50 | 50/50 | 49/50 | 49/50 |

Meanwhile `d=1, k=1` is 50/50 and `d=2, k=1` is 48/50. A one-step command delay repairs the cell
that no perturbation at all breaks. What is measured about the 29 failures:

* all 29 pass **three gates of five** and then strike a gate on the way to the fourth
  (`cause = gate`, `n_gates = 3`, which counts gates *passed*); none times out;
* their p99 commanded thrust is 0.789 N against 0.788 N for the 21 successes, both pinned at the
  0.8 N ceiling, so the failing runs are not short of thrust;
* the count is 21/50 in `grid_G12` and 21/50 in `grid_G12_kcurve`, two separate evaluations of the
  same seeds, so it is deterministic rather than a 50-seed fluke;
* the curve is not noisy around it: 0.42 at k=1 and 0.98 at k=0.9 is a step, not a trend.

This is the one result of phase 2c that was not predicted by anything in phase 2b, and it is a
caution about the whole method: a policy trained under `U(0.45, 1.0)` is tuned for a world where
thrust is *always* degraded, and the undegraded world is now out of distribution for it. The
robustness grid as designed cannot see this, because it treats `d=0, k=1` as the reference cell
that everything else is compared against.

### 5. The front: the MPC cannot be made fast, and the retuned weights only help it slow

`front.csv`, plotted in `front.png` / `front.pdf`. Rates are out of 50; the k-curve is at d=0.

| controller | nominal lap | k=1 | 0.9 | 0.8 | 0.7 | 0.6 | 0.5 | critical k | d=1 | d=2 |
|---|---|---|---|---|---|---|---|---|---|---|
| G9 | 5.271 s | 1.00 | 1.00 | 0.84 | 0.00 | 0.00 | 0.00 | 0.9 | 0.06 | 0.00 |
| G11 | 5.492 s | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | **0.6** | **1.00** | **0.96** |
| G12 | 6.365 s | 0.42 | 0.98 | 1.00 | 1.00 | 0.98 | 0.00 | 0.6 (dip) | **1.00** | **0.96** |
| MPC T=18.75 default | 17.125 s | 0.96 | 0.96 | 1.00 | 0.98 | 0.96 | 0.00 | 0.6 | 0.00 | 0.00 |
| MPC T=18.75 rpy30 | 17.121 s | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.6 | 0.92 | 0.00 |
| MPC T=16 default | 14.627 s | 0.88 | 0.86 | 0.90 | 0.86 | 0.94 | 0.00 | 0.6 (never >=0.9 at k=1) | 0.00 | 0.00 |
| MPC T=16 rpy30 | 14.627 s | 1.00 | 1.00 | 1.00 | 0.98 | 0.96 | 0.00 | 0.6 | 0.58 | 0.00 |
| MPC T=14 default | 12.798 s | 0.80 | 0.78 | 0.70 | 0.74 | 0.58 | 0.00 | **none** | 0.00 | 0.00 |
| MPC T=14 rpy30 | 12.789 s | 0.64 | 0.64 | 0.64 | 0.60 | 0.58 | 0.00 | **none** | 0.32 | 0.00 |
| MPC T=12 default | 10.977 s | 0.60 | 0.42 | 0.68 | 0.50 | 0.48 | 0.00 | **none** | 0.00 | 0.00 |
| MPC T=12 rpy30 | 10.976 s | 0.10 | 0.08 | 0.08 | 0.06 | 0.06 | 0.00 | **none** | 0.12 | 0.00 |

Four things this settles, and one boundary on the first of them.

**This MPC's speed knob buys nothing.** Going from T=18.75 to T=12 takes the lap from 17.1 s to
11.0 s, a 36% cut, and takes the *nominal* success rate from 0.96 to 0.60 with default weights and
from 1.00 to 0.10 with rpy30. The fastest MPC point in the study is still **1.7x slower than the
slowest policy** and fails two laps in five without any perturbation at all. There is no setting of
`T_traj` at which this MPC reaches policy lap times, so the two families do not overlap on the
speed axis and the "front" is really two clusters.

**What that claim covers, and what it does not.** The statement is about **this** controller:
`my_mpc.py` tracks a `CubicSpline` through hand-chosen waypoints, parameterised uniformly over
`[0, T_traj]` (`my_mpc.py:263-289`), and `T_traj` is the only speed knob it has. Lowering it is a
uniform time rescale of **one fixed geometric path**: the same curve, flown with velocities scaled
by `18.75 / T` and accelerations by `(18.75 / T)^2` everywhere along it, including wherever that
hand-drawn path is tighter than it needs to be. The collapse measured above is therefore the
collapse of *time-rescaling a fixed reference*, and it says nothing about model predictive control
in general.

In particular it is **not** a measurement of the time-optimal formulation the paper uses, where the
path itself is planned for the speed rather than replayed faster, and where the solver is free to
cut a wider line through a corner it would otherwise have to decelerate for. A time-optimal MPC
would have to be built and measured before anything here could be read as "MPC is slower than
PPO". What is measured is narrower and still useful: **the reference this project's MPC tracks
cannot be sped up by rescaling it, so the lap times in the comparison table are not a free
parameter that could be tuned to close the gap.**

**The retuned weights invert.** rpy30 is strictly better than default at T=18.75 (1.00 vs 0.96
nominal, 0.92 vs 0.00 at d=1) and at T=16 (1.00 vs 0.88, 0.58 vs 0.00), and strictly worse at
T=14 (0.64 vs 0.80) and catastrophically worse at T=12 (0.10 vs 0.60). The weighting was tuned
against the slow reference and does not transfer to the fast one. Any claim of the form "rpy30 is
the better MPC" has to carry the `T_traj` it was measured at.

**Critical k is a bad discriminator here, and the delay column is a good one.** Six of the eleven
points sit at exactly 0.6, four have no critical k at all, and only G9 reports anything else, because 0.6 is the lowest value on
the curve above the hover floor and 0.5 is below it: the axis mostly reports "did this controller
clear the physical floor". The d=1 column spans the full range instead - 1.00, 1.00, 0.92, 0.58,
0.32, 0.12, 0.06, 0.00 - and separates every controller in the study. The second panel of the
figure is the one that carries the argument; the first mainly shows that the floor is universal.

**Two curves are not monotone**, which is why `critical_k_monotone` and `curve_monotone` sit in
`front.csv` next to the literal definition. G12 dips at k=1 (item 4), and MPC T=16 default wanders
0.88, 0.86, 0.90, 0.86, 0.94 without a trend; for it the literal critical k is 0.6 while the
monotone reading is "none", because its own nominal cell is already under 0.9. Those are different
claims about the same curve and the table reports both rather than picking one.

### 6. How G12 pays for the cells below 0.6

G12's commanded thrust at d=0, over successful episodes (the demand, before `k(t)` and before the
clip):

| cell | p50 | p90 | p99 | % > 0.64 N | % >= 0.79 N | longest saturated stretch |
|---|---|---|---|---|---|---|
| k=1 | 0.443 N | 0.691 N | 0.788 N | 13.7% | 0.60% | 38 ms |
| k=0.85 | 0.488 N | 0.703 N | 0.789 N | 16.3% | 0.74% | 47 ms |
| k=0.7 | 0.545 N | 0.729 N | 0.790 N | 27.3% | 1.10% | 70 ms |
| k=0.55 | 0.640 N | 0.772 N | 0.791 N | 50.0% | 2.03% | 106 ms |

The policy answers a falling scale by asking for more: the median demand climbs 44% from k=1 to
k=0.55 while the p99 does not move, because the p99 is already at the ceiling. By k=0.55 half of
all commanded steps are above 0.64 N and the longest unbroken saturated stretch has tripled. This
is the compensation working exactly as the mechanism predicts, and it is also why there is nothing
left below the floor: the demand side has already run out of ceiling.

For scale, at their nominal cells G11 sits at p50 0.480 N with a 20 ms longest stretch and both
MPC points at 0.43-0.46 N with 20 ms, so G12 at k=0.55 holds the ceiling five times longer than
either. It is not the longest in the study, though: G10's *nominal* cell runs 320 ms, three times
G12's worst, which is its own open question and one phase 2b already flagged.

### 7. Consistency checks that passed

* G11's nominal cell here, 5.4924 s and 50/50, reproduces phase 2b to four digits through the new
  `k_ends` code path, and its d=1 and d=2 nominal cells reproduce 50/50 and 48/50.
* MPC default and rpy30 nominal cells reproduce 17.125 s / 48 of 50 and 17.121 s / 50 of 50.
* The four `k_end` values phase 2b and the T=18.75 front curve share agree within one episode.
* G9's k-curve reproduces its phase 2a and 2b behaviour: 1.00 at k=0.9, 0.84 at 0.8, 0.00 at 0.7.

## Decisions taken without asking

1. **T=18.75 was added to the front**, which was specified as T in {16, 14, 12}. Without it the
   MPC's own baseline would have been compared on `{1.0, 0.85, 0.7, 0.55}` from phase 2b against a
   `{1.0, 0.9, 0.8, 0.7, 0.6, 0.5}` curve for the other points. It cost about 20 minutes and gave
   the four-cell consistency check in item 7.
2. **Critical k is reported under the literal definition given** (smallest measured k with rate
   >= 0.9), with `critical_k_monotone` and `curve_monotone` beside it rather than instead of it.
3. **The extra `k_end` cells were run at all three delays**, six cells a controller rather than
   two, so they drop into the existing 12-cell table as two more columns.
4. **The policy k-curves were run at d=0 only.** Their d=1 and d=2 numbers already exist at n=50
   under the same `T_end` rule, in phase 2b for G9 and G11 and in stage b here for G12.
5. **Points with no critical k are drawn on a separate "none" row below the axis**, not at 0.5,
   so they cannot be read as "critical k = 0.5". Four of eleven points land there.
6. **`PROGRESS.md` was written mid-run and is kept**, marked superseded, as the record of what was
   known at 16:45 with stage d half finished.

## Unverified

* **Why G12 fails at k=1 is a hypothesis.** `k_end = 1.0` has probability zero under
  `U(0.45, 1.0)`, so the policy has never flown with undegraded thrust and plausibly pre-
  compensates for a scale it no longer gets, losing the segment after gate 3. Everything measured
  here is consistent with that and none of it tests it. The cheap test is a G12 evaluation at
  k = 0.99 and 0.95; the clean test is a G13 trained on `U(0.45, 1.0]` with an atom at exactly 1.0.
  **The cheap one has since been run** - `results/ppo2d_20261210_182359/FINDINGS.md`: the rate goes
  0.42, 0.56, 0.60, 0.82 at k = 1, 0.99, 0.97, 0.95 while G11 stays at 1.00 throughout, so the
  failure is a property of the immediate neighbourhood of 1.0 and not of the nominal cell. G13 is
  still not trained.
* **The hover floor is inferred from arithmetic and a 0-of-1750 boundary, not from a trace.** No
  altitude or delivered-thrust trace below k=0.53 has been examined to confirm the drone is simply
  sinking. The traces are in each grid's `thrust_traces.npz`, which is gitignored but on disk.
* **Gate 3 is not characterised.** It is where G12 fails nominally, and it would be worth knowing
  whether it is the gate the other policies also lose, and what is geometrically special about it.
* **The MPC's collapse at T=12 is not diagnosed.** Whether the solver is failing, hitting its
  iteration limit, or tracking a reference that is simply infeasible for the vehicle is not
  recorded; `conditions.csv` has the per-episode causes but no solver diagnostics.
* **The front has no policy points between 6.4 s and 11.0 s**, so the "two clusters" reading
  describes the measured points honestly but says nothing about the gap. A policy trained with a
  lap-time penalty, or an MPC at T=8, would fill it.
* **No time-optimal MPC was built or measured.** Every MPC point here is the same hand-drawn
  waypoint spline at a different duration, so "the MPC has no fast setting" is a statement about
  that reference and not about the method. This is the single largest gap between what this phase
  measured and what the paper compares against.
* **Nothing has been run on hardware**, and the delay model is still a fixed integer step count
  rather than a measured latency distribution.
