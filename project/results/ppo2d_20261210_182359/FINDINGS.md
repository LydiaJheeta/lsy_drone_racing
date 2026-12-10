# Phase 2d: the edge at k=1 is a neighbourhood, and the failures are slow, not misaimed

Run on 2026-12-10 at 18:23:59, three stages, **96 seconds** in total. Driver `rl/phase2d.py`,
18 tests in `tests/test_rl_phase2d.py`. No training: this phase only evaluates the checkpoints
phases 2b and 2c already produced.

Phase 2c ended with one measurement nobody predicted - G12's nominal cell is its worst cell, 21
laps of 50, while `d=1, k=1` is 50/50 and every degraded cell is at 49 or 50 - and one hypothesis
about it: `k_end = 1.0` has probability zero under `U(0.45, 1.0)`, so the undegraded world is out
of G12's training distribution and the policy pre-compensates for a scale it does not get. This
phase runs the two cheap checks on that, and nothing else. **G13 - the clean test, a policy trained
with an atom at exactly 1.0 - was deliberately not trained.**

## Measured

### 1. The failure is a neighbourhood of k=1, not the nominal cell

d=0, 50 worlds a cell, Wilson 95%, same evaluation path as every other grid in the study.

| policy | k=1 | k=0.99 | k=0.97 | k=0.95 | k=0.9 | k=0.8 |
|---|---|---|---|---|---|---|
| G11 | 50/50 [0.93, 1.00] | 50/50 [0.93, 1.00] | 50/50 [0.93, 1.00] | 50/50 [0.93, 1.00] | 50/50 | 50/50 |
| **G12** | **21/50 [0.29, 0.56]** | 28/50 [0.42, 0.69] | 30/50 [0.46, 0.72] | 41/50 [0.69, 0.90] | 49/50 | 50/50 |

(The k=0.9 and k=0.8 columns are phase 2c's, measured on the same worlds, and are here for the
shape of the recovery.)

G12's rate rises monotonically as the command scale leaves 1.0: **0.42, 0.56, 0.60, 0.82, 0.98,
1.00**. A **one percent** reduction of commanded thrust recovers seven episodes; a five percent
reduction recovers twenty. G11, whose training support stops at 0.6, is at 1.00 through all of it.

This is the predicted shape. A policy that has never been shown `k = 1.0` should do worst exactly
at 1.0 and recover as soon as the world moves into the support it was trained on, which is what
the four cells show. It is **evidence about the shape of the edge, not a test of the mechanism**:
the same curve would be produced by anything that makes undegraded thrust specifically harmful,
and only G13 would separate those.

### 2. At the last gate they share, the failures are not misaimed. They are slow.

Both groups are the same 50 worlds of G12's nominal cell. `n_gates_passed` counts gates **passed**,
so a failure with `n_gates = 3` crossed the third gate and then struck a gate on the way to the
fourth; the third crossing is the last state the two groups share. The crossing state is
interpolated onto the gate plane rather than sampled at the step after it.

| quantity at the gate-3 crossing | successes (n=21) | failures (n=29) | difference | d |
|---|---|---|---|---|
| lateral offset (m) | 0.061 +- 0.011 | 0.058 +- 0.012 | -0.003 | -0.28 |
| vertical offset (m) | 0.140 +- 0.003 | 0.140 +- 0.004 | +0.000 | +0.04 |
| clearance to the frame (m) | 0.060 +- 0.003 | 0.060 +- 0.004 | -0.000 | -0.04 |
| **speed (m/s)** | **0.311 +- 0.032** | **0.241 +- 0.056** | **-0.070** | **-1.52** |
| through-gate speed (m/s) | 0.300 +- 0.034 | 0.227 +- 0.060 | -0.073 | -1.50 |
| lateral speed (m/s) | -0.021 +- 0.026 | -0.040 +- 0.034 | -0.018 | -0.60 |
| vertical speed (m/s) | 0.069 +- 0.018 | 0.053 +- 0.023 | -0.016 | -0.77 |
| tilt from vertical (deg) | 12.35 +- 0.74 | 12.65 +- 1.00 | +0.295 | +0.33 |
| time of the crossing (s) | 4.466 +- 0.057 | 4.503 +- 0.063 | +0.037 | +0.61 |

`d` is Cohen's d, the difference of the means over the pooled standard deviation.

**The geometry is identical.** Lateral offset, vertical offset and clearance to the gate frame
agree to the third decimal, |d| <= 0.28, and both groups cross 6 cm inside a 20 cm half-opening.
Whatever goes wrong, the failures are not arriving at gate 3 off-line.

**The velocity is not.** The failures cross 23% slower, d = -1.5, and 37 ms later. The separation
is real but not clean: the two speed ranges overlap ([0.251, 0.372] against [0.088, 0.353]), 13 of
the 29 failures are faster through gate 3 than the slowest success, and the best single threshold
on gate-3 speed alone classifies 80% of the 50 episodes. **Gate-3 speed is a strong signal and not
a sufficient one.**

### 3. Gate 3 is the slow point of the track, and G12 is slower than G11 everywhere on it

Mean speed at each gate crossing, nominal cell, same 50 worlds.

| gate | G11 (all 50 lap) | G12, the 21 laps | G12, the 29 failures |
|---|---|---|---|
| 1 | 2.83 +- 0.04 | 2.89 +- 0.05 | 2.88 +- 0.04 |
| 2 | 2.02 +- 0.04 | 1.58 +- 0.04 | 1.59 +- 0.04 |
| **3** | **0.47 +- 0.07** | **0.31 +- 0.03** | **0.24 +- 0.06** |
| 4 | 2.56 +- 0.04 | 2.49 +- 0.03 | - |
| 5 | 3.15 +- 0.07 | 2.91 +- 0.05 | - |

Two things to take from this.

**The track has a near-stop at gate 3.** Every policy crawls through it: 0.47 m/s for G11, 0.31 for
G12, against 2 to 3 m/s at every other gate. That is where hovering authority matters most, and it
is where G12's episodes split.

**G12 is already 22% slower than G11 at gate 2**, where both groups of G12 agree with each other
(1.58 and 1.59) and the failures have not yet separated. The two groups of G12 are
indistinguishable at gates 1 and 2 and separated at gate 3, so the divergence happens in the
segment between them, not at the start of the lap.

## What this supports, and how far

* **Measured:** G12's nominal failure is specific to the immediate neighbourhood of `k = 1`, and
  recovers monotonically and quickly as the scale drops. G11 shows nothing of the sort.
* **Measured:** the failures are not geometrically different from the successes at the last gate
  they share. They are slower through it, by a margin that separates the groups but overlaps.
* **Measured:** G12 flies the whole middle of the track slower than G11, failures or not, which is
  the per-gate form of the 15.9% lap-time cost phase 2c measured.
* **Hypothesis, still:** that the cause is pre-compensation - that G12, trained where thrust is
  always scaled down, asks for more than it needs and gets more than it asked for at `k = 1`.
  Everything above is consistent with it. Nothing above measures the command the policy issues
  against the command the same state would get from G11, and that comparison is the next cheap
  step: the two policies' commanded thrust over the segment from gate 2 to gate 3, same worlds,
  same states.
* **Not run on purpose:** G13 on `U(0.45, 1.0]` with an atom at 1.0, which is the test that would
  settle it.

## Unverified

* **The 37 ms difference in crossing time is reported, not explained.** It could be the cause of
  the lower speed or its consequence.
* **The crash itself was not localised.** `cause = gate` with three gates passed means the drone
  struck gate geometry on the way to the fourth; which gate, and where on it, is not recorded.
  The episode rows carry the cause, not the final position.
* **The gate-3 speed threshold is descriptive.** It was chosen after seeing the data, on the same
  50 episodes, so 80% is an in-sample number and not a predictor.
* **Nothing here was run at more than one training seed**, which is the standing limitation of
  every number in the project; `rl/run_seeds.sh` is written to address it and has not been run.
