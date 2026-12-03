# PPO phase 1c: initialisation along the track, and the crash penalty (2026-12-03)

> **CORRECTION, added after the lap accounting of the second brief was applied
> (`rl.phase1c.resummarize`, no retraining).** A **lap** counts only for an episode that started
> at the nominal start. G7's "10.9% of training episodes complete a lap" below was the rate over
> ALL episodes; split by start type it is **0.0000 from the nominal start** (no nominal-start lap in
> any of the 2 441 updates) and **15.2% of its segment-spawn episodes completing the remaining
> `n_passes - i` passes**, which is not a lap. Likewise G7's "13 completed laps" in evaluation 2
> are 13 spawns in segment 3 that completed the remaining 2 passes. **No cell of phase 1c has ever
> completed a lap from the take-off pad.** Conclusion 2 below is corrected accordingly; the
> remaining tables and conclusions are unaffected. Note also that the remaining passes from
> segment `i` are `5 - i` on this track, not `4 - i`: `gate_order = [1,2,3,4,2]` has five
> passes because gate 2 is flown twice.

Grid of the phase-1c brief, 4M steps per cell, seed 0, N=256, level 0 nominal, no perturbation.
Base = phase-1b G2 (gamma 0.99, init_logstd -1, num_steps 32) plus ent_coef 0.001 and
gate_bonus 0. Two deterministic evaluations per cell: (1) from the nominal start, seeds 0-19,
through `common.run_episode` as in phase 1b; (2) from spawns, 20 per segment, fixed spawn seed
12345 and episode seeds `100*segment + k`. Code and the full method in `project/README.md`
("PPO phase 1c").

| cell | init_mode | crash penalty |
|---|---|---|
| G6 | segments, p_nominal 0.25 | 10 |
| G7 | segments, p_nominal 0.25 | 1 |
| G8 | nominal | 1 |

## Deviations from Song et al. 2023 (declared)

* **crash penalty 1 instead of 10** in G7 and G8. The finish bonus stays +10, so the terminal
  terms are asymmetric (+10 / -1), which the paper's are not.
* **p_nominal = 0.25**: a quarter of the episodes still start on the take-off pad, instead of
  sampling the initial state along the whole reference trajectory.
* **No initial-state buffer**: spawns come from a fixed geometric distribution per segment (segment
  midpoint + U(-0.15, 0.15) m per axis, z >= 0.2 m, hover), not from states the policy itself
  reached.
* **Segment 1 cannot satisfy the 0.25 m clearance rule of the brief** on this track: its midpoint
  (0.775, 0.50, 0.95) lies 0.013 m from the collision frame of gate 1 (which is rotated 2.35 rad,
  so its plane cuts across the segment) and the jitter box cannot reach 0.25 m - the best
  attainable over 20 000 draws is 0.182 m, i.e. the acceptance rate is exactly 0. The sampler
  therefore draws 200 candidates and keeps the roomiest when none is accepted. For that one
  segment the spawn distribution is "best of 200", not plain midpoint + jitter, and its spawns sit
  0.148-0.182 m from the gate frame. Segments 0, 2 and 3 meet the rule (0.253-0.643 m).

## Measured

### Grid

| cell | gates gained / episode, end of training (tail 10) | laps in training | causes (tail 10) | std end | expl. var | steps/s | eval 1 (nominal, seeds 0-19) | eval 2 (80 spawns) |
|---|---|---|---|---|---|---|---|---|
| G6 segments, crash 10 | nominal 0.00, segment 0.00 | 0% | timeout 86%, obstacle 14% | 0.133 | 0.05 | 9 357 | **0/20**, gates 0.00, 20 timeouts | **0/80** pass their gate (0/20 per segment); 60 timeouts, 20 obstacle |
| G7 segments, crash 1 | nominal 0.41, segment 1.16 | **0% laps** (15.2% of segment episodes complete the remaining passes) | gate 68%, obstacle 21% | 0.054 | 0.91 | 7 951 | 0/20, gates **0.35**, 20 gate collisions | **68/80 = 85%** pass their gate, 13 complete the remaining passes |
| G8 nominal, crash 1 | nominal 0.58, (no segment episodes) | 0% | obstacle 54%, gate 42%, oob 3% | 0.048 | 1.00 | 10 230 | 0/20, gates **0.55**, 9 gate + 11 obstacle | 11/80 = 14% pass their gate |

Wall time 392-508 s per cell. Machine: 8 CPUs, no GPU, nothing else of this project running.

### Eval 2, per segment (share that passes the target gate / gates gained / laps)

| segment (target gate) | G6 | G7 | G8 |
|---|---|---|---|
| 0 start -> gate 0 | 0/20, +0.00 | **20/20, +1.00** | 11/20, +0.55 |
| 1 gate 0 -> gate 1 | 0/20, +0.00 | 8/20, +0.80 (12 gate collisions) | 0/20, +0.00 |
| 2 gate 1 -> gate 2 | 0/20, +0.00 | **20/20, +1.25** | 0/20, +0.00 |
| 3 gate 2 -> gate 3 | 0/20, +0.00 | **20/20, +1.65, 13 of 20 complete the remaining 2 passes in 3.04-3.20 s** | 0/20, +0.00 |

## Conclusions (measured, not inferred)

1. **The crash penalty, not the initialisation, is what blocked phase 1b.** G6 (spawns, penalty 10)
   gains 0.00 gates per episode and converges back to hovering until truncation (86% timeouts),
   exactly like phase-1b G1/G3, even though a quarter of its episodes start 0.4-0.9 m in front of
   the target gate. G8 keeps the phase-1b nominal start and changes only the penalty from 10 to 1:
   it reaches 0.58 gates gained per episode and a nominal eval of 0.55 mean gates, where every
   phase-1b cell measured 0.00.
2. **Both effects together are what finishes a gate sequence - but never from the pad.** Only G7
   (spawns *and* penalty 1) ever reaches the end of the sequence, and only from a spawn: 15.2% of
   its segment episodes in training and 13 of the 20 segment-3 spawns in evaluation 2, the latter in
   3.04-3.20 s. Its nominal-start lap rate is 0.0000, as is G6's and G8's. No cell completes a lap.
3. **Hovering stops being the optimum once a crash costs 1.** The termination causes flip
   completely: timeouts go from 86% (G6) to 0.2% (G7) and 0% (G8), and crashes into gates and
   obstacles take their place. Taking the risk is now worth it.
4. **From spawns the policy is far better than from the pad, and that gap does not close.** G7
   passes 85% of spawn gates but 0/20 nominal evaluations; it crashes into gate 0 after 1.4 s or
   into gate 1 after 3.6 s. The take-off phase is a distinct problem the segment spawns do not
   train, and with p_nominal = 0.25 only ~15 of ~52 episodes per update start on the pad.
5. **Segment 1 is the hard one for every cell**, and it is also the one whose spawns are 0.15-0.18 m
   from the gate-1 frame instead of >=0.25 m. G7 passes 8/20 there against 20/20 elsewhere, and all
   12 failures are collisions with a gate. The confound is unresolved: the spawn geometry and the
   difficulty of that leg cannot be separated from these runs.
6. **The critic follows.** explained_var is 0.91 (G7) and 1.00 (G8) against 0.05 in G6, whose
   returns are the near-constant value of hovering.

## Criterion D and the 20M run

Both G7 and G8 meet the criterion: G8 through eval 1 (0.55 > 0.5 mean gates), G7 through eval 2
(85% >= 50%) and through the laps it completes. The brief orders candidates **by eval 1 first**;
eval 1 gives 0 laps for both, then 0.55 (G8) against 0.35 (G7) mean gates, so the rule selects
**G8**, and the 20M run was started with G8's setting
(`results/ppo1c20m_20261203_162814/G8/`, checkpoints every 244 updates = ~2M steps).

**This is worth re-reading before trusting the 20M run.** By every measure other than eval 1's mean
gates, G7 is the stronger cell: it is the only one that completes laps (in training and from
spawns), its eval-2 rate is 85% against 14%, and the difference in eval 1 (0.55 vs 0.35 mean gates
over 20 seeds, 0 laps either way) is one or two seeds wide. The brief's ordering was followed
literally; re-running with G7 is one command.

## Hypotheses, untested

* The nominal-start gap of conclusion 4 is a take-off problem: a lower p_nominal would make it
  worse, a higher one would trade away the segment performance. Untested.
* The asymmetric terminal pair (+10 / -1) may be what works, rather than the small penalty as such;
  a run with +10/-10 but *scaled progress* would separate the two. Untested.
* Segment 1's 40% could be the spawn clearance (0.15-0.18 m from the frame) or the leg itself
  (gate 0 -> gate 1 is the shortest and the only one where the next gate's plane crosses the
  segment). Spawning that segment at a different point along the line would separate them.
  Untested.
* A terminal term on truncation is no longer obviously needed, since hovering stopped being the
  optimum on its own. Untested.
