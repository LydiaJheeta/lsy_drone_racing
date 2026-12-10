"""Phase 2a: robustness of a trained policy under command delay and thrust degradation.

The policy is evaluated *as trained* - phase 1c trained without any perturbation
(`perturb=None`), so everything here measures zero-shot transfer, not domain randomization.

The perturbation is applied with `rl.vec_perturb.VecThrustDegradeDelay`, which has the same
semantics as the single-env `project/wrapper.py` used for every MPC round: per step `n` of a
world's episode (`t = n / freq`) the command issued `d` steps ago is taken (the episode's first
command while the buffer fills), its thrust is multiplied by
`k(t) = 1 + (k_end - 1) * min(t / T_end, 1)`, and the result is clipped to the attitude bounds.
Degenerate ranges (`k_end_range=(k, k)`, `delay_range=(d, d)`) make it deterministic per world,
i.e. exactly `ThrustDegradeDelay(k_end=k, delay=d)`.

### `T_end` is a decision, not a detail

`T_end` is the time over which k falls from 1.0 to `k_end`, and `wrapper.py` requires it to be the
reference duration of the experiment so that one lap sees the whole drop. Every MPC round used
`T_end = T_traj`, the duration of the MPC's spline. A policy has no reference trajectory, and it
laps in ~5.3 s instead of 18.75 s, so the two readings of "the same k scenario" differ a lot:

* `T_end = 18.75` (`"mpc"`): literally the MPC's scenario. The policy finishes at t ~ 5.3 s, so it
  only ever sees k down to `1 + (k_end - 1) * 0.28` - for `k_end = 0.6` that is 0.89. The thrust
  drop is mostly never applied.
* `T_end = 5.3` (`"lap"`): the policy sees the full drop within its own lap, which is what the MPC
  saw within its own lap. This is the comparable stress, and the harsher one.

Both are reported. Neither alone is "the" answer, and the gap between them is the point.

### Thrust demand

Every episode also records the thrust the controller ASKS for - the mapped policy action at index
3, before `k(t)` and before the clip. `thrust_metrics` is the single definition, used here and for
the MPC in `rl.phase2b`, so the two controllers' columns compare.

The max and the margin `0.8 / max` do NOT separate the two controllers: both saturate the 0.8 N
ceiling (G9 commands 0.7938 N, the MPC 0.7999996 N), so both margins read 1.00. The columns that
do separate them describe the *distribution* of the demand and how long it stays at the ceiling:

* `thrust_p50`, `thrust_p90`, `thrust_p99` - percentiles of the commanded thrust (linear
  interpolation, numpy's default);
* `thrust_above_hi_pct` - share of steps strictly above `THRUST_HI = 0.64 N` (80% of the ceiling);
* `thrust_sat_pct` - share of steps at or above `THRUST_SAT = 0.79 N`, i.e. effectively saturated;
* `thrust_sat_run_max_ms` - the longest *uninterrupted* stretch at or above `THRUST_SAT`, in ms
  (steps / freq). A controller that touches the ceiling for one step has margin left; one that
  holds it for 400 ms has none, and the share alone cannot tell those apart.

`thrust_cmd_max` and `thrust_cmd_mean` are kept because they are in every earlier CSV, not because
they inform.

Per scenario the mean and the two shares are weighted by the number of commanded steps, the max
and the longest saturated run are the worst over the episodes, and the three percentiles are
computed over the POOLED steps of all episodes of the cell (an average of per-episode percentiles
is not a percentile). Pooling needs the raw traces, which `rollout` returns through its `traces`
out-parameter; without them the percentile columns are NaN.

### Trials

One vector env with `num_envs` worlds gives `num_envs` trials in parallel. The worlds differ
because `att_level0.toml` applies `env.disturbances.action` (normal, scale 0.001) and
`env.disturbances.dynamics` (uniform +-0.1) per world, and `randomize = false` keeps the track
fixed. Only each world's FIRST episode is recorded; autoreset episodes after it are discarded, so
no world contributes twice. `rollout` asserts that the trials are not all identical, because if
the per-world disturbances were shared the whole table would be one trial repeated `num_envs`
times.
"""

from __future__ import annotations

import csv
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
FREQ = 50.0
T_END_MPC = 18.75  # T_traj of every MPC round
T_END_LAP = 5.3  # measured G9 lap time, 5.26 s rounded to the wrapper's resolution
MAX_STEPS = 1600  # truncation is 1500 steps, so every episode ends inside this
THRUST_HI = 0.64  # N; 80% of the 0.8 N ceiling. Share of steps above it = how close to the limit.
THRUST_SAT = 0.79  # N; at or above this the command is effectively at the 0.8 N ceiling.
THRUST_PCTS = (50, 90, 99)  # the percentiles of the commanded thrust that are reported

THRUST_FIELDS = (
    "thrust_cmd_max", "thrust_cmd_mean", "thrust_p50", "thrust_p90", "thrust_p99",
    "thrust_above_hi_pct", "thrust_sat_pct", "thrust_sat_run_max_ms",
)
FIELDS = (
    "scenario", "delay", "k_end", "T_end", "t_end_mode", "n",
    "laps", "lap_rate", "ci_low", "ci_high",
    "lap_time_mean_s", "lap_time_std_s", "lap_time_min_s", "lap_time_max_s",
    "gates_mean", "causes", "n_distinct",
    # thrust the controller ASKS for (the command, before k(t) and before the clip), so it is
    # comparable between the policy and the MPC and against the 0.8 N ceiling. See the docstring:
    # the max does not separate the controllers, the distribution and the dwell at the ceiling do.
    *THRUST_FIELDS, "thrust_hi_N", "thrust_sat_N",
)
EPISODE_THRUST_FIELDS = ("n_cmd_steps", *THRUST_FIELDS)


def max_true_run(mask: Any) -> int:
    """Length of the longest run of consecutive True values in a boolean sequence."""
    m = np.concatenate(([False], np.asarray(mask, dtype=bool).ravel(), [False]))
    edges = np.flatnonzero(m[1:] != m[:-1])
    return int((edges[1::2] - edges[0::2]).max()) if edges.size else 0


def thrust_metrics(thrust: Any, freq: float = FREQ) -> dict[str, Any]:
    """One episode's thrust demand from its sequence of COMMANDED total thrusts (N).

    The same definition is used for the policy (the mapped action, before `k(t)` and before the
    clip) and for the MPC (`round3.recording_factory`'s commands), so the two columns compare.
    `thrust_sat_run_max_ms` is the longest uninterrupted stretch at or above `THRUST_SAT`, which
    is the one metric that says whether the controller has any instantaneous reserve left.
    """
    a = np.asarray(thrust, dtype=np.float64).ravel()
    if a.size == 0:
        nan = float("nan")
        return {"n_cmd_steps": 0, **{f: nan for f in THRUST_FIELDS}}
    p50, p90, p99 = (float(x) for x in np.percentile(a, THRUST_PCTS))
    sat = a >= THRUST_SAT
    return {
        "n_cmd_steps": int(a.size),
        "thrust_cmd_max": float(a.max()),
        "thrust_cmd_mean": float(a.mean()),
        "thrust_p50": p50, "thrust_p90": p90, "thrust_p99": p99,
        "thrust_above_hi_pct": float(100.0 * (a > THRUST_HI).mean()),
        "thrust_sat_pct": float(100.0 * sat.mean()),
        "thrust_sat_run_max_ms": 1000.0 * max_true_run(sat) / float(freq),
    }


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score 95% interval for `k` successes out of `n`. Returns (low, high)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p, z2 = k / n, z * z
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z2 / (4 * n * n)) / denom
    lo, hi = centre - half, centre + half
    # At k = 0 the two terms are equal in exact arithmetic, so the bound is 0 and the subtraction
    # above leaves rounding dust (~1e-17) that would be written to the CSV; likewise at k = n.
    if k == 0:
        lo = 0.0
    if k == n:
        hi = 1.0
    return (max(0.0, lo), min(1.0, hi))


def rollout(
    ckpt: str,
    num_envs: int = 50,
    delay: int = 0,
    k_end: float = 1.0,
    T_end: float = T_END_MPC,
    config: str = "att_level0.toml",
    seed: int = 0,
    device: str = "cpu",
    max_steps: int = MAX_STEPS,
    check_distinct: bool = True,
    traces: list[Any] | None = None,
) -> list[dict[str, Any]]:
    """Run one episode per world under a fixed `(delay, k_end, T_end)` and return the episodes.

    `traces`, if given, is appended one commanded-thrust array per world, in world order: the raw
    steps the pooled thrust percentiles of `summarize` need.
    """
    import torch

    from rl.env import CAUSE_NAMES, make_train_env, map_action
    from rl.ppo import Agent, load_agent  # noqa: F401  (Agent re-exported for callers)
    from rl.vec_perturb import THRUST_IDX

    perturb = None
    if not (delay == 0 and k_end == 1.0):
        perturb = {
            "T_end": float(T_end),
            "k_end_range": (float(k_end), float(k_end)),
            "delay_range": (int(delay), int(delay)),
            "freq": FREQ,
            "seed": seed,
        }
    env = make_train_env(num_envs, config=config, seed=seed, perturb=perturb, device=device)
    agent = load_agent(ckpt, device=device)
    n_passes = env.unwrapped.n_passes

    done_once = np.zeros(num_envs, dtype=bool)
    length = np.zeros(num_envs, dtype=np.int64)
    # thrust the policy commands, kept per world over that world's FIRST episode only
    thrust_trace = np.full((max_steps, num_envs), np.nan)
    out: list[dict[str, Any] | None] = [None] * num_envs
    try:
        obs, _ = env.reset(seed=seed)
        for step in range(max_steps):
            with torch.no_grad():
                action, _, _, _ = agent.get_action_and_value(
                    torch.as_tensor(np.asarray(obs), dtype=torch.float32), deterministic=True
                )
            raw = action.cpu().numpy()
            obs, _, terminated, truncated, info = env.step(raw)
            active = ~np.asarray(info["dummy"], dtype=bool)
            counting = active & ~done_once
            thrust = map_action(raw, env.att_low, env.att_high)[:, THRUST_IDX]
            thrust_trace[step, counting] = thrust[counting]
            length += counting
            done = (np.asarray(terminated) | np.asarray(truncated)) & active & ~done_once
            for w in np.flatnonzero(done):
                gates = int(np.asarray(info["n_gates_passed"])[w])
                success = bool(terminated[w] and gates >= n_passes)
                out[w] = {
                    "world": int(w),
                    "steps": int(length[w]),
                    "time_s": float(length[w]) / FREQ,
                    "n_gates": gates,
                    "success": success,
                    "timeout": bool(truncated[w] and not terminated[w]),
                    "cause": CAUSE_NAMES[int(np.asarray(info["cause"])[w])],
                    **thrust_metrics(thrust_trace[: step + 1, w][
                        ~np.isnan(thrust_trace[: step + 1, w])
                    ]),
                }
            done_once |= done
            if done_once.all():
                break
    finally:
        env.close()

    if traces is not None:
        for w in range(num_envs):
            col = thrust_trace[:, w]
            traces.append(col[~np.isnan(col)].copy())
    missing = [w for w, r in enumerate(out) if r is None]
    if missing:
        raise RuntimeError(f"{len(missing)} worlds did not finish an episode in {max_steps} steps")
    rows = [r for r in out if r is not None]
    if check_distinct and len({(r["steps"], r["n_gates"]) for r in rows}) == 1:
        raise RuntimeError(
            "every world produced an identical episode: the per-world disturbances are not "
            "independent, so these are not n independent trials"
        )
    return rows


def summarize(
    rows: list[dict[str, Any]], traces: list[Any] | None = None, **meta: Any
) -> dict[str, Any]:
    """Aggregate one scenario's episodes: lap rate with a Wilson CI, lap time, causes.

    `traces` are the episodes' raw commanded-thrust sequences, in any order. They are only needed
    for the pooled thrust percentiles; without them those three columns are NaN.
    """
    n = len(rows)
    laps = [r for r in rows if r["success"]]
    t = np.array([r["time_s"] for r in laps], dtype=float)
    lo, hi = wilson(len(laps), n)
    causes: dict[str, int] = {}
    for r in rows:
        if not r["success"]:
            causes[r["cause"]] = causes.get(r["cause"], 0) + 1
    nan = float("nan")
    return {
        **meta,
        "n": n,
        "laps": len(laps),
        "lap_rate": len(laps) / n if n else nan,
        "ci_low": lo,
        "ci_high": hi,
        "lap_time_mean_s": float(t.mean()) if t.size else nan,
        "lap_time_std_s": float(t.std(ddof=1)) if t.size > 1 else nan,
        "lap_time_min_s": float(t.min()) if t.size else nan,
        "lap_time_max_s": float(t.max()) if t.size else nan,
        "gates_mean": float(np.mean([r["n_gates"] for r in rows])) if n else nan,
        "causes": ";".join(f"{k}={v}" for k, v in sorted(causes.items())) or "-",
        # how many of the n trials are distinct episodes: n_distinct = 1 means every trial came
        # out the same, which is either a wiring bug (`rollout`'s check_distinct) or a scenario
        # in which every trial really does fail the same way. The column makes it visible.
        "n_distinct": len({(float(r["steps"]), float(r["n_gates"])) for r in rows}),
        **thrust_summary(rows, traces),
    }


def _column(rows: list[dict[str, Any]], name: str) -> Any:
    """A per-episode thrust column as a float array, or None if any episode lacks it."""
    vals = [r.get(name) for r in rows]
    if any(v is None or v == "" for v in vals):
        return None
    return np.array([float(v) for v in vals], dtype=float)


def thrust_summary(
    rows: list[dict[str, Any]], traces: list[Any] | None = None
) -> dict[str, Any]:
    """Thrust demand over a scenario's episodes (NaN when the episodes carry no thrust columns).

    How each column aggregates, and why:

    * `thrust_cmd_max` and `thrust_sat_run_max_ms` are the worst over the episodes: the longest
      saturated stretch of the cell is the longest one any single episode had;
    * `thrust_cmd_mean`, `thrust_above_hi_pct` and `thrust_sat_pct` are weighted by the number of
      commanded steps, so a long episode counts for more than a short one (the alternative - a
      mean of per-episode means - would let a two-step crash weigh as much as a full lap);
    * `thrust_p50/p90/p99` are computed over the POOLED steps of all episodes, which needs
      `traces`. Averaging per-episode percentiles would not be a percentile of anything, so
      without the traces these three are NaN rather than approximated.
    """
    nan = float("nan")
    have = [r for r in rows if r.get("n_cmd_steps") not in (None, "")]
    bounds = {"thrust_hi_N": THRUST_HI, "thrust_sat_N": THRUST_SAT}
    pooled = {"thrust_p50": nan, "thrust_p90": nan, "thrust_p99": nan}
    if traces:
        flat = np.concatenate([np.asarray(t, dtype=np.float64).ravel() for t in traces])
        if flat.size:
            p = np.percentile(flat, THRUST_PCTS)
            pooled = {f"thrust_p{q}": float(v) for q, v in zip(THRUST_PCTS, p)}
    if not have:
        return {**{f: nan for f in THRUST_FIELDS}, **pooled, **bounds}
    steps = _column(have, "n_cmd_steps")
    total = float(steps.sum()) if steps is not None else 0.0

    def weighted(name: str) -> float:
        col = _column(have, name)
        if col is None or not total:
            return nan
        return float((col * steps).sum() / total)

    def worst(name: str) -> float:
        col = _column(have, name)
        return nan if col is None else float(col.max())

    return {
        "thrust_cmd_max": worst("thrust_cmd_max"),
        "thrust_cmd_mean": weighted("thrust_cmd_mean"),
        "thrust_above_hi_pct": weighted("thrust_above_hi_pct"),
        "thrust_sat_pct": weighted("thrust_sat_pct"),
        "thrust_sat_run_max_ms": worst("thrust_sat_run_max_ms"),
        **pooled,
        **bounds,
    }


def scenarios(
    delays: tuple[int, ...] = (0, 1, 2),
    k_ends: tuple[float, ...] = (0.99, 0.97, 0.95, 0.9, 0.8, 0.7, 0.6),
    t_end_modes: tuple[str, ...] = ("mpc", "lap"),
) -> list[dict[str, Any]]:
    """The scenario list: the delay sweep at k=1, then the k sweep at d=0 for each `T_end`.

    The delay sweep needs no `T_end` (k(t) = 1 for all t); it is recorded as "n/a".
    """
    out: list[dict[str, Any]] = []
    for d in delays:
        out.append({
            "scenario": f"d={d} k=1.0",
            "delay": d, "k_end": 1.0, "T_end": T_END_MPC, "t_end_mode": "n/a",
        })
    for mode in t_end_modes:
        T = T_END_MPC if mode == "mpc" else T_END_LAP
        for k in k_ends:
            out.append({
                "scenario": f"d=0 k={k} T_end={T}",
                "delay": 0, "k_end": k, "T_end": T, "t_end_mode": mode,
            })
    return out


# The MPC's own perturbation grid (`results/grid_20261113_021212/expB`, n=20 per cell, default
# weights, T_traj = T_end = 18.75): delay x k_end, so the two controllers can be read off the same
# rows. Its k values are coarser than the sweep above and do not overlap it except at k=0.7.
MPC_DELAYS = (0, 1, 2)
MPC_K_ENDS = (1.0, 0.85, 0.7, 0.55)


def mpc_grid_scenarios(t_end_mode: str = "lap") -> list[dict[str, Any]]:
    """The 12 cells of the MPC's expB grid, at one `T_end` reading."""
    T = T_END_MPC if t_end_mode == "mpc" else T_END_LAP
    return [
        {
            "scenario": f"d={d} k={k}",
            "delay": d, "k_end": k, "T_end": T,
            "t_end_mode": "n/a" if k == 1.0 else t_end_mode,
        }
        for d in MPC_DELAYS
        for k in MPC_K_ENDS
    ]


def run(
    ckpt: str,
    out_dir: str | None = None,
    num_envs: int = 50,
    config: str = "att_level0.toml",
    seed: int = 0,
    device: str = "cpu",
    plan: str = "sweep",
) -> Path:
    """Run a scenario set and write `scenarios.csv` + `episodes.csv`.

    `plan`: "sweep" (the delay sweep plus the two k sweeps) or "mpc_grid" (the 12 cells of the
    MPC's expB grid at the lap-length `T_end`).
    """
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(out_dir) if out_dir else RESULTS_DIR / f"ppo2a_robust_{ts}"
    out.mkdir(parents=True, exist_ok=True)
    plan = mpc_grid_scenarios() if plan == "mpc_grid" else scenarios()
    summaries: list[dict[str, Any]] = []
    episodes: list[dict[str, Any]] = []
    for i, sc in enumerate(plan, 1):
        print(f"[{i}/{len(plan)}] {sc['scenario']}", flush=True)
        traces: list[Any] = []
        rows = rollout(
            ckpt, num_envs=num_envs, delay=sc["delay"], k_end=sc["k_end"], T_end=sc["T_end"],
            config=config, seed=seed, device=device, traces=traces,
        )
        s = summarize(rows, traces, **sc)
        summaries.append(s)
        episodes.extend({**sc, **r} for r in rows)
        print(
            f"    laps {s['laps']}/{s['n']} = {s['lap_rate']:.2f} "
            f"[{s['ci_low']:.2f}, {s['ci_high']:.2f}]  t={s['lap_time_mean_s']:.2f}s  "
            f"gates {s['gates_mean']:.2f}  {s['causes']}",
            flush=True,
        )
    with (out / "scenarios.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(FIELDS))
        w.writeheader()
        w.writerows({k: s[k] for k in FIELDS} for s in summaries)
    with (out / "episodes.csv").open("w", newline="") as f:
        cols = list(episodes[0])
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(episodes)
    (out / "meta.json").write_text(json.dumps({
        "ckpt": str(Path(ckpt).resolve()), "config": config, "num_envs": num_envs,
        "seed": seed, "T_end_mpc": T_END_MPC, "T_end_lap": T_END_LAP,
        "trained_with_perturbation": False,
    }, indent=2))
    print(f"\nWrote {out}/scenarios.csv")
    return out


def resummarize(out_dir: str) -> Path:
    """Rebuild `scenarios.csv` from `episodes.csv`, without re-running anything.

    `episodes.csv` holds per-episode thrust columns, not the raw steps, so the three pooled
    percentile columns come back as NaN here; everything else is rebuilt exactly.
    """
    out = Path(out_dir)
    rows = list(csv.DictReader((out / "episodes.csv").open()))
    order: list[tuple] = []
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for r in rows:
        key = (r["scenario"], int(r["delay"]), float(r["k_end"]), float(r["T_end"]),
               r["t_end_mode"])
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append({
            **r,
            **{c: float(r[c]) for c in EPISODE_THRUST_FIELDS if r.get(c) not in (None, "")},
            "success": str(r["success"]).strip().lower() in {"true", "1", "yes"},
            "time_s": float(r["time_s"]),
            "n_gates": float(r["n_gates"]),
            "steps": float(r["steps"]),
        })
    summaries = [
        summarize(
            groups[k],
            scenario=k[0], delay=k[1], k_end=k[2], T_end=k[3], t_end_mode=k[4],
        )
        for k in order
    ]
    with (out / "scenarios.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(FIELDS))
        w.writeheader()
        w.writerows({c: s[c] for c in FIELDS} for s in summaries)
    print(f"Rebuilt {out}/scenarios.csv ({len(summaries)} scenarios)")
    return out


if __name__ == "__main__":
    import fire

    fire.Fire({"run": run, "rollout": rollout, "wilson": wilson, "scenarios": scenarios,
               "mpc_grid_scenarios": mpc_grid_scenarios,
               "resummarize": resummarize})
