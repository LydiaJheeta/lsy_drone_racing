"""Phase 2b: PPO with domain randomization, and the final policy-vs-MPC comparison.

Phase 2a measured G9 (trained with `perturb=None`) under the command perturbation and found it
nominally perfect and brittle: 50/50 laps at d=0, 3/50 at d=1, 0/50 at k_end=0.7 with the ramp set
to its own lap. This phase trains *with* the perturbation and then re-runs the same grid for both
controllers on equal footing.

    a. G10 - the G9 configuration plus DR, from scratch, 30M steps, a checkpoint every ~2M.
    b. G11 - the G9 configuration plus DR, warm-started from the G9 20M checkpoint (actor, critic
       and `actor_logstd`), 10M steps.
       In both, every ~4M steps three evaluations of that checkpoint: nominal (seeds 0-19), d=1
       (20 worlds) and k_end=0.7 (20 worlds).
    c. Final evaluation of G10 and G11 on `GRID` (delay x k_end, d=2 included), 50 trials a cell.
    d. The MPC on the same grid, default weights and retuned (`rpy_weight_scale=30`), 50 seeds a
       cell. This fills the two gaps phase 2a listed and did not run: the retuned MPC at d=2, and
       the retuned MPC at any k < 1.
    e. `summary.csv`: every cell of every controller with the lap/success rate and its Wilson 95%
       interval, lap time, failure causes, mean gates and the thrust demand.

Run it with `rl/run_phase2b.sh` (nohup/setsid, one log file), not by hand: the stages are
sequential and the whole thing takes hours. Each stage writes its own folder and CSV as it goes, so
a stage can be re-run on its own without repeating the others.

### Decisions taken here (and why)

* **The grid is `delay x k_end = {0,1,2} x {1.0, 0.85, 0.7, 0.55}`** - the 12 cells of phase 2a's
  `mpc_grid`, which are the MPC's own `expB` cells, so the policy rows and the MPC rows line up.
  d=2 is in it for every k (the phase-2a *sweep* only had d=2 at k=1).
* **`T_end` of a policy cell is that policy's own measured nominal lap time** (phase 2a's `lap`
  reading, re-measured per checkpoint instead of hard-coding G9's 5.3 s): the stress has to fit
  inside the lap it is applied to. A cell with k_end=1.0 has no ramp at all, so its `t_end_mode`
  is `n/a`.
* **`T_end` of an MPC cell is `T_traj` = 18.75 s**, as in every MPC round and as `wrapper.py`
  requires. The MPC's measured lap time is 17.12 s, i.e. it finishes at ~91% of the ramp - close
  to the full drop, unlike the policy at 28%. `--t_end=lap` runs it at 17.12 s instead.
* **The periodic evaluations run after training, from the checkpoints** rather than inside the
  training loop: identical numbers, no cost inside the loop, and a failed evaluation cannot lose a
  training run.
* **The warm start carries the actor, the critic and `actor_logstd`, not the optimizer state**
  (it is not in the checkpoint) and restarts `global_step` at 0, so the LR annealing covers the
  10M new steps.

Usage (from `project/`):

    env -u PYTHONPATH pixi run -e tests --frozen python -m rl.phase2b main --out_dir=<dir>
    env -u PYTHONPATH pixi run -e tests --frozen python -m rl.phase2b status --out_dir=<dir>
"""

from __future__ import annotations

# lsy_drone_racing (-> crazyflow) must be imported before scipy.
import lsy_drone_racing  # noqa: F401  # isort: skip

import csv  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Sequence  # noqa: E402

import fire  # noqa: E402
import numpy as np  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
FREQ = 50.0
T_TRAJ = 18.75  # the MPC's reference duration, and therefore its T_end
MPC_LAP_S = 17.12  # measured nominal MPC lap time (results/grid_20261113_021212/expB)
T_END_FALLBACK = 5.3  # policy ramp length used when a checkpoint completes no nominal lap

# The grid: phase 2a's `mpc_grid` = the MPC's expB cells. d=2 is in it for every k_end.
GRID_DELAYS = (0, 1, 2)
GRID_K_ENDS = (1.0, 0.85, 0.7, 0.55)

N_TRIALS = 50  # trials per cell (worlds for the policy, seeds for the MPC)
N_PROGRESS = 20  # trials per cell of the periodic evaluations during training
CKPT_STEPS = 2_000_000  # a checkpoint roughly every this many steps
EVAL_STEPS = 4_000_000  # a periodic evaluation roughly every this many steps
RPY_SCALE_RETUNED = 30.0  # the retune that won the delay case in round 4 (expF)

# The policy phase 2b starts from: the G9 20M run of phase 1c.
G9_CKPT = "results/ppo1c20m_g9_20261203_173005/G9/ckpt_final.pt"

SUMMARY_FIELDS = (
    "controller", "cell", "delay", "k_end", "T_end", "t_end_mode", "n",
    "successes", "rate", "ci_low", "ci_high",
    "lap_time_mean_s", "lap_time_std_s", "gates_mean", "causes", "n_distinct",
    "thrust_cmd_max", "thrust_cmd_mean", "thrust_above_hi_pct", "thrust_hi_N",
    "source",
)


def g9_plus_dr() -> dict[str, Any]:
    """The phase-1c G9 cell plus domain randomization - the configuration of both runs here."""
    from rl.phase1c import GRID as PHASE1C_GRID

    return {**PHASE1C_GRID["G9"], "dr": True}


def cells() -> list[dict[str, Any]]:
    """The 12 cells of the grid, in reading order (d outer, k_end inner)."""
    return [
        {"cell": f"d{d}_k{k:g}", "delay": d, "k_end": k}
        for d in GRID_DELAYS
        for k in GRID_K_ENDS
    ]


def runs() -> dict[str, dict[str, Any]]:
    """The two training runs of this phase."""
    return {
        "G10": {**g9_plus_dr(), "total_timesteps": 30_000_000, "init_from": None},
        "G11": {**g9_plus_dr(), "total_timesteps": 10_000_000, "init_from": G9_CKPT},
    }


def ckpt_every_updates(cfg: dict[str, Any], steps: int = CKPT_STEPS) -> int:
    """`ckpt_every` in PPO updates that comes closest to `steps` environment steps.

    One update is `num_envs * num_steps` steps (8192 with the G9 settings), so 2M steps is 244
    updates = 1 998 848 steps. At least 1.
    """
    from rl.ppo import Args

    args = Args.create(**{k: v for k, v in cfg.items() if k != "init_from"})
    return max(1, round(steps / args.batch_size))


def write_rows(path: Path, rows: Sequence[dict[str, Any]], fields: Sequence[str] | None = None):
    """Write dict rows to a CSV (header from `fields`, or from the first row)."""
    if not rows:
        return
    cols = list(fields) if fields else list(rows[0])
    with Path(path).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


# ----------------------------------------------------------------------------------------------
# a / b: training
# ----------------------------------------------------------------------------------------------


def train_run(name: str, out_dir: str, seed: int = 0, device: str = "cpu") -> Path:
    """Train G10 or G11 into `<out_dir>/<name>/` with a checkpoint every ~2M steps."""
    from rl.plot_progress import plot
    from rl.ppo import train

    cfg = dict(runs()[name])
    init_from = cfg.pop("init_from")
    if init_from is not None:
        init_from = str((RESULTS_DIR.parent / init_from).resolve())
        if not Path(init_from).exists():
            raise FileNotFoundError(f"warm-start checkpoint not found: {init_from}")
    run_dir = Path(out_dir) / name
    every = ckpt_every_updates(cfg)
    print(f"\n=== {name}: {cfg} | ckpt every {every} updates | warm start {init_from}", flush=True)
    train(out_dir=str(run_dir), seed=seed, ckpt_every=every, device=device,
          init_from=init_from, **cfg)
    try:
        plot(str(run_dir))
    except Exception as exc:  # noqa: BLE001  # a failed plot must not lose the run
        print(f"[warn] plot failed: {exc}", flush=True)
    return run_dir


def nominal_lap_time(eval_dir: Path) -> float:
    """Mean lap time over the laps of an `rl.eval_policy.evaluate` folder (NaN without a lap)."""
    rows = list(csv.DictReader((eval_dir / "episodes.csv").open()))
    laps = [float(r["time_s"]) for r in rows
            if str(r["success"]).strip().lower() in {"true", "1", "yes"}]
    return float(np.mean(laps)) if laps else float("nan")


def pick_checkpoints(run_dir: Path, every_steps: int = EVAL_STEPS) -> list[tuple[Path, int]]:
    """Checkpoints closest to each multiple of `every_steps`, plus `ckpt_final.pt`."""
    import torch

    run = Path(run_dir)
    steps = {
        path: int(torch.load(path, map_location="cpu", weights_only=False)["global_step"])
        for path in sorted(p for p in run.glob("ckpt_*.pt") if p.name != "ckpt_final.pt")
    }
    final = run / "ckpt_final.pt"
    total = max(steps.values()) if steps else 0
    picked: list[Path] = []
    target = every_steps
    while target <= total:
        best = min(steps, key=lambda p: abs(steps[p] - target))
        if best not in picked:
            picked.append(best)
        target += every_steps
    out = [(p, steps[p]) for p in picked]
    if final.exists():
        total_final = int(torch.load(final, map_location="cpu", weights_only=False)["global_step"])
        out.append((final, total_final))
    return out


PROGRESS_FIELDS = (
    "checkpoint", "global_step", "scenario", "delay", "k_end", "T_end", "n",
    "successes", "rate", "ci_low", "ci_high", "lap_time_mean_s", "gates_mean", "causes",
    "n_distinct",
)


def eval_progress(
    run_dir: str,
    every_steps: int = EVAL_STEPS,
    seeds: int = N_PROGRESS,
    num_envs: int = N_PROGRESS,
    device: str = "cpu",
) -> Path:
    """The three periodic evaluations on the checkpoints of a finished run.

    Per checkpoint: the nominal evaluation through the single-env pipeline of every MPC evaluation
    (seeds 0-19), then d=1 and k_end=0.7 through the vectorized pipeline (20 worlds each) with
    `T_end` set to that checkpoint's own measured nominal lap time. Writes
    `<run_dir>/eval_progress.csv`.
    """
    from rl.eval_policy import evaluate
    from rl.robust import rollout, summarize, wilson

    run = Path(run_dir)
    rows: list[dict[str, Any]] = []
    for path, step in pick_checkpoints(run, every_steps):
        name = path.stem
        print(f"\n--- {run.name}/{name} ({step} steps): nominal, seeds 0-{seeds - 1}", flush=True)
        nominal_dir = run / f"eval_{name}_nominal"
        evaluate(ckpt=str(path), seeds=seeds, deterministic=True, out_dir=str(nominal_dir),
                 stage=f"ppo2b_{run.name}_{name}")
        episodes = list(csv.DictReader((nominal_dir / "episodes.csv").open()))
        for r in episodes:
            r["ok"] = str(r["success"]).strip().lower() in {"true", "1", "yes"}
        n_ok = sum(r["ok"] for r in episodes)
        lap_s = nominal_lap_time(nominal_dir)
        lo, hi = wilson(n_ok, len(episodes))
        causes: dict[str, int] = {}
        for r in episodes:
            if not r["ok"]:
                causes[r["cause"]] = causes.get(r["cause"], 0) + 1
        rows.append({
            "checkpoint": name, "global_step": step, "scenario": "nominal",
            "delay": 0, "k_end": 1.0, "T_end": "n/a", "n": len(episodes),
            "successes": n_ok, "rate": n_ok / len(episodes), "ci_low": lo, "ci_high": hi,
            "lap_time_mean_s": lap_s,
            "gates_mean": float(np.mean([float(r["n_gates"]) for r in episodes])),
            "causes": ";".join(f"{k}={v}" for k, v in sorted(causes.items())) or "-",
            "n_distinct": len({(r["steps"], r["n_gates"]) for r in episodes}),
        })
        T_end = lap_s if np.isfinite(lap_s) else T_END_FALLBACK
        for scenario, delay, k_end in (("d=1", 1, 1.0), ("k_end=0.7", 0, 0.7)):
            print(f"--- {run.name}/{name}: {scenario}, {num_envs} worlds, T_end={T_end:.2f}",
                  flush=True)
            # check_distinct=False: a half-trained checkpoint can legitimately fail in every
            # world in the same step, and that must not abort a 30M-step run. `n_distinct`
            # reports it instead (the nominal evaluation above is an independent pipeline).
            eps = rollout(ckpt=str(path), num_envs=num_envs, delay=delay, k_end=k_end,
                          T_end=T_end, seed=0, device=device, check_distinct=False)
            s = summarize(eps, scenario=scenario, delay=delay, k_end=k_end, T_end=T_end)
            rows.append({
                "checkpoint": name, "global_step": step, "scenario": scenario,
                "delay": delay, "k_end": k_end, "T_end": round(T_end, 3), "n": s["n"],
                "successes": s["laps"], "rate": s["lap_rate"],
                "ci_low": s["ci_low"], "ci_high": s["ci_high"],
                "lap_time_mean_s": s["lap_time_mean_s"], "gates_mean": s["gates_mean"],
                "causes": s["causes"], "n_distinct": s["n_distinct"],
            })
        write_rows(run / "eval_progress.csv", rows, PROGRESS_FIELDS)
        for r in rows[-3:]:
            print(f"    {r['scenario']:>9s}: {r['successes']}/{r['n']} = {r['rate']:.2f} "
                  f"[{r['ci_low']:.2f}, {r['ci_high']:.2f}] gates {r['gates_mean']:.2f} "
                  f"{r['causes']}", flush=True)
    print(f"\nWrote {run}/eval_progress.csv ({len(rows)} rows)", flush=True)
    return run / "eval_progress.csv"


def train_and_evaluate(name: str, out_dir: str, seed: int = 0, device: str = "cpu") -> Path:
    """Stage a (`name="G10"`) or stage b (`name="G11"`): train, then the periodic evaluations."""
    run_dir = train_run(name, out_dir, seed=seed, device=device)
    eval_progress(str(run_dir), device=device)
    return run_dir


# ----------------------------------------------------------------------------------------------
# c: the final grid for a policy
# ----------------------------------------------------------------------------------------------


def policy_grid(
    ckpt: str,
    out_dir: str,
    label: str,
    num_envs: int = N_TRIALS,
    config: str = "att_level0.toml",
    seed: int = 0,
    device: str = "cpu",
) -> Path:
    """Run one policy over the whole grid and write `scenarios.csv` + `episodes.csv`.

    The nominal cell (d=0, k_end=1.0) runs first, because its mean lap time is the `T_end` of
    every degraded cell (see the module docstring).
    """
    from rl.robust import FIELDS, summarize

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = str(Path(ckpt).resolve())
    plan = cells()
    nominal = next(c for c in plan if c["delay"] == 0 and c["k_end"] == 1.0)
    rest = [c for c in plan if c is not nominal]

    summaries: list[dict[str, Any]] = []
    episodes: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    def run_cell(cell: dict[str, Any], T_end: float, check_distinct: bool = False
                 ) -> dict[str, Any]:
        from rl.robust import rollout

        no_ramp = cell["k_end"] == 1.0
        meta = {
            "scenario": cell["cell"], "delay": cell["delay"], "k_end": cell["k_end"],
            "T_end": T_end, "t_end_mode": "n/a" if no_ramp else "lap",
        }
        # `check_distinct` only guards the nominal cell: it is there to catch a wiring bug in
        # which the worlds share their disturbances, and the nominal cell establishes that once.
        # In a degraded cell every trial can legitimately fail in the same step, and aborting a
        # six-hour run over that would be wrong - `n_distinct` reports it in the table instead.
        eps = rollout(ckpt, num_envs=num_envs, delay=cell["delay"], k_end=cell["k_end"],
                      T_end=T_end, config=config, seed=seed, device=device,
                      check_distinct=check_distinct)
        s = summarize(eps, **meta)
        summaries.append(s)
        episodes.extend({**meta, **e} for e in eps)
        print(f"  [{label}] {cell['cell']:>9s} T_end={T_end:5.2f}  "
              f"{s['laps']}/{s['n']} = {s['lap_rate']:.2f} "
              f"[{s['ci_low']:.2f}, {s['ci_high']:.2f}]  t={s['lap_time_mean_s']:.2f}s  "
              f"gates {s['gates_mean']:.2f}  distinct {s['n_distinct']}/{s['n']}  "
              f"thr_max={s['thrust_cmd_max']:.3f} "
              f">hi {s['thrust_above_hi_pct']:.1f}%  {s['causes']}", flush=True)
        return s

    print(f"\n=== {label}: nominal cell first ({num_envs} worlds)", flush=True)
    s0 = run_cell(nominal, T_END_FALLBACK, check_distinct=True)  # k_end=1: no ramp applied
    lap_s = s0["lap_time_mean_s"]
    T_end = float(lap_s) if np.isfinite(lap_s) else T_END_FALLBACK
    print(f"=== {label}: nominal lap {T_end:.3f} s -> T_end of every degraded cell", flush=True)
    for cell in rest:
        run_cell(cell, T_end)

    write_rows(out / "scenarios.csv", summaries, FIELDS)
    write_rows(out / "episodes.csv", episodes)
    (out / "meta.json").write_text(json.dumps({
        "label": label, "ckpt": ckpt, "config": config, "num_envs": num_envs, "seed": seed,
        "grid_delays": list(GRID_DELAYS), "grid_k_ends": list(GRID_K_ENDS),
        "T_end_nominal_lap_s": T_end, "T_end_rule": "the policy's own mean nominal lap time",
        "wall_s": round(time.perf_counter() - t0, 1),
    }, indent=2))
    print(f"Wrote {out}/scenarios.csv", flush=True)
    return out


def final_policies(out_dir: str, num_envs: int = N_TRIALS, device: str = "cpu",
                   extra: str | None = None) -> list[Path]:
    """Stage c: the final grid for every finished policy of this phase (and any `extra` ckpt).

    `extra` is a comma-separated list of `label=path` pairs, e.g. `G9=results/.../ckpt_final.pt`,
    for putting an older policy on exactly the same grid.
    """
    out = Path(out_dir)
    jobs: list[tuple[str, Path]] = []
    for name in runs():
        ckpt = out / name / "ckpt_final.pt"
        if ckpt.exists():
            jobs.append((name, ckpt))
        else:
            print(f"[skip] {name}: no {ckpt}", flush=True)
    for item in (extra or "").split(","):
        if item.strip():
            label, _, path = item.partition("=")
            jobs.append((label.strip(), Path(path.strip()).resolve()))
    return [
        policy_grid(str(ckpt), str(out / f"grid_{label}"), label, num_envs=num_envs, device=device)
        for label, ckpt in jobs
    ]


# ----------------------------------------------------------------------------------------------
# d: the MPC on the same grid
# ----------------------------------------------------------------------------------------------

def mpc_grid(
    out_dir: str,
    rpy_weight_scale: float = 1.0,
    label: str | None = None,
    seeds: int = N_TRIALS,
    config: str = "att_level0.toml",
    T_traj: float = T_TRAJ,
    t_end: str = "traj",
) -> Path:
    """Run the MPC over the whole grid and write `conditions.csv` + `episodes.csv`.

    `rpy_weight_scale=1` is the default controller, `30` the round-4 retune. `t_end` selects the
    ramp length: `"traj"` = `T_traj` (every MPC round, and `wrapper.py`'s rule) or `"lap"` = the
    measured nominal lap time of 17.12 s.
    """
    from common import PROJECT_DIR, load_cfg, load_controller_cls, run_episode
    from round3 import recording_factory
    from run_eval import FIELDS, _build_env, make_row
    from wrapper import THRUST_IDX

    from rl.robust import FIELDS as SCEN_FIELDS
    from rl.robust import summarize, thrust_metrics

    label = label or ("mpc_default" if rpy_weight_scale == 1.0 else f"mpc_rpy{rpy_weight_scale:g}")
    T_end = T_traj if t_end == "traj" else MPC_LAP_S
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fields = [*FIELDS, "delay", "k_end", "T_end", "rpy_weight_scale",
              "n_cmd_steps", "thrust_cmd_max", "thrust_cmd_mean", "thrust_above_hi_pct"]
    cfg = load_cfg(config)
    ctrl = load_controller_cls(PROJECT_DIR / "my_mpc.py")
    env, lg = _build_env(cfg, "wrapped", None, dict(k_end=1.0, delay=0, T_end=T_end))
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    print(f"\n=== {label}: {len(cells())} cells x {seeds} seeds, T_traj={T_traj:g}, "
          f"T_end={T_end:g}, rpy_weight_scale={rpy_weight_scale:g}", flush=True)
    try:
        with (out / "episodes.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for cell in cells():
                d, k = cell["delay"], cell["k_end"]
                env.set_params(k_end=k, delay=d, T_end=T_end)
                lg.tag = f"{label}_{cell['cell']}"
                cell_rows: list[dict[str, Any]] = []
                for seed in range(seeds):
                    cmds: list[np.ndarray] = []
                    factory = recording_factory(
                        ctrl, cmds, T_traj=T_traj, rpy_weight_scale=rpy_weight_scale
                    )
                    res = run_episode(env, factory, cfg, seed)
                    thrust = np.asarray(cmds, dtype=float)[:, THRUST_IDX] if cmds else []
                    row = {
                        **make_row(label, T_traj, cell["cell"], res),
                        "delay": d, "k_end": k, "T_end": T_end,
                        "rpy_weight_scale": rpy_weight_scale,
                        **thrust_metrics(thrust),
                    }
                    cell_rows.append(row)
                    writer.writerow(row)
                    f.flush()
                    print(f"  [{label}] {cell['cell']:>9s} seed={seed:2d} ok={res.success} "
                          f"gates={res.n_gates} t={res.time_s:5.2f}s group={row['group']} "
                          f"thr_max={row['thrust_cmd_max']:.3f}", flush=True)
                rows += cell_rows
                # The same aggregate as the policy, so the rows compare: `success` is the lap,
                # `cause` is the fine replay diagnosis (gate/obstacle/floor/out_of_bounds/timeout),
                # which is the same vocabulary `rl.env.CAUSE_NAMES` reports for the policy. The
                # coarse `group` (which reclassifies a timeout on the floor as a fall) stays in
                # `episodes.csv`.
                s = summarize(
                    cell_rows, scenario=cell["cell"], delay=d, k_end=k, T_end=T_end,
                    t_end_mode="n/a" if k == 1.0 else t_end,
                )
                summaries.append(s)
                print(f"  [{label}] {cell['cell']:>9s} -> {s['laps']}/{s['n']} = "
                      f"{s['lap_rate']:.2f} [{s['ci_low']:.2f}, {s['ci_high']:.2f}] "
                      f"t={s['lap_time_mean_s']:.2f}s gates {s['gates_mean']:.2f} "
                      f"distinct {s['n_distinct']}/{s['n']} "
                      f"thr_max={s['thrust_cmd_max']:.3f} "
                      f">hi {s['thrust_above_hi_pct']:.1f}%  {s['causes']}", flush=True)
    finally:
        env.close()
    write_rows(out / "conditions.csv", summaries, SCEN_FIELDS)
    (out / "meta.json").write_text(json.dumps({
        "label": label, "controller": "my_mpc.py", "config": config, "seeds": seeds,
        "T_traj": T_traj, "T_end": T_end, "t_end_mode": t_end,
        "rpy_weight_scale": rpy_weight_scale,
        "grid_delays": list(GRID_DELAYS), "grid_k_ends": list(GRID_K_ENDS),
        "wall_s": round(time.perf_counter() - t0, 1),
        "wilson": "95% score interval, rl.robust.wilson",
    }, indent=2))
    print(f"Wrote {out}/conditions.csv ({len(summaries)} cells, {len(rows)} episodes)",
          flush=True)
    return out


def final_mpc(out_dir: str, seeds: int = N_TRIALS, t_end: str = "traj") -> list[Path]:
    """Stage d: the MPC on the grid with the default weights and with `rpy_weight_scale=30`."""
    out = Path(out_dir)
    return [
        mpc_grid(str(out / "grid_mpc_default"), rpy_weight_scale=1.0, label="mpc_default",
                 seeds=seeds, t_end=t_end),
        mpc_grid(str(out / f"grid_mpc_rpy{RPY_SCALE_RETUNED:g}"),
                 rpy_weight_scale=RPY_SCALE_RETUNED,
                 label=f"mpc_rpy{RPY_SCALE_RETUNED:g}", seeds=seeds, t_end=t_end),
    ]


# ----------------------------------------------------------------------------------------------
# e: the one summary table
# ----------------------------------------------------------------------------------------------


def summary(out_dir: str) -> Path:
    """Stage e: collect every `scenarios.csv`/`conditions.csv` under `out_dir` into one table."""
    out = Path(out_dir)
    rows: list[dict[str, Any]] = []
    sources = sorted(
        [*out.glob("grid_*/scenarios.csv"), *out.glob("grid_*/conditions.csv")],
        key=lambda p: p.parent.name,
    )
    for path in sources:
        controller = path.parent.name.removeprefix("grid_")
        for r in csv.DictReader(path.open()):
            rows.append({
                "controller": controller,
                "cell": r["scenario"],
                "delay": r["delay"], "k_end": r["k_end"], "T_end": r["T_end"],
                "t_end_mode": r["t_end_mode"], "n": r["n"],
                "successes": r["laps"], "rate": r["lap_rate"],
                "ci_low": r["ci_low"], "ci_high": r["ci_high"],
                "lap_time_mean_s": r["lap_time_mean_s"], "lap_time_std_s": r["lap_time_std_s"],
                "gates_mean": r["gates_mean"], "causes": r["causes"],
                "n_distinct": r.get("n_distinct", ""),
                "thrust_cmd_max": r.get("thrust_cmd_max", ""),
                "thrust_cmd_mean": r.get("thrust_cmd_mean", ""),
                "thrust_above_hi_pct": r.get("thrust_above_hi_pct", ""),
                "thrust_hi_N": r.get("thrust_hi_N", ""),
                "source": str(path.relative_to(out)),
            })
    # the periodic evaluations of the training runs go in as their own controller rows
    for path in sorted(out.glob("*/eval_progress.csv")):
        name = path.parent.name
        for r in csv.DictReader(path.open()):
            rows.append({
                "controller": f"{name}@{r['global_step']}",
                "cell": r["scenario"], "delay": r["delay"], "k_end": r["k_end"],
                "T_end": r["T_end"], "t_end_mode": "progress", "n": r["n"],
                "successes": r["successes"], "rate": r["rate"],
                "ci_low": r["ci_low"], "ci_high": r["ci_high"],
                "lap_time_mean_s": r["lap_time_mean_s"], "lap_time_std_s": "",
                "gates_mean": r["gates_mean"], "causes": r["causes"],
                "n_distinct": r.get("n_distinct", ""),
                "thrust_cmd_max": "", "thrust_cmd_mean": "", "thrust_above_hi_pct": "",
                "thrust_hi_N": "", "source": str(path.relative_to(out)),
            })
    if not rows:
        print(f"[warn] nothing to summarize under {out}", flush=True)
        return out / "summary.csv"
    write_rows(out / "summary.csv", rows, SUMMARY_FIELDS)
    print(f"\nWrote {out}/summary.csv ({len(rows)} rows from {len(sources)} grids)", flush=True)
    print(markdown_table(rows), flush=True)
    return out / "summary.csv"


def markdown_table(rows: list[dict[str, Any]]) -> str:
    """The grid rows as one markdown table per controller (success rate with its CI)."""
    controllers = sorted({r["controller"] for r in rows if r["t_end_mode"] != "progress"})
    ks = [f"{k:g}" for k in GRID_K_ENDS]
    md: list[str] = []
    for c in controllers:
        by = {(str(r["delay"]), f"{float(r['k_end']):g}"): r
              for r in rows if r["controller"] == c}
        md.append(f"\n### {c} (successes/n, Wilson 95%)\n")
        md.append("| d \\ k_end | " + " | ".join(ks) + " |")
        md.append("|---" * (len(ks) + 1) + "|")
        for d in GRID_DELAYS:
            line = [f"**{d}**"]
            for k in ks:
                r = by.get((str(d), k))
                line.append("-" if r is None else
                            f"{r['successes']}/{r['n']} "
                            f"[{float(r['ci_low']):.2f}, {float(r['ci_high']):.2f}]")
            md.append("| " + " | ".join(line) + " |")
    return "\n".join(md)


# ----------------------------------------------------------------------------------------------
# driver
# ----------------------------------------------------------------------------------------------

STAGES = ("a", "b", "c", "d", "e")


def new_out_dir() -> Path:
    """A fresh timestamped results folder."""
    out = RESULTS_DIR / f"ppo2b_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=False)
    return out


def main(
    out_dir: str | None = None,
    stages: str = "abcde",
    seed: int = 0,
    device: str = "cpu",
    num_envs: int = N_TRIALS,
    seeds: int = N_TRIALS,
    t_end: str = "traj",
    extra: str | None = None,
) -> Path:
    """Run the stages in order. A failing stage is reported and the next one still runs."""
    out = Path(out_dir) if out_dir else new_out_dir()
    out.mkdir(parents=True, exist_ok=True)
    wanted = [s for s in STAGES if s in stages.lower()]
    (out / "params.json").write_text(json.dumps({
        "stages": wanted, "seed": seed, "num_envs": num_envs, "seeds": seeds,
        "t_end": t_end, "grid_delays": list(GRID_DELAYS), "grid_k_ends": list(GRID_K_ENDS),
        "runs": {k: {kk: vv for kk, vv in v.items()} for k, v in runs().items()},
        "started": datetime.now().isoformat(timespec="seconds"),
    }, indent=2, default=str))
    jobs = {
        "a": lambda: train_and_evaluate("G10", str(out), seed=seed, device=device),
        "b": lambda: train_and_evaluate("G11", str(out), seed=seed, device=device),
        "c": lambda: final_policies(str(out), num_envs=num_envs, device=device, extra=extra),
        "d": lambda: final_mpc(str(out), seeds=seeds, t_end=t_end),
        "e": lambda: summary(str(out)),
    }
    status: dict[str, str] = {}
    for stage in wanted:
        t0 = time.perf_counter()
        print(f"\n{'=' * 90}\n=== stage {stage}  ({datetime.now():%Y-%m-%d %H:%M:%S})\n"
              f"{'=' * 90}", flush=True)
        try:
            jobs[stage]()
            status[stage] = f"ok in {time.perf_counter() - t0:.0f}s"
        except Exception as exc:  # noqa: BLE001  # one stage must not take the others with it
            status[stage] = (f"FAILED after {time.perf_counter() - t0:.0f}s: "
                             f"{type(exc).__name__}: {exc}")
            print(f"[error] stage {stage}: {status[stage]}", flush=True)
            import traceback

            traceback.print_exc()
        (out / "stages.json").write_text(json.dumps(status, indent=2))
    print(f"\n{'=' * 90}\nstages: {json.dumps(status, indent=2)}\n-> {out}", flush=True)
    return out


def status(out_dir: str) -> dict[str, Any]:
    """What is finished in `out_dir`, and where the running training is (for monitoring)."""
    out = Path(out_dir)
    info: dict[str, Any] = {"out_dir": str(out), "exists": out.exists()}
    if (out / "stages.json").exists():
        info["stages"] = json.loads((out / "stages.json").read_text())
    for name in runs():
        run = out / name
        if not run.exists():
            continue
        cfg = runs()[name]
        rows = list(csv.DictReader((run / "progress.csv").open())) if (
            run / "progress.csv").exists() else []
        last = rows[-1] if rows else {}
        info[name] = {
            "updates_done": len(rows),
            "global_step": last.get("global_step"),
            "of_total": cfg["total_timesteps"],
            "pct": (round(100 * int(last["global_step"]) / cfg["total_timesteps"], 1)
                    if last.get("global_step") else 0.0),
            "wall_s": last.get("wall_s"),
            "gates_mean": last.get("gates_mean"),
            "frac_lap_nom": last.get("frac_success_nom"),
            "checkpoints": len(list(run.glob("ckpt_*.pt"))),
            "eval_progress_rows": sum(1 for _ in (run / "eval_progress.csv").open()) - 1
            if (run / "eval_progress.csv").exists() else 0,
        }
    for key, pattern in (("policy_grids", "grid_G*/scenarios.csv"),
                         ("mpc_grids", "grid_mpc*/conditions.csv")):
        info[key] = {str(p.parent.name): sum(1 for _ in p.open()) - 1 for p in out.glob(pattern)}
    info["summary_rows"] = (
        sum(1 for _ in (out / "summary.csv").open()) - 1 if (out / "summary.csv").exists() else 0
    )
    print(json.dumps(info, indent=2))
    return info


if __name__ == "__main__":
    fire.Fire({
        "main": main,
        "status": status,
        "train_run": train_run,
        "train_and_evaluate": train_and_evaluate,
        "eval_progress": eval_progress,
        "policy_grid": policy_grid,
        "final_policies": final_policies,
        "mpc_grid": mpc_grid,
        "final_mpc": final_mpc,
        "summary": summary,
        "cells": cells,
        "runs": runs,
        "ckpt_every_updates": ckpt_every_updates,
    })
