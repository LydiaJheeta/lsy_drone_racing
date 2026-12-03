"""Phase 1c grid: initialisation along the track (as in Song et al. 2023) and the crash penalty.

Phase 1b (`results/ppo1b_20261119_152627/FINDINGS.md`) found that the gate-progress reward with the
nominal start never produces a single gate pass in 4M steps: the policy either hovers until
truncation or descends to the floor, because the only way to reach the +10 is to fly through a gate
and the only thing the policy can reliably achieve is to avoid the -10. This grid attacks both
halves of that: it starts a fraction of the episodes along the track, where the +10 (and the next
gate) is within reach, and it lowers the crash penalty so that trying is cheaper.

    base = G2 of phase 1b (gamma 0.99, init_logstd -1, num_steps 32), plus ent_coef 0.001,
           gate_bonus 0, seed 0, num_envs 256, 4M steps, level 0 nominal, no perturbation

    G6  init_mode=segments, p_nominal=0.25, crash_penalty 10
    G7  init_mode=segments, p_nominal=0.25, crash_penalty 1
    G8  init_mode=nominal,                  crash_penalty 1

Deviations from the paper, all deliberate (also listed in the FINDINGS of the results folder):

* crash penalty 1 instead of 10 in G7/G8;
* `p_nominal = 0.25`, i.e. a quarter of the episodes still start on the pad, instead of sampling
  the initial state uniformly along the whole reference trajectory;
* no initial-state buffer: spawns are drawn from a fixed geometric distribution per segment, not
  from states the policy itself visited;
* the finish bonus stays +10.

Each cell is evaluated twice, deterministically:

    eval 1  from the nominal start, seeds 0-19 (`rl.eval_policy.evaluate`), as in phase 1b
    eval 2  from spawns, 20 per segment with fixed seeds (`rl.eval_policy.evaluate_spawns`)

Usage:
    cd project
    env -u PYTHONPATH pixi run -e tests --frozen python -m rl.phase1c main --exp=G6,G7,G8
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import fire
import numpy as np

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

# base = phase-1b G2 plus the two flags the phase-1c brief fixes for every cell
BASE: dict[str, Any] = {
    "gamma": 0.99,
    "init_logstd": -1.0,
    "num_steps": 32,
    "ent_coef": 0.001,
    "gate_bonus": 0.0,
}
GRID: dict[str, dict[str, Any]] = {
    "G6": {**BASE, "init_mode": "segments", "p_nominal": 0.25, "crash_penalty": 10.0},
    "G7": {**BASE, "init_mode": "segments", "p_nominal": 0.25, "crash_penalty": 1.0},
    "G8": {**BASE, "init_mode": "nominal", "crash_penalty": 1.0},
    # G9 = G7 with the spawn base point drawn along the segment instead of its midpoint
    "G9": {**BASE, "init_mode": "segments", "p_nominal": 0.25, "crash_penalty": 1.0,
           "spawn_mode": "uniform"},
}

TAIL = 10  # updates averaged for the "end of training" numbers
ARG_FIELDS = (
    "gamma", "ent_coef", "init_logstd", "gate_bonus", "num_steps", "init_mode", "p_nominal",
    "crash_penalty", "spawn_mode", "total_timesteps",
)
TRAIN_SPLIT_FIELDS = tuple(
    f"train_{k}{suffix}"
    for suffix in ("_nom", "_seg")
    for k in ("gates_gained_tail", "gates_mean_tail", "n_episodes_tail")
)
# Lap accounting (step 2 of the second brief): a LAP is an episode that started at the nominal
# start and reached the end of the gate sequence -> `train_frac_lap_tail` (nominal episodes only)
# and `eval_laps` (evaluation 1 only). An episode spawned in segment i that reaches the end of the
# sequence completed the remaining `n_passes - i` passes, which is reported separately and never
# called a lap -> `train_frac_remaining_tail_seg`, `spawn_remaining_completed`.
LAP_FIELDS = ("train_frac_lap_tail", "train_frac_remaining_tail_seg", "train_frac_success_mixed")
SUMMARY_FIELDS = [
    "run", *ARG_FIELDS,
    "train_gates_mean_tail", "train_gates_max", *LAP_FIELDS,
    *TRAIN_SPLIT_FIELDS,
    "frac_cause_gate", "frac_cause_obstacle", "frac_cause_floor", "frac_cause_oob", "frac_timeout",
    "policy_std_end", "entropy_end", "explained_var_end", "sps_loop_mean", "wall_s",
    "eval_laps", "eval_gates_mean", "eval_causes",
    "spawn_n", "spawn_frac_passed_target", "spawn_gates_mean", "spawn_remaining_completed",
    "spawn_per_segment", "spawn_remaining_per_segment", "spawn_causes",
    "passes_nominal", "passes_spawn", "passes_criterion",
]

# Criterion D of the brief for starting a 20M run
GATES_THRESHOLD = 0.5  # eval 1: mean gates over the 20 nominal episodes
SPAWN_THRESHOLD = 0.5  # eval 2: share of all spawns that pass their target gate


def _float(row: dict[str, str], key: str) -> float:
    """Column as float, NaN when missing or empty."""
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return float("nan")


def _nanmean(values: np.ndarray) -> float:
    """Mean ignoring NaN; NaN when every entry is NaN (instead of a RuntimeWarning)."""
    return float(np.nanmean(values)) if np.isfinite(values).any() else float("nan")


def summarize_training(run_dir: Path, tail: int = TAIL) -> dict[str, Any]:
    """Aggregate `progress.csv`: the tail of training, overall and per start type."""
    rows = list(csv.DictReader((run_dir / "progress.csv").open()))
    col = {k: np.array([_float(r, k) for r in rows]) for k in rows[0]}
    out: dict[str, Any] = {
        "train_gates_mean_tail": _nanmean(col["gates_mean"][-tail:]),
        "train_gates_max": _nanmean(np.array([np.nanmax(col["gates_max"])]))
        if np.isfinite(col["gates_max"]).any() else 0.0,
        # the mixed rate over all episodes: kept only for continuity with phase 1a/1b
        "train_frac_success_mixed": _nanmean(col["frac_success"][-tail:]),
        **{k: _nanmean(col[k][-tail:]) for k in (
            "frac_cause_gate", "frac_cause_obstacle", "frac_cause_floor", "frac_cause_oob",
            "frac_timeout")},
        "policy_std_end": float(col["policy_std"][-1]),
        "entropy_end": float(col["entropy"][-1]),
        "explained_var_end": float(col["explained_var"][-1]),
        "sps_loop_mean": _nanmean(col["sps_loop"]),
        "wall_s": float(col["wall_s"][-1]),
    }
    if not np.isfinite(out["train_gates_mean_tail"]):
        out["train_gates_mean_tail"] = 0.0
    for suffix in ("_nom", "_seg"):
        for key, src in (("gates_gained_tail", "gates_gained_mean"),
                         ("gates_mean_tail", "gates_mean")):
            values = col.get(f"{src}{suffix}")
            out[f"train_{key}{suffix}"] = (
                _nanmean(values[-tail:]) if values is not None else float("nan")
            )
        eps = col.get(f"n_episodes{suffix}")
        out[f"train_n_episodes_tail{suffix}"] = (
            _nanmean(eps[-tail:]) if eps is not None else float("nan")
        )
    # laps: nominal starts only. Remaining passes completed: segment spawns only.
    lap = col.get("frac_success_nom")
    out["train_frac_lap_tail"] = _nanmean(lap[-tail:]) if lap is not None else float("nan")
    rem = col.get("frac_success_seg")
    out["train_frac_remaining_tail_seg"] = (
        _nanmean(rem[-tail:]) if rem is not None else float("nan")
    )
    return out


def _bool(value: Any) -> bool:
    """`episodes.csv` writes python bools, so "False"/"True" as well as "0"/"1" must parse."""
    return str(value).strip().lower() in {"true", "1", "1.0", "yes"}


def summarize_eval(eval_dir: Path) -> dict[str, Any]:
    """Successes, mean gates and the failure causes of an `rl.eval_policy.evaluate` folder."""
    rows = list(csv.DictReader((eval_dir / "episodes.csv").open()))
    gates = np.array([_float(r, "n_gates") for r in rows])
    causes: dict[str, int] = {}
    for r in rows:
        if not _bool(r["success"]):
            causes[r["cause"]] = causes.get(r["cause"], 0) + 1
    return {
        # evaluation 1 starts at the nominal start, so a success here IS a lap
        "eval_laps": int(sum(_bool(r["success"]) for r in rows)),
        "eval_gates_mean": float(gates.mean()),
        "eval_causes": ";".join(f"{k}={v}" for k, v in sorted(causes.items())),
    }


def summarize_spawn_eval(eval_dir: Path) -> dict[str, Any]:
    """Aggregate an `rl.eval_policy.evaluate_spawns` folder, overall and per segment."""
    rows = list(csv.DictReader((eval_dir / "episodes.csv").open()))
    passed = np.array([_bool(r["passed_target"]) for r in rows])
    gained = np.array([_float(r, "gates_from_spawn") for r in rows])
    segments = np.array([int(float(r["segment"])) for r in rows])
    causes: dict[str, int] = {}
    for r, ok in zip(rows, passed):
        if not ok:
            causes[r["cause"]] = causes.get(r["cause"], 0) + 1
    done = np.array([_bool(r["success"]) for r in rows])
    segs = sorted(set(segments.tolist()))
    per_segment = ";".join(
        f"s{seg}={int(passed[segments == seg].sum())}/{int((segments == seg).sum())}"
        for seg in segs
    )
    remaining = ";".join(
        f"s{seg}={int(done[segments == seg].sum())}/{int((segments == seg).sum())}"
        for seg in segs
    )
    return {
        "spawn_n": len(rows),
        "spawn_frac_passed_target": float(passed.mean()),
        "spawn_gates_mean": float(gained.mean()),
        # NOT laps: the episode started in the segment (see LAP_FIELDS)
        "spawn_remaining_completed": int(done.sum()),
        "spawn_per_segment": per_segment,
        "spawn_remaining_per_segment": remaining,
        "spawn_causes": ";".join(f"{k}={v}" for k, v in sorted(causes.items())),
    }


def _verdict(row: dict[str, Any]) -> dict[str, bool]:
    """Criterion D of the brief: when is a 20M run started?

    `passes_nominal`: the nominal evaluation reaches a mean of more than 0.5 gates, or any
    episode completes a LAP - and under the lap accounting of the second brief that means a
    nominal-start episode, so `train_frac_lap_tail` (not the mixed rate) is what counts here.
    `passes_spawn`: at least half of all spawns pass their target gate.
    A cell qualifies if either holds.
    """
    nominal = bool(
        row["eval_gates_mean"] > GATES_THRESHOLD
        or row["eval_laps"] > 0
        or row["train_frac_lap_tail"] > 0
    )
    spawn = bool(row["spawn_frac_passed_target"] >= SPAWN_THRESHOLD)
    return {
        "passes_nominal": nominal,
        "passes_spawn": spawn,
        "passes_criterion": nominal or spawn,
    }


def rank_key(row: dict[str, Any]) -> tuple[float, float, float]:
    """Order of preference for the 20M run: evaluation 1 first, then evaluation 2."""
    return (
        float(row["eval_laps"]),
        float(row["eval_gates_mean"]),
        float(row["spawn_frac_passed_target"]),
    )


def _row_from_dir(run_dir: Path) -> dict[str, Any]:
    """Rebuild a summary row from a finished run folder (no training, no evaluation)."""
    args = json.loads((run_dir / "meta.json").read_text())["args"]
    row: dict[str, Any] = {
        "run": run_dir.name,
        # `spawn_mode` did not exist when G6-G8 ran; their behaviour was the midpoint, i.e. "mid"
        **{k: args.get(k, "mid" if k == "spawn_mode" else None) for k in ARG_FIELDS},
        **summarize_training(run_dir),
        **summarize_eval(run_dir / "eval_final"),
        **summarize_spawn_eval(run_dir / "eval_spawns"),
    }
    row.update(_verdict(row))
    return row


def resummarize(out_dir: str) -> Path:
    """Rewrite `summary.csv`/`summary.json` from every finished cell in `out_dir`."""
    out = Path(out_dir)
    rows = [
        _row_from_dir(d)
        for d in sorted(out.iterdir())
        if d.is_dir()
        and (d / "progress.csv").exists()
        and (d / "eval_final").exists()
        and (d / "eval_spawns").exists()
    ]
    with (out / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        w.writeheader()
        w.writerows(rows)
    (out / "summary.json").write_text(json.dumps(rows, indent=2))
    print(f"Wrote {out}/summary.csv ({len(rows)} rows)")
    return out


def run_one(
    name: str,
    out_root: Path,
    total_timesteps: int,
    seeds: int,
    per_segment: int,
    seed: int,
    ckpt_every: int = 50,
) -> dict[str, Any]:
    """Train one grid cell, run both evaluations, return the summary row.

    `ckpt_every` is in updates (one update = `num_envs * num_steps` = 8192 steps with the grid's
    settings), so the 20M run of criterion D uses 244 for a checkpoint every ~2M steps.
    """
    from rl.eval_policy import evaluate, evaluate_spawns
    from rl.plot_progress import plot
    from rl.ppo import train

    cfg = GRID[name]
    run_dir = out_root / name
    print(f"\n=== {name}: {cfg} | {total_timesteps} steps -> {run_dir}", flush=True)
    train(
        out_dir=str(run_dir), seed=seed, total_timesteps=total_timesteps,
        ckpt_every=ckpt_every, **cfg,
    )
    try:
        plot(str(run_dir))
    except Exception as exc:  # noqa: BLE001  # a failed plot must not lose the run
        print(f"[warn] plot failed: {exc}", flush=True)
    print(f"--- {name}: eval 1 (nominal start, seeds 0-{seeds - 1})", flush=True)
    evaluate(
        ckpt=str(run_dir / "ckpt_final.pt"), seeds=seeds, deterministic=True,
        out_dir=str(run_dir / "eval_final"), stage=f"ppo1c_{name}",
    )
    print(f"--- {name}: eval 2 ({per_segment} spawns per segment)", flush=True)
    evaluate_spawns(
        ckpt=str(run_dir / "ckpt_final.pt"), per_segment=per_segment, deterministic=True,
        out_dir=str(run_dir / "eval_spawns"), stage=f"ppo1c_{name}_spawn",
    )
    row = _row_from_dir(run_dir)
    row["run"] = name
    print(
        f"--- {name}: train gates gained(tail {TAIL}) "
        f"nom={row['train_gates_gained_tail_nom']:.2f} "
        f"seg={row['train_gates_gained_tail_seg']:.2f} "
        f"max={row['train_gates_max']:.0f} | eval1 {row['eval_laps']}/{seeds} "
        f"gates {row['eval_gates_mean']:.2f} [{row['eval_causes']}] | "
        f"eval2 passed {row['spawn_frac_passed_target']:.2f} "
        f"({row['spawn_per_segment']}) gates+{row['spawn_gates_mean']:.2f} | "
        f"passes_criterion={row['passes_criterion']}",
        flush=True,
    )
    return row


def main(
    exp: str | tuple[str, ...] = "G6,G7,G8",
    out_dir: str | None = None,
    total_timesteps: int = 4_000_000,
    seeds: int = 20,
    per_segment: int = 20,
    seed: int = 0,
    ckpt_every: int = 50,
) -> Path:
    """Run the named grid cells in order and write `summary.csv` + `summary.json`."""
    # `fire` turns `--exp=G6,G7` into a tuple and `--exp=G6` into a string.
    parts = exp if isinstance(exp, (list, tuple)) else str(exp).split(",")
    names = [str(n).strip().upper() for n in parts if str(n).strip()]
    unknown = [n for n in names if n not in GRID]
    if unknown:
        raise ValueError(f"unknown runs {unknown}, available: {sorted(GRID)}")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(out_dir) if out_dir else RESULTS_DIR / f"ppo1c_{ts}"
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for name in names:
        rows.append(run_one(name, out, total_timesteps, seeds, per_segment, seed, ckpt_every))
        resummarize(str(out))  # covers cells of earlier invocations in the same folder too
    best = max(rows, key=rank_key) if rows else None
    qualifying = [r for r in rows if r["passes_criterion"]]
    print(f"\nWrote {out}/summary.csv ({len(rows)} cells this invocation)")
    if qualifying:
        pick = max(qualifying, key=rank_key)
        print(f"Criterion D met by {[r['run'] for r in qualifying]}; best = {pick['run']}")
    else:
        print("Criterion D met by no cell: no 20M run (the brief says to stop here).")
        if best is not None:
            print(f"(best anyway by the same order: {best['run']})")
    return out


def eval_checkpoints(
    run_dir: str, every_steps: int = 4_000_000, seeds: int = 20, stage: str = "ppo1c_ckpt"
) -> list[dict[str, Any]]:
    """Run evaluation 1 on the intermediate checkpoints of a finished run.

    Shows whether the nominal-start performance is still improving or has plateaued. Picks the
    checkpoints whose `global_step` is closest to each multiple of `every_steps` (one per multiple,
    never the same file twice) plus `ckpt_final.pt`, writes each into
    `<run_dir>/eval_ckpt_<update>/` and returns one row per checkpoint.
    """
    import torch

    from rl.eval_policy import evaluate

    run = Path(run_dir)
    ckpts = sorted(p for p in run.glob("ckpt_*.pt") if p.name != "ckpt_final.pt")
    steps = {}
    for path in ckpts:
        meta = torch.load(path, map_location="cpu", weights_only=False)
        steps[path] = int(meta["global_step"])
    total = max(steps.values()) if steps else 0
    picked: list[Path] = []
    target = every_steps
    while target <= total:
        best = min(steps, key=lambda p: abs(steps[p] - target))
        if best not in picked:
            picked.append(best)
        target += every_steps
    rows: list[dict[str, Any]] = []
    for path in [*picked, run / "ckpt_final.pt"]:
        name = path.stem
        out = run / f"eval_{name}"
        step = steps.get(path)
        if step is None:
            step = int(torch.load(path, map_location="cpu", weights_only=False)["global_step"])
        print(f"\n--- evaluation 1 of {name} ({step} steps)", flush=True)
        evaluate(
            ckpt=str(path), seeds=seeds, deterministic=True, out_dir=str(out),
            stage=f"{stage}_{name}",
        )
        row = {"checkpoint": name, "global_step": step, **summarize_eval(out)}
        rows.append(row)
    write_rows(run / "eval_checkpoints.csv", rows)
    print("\n| checkpoint | steps | laps/seeds | mean gates | causes |")
    print("|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['checkpoint']} | {r['global_step']} | {r['eval_laps']}/{seeds} "
              f"| {r['eval_gates_mean']:.2f} | {r['eval_causes']} |")
    return rows


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write dict rows to a CSV (header from the first row)."""
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def compare(runs: str, out_csv: str | None = None) -> list[dict[str, Any]]:
    """One table from several finished run folders (`runs` = comma-separated paths).

    Used for the G8-20M vs G9-20M comparison: reads each folder's `progress.csv`, `eval_final/`
    and `eval_spawns/` and returns the summary rows in the given order.
    """
    paths = runs if isinstance(runs, (list, tuple)) else str(runs).split(",")
    rows = [_row_from_dir(Path(str(p).strip())) for p in paths if str(p).strip()]
    if out_csv:
        write_rows(Path(out_csv), [{k: r.get(k) for k in SUMMARY_FIELDS} for r in rows])
    for r in rows:
        print(
            f"{r['run']:>24}  laps {r['eval_laps']}/20  gates {r['eval_gates_mean']:.2f}  "
            f"spawn pass {r['spawn_frac_passed_target']:.2f} "
            f"({r['spawn_per_segment']})  remaining {r['spawn_remaining_completed']}/80"
        )
    return rows


if __name__ == "__main__":
    fire.Fire({
        "main": main,
        "run_one": run_one,
        "resummarize": resummarize,
        "eval_checkpoints": eval_checkpoints,
        "compare": compare,
    })
