"""Phase 1b grid: find a PPO setting that passes gates on level 0.

The smoke run of 2026-11-13 (`results/ppo_smoke_20261113_155144/`) passed no gate in 5 619
episodes with the `train_rl.py` defaults. This module runs the grid of the phase-1b brief, each
configuration with its own results folder, and evaluates the final checkpoint through the MPC eval
pipeline (`rl.eval_policy` -> `common.run_episode`, deterministic, seeds 0-19).

    G1  gamma=0.99,  ent_coef=0.0, init_logstd as is (thrust std e^1 = 2.72)
    G2  gamma=0.99,  ent_coef=0.0, init_logstd=-1.0
    G3  gamma=0.995, ent_coef=0.0, init_logstd=-1.0
    G4  G2 + gate_bonus=1.0   (DEVIATION from Song et al.: an extra reward per gate)
    G5  G2 + num_steps=64     (longer rollouts, same batch count per update)

Everything else keeps the defaults of `rl.ppo.Args` (seed 0, num_envs=256, 4M steps).

Usage:
    cd project
    env -u PYTHONPATH pixi run -e tests --frozen python -m rl.phase1b --exp=G1,G2,G3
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

GRID: dict[str, dict[str, Any]] = {
    "G1": {"gamma": 0.99, "ent_coef": 0.0},
    "G2": {"gamma": 0.99, "ent_coef": 0.0, "init_logstd": -1.0},
    "G3": {"gamma": 0.995, "ent_coef": 0.0, "init_logstd": -1.0},
    "G4": {"gamma": 0.99, "ent_coef": 0.0, "init_logstd": -1.0, "gate_bonus": 1.0},
    "G5": {"gamma": 0.99, "ent_coef": 0.0, "init_logstd": -1.0, "num_steps": 64},
}

TAIL = 10  # updates averaged for the "end of training" numbers
SUMMARY_FIELDS = [
    "run", "gamma", "ent_coef", "init_logstd", "gate_bonus", "num_steps", "total_timesteps",
    "train_gates_mean_tail", "train_gates_max", "train_frac_success_tail",
    "frac_cause_gate", "frac_cause_obstacle", "frac_cause_floor", "frac_cause_oob", "frac_timeout",
    "policy_std_end", "entropy_end", "explained_var_end", "sps_loop_mean", "wall_s",
    "eval_successes", "eval_gates_mean", "eval_causes", "any_gate_passed", "passes_gates",
]


def _float(row: dict[str, str], key: str) -> float:
    """Column as float, NaN when missing or empty."""
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return float("nan")


def summarize_training(run_dir: Path, tail: int = TAIL) -> dict[str, Any]:
    """Aggregate `progress.csv`: the tail of training plus the per-run maxima."""
    rows = list(csv.DictReader((run_dir / "progress.csv").open()))
    col = {k: np.array([_float(r, k) for r in rows]) for k in rows[0]}
    last = col["gates_mean"][-tail:]
    return {
        "train_gates_mean_tail": float(np.nanmean(last)) if np.isfinite(last).any() else 0.0,
        "train_gates_max": float(np.nanmax(col["gates_max"])) if np.isfinite(col["gates_max"]).any() else 0.0,
        "train_frac_success_tail": float(np.nanmean(col["frac_success"][-tail:])),
        **{k: float(np.nanmean(col[k][-tail:])) for k in (
            "frac_cause_gate", "frac_cause_obstacle", "frac_cause_floor", "frac_cause_oob",
            "frac_timeout")},
        "policy_std_end": float(col["policy_std"][-1]),
        "entropy_end": float(col["entropy"][-1]),
        "explained_var_end": float(col["explained_var"][-1]),
        "sps_loop_mean": float(np.nanmean(col["sps_loop"])),
        "wall_s": float(col["wall_s"][-1]),
    }


def _bool(value: str) -> bool:
    """`episodes.csv` writes python bools, so "False"/"True" as well as "0"/"1" must parse."""
    return str(value).strip().lower() in {"true", "1", "1.0", "yes"}


def summarize_eval(eval_dir: Path) -> dict[str, Any]:
    """Successes, mean gates and the failure causes of an `rl.eval_policy` folder."""
    rows = list(csv.DictReader((eval_dir / "episodes.csv").open()))
    gates = np.array([_float(r, "n_gates") for r in rows])
    causes: dict[str, int] = {}
    for r in rows:
        if not _bool(r["success"]):
            causes[r["cause"]] = causes.get(r["cause"], 0) + 1
    return {
        "eval_successes": int(sum(_bool(r["success"]) for r in rows)),
        "eval_gates_mean": float(gates.mean()),
        "eval_causes": ";".join(f"{k}={v}" for k, v in sorted(causes.items())),
    }


def _verdict(row: dict[str, Any]) -> dict[str, bool]:
    """The two flags of the brief.

    `passes_gates` is the criterion the brief uses to decide whether a long run is started: mean
    `n_gates_passed` over the last updates above 0.5, or any completed lap (in training or in the
    eval). `any_gate_passed` is the weaker signal "a gate was passed at least once", which a single
    lucky episode in 4M steps satisfies, so it must not drive the decision on its own.
    """
    return {
        "any_gate_passed": bool(row["train_gates_max"] > 0 or row["eval_gates_mean"] > 0),
        "passes_gates": bool(
            row["train_gates_mean_tail"] > 0.5
            or row["train_frac_success_tail"] > 0
            or row["eval_successes"] > 0
        ),
    }


def _row_from_dir(run_dir: Path) -> dict[str, Any]:
    """Rebuild a summary row from a finished run folder (no training, no eval)."""
    args = json.loads((run_dir / "meta.json").read_text())["args"]
    row = {
        "run": run_dir.name,
        **{k: args[k] for k in ("gamma", "ent_coef", "init_logstd", "gate_bonus", "num_steps",
                                "total_timesteps")},
        **summarize_training(run_dir),
        **summarize_eval(run_dir / "eval_final"),
    }
    row.update(_verdict(row))
    return row


def resummarize(out_dir: str) -> Path:
    """Rewrite `summary.csv`/`summary.json` from every finished cell in `out_dir`."""
    out = Path(out_dir)
    rows = [
        _row_from_dir(d)
        for d in sorted(out.iterdir())
        if d.is_dir() and (d / "progress.csv").exists() and (d / "eval_final").exists()
    ]
    with (out / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        w.writeheader()
        w.writerows(rows)
    (out / "summary.json").write_text(json.dumps(rows, indent=2))
    print(f"Wrote {out}/summary.csv ({len(rows)} rows)")
    return out


def run_one(name: str, out_root: Path, total_timesteps: int, seeds: int, seed: int) -> dict[str, Any]:
    """Train one grid cell, evaluate its final checkpoint, return the summary row."""
    from rl.eval_policy import evaluate
    from rl.plot_progress import plot
    from rl.ppo import Args, train

    cfg = GRID[name]
    run_dir = out_root / name
    print(f"\n=== {name}: {cfg} | {total_timesteps} steps -> {run_dir}", flush=True)
    train(out_dir=str(run_dir), seed=seed, total_timesteps=total_timesteps, **cfg)
    try:
        plot(str(run_dir))
    except Exception as exc:  # noqa: BLE001  # a failed plot must not lose the run
        print(f"[warn] plot failed: {exc}", flush=True)
    evaluate(
        ckpt=str(run_dir / "ckpt_final.pt"), seeds=seeds, deterministic=True,
        out_dir=str(run_dir / "eval_final"), stage=f"ppo1b_{name}",
    )
    args = Args.create(**cfg)
    row = {
        "run": name,
        "gamma": args.gamma,
        "ent_coef": args.ent_coef,
        "init_logstd": args.init_logstd,
        "gate_bonus": args.gate_bonus,
        "num_steps": args.num_steps,
        "total_timesteps": total_timesteps,
        **summarize_training(run_dir),
        **summarize_eval(run_dir / "eval_final"),
    }
    row.update(_verdict(row))
    print(
        f"--- {name}: train gates mean(tail {TAIL})={row['train_gates_mean_tail']:.2f} "
        f"max={row['train_gates_max']:.0f} success={row['train_frac_success_tail']:.3f} | "
        f"causes gate={row['frac_cause_gate']:.2f} obst={row['frac_cause_obstacle']:.2f} "
        f"floor={row['frac_cause_floor']:.2f} oob={row['frac_cause_oob']:.2f} "
        f"timeout={row['frac_timeout']:.2f} | std={row['policy_std_end']:.3f} "
        f"sps={row['sps_loop_mean']:.0f} | eval {row['eval_successes']}/{seeds} "
        f"gates {row['eval_gates_mean']:.2f} [{row['eval_causes']}] | "
        f"passes_gates={row['passes_gates']}",
        flush=True,
    )
    return row


def main(
    exp: str | tuple[str, ...] = "G1,G2,G3",
    out_dir: str | None = None,
    total_timesteps: int = 4_000_000,
    seeds: int = 20,
    seed: int = 0,
) -> Path:
    """Run the named grid cells in order and write `summary.csv` + `summary.json`."""
    # `fire` turns `--exp=G1,G2,G3` into a tuple and `--exp=G1` into a string.
    parts = exp if isinstance(exp, (list, tuple)) else str(exp).split(",")
    names = [str(n).strip().upper() for n in parts if str(n).strip()]
    unknown = [n for n in names if n not in GRID]
    if unknown:
        raise ValueError(f"unknown runs {unknown}, available: {sorted(GRID)}")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(out_dir) if out_dir else RESULTS_DIR / f"ppo1b_{ts}"
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for name in names:
        rows.append(run_one(name, out, total_timesteps, seeds, seed))
        resummarize(str(out))  # covers cells of earlier invocations in the same folder too
    print(f"\nWrote {out}/summary.csv ({len(rows)} cells this invocation)")
    return out


if __name__ == "__main__":
    fire.Fire({"main": main, "run_one": run_one, "resummarize": resummarize})
