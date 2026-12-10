"""Seed replication of the G9 -> G11 chain: is the phase 1c/2b result one run or a result?

Everything reported so far rests on **one** training run a cell. G9 was trained once with
`seed = 0`, G11 was warm started from that one G9 once, and every number in phases 1c, 2b and 2c
descends from those two runs. A difference of 0.2 s in lap time or of two cells in the grid is
only a finding if a second seed does not move it by more.

This module repeats the chain end to end for `seed = 1` and `seed = 2`:

* **G9** - the phase 1c cell, 20M steps, from scratch, **no** domain randomization, with the seed
  changed and nothing else;
* **G11** - that seed's G9 warm started for another 10M steps with `dr = True` and
  `k_end ~ U(0.6, 1.0)`, exactly phase 2b's recipe, so the warm start comes from the matching seed
  rather than from seed 0's G9.

Four new checkpoints. Each gets phase 2b's 12-cell grid at 50 trials and the periodic evaluations
every ~4M steps, which is what makes them comparable with the seed-0 runs already on disk
(`SEED0_RUNS`) cell for cell.

Nothing here is new machinery: `train_run`, `eval_progress` and `policy_grid` are phase 2b's, used
through their `cfg` and axis arguments. The only new thing is the registry of what to train.

The stages are deliberately one training run each, so a stage that dies costs one run and the rest
can be re-run on their own:

    a  G9  seed 1      b  G11 seed 1      c  G9  seed 2      d  G11 seed 2      e  grids + report
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any, Sequence

from rl.phase2b import (
    N_TRIALS,
    eval_progress,
    g9_plus_dr,
    new_out_dir_named,
    nominal_lap_time,
    policy_grid,
    summary,
    train_run,
    write_rows,
)

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

SEEDS = (1, 2)
G9_STEPS = 20_000_000  # the phase 1c run length
G11_STEPS = 10_000_000  # the phase 2b warm start length
# The seed-0 chain already on disk, for the comparison column.
SEED0_RUNS = {
    "G9": "results/ppo1c20m_g9_20261203_173005/G9",
    "G11": "results/ppo2b_20261204_003153/G11",
}
SEED0_GRIDS = {
    "G9": "results/ppo2b_20261204_003153/grid_G9",
    "G11": "results/ppo2b_20261204_003153/grid_G11",
}
STAGES = ("a", "b", "c", "d", "e")
PLAN = (("a", "G9", 1), ("b", "G11", 1), ("c", "G9", 2), ("d", "G11", 2))


def run_name(family: str, seed: int) -> str:
    """`G9s1`, `G11s2`: the run folder for one family at one seed."""
    return f"{family}s{seed}"


def g9_cfg() -> dict[str, Any]:
    """Phase 1c's G9 at 20M, from scratch, without domain randomization."""
    from rl.phase1c import GRID as PHASE1C_GRID

    return {**PHASE1C_GRID["G9"], "total_timesteps": G9_STEPS, "init_from": None}


def g11_cfg(init_from: str) -> dict[str, Any]:
    """Phase 2b's G11: G9 plus domain randomization, warm started from `init_from`."""
    return {**g9_plus_dr(), "total_timesteps": G11_STEPS, "init_from": init_from}


def cfg_for(family: str, seed: int, out_dir: str) -> dict[str, Any]:
    """The configuration of one run; G11 warm starts from the G9 of its OWN seed."""
    if family == "G9":
        return g9_cfg()
    ckpt = Path(out_dir) / run_name("G9", seed) / "ckpt_final.pt"
    return g11_cfg(str(ckpt))


def train_one(out_dir: str, family: str, seed: int, device: str = "cpu") -> Path:
    """Train one run of the chain and evaluate its checkpoints every ~4M steps."""
    name = run_name(family, seed)
    cfg = cfg_for(family, seed, out_dir)
    init = cfg["init_from"]
    if init is not None and not Path(init).exists():
        raise FileNotFoundError(
            f"{name} warm starts from {init}, which does not exist: run the G9 stage of seed "
            f"{seed} first"
        )
    run_dir = train_run(name, out_dir, seed=seed, device=device, cfg=cfg)
    eval_progress(str(run_dir), device=device)
    return run_dir


def grids(
    out_dir: str, plan: Sequence[tuple[str, str, int]] = PLAN, num_envs: int = N_TRIALS,
    seed: int = 0, device: str = "cpu",
) -> list[Path]:
    """Stage e, part 1: phase 2b's 12-cell grid for each new checkpoint.

    `seed` is the EVALUATION seed and stays 0 for every run, because the point is to vary the
    training seed: the 50 worlds must be the same 50 worlds the seed-0 runs were judged on.
    """
    out = Path(out_dir)
    paths = []
    for _, family, train_seed in plan:
        name = run_name(family, train_seed)
        ckpt = out / name / "ckpt_final.pt"
        if not ckpt.exists():
            print(f"[skip] {name}: no checkpoint at {ckpt}", flush=True)
            continue
        print(f"\n=== 12-cell grid: {name}", flush=True)
        paths.append(policy_grid(str(ckpt), str(out / f"grid_{name}"), name,
                                 num_envs=num_envs, seed=seed, device=device))
    return paths


def _rows(path: Path) -> list[dict[str, Any]]:
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def grid_facts(scenarios: Path, rate: float = 0.9) -> dict[str, Any]:
    """Nominal lap, nominal rate and the number of cells at or above `rate`, from one grid."""
    rows = _rows(scenarios)
    nominal = next((r for r in rows if int(r["delay"]) == 0 and float(r["k_end"]) == 1.0), None)
    return {
        "cells": len(rows),
        "cells_at_rate": sum(1 for r in rows if float(r["lap_rate"]) >= rate),
        "nominal_rate": float(nominal["lap_rate"]) if nominal else float("nan"),
        "nominal_lap_s": float(nominal["lap_time_mean_s"]) if nominal else float("nan"),
        "nominal_lap_std_s": float(nominal["lap_time_std_s"]) if nominal else float("nan"),
    }


def seed_table(out_dir: str, rate: float = 0.9) -> list[dict[str, Any]]:
    """One row a (family, seed): the nominal lap and the grid, seed 0 included for comparison."""
    out = Path(out_dir)
    rows: list[dict[str, Any]] = []
    plan: list[tuple[str, int, Path, Path | None]] = []
    for family, grid in SEED0_GRIDS.items():
        run = RESULTS_DIR.parent / SEED0_RUNS[family]
        plan.append((family, 0, RESULTS_DIR.parent / grid / "scenarios.csv", run))
    for _, family, seed in PLAN:
        name = run_name(family, seed)
        plan.append((family, seed, out / f"grid_{name}" / "scenarios.csv", out / name))
    for family, seed, scen, run in plan:
        row: dict[str, Any] = {"family": family, "train_seed": seed,
                               "grid": str(scen.parent), "run": str(run) if run else ""}
        row.update(grid_facts(scen, rate) if scen.exists() else {"cells": 0})
        eval_dir = (run / "eval_ckpt_final_nominal") if run else None
        if eval_dir is not None and (eval_dir / "episodes.csv").exists():
            row["eval20_lap_s"] = round(nominal_lap_time(eval_dir), 4)
        rows.append(row)
    return rows


def seed_markdown(rows: Sequence[dict[str, Any]]) -> str:
    """The seed table as markdown, one row a (family, seed)."""
    head = ("| run | train seed | nominal lap (50 worlds) | nominal rate | cells >= 0.9 |\n"
            "|---|---|---|---|---|")
    lines = [head]
    for r in rows:
        if not r.get("cells"):
            lines.append(f"| {r['family']} | {r['train_seed']} | not run | - | - |")
            continue
        lines.append(
            f"| {r['family']} | {r['train_seed']} | {r['nominal_lap_s']:.3f} +- "
            f"{r['nominal_lap_std_s']:.3f} s | {r['nominal_rate']:.2f} | "
            f"{r['cells_at_rate']}/{r['cells']} |"
        )
    return "\n".join(lines)


def report(out_dir: str, rate: float = 0.9) -> Path:
    """Stage e, part 2: `summary.csv`, `seeds.csv` and the across-seed table."""
    out = Path(out_dir)
    summary(str(out))
    rows = seed_table(str(out), rate)
    write_rows(out / "seeds.csv", rows)
    print("\n### The chain at three training seeds\n", flush=True)
    print(seed_markdown(rows), flush=True)
    return out / "seeds.csv"


def main(
    out_dir: str | None = None,
    stages: str = "abcde",
    device: str = "cpu",
    num_envs: int = N_TRIALS,
) -> Path:
    """Run the stages in order into a fresh (or given) results folder."""
    out = Path(out_dir) if out_dir else new_out_dir_named("ppo_seeds")
    out.mkdir(parents=True, exist_ok=True)
    (out / "params.json").write_text(json.dumps({
        "stages": stages, "seeds": list(SEEDS), "g9_steps": G9_STEPS, "g11_steps": G11_STEPS,
        "num_envs": num_envs, "device": device, "seed0_runs": SEED0_RUNS,
        "plan": [{"stage": s, "family": f, "seed": sd} for s, f, sd in PLAN],
    }, indent=2))
    by_stage = {s: (f, sd) for s, f, sd in PLAN}
    done: dict[str, Any] = {}
    for stage in STAGES:
        if stage not in stages:
            continue
        t0 = time.perf_counter()
        print(f"\n{'=' * 90}\n=== stage {stage}  {time.strftime('%Y-%m-%d %H:%M:%S')}\n",
              flush=True)
        if stage in by_stage:
            family, seed = by_stage[stage]
            train_one(str(out), family, seed, device=device)
        else:
            grids(str(out), num_envs=num_envs, device=device)
            report(str(out))
        done[stage] = round(time.perf_counter() - t0, 1)
        (out / "stages.json").write_text(json.dumps(done, indent=2))
        print(f"\n=== stage {stage} OK in {done[stage]:.0f}s", flush=True)
    return out


def status(out_dir: str) -> dict[str, Any]:
    """What is finished in `out_dir` (for watching a night run from another shell)."""
    out = Path(out_dir)
    info: dict[str, Any] = {"out_dir": str(out), "exists": out.exists()}
    if (out / "stages.json").exists():
        info["stages"] = json.loads((out / "stages.json").read_text())
    runs: dict[str, Any] = {}
    for _, family, seed in PLAN:
        name = run_name(family, seed)
        prog = out / name / "progress.csv"
        entry: dict[str, Any] = {"trained": (out / name / "ckpt_final.pt").exists()}
        if prog.exists():
            rows = _rows(prog)
            if rows:
                entry["global_step"] = rows[-1].get("global_step")
                entry["wall_s"] = rows[-1].get("wall_s")
                entry["updates"] = len(rows)
        entry["grid"] = (out / f"grid_{name}" / "scenarios.csv").exists()
        runs[name] = entry
    info["runs"] = runs
    info["seeds.csv"] = (out / "seeds.csv").exists()
    print(json.dumps(info, indent=2), flush=True)
    return info


if __name__ == "__main__":
    import fire

    fire.Fire({
        "main": main,
        "status": status,
        "train_one": train_one,
        "grids": grids,
        "report": report,
        "seed_table": seed_table,
    })
