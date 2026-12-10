"""Tests for rl.phase2b: the grid, the two runs, checkpoint picking and the summary table."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import torch

import rl.phase2b as phase2b
from rl.phase1c import GRID as PHASE1C_GRID
from rl.phase2b import (
    EVAL_STEPS,
    EXTRA_DEFAULT,
    G9_CKPT,
    GRID_DELAYS,
    GRID_K_ENDS,
    MPC_LAP_S,
    PARITY_IGNORED,
    RPY_SCALE_RETUNED,
    SUMMARY_FIELDS,
    T_TRAJ,
    THRUST_COLUMNS,
    WORKERS_DEFAULT,
    cells,
    ckpt_every_updates,
    g9_plus_dr,
    markdown_table,
    mpc_grid,
    nominal_lap_time,
    pick_checkpoints,
    runs,
    summary,
    write_rows,
)


def test_the_grid_is_the_phase_2a_grid_with_d2_in_every_column():
    """12 cells: the MPC's expB product, so the policy and MPC rows line up."""
    c = cells()
    assert len(c) == 12 == len(GRID_DELAYS) * len(GRID_K_ENDS)
    assert {(x["delay"], x["k_end"]) for x in c} == {
        (d, k) for d in GRID_DELAYS for k in GRID_K_ENDS
    }
    for k in GRID_K_ENDS:
        assert (2, k) in {(x["delay"], x["k_end"]) for x in c}, f"d=2 missing at k={k}"
    assert [x["cell"] for x in c[:2]] == ["d0_k1", "d0_k0.85"]
    assert len({x["cell"] for x in c}) == 12, "cell labels must be unique"


def test_both_runs_are_the_g9_configuration_plus_dr():
    """Nothing but `dr`, the step budget and the warm start may differ from phase 1c's G9."""
    r = runs()
    assert set(r) == {"G10", "G11"}
    for name, cfg in r.items():
        for key, value in PHASE1C_GRID["G9"].items():
            assert cfg[key] == value, f"{name} changed {key} away from G9"
        assert cfg["dr"] is True
    assert r["G10"]["total_timesteps"] == 30_000_000 and r["G10"]["init_from"] is None
    assert r["G11"]["total_timesteps"] == 10_000_000
    assert r["G11"]["init_from"] == G9_CKPT and "g9" in G9_CKPT.lower()
    assert g9_plus_dr()["spawn_mode"] == "uniform"  # G9 is the "uniform" spawn cell


def test_the_g9_warm_start_checkpoint_exists():
    """The path in `G9_CKPT` is the policy phase 2b starts from; a typo must fail here."""
    assert (Path(__file__).resolve().parents[1] / G9_CKPT).exists(), G9_CKPT


def test_a_checkpoint_every_two_million_steps_is_244_updates():
    """One update is num_envs * num_steps = 8192 steps with the G9 settings."""
    cfg = {"num_envs": 256, "num_steps": 32, "total_timesteps": 30_000_000}
    assert ckpt_every_updates(cfg) == 244
    assert 244 * 8192 == pytest.approx(2_000_000, rel=1e-3)
    assert ckpt_every_updates(cfg, steps=4_000_000) == 488
    assert ckpt_every_updates(cfg, steps=1) == 1, "never zero"
    assert ckpt_every_updates({**runs()["G10"], "init_from": None}) == 244


def test_nominal_lap_time_averages_the_laps_only(tmp_path: Path):
    rows = [
        {"success": "True", "time_s": 5.2}, {"success": "True", "time_s": 5.4},
        {"success": "False", "time_s": 30.0},
    ]
    write_rows(tmp_path / "episodes.csv", rows)
    assert nominal_lap_time(tmp_path) == pytest.approx(5.3)


def test_nominal_lap_time_without_a_lap_is_not_a_number(tmp_path: Path):
    import math

    write_rows(tmp_path / "episodes.csv", [{"success": "False", "time_s": 30.0}])
    assert math.isnan(nominal_lap_time(tmp_path))


def _fake_ckpt(path: Path, step: int) -> None:
    torch.save({"state_dict": {}, "obs_dim": 41, "act_dim": 3, "args": {},
                "global_step": step}, path)


def test_checkpoints_are_picked_at_every_four_million_steps_plus_the_final(tmp_path: Path):
    """A 30M run with a checkpoint every ~2M gives evaluations at 4, 8, ... 28M and the end."""
    steps = [244 * 8192 * i for i in range(1, 16)]  # ~2M apart, up to ~30M
    for i, s in enumerate(steps, 1):
        _fake_ckpt(tmp_path / f"ckpt_{i:05d}.pt", s)
    _fake_ckpt(tmp_path / "ckpt_final.pt", steps[-1])
    picked = pick_checkpoints(tmp_path, every_steps=EVAL_STEPS)
    assert picked[-1][0].name == "ckpt_final.pt"
    chosen = [s for _, s in picked[:-1]]
    assert len(chosen) == 7, chosen  # 4, 8, 12, 16, 20, 24, 28 M
    for i, s in enumerate(chosen, 1):
        assert abs(s - i * EVAL_STEPS) <= 244 * 8192 / 2, (i, s)
    assert len(set(p for p, _ in picked[:-1])) == len(chosen), "no file twice"


def test_a_short_run_only_evaluates_its_final_checkpoint(tmp_path: Path):
    _fake_ckpt(tmp_path / "ckpt_00001.pt", 8192)
    _fake_ckpt(tmp_path / "ckpt_final.pt", 16384)
    picked = pick_checkpoints(tmp_path, every_steps=EVAL_STEPS)
    assert [p.name for p, _ in picked] == ["ckpt_final.pt"]


def _scenario_rows(n: int, laps: int) -> list[dict]:
    return [
        {
            "scenario": f"d{d}_k{k:g}", "delay": d, "k_end": k, "T_end": 5.25,
            "t_end_mode": "n/a" if k == 1.0 else "lap", "n": n,
            "laps": laps if (d == 0 and k == 1.0) else 0,
            "lap_rate": (laps / n) if (d == 0 and k == 1.0) else 0.0,
            "ci_low": 0.0, "ci_high": 1.0, "lap_time_mean_s": 5.25, "lap_time_std_s": 0.1,
            "lap_time_min_s": 5.1, "lap_time_max_s": 5.4, "gates_mean": 5.0, "causes": "-",
            "n_distinct": n, "thrust_cmd_max": 0.79, "thrust_cmd_mean": 0.49,
            "thrust_p50": 0.47, "thrust_p90": 0.70, "thrust_p99": 0.78,
            "thrust_above_hi_pct": 34.5, "thrust_sat_pct": 2.1,
            "thrust_sat_run_max_ms": 60.0, "thrust_hi_N": 0.64, "thrust_sat_N": 0.79,
        }
        for d in GRID_DELAYS
        for k in GRID_K_ENDS
    ]


def test_the_summary_collects_every_grid_under_the_folder(tmp_path: Path):
    """One row per controller and cell, from the policy grids and the MPC grids alike."""
    (tmp_path / "grid_G10").mkdir()
    (tmp_path / "grid_mpc_default").mkdir()
    write_rows(tmp_path / "grid_G10" / "scenarios.csv", _scenario_rows(50, 50))
    write_rows(tmp_path / "grid_mpc_default" / "conditions.csv", _scenario_rows(50, 49))
    path = summary(str(tmp_path))
    rows = list(csv.DictReader(path.open()))
    assert len(rows) == 24
    assert list(rows[0]) == list(SUMMARY_FIELDS)
    assert {r["controller"] for r in rows} == {"G10", "mpc_default"}
    g10 = [r for r in rows if r["controller"] == "G10"]
    assert {r["cell"] for r in g10} == {c["cell"] for c in cells()}
    nominal = next(r for r in g10 if r["cell"] == "d0_k1")
    assert nominal["successes"] == "50" and nominal["thrust_above_hi_pct"] == "34.5"
    assert nominal["source"] == "grid_G10/scenarios.csv"
    # the columns that separate the controllers must survive into the summary
    assert nominal["thrust_p99"] == "0.78" and nominal["thrust_sat_run_max_ms"] == "60.0"
    assert set(THRUST_COLUMNS) <= set(SUMMARY_FIELDS)


def test_the_summary_also_takes_in_the_periodic_evaluations(tmp_path: Path):
    (tmp_path / "G10").mkdir()
    write_rows(tmp_path / "G10" / "eval_progress.csv", [{
        "checkpoint": "ckpt_00488", "global_step": 3997696, "scenario": "d=1",
        "delay": 1, "k_end": 1.0, "T_end": 5.3, "n": 20, "successes": 4, "rate": 0.2,
        "ci_low": 0.08, "ci_high": 0.42, "lap_time_mean_s": 5.5, "gates_mean": 3.1,
        "causes": "gate=16", "n_distinct": 11,
    }])
    rows = list(csv.DictReader(summary(str(tmp_path)).open()))
    assert len(rows) == 1
    assert rows[0]["controller"] == "G10@3997696" and rows[0]["t_end_mode"] == "progress"
    assert rows[0]["successes"] == "4" and rows[0]["n_distinct"] == "11"


def test_an_empty_folder_summarizes_to_nothing(tmp_path: Path):
    path = summary(str(tmp_path))
    assert not path.exists()


def test_the_markdown_table_is_a_delay_by_k_end_grid():
    # `markdown_table` reads summary-shaped rows (as `summary` builds them), not scenario rows
    md = markdown_table([
        {**r, "controller": "G10", "cell": r["scenario"], "successes": r["laps"]}
        for r in _scenario_rows(50, 50)
    ])
    assert "### G10" in md
    assert "| d \\ k_end | 1 | 0.85 | 0.7 | 0.55 |" in md
    assert "50/50 [0.00, 1.00]" in md
    assert md.count("| **2** |") == 1, "one row per delay"


def test_the_retune_of_stage_d_is_the_round_4_winner():
    """`rpy_weight_scale=30` at `T_traj=18.75` is the setting expF measured 18/20 at d=1 with."""
    assert RPY_SCALE_RETUNED == 30.0
    assert T_TRAJ == 18.75


# region stage c: G9 on the same grid


def test_stage_c_puts_g9_on_the_grid_by_default(tmp_path: Path, monkeypatch):
    """G9, G10 and G11 must be the same 12 cells in the same folder, so G9 comes in by default."""
    assert EXTRA_DEFAULT == f"G9={G9_CKPT}"
    seen: list[tuple[str, str]] = []
    monkeypatch.setattr(phase2b, "policy_grid",
                        lambda ckpt, out, label, **kw: seen.append((label, ckpt)) or Path(out))
    for name in runs():  # pretend both trainings finished
        (tmp_path / name).mkdir()
        (tmp_path / name / "ckpt_final.pt").touch()
    phase2b.final_policies(str(tmp_path))
    assert [label for label, _ in seen] == ["G10", "G11", "G9"]
    g9_ckpt = dict(seen)["G9"]
    assert g9_ckpt.endswith("ckpt_final.pt") and Path(g9_ckpt).is_absolute()
    assert Path(g9_ckpt) == (Path(__file__).resolve().parents[1] / G9_CKPT).resolve()


def test_stage_c_can_be_asked_for_the_new_policies_only(tmp_path: Path, monkeypatch):
    seen: list[str] = []
    monkeypatch.setattr(phase2b, "policy_grid",
                        lambda ckpt, out, label, **kw: seen.append(label) or Path(out))
    (tmp_path / "G10").mkdir()
    (tmp_path / "G10" / "ckpt_final.pt").touch()
    phase2b.final_policies(str(tmp_path), extra="")
    assert seen == ["G10"]


# region stage d: the T_end rule, the cell order and the parallel plan


def _fake_episode(task: tuple, lap_s: float = 17.2) -> tuple[dict, list[float]]:
    """A row shaped like `run_eval.make_row` + the stage-d extras, for a cell that always laps."""
    from rl.robust import thrust_metrics

    label, cell, seed, T_end, T_traj, rpy = task
    trace = [0.5] * 10
    return {
        "stage": label, "T_traj": T_traj, "condition": cell["cell"], "seed": seed,
        "success": True, "n_gates": 5, "n_gates_total": 5, "steps": int(lap_s * 50),
        "time_s": lap_s, "cause": "success", "group": "success",
        "delay": cell["delay"], "k_end": cell["k_end"], "T_end": T_end,
        "rpy_weight_scale": rpy, "wall_s": 0.01, **thrust_metrics(trace),
    }, trace


@pytest.fixture
def no_simulator(monkeypatch):
    """Replace stage d's episode runner, so the grid logic can be tested without the simulator."""
    import contextlib

    @contextlib.contextmanager
    def runner(workers, config, T_end, work_root):
        yield lambda tasks: (_fake_episode(t) for t in tasks)

    monkeypatch.setattr(phase2b, "_mpc_runner", runner)


def test_the_mpc_ramp_ends_at_the_mpc_own_measured_lap(tmp_path: Path, no_simulator):
    """The rule for every controller: k_end is reached at the end of its own nominal lap."""
    out = mpc_grid(str(tmp_path / "g"), seeds=2, t_end="lap")
    rows = list(csv.DictReader((out / "episodes.csv").open()))
    assert len(rows) == 24, "12 cells x 2 seeds"
    nominal = [r for r in rows if r["condition"] == "d0_k1"]
    assert [r["condition"] for r in rows[:2]] == ["d0_k1"] * 2, "the nominal cell runs first"
    # 17.2 s is what the fake episodes lap in; T_end of every ramp cell must be that, not T_traj
    assert {float(r["T_end"]) for r in rows if float(r["k_end"]) < 1.0} == {17.2}
    assert float(nominal[0]["T_end"]) == MPC_LAP_S, "no measurement exists yet for the first cell"
    meta = json.loads((out / "meta.json").read_text())
    assert meta["t_end_mode"] == "lap" and meta["T_end"] == 17.2
    assert meta["T_end_nominal_lap_s"] == 17.2 and meta["T_end_fallback"] == MPC_LAP_S


def test_the_old_reading_is_still_available(tmp_path: Path, no_simulator):
    """`--t_end=traj` is the reading of rounds 3-4: the ramp is T_traj, longer than the lap."""
    out = mpc_grid(str(tmp_path / "g"), seeds=1, t_end="traj")
    rows = list(csv.DictReader((out / "episodes.csv").open()))
    assert {float(r["T_end"]) for r in rows} == {T_TRAJ}
    assert json.loads((out / "meta.json").read_text())["t_end_mode"] == "traj"


def test_a_cell_without_a_ramp_is_marked_not_applicable(tmp_path: Path, no_simulator):
    out = mpc_grid(str(tmp_path / "g"), seeds=1, t_end="lap")
    cond = {r["scenario"]: r for r in csv.DictReader((out / "conditions.csv").open())}
    assert len(cond) == 12
    for name, r in cond.items():
        assert r["t_end_mode"] == ("n/a" if float(r["k_end"]) == 1.0 else "lap"), name
    assert cond["d0_k1"]["laps"] == "1" and cond["d0_k1"]["n"] == "1"


def test_the_grid_can_be_restricted_to_named_cells(tmp_path: Path, no_simulator):
    """`only` is what the parity check runs on; an unknown name must not run anything."""
    out = mpc_grid(str(tmp_path / "g"), seeds=3, only="d0_k1,d1_k0.7")
    rows = list(csv.DictReader((out / "episodes.csv").open()))
    assert [r["condition"] for r in rows] == ["d0_k1"] * 3 + ["d1_k0.7"] * 3
    with pytest.raises(ValueError, match="unknown cells"):
        mpc_grid(str(tmp_path / "h"), seeds=1, only="d9_k2")


def test_an_unknown_t_end_mode_is_refused(tmp_path: Path, no_simulator):
    with pytest.raises(ValueError, match="t_end must be"):
        mpc_grid(str(tmp_path / "g"), seeds=1, t_end="eighteen")


def test_stage_d_leaves_one_core_free(monkeypatch):
    """`workers = cores - 1`, and never zero on a single-core machine."""
    import os

    assert WORKERS_DEFAULT == max(1, (os.cpu_count() or 2) - 1)
    passed: list[int | None] = []
    monkeypatch.setattr(phase2b, "mpc_grid",
                        lambda out, **kw: passed.append(kw.get("workers")) or Path(out))
    phase2b.final_mpc("x")
    assert passed == [WORKERS_DEFAULT, WORKERS_DEFAULT]
    passed.clear()
    phase2b.final_mpc("x", workers=3)
    assert passed == [3, 3]


def test_stage_d_runs_both_variants_at_the_lap_t_end(monkeypatch):
    calls: list[dict] = []
    monkeypatch.setattr(phase2b, "mpc_grid", lambda out, **kw: calls.append(kw) or Path(out))
    phase2b.final_mpc("x")
    assert [c["rpy_weight_scale"] for c in calls] == [1.0, RPY_SCALE_RETUNED]
    assert all(c["t_end"] == "lap" for c in calls), "the measured-lap rule is the default"


def test_only_the_wall_clock_may_differ_between_the_serial_and_parallel_rows():
    """Everything else is a function of the seed, so the parity check compares it all."""
    assert PARITY_IGNORED == ("wall_s",)
