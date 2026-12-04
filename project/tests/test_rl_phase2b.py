"""Tests for rl.phase2b: the grid, the two runs, checkpoint picking and the summary table."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
import torch

from rl.phase1c import GRID as PHASE1C_GRID
from rl.phase2b import (
    EVAL_STEPS,
    G9_CKPT,
    GRID_DELAYS,
    GRID_K_ENDS,
    RPY_SCALE_RETUNED,
    SUMMARY_FIELDS,
    T_TRAJ,
    cells,
    ckpt_every_updates,
    g9_plus_dr,
    markdown_table,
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
            "thrust_above_hi_pct": 34.5, "thrust_hi_N": 0.64,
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
