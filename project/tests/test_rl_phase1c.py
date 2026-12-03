"""Tests for rl.phase1c: the grid of the brief, the two summaries and criterion D."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from rl.phase1c import (
    GATES_THRESHOLD,
    GRID,
    LAP_FIELDS,
    SPAWN_THRESHOLD,
    SUMMARY_FIELDS,
    _row_from_dir,
    _verdict,
    compare,
    rank_key,
    resummarize,
    summarize_eval,
    summarize_spawn_eval,
    summarize_training,
)

PROGRESS_COLS = [
    "update", "global_step", "gates_mean", "gates_max", "frac_success", "frac_cause_gate",
    "frac_cause_obstacle", "frac_cause_floor", "frac_cause_oob", "frac_timeout", "policy_std",
    "entropy", "explained_var", "sps_loop", "wall_s",
    "n_episodes_nom", "gates_mean_nom", "gates_gained_mean_nom", "frac_success_nom",
    "n_episodes_seg", "gates_mean_seg", "gates_gained_mean_seg", "frac_success_seg",
]
EVAL_COLS = ["success", "n_gates", "cause"]
SPAWN_COLS = ["success", "n_gates", "cause", "segment", "passed_target", "gates_from_spawn"]


def _write_run(
    run_dir: Path,
    gates_mean: float = 0.0,
    gates_max: float = 0.0,
    success: float = 0.0,
    gates_nom: float = 0.0,
    gates_seg: float = 0.0,
    eval_gates: tuple[int, ...] = (0, 0),
    eval_success: tuple[bool, ...] = (False, False),
    spawn_passed: tuple[bool, ...] = (False, False, False, False),
    spawn_done: tuple[bool, ...] | None = None,
) -> None:
    """A finished cell: 12 updates, a nominal eval, a spawn eval (one episode per segment)."""
    run_dir.mkdir(parents=True)
    with (run_dir / "progress.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PROGRESS_COLS)
        w.writeheader()
        for i in range(1, 13):
            late = i > 2
            w.writerow({
                "update": i, "global_step": 8192 * i,
                "gates_mean": gates_mean if late else 0.0,
                "gates_max": gates_max if late else 0.0,
                "frac_success": success if late else 0.0,
                "frac_cause_gate": 0.25, "frac_cause_obstacle": 0.0, "frac_cause_floor": 0.5,
                "frac_cause_oob": 0.0, "frac_timeout": 0.25, "policy_std": 0.1, "entropy": -2.0,
                "explained_var": 0.9, "sps_loop": 8000.0, "wall_s": 10.0 * i,
                "n_episodes_nom": 4, "gates_mean_nom": gates_nom if late else 0.0,
                "gates_gained_mean_nom": gates_nom if late else 0.0, "frac_success_nom": 0.0,
                "n_episodes_seg": 12, "gates_mean_seg": gates_seg if late else 0.0,
                "gates_gained_mean_seg": (gates_seg - 1.5) if late else 0.0,
                "frac_success_seg": success if late else 0.0,
            })
    ev = run_dir / "eval_final"
    ev.mkdir()
    with (ev / "episodes.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=EVAL_COLS)
        w.writeheader()
        for g, ok in zip(eval_gates, eval_success):
            w.writerow({"success": str(ok), "n_gates": g, "cause": "success" if ok else "timeout"})
    sp = run_dir / "eval_spawns"
    sp.mkdir()
    with (sp / "episodes.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SPAWN_COLS)
        w.writeheader()
        done = spawn_done or (False,) * len(spawn_passed)
        for seg, (ok, fin) in enumerate(zip(spawn_passed, done)):
            w.writerow({"success": str(fin), "n_gates": seg + int(ok), "cause": "gate",
                        "segment": seg, "passed_target": str(ok),
                        "gates_from_spawn": int(ok)})
    (run_dir / "meta.json").write_text(json.dumps({"args": {
        "gamma": 0.99, "ent_coef": 0.001, "init_logstd": -1.0, "gate_bonus": 0.0,
        "num_steps": 32, "init_mode": "segments", "p_nominal": 0.25, "crash_penalty": 1.0,
        "spawn_mode": "uniform", "total_timesteps": 98304,
    }}))


def test_grid_matches_the_brief():
    assert set(GRID) == {"G6", "G7", "G8", "G9"}
    for name in GRID:  # the base is phase-1b G2 plus the two flags the brief fixes
        assert GRID[name]["gamma"] == 0.99
        assert GRID[name]["init_logstd"] == -1.0
        assert GRID[name]["num_steps"] == 32
        assert GRID[name]["ent_coef"] == 0.001
        assert GRID[name]["gate_bonus"] == 0.0
    assert GRID["G6"]["init_mode"] == "segments" and GRID["G6"]["crash_penalty"] == 10.0
    assert GRID["G7"]["init_mode"] == "segments" and GRID["G7"]["crash_penalty"] == 1.0
    assert GRID["G8"]["init_mode"] == "nominal" and GRID["G8"]["crash_penalty"] == 1.0
    assert GRID["G6"]["p_nominal"] == GRID["G7"]["p_nominal"] == 0.25
    assert "p_nominal" not in GRID["G8"]  # meaningless without segment spawns
    # G9 = G7 with the spawn base point drawn along the segment
    assert GRID["G9"] == {**GRID["G7"], "spawn_mode": "uniform"}
    assert "spawn_mode" not in GRID["G7"]  # i.e. the default "mid"


def test_summarize_training_splits_by_start_type(tmp_path: Path):
    _write_run(tmp_path / "G", gates_mean=1.0, gates_max=3.0, gates_nom=0.25, gates_seg=1.25)
    s = summarize_training(tmp_path / "G", tail=10)
    assert s["train_gates_mean_tail"] == pytest.approx(1.0)
    assert s["train_gates_mean_tail_nom"] == pytest.approx(0.25)
    assert s["train_gates_mean_tail_seg"] == pytest.approx(1.25)
    # the gained columns subtract the segment offset the spawn starts with
    assert s["train_gates_gained_tail_nom"] == pytest.approx(0.25)
    assert s["train_gates_gained_tail_seg"] == pytest.approx(-0.25)
    assert s["train_n_episodes_tail_nom"] == pytest.approx(4.0)
    assert s["train_n_episodes_tail_seg"] == pytest.approx(12.0)
    assert s["train_gates_max"] == 3.0
    assert s["policy_std_end"] == pytest.approx(0.1) and s["wall_s"] == pytest.approx(120.0)


def test_laps_count_only_nominal_starts(tmp_path: Path):
    """A segment spawn that reaches the end of the sequence is NOT a lap (step 2 of the brief)."""
    _write_run(tmp_path / "G", success=0.5, gates_nom=0.0, gates_seg=2.0)
    s = summarize_training(tmp_path / "G", tail=10)
    # the fixture sets frac_success_nom = 0 and frac_success_seg = success
    assert s["train_frac_lap_tail"] == 0.0, "no nominal episode finished: no lap"
    assert s["train_frac_remaining_tail_seg"] == pytest.approx(0.5)
    assert s["train_frac_success_mixed"] == pytest.approx(0.5)
    assert set(LAP_FIELDS) <= set(s)


def test_summarize_training_tolerates_a_run_without_the_split_columns(tmp_path: Path):
    """A phase-1a/1b `progress.csv` has no `_nom`/`_seg` columns: those must read as NaN."""
    run = tmp_path / "old"
    run.mkdir()
    cols = [c for c in PROGRESS_COLS if not c.endswith(("_nom", "_seg"))]
    with (run / "progress.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerow(dict.fromkeys(cols, 0.0) | {"wall_s": 1.0, "sps_loop": 10.0})
    s = summarize_training(run, tail=5)
    import math

    assert math.isnan(s["train_gates_mean_tail_seg"])
    assert math.isnan(s["train_gates_gained_tail_seg"])
    assert s["train_gates_mean_tail"] == 0.0


def test_summarize_eval_counts_successes_and_causes(tmp_path: Path):
    _write_run(tmp_path / "G", eval_gates=(0, 2))
    s = summarize_eval(tmp_path / "G" / "eval_final")
    assert s["eval_laps"] == 0  # evaluation 1 starts at the pad, so a success IS a lap
    assert s["eval_gates_mean"] == pytest.approx(1.0)
    assert s["eval_causes"] == "timeout=2"


def test_summarize_spawn_eval_reports_overall_and_per_segment(tmp_path: Path):
    _write_run(tmp_path / "G", spawn_passed=(True, False, True, False))
    s = summarize_spawn_eval(tmp_path / "G" / "eval_spawns")
    assert s["spawn_n"] == 4
    assert s["spawn_frac_passed_target"] == pytest.approx(0.5)
    assert s["spawn_gates_mean"] == pytest.approx(0.5)
    assert s["spawn_per_segment"] == "s0=1/1;s1=0/1;s2=1/1;s3=0/1"
    assert s["spawn_causes"] == "gate=2"  # only the episodes that did NOT pass
    # the spawn eval never reports laps, only "completed the remaining passes"
    assert "spawn_laps" not in s
    assert s["spawn_remaining_completed"] == 0
    assert s["spawn_remaining_per_segment"] == "s0=0/1;s1=0/1;s2=0/1;s3=0/1"


def test_spawn_eval_remaining_completed_is_not_a_lap(tmp_path: Path):
    run = tmp_path / "G"
    _write_run(run, spawn_passed=(False, False, False, True), spawn_done=(False, False, False, True))
    s = summarize_spawn_eval(run / "eval_spawns")
    assert s["spawn_remaining_completed"] == 1
    assert s["spawn_remaining_per_segment"] == "s0=0/1;s1=0/1;s2=0/1;s3=1/1"
    row = _row_from_dir(run)
    assert row["eval_laps"] == 0, "a segment spawn finishing the sequence is not a lap"
    assert row["spawn_remaining_completed"] == 1


def test_verdict_implements_criterion_d():
    base = {"eval_gates_mean": 0.0, "eval_laps": 0, "train_frac_lap_tail": 0.0,
            "spawn_frac_passed_target": 0.0}
    assert _verdict(base) == {"passes_nominal": False, "passes_spawn": False,
                              "passes_criterion": False}
    # eval 1: mean gates above 0.5, or any lap
    assert _verdict(dict(base, eval_gates_mean=GATES_THRESHOLD + 0.01))["passes_criterion"]
    assert not _verdict(dict(base, eval_gates_mean=GATES_THRESHOLD))["passes_nominal"]
    assert _verdict(dict(base, eval_laps=1))["passes_nominal"]
    assert _verdict(dict(base, train_frac_lap_tail=0.001))["passes_nominal"]
    # eval 2: at least half the spawns pass their target gate
    assert _verdict(dict(base, spawn_frac_passed_target=SPAWN_THRESHOLD))["passes_spawn"]
    assert not _verdict(dict(base, spawn_frac_passed_target=0.49))["passes_spawn"]
    assert _verdict(dict(base, spawn_frac_passed_target=0.6)) == {
        "passes_nominal": False, "passes_spawn": True, "passes_criterion": True}


def test_rank_key_prefers_evaluation_one():
    """The brief orders candidates by eval 1 first, then by eval 2."""
    weak_nominal = {"eval_laps": 0, "eval_gates_mean": 0.1, "spawn_frac_passed_target": 0.9}
    strong_nominal = {"eval_laps": 0, "eval_gates_mean": 0.4, "spawn_frac_passed_target": 0.1}
    a_lap = {"eval_laps": 1, "eval_gates_mean": 0.4, "spawn_frac_passed_target": 0.0}
    assert max([weak_nominal, strong_nominal], key=rank_key) is strong_nominal
    assert max([weak_nominal, strong_nominal, a_lap], key=rank_key) is a_lap
    # only when eval 1 ties does eval 2 decide
    tie_a = dict(weak_nominal, eval_gates_mean=0.4)
    assert max([tie_a, strong_nominal], key=rank_key) is tie_a


def test_resummarize_rebuilds_every_cell(tmp_path: Path):
    _write_run(tmp_path / "G6")
    _write_run(tmp_path / "G7", spawn_passed=(True, True, True, False))
    (tmp_path / "G8").mkdir()  # unfinished: no progress.csv, must be skipped
    resummarize(str(tmp_path))
    rows = list(csv.DictReader((tmp_path / "summary.csv").open()))
    assert [r["run"] for r in rows] == ["G6", "G7"]
    assert list(rows[0]) == SUMMARY_FIELDS
    assert rows[0]["passes_criterion"] == "False"
    assert rows[1]["passes_spawn"] == "True" and rows[1]["passes_criterion"] == "True"
    assert json.loads((tmp_path / "summary.json").read_text())[1]["run"] == "G7"


def test_row_from_dir_reads_the_phase_1c_arguments(tmp_path: Path):
    _write_run(tmp_path / "G7")
    row = _row_from_dir(tmp_path / "G7")
    assert row["init_mode"] == "segments" and row["p_nominal"] == 0.25
    assert row["crash_penalty"] == 1.0 and row["ent_coef"] == 0.001
    assert row["spawn_mode"] == "uniform"  # the fixture's meta.json


def test_compare_puts_several_runs_in_one_table(tmp_path: Path):
    _write_run(tmp_path / "A", eval_gates=(1, 1))
    _write_run(tmp_path / "B", spawn_passed=(True, True, True, True))
    rows = compare(f"{tmp_path / 'A'},{tmp_path / 'B'}", out_csv=str(tmp_path / "cmp.csv"))
    assert [r["run"] for r in rows] == ["A", "B"]
    assert rows[0]["eval_gates_mean"] == pytest.approx(1.0)
    assert rows[1]["spawn_frac_passed_target"] == pytest.approx(1.0)
    out = list(csv.DictReader((tmp_path / "cmp.csv").open()))
    assert list(out[0]) == SUMMARY_FIELDS and len(out) == 2
