"""Tests for rl.phase1b: summary parsing and the pass/fail verdict of the brief."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from rl.phase1b import (
    GRID,
    SUMMARY_FIELDS,
    _bool,
    _row_from_dir,
    _verdict,
    resummarize,
    summarize_eval,
    summarize_training,
)

PROGRESS_COLS = [
    "update", "global_step", "gates_mean", "gates_max", "frac_success", "frac_cause_gate",
    "frac_cause_obstacle", "frac_cause_floor", "frac_cause_oob", "frac_timeout", "policy_std",
    "entropy", "explained_var", "sps_loop", "wall_s",
]


def _write_run(run_dir: Path, gates_mean: float, gates_max: float, success: float = 0.0) -> None:
    """A minimal finished run folder: 12 updates, an eval of 2 episodes, a meta.json."""
    run_dir.mkdir(parents=True)
    with (run_dir / "progress.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PROGRESS_COLS)
        w.writeheader()
        for i in range(1, 13):
            w.writerow({
                "update": i, "global_step": 8192 * i,
                "gates_mean": gates_mean if i > 2 else 0.0,
                "gates_max": gates_max if i > 2 else 0.0,
                "frac_success": success if i > 2 else 0.0,
                "frac_cause_gate": 0.25, "frac_cause_obstacle": 0.0, "frac_cause_floor": 0.5,
                "frac_cause_oob": 0.0, "frac_timeout": 0.25, "policy_std": 0.1, "entropy": -2.0,
                "explained_var": 0.9, "sps_loop": 8000.0, "wall_s": 10.0 * i,
            })
    ev = run_dir / "eval_final"
    ev.mkdir()
    with (ev / "episodes.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["success", "n_gates", "cause"])
        w.writeheader()
        w.writerow({"success": "False", "n_gates": 0, "cause": "timeout"})
        w.writerow({"success": "False", "n_gates": 2, "cause": "gate"})
    (run_dir / "meta.json").write_text(json.dumps({"args": {
        "gamma": 0.99, "ent_coef": 0.0, "init_logstd": -1.0, "gate_bonus": 0.0,
        "num_steps": 32, "total_timesteps": 98304,
    }}))


def test_bool_parses_python_booleans():
    """`episodes.csv` holds "True"/"False", which float() cannot read."""
    assert _bool("True") and _bool("true") and _bool("1")
    assert not _bool("False") and not _bool("") and not _bool("0")


def test_summarize_training_uses_the_tail_and_the_overall_maximum(tmp_path: Path):
    _write_run(tmp_path / "G", gates_mean=1.0, gates_max=3.0)
    s = summarize_training(tmp_path / "G", tail=10)
    assert s["train_gates_mean_tail"] == pytest.approx(1.0)  # the two zero updates are outside
    assert s["train_gates_max"] == 3.0
    assert s["frac_cause_floor"] == pytest.approx(0.5)
    assert s["policy_std_end"] == pytest.approx(0.1) and s["wall_s"] == pytest.approx(120.0)


def test_summarize_eval_counts_successes_and_causes(tmp_path: Path):
    _write_run(tmp_path / "G", gates_mean=0.0, gates_max=0.0)
    s = summarize_eval(tmp_path / "G" / "eval_final")
    assert s["eval_successes"] == 0
    assert s["eval_gates_mean"] == pytest.approx(1.0)
    assert s["eval_causes"] == "gate=1;timeout=1"


def test_verdict_follows_the_brief_not_the_weak_signal():
    """`passes_gates` must need a sustained mean > 0.5 or a completed lap, not one lucky gate."""
    lucky = {"train_gates_mean_tail": 0.0, "train_gates_max": 1.0,
             "train_frac_success_tail": 0.0, "eval_successes": 0, "eval_gates_mean": 0.0}
    assert _verdict(lucky) == {"any_gate_passed": True, "passes_gates": False}
    progress = dict(lucky, train_gates_mean_tail=0.6)
    assert _verdict(progress)["passes_gates"]
    lap = dict(lucky, eval_successes=1)
    assert _verdict(lap)["passes_gates"]
    none = dict(lucky, train_gates_max=0.0)
    assert _verdict(none) == {"any_gate_passed": False, "passes_gates": False}


def test_resummarize_rebuilds_every_cell(tmp_path: Path):
    _write_run(tmp_path / "G1", gates_mean=0.0, gates_max=1.0)
    _write_run(tmp_path / "G2", gates_mean=0.8, gates_max=2.0)
    (tmp_path / "G3").mkdir()  # unfinished: no progress.csv, must be skipped
    resummarize(str(tmp_path))
    rows = list(csv.DictReader((tmp_path / "summary.csv").open()))
    assert [r["run"] for r in rows] == ["G1", "G2"]
    assert list(rows[0]) == SUMMARY_FIELDS
    assert rows[0]["passes_gates"] == "False" and rows[1]["passes_gates"] == "True"
    assert json.loads((tmp_path / "summary.json").read_text())[1]["run"] == "G2"


def test_row_from_dir_reads_the_arguments_of_the_run(tmp_path: Path):
    _write_run(tmp_path / "G2", gates_mean=0.0, gates_max=0.0)
    row = _row_from_dir(tmp_path / "G2")
    assert row["gamma"] == 0.99 and row["init_logstd"] == -1.0 and row["num_steps"] == 32


def test_grid_cells_match_the_brief():
    assert set(GRID) == {"G1", "G2", "G3", "G4", "G5"}
    assert GRID["G1"] == {"gamma": 0.99, "ent_coef": 0.0}
    assert GRID["G2"]["init_logstd"] == -1.0 and GRID["G3"]["gamma"] == 0.995
    assert GRID["G4"]["gate_bonus"] == 1.0  # deviation from the paper's reward
    assert GRID["G5"]["num_steps"] == 64
