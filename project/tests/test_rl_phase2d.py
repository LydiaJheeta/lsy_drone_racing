"""Phase 2d: the near-1 sweep, the gate-crossing geometry and the failure/success comparison."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

import rl.phase2d as phase2d
from rl.phase2d import (
    COMPARE_COLS,
    CROSS_FIELDS,
    GATE_HALF_OPENING,
    GATE_SLOT,
    K_NEAR,
    NEAR_POLICIES,
    compare_markdown,
    compare_slot,
    gate_frame,
    near_markdown,
    tilt_deg,
)

ROOT = Path(__file__).resolve().parents[1]


def write(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = fields or list(rows[0])
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


# region the sweep


def test_the_sweep_sits_just_below_one_and_includes_it():
    assert K_NEAR[0] == 1.0, "the nominal cell measures T_end, so it has to be first"
    assert all(0.9 < k < 1.0 for k in K_NEAR[1:])
    assert list(K_NEAR) == sorted(K_NEAR, reverse=True)
    # every step is small: the question is the shape of the edge, not the whole curve
    assert max(K_NEAR) - min(K_NEAR) == pytest.approx(0.05, abs=1e-9)


def test_both_checkpoints_of_the_comparison_exist():
    for label, ckpt in NEAR_POLICIES.items():
        assert (ROOT / ckpt).exists(), f"{label}: {ckpt} is missing"


def test_g13_is_not_trained_here():
    source = (ROOT / "rl" / "phase2d.py").read_text()
    assert "G13" in source, "the module should say that G13 is the test it does NOT run"
    assert "def train" not in source and "train_run" not in source


# endregion
# region the gate frame


def test_a_point_on_the_gate_axis_has_no_lateral_offset():
    # identity quaternion: the gate frame is the world frame
    q = np.array([0.0, 0.0, 0.0, 1.0])
    local = gate_frame(np.array([0.5, 0.0, 0.0]), np.zeros(3), q)
    assert local == pytest.approx([0.5, 0.0, 0.0])


def test_the_gate_frame_rotates_with_the_gate():
    # 90 degrees about z: the world y axis becomes the gate's through axis
    q = np.array([0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4)])
    local = gate_frame(np.array([0.0, 1.0, 0.0]), np.zeros(3), q)
    assert local[0] == pytest.approx(1.0)
    assert local[1] == pytest.approx(0.0, abs=1e-9)


def test_the_offset_is_measured_from_the_gate_centre():
    q = np.array([0.0, 0.0, 0.0, 1.0])
    local = gate_frame(np.array([1.0, 1.1, 2.0]), np.array([1.0, 1.0, 1.8]), q)
    assert local == pytest.approx([0.0, 0.1, 0.2])


def test_level_flight_has_no_tilt_and_a_quarter_turn_is_ninety_degrees():
    assert tilt_deg(np.array([0.0, 0.0, 0.0, 1.0])) == pytest.approx(0.0)
    # 90 degrees about x
    q = np.array([np.sin(np.pi / 4), 0.0, 0.0, np.cos(np.pi / 4)])
    assert tilt_deg(q) == pytest.approx(90.0)
    # yaw alone is not tilt
    yaw = np.array([0.0, 0.0, np.sin(0.6), np.cos(0.6)])
    assert tilt_deg(yaw) == pytest.approx(0.0, abs=1e-9)


def test_tilt_is_batched():
    q = np.array([[0.0, 0.0, 0.0, 1.0], [np.sin(np.pi / 4), 0.0, 0.0, np.cos(np.pi / 4)]])
    assert tilt_deg(q) == pytest.approx([0.0, 90.0])


def test_the_clearance_is_zero_at_the_edge_of_the_opening():
    from rl.env import GATE_BOXES

    nearest = min(abs(c[1]) - h[1] for c, h in GATE_BOXES[2:4])
    assert GATE_HALF_OPENING == pytest.approx(nearest), (
        "the free opening must come from the gate geometry, not from a guess"
    )


# endregion
# region the comparison


def crossing(**kw) -> dict:
    base = {f: 0.0 for f in CROSS_FIELDS}
    base.update({"label": "G12", "world": 0, "slot": GATE_SLOT, "gate_id": 2,
                 "success": True, "n_gates": 5, "cause": "success"})
    base.update(kw)
    return base


def test_the_comparison_splits_the_same_cell_by_outcome(tmp_path: Path):
    rows = [crossing(world=i, success=True, speed=3.0 + 0.1 * i) for i in range(4)]
    rows += [crossing(world=10 + i, success=False, n_gates=3, cause="gate", speed=4.0 + 0.1 * i)
             for i in range(3)]
    write(tmp_path / "gate_crossings.csv", rows, list(CROSS_FIELDS))
    table = {r["quantity"]: r for r in compare_slot(str(tmp_path))}
    assert table["speed"]["n_success"] == 4
    assert table["speed"]["n_fail"] == 3
    assert table["speed"]["success_mean"] == pytest.approx(3.15)
    assert table["speed"]["fail_mean"] == pytest.approx(4.1)
    assert table["speed"]["delta"] == pytest.approx(0.95)
    assert table["speed"]["cohen_d"] > 0


def test_only_the_asked_for_gate_and_policy_are_compared(tmp_path: Path):
    rows = [
        crossing(world=0, slot=3, speed=1.0),
        crossing(world=1, slot=2, speed=99.0),          # another gate
        crossing(world=2, slot=3, label="G11", speed=50.0),  # another policy
    ]
    write(tmp_path / "gate_crossings.csv", rows, list(CROSS_FIELDS))
    table = {r["quantity"]: r for r in compare_slot(str(tmp_path), label="G12", slot=3)}
    assert table["speed"]["n_success"] == 1
    assert table["speed"]["success_mean"] == pytest.approx(1.0)


def test_a_cell_without_failures_compares_nothing_and_does_not_crash(tmp_path: Path):
    write(tmp_path / "gate_crossings.csv",
          [crossing(world=i, speed=3.0) for i in range(3)], list(CROSS_FIELDS))
    table = {r["quantity"]: r for r in compare_slot(str(tmp_path))}
    assert table["speed"]["n_fail"] == 0
    assert np.isnan(table["speed"]["fail_mean"])
    assert np.isnan(table["speed"]["cohen_d"])
    assert "nan" in compare_markdown(list(table.values())).lower()


def test_every_compared_quantity_is_a_recorded_column():
    assert set(COMPARE_COLS) <= set(CROSS_FIELDS)


# endregion
# region the tables


def scenario(k: float, laps: int, n: int = 50) -> dict:
    return {"scenario": f"d0_k{k:g}", "delay": 0, "k_end": k, "laps": laps, "n": n,
            "lap_rate": laps / n}


def test_the_near_table_is_one_row_a_policy_in_k_order(tmp_path: Path):
    write(tmp_path / "grid_G12_near1" / "scenarios.csv",
          [scenario(k, laps) for k, laps in zip(K_NEAR, (21, 44, 49, 50))])
    write(tmp_path / "grid_G11_near1" / "scenarios.csv",
          [scenario(k, laps) for k, laps in zip(K_NEAR, (50, 50, 50, 50))])
    md = near_markdown(str(tmp_path))
    lines = md.splitlines()
    assert lines[0].count("|") == len(K_NEAR) + 2
    g12 = next(ln for ln in lines if ln.startswith("| G12"))
    assert "21/50" in g12 and "44/50" in g12
    assert g12.index("21/50") < g12.index("44/50"), "k=1 is the first column"


def test_a_policy_without_a_grid_is_left_out_rather_than_invented(tmp_path: Path):
    write(tmp_path / "grid_G12_near1" / "scenarios.csv", [scenario(1.0, 21)])
    md = near_markdown(str(tmp_path))
    assert "G12" in md and "G11" not in md
    assert md.count("-") >= 3, "the k values with no cell are dashes, not zeros"


# endregion
# region wiring


def test_stage_a_runs_one_near_grid_a_policy(tmp_path: Path, monkeypatch):
    seen = []

    def fake(ckpt, out_dir, label, **kw):
        seen.append({"label": label, "out_dir": out_dir,
                     "delays": kw["delays"], "k_ends": kw["k_ends"]})
        return Path(out_dir)

    monkeypatch.setattr(phase2d, "policy_grid", fake)
    phase2d.near_one(str(tmp_path))
    assert [s["label"] for s in seen] == [f"{p}_near1" for p in NEAR_POLICIES]
    assert all(tuple(s["delays"]) == (0,) for s in seen), "the sweep is at d=0 only"
    assert all(tuple(s["k_ends"]) == K_NEAR for s in seen)


def test_main_records_what_it_was_asked_for(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(phase2d, "near_one", lambda *a, **k: [])
    monkeypatch.setattr(phase2d, "gate_states", lambda *a, **k: Path(tmp_path))
    monkeypatch.setattr(phase2d, "report", lambda *a, **k: Path(tmp_path))
    out = phase2d.main(out_dir=str(tmp_path), stages="abc", num_envs=7)
    params = json.loads((out / "params.json").read_text())
    assert params["num_envs"] == 7
    assert params["k_near"] == list(K_NEAR)
    assert params["gate_slot"] == GATE_SLOT
    assert set(json.loads((out / "stages.json").read_text())) == {"a", "b", "c"}


def test_a_single_stage_runs_only_that_stage(tmp_path: Path, monkeypatch):
    calls = []
    monkeypatch.setattr(phase2d, "near_one", lambda *a, **k: calls.append("a"))
    monkeypatch.setattr(phase2d, "gate_states", lambda *a, **k: calls.append("b"))
    monkeypatch.setattr(phase2d, "report", lambda *a, **k: calls.append("c"))
    phase2d.main(out_dir=str(tmp_path), stages="b")
    assert calls == ["b"]


# endregion
