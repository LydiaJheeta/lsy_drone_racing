"""Phase 2c: G12's configuration, the wider grid, the front and the hover floor."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

import rl.phase2c as phase2c
from rl.phase1c import GRID as PHASE1C_GRID
from rl.phase2b import cells, policy_grid
from rl.phase2c import (
    CRITICAL_RATE,
    DR_K_END_WIDE,
    FRONT_K_ENDS,
    FRONT_MPC_CELLS,
    FRONT_POLICIES,
    FRONT_RPY,
    FRONT_T_TRAJ,
    G11_CKPT,
    G12_STEPS,
    HOVER_N,
    K_EXTRA,
    K_HOVER,
    THRUST_CEILING_N,
    XK_CELLS,
    XK_K_ENDS,
    critical_k,
    front_table,
    k_at_finish,
    mpc_label,
    runs,
)

ROOT = Path(__file__).resolve().parents[1]


# region G12


def test_g12_changes_only_the_k_end_support_and_the_warm_start():
    """G12 must be G11's run with a wider `k_end` range - one change, or the test is confounded."""
    cfg = runs()["G12"]
    assert set(runs()) == {"G12"}
    for key, value in PHASE1C_GRID["G9"].items():
        assert cfg[key] == value, f"G12 changed {key} away from G9"
    assert cfg["dr"] is True
    assert cfg["dr_k_end_range"] == DR_K_END_WIDE == (0.45, 1.0)
    assert cfg["total_timesteps"] == G12_STEPS == 10_000_000, "same budget as G11"
    assert cfg["init_from"] == G11_CKPT and "G11" in G11_CKPT
    assert "dr_delay_range" not in cfg and "dr_T_end_range" not in cfg, (
        "the delay and T_end randomization must stay at phase 2b's defaults"
    )


def test_the_g11_warm_start_checkpoint_exists():
    assert (ROOT / G11_CKPT).exists(), G11_CKPT


def test_the_wider_support_reaches_below_the_hover_floor():
    """The point of (0.45, 1.0) is to train below the floor that 0.55 is still above."""
    assert DR_K_END_WIDE[0] < K_HOVER < 0.55


# region the hover floor


def test_the_hover_floor_is_the_given_number():
    assert HOVER_N == 0.4258 and THRUST_CEILING_N == 0.8
    assert K_HOVER == pytest.approx(0.53225)
    assert THRUST_CEILING_N * 0.55 > HOVER_N, "k_end=0.55 still holds a hover"
    assert THRUST_CEILING_N * 0.5 < HOVER_N, "k_end=0.5 does not"
    for k in K_EXTRA:
        assert k < K_HOVER, f"k_end={k} is meant to be below the floor"


# region the axes


def test_the_extra_k_grid_is_two_columns_at_three_delays_plus_the_nominal_cell():
    assert K_EXTRA == (0.5, 0.45)
    assert XK_K_ENDS == (1.0, 0.5, 0.45), "1.0 is in it because it measures T_end"
    assert len(XK_CELLS) == 6
    assert set(XK_CELLS) == {f"d{d}_k{k:g}" for d in (0, 1, 2) for k in K_EXTRA}
    assert "d0_k1" not in XK_CELLS, "the nominal cell is not a result of this grid"
    plan = cells(k_ends=XK_K_ENDS)
    assert plan[0]["cell"] == "d0_k1", "the nominal cell must come first"
    assert {c["cell"] for c in plan} == {"d0_k1", "d1_k1", "d2_k1", *XK_CELLS}


def test_the_front_mpc_plan_is_one_k_curve_plus_the_two_delay_points():
    assert FRONT_K_ENDS == (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)
    assert len(FRONT_MPC_CELLS) == 8
    assert FRONT_MPC_CELLS[0] == "d0_k1", "the nominal cell must come first"
    assert set(FRONT_MPC_CELLS) == {f"d0_k{k:g}" for k in FRONT_K_ENDS} | {"d1_k1", "d2_k1"}
    plan = [c["cell"] for c in cells(k_ends=FRONT_K_ENDS)]
    assert set(FRONT_MPC_CELLS) <= set(plan), "every planned cell must exist in the grid"


def test_the_front_covers_four_speeds_two_tunings_and_three_policies():
    assert FRONT_T_TRAJ == (18.75, 16.0, 14.0, 12.0)
    assert FRONT_RPY == (1.0, 30.0)
    assert FRONT_POLICIES == ("G9", "G11", "G12")
    assert mpc_label(16.0, 1.0) == "mpcT16_default"
    assert mpc_label(18.75, 30.0) == "mpcT18.75_rpy30"
    assert len({mpc_label(T, r) for T in FRONT_T_TRAJ for r in FRONT_RPY}) == 8


def test_a_policy_grid_without_the_nominal_cell_is_refused(tmp_path: Path):
    """The T_end rule needs (d=0, k_end=1); a grid without it must fail loudly, not silently."""
    with pytest.raises(ValueError, match="k_end=1.0"):
        policy_grid("unused.pt", str(tmp_path), "X", k_ends=(0.5, 0.45))


# region critical k


def test_the_critical_k_is_the_smallest_one_still_at_the_rate():
    c = critical_k([(1.0, 1.0), (0.9, 1.0), (0.8, 0.96), (0.7, 0.2), (0.6, 0.0), (0.5, 0.0)])
    assert c["critical_k"] == 0.8 and c["critical_k_monotone"] == 0.8
    assert c["curve_monotone"] is True
    assert CRITICAL_RATE == 0.9


def test_a_dip_and_a_recovery_separate_the_two_readings():
    """0.6 is back above the rate after 0.7 fell below it: the literal reading takes 0.6."""
    c = critical_k([(1.0, 1.0), (0.9, 1.0), (0.8, 0.96), (0.7, 0.2), (0.6, 0.92), (0.5, 0.0)])
    assert c["critical_k"] == 0.6, "the brief's definition, taken literally"
    assert c["critical_k_monotone"] == 0.8, "the edge of the unbroken run from k=1"
    assert c["curve_monotone"] is False


def test_a_curve_that_never_reaches_the_rate_has_no_critical_k():
    c = critical_k([(1.0, 0.5), (0.9, 0.1)])
    assert c["critical_k"] != c["critical_k"], "NaN, not a number on the floor"
    assert c["curve_monotone"] is False
    assert critical_k([])["critical_k"] != critical_k([])["critical_k"]


def test_the_rate_boundary_is_inclusive():
    assert critical_k([(1.0, 1.0), (0.9, 0.9)])["critical_k"] == 0.9
    assert critical_k([(1.0, 1.0), (0.9, 0.89)])["critical_k"] == 1.0


# region k at the finish line


def _episode(**kw) -> dict[str, object]:
    row = {"scenario": "d0_k0.5", "delay": 0, "k_end": 0.5, "T_end": 10.0, "world": 0,
           "steps": 500, "time_s": 10.0, "n_gates": 4, "success": True, "cause": "-"}
    row.update(kw)
    return row


def _write_grid(out: Path, label: str, rows: list[dict[str, object]]) -> None:
    d = out / f"grid_{label}"
    d.mkdir(parents=True, exist_ok=True)
    with (d / "episodes.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_k_at_finish_is_k_end_for_a_lap_at_or_past_the_ramp(tmp_path: Path):
    _write_grid(tmp_path, "G12_xk", [
        _episode(world=0, time_s=10.0),   # exactly the nominal lap
        _episode(world=1, time_s=12.5),   # slower: the ramp is already flat
    ])
    rows = list(csv.DictReader(k_at_finish(str(tmp_path)).open()))
    assert [float(r["k_at_finish"]) for r in rows] == [0.5, 0.5]
    assert [float(r["ramp_fraction"]) for r in rows] == [1.0, 1.0]
    assert {r["holds_hover"] for r in rows} == {"False"}, "0.8 * 0.5 = 0.40 N < 0.4258 N"
    assert [float(r["thrust_ceiling_N"]) for r in rows] == [0.4, 0.4]


def test_a_lap_faster_than_the_nominal_one_finishes_above_k_end(tmp_path: Path):
    _write_grid(tmp_path, "G12_xk", [_episode(time_s=5.0, k_end=0.45, T_end=10.0)])
    r = list(csv.DictReader(k_at_finish(str(tmp_path)).open()))[0]
    assert float(r["ramp_fraction"]) == 0.5
    assert float(r["k_at_finish"]) == pytest.approx(0.725)  # 1 + (0.45 - 1) * 0.5
    assert r["holds_hover"] == "True", "0.8 * 0.725 = 0.58 N"


def test_only_successful_episodes_below_the_threshold_are_reported(tmp_path: Path):
    _write_grid(tmp_path, "X", [
        _episode(world=0, success=False),                       # crashed
        _episode(world=1, k_end=0.55, scenario="d0_k0.55"),     # at the threshold, not below
        _episode(world=2, k_end=0.7, scenario="d0_k0.7"),       # above it
        _episode(world=3, k_end=0.45, scenario="d0_k0.45"),     # the only row that counts
    ])
    rows = list(csv.DictReader(k_at_finish(str(tmp_path)).open()))
    assert len(rows) == 1 and float(rows[0]["k_end"]) == 0.45
    assert rows[0]["controller"] == "X" and rows[0]["trial"] == "3"


def test_nothing_below_the_floor_is_said_plainly(tmp_path: Path, capsys):
    _write_grid(tmp_path, "X", [_episode(k_end=0.7, scenario="d0_k0.7")])
    k_at_finish(str(tmp_path))
    assert "No successful episode" in capsys.readouterr().out


# region the front table


def _scen(cell: str, delay: int, k_end: float, rate: float, lap: float = 6.0) -> dict[str, object]:
    n = 50
    return {"scenario": cell, "delay": delay, "k_end": k_end, "T_end": 6.0,
            "t_end_mode": "n/a" if k_end == 1.0 else "lap", "n": n, "laps": int(rate * n),
            "lap_rate": rate, "ci_low": max(0.0, rate - 0.1), "ci_high": min(1.0, rate + 0.1),
            "lap_time_mean_s": lap, "lap_time_std_s": 0.05, "gates_mean": 4.0, "causes": "-",
            "n_distinct": n}


def _write_scenarios(out: Path, label: str, rows: list[dict[str, object]], name: str) -> None:
    d = out / f"grid_{label}"
    d.mkdir(parents=True, exist_ok=True)
    with (d / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_the_front_reads_the_curve_and_the_delay_points_from_their_own_grids(tmp_path: Path):
    """A policy point: the k curve from its own grid, d=1 and d=2 from the 12-cell grid."""
    _write_scenarios(tmp_path, "G12_kcurve", [
        _scen("d0_k1", 0, 1.0, 1.0, lap=5.5), _scen("d0_k0.9", 0, 0.9, 1.0),
        _scen("d0_k0.8", 0, 0.8, 1.0), _scen("d0_k0.7", 0, 0.7, 0.94),
        _scen("d0_k0.6", 0, 0.6, 0.5), _scen("d0_k0.5", 0, 0.5, 0.0),
    ], "scenarios.csv")
    _write_scenarios(tmp_path, "G12", [
        _scen("d0_k1", 0, 1.0, 1.0, lap=5.5), _scen("d1_k1", 1, 1.0, 0.98),
        _scen("d2_k1", 2, 1.0, 0.9),
    ], "scenarios.csv")
    rows = list(csv.DictReader(front_table(str(tmp_path)).open()))
    g12 = next(r for r in rows if r["point"] == "G12")
    assert g12["family"] == "policy"
    assert float(g12["nominal_lap_s"]) == 5.5
    assert float(g12["critical_k"]) == 0.7, "the smallest k on the curve still at 0.94"
    assert float(g12["rate_d1"]) == 0.98 and float(g12["rate_d2"]) == 0.9
    assert g12["curve_source"] == "grid_G12_kcurve/scenarios.csv"
    assert g12["delay_source"] == "grid_G12/scenarios.csv"
    assert "1=1.00" in g12["k_curve"] and "0.5=0.00" in g12["k_curve"]


def test_an_mpc_point_takes_its_curve_and_its_delays_from_one_file(tmp_path: Path):
    _write_scenarios(tmp_path, "mpcT16_rpy30", [
        _scen("d0_k1", 0, 1.0, 1.0, lap=14.6), _scen("d0_k0.9", 0, 0.9, 0.95),
        _scen("d0_k0.8", 0, 0.8, 0.3), _scen("d1_k1", 1, 1.0, 0.92),
        _scen("d2_k1", 2, 1.0, 0.0),
    ], "conditions.csv")
    rows = list(csv.DictReader(front_table(str(tmp_path)).open()))
    mpc = next(r for r in rows if r["point"] == "mpcT16_rpy30")
    assert mpc["family"] == "mpc" and mpc["T_traj"] == "16" and mpc["rpy_weight_scale"] == "30"
    assert float(mpc["nominal_lap_s"]) == 14.6 and float(mpc["critical_k"]) == 0.9
    assert float(mpc["rate_d2"]) == 0.0


def test_a_missing_grid_is_skipped_not_invented(tmp_path: Path):
    """Nothing measured must give an empty table with a header, never an invented row."""
    path = front_table(str(tmp_path))
    assert list(csv.DictReader(path.open())) == []
    assert path.read_text().strip().startswith("point,family,T_traj")


# region wiring


def test_stage_c_runs_the_two_policies_and_both_mpc_variants(tmp_path: Path, monkeypatch):
    (tmp_path / "G12").mkdir()
    (tmp_path / "G12" / "ckpt_final.pt").touch()
    pol: list[tuple] = []
    mpc: list[dict] = []
    monkeypatch.setattr(phase2c, "policy_grid",
                        lambda ckpt, out, label, **kw: pol.append((label, kw)) or Path(out))
    monkeypatch.setattr(phase2c, "mpc_grid",
                        lambda out, **kw: mpc.append(kw) or Path(out))
    phase2c.extra_k(str(tmp_path), workers=3)
    assert [label for label, _ in pol] == ["G11_xk", "G12_xk"]
    assert all(kw["k_ends"] == XK_K_ENDS for _, kw in pol)
    assert [m["label"] for m in mpc] == ["mpc_default_xk", "mpc_rpy30_xk"]
    assert all(m["only"] == ("d0_k1", *XK_CELLS) for m in mpc)
    assert all(m["t_end"] == "lap" and m["workers"] == 3 for m in mpc)
    assert [m["rpy_weight_scale"] for m in mpc] == [1.0, 30.0]


def test_stage_d_is_eight_mpc_points_and_three_policy_curves(tmp_path: Path, monkeypatch):
    (tmp_path / "G12").mkdir()
    (tmp_path / "G12" / "ckpt_final.pt").touch()
    pol: list[tuple] = []
    mpc: list[dict] = []
    monkeypatch.setattr(phase2c, "policy_grid",
                        lambda ckpt, out, label, **kw: pol.append((label, kw)) or Path(out))
    monkeypatch.setattr(phase2c, "mpc_grid", lambda out, **kw: mpc.append(kw) or Path(out))
    phase2c.front(str(tmp_path), workers=2)
    assert [label for label, _ in pol] == ["G9_kcurve", "G11_kcurve", "G12_kcurve"]
    assert all(kw["delays"] == (0,) and kw["k_ends"] == FRONT_K_ENDS for _, kw in pol)
    assert len(mpc) == 8
    assert [m["label"] for m in mpc] == [mpc_label(T, r) for T in FRONT_T_TRAJ for r in FRONT_RPY]
    assert [m["T_traj"] for m in mpc] == [T for T in FRONT_T_TRAJ for _ in FRONT_RPY]
    assert all(m["only"] == FRONT_MPC_CELLS and m["k_ends"] == FRONT_K_ENDS for m in mpc)
    assert all(m["t_end"] == "lap" and m["workers"] == 2 for m in mpc)


def test_the_policies_run_before_the_mpc_so_a_failure_there_is_cheap(tmp_path: Path, monkeypatch):
    """Stage d's policy half costs a minute and the MPC half an hour: the cheap one goes first."""
    (tmp_path / "G12").mkdir()
    (tmp_path / "G12" / "ckpt_final.pt").touch()
    order: list[str] = []
    monkeypatch.setattr(phase2c, "policy_grid",
                        lambda ckpt, out, label, **kw: order.append("policy") or Path(out))
    monkeypatch.setattr(phase2c, "mpc_grid", lambda out, **kw: order.append("mpc") or Path(out))
    phase2c.front(str(tmp_path))
    assert order[:3] == ["policy"] * 3 and set(order[3:]) == {"mpc"}


def test_main_records_what_it_was_asked_for(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(phase2c, "train_g12", lambda *a, **k: Path(tmp_path))
    phase2c.main(out_dir=str(tmp_path), stages="a", workers=5)
    params = json.loads((tmp_path / "params.json").read_text())
    assert params["stages"] == ["a"] and params["workers"] == 5
    assert params["k_hover"] == pytest.approx(K_HOVER)
    assert params["front_t_traj"] == [18.75, 16.0, 14.0, 12.0]
    assert params["runs"]["G12"]["dr_k_end_range"] == [0.45, 1.0]
    assert json.loads((tmp_path / "stages.json").read_text())["a"].startswith("ok")


def test_the_plot_is_written_as_both_png_and_pdf(tmp_path: Path):
    """Stage e must leave a figure on disk; a point with no critical k must not crash it."""
    _write_scenarios(tmp_path, "G12_kcurve", [
        _scen("d0_k1", 0, 1.0, 1.0, lap=5.5), _scen("d0_k0.5", 0, 0.5, 1.0),
    ], "scenarios.csv")
    _write_scenarios(tmp_path, "G12", [_scen("d1_k1", 1, 1.0, 0.98)], "scenarios.csv")
    _write_scenarios(tmp_path, "mpcT12_default", [
        _scen("d0_k1", 0, 1.0, 0.65, lap=10.98), _scen("d0_k0.5", 0, 0.5, 0.0),
        _scen("d1_k1", 1, 1.0, 0.0),
    ], "conditions.csv")
    front_table(str(tmp_path))
    paths = phase2c.plot_front(str(tmp_path))
    assert [p.name for p in paths] == ["front.png", "front.pdf"]
    assert all(p.exists() and p.stat().st_size > 1000 for p in paths)
