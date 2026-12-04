"""Tests for rl.robust: Wilson intervals, the scenario sets and the per-scenario aggregate."""

from __future__ import annotations

import math

import pytest

from rl.robust import (
    FIELDS,
    MPC_DELAYS,
    MPC_K_ENDS,
    T_END_LAP,
    T_END_MPC,
    mpc_grid_scenarios,
    scenarios,
    THRUST_HI,
    summarize,
    thrust_metrics,
    wilson,
)


def _ep(success: bool, t: float = 5.2, gates: int = 5, cause: str = "success") -> dict:
    return {
        "world": 0, "steps": int(t * 50), "time_s": t, "n_gates": gates,
        "success": success, "timeout": False, "cause": cause,
    }


def test_wilson_matches_the_textbook_values():
    """Known values: the interval is asymmetric and never leaves [0, 1]."""
    lo, hi = wilson(20, 20)
    assert lo == pytest.approx(0.8389, abs=5e-4) and hi == 1.0
    lo, hi = wilson(0, 20)
    assert lo == 0.0 and hi == pytest.approx(0.1611, abs=5e-4)
    lo, hi = wilson(25, 50)
    assert lo == pytest.approx(0.3664, abs=5e-4) and hi == pytest.approx(0.6336, abs=5e-4)


def test_wilson_is_symmetric_under_complement():
    """The interval of k/n and the mirrored interval of (n-k)/n must agree."""
    lo, hi = wilson(7, 50)
    lo2, hi2 = wilson(43, 50)
    assert lo == pytest.approx(1.0 - hi2) and hi == pytest.approx(1.0 - lo2)


def test_wilson_of_an_empty_sample_is_not_a_number():
    lo, hi = wilson(0, 0)
    assert math.isnan(lo) and math.isnan(hi)


def test_wilson_interval_contains_the_point_estimate():
    for k in (0, 1, 13, 42, 50):
        lo, hi = wilson(k, 50)
        assert lo <= k / 50 <= hi


def test_summarize_reports_lap_time_only_over_the_laps():
    """A failed episode must not drag the lap-time mean down."""
    rows = [_ep(True, 5.0), _ep(True, 5.4), _ep(False, 1.2, gates=2, cause="gate")]
    s = summarize(rows, scenario="x", delay=0, k_end=1.0, T_end=5.3, t_end_mode="lap")
    assert s["n"] == 3 and s["laps"] == 2
    assert s["lap_rate"] == pytest.approx(2 / 3)
    assert s["lap_time_mean_s"] == pytest.approx(5.2)
    assert s["lap_time_min_s"] == 5.0 and s["lap_time_max_s"] == 5.4
    assert s["gates_mean"] == pytest.approx(4.0)
    assert s["causes"] == "gate=1"
    assert s["scenario"] == "x" and s["t_end_mode"] == "lap"


def test_summarize_without_a_lap_has_no_lap_time():
    s = summarize([_ep(False, 1.0, 2, "gate")] * 4, scenario="x")
    assert s["laps"] == 0 and s["lap_rate"] == 0.0
    assert math.isnan(s["lap_time_mean_s"]) and math.isnan(s["lap_time_std_s"])
    assert s["causes"] == "gate=4"


def test_summarize_counts_only_the_causes_of_failures():
    """A lap's cause is "success" and must not appear in the cause histogram."""
    s = summarize([_ep(True), _ep(False, 1.0, 2, "obstacle")], scenario="x")
    assert s["causes"] == "obstacle=1"


def test_the_sweep_separates_the_two_t_end_readings():
    """The same k must appear once per `T_end`, and the delay rows must not depend on `T_end`."""
    sc = scenarios()
    delay_rows = [s for s in sc if s["t_end_mode"] == "n/a"]
    assert [s["delay"] for s in delay_rows] == [0, 1, 2]
    assert all(s["k_end"] == 1.0 for s in delay_rows)
    for mode, T in (("mpc", T_END_MPC), ("lap", T_END_LAP)):
        rows = [s for s in sc if s["t_end_mode"] == mode]
        assert rows and all(s["T_end"] == T and s["delay"] == 0 for s in rows)
    assert len(sc) == 3 + 2 * 7


def test_the_mpc_grid_covers_every_cell_of_expB():
    """The grid must be exactly the delay x k_end product the MPC was measured on."""
    g = mpc_grid_scenarios()
    assert len(g) == len(MPC_DELAYS) * len(MPC_K_ENDS) == 12
    assert {(s["delay"], s["k_end"]) for s in g} == {
        (d, k) for d in MPC_DELAYS for k in MPC_K_ENDS
    }
    assert all(s["T_end"] == T_END_LAP for s in g)
    # k=1.0 means no degradation at all, so `T_end` is not applicable to those cells.
    assert all(s["t_end_mode"] == ("n/a" if s["k_end"] == 1.0 else "lap") for s in g)


def test_the_mpc_grid_can_also_be_read_at_the_mpc_t_end():
    g = mpc_grid_scenarios("mpc")
    assert all(s["T_end"] == T_END_MPC for s in g)


# region phase 2b: thrust demand


def test_thrust_metrics_count_the_steps_above_the_threshold():
    m = thrust_metrics([0.30, 0.65, 0.64, 0.80, 0.50])
    assert m["n_cmd_steps"] == 5
    assert m["thrust_cmd_max"] == pytest.approx(0.80)
    assert m["thrust_cmd_mean"] == pytest.approx(0.578)
    # strictly above 0.64: 0.65 and 0.80, not the 0.64 itself
    assert m["thrust_above_hi_pct"] == pytest.approx(40.0)
    assert THRUST_HI == 0.64


def test_thrust_metrics_of_an_empty_episode_are_not_a_number():
    m = thrust_metrics([])
    assert m["n_cmd_steps"] == 0
    assert math.isnan(m["thrust_cmd_max"]) and math.isnan(m["thrust_above_hi_pct"])


def test_the_scenario_thrust_summary_is_weighted_by_commanded_steps():
    """A 2-step crash must not weigh as much as a 300-step lap."""
    rows = [
        {**_ep(True, 6.0), **thrust_metrics([0.7] * 300)},
        {**_ep(False, 0.04, 0, "gate"), **thrust_metrics([0.1, 0.1])},
    ]
    s = summarize(rows, scenario="x")
    assert s["thrust_cmd_max"] == pytest.approx(0.7)
    assert s["thrust_cmd_mean"] == pytest.approx((0.7 * 300 + 0.1 * 2) / 302)
    assert s["thrust_above_hi_pct"] == pytest.approx(100.0 * 300 / 302)
    assert s["thrust_hi_N"] == THRUST_HI


def test_a_scenario_without_thrust_columns_still_summarizes():
    """The phase-2a `episodes.csv` has no thrust columns; `resummarize` must not fail on it."""
    s = summarize([_ep(True), _ep(False, 1.0, 2, "gate")], scenario="x", delay=0, k_end=1.0,
                  T_end=5.3, t_end_mode="lap")
    assert math.isnan(s["thrust_cmd_max"]) and math.isnan(s["thrust_cmd_mean"])
    assert s["laps"] == 1 and set(FIELDS) <= set(s), "every CSV column must be produced"
