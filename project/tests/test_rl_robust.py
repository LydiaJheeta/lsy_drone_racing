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
    THRUST_HI,
    THRUST_SAT,
    max_true_run,
    mpc_grid_scenarios,
    scenarios,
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


def test_thrust_metrics_report_the_percentiles_of_the_demand():
    """p50/p90/p99 of 0.00..0.99 are numpy's linear-interpolation percentiles."""
    m = thrust_metrics([i / 100 for i in range(100)])
    assert m["thrust_p50"] == pytest.approx(0.495)
    assert m["thrust_p90"] == pytest.approx(0.891)
    assert m["thrust_p99"] == pytest.approx(0.9801)


def test_thrust_metrics_count_saturation_at_or_above_the_ceiling():
    """`thrust_sat_pct` is >= 0.79, so 0.79 itself counts and 0.789 does not."""
    assert THRUST_SAT == 0.79
    m = thrust_metrics([0.789, 0.79, 0.80, 0.50])
    assert m["thrust_sat_pct"] == pytest.approx(50.0)


def test_the_longest_saturated_stretch_is_in_milliseconds():
    """Three consecutive saturated steps at 50 Hz are 60 ms; the gap must break the run."""
    m = thrust_metrics([0.8, 0.8, 0.3, 0.8, 0.8, 0.8, 0.3], freq=50.0)
    assert m["thrust_sat_run_max_ms"] == pytest.approx(60.0)
    assert thrust_metrics([0.3] * 10)["thrust_sat_run_max_ms"] == 0.0
    # the whole episode saturated: 4 steps at 50 Hz = 80 ms
    assert thrust_metrics([0.8] * 4)["thrust_sat_run_max_ms"] == pytest.approx(80.0)


def test_max_true_run_handles_the_edges():
    assert max_true_run([]) == 0
    assert max_true_run([False, False]) == 0
    assert max_true_run([True]) == 1
    assert max_true_run([True, True, False, True]) == 2
    assert max_true_run([False, True, True, True]) == 3, "a run that ends at the last element"


def test_thrust_metrics_of_an_empty_episode_are_not_a_number():
    m = thrust_metrics([])
    assert m["n_cmd_steps"] == 0
    for col in ("thrust_cmd_max", "thrust_above_hi_pct", "thrust_p90", "thrust_sat_pct",
                "thrust_sat_run_max_ms"):
        assert math.isnan(m[col]), col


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
    assert s["thrust_hi_N"] == THRUST_HI and s["thrust_sat_N"] == THRUST_SAT


def test_the_longest_saturated_stretch_of_a_cell_is_the_worst_episode():
    """The dwell at the ceiling is a per-episode quantity: the cell takes the maximum."""
    rows = [
        {**_ep(True, 6.0), **thrust_metrics([0.8, 0.8, 0.3] * 100)},  # runs of 2 steps
        {**_ep(True, 6.0), **thrust_metrics([0.8] * 5 + [0.3] * 295)},  # one run of 5
    ]
    s = summarize(rows, scenario="x")
    assert s["thrust_sat_run_max_ms"] == pytest.approx(100.0)  # 5 steps at 50 Hz


def test_the_cell_percentiles_are_pooled_over_the_steps_not_averaged():
    """A 300-step episode at 0.7 and a 2-step one at 0.1 have a pooled p50 of 0.7."""
    traces = [[0.7] * 300, [0.1, 0.1]]
    rows = [
        {**_ep(True, 6.0), **thrust_metrics(traces[0])},
        {**_ep(False, 0.04, 0, "gate"), **thrust_metrics(traces[1])},
    ]
    s = summarize(rows, traces, scenario="x")
    assert s["thrust_p50"] == pytest.approx(0.7)
    assert s["thrust_p99"] == pytest.approx(0.7)
    # the average of the two per-episode p50s would be 0.4, which is nobody's percentile
    assert s["thrust_p50"] != pytest.approx(0.4)


def test_without_the_traces_the_percentile_columns_are_not_a_number():
    """`resummarize` rebuilds from a CSV, which has no raw steps: NaN, not an approximation."""
    rows = [{**_ep(True, 6.0), **thrust_metrics([0.7] * 300)}]
    s = summarize(rows, scenario="x")
    assert math.isnan(s["thrust_p50"]) and math.isnan(s["thrust_p90"])
    assert s["thrust_cmd_mean"] == pytest.approx(0.7), "the weighted columns still work"


def test_a_scenario_without_thrust_columns_still_summarizes():
    """The phase-2a `episodes.csv` has no thrust columns; `resummarize` must not fail on it."""
    s = summarize([_ep(True), _ep(False, 1.0, 2, "gate")], scenario="x", delay=0, k_end=1.0,
                  T_end=5.3, t_end_mode="lap")
    assert math.isnan(s["thrust_cmd_max"]) and math.isnan(s["thrust_cmd_mean"])
    assert math.isnan(s["thrust_sat_pct"]) and math.isnan(s["thrust_sat_run_max_ms"])
    assert s["laps"] == 1 and set(FIELDS) <= set(s), "every CSV column must be produced"


def test_a_scenario_with_only_some_thrust_columns_does_not_mix_definitions():
    """An episode row from an older CSV lacks the new columns: that column must be NaN, not 0."""
    old = {**_ep(True, 6.0), "n_cmd_steps": 300, "thrust_cmd_max": 0.79,
           "thrust_cmd_mean": 0.49, "thrust_above_hi_pct": 34.6}
    s = summarize([old], scenario="x")
    assert s["thrust_cmd_mean"] == pytest.approx(0.49)
    assert math.isnan(s["thrust_sat_pct"]) and math.isnan(s["thrust_sat_run_max_ms"])
