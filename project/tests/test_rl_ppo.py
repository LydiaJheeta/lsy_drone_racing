"""Tests for rl.ppo: argument derivation, agent, episode bookkeeping, end-to-end loop."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from rl.env import ACT_DIM, OBS_DIM
from rl.env import CAUSE_FLOOR, CAUSE_GATE, CAUSE_NONE, CAUSE_OBSTACLE, CAUSE_OOB
from rl.ppo import (
    METRICS,
    Agent,
    Args,
    EpisodeTracker,
    _episode_metrics,
    _save,
    load_agent,
    machine_load,
    train,
)


def test_args_defaults_and_derived_sizes():
    """train_rl.py defaults, except num_envs=256 and num_steps=32 (decision 1 of the brief)."""
    args = Args.create(total_timesteps=2_000_000)
    assert (args.num_envs, args.num_steps) == (256, 32)
    assert args.batch_size == 8192 and args.minibatch_size == 1024
    assert args.num_iterations == 2_000_000 // 8192 == 244
    # unchanged train_rl values
    assert (args.learning_rate, args.gamma, args.gae_lambda) == (1.5e-3, 0.94, 0.97)
    assert (args.clip_coef, args.ent_coef, args.vf_coef) == (0.26, 0.007, 0.7)
    assert (args.num_minibatches, args.update_epochs, args.max_grad_norm) == (8, 10, 1.5)


def test_agent_shapes_and_deterministic_action_is_the_mean():
    agent = Agent(OBS_DIM, ACT_DIM)
    x = torch.zeros((5, OBS_DIM))
    action, logprob, entropy, value = agent.get_action_and_value(x)
    assert action.shape == (5, ACT_DIM) and logprob.shape == (5,) and value.shape == (5, 1)
    assert entropy.shape == (5,)
    det, *_ = agent.get_action_and_value(x, deterministic=True)
    assert torch.allclose(det, agent.actor_mean(x))
    assert agent.actor_logstd.shape == (1, ACT_DIM)
    assert torch.allclose(agent.actor_logstd.detach(), torch.tensor([[-1.0, -1.0, 1.0]]))
    # the tanh head keeps the mean inside the action box
    big = agent.actor_mean(torch.randn((64, OBS_DIM)) * 10)
    assert big.abs().max() <= 1.0


def test_checkpoint_roundtrip(tmp_path: Path):
    agent = Agent(OBS_DIM, ACT_DIM)
    with torch.no_grad():
        agent.actor_logstd.fill_(-0.3)
    _save(agent, Args.create(), tmp_path / "c.pt", global_step=123)
    loaded = load_agent(tmp_path / "c.pt")
    x = torch.randn((4, OBS_DIM))
    a1, *_ = agent.get_action_and_value(x, deterministic=True)
    a2, *_ = loaded.get_action_and_value(x, deterministic=True)
    assert torch.allclose(a1, a2)
    assert not loaded.training


def test_episode_tracker_skips_dummy_steps_and_classifies_outcomes():
    t = EpisodeTracker(num_envs=2, n_passes=5)
    f, T = np.zeros(2, dtype=bool), np.ones(2, dtype=bool)
    # two normal steps
    t.update(np.array([1.0, 2.0]), T, f, f, np.array([0, 0]))
    t.update(np.array([1.0, 2.0]), T, f, f, np.array([1, 0]))
    # world 0 finishes the lap, world 1 crashes
    t.update(
        np.array([10.0, -10.0]), T, np.array([True, True]), f, np.array([5, 2])
    )
    eps = t.drain()
    assert len(eps) == 2
    done0 = next(e for e in eps if e["gates"] == 5)
    done1 = next(e for e in eps if e["gates"] == 2)
    assert done0["success"] and not done0["terminated_fail"]
    assert done0["ret"] == pytest.approx(12.0) and done0["len"] == 3
    assert done1["terminated_fail"] and not done1["success"]
    assert done1["ret"] == pytest.approx(-6.0)
    assert t.drain() == []
    # the dummy step after a terminal step must not be counted at all
    t.update(np.array([0.0, 0.0]), f, f, f, np.array([0, 0]))
    assert t.len.tolist() == [0, 0] and t.ret.tolist() == [0.0, 0.0]
    # truncation without termination is a timeout
    t.update(np.array([1.0, 1.0]), T, f, T, np.array([3, 3]))
    eps = t.drain()
    assert all(e["timeout"] and not e["success"] for e in eps)


def test_machine_load_reports_no_absolute_paths():
    """`meta.json` is tracked, so the load record must not leak paths or user names."""
    load = machine_load()
    assert set(load) == {"loadavg", "n_cpus", "torch_threads", "n_python_procs", "other_jobs"}
    assert all("/" not in tag for tag in load["other_jobs"])
    assert len(load["loadavg"]) == 3


def test_two_update_training_run(tmp_path: Path):
    """End-to-end: 2 tiny updates must write a complete progress.csv and a loadable checkpoint."""
    out = train(
        out_dir=str(tmp_path / "run"),
        ckpt_every=0,
        num_envs=2,
        num_steps=4,
        total_timesteps=16,
        num_minibatches=2,
        update_epochs=2,
        seed=0,
    )
    rows = list(csv.DictReader((out / "progress.csv").open()))
    assert len(rows) == 2, f"expected 2 updates, got {len(rows)}"
    assert list(rows[0]) == METRICS
    assert int(rows[-1]["global_step"]) == 16
    assert float(rows[0]["sps_loop"]) > 0 and float(rows[0]["sps_env"]) > 0
    for key in ("value_loss", "policy_loss", "entropy", "approx_kl"):
        assert np.isfinite(float(rows[0][key])), key
    agent = load_agent(out / "ckpt_final.pt")
    assert agent.obs_dim == OBS_DIM
    assert (out / "meta.json").exists()


# region phase 1b flags and metrics


def test_init_logstd_flag_sets_every_dimension():
    """Default keeps the train_rl.py vector (thrust std e^1 = 2.72); the flag overrides it."""
    default = torch.exp(Agent(OBS_DIM, ACT_DIM).actor_logstd.detach()).numpy().ravel()
    assert np.allclose(default, [np.exp(-1), np.exp(-1), np.exp(1)], atol=1e-5)
    tight = torch.exp(Agent(OBS_DIM, ACT_DIM, init_logstd=-1.0).actor_logstd.detach()).numpy()
    assert np.allclose(tight.ravel(), np.exp(-1.0), atol=1e-5)
    assert Args.create().init_logstd is None and Args.create().gate_bonus == 0.0


def test_episode_tracker_records_the_termination_cause():
    t = EpisodeTracker(num_envs=3, n_passes=5)
    active = np.ones(3, dtype=bool)
    none = np.zeros(3, dtype=bool)
    t.update(np.zeros(3), active, none, none, np.zeros(3, dtype=int),
             np.full(3, CAUSE_NONE))
    t.update(
        np.array([-10.0, -10.0, 1.0]), active,
        np.array([True, True, False]), np.array([False, False, True]),
        np.array([1, 2, 3]), np.array([CAUSE_GATE, CAUSE_FLOOR, CAUSE_NONE]),
    )
    eps = t.drain()
    assert sorted(e["cause"] for e in eps) == sorted([CAUSE_GATE, CAUSE_FLOOR, CAUSE_NONE])
    timeout = next(e for e in eps if e["timeout"])
    assert timeout["cause"] == CAUSE_NONE and timeout["gates"] == 3


def test_episode_metrics_report_cause_fractions_and_max_gates():
    eps = [
        {"ret": 1.0, "len": 10, "gates": 0, "success": False, "terminated_fail": True,
         "timeout": False, "cause": CAUSE_GATE},
        {"ret": 1.0, "len": 10, "gates": 3, "success": False, "terminated_fail": True,
         "timeout": False, "cause": CAUSE_OBSTACLE},
        {"ret": 1.0, "len": 10, "gates": 1, "success": False, "terminated_fail": True,
         "timeout": False, "cause": CAUSE_OOB},
        {"ret": 1.0, "len": 10, "gates": 2, "success": False, "terminated_fail": False,
         "timeout": True, "cause": CAUSE_NONE},
    ]
    m = _episode_metrics(eps)
    assert m["gates_max"] == 3 and m["gates_mean"] == pytest.approx(1.5)
    assert m["frac_cause_gate"] == pytest.approx(0.25)
    assert m["frac_cause_obstacle"] == pytest.approx(0.25)
    assert m["frac_cause_oob"] == pytest.approx(0.25)
    assert m["frac_cause_floor"] == 0.0
    assert m["frac_timeout"] == pytest.approx(0.25)
    empty = _episode_metrics([])
    assert empty["n_episodes"] == 0 and np.isnan(empty["frac_cause_gate"])


def test_gate_bonus_and_logstd_flags_reach_the_run(tmp_path: Path):
    """A 1-update run with the phase-1b flags must record them in meta.json."""
    out = train(
        out_dir=str(tmp_path / "run"), ckpt_every=0, num_envs=2, num_steps=4, total_timesteps=8,
        num_minibatches=2, update_epochs=1, seed=0, init_logstd=-1.0, gate_bonus=1.0,
    )
    meta = json.loads((out / "meta.json").read_text())
    assert meta["args"]["init_logstd"] == -1.0 and meta["args"]["gate_bonus"] == 1.0
    rows = list(csv.DictReader((out / "progress.csv").open()))
    assert float(rows[0]["policy_std"]) == pytest.approx(np.exp(-1.0), abs=0.05)
    agent = load_agent(out / "ckpt_final.pt")
    assert agent.actor_logstd.shape == (1, ACT_DIM)


# region phase 1c: start-type split and the new flags


def test_episode_metrics_split_by_start_type():
    from rl.ppo import SPLIT_METRICS

    def ep(gates, start_segment, success=False, timeout=False, cause=CAUSE_NONE):
        return {"ret": 1.0, "len": 10, "gates": gates, "success": success,
                "terminated_fail": not (success or timeout), "timeout": timeout,
                "cause": cause, "start_segment": start_segment}

    eps = [
        ep(0, -1, cause=CAUSE_GATE),            # nominal, crashed on a gate
        ep(2, -1, timeout=True),                # nominal, timeout
        ep(3, 1, cause=CAUSE_OBSTACLE),         # segment, crashed on an obstacle
        ep(5, 2, success=True),                 # segment, completed the lap
    ]
    m = _episode_metrics(eps)
    assert all(k in m for k in SPLIT_METRICS)
    assert m["n_episodes_nom"] == 2 and m["n_episodes_seg"] == 2
    assert m["gates_mean"] == pytest.approx(2.5)
    assert m["gates_mean_nom"] == pytest.approx(1.0)
    assert m["gates_mean_seg"] == pytest.approx(4.0)
    assert m["frac_success_nom"] == 0.0 and m["frac_success_seg"] == pytest.approx(0.5)
    assert m["frac_timeout_nom"] == pytest.approx(0.5) and m["frac_timeout_seg"] == 0.0
    assert m["frac_cause_gate_nom"] == pytest.approx(0.5)
    assert m["frac_cause_obstacle_seg"] == pytest.approx(0.5)
    # an empty group is NaN, not 0, so an absent start type cannot read as a measured zero
    only_nominal = _episode_metrics([ep(1, -1)])
    assert only_nominal["n_episodes_seg"] == 0
    assert np.isnan(only_nominal["gates_mean_seg"])
    assert only_nominal["gates_mean_nom"] == pytest.approx(1.0)


def test_tracker_records_the_start_segment():
    t = EpisodeTracker(num_envs=2, n_passes=5)
    active = np.ones(2, dtype=bool)
    none = np.zeros(2, dtype=bool)
    t.update(np.zeros(2), active, none, none, np.zeros(2, dtype=int), None, np.array([-1, 2]))
    t.update(np.zeros(2), active, np.array([True, True]), none, np.array([0, 3]), None,
             np.array([-1, 2]))
    eps = t.drain()
    assert sorted(e["start_segment"] for e in eps) == [-1, 2]
    # without the argument every episode counts as a nominal start (phase 1a/1b runs)
    t.update(np.zeros(2), active, np.array([True, True]), none, np.array([0, 0]))
    assert all(e["start_segment"] == -1 for e in t.drain())


def test_phase_1c_flags_reach_the_run_and_the_split_columns(tmp_path: Path):
    out = train(
        out_dir=str(tmp_path / "run"), ckpt_every=0, num_envs=4, num_steps=4, total_timesteps=16,
        num_minibatches=2, update_epochs=1, seed=0, init_logstd=-1.0,
        init_mode="segments", p_nominal=0.25, crash_penalty=1.0,
    )
    meta = json.loads((out / "meta.json").read_text())
    assert meta["args"]["init_mode"] == "segments"
    assert meta["args"]["p_nominal"] == 0.25 and meta["args"]["crash_penalty"] == 1.0
    rows = list(csv.DictReader((out / "progress.csv").open()))
    assert list(rows[0]) == METRICS
    assert "gates_mean_seg" in rows[0] and "frac_cause_floor_nom" in rows[0]


def test_phase_1c_defaults_keep_the_phase_1b_behaviour():
    args = Args.create()
    assert args.init_mode == "nominal" and args.p_nominal == 1.0 and args.crash_penalty == 10.0


def test_gates_gained_subtracts_the_spawn_offset():
    """A spawn in segment 2 that passes one gate has gained 1 gate, not 3."""
    eps = [
        {"ret": 0.0, "len": 5, "gates": 3, "success": False, "terminated_fail": True,
         "timeout": False, "cause": CAUSE_GATE, "start_segment": 2},
        {"ret": 0.0, "len": 5, "gates": 0, "success": False, "terminated_fail": True,
         "timeout": False, "cause": CAUSE_GATE, "start_segment": -1},
    ]
    m = _episode_metrics(eps)
    assert m["gates_mean"] == pytest.approx(1.5)
    assert m["gates_gained_mean"] == pytest.approx(0.5)
    assert m["gates_gained_mean_seg"] == pytest.approx(1.0)
    assert m["gates_gained_max_seg"] == pytest.approx(1.0)
    assert m["gates_mean_seg"] == pytest.approx(3.0)
    # a nominal start gains exactly what it passes
    assert m["gates_gained_mean_nom"] == pytest.approx(0.0)
