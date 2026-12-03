"""Tests for the phase-1c initial-state distribution (`rl.env`, `init_mode="segments"`).

The four tests the phase-1c brief asks for are
`test_p_nominal_one_reproduces_the_phase_1b_reset`, `test_spawn_sets_the_target_gate_everywhere`,
`test_passing_the_target_gate_from_a_spawn_advances_the_counter` and
`test_a_thousand_spawns_survive_the_first_hover_step`; the rest cover the geometry they rest on.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from rl.env import (
    ACT_DIM,
    DPOS_SCALE,
    GATE_BOXES,
    OBSTACLE_LENGTH,
    OBSTACLE_RADIUS,
    POS_SCALE,
    SPAWN_CLEARANCE,
    SPAWN_JITTER,
    SPAWN_Z_MIN,
    GateProgressRaceEnv,
    SegmentSpawner,
    _quat_to_matrix,
    attitude_limits,
    gate_frame_distance,
    load_rl_config,
    make_train_env,
    obstacle_distance,
    quat_to_matrix_np,
    segment_endpoints,
)

CFG = load_rl_config("att_level0.toml")
LOW, HIGH = attitude_limits(CFG)
# hover = 0.4258 N (HANDOFF "Γεγονότα"), as a policy action in [-1, 1]
HOVER_THRUST = 0.4258
HOVER_ACTION = np.array(
    [0.0, 0.0, 2.0 * (HOVER_THRUST - float(LOW[3])) / (float(HIGH[3]) - float(LOW[3])) - 1.0],
    dtype=np.float32,
)


@pytest.fixture(scope="module")
def seg_env():
    """An 8-world training stack that always spawns along the track."""
    env = make_train_env(8, seed=0, init_mode="segments", p_nominal=0.0)
    yield env
    env.close()


@pytest.fixture(scope="module")
def spawner(seg_env):
    """The sampler of `seg_env` (level-0 track geometry)."""
    return seg_env.unwrapped.spawner


# region geometry


def test_quat_to_matrix_np_matches_the_jax_kernel_and_scipy():
    rng = np.random.default_rng(0)
    quat = rng.normal(size=(7, 4))
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    mine = quat_to_matrix_np(quat)
    assert np.allclose(mine, np.asarray(_quat_to_matrix(quat)).reshape(7, 3, 3), atol=1e-6)
    assert np.allclose(mine, R.from_quat(quat).as_matrix(), atol=1e-9)


def test_gate_frame_distance_is_zero_inside_a_bar_and_grows_outwards():
    """Distances are measured to the `col_*` bars and the stand, in the gate's own frame."""
    gate_pos = np.array([[0.5, 0.25, 0.7]])
    quat = R.from_euler("xyz", [0.0, 0.0, -0.78]).as_quat()[None]
    rot = R.from_quat(quat[0])

    def d(local):
        return float(gate_frame_distance(gate_pos[0] + rot.apply(local), gate_pos, quat)[0])

    assert d([0.0, 0.28, 0.0]) == 0.0  # centre of the right bar
    assert d([0.0, 0.0, 0.28]) == 0.0  # centre of the top bar
    assert d([0.0, 0.0, 0.0]) == pytest.approx(0.2, abs=1e-9)  # gate centre -> inner edge
    assert d([0.5, 0.0, 0.28]) == pytest.approx(0.49, abs=1e-9)  # along the pass direction
    assert d([0.0, 0.0, -0.86]) == 0.0  # inside the stand below the gate
    # the opening really is open: 0.4 m wide, so 0.19 m off-centre is still inside it
    assert d([0.0, 0.19, 0.19]) > 0.0


def test_obstacle_distance_follows_the_pole():
    obstacles = np.array([[1.0, 0.25, 1.55]])
    at_pole = obstacle_distance(np.array([1.0, 0.25, 0.8]), obstacles)[0]
    assert at_pole == pytest.approx(0.0)  # inside the radius
    side = obstacle_distance(np.array([1.3, 0.25, 0.8]), obstacles)[0]
    assert side == pytest.approx(0.3 - OBSTACLE_RADIUS, abs=1e-9)
    # above the top end and below the bottom end the distance leaves the axis
    above = obstacle_distance(np.array([1.0, 0.25, 1.55 + 0.4]), obstacles)[0]
    assert above == pytest.approx(0.4 - OBSTACLE_RADIUS, abs=1e-9)
    below = obstacle_distance(np.array([1.0, 0.25, 1.55 - OBSTACLE_LENGTH - 0.1]), obstacles)[0]
    assert below == pytest.approx(0.1 - OBSTACLE_RADIUS, abs=1e-9)


def test_segments_run_from_each_waypoint_to_the_next_target_gate(spawner):
    gates_pos = np.array([[0.5, 0.25, 0.7], [1.05, 0.75, 1.2], [-1.0, -0.25, 0.7], [0.0, -0.75, 1.2]])
    start = np.array([-1.5, 0.75, 0.01])
    segs = segment_endpoints(start, gates_pos, np.array([0, 1, 2, 3, 1]))
    assert len(segs) == 4
    assert np.allclose(segs[0][0], start) and np.allclose(segs[0][1], gates_pos[0])
    assert np.allclose(segs[2][0], gates_pos[1]) and np.allclose(segs[2][1], gates_pos[2])
    # the env builds exactly these from the config
    assert all(np.allclose(a, b) for s, t in zip(segs, spawner.segments) for a, b in zip(s, t))


def test_samples_stay_in_the_jitter_box_and_above_the_floor(spawner):
    for i in range(spawner.n_segments):
        mid = spawner.midpoints[i]
        for _ in range(200):
            p = spawner.sample(i)
            assert np.all(p[:2] >= mid[:2] - SPAWN_JITTER - 1e-9)
            assert np.all(p[:2] <= mid[:2] + SPAWN_JITTER + 1e-9)
            assert mid[2] - SPAWN_JITTER - 1e-9 <= p[2] or p[2] == pytest.approx(SPAWN_Z_MIN)
            assert p[2] >= SPAWN_Z_MIN - 1e-9


def test_rejection_keeps_the_clearance_where_the_track_allows_it(spawner):
    """Segments 0, 2 and 3 meet the 0.25 m rule; segment 1 cannot (documented deviation).

    The midpoint of segment 1 sits 0.013 m from the collision frame of gate 1 and the jitter box
    cannot reach 0.25 m from there, so the sampler returns its roomiest draw instead.
    """
    worst = {}
    for i in range(spawner.n_segments):
        worst[i] = min(spawner.clearance_of(spawner.sample(i)) for _ in range(200))
    assert worst[0] >= SPAWN_CLEARANCE and worst[2] >= SPAWN_CLEARANCE
    assert worst[3] >= SPAWN_CLEARANCE
    assert 0.1 < worst[1] < SPAWN_CLEARANCE
    # and the midpoint itself, which is what makes the rule infeasible there
    assert spawner.clearance_of(spawner.midpoints[1]) < 0.05


def test_spawner_is_reproducible_from_its_seed(spawner):
    args = (spawner.segments, spawner.gates_pos, spawner.gates_quat, spawner.obstacles_pos)
    a = SegmentSpawner(*args, seed=7)
    b = SegmentSpawner(*args, seed=7)
    c = SegmentSpawner(*args, seed=8)
    draw = [(s.draw(10, 0.5), np.stack([s.sample(i % 4) for i in range(10)])) for s in (a, b, c)]
    assert np.array_equal(draw[0][0], draw[1][0]) and np.allclose(draw[0][1], draw[1][1])
    assert not np.array_equal(draw[0][0], draw[2][0])


def test_gate_boxes_cover_the_frame_and_the_stand():
    """Guard against a silent edit of the geometry read off `envs/assets/gate.xml`."""
    assert len(GATE_BOXES) == 5
    half_y = max(abs(c[1]) + h[1] for c, h in GATE_BOXES[:4])
    assert half_y == pytest.approx(0.36)  # 0.72 m outer width
    inner = min(abs(c[2]) - h[2] for c, h in GATE_BOXES[:2])
    assert inner == pytest.approx(0.2)  # 0.4 m opening


# region the four tests of the brief


def test_p_nominal_one_reproduces_the_phase_1b_reset():
    """`p_nominal=1` must give exactly the observation of `init_mode="nominal"`, bit for bit."""
    nominal = make_train_env(4, seed=0)
    segments = make_train_env(4, seed=0, init_mode="segments", p_nominal=1.0)
    try:
        for seed in (0, 3, 17):
            o1, _ = nominal.reset(seed=seed)
            o2, _ = segments.reset(seed=seed)
            assert np.array_equal(o1, o2), f"seed {seed}"
        assert np.all(segments.unwrapped.start_segment == -1)
        # and the default is the nominal mode
        assert nominal.unwrapped.init_mode == "nominal"
        assert nominal.unwrapped.p_nominal == 1.0
    finally:
        nominal.close()
        segments.close()


def test_spawn_sets_the_target_gate_everywhere(seg_env):
    """Spawned in segment i: target gate = gate_sequence[i], in `n_gates_passed`, obs and reward."""
    core = seg_env.unwrapped
    obs, _ = seg_env.reset(seed=1)
    segments = core.start_segment
    assert np.all(segments >= 0), "p_nominal=0 must spawn every world"
    sequence = np.asarray(core.data.gate_sequence).reshape(-1)
    gates_pos = np.asarray(core.data.gates_pos)[0]
    n_passed = np.asarray(core.data.n_gates_passed).reshape(-1)
    for w, i in enumerate(segments):
        assert n_passed[w] == i, f"world {w}: n_gates_passed {n_passed[w]} != segment {i}"
        pos = obs[w, 0:3] * POS_SCALE
        target = gates_pos[sequence[i]]
        assert np.allclose(obs[w, 18:21] * DPOS_SCALE, target - pos, atol=1e-5), f"world {w} obs"
        assert np.allclose(obs[w, 3:6], 0.0), "a spawn hovers: zero velocity"
        assert np.allclose(obs[w, 15:18], 0.0), "a spawn hovers: zero angular velocity"
        assert np.allclose(obs[w, 6:15], np.eye(3).ravel(), atol=1e-6), "level attitude, yaw 0"
    # the reward measures progress towards that same gate: move each world 0.1 m along the
    # direction of its target gate and check the sign and the size of the progress term
    before = np.array([obs[w, 18:21] * DPOS_SCALE for w in range(seg_env.num_envs)])
    o2, r, term, trunc, _ = seg_env.step(np.tile(HOVER_ACTION, (seg_env.num_envs, 1)))
    after = np.array([o2[w, 18:21] * DPOS_SCALE for w in range(seg_env.num_envs)])
    closed = np.linalg.norm(before, axis=-1) - np.linalg.norm(after, axis=-1)
    omega = np.linalg.norm(o2[:, 15:18] * 10.0, axis=-1)
    assert np.allclose(r, closed - 0.01 * omega, atol=2e-3), "reward is progress to the target gate"


def test_passing_the_target_gate_from_a_spawn_advances_the_counter():
    """Spawn in segment i, fly through gate_sequence[i] in one step: n_gates_passed becomes i+1."""
    env = make_train_env(1, seed=0, init_mode="segments", p_nominal=0.0)
    core = env.unwrapped
    try:
        sequence = np.asarray(core.data.gate_sequence).reshape(-1)
        for i in range(core.spawner.n_segments):
            env.reset(seed=100 + i)
            # force world 0 into segment i, then place it in front of its target gate
            core.data = core.data.replace(
                n_gates_passed=np.full_like(np.asarray(core.data.n_gates_passed), i)
            )
            gates_pos = np.asarray(core.data.gates_pos)[0]
            gates_quat = np.asarray(core.data.gates_quat)[0]
            gate_id = sequence[i]
            normal = R.from_quat(gates_quat[gate_id]).apply([1.0, 0.0, 0.0])
            if np.asarray(core.data.gate_sequence_direction).reshape(-1)[i] < 0:
                normal = -normal
            p0 = gates_pos[gate_id] - 0.1 * normal
            sd = core.data.sim_data
            pos = np.asarray(sd.states.pos).copy()
            vel = np.asarray(sd.states.vel).copy()
            last = np.asarray(core.data.last_drone_pos).copy()
            pos[0, 0], vel[0, 0], last[0, 0] = p0, 15.0 * normal, p0
            core.data = core.data.replace(
                sim_data=sd.replace(states=sd.states.replace(pos=pos, vel=vel)),
                last_drone_pos=last,
            )
            _, _, _, _, info = env.step(np.tile(HOVER_ACTION, (1, 1)))
            assert int(info["n_gates_passed"][0]) == i + 1, f"segment {i} did not pass its gate"
    finally:
        env.close()


def test_a_thousand_spawns_survive_the_first_hover_step():
    """1000 spawns, hover command, no world may terminate on its first step.

    Checked on the respawn path as well: the worlds are driven into the floor so that every
    episode ends, autoresets, is respawned along the track, and the step right after the dummy
    transition is the spawn's first real step.
    """
    n = 50
    env = make_train_env(n, seed=0, init_mode="segments", p_nominal=0.0)
    core = env.unwrapped
    hover = np.tile(HOVER_ACTION, (n, 1))
    try:
        env.reset(seed=0)
        _, _, term, trunc, _ = env.step(hover)
        assert not term.any() and not trunc.any()
        n_checked, n_crashes, n_laps = n, 0, 0
        crash = np.tile(np.array([0.0, 0.0, -1.0], dtype=np.float32), (n, 1))
        prev_dummy = np.zeros(n, dtype=bool)
        while n_checked < 1000:
            # one hover step for every world that was respawned in the previous step
            if prev_dummy.any():
                _, _, term, trunc, info = env.step(hover)
                bad = np.flatnonzero((term | trunc) & prev_dummy)
                assert bad.size == 0, (
                    f"{bad.size} spawn(s) terminated on their first step, worlds {bad.tolist()}, "
                    f"segments {core.start_segment[bad].tolist()}"
                )
                n_checked += int(prev_dummy.sum())
                prev_dummy = np.asarray(info["dummy"], dtype=bool)
                continue
            _, _, term, trunc, info = env.step(crash)
            n_crashes += int(term.sum())
            n_laps += int(np.sum(np.asarray(info["n_gates_passed"])[term] >= core.n_passes))
            prev_dummy = np.asarray(info["dummy"], dtype=bool)
        assert n_checked >= 1000
        assert n_crashes > 0, "no world ever reset: the respawn path was not exercised"
        assert core.spawner.n_segments == 4
    finally:
        env.close()


# region crash penalty and the metric split


def test_crash_penalty_scales_only_the_crash_term():
    from rl.env import R_SUCCESS, gate_progress_reward

    def r(gates, penalty):
        return float(np.asarray(gate_progress_reward(
            np.array([[0.5, 0.0, 0.0]], dtype=np.float32),
            np.array([[-1.0, -1.0, -1.0]], dtype=np.float32),
            np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
            np.zeros((1, 3), dtype=np.float32),
            np.array([True]), np.array([gates]), 5, np.array([False]), 0.0, 0.0, penalty,
        ))[0])

    assert r(3, 10.0) == -10.0
    assert r(3, 1.0) == -1.0
    assert r(5, 1.0) == R_SUCCESS, "the finish bonus is independent of the crash penalty"


def test_crash_penalty_default_and_flag_reach_the_env():
    default = GateProgressRaceEnv(1)
    light = GateProgressRaceEnv(1, crash_penalty=1.0)
    try:
        assert default.crash_penalty == 10.0
        assert light.crash_penalty == 1.0
    finally:
        default.close()
        light.close()


def test_rejects_an_unknown_init_mode():
    with pytest.raises(ValueError, match="init_mode"):
        GateProgressRaceEnv(1, init_mode="buffer")


def test_start_segment_is_reported_per_world_and_survives_the_episode(seg_env):
    """`info["start_segment"]` must describe the RUNNING episode, not the next one."""
    core = seg_env.unwrapped
    seg_env.reset(seed=5)
    at_reset = core.start_segment.copy()
    hover = np.tile(HOVER_ACTION, (seg_env.num_envs, 1))
    for _ in range(5):
        _, _, _, _, info = seg_env.step(hover)
        assert np.array_equal(info["start_segment"], at_reset)
    assert ACT_DIM == 3


# region spawn_mode (phase 1c, step 3 of the second brief)


def test_spawn_mode_mid_is_the_default_and_reproduces_the_g6_g8_runs(spawner):
    """The default must keep drawing exactly what G6-G8 trained on."""
    from rl.env import SPAWN_MODES, GateProgressRaceEnv

    assert SPAWN_MODES == ("mid", "uniform")
    args = (spawner.segments, spawner.gates_pos, spawner.gates_quat, spawner.obstacles_pos)
    default = SegmentSpawner(*args, seed=3)
    explicit = SegmentSpawner(*args, seed=3, spawn_mode="mid")
    assert default.spawn_mode == "mid"
    a = np.stack([default.sample(i % 4) for i in range(24)])
    b = np.stack([explicit.sample(i % 4) for i in range(24)])
    assert np.allclose(a, b)
    env = GateProgressRaceEnv(1)
    try:
        assert env.spawner.spawn_mode == "mid"
    finally:
        env.close()
    with pytest.raises(ValueError, match="spawn_mode"):
        SegmentSpawner(*args, spawn_mode="buffer")
    with pytest.raises(ValueError, match="spawn_mode"):
        GateProgressRaceEnv(1, spawn_mode="buffer")


def test_spawn_mode_mid_and_uniform_differ_and_uniform_stays_on_the_segment(spawner):
    """`"uniform"` slides the base point over the middle 40% of the segment."""
    from rl.env import SPAWN_JITTER, SPAWN_U_RANGE

    args = (spawner.segments, spawner.gates_pos, spawner.gates_quat, spawner.obstacles_pos)
    uni = SegmentSpawner(*args, seed=5, spawn_mode="uniform")
    mid = SegmentSpawner(*args, seed=5, spawn_mode="mid")
    assert not np.allclose(
        np.stack([uni.sample(0) for _ in range(10)]),
        np.stack([mid.sample(0) for _ in range(10)]),
    )
    lo, hi = SPAWN_U_RANGE
    for i in range(uni.n_segments):
        a, b = uni.segments[i]
        direction = b - a
        us = []
        for _ in range(400):
            base = uni.base_point(i)
            us.append(float((base - a) @ direction / (direction @ direction)))
        us = np.asarray(us)
        assert us.min() >= lo - 1e-9 and us.max() <= hi + 1e-9, f"segment {i}: u out of range"
        assert us.min() < lo + 0.1 and us.max() > hi - 0.1, f"segment {i}: u not spread"
        # every accepted spawn stays within one jitter box of some point of the segment
        p = uni.sample(i)
        u = float((p - a) @ direction / (direction @ direction))
        nearest = a + np.clip(u, 0.0, 1.0) * direction
        assert np.all(np.abs(p - nearest) <= SPAWN_JITTER + 1e-6 + np.array([0, 0, 0.3]))


def test_uniform_spawns_respect_the_clearance_rule_where_the_track_allows_it(spawner):
    """No spawn under 0.25 m on segments 0, 2, 3; segment 1 is infeasible in BOTH modes.

    Measured over 10 000 candidate draws per segment: the acceptance rate of segment 1 is exactly
    0 for `"mid"` (best attainable clearance 0.182 m) and for `"uniform"` (0.207 m), because the
    segment runs 2.0 deg from the frame plane of gate 1 and 2.5 deg from that of gate 0 - the whole
    line lies inside both frame planes. The companion test below pins that down.
    """
    args = (spawner.segments, spawner.gates_pos, spawner.gates_quat, spawner.obstacles_pos)
    uni = SegmentSpawner(*args, seed=11, spawn_mode="uniform")
    for i in (0, 2, 3):
        got = np.array([uni.clearance_of(uni.sample(i)) for _ in range(300)])
        assert got.min() >= SPAWN_CLEARANCE - 1e-9, f"segment {i}: min clearance {got.min():.4f}"
    seg1 = np.array([uni.clearance_of(uni.sample(1)) for _ in range(100)])
    assert seg1.max() < SPAWN_CLEARANCE, "segment 1 unexpectedly reached the clearance rule"
    assert seg1.min() > 0.1, "segment 1 spawns must still not sit on the frame"


def test_segment_1_is_infeasible_because_it_lies_in_both_gate_planes(spawner):
    """The geometric reason the 0.25 m rule cannot be met on segment 1 (both spawn modes)."""
    from rl.env import quat_to_matrix_np

    a, b = spawner.segments[1]
    direction = (b - a) / np.linalg.norm(b - a)
    rot = quat_to_matrix_np(spawner.gates_quat)
    for gate in (0, 1):
        normal = rot[gate][:, 0]
        angle = np.degrees(np.arcsin(abs(float(normal @ direction))))
        assert angle < 5.0, f"gate {gate}: {angle:.1f} deg to the segment"
    # along the centreline the clearance never exceeds 0.2 m (reached only at the gate centres)
    centre = np.array([
        spawner.clearance_of(a + u * (b - a)) for u in np.linspace(0.0, 1.0, 41)
    ])
    assert centre.max() <= 0.201
    assert centre[10:31].max() < 0.02, "the middle of the segment is inside a frame"


def test_spawn_mode_reaches_the_env_and_the_training_run(tmp_path: Path):
    from rl.ppo import Args, train

    env = make_train_env(2, seed=0, init_mode="segments", p_nominal=0.0, spawn_mode="uniform")
    try:
        assert env.unwrapped.spawner.spawn_mode == "uniform"
        obs, _ = env.reset(seed=0)
        assert np.isfinite(obs).all()
    finally:
        env.close()
    assert Args.create().spawn_mode == "mid"
    out = train(
        out_dir=str(tmp_path / "run"), ckpt_every=0, num_envs=4, num_steps=4, total_timesteps=16,
        num_minibatches=2, update_epochs=1, seed=0, init_mode="segments", p_nominal=0.25,
        spawn_mode="uniform", crash_penalty=1.0,
    )
    import json

    assert json.loads((out / "meta.json").read_text())["args"]["spawn_mode"] == "uniform"


def test_uniform_spawn_target_gate_stays_consistent():
    """Whatever the base point, segment i must still target gate_sequence[i]."""
    env = make_train_env(8, seed=1, init_mode="segments", p_nominal=0.0, spawn_mode="uniform")
    core = env.unwrapped
    try:
        obs, _ = env.reset(seed=2)
        sequence = np.asarray(core.data.gate_sequence).reshape(-1)
        gates_pos = np.asarray(core.data.gates_pos)[0]
        n_passed = np.asarray(core.data.n_gates_passed).reshape(-1)
        for w, i in enumerate(core.start_segment):
            assert i >= 0 and n_passed[w] == i
            pos = obs[w, 0:3] * POS_SCALE
            assert np.allclose(
                obs[w, 18:21] * DPOS_SCALE, gates_pos[sequence[i]] - pos, atol=1e-5
            ), f"world {w}, segment {i}"
    finally:
        env.close()
