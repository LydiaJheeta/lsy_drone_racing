"""Tests for rl.vec_perturb: equivalence with the scalar wrapper, per-world draws, autoreset."""

from __future__ import annotations

import numpy as np
import pytest
from fakes import HIGH, LOW, FakeEnv
from gymnasium import spaces
from gymnasium.vector import VectorEnv

from rl.vec_perturb import DR, THRUST_IDX, VecThrustDegradeDelay
from wrapper import ThrustDegradeDelay

T_END = 18.75


class FakeVecEnv(VectorEnv):
    """Vectorized twin of `fakes.FakeEnv`: records commands, optional scripted autoresets."""

    def __init__(self, num_envs: int = 1, dummy_at: dict[int, np.ndarray] | None = None) -> None:
        """`dummy_at` maps a step index to the per-world autoreset mask reported in `info`."""
        self.num_envs = num_envs
        self.single_action_space = spaces.Box(LOW, HIGH, dtype=np.float32)
        self.single_observation_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.action_space = spaces.Box(
            np.tile(LOW, (num_envs, 1)), np.tile(HIGH, (num_envs, 1)), dtype=np.float32
        )
        self.received: list[np.ndarray] = []
        self.dummy_at = dummy_at or {}
        self.t = 0

    def _obs(self) -> np.ndarray:
        return np.zeros((self.num_envs, 2), dtype=np.float32)

    def reset(self, *, seed=None, options=None):  # noqa: ANN001, ANN201, D102
        self.t = 0
        self.received = []
        return self._obs(), {}

    def step(self, action):  # noqa: ANN001, ANN201, D102
        self.received.append(np.array(action, dtype=float))
        dummy = self.dummy_at.get(self.t, np.zeros(self.num_envs, dtype=bool))
        self.t += 1
        z = np.zeros(self.num_envs, dtype=bool)
        return self._obs(), np.zeros(self.num_envs), z, z, {"dummy": np.asarray(dummy)}


def _cmds(n: int, thrust: float = 0.5) -> np.ndarray:
    return np.stack(
        [np.array([0.01 * i, 0.02 * i, 0.0, thrust], dtype=np.float64) for i in range(n)]
    )


def test_identity_when_k_end_is_one_and_no_delay():
    env = FakeVecEnv(3)
    w = VecThrustDegradeDelay(env, T_end=T_END, k_end_range=(1.0, 1.0), delay_range=(0, 0))
    w.reset(seed=0)
    for cmd in _cmds(10):
        batch = np.tile(cmd, (3, 1))
        w.step(batch)
        assert np.allclose(w.last_applied_action, batch), "must be the identity"


def test_matches_the_scalar_wrapper_for_one_world():
    """Same k_end, same delay, same command sequence -> same applied commands."""
    for k_end, delay in [(0.85, 2), (0.7, 0), (1.0, 3), (0.55, 1)]:
        vec = VecThrustDegradeDelay(
            FakeVecEnv(1), T_end=T_END, k_end_range=(k_end, k_end), delay_range=(delay, delay)
        )
        scalar = ThrustDegradeDelay(FakeEnv(n_steps=10**6), T_end=T_END, k_end=k_end, delay=delay)
        vec.reset(seed=0)
        scalar.reset(seed=0)
        for cmd in _cmds(40):
            vec.step(cmd[None, :])
            scalar.step(cmd)
            assert np.allclose(vec.last_applied_action[0], scalar.last_applied_action, atol=1e-12), (
                f"k_end={k_end} delay={delay}"
            )


def test_delay_and_degradation_values():
    w = VecThrustDegradeDelay(
        FakeVecEnv(1), T_end=10.0, k_end_range=(0.5, 0.5), delay_range=(2, 2), freq=50.0
    )
    w.reset(seed=0)
    cmds = _cmds(6)
    for cmd in cmds:
        w.step(cmd[None, :])
    # step 5 applies the command issued at step 3, scaled by k(5/50) = 1 - 0.5*0.1/10*... :
    k = 1.0 + (0.5 - 1.0) * min((5 / 50.0) / 10.0, 1.0)
    expected = cmds[3].copy()
    expected[THRUST_IDX] *= k
    assert np.allclose(w.last_applied_action[0], expected)
    assert w.thrust_scale(np.array([0.0]))[0] == pytest.approx(1.0)
    assert w.thrust_scale(np.array([10.0]))[0] == pytest.approx(0.5)
    assert w.thrust_scale(np.array([99.0]))[0] == pytest.approx(0.5), "constant after T_end"


def test_first_commands_are_held_while_the_buffer_fills():
    w = VecThrustDegradeDelay(
        FakeVecEnv(1), T_end=T_END, k_end_range=(1.0, 1.0), delay_range=(3, 3)
    )
    w.reset(seed=0)
    cmds = _cmds(5)
    applied = []
    for cmd in cmds:
        w.step(cmd[None, :])
        applied.append(w.last_applied_action[0].copy())
    for i in range(3):
        assert np.allclose(applied[i], cmds[0]), f"step {i} must repeat the first command"
    assert np.allclose(applied[3], cmds[0])  # command from 3 steps ago == first
    assert np.allclose(applied[4], cmds[1])


def test_per_world_draws_are_reproducible_and_vary():
    a = VecThrustDegradeDelay(
        FakeVecEnv(64), T_end=T_END, k_end_range=(0.6, 1.0), delay_range=(0, 3), seed=7
    )
    b = VecThrustDegradeDelay(
        FakeVecEnv(64), T_end=T_END, k_end_range=(0.6, 1.0), delay_range=(0, 3), seed=7
    )
    a.reset(seed=None)
    b.reset(seed=None)
    assert np.allclose(a.k_end, b.k_end) and np.array_equal(a.delay, b.delay)
    assert a.k_end.std() > 0.05 and len(np.unique(a.delay)) > 1
    assert a.k_end.min() >= 0.6 and a.k_end.max() <= 1.0
    assert a.delay.min() >= 0 and a.delay.max() <= 3


def test_autoreset_restarts_the_per_world_clock_and_redraws():
    """A world reported as `dummy` starts a fresh episode: k(t) goes back to 1.0."""
    n = 2
    dummy = {5: np.array([True, False])}
    w = VecThrustDegradeDelay(
        FakeVecEnv(n, dummy_at=dummy), T_end=1.0, k_end_range=(0.5, 0.5), delay_range=(0, 0)
    )
    w.reset(seed=0)
    cmd = np.tile(np.array([0.0, 0.0, 0.0, 0.5]), (n, 1))
    for _ in range(6):
        w.step(cmd)
    assert w._steps[0] == 0 and w._steps[1] == 6
    w.step(cmd)
    # world 0 is at t=0 again (k=1), world 1 at t=6/50 s with T_end=1 s
    assert w.last_applied_action[0, THRUST_IDX] == pytest.approx(0.5)
    k1 = 1.0 + (0.5 - 1.0) * (6 / 50.0)
    assert w.last_applied_action[1, THRUST_IDX] == pytest.approx(0.5 * k1)


def test_thrust_is_clipped_after_scaling():
    w = VecThrustDegradeDelay(
        FakeVecEnv(1), T_end=1.0, k_end_range=(0.01, 0.01), delay_range=(0, 0)
    )
    w.reset(seed=0)
    for _ in range(80):  # well past T_end, so k ~ 0.01
        w.step(np.array([[0.0, 0.0, 0.0, 0.2]]))
    assert w.last_applied_action[0, THRUST_IDX] == pytest.approx(float(LOW[THRUST_IDX]))


def test_rejects_a_non_attitude_action_space():
    env = FakeVecEnv(1)
    env.single_action_space = spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)
    with pytest.raises(ValueError, match="4-element"):
        VecThrustDegradeDelay(env, T_end=T_END)


# ------------------------------------------------------------------------------------------
# Phase 2b: domain randomization (d, k_end, T_end drawn per episode and per world)
# ------------------------------------------------------------------------------------------


def _dr_env(num_envs: int, dummy_at: dict | None = None, seed: int = 0) -> VecThrustDegradeDelay:
    """The phase-2b randomization on `num_envs` worlds."""
    return VecThrustDegradeDelay(FakeVecEnv(num_envs, dummy_at=dummy_at), **DR, seed=seed)


def test_exactly_one_of_T_end_and_T_end_range_is_required():
    """Neither is a silent default (`wrapper.py`'s rule), and both at once is ambiguous."""
    with pytest.raises(ValueError, match="exactly one"):
        VecThrustDegradeDelay(FakeVecEnv(1))
    with pytest.raises(ValueError, match="exactly one"):
        VecThrustDegradeDelay(FakeVecEnv(1), T_end=5.0, T_end_range=(4.0, 8.0))
    with pytest.raises(ValueError, match="T_end_range"):
        VecThrustDegradeDelay(FakeVecEnv(1), T_end_range=(8.0, 4.0))
    with pytest.raises(ValueError, match="T_end_range"):
        VecThrustDegradeDelay(FakeVecEnv(1), T_end_range=(0.0, 8.0))


def test_the_dr_preset_is_the_randomization_of_the_brief():
    """d ~ U{0,1,2}, k_end ~ U(0.6, 1.0), T_end ~ U(4, 8) s."""
    assert DR == {"k_end_range": (0.6, 1.0), "delay_range": (0, 2), "T_end_range": (4.0, 8.0)}
    w = _dr_env(4)
    assert w.randomized and w.T_end_range == (4.0, 8.0)
    assert w.delay_range == (0, 2) and w.k_end_range == (0.6, 1.0)


def test_the_three_marginal_distributions():
    """Support and shape of each draw over 2000 worlds (one episode each)."""
    w = _dr_env(2000, seed=3)
    w.reset(seed=3)
    d, k, T = w.delay, w.k_end, w.T_end
    # d: uniform over the three integers, nothing outside
    assert set(np.unique(d).tolist()) == {0, 1, 2}
    for value in (0, 1, 2):
        assert abs((d == value).mean() - 1 / 3) < 0.04, f"d={value} share off"
    # k_end ~ U(0.6, 1.0): bounds, mean, and the quartile mass of a uniform
    assert k.min() >= 0.6 and k.max() <= 1.0
    assert abs(k.mean() - 0.8) < 0.01 and abs(k.std() - 0.4 / np.sqrt(12)) < 0.01
    assert abs((k < 0.7).mean() - 0.25) < 0.04
    # T_end ~ U(4, 8) s
    assert T.min() >= 4.0 and T.max() <= 8.0
    assert abs(T.mean() - 6.0) < 0.1 and abs(T.std() - 4.0 / np.sqrt(12)) < 0.1
    assert abs((T < 5.0).mean() - 0.25) < 0.04


def test_the_three_draws_are_independent_of_each_other():
    """k_end, the delay and T_end must not be tied together across worlds."""
    w = _dr_env(4000, seed=11)
    w.reset(seed=11)
    for a, b in ((w.k_end, w.T_end), (w.k_end, w.delay.astype(float)),
                 (w.T_end, w.delay.astype(float))):
        assert abs(float(np.corrcoef(a, b)[0, 1])) < 0.05


def test_each_world_draws_on_its_own_and_an_autoreset_touches_only_that_world():
    """World j restarting must leave world i's k_end, delay and T_end exactly as they were."""
    n = 64
    mask = np.zeros(n, dtype=bool)
    mask[::4] = True  # every fourth world autoresets at step 5
    w = VecThrustDegradeDelay(
        FakeVecEnv(n, dummy_at={5: mask}), **DR, seed=5
    )
    w.reset(seed=5)
    before = (w.k_end.copy(), w.delay.copy(), w.T_end.copy())
    cmd = np.tile(np.array([0.0, 0.0, 0.0, 0.5]), (n, 1))
    for _ in range(6):
        w.step(cmd)
    for old, new in zip(before, (w.k_end, w.delay, w.T_end)):
        assert np.array_equal(old[~mask], new[~mask]), "an untouched world was redrawn"
    # the restarted worlds got fresh values (they cannot all coincide with the old ones)
    assert not np.array_equal(before[0][mask], w.k_end[mask])
    assert not np.array_equal(before[2][mask], w.T_end[mask])
    assert np.all(w._steps[mask] == 0) and np.all(w._steps[~mask] == 6)


def test_the_values_are_redrawn_every_episode():
    """800 draws from 4 worlds restarting over and over still cover the whole support."""
    n = 4
    every = 10
    all_true = np.ones(n, dtype=bool)
    w = VecThrustDegradeDelay(
        FakeVecEnv(n, dummy_at={s: all_true for s in range(every - 1, 2000, every)}),
        **DR, seed=17,
    )
    w.reset(seed=17)
    cmd = np.tile(np.array([0.0, 0.0, 0.0, 0.5]), (n, 1))
    k, d, T = [w.k_end.copy()], [w.delay.copy()], [w.T_end.copy()]
    for step in range(2000):
        w.step(cmd)
        if (step + 1) % every == 0:  # a fresh episode started in every world
            k.append(w.k_end.copy())
            d.append(w.delay.copy())
            T.append(w.T_end.copy())
    k, d, T = np.concatenate(k), np.concatenate(d), np.concatenate(T)
    assert k.size == T.size == d.size == 4 * 201
    assert abs(k.mean() - 0.8) < 0.02 and k.min() >= 0.6 and k.max() <= 1.0
    assert abs(T.mean() - 6.0) < 0.2 and T.min() >= 4.0 and T.max() <= 8.0
    assert set(np.unique(d).tolist()) == {0, 1, 2}
    for value in (0, 1, 2):
        assert abs((d == value).mean() - 1 / 3) < 0.06
    # per world, consecutive episodes differ: this is not one draw held for the whole run
    assert len(np.unique(k.reshape(-1, 4)[:, 0])) > 190


def test_a_randomized_T_end_scales_k_per_world():
    """Two worlds with the same k_end but different T_end must degrade at different rates."""
    w = VecThrustDegradeDelay(
        FakeVecEnv(2), k_end_range=(0.5, 0.5), delay_range=(0, 0), T_end_range=(4.0, 8.0), seed=1
    )
    w.reset(seed=1)
    w.T_end[:] = (2.0, 4.0)  # fix the draw to check the arithmetic per world
    cmd = np.tile(np.array([0.0, 0.0, 0.0, 0.5]), (2, 1))
    for _ in range(50):  # t = 49/50 s on the step that is checked
        w.step(cmd)
    t = 49 / 50.0
    assert w.last_applied_action[0, THRUST_IDX] == pytest.approx(
        0.5 * (1.0 + (0.5 - 1.0) * t / 2.0)
    )
    assert w.last_applied_action[1, THRUST_IDX] == pytest.approx(
        0.5 * (1.0 + (0.5 - 1.0) * t / 4.0)
    )


def test_a_fixed_T_end_is_unchanged_by_the_new_code_path():
    """No DR: `T_end=<float>` is held by every world and never redrawn (phase 1 behaviour)."""
    n = 8
    w = VecThrustDegradeDelay(
        FakeVecEnv(n, dummy_at={3: np.ones(n, dtype=bool)}),
        T_end=18.75, k_end_range=(0.85, 0.85), delay_range=(2, 2),
    )
    assert not w.randomized and w.T_end_range is None
    w.reset(seed=0)
    assert np.all(w.T_end == 18.75) and np.all(w.k_end == 0.85) and np.all(w.delay == 2)
    cmd = np.tile(np.array([0.0, 0.0, 0.0, 0.5]), (n, 1))
    for _ in range(5):
        w.step(cmd)
    assert np.all(w.T_end == 18.75), "a fixed T_end must survive an autoreset"


def test_dr_still_matches_the_scalar_wrapper_once_the_draw_is_known():
    """Per world, the applied command is `ThrustDegradeDelay` with that world's own draw."""
    n = 16
    w = _dr_env(n, seed=23)
    w.reset(seed=23)
    scalars = [
        ThrustDegradeDelay(
            FakeEnv(n_steps=10**6), T_end=float(w.T_end[i]), k_end=float(w.k_end[i]),
            delay=int(w.delay[i]),
        )
        for i in range(n)
    ]
    for s in scalars:
        s.reset(seed=0)
    for cmd in _cmds(60):
        w.step(np.tile(cmd, (n, 1)))
        for i, s in enumerate(scalars):
            s.step(cmd)
            assert np.allclose(w.last_applied_action[i], s.last_applied_action, atol=1e-12), (
                f"world {i}: k_end={w.k_end[i]} d={w.delay[i]} T_end={w.T_end[i]}"
            )
