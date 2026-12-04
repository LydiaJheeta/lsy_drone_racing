"""Vectorized command perturbation: per-world command delay and thrust degradation k(t).

Same semantics as `project/wrapper.py` (`ThrustDegradeDelay`), applied per world. For the command
issued at step `n` of a world's episode (`t = n / freq`):

    1. delay:   apply the command issued `d` steps ago. While the buffer is still filling (n < d)
                the world's FIRST command of the episode is applied (`fill="first"`).
    2. degrade: thrust *= k(t),  k(t) = 1 + (k_end - 1) * min(t / T_end, 1)
    3. clip:    to the 4D attitude action-space bounds (thrust limits checked AFTER scaling)

The perturbation is on the **command**, never on the plant.

`k_end`, `d` and (when `T_end_range` is given) `T_end` are drawn per world from a seeded
`numpy.random.Generator` when that world starts an episode: at `reset()` for every world, and at an
autoreset for the worlds that restarted. The wrapper detects autoresets from `info["dummy"]` of
`GateProgressRaceEnv` (gymnasium `AutoresetMode.NEXT_STEP`: the world is reset *inside* the step
that follows its terminal step, so the new episode's clock starts at the next step). The three
draws are independent of each other and of the other worlds' draws.

Degenerate ranges give fixed values: `k_end_range=(0.85, 0.85)`, `delay_range=(2, 2)` behaves
exactly like `ThrustDegradeDelay(k_end=0.85, delay=2)` on a single world (tested).

### `T_end`: one value or a per-episode draw

Exactly one of `T_end` and `T_end_range` must be given.

* `T_end=<float>` is the evaluation case: one fixed ramp duration for every world and every
  episode, as `project/wrapper.py` requires (it must be the reference duration of the experiment,
  and no default fits every one, so there is deliberately no default here either).
* `T_end_range=(lo, hi)` is the domain-randomization case: each episode of each world draws its own
  `T_end ~ U(lo, hi)`. The ramp is then no longer tied to any one lap duration, which is the point:
  the policy must hold up over a family of degradation rates, not one.

### Domain randomization (phase 2b)

`DR` is the randomization the phase-2b brief fixes: `d ~ U{0, 1, 2}`, `k_end ~ U(0.6, 1.0)`,
`T_end ~ U(4, 8) s`, redrawn per episode and per world. `delay_range=(0, 2)` draws `d` from the
*inclusive* integer range, i.e. uniformly over {0, 1, 2}.

    make_train_env(..., perturb={**DR, "seed": 1234})

In phase 1 (G1-G9) this wrapper is NOT in the training stack (`perturb=None`), and nothing here
changes that: `DR` has to be passed explicitly, so every phase-1 run reproduces unchanged.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from gymnasium.vector import VectorWrapper

THRUST_IDX = 3  # [roll, pitch, yaw, thrust]

# The phase-2b randomization (see the module docstring). `delay_range` is inclusive on both ends.
DR: dict[str, Any] = {
    "k_end_range": (0.6, 1.0),
    "delay_range": (0, 2),
    "T_end_range": (4.0, 8.0),
}


class VecThrustDegradeDelay(VectorWrapper):
    """Per-world command delay and linear thrust degradation for a vectorized attitude env."""

    def __init__(
        self,
        env: Any,
        *,
        T_end: float | None = None,
        T_end_range: tuple[float, float] | None = None,
        k_end_range: tuple[float, float] = (0.85, 0.85),
        delay_range: tuple[int, int] = (2, 2),
        freq: float = 50.0,
        seed: int = 0,
    ) -> None:
        """Create the wrapper.

        Args:
            env: Vector env with a 4-element attitude `Box` action space (numpy-facing).
            T_end: Seconds over which k falls linearly from 1.0 to `k_end`, the same for every
                world and episode. Keyword-only and without a default, for the reason given in
                `project/wrapper.py`: it must be the reference duration of the experiment and no
                default fits every one. Mutually exclusive with `T_end_range`; exactly one of the
                two is required.
            T_end_range: Inclusive range a per-world, per-episode `T_end` is drawn from (uniform).
                This is the domain-randomization case; see the module docstring.
            k_end_range: Inclusive range the per-world `k_end` is drawn from (uniform).
            delay_range: Inclusive integer range the per-world delay (in env steps) is drawn from.
            freq: Env step frequency in Hz (per-world time = that world's steps / freq).
            seed: Seed of the generator that draws `k_end`, the delay and `T_end`.
        """
        super().__init__(env)
        low = np.asarray(env.single_action_space.low, dtype=np.float64)
        high = np.asarray(env.single_action_space.high, dtype=np.float64)
        if low.shape != (4,):
            raise ValueError(f"expected a 4-element attitude action space, got {low.shape}")
        if (T_end is None) == (T_end_range is None):
            raise ValueError("pass exactly one of T_end (a fixed value) and T_end_range (a draw)")
        if T_end is not None and T_end <= 0:
            raise ValueError("T_end must be > 0")
        if T_end_range is not None and not 0 < T_end_range[0] <= T_end_range[1]:
            raise ValueError(f"invalid T_end_range {T_end_range}")
        if delay_range[0] < 0 or delay_range[1] < delay_range[0]:
            raise ValueError(f"invalid delay_range {delay_range}")
        if k_end_range[1] < k_end_range[0]:
            raise ValueError(f"invalid k_end_range {k_end_range}")
        self._low, self._high = low, high
        self.freq = float(freq)
        self.T_end_range = (
            None if T_end_range is None else (float(T_end_range[0]), float(T_end_range[1]))
        )
        self._T_end_fixed = None if T_end is None else float(T_end)
        self.k_end_range = (float(k_end_range[0]), float(k_end_range[1]))
        self.delay_range = (int(delay_range[0]), int(delay_range[1]))
        self.seed_value = int(seed)
        self._rng = np.random.default_rng(self.seed_value)
        n = self.num_envs
        self._len = self.delay_range[1] + 1  # ring buffer length
        self._hist = np.zeros((self._len, n, 4), dtype=np.float64)
        self._steps = np.zeros(n, dtype=np.int64)  # per-world steps since that world's reset
        self._needs_fill = np.ones(n, dtype=bool)
        self.k_end = np.ones(n)
        self.delay = np.zeros(n, dtype=np.int64)
        # per-world T_end: a copy of the fixed value, or a draw per episode (shape (n,) either way)
        self.T_end = np.full(n, self._T_end_fixed if T_end_range is None else 1.0, dtype=float)
        self.last_applied_action: np.ndarray | None = None
        self._draw(np.ones(n, dtype=bool))

    @property
    def randomized(self) -> bool:
        """True when any of the three quantities is actually drawn from a non-degenerate range."""
        return (
            self.T_end_range is not None and self.T_end_range[0] < self.T_end_range[1]
        ) or self.k_end_range[0] < self.k_end_range[1] or self.delay_range[0] < self.delay_range[1]

    def _draw(self, mask: np.ndarray) -> None:
        """Draw `k_end`, `delay` and (if randomized) `T_end` for the worlds in `mask`."""
        n = int(mask.sum())
        if n == 0:
            return
        self.k_end[mask] = self._rng.uniform(self.k_end_range[0], self.k_end_range[1], size=n)
        self.delay[mask] = self._rng.integers(
            self.delay_range[0], self.delay_range[1] + 1, size=n
        )
        if self.T_end_range is not None:
            self.T_end[mask] = self._rng.uniform(
                self.T_end_range[0], self.T_end_range[1], size=n
            )

    def thrust_scale(self, t: np.ndarray) -> np.ndarray:
        """k(t) per world: 1.0 at t=0, `k_end` at `T_end`, linear in between, constant after."""
        frac = np.clip(np.asarray(t, dtype=np.float64) / self.T_end, 0.0, 1.0)
        return 1.0 + (self.k_end - 1.0) * frac

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[Any, dict]:
        """Reset the env, the per-world clocks and buffers, and redraw the per-episode values.

        The generator is re-seeded here, so the same `seed` gives the same draws: an evaluation is
        reproducible, and a training run that resets once keeps drawing from the advancing stream
        at every autoreset after it.
        """
        self._rng = np.random.default_rng(self.seed_value if seed is None else seed)
        self._steps[:] = 0
        self._needs_fill[:] = True
        self._hist[:] = 0.0
        self._draw(np.ones(self.num_envs, dtype=bool))
        self.last_applied_action = None
        return self.env.reset(seed=seed, options=options)

    def step(self, actions: np.ndarray) -> tuple[Any, Any, Any, Any, dict]:
        """Delay, degrade and clip the commands per world, then step the wrapped env."""
        action = np.asarray(actions, dtype=np.float64)
        if action.shape != (self.num_envs, 4):
            raise ValueError(f"expected actions of shape {(self.num_envs, 4)}, got {action.shape}")
        # Pre-fill the whole ring buffer of worlds that just (re)started, so that the first
        # command of the episode is what gets applied while the buffer fills.
        if self._needs_fill.any():
            self._hist[:, self._needs_fill, :] = action[None, self._needs_fill, :]
            self._needs_fill[:] = False
        head = self._steps % self._len
        worlds = np.arange(self.num_envs)
        self._hist[head, worlds, :] = action
        applied = self._hist[(self._steps - self.delay) % self._len, worlds, :].copy()
        applied[:, THRUST_IDX] *= self.thrust_scale(self._steps / self.freq)
        applied = np.clip(applied, self._low, self._high)
        self.last_applied_action = applied
        self._steps += 1

        obs, reward, terminated, truncated, info = self.env.step(applied.astype(np.float32))
        # Worlds that were autoreset inside this step start a new episode at the next step.
        restarted = np.asarray(info.get("dummy", np.zeros(self.num_envs, dtype=bool))).astype(bool)
        if restarted.any():
            self._steps[restarted] = 0
            self._needs_fill[restarted] = True
            self._draw(restarted)
        return obs, reward, terminated, truncated, info
