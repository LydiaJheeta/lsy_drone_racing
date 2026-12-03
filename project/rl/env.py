"""Gate-progress racing env for PPO: a subclass of `VecDroneRaceEnv` (attitude control).

Nothing in the repo is modified or monkeypatched. `GateProgressRaceEnv` only overrides `reset`,
`step` and the two spaces; everything else (dynamics, contacts, autoreset, gate bookkeeping) is the
upstream `RaceCoreEnv`.

Stack used for training (innermost first), built by `make_train_env`:

    GateProgressRaceEnv        flat float32 observation + gate-progress reward, 4D attitude action
    JaxToNumpy (vector)        jax -> numpy at the env boundary
    VecThrustDegradeDelay      command delay + thrust scale k(t)  (OFF in phase 1)
    VecAttitudeAction          policy action [-1,1]^3 -> [roll, pitch, yaw=0, thrust]

### Action (3 values from the policy)

`[-1,1]^3 -> [roll, pitch, 0, thrust]`: `roll = 0.5 * a0`, `pitch = 0.5 * a1` (rad, the same
+-0.5 rad the MPC uses), `thrust = thrust_min + (a1+1)/2 * (thrust_max - thrust_min)` linear into
`[0.0854, 0.8] N`. Yaw is always commanded 0. Actions are clipped to `[-1,1]` first, because the
PPO policy samples from a Normal whose mean is tanh-squashed but whose samples are not bounded.

`VecAttitudeAction` hands the **raw policy action** down to `GateProgressRaceEnv`
(`set_policy_action`) before mapping it, and that is what goes into the observation (slice 38:41),
clipped to `[-1,1]` but otherwise untouched: not the applied command inverse-mapped. So the
observation never carries information about the perturbation (`k(t)`, delay `d`), which the policy
must not be able to read (decision 8 of the brief). In phase 1 (`perturb=None`) the two are
identical; with a perturbation they are not.

### Observation (41 floats, fixed normalisation constants)

| slice | content | scale |
|---|---|---|
| 0:3 | `pos` | `POS_SCALE` |
| 3:6 | `vel` | `VEL_SCALE` |
| 6:15 | rotation matrix from `quat`, row-major | 1 |
| 15:18 | `ang_vel` (body frame) | `ANG_VEL_SCALE` |
| 18:21 / 24:27 | next / second-next gate centre minus `pos` | `DPOS_SCALE` |
| 21:24 / 27:30 | that gate's pass normal (gate x-axis, signed by `gate_sequence_direction`) | 1 |
| 30:38 | the 4 obstacles, `obstacle_pos - pos` in xy | `DPOS_SCALE` |
| 38:41 | last raw policy action, clipped to `[-1,1]^3` (no mapping, no `k(t)`, no delay) | 1 |

Gate/obstacle poses come from the **observation** (sensor values: nominal until an object has been
within `sensor_range`), not from the internal state. On level 0 nominal == true (checked by a test),
so this matches the brief; on level 2/3 the policy would see nominal poses until it gets close,
which is the intended partial observability.

Gates are crossed along their local x-axis (`envs/utils.py:95-97`), so the pass normal is
`R(gate_quat) @ [1,0,0]`, negated where `gate_sequence_direction < 0`. Once all gates are passed the
gate index is clamped, so the two gate slots repeat the last gate; that only ever happens on the
step where the episode ends.

### Reward

`r = ||g - p_{k-1}|| - ||g - p_k|| - 0.01*||omega||` with `g` the **true** centre of the target gate
**at the start of the step** (read from `self.data` before stepping), so the term does not jump when
the target gate advances inside the step. On a terminating step the reward is **only** the terminal
term: `+10` if the lap was completed (`n_gates_passed == len(gate_sequence)`), `-10` otherwise.
Truncation gets no terminal term (progress and the omega penalty still apply).

`gate_bonus` (default 0.0, i.e. off = the reward of the paper) adds `gate_bonus` per gate passed
during the step, on non-terminating steps only. Passing the last gate terminates the episode, so
that pass is paid by `R_SUCCESS` instead. `crash_penalty` (default 10 = `-R_FAIL`, the value of
the paper) is the magnitude of the terminal penalty for a crash.

### Initial state (phase 1c)

`init_mode="nominal"` (default) is the behaviour of phase 1b: every episode starts on the take-off
pad. `init_mode="segments"` keeps the nominal start with probability `p_nominal` and otherwise
spawns the drone along the track, as Song et al. 2023 do: segment `i` is drawn uniformly from the
four segments (start -> gate_sequence[0], ..., gate_sequence[2] -> gate_sequence[3]), the position
is a base point on that segment plus `U(-0.15, 0.15)` m per axis with `z >= 0.2` m, and the drone
hovers (at rest, level, yaw of the nominal start). `spawn_mode` picks the base point: `"mid"`
(default) the segment midpoint, `"uniform"` a point `a + u*(b-a)` with `u ~ U(0.3, 0.7)`. `n_gates_passed` is set to `i`, so reward, observation
and lap completion all refer to gate `gate_sequence[i]`. A sample closer than 0.25 m to a gate's
collision geometry or to an obstacle is rejected and redrawn. See `SegmentSpawner` for the sampler
and `set_spawn_state` for the fields that are written (and for `takeoff_pos`, which is not).

Autoreset happens *inside* `step`, so a world that ended in the previous step is already back at
the nominal start when `step` returns; the spawn is written on top of that fresh state and the
observation is rebuilt from it. `info["start_segment"]` reports, per world, `-1` for a nominal
start and `i` for segment `i`, which is what splits the training metrics by start type.

Two upstream details force this shape:

* disabled drones are warped to `pos = (-1,-1,-1)` before the observation is built
  (`race_core.py:557`), so `p_k` is meaningless on a terminating step;
* autoreset runs *inside* `step`, before the reward (`race_core.py:563-574`), so for a world that
  terminated in the previous step the returned observation is already the fresh episode. Those
  "dummy" transitions (gymnasium `AutoresetMode.NEXT_STEP`) get reward exactly 0 and a zeroed
  last action, and `info["dummy"]` marks them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax
import jax.numpy as jp
import numpy as np
from gymnasium import spaces
from gymnasium.vector import VectorWrapper
from gymnasium.vector.utils import batch_space
from gymnasium.wrappers.vector import JaxToNumpy as VecJaxToNumpy
from jax import Array

from lsy_drone_racing.envs.drone_race import VecDroneRaceEnv
from lsy_drone_racing.envs.race_core import build_action_space
from lsy_drone_racing.utils import load_config

PROJECT_DIR = Path(__file__).resolve().parents[1]
CONFIG = "att_level0.toml"

ACT_DIM = 3  # [roll, pitch, thrust], yaw is always 0
OBS_DIM = 41
N_GATE_SLOTS = 2  # how many upcoming gates are in the observation
RP_LIMIT = 0.5  # rad; roll/pitch command limit, as in the attitude MPC

# Observation normalisation (fixed constants, never estimated from data)
POS_SCALE = 3.0  # pos_limit_high = [3, 3, 2.5]
VEL_SCALE = 5.0  # m/s
ANG_VEL_SCALE = 10.0  # rad/s
DPOS_SCALE = 3.0  # relative vectors to gates/obstacles

# Reward
OMEGA_COEF = 0.01
R_SUCCESS = 10.0
R_FAIL = -10.0

# Termination cause reported per world in `info["cause"]`, for the training-time statistics.
CAUSE_NONE, CAUSE_SUCCESS, CAUSE_GATE, CAUSE_OBSTACLE, CAUSE_FLOOR, CAUSE_OOB = range(6)
CAUSE_NAMES = {
    CAUSE_NONE: "none",
    CAUSE_SUCCESS: "success",
    CAUSE_GATE: "gate",
    CAUSE_OBSTACLE: "obstacle",
    CAUSE_FLOOR: "floor",
    CAUSE_OOB: "out_of_bounds",
}
PAD_HALF_WIDTH = 0.02  # race_core.py:859-861, the take-off pad exemption of the floor limit


def classify_termination(
    p_end: np.ndarray,
    terminated: np.ndarray,
    n_passed_now: np.ndarray,
    n_passes: int,
    pos_low: np.ndarray,
    pos_high: np.ndarray,
    takeoff_xy: np.ndarray,
    gates_pos: np.ndarray,
    obstacles_pos: np.ndarray,
) -> np.ndarray:
    """Per-world termination cause (`CAUSE_*`) for the training statistics.

    `success` is exact (`n_gates_passed >= n_passes`). The rest is a **heuristic**: the env warps a
    disabled drone to `(-1,-1,-1)` before the observation is built (`race_core.py:557`), so the
    position at which the episode ended is not observable any more and `p_end` is the pre-step
    position advanced by one step of its velocity. Limits first (`floor`, `out_of_bounds`), then
    `gate` vs `obstacle` by whichever object is closer. The eval (`common.diagnose_termination`)
    replays the step and is authoritative; these fractions are only a training-time signal.
    """
    cause = np.full(terminated.shape, CAUSE_NONE, dtype=np.int8)
    if not terminated.any():
        return cause
    success = terminated & (np.asarray(n_passed_now) >= n_passes)
    cause[success] = CAUSE_SUCCESS
    crashed = terminated & ~success
    if not crashed.any():
        return cause
    off_pad = np.any(np.abs(p_end[:, :2] - takeoff_xy) > PAD_HALF_WIDTH, axis=-1)
    floor = (p_end[:, 2] < pos_low[2]) & off_pad
    oob = np.any(p_end > pos_high, axis=-1)
    oob |= np.any(p_end[:, :2] < pos_low[:2], axis=-1) & off_pad
    d_gate = np.linalg.norm(p_end[:, None, :] - gates_pos[None], axis=-1).min(axis=-1)
    d_obst = np.linalg.norm(
        p_end[:, None, :2] - obstacles_pos[None, :, :2], axis=-1
    ).min(axis=-1)
    collision = np.where(d_gate <= d_obst, CAUSE_GATE, CAUSE_OBSTACLE)
    cause[crashed] = np.where(
        floor[crashed], CAUSE_FLOOR, np.where(oob[crashed], CAUSE_OOB, collision[crashed])
    )
    return cause


def attitude_limits(config: Any) -> tuple[np.ndarray, np.ndarray]:
    """Low/high of the 4D attitude action space of the configured drone."""
    space = build_action_space("attitude", config.sim.drone, config.sim.dynamics)
    return np.asarray(space.low, dtype=np.float32), np.asarray(space.high, dtype=np.float32)


def load_rl_config(name: str = CONFIG) -> Any:
    """Load a project config by bare name (looked up in `project/config/`)."""
    path = Path(name)
    if not path.is_absolute() and not path.exists():
        path = PROJECT_DIR / "config" / path
    return load_config(path)


def map_action(action: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """`[-1,1]^3` -> `[roll, pitch, yaw=0, thrust]`. Out-of-range actions are clipped first."""
    a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
    t_min, t_max = float(low[3]), float(high[3])
    cmd = np.zeros((*a.shape[:-1], 4), dtype=np.float32)
    cmd[..., 0] = RP_LIMIT * a[..., 0]
    cmd[..., 1] = RP_LIMIT * a[..., 1]
    cmd[..., 3] = t_min + 0.5 * (a[..., 2] + 1.0) * (t_max - t_min)
    return cmd


def unmap_action(cmd: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Inverse of `map_action` (used to put the *applied* command into the observation)."""
    c = np.asarray(cmd, dtype=np.float32)
    t_min, t_max = float(low[3]), float(high[3])
    a = np.stack(
        [
            c[..., 0] / RP_LIMIT,
            c[..., 1] / RP_LIMIT,
            2.0 * (c[..., 3] - t_min) / (t_max - t_min) - 1.0,
        ],
        axis=-1,
    )
    return np.clip(a, -1.0, 1.0)


# region spawn along the track (phase 1c)

INIT_MODES = ("nominal", "segments")
SPAWN_MODES = ("mid", "uniform")
N_SEGMENTS = 4  # start->seq[0], seq[0]->seq[1], seq[1]->seq[2], seq[2]->seq[3]
SPAWN_U_RANGE = (0.3, 0.7)  # spawn_mode="uniform": base point = a + u*(b-a), u ~ U(*SPAWN_U_RANGE)
SPAWN_JITTER = 0.15  # m; U(-SPAWN_JITTER, SPAWN_JITTER) per axis around the base point
SPAWN_Z_MIN = 0.2  # m; a spawn is never put lower than this
SPAWN_CLEARANCE = 0.25  # m; a spawn closer than this to an obstacle or a gate frame is resampled
SPAWN_MAX_TRIES = 200

# Gate collision geometry in the gate's LOCAL frame, read off `envs/assets/gate.xml`: the four
# `col_*` boxes (the frame bars the drone can hit) and `gate_stand` (the post below the gate, also
# `contype=1`). The textured panels and the ropes have `contype=0` and cannot be hit.
# Each entry is (centre, half extent); local x is the pass direction, so the bars are 0.01 m thick.
GATE_BOXES = (
    ((0.0, 0.00, 0.28), (0.01, 0.36, 0.08)),  # col_top
    ((0.0, 0.00, -0.28), (0.01, 0.36, 0.08)),  # col_bottom
    ((0.0, -0.28, 0.00), (0.01, 0.08, 0.36)),  # col_left
    ((0.0, 0.28, 0.00), (0.01, 0.08, 0.36)),  # col_right
    ((0.0, 0.00, -0.86), (0.05, 0.05, 0.50)),  # gate_stand
)
# Obstacle (`envs/assets/obstacle.xml`): a capsule of radius 0.015 whose axis runs from the body
# origin (= `obstacles_pos`, 1.55 m) down to 1.6 m below it.
OBSTACLE_RADIUS = 0.015
OBSTACLE_LENGTH = 1.6


def quat_to_matrix_np(quat: np.ndarray) -> np.ndarray:
    """Rotation matrices (..., 3, 3) from xyzw quaternions, in numpy.

    The same formula as `_quat_to_matrix` (a test asserts the two agree); numpy because the spawn
    rejection runs per sample outside any jit boundary.
    """
    q = np.asarray(quat, dtype=np.float64)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz, wx, wy, wz = x * y, x * z, y * z, w * x, w * y, w * z
    rot = np.stack(
        [
            1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy),
            2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx),
            2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy),
        ],
        axis=-1,
    )
    return rot.reshape(*q.shape[:-1], 3, 3)


def gate_frame_distance(p: np.ndarray, gates_pos: np.ndarray, gates_quat: np.ndarray) -> np.ndarray:
    """Distance from one point to the collision geometry of each gate, shape (n_gates,).

    Exact for the boxes of `GATE_BOXES`: the point is rotated into the gate frame and the distance
    to an axis-aligned box is `||max(|d| - half, 0)||`.
    """
    rot = quat_to_matrix_np(gates_quat)  # (n_gates, 3, 3)
    delta = np.asarray(p, dtype=np.float64) - np.asarray(gates_pos, dtype=np.float64)
    local = np.einsum("gji,gj->gi", rot, delta)  # R^T @ (p - gate)
    dists = [
        np.linalg.norm(np.maximum(np.abs(local - np.asarray(c)) - np.asarray(h), 0.0), axis=-1)
        for c, h in GATE_BOXES
    ]
    return np.min(np.stack(dists, axis=-1), axis=-1)


def obstacle_distance(p: np.ndarray, obstacles_pos: np.ndarray) -> np.ndarray:
    """Distance from one point to each obstacle pole (a vertical capsule), shape (n_obstacles,)."""
    p = np.asarray(p, dtype=np.float64)
    top = np.asarray(obstacles_pos, dtype=np.float64)
    d_xy = np.linalg.norm(p[:2] - top[:, :2], axis=-1)
    z_on_axis = np.clip(p[2], top[:, 2] - OBSTACLE_LENGTH, top[:, 2])
    return np.maximum(np.hypot(d_xy, z_on_axis - p[2]) - OBSTACLE_RADIUS, 0.0)


def spawn_clearance(
    p: np.ndarray, gates_pos: np.ndarray, gates_quat: np.ndarray, obstacles_pos: np.ndarray
) -> float:
    """Distance from a candidate spawn to the nearest gate frame or obstacle."""
    return float(
        min(
            gate_frame_distance(p, gates_pos, gates_quat).min(),
            obstacle_distance(p, obstacles_pos).min(),
        )
    )


def segment_endpoints(
    start_pos: np.ndarray, gates_pos: np.ndarray, sequence: np.ndarray, n_segments: int = N_SEGMENTS
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Endpoints of the track segments: segment `i` ends at the target gate of step `i`.

    Segment 0 runs from the nominal start to `gate_sequence[0]`, segment `i > 0` from
    `gate_sequence[i-1]` to `gate_sequence[i]`. A drone spawned in segment `i` therefore has
    `n_gates_passed = i` and is flying towards the same gate as a drone that got there on its own.
    """
    n = min(int(n_segments), len(sequence))
    points = [np.asarray(start_pos, dtype=np.float64).reshape(3)]
    points += [np.asarray(gates_pos[int(sequence[k])], dtype=np.float64).reshape(3) for k in range(n)]
    return [(points[i], points[i + 1]) for i in range(n)]


def set_spawn_state(
    data: Any,
    worlds: np.ndarray,
    positions: np.ndarray,
    n_passed: np.ndarray,
    quat: np.ndarray,
    sensor_range: float,
) -> Any:
    """Return `data` with the drone of each world in `worlds` placed at a hover spawn.

    Writes everything that a fresh reset would have derived from the start position and that the
    step function reads afterwards:

    * `sim_data.states.pos/vel/quat/ang_vel`: at the spawn, at rest (hover), attitude `quat`;
    * `n_gates_passed`: the segment index, so the reward, the observation's gate slots and the
      lap-completion test all refer to gate `gate_sequence[i]`;
    * `last_drone_pos`: the spawn. Otherwise `race_core._update_target_gates` would test the
      segment from the nominal start to the spawn for a crossing on the first step and could count
      a gate that was never flown through;
    * `gates_visited` / `obstacles_visited`: recomputed at the spawn with `sensor_range`, exactly as
      `race_core._reset_env_data` does, so the sensor part of the observation is consistent.

    `takeoff_pos` is deliberately NOT moved. It stays the take-off pad of the nominal start, the
    only place where `race_core._disabled_drones` waives the floor limit, so a spawned drone
    crashes on the floor like any drone in mid-flight.
    """
    worlds = np.asarray(worlds, dtype=np.int64).reshape(-1)
    if worlds.size == 0:
        return data
    states = data.sim_data.states
    pos = np.asarray(states.pos).copy()
    vel = np.asarray(states.vel).copy()
    quat_all = np.asarray(states.quat).copy()
    ang_vel = np.asarray(states.ang_vel).copy()
    gates_passed = np.asarray(data.n_gates_passed).copy()
    last_pos = np.asarray(data.last_drone_pos).copy()
    pos[worlds, 0] = positions
    vel[worlds, 0] = 0.0
    ang_vel[worlds, 0] = 0.0
    quat_all[worlds, 0] = quat
    gates_passed[worlds, 0] = n_passed
    last_pos[worlds, 0] = positions
    # sensor flags at the new position, as race_core._reset_env_data computes them at a reset
    gates_visited = np.asarray(data.gates_visited).copy()
    obstacles_visited = np.asarray(data.obstacles_visited).copy()
    d_gates = pos[worlds, :, None, :2] - np.asarray(data.gates_pos)[worlds, None, :, :2]
    d_obst = pos[worlds, :, None, :2] - np.asarray(data.obstacles_pos)[worlds, None, :, :2]
    gates_visited[worlds] = np.linalg.norm(d_gates, axis=-1) < sensor_range
    obstacles_visited[worlds] = np.linalg.norm(d_obst, axis=-1) < sensor_range
    sim_data = data.sim_data.replace(
        states=states.replace(pos=pos, vel=vel, quat=quat_all, ang_vel=ang_vel)
    )
    return data.replace(
        sim_data=sim_data,
        n_gates_passed=gates_passed,
        last_drone_pos=last_pos,
        gates_visited=gates_visited,
        obstacles_visited=obstacles_visited,
    )


def spawn_single_env(
    env: Any, position: np.ndarray, segment: int, quat: np.ndarray, sensor_range: float
) -> dict[str, np.ndarray]:
    """Place the drone of a SINGLE-world racing env at a spawn and return the new observation.

    For the deterministic spawn evaluation: `common.run_episode` resets the env itself, so this is
    called through its `after_reset` hook, right after the reset and before the controller sees the
    first observation. The observation is rebuilt with the env's own `race_core.obs`, so it is the
    observation the policy would have got had the env started there.
    """
    from lsy_drone_racing.envs.race_core import obs as core_obs

    core = env.unwrapped
    core.data = set_spawn_state(
        core.data,
        np.array([0]),
        np.asarray(position, dtype=np.float64)[None],
        np.array([int(segment)]),
        quat,
        sensor_range,
    )
    return {k: np.asarray(v)[0, 0] for k, v in core_obs(core.data).items()}


class SegmentSpawner:
    """Draws hover spawns along the track, with rejection sampling against gates and obstacles.

    One spawn: pick segment `i` uniformly, take a base point on it, add `U(-0.15, 0.15)` m per
    axis, raise z to at least `SPAWN_Z_MIN`, and resample while the point is closer than
    `SPAWN_CLEARANCE` to a gate frame or an obstacle. `spawn_mode` chooses the base point:

    * `"mid"` (default, the phase-1c grid G6-G8): always the segment midpoint;
    * `"uniform"`: `a + u * (b - a)` with `u ~ U(0.3, 0.7)`, i.e. the base point slides along the
      middle 40% of the segment.

    DEVIATION of `"mid"`, forced by the track (see `project/README.md`, phase 1c): on the level-0
    track the midpoint of segment 1 (gate_sequence[0] -> gate_sequence[1]) lies 0.013 m from the
    collision frame of gate 1, and `U(-0.15, 0.15)` per axis cannot reach 0.25 m of clearance from
    there (measured maximum over 20 000 draws: 0.182 m). When `max_tries` draws all fail, the
    sampler returns the ROOMIEST of them instead of resampling forever or spawning on top of the
    frame. For that segment the `"mid"` distribution is thus "best of `max_tries`", not the plain
    midpoint + jitter; `n_exhausted` counts how often this happened. `"uniform"` was added to
    remove that deviation: there the rejection rule is satisfiable on every segment.
    """

    def __init__(
        self,
        segments: list[tuple[np.ndarray, np.ndarray]],
        gates_pos: np.ndarray,
        gates_quat: np.ndarray,
        obstacles_pos: np.ndarray,
        seed: int = 0,
        spawn_mode: str = "mid",
        jitter: float = SPAWN_JITTER,
        z_min: float = SPAWN_Z_MIN,
        clearance: float = SPAWN_CLEARANCE,
        max_tries: int = SPAWN_MAX_TRIES,
        u_range: tuple[float, float] = SPAWN_U_RANGE,
    ):
        """Store the track geometry and seed the sampler."""
        if spawn_mode not in SPAWN_MODES:
            raise ValueError(f"spawn_mode must be one of {SPAWN_MODES}, got {spawn_mode!r}")
        self.segments = segments
        self.spawn_mode = spawn_mode
        self.u_range = (float(u_range[0]), float(u_range[1]))
        self.midpoints = [0.5 * (a + b) for a, b in segments]
        self.gates_pos = np.asarray(gates_pos, dtype=np.float64)
        self.gates_quat = np.asarray(gates_quat, dtype=np.float64)
        self.obstacles_pos = np.asarray(obstacles_pos, dtype=np.float64)
        self.jitter, self.z_min, self.clearance = float(jitter), float(z_min), float(clearance)
        self.max_tries = int(max_tries)
        self.rng = np.random.default_rng(seed)
        self.n_rejected = 0  # samples thrown away, for the record
        self.n_exhausted = 0  # spawns that fell back on the (clamped) midpoint

    @property
    def n_segments(self) -> int:
        """How many segments the sampler draws from."""
        return len(self.segments)

    def clearance_of(self, p: np.ndarray) -> float:
        """Distance from `p` to the nearest gate frame or obstacle."""
        return spawn_clearance(p, self.gates_pos, self.gates_quat, self.obstacles_pos)

    def base_point(self, segment: int) -> np.ndarray:
        """The point the jitter is added to: the midpoint, or `a + u*(b-a)` in `"uniform"` mode.

        In `"uniform"` mode this consumes one random number, so the two modes do not share a
        random stream and `"mid"` reproduces the G6-G8 runs exactly.
        """
        if self.spawn_mode == "mid":
            return self.midpoints[int(segment)]
        a, b = self.segments[int(segment)]
        return a + self.rng.uniform(*self.u_range) * (b - a)

    def sample(self, segment: int) -> np.ndarray:
        """One accepted spawn position in `segment` (roomiest draw if none is accepted)."""
        best, best_clearance = None, -np.inf
        for _ in range(self.max_tries):
            p = self.base_point(segment) + self.rng.uniform(-self.jitter, self.jitter, size=3)
            p[2] = max(p[2], self.z_min)
            c = self.clearance_of(p)
            if c >= self.clearance:
                return p
            self.n_rejected += 1
            if c > best_clearance:
                best, best_clearance = p, c
        self.n_exhausted += 1
        return best if best is not None else self.base_point(segment)

    def draw(self, n: int, p_nominal: float) -> np.ndarray:
        """`n` segment indices, `-1` meaning "keep the nominal start" (probability `p_nominal`)."""
        seg = self.rng.integers(0, self.n_segments, size=n)
        return np.where(self.rng.random(n) < p_nominal, -1, seg).astype(np.int64)


# region jax observation/reward kernels


@jax.jit
def _quat_to_matrix(quat: Array) -> Array:
    """Rotation matrix (row-major, (..., 9)) from an xyzw quaternion."""
    x, y, z, w = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz, wx, wy, wz = x * y, x * z, y * z, w * x, w * y, w * z
    return jp.stack(
        [
            1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy),
            2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx),
            2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy),
        ],
        axis=-1,
    )


@jax.jit
def _gate_normals(gates_quat: Array) -> Array:
    """Each gate's local x-axis in world coordinates, shape (..., n_gates, 3)."""
    rot = _quat_to_matrix(gates_quat)  # (..., n_gates, 9)
    return rot[..., jp.array([0, 3, 6])]  # first column = R @ [1,0,0]


@jax.jit
def build_obs(obs: dict[str, Array], last_action: Array) -> Array:
    """Flat float32 observation from the env's dict observation. See the module docstring."""
    pos, quat, vel, ang_vel = obs["pos"], obs["quat"], obs["vel"], obs["ang_vel"]
    n_passed = obs["n_gates_passed"]  # (N,)
    sequence = obs["gate_sequence"]  # (N, n_passes)
    direction = obs["gate_sequence_direction"]  # (N, n_passes)
    gates_pos, gates_quat = obs["gates_pos"], obs["gates_quat"]  # (N, n_gates, 3/4)
    n_passes = sequence.shape[-1]
    worlds = jp.arange(pos.shape[0])

    normals = _gate_normals(gates_quat)  # (N, n_gates, 3)
    gate_feats = []
    for slot in range(N_GATE_SLOTS):
        step = jp.clip(n_passed + slot, 0, n_passes - 1)  # clamp past the end of the sequence
        gate_id = sequence[worlds, step]
        sign = jp.where(direction[worlds, step] < 0, -1.0, 1.0)[:, None]
        gate_feats.append((gates_pos[worlds, gate_id] - pos) / DPOS_SCALE)
        gate_feats.append(sign * normals[worlds, gate_id])

    d_obstacles = (obs["obstacles_pos"][..., :2] - pos[:, None, :2]) / DPOS_SCALE
    flat = jp.concatenate(
        [
            pos / POS_SCALE,
            vel / VEL_SCALE,
            _quat_to_matrix(quat),
            ang_vel / ANG_VEL_SCALE,
            *gate_feats,
            d_obstacles.reshape(pos.shape[0], -1),
            last_action,
        ],
        axis=-1,
    )
    return flat.astype(jp.float32)


@jax.jit
def target_gate_pos(gates_pos: Array, sequence: Array, direction: Array, n_passed: Array) -> Array:
    """Centre of the current target gate, (N, 3). `sequence`/`direction` are the 1D config arrays."""
    step = jp.clip(n_passed, 0, sequence.shape[0] - 1)
    gate_id = sequence[step]
    return gates_pos[jp.arange(gates_pos.shape[0]), gate_id]


@jax.jit
def gate_progress_reward(
    p_prev: Array,
    p_now: Array,
    g_prev: Array,
    ang_vel: Array,
    terminated: Array,
    n_passed_now: Array,
    n_passes: Array,
    dummy: Array,
    n_gates_gained: Array | float = 0.0,
    gate_bonus: Array | float = 0.0,
    crash_penalty: Array | float = -R_FAIL,
) -> Array:
    """The reward of the module docstring. All arrays are (N,) or (N, 3).

    `crash_penalty` is the MAGNITUDE of the terminal penalty for a crash; the default reproduces
    `R_FAIL = -10`, the value of the paper.
    """
    progress = jp.linalg.norm(g_prev - p_prev, axis=-1) - jp.linalg.norm(g_prev - p_now, axis=-1)
    shaped = progress - OMEGA_COEF * jp.linalg.norm(ang_vel, axis=-1)
    shaped = shaped + gate_bonus * n_gates_gained
    success = terminated & (n_passed_now >= n_passes)
    terminal = jp.where(success, R_SUCCESS, -crash_penalty)
    reward = jp.where(terminated, terminal, shaped)
    return jp.where(dummy, 0.0, reward).astype(jp.float32)  # autoreset dummy transition


def obs_from_single(obs: dict[str, Any], last_action: np.ndarray) -> np.ndarray:
    """Build the flat observation from an UNBATCHED dict observation (the single-env eval).

    Uses exactly the same `build_obs` as training, by adding and removing a batch axis, so the
    policy cannot see a different observation in eval than in training.
    """
    batched = {k: jp.asarray(v)[None] for k, v in obs.items()}
    flat = build_obs(batched, jp.asarray(last_action, dtype=jp.float32)[None])
    return np.asarray(flat[0], dtype=np.float32)


class GateProgressRaceEnv(VecDroneRaceEnv):
    """`VecDroneRaceEnv` with a flat observation and the gate-progress reward.

    The action space stays the native 4D attitude command, so `VecThrustDegradeDelay` can sit on
    top of it with exactly the semantics of `project/wrapper.py`. `VecAttitudeAction` turns the
    policy's 3 values into that command.
    """

    def __init__(
        self,
        num_envs: int,
        config: Any | str = CONFIG,
        seed: int = 0,
        gate_bonus: float = 0.0,
        init_mode: str = "nominal",
        p_nominal: float = 1.0,
        crash_penalty: float = -R_FAIL,
        spawn_mode: str = "mid",
        **kwargs: Any,
    ):
        """Create the env from a project config (default `project/config/att_level0.toml`).

        `init_mode="segments"` spawns a fraction `1 - p_nominal` of the episodes along the track
        (see `SegmentSpawner` and `set_spawn_state`); `"nominal"`, the default, is the behaviour of
        phase 1b. `crash_penalty` is the magnitude of the terminal penalty for a crash.
        """
        if init_mode not in INIT_MODES:
            raise ValueError(f"init_mode must be one of {INIT_MODES}, got {init_mode!r}")
        if spawn_mode not in SPAWN_MODES:
            raise ValueError(f"spawn_mode must be one of {SPAWN_MODES}, got {spawn_mode!r}")
        cfg = load_rl_config(config) if isinstance(config, str) else config
        if cfg.env.control_mode != "attitude":
            raise ValueError(f"expected control_mode='attitude', got {cfg.env.control_mode!r}")
        super().__init__(
            num_envs=num_envs,
            freq=cfg.env.freq,
            sim_config=cfg.sim,
            sensor_range=cfg.env.sensor_range,
            control_mode=cfg.env.control_mode,
            track=cfg.env.track,
            disturbances=cfg.env.get("disturbances"),
            randomizations=cfg.env.get("randomizations"),
            seed=seed,
            max_episode_steps=kwargs.pop("max_episode_steps", 1500),
            device=kwargs.pop("device", "cpu"),
        )
        self.config = cfg
        self.att_low, self.att_high = attitude_limits(cfg)
        self.n_passes = int(self.data.gate_sequence.shape[0])
        self.single_observation_space = spaces.Box(-np.inf, np.inf, shape=(OBS_DIM,), dtype=np.float32)
        self.observation_space = batch_space(self.single_observation_space, num_envs)
        self.single_action_space = spaces.Box(self.att_low, self.att_high, dtype=np.float32)
        self.action_space = batch_space(self.single_action_space, num_envs)
        self._last_action = jp.zeros((num_envs, ACT_DIM), dtype=jp.float32)
        self._policy_action: np.ndarray | None = None
        self.gate_bonus = float(gate_bonus)
        self.crash_penalty = float(crash_penalty)
        self.dt = 1.0 / float(cfg.env.freq)
        # static track geometry and limits, as numpy, for `classify_termination`
        self._gates_pos = np.asarray(self.data.gates_pos[0], dtype=np.float64)
        self._obstacles_pos = np.asarray(self.data.obstacles_pos[0], dtype=np.float64)
        self._pos_low = np.asarray(self.data.pos_limit_low, dtype=np.float64).reshape(-1)[:3]
        self._pos_high = np.asarray(self.data.pos_limit_high, dtype=np.float64).reshape(-1)[:3]
        # `data.takeoff_pos` is all zeros until the first reset (`race_core.EnvData.create`), so
        # the pad of `classify_termination` comes from the config, not from the env data.
        self._takeoff_xy = np.asarray(
            [d["pos"] for d in cfg.env.track.drones], dtype=np.float64
        )[:, :2]
        # spawn along the track (phase 1c). `p_nominal` is meaningless in "nominal" mode: no
        # episode is ever moved there, so it is pinned to 1.0 to keep the record honest.
        self.init_mode = init_mode
        self.p_nominal = 1.0 if init_mode == "nominal" else float(p_nominal)
        self.sensor_range = float(cfg.env.sensor_range)
        self._start_pos = np.asarray(cfg.env.track.drones[0]["pos"], dtype=np.float64)
        # Hover attitude of a spawn: level, with the yaw of the nominal start (xyzw quaternion).
        start_yaw = float(np.asarray(cfg.env.track.drones[0]["rpy"], dtype=np.float64)[2])
        self._start_quat = np.array(
            [0.0, 0.0, np.sin(0.5 * start_yaw), np.cos(0.5 * start_yaw)], dtype=np.float64
        )
        self.spawner = SegmentSpawner(
            segment_endpoints(
                self._start_pos,
                np.asarray(self.data.gates_pos[0], dtype=np.float64),
                np.asarray(self.data.gate_sequence, dtype=np.int64).reshape(-1),
            ),
            np.asarray(self.data.gates_pos[0], dtype=np.float64),
            np.asarray(self.data.gates_quat[0], dtype=np.float64),
            np.asarray(self.data.obstacles_pos[0], dtype=np.float64),
            seed=seed,
            spawn_mode=spawn_mode,
        )
        # -1 = the nominal start, i >= 0 = segment i; per world, for the training statistics
        self._start_segment = np.full(num_envs, -1, dtype=np.int64)

    def set_policy_action(self, action: np.ndarray) -> None:
        """Record the RAW policy action (`[-1,1]^ACT_DIM`) that produced the next command.

        `VecAttitudeAction` calls this before mapping; the value lands in the observation unchanged
        except for the clip, so the policy cannot read the perturbation off its own last action.
        """
        self._policy_action = np.clip(
            np.asarray(action, dtype=np.float32), -1.0, 1.0
        ).reshape(self.num_envs, ACT_DIM)

    def dict_obs(self) -> dict[str, Array]:
        """The upstream dict observation for the current state, batched as (N, ...).

        Same values `step`/`reset` build the flat observation from; used by the tests that compare
        the training observation with the single-env eval observation.
        """
        from lsy_drone_racing.envs.race_core import obs as core_obs

        return {k: v[:, 0] for k, v in core_obs(self.data).items()}

    def reset(self, seed: int | None = None, options: dict | None = None) -> tuple[Array, dict]:
        """Reset all worlds and return the flat observation."""
        obs, info = super().reset(seed=seed, options=options)
        self._last_action = jp.zeros_like(self._last_action)
        self._policy_action = None
        if self._respawn(np.ones(self.num_envs, dtype=bool)):
            obs = self.dict_obs()
        return build_obs(obs, self._last_action), info

    def step(self, action: Array) -> tuple[Array, Array, Array, Array, dict]:
        """Step every world with a 4D attitude command and return the gate-progress reward."""
        data = self.data  # state at the START of the step
        dummy = data.marked_for_reset  # (N,) worlds that autoreset inside this step
        p_prev = data.sim_data.states.pos[:, 0]
        v_prev = data.sim_data.states.vel[:, 0]
        n_passed_prev = data.n_gates_passed[:, 0]
        g_prev = target_gate_pos(
            data.gates_pos, data.gate_sequence, data.gate_sequence_direction, n_passed_prev
        )
        obs, _, terminated, truncated, info = super().step(action)
        # The last action in the observation is the RAW policy action when one was handed down by
        # `VecAttitudeAction`; stepping this env directly with a 4D command falls back to the
        # inverse mapping of that command (used by the tests and by any non-policy caller).
        if self._policy_action is not None:
            last_action = self._policy_action
        else:
            last_action = unmap_action(np.asarray(action), self.att_low, self.att_high)
        self._last_action = jp.where(dummy[:, None], 0.0, jp.asarray(last_action))
        n_gained = jp.where(dummy, 0, obs["n_gates_passed"] - n_passed_prev)
        reward = gate_progress_reward(
            p_prev,
            obs["pos"],
            g_prev,
            obs["ang_vel"],
            terminated,
            obs["n_gates_passed"],
            self.n_passes,
            dummy,
            n_gained,
            self.gate_bonus,
            self.crash_penalty,
        )
        cause = self._causes(p_prev, v_prev, terminated, obs["n_gates_passed"])
        # Worlds that autoreset inside this step are back at the nominal start; move those that
        # the init mode wants along the track and rebuild the observation from the new state. The
        # reward of a dummy transition is 0 by construction, so it is unaffected.
        if self._respawn(np.asarray(dummy, dtype=bool)):
            obs = self.dict_obs()
        info = {
            **info,
            "dummy": dummy,
            "n_gates_passed": obs["n_gates_passed"],
            "cause": cause,
            "start_segment": self._start_segment.copy(),
        }
        return build_obs(obs, self._last_action), reward, terminated, truncated, info

    def _respawn(self, mask: np.ndarray) -> bool:
        """Draw a start for every world in `mask` and write the segment spawns into `self.data`.

        Returns True when at least one world was moved, i.e. when the caller has to rebuild the
        observation. In `"nominal"` mode nothing is ever moved and this is a no-op.
        """
        worlds = np.flatnonzero(np.asarray(mask, dtype=bool))
        if worlds.size == 0:
            return False
        if self.init_mode == "nominal":
            self._start_segment[worlds] = -1
            return False
        segments = self.spawner.draw(worlds.size, self.p_nominal)
        self._start_segment[worlds] = segments
        moved = worlds[segments >= 0]
        if moved.size == 0:
            return False
        positions = np.stack([self.spawner.sample(int(i)) for i in segments[segments >= 0]])
        self.data = set_spawn_state(
            self.data,
            moved,
            positions,
            segments[segments >= 0],
            self._start_quat,
            self.sensor_range,
        )
        return True

    @property
    def start_segment(self) -> np.ndarray:
        """Per world: -1 if the running episode started at the nominal start, else its segment."""
        return self._start_segment.copy()

    def _causes(
        self, p_prev: Array, v_prev: Array, terminated: Array, n_passed_now: Array
    ) -> np.ndarray:
        """Termination cause per world; only converts jax -> numpy when a world terminated."""
        term = np.asarray(terminated, dtype=bool)
        if not term.any():
            return np.full(term.shape, CAUSE_NONE, dtype=np.int8)
        p_end = np.asarray(p_prev, dtype=np.float64) + self.dt * np.asarray(
            v_prev, dtype=np.float64
        )
        return classify_termination(
            p_end,
            term,
            np.asarray(n_passed_now),
            self.n_passes,
            self._pos_low,
            self._pos_high,
            self._takeoff_xy,
            self._gates_pos,
            self._obstacles_pos,
        )


class VecAttitudeAction(VectorWrapper):
    """Expose a `[-1,1]^3` action space and map it to `[roll, pitch, yaw=0, thrust]`."""

    def __init__(self, env: Any):
        """Wrap a vector env whose action space is the 4D attitude command."""
        super().__init__(env)
        low = np.asarray(env.single_action_space.low, dtype=np.float32)
        high = np.asarray(env.single_action_space.high, dtype=np.float32)
        if low.shape != (4,):
            raise ValueError(f"expected a 4-element attitude action space, got {low.shape}")
        self.att_low, self.att_high = low, high
        self.single_action_space = spaces.Box(-1.0, 1.0, shape=(ACT_DIM,), dtype=np.float32)
        self.action_space = batch_space(self.single_action_space, self.num_envs)

    def step(self, actions: np.ndarray) -> tuple[Any, Any, Any, Any, dict]:
        """Record the raw policy action, map it, and step the wrapped env."""
        setter = getattr(self.env.unwrapped, "set_policy_action", None)
        if setter is not None:
            setter(actions)
        return self.env.step(map_action(actions, self.att_low, self.att_high))


def make_train_env(
    num_envs: int,
    config: str = CONFIG,
    seed: int = 0,
    perturb: dict[str, Any] | None = None,
    device: str = "cpu",
    gate_bonus: float = 0.0,
    init_mode: str = "nominal",
    p_nominal: float = 1.0,
    crash_penalty: float = -R_FAIL,
    spawn_mode: str = "mid",
) -> Any:
    """Build the full training stack. `perturb=None` (phase 1) leaves the command untouched."""
    env: Any = GateProgressRaceEnv(
        num_envs,
        config=config,
        seed=seed,
        device=device,
        gate_bonus=gate_bonus,
        init_mode=init_mode,
        p_nominal=p_nominal,
        crash_penalty=crash_penalty,
        spawn_mode=spawn_mode,
    )
    env = VecJaxToNumpy(env)
    if perturb is not None:
        from rl.vec_perturb import VecThrustDegradeDelay

        env = VecThrustDegradeDelay(env, **perturb)
    return VecAttitudeAction(env)
