"""Evaluate a PPO checkpoint with the SAME single-env pipeline as the MPC evaluations.

Uses `common.make_env` / `common.run_episode` (so: `DroneRaceEnv` via `gymnasium.make`, seeds
passed to `env.reset(seed=...)`, success = `n_gates_passed == 5`, lap time = `steps / 50`, failure
cause from the replay diagnosis) and writes `episodes.csv` with the field list of
`run_eval.FIELDS`, plus `summary.csv` from `run_eval.summarize`.

The single env is bit-identical to `VecDroneRaceEnv` with `num_envs=1` for the same seed and
actions (verified: max |dpos| = 0 over 60 steps); it only differs in `autoreset=False` and in the
array shapes. So a policy trained on the vector env can be evaluated here directly.

Usage:
    cd project
    env -u PYTHONPATH pixi run -e tests --frozen python -m rl.eval_policy \
        --ckpt=results/ppo_<ts>/ckpt_final.pt
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

# lsy_drone_racing (-> crazyflow) must be imported before scipy.
import lsy_drone_racing  # noqa: F401  # isort: skip

import fire  # noqa: E402
import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

from common import RESULTS_DIR, make_env, run_episode  # noqa: E402
from lsy_drone_racing.control.controller import Controller  # noqa: E402
from rl.env import (  # noqa: E402
    ACT_DIM,
    SegmentSpawner,
    attitude_limits,
    load_rl_config,
    map_action,
    obs_from_single,
    segment_endpoints,
    spawn_single_env,
)
from rl.ppo import load_agent  # noqa: E402
from run_eval import FIELDS, make_row, summarize, write_csv  # noqa: E402

# Seed of the spawn sampler of `evaluate_spawns`. Fixed and independent of the training seed, so
# every checkpoint is evaluated from exactly the same spawn positions.
EVAL_SPAWN_SEED = 12345
SPAWN_FIELDS = [
    *FIELDS, "segment", "target_gate", "spawn_x", "spawn_y", "spawn_z", "spawn_clearance",
    "gates_from_spawn", "passed_target",
]


class PolicyController(Controller):
    """Runs a trained PPO policy as a `Controller` (deterministic by default)."""

    def __init__(self, obs: dict[str, NDArray[np.floating]], info: dict, config: Any):
        """Load the checkpoint named in `config.rl.ckpt` and reset the last-action memory."""
        super().__init__(obs, info, config)
        import torch

        self.torch = torch
        self.agent = load_agent(config.rl["ckpt"], device="cpu")
        self.deterministic = bool(config.rl.get("deterministic", True))
        self.low, self.high = attitude_limits(config)
        self._last_action = np.zeros(ACT_DIM, dtype=np.float32)

    def compute_control(
        self, obs: dict[str, NDArray[np.floating]], info: dict | None = None
    ) -> NDArray[np.floating]:
        """Return the 4D attitude command `[roll, pitch, yaw=0, thrust]`."""
        flat = obs_from_single(obs, self._last_action)
        with self.torch.no_grad():
            action, *_ = self.agent.get_action_and_value(
                self.torch.as_tensor(np.array(flat, dtype=np.float32)).unsqueeze(0),
                deterministic=self.deterministic,
            )
        a = np.clip(np.asarray(action[0], dtype=np.float32), -1.0, 1.0)
        self._last_action = a
        return map_action(a, self.low, self.high)

    def step_callback(
        self,
        action: NDArray[np.floating],
        obs: dict[str, NDArray[np.floating]],
        reward: float,
        terminated: bool,
        truncated: bool,
        info: dict,
    ) -> bool:
        """Never finish early: a policy has no reference trajectory to run out of.

        `Controller.step_callback` returns `True` by default (`controller.py:95`, whose comment
        says the opposite), and `common.run_episode` stops the episode on a truthy return. Without
        this override every episode would end after one step with cause `trajectory_end`.
        """
        return False

    def episode_reset(self) -> None:
        """Forget the last action between episodes."""
        self._last_action = np.zeros(ACT_DIM, dtype=np.float32)


def evaluate(
    ckpt: str,
    config: str = "att_level0.toml",
    seeds: int = 20,
    seed0: int = 0,
    deterministic: bool = True,
    out_dir: str | None = None,
    stage: str = "ppo",
) -> Path:
    """Run `seeds` episodes with the policy and write `episodes.csv` + `summary.csv`."""
    cfg = load_rl_config(config)
    cfg.rl = {"ckpt": str(Path(ckpt).resolve()), "deterministic": deterministic}
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(out_dir) if out_dir else RESULTS_DIR / f"ppo_eval_{ts}"
    out.mkdir(parents=True, exist_ok=True)

    env = make_env(cfg)
    rows: list[dict[str, Any]] = []
    try:
        for seed in range(seed0, seed0 + seeds):
            res = run_episode(env, PolicyController, cfg, seed)
            # T_traj is a reference-trajectory duration: not applicable to a policy,
            # so it is 0.0 (NaN would make run_eval.summarize group on NaN != NaN).
            rows.append(make_row(stage, 0.0, "nominal", res))
            print(
                f"  seed {seed:3d} success={res.success} gates={res.n_gates}/{res.n_gates_total} "
                f"t={res.time_s:5.2f}s cause={res.cause} {res.detail}",
                flush=True,
            )
    finally:
        env.close()

    with (out / "episodes.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows)
    write_csv(out / "summary.csv", summary)
    n_ok = sum(r["success"] for r in rows)
    print(f"\n{n_ok}/{len(rows)} successes | checkpoint {ckpt}")
    for s in summary:
        print(
            f"  success_rate={s['success_rate']:.2f} lap_time_mean={s['lap_time_mean_s']:.2f}s "
            f"gates_mean={s['gates_mean_all']:.2f} causes: {s['failure_causes']}"
        )
    print(f"Wrote {out}/episodes.csv")
    return out


def spawn_plan(
    cfg: Any, per_segment: int, seed: int = EVAL_SPAWN_SEED, spawn_mode: str = "mid"
) -> tuple[list[tuple[int, np.ndarray, float]], np.ndarray, SegmentSpawner]:
    """`per_segment` spawn positions for every segment, drawn once with a fixed seed.

    `spawn_mode` stays `"mid"` for every evaluation, whatever a policy trained on, so that all
    checkpoints are judged from the SAME 80 positions and the numbers stay comparable.

    Returns the plan as `(segment, position, clearance)` triples in segment order, the hover
    attitude to spawn with, and the sampler (for its rejection counters).
    """
    env = make_env(cfg)  # only to read the track geometry the env itself will use
    try:
        core = env.unwrapped
        gates_pos = np.asarray(core.data.gates_pos[0], dtype=np.float64)
        gates_quat = np.asarray(core.data.gates_quat[0], dtype=np.float64)
        obstacles_pos = np.asarray(core.data.obstacles_pos[0], dtype=np.float64)
        sequence = np.asarray(core.data.gate_sequence, dtype=np.int64).reshape(-1)
    finally:
        env.close()
    start_pos = np.asarray(cfg.env.track.drones[0]["pos"], dtype=np.float64)
    start_yaw = float(np.asarray(cfg.env.track.drones[0]["rpy"], dtype=np.float64)[2])
    quat = np.array([0.0, 0.0, np.sin(0.5 * start_yaw), np.cos(0.5 * start_yaw)])
    spawner = SegmentSpawner(
        segment_endpoints(start_pos, gates_pos, sequence),
        gates_pos, gates_quat, obstacles_pos, seed=seed, spawn_mode=spawn_mode,
    )
    plan = [
        (i, p, spawner.clearance_of(p))
        for i in range(spawner.n_segments)
        for p in [spawner.sample(i) for _ in range(per_segment)]
    ]
    return plan, quat, spawner


def summarize_spawns(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per segment: share of episodes that passed the target gate, gates gained, causes.

    `gates_from_spawn` is `n_gates_passed - segment`, i.e. how many gates the policy actually flew
    through after the spawn; `n_gates` is the absolute counter, which starts at `segment`.
    `n_remaining_completed` counts the episodes that reached the end of the gate sequence. Those
    are NOT laps (the episode did not start at the take-off pad): they completed the remaining
    `n_passes - segment` passes. See the lap-accounting note in `rl/ppo.py`.
    """
    out = []
    for seg in sorted({int(r["segment"]) for r in rows}):
        rs = [r for r in rows if int(r["segment"]) == seg]
        causes: dict[str, int] = {}
        for r in rs:
            if not r["passed_target"]:
                causes[r["cause"]] = causes.get(r["cause"], 0) + 1
        out.append({
            "segment": seg,
            "target_gate": int(rs[0]["target_gate"]),
            "n": len(rs),
            "n_passed_target": sum(bool(r["passed_target"]) for r in rs),
            "frac_passed_target": sum(bool(r["passed_target"]) for r in rs) / len(rs),
            "gates_from_spawn_mean": float(np.mean([r["gates_from_spawn"] for r in rs])),
            "n_gates_mean": float(np.mean([r["n_gates"] for r in rs])),
            # NOT laps: these episodes started in the segment, so reaching the end of the
            # sequence means they completed the remaining `n_passes - segment` passes.
            "n_remaining_completed": sum(bool(r["success"]) for r in rs),
            "steps_mean": float(np.mean([r["steps"] for r in rs])),
            "causes_without_pass": ", ".join(f"{k}:{v}" for k, v in sorted(causes.items())) or "-",
        })
    return out


def resummarize_spawns(eval_dir: str) -> Path:
    """Rewrite an `evaluate_spawns` folder's `summary.csv` from its `episodes.csv`.

    Needed because the folders of the phase-1c grid were written before the lap accounting of the
    second brief, so their `summary.csv` still has the misleading `n_laps` column. The episodes
    themselves are untouched; only the aggregate is re-derived.
    """
    out = Path(eval_dir)
    rows = []
    for r in csv.DictReader((out / "episodes.csv").open()):
        rows.append({
            **r,
            "success": str(r["success"]).strip().lower() in {"true", "1", "yes"},
            "passed_target": str(r["passed_target"]).strip().lower() in {"true", "1", "yes"},
            "gates_from_spawn": float(r["gates_from_spawn"]),
            "n_gates": float(r["n_gates"]),
            "steps": float(r["steps"]),
            "segment": int(float(r["segment"])),
            "target_gate": int(float(r["target_gate"])),
        })
    write_csv(out / "summary.csv", summarize_spawns(rows))
    print(f"Rewrote {out}/summary.csv")
    return out


def evaluate_spawns(
    ckpt: str,
    config: str = "att_level0.toml",
    per_segment: int = 20,
    seed0: int = 0,
    deterministic: bool = True,
    out_dir: str | None = None,
    stage: str = "ppo_spawn",
    spawn_mode: str = "mid",
) -> Path:
    """Evaluate a checkpoint from spawns along the track (phase 1c, eval 2).

    `per_segment` episodes per segment, spawned exactly as in training (`rl.env.SegmentSpawner`,
    but with the fixed `EVAL_SPAWN_SEED`, so all checkpoints see the same positions) and run
    through the same pipeline as the nominal evaluation, including the replay-based failure
    diagnosis. The episode seeds are `seed0 + 100 * segment + k`, so they are fixed as well.
    """
    cfg = load_rl_config(config)
    cfg.rl = {"ckpt": str(Path(ckpt).resolve()), "deterministic": deterministic}
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(out_dir) if out_dir else RESULTS_DIR / f"ppo_spawneval_{ts}"
    out.mkdir(parents=True, exist_ok=True)

    plan, quat, spawner = spawn_plan(cfg, per_segment, spawn_mode=spawn_mode)
    sensor_range = float(cfg.env.sensor_range)
    env = make_env(cfg)
    sequence = np.asarray(env.unwrapped.data.gate_sequence, dtype=np.int64).reshape(-1)
    rows: list[dict[str, Any]] = []
    counts: dict[int, int] = {}
    try:
        for segment, position, clearance in plan:
            k = counts.get(segment, 0)
            counts[segment] = k + 1
            seed = seed0 + 100 * segment + k

            def hook(e: Any, obs: dict, info: dict, p: np.ndarray = position,
                     i: int = segment) -> tuple[dict, dict]:
                return spawn_single_env(e, p, i, quat, sensor_range), info

            res = run_episode(env, PolicyController, cfg, seed, after_reset=hook)
            gained = res.n_gates - segment
            row = make_row(stage, 0.0, f"segment{segment}", res)
            row.update({
                "segment": segment,
                "target_gate": int(sequence[segment]),
                "spawn_x": round(float(position[0]), 4),
                "spawn_y": round(float(position[1]), 4),
                "spawn_z": round(float(position[2]), 4),
                "spawn_clearance": round(float(clearance), 4),
                "gates_from_spawn": gained,
                "passed_target": gained >= 1,
            })
            rows.append(row)
            print(
                f"  seg {segment} k {k:2d} seed {seed:4d} spawn "
                f"({position[0]:+.2f},{position[1]:+.2f},{position[2]:.2f}) "
                f"gates {res.n_gates} (+{gained}) t={res.time_s:5.2f}s cause={res.cause}",
                flush=True,
            )
    finally:
        env.close()

    with (out / "episodes.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SPAWN_FIELDS)
        w.writeheader()
        w.writerows(rows)
    summary = summarize_spawns(rows)
    write_csv(out / "summary.csv", summary)
    (out / "spawn_sampler.json").write_text(json.dumps({
        "seed": EVAL_SPAWN_SEED,
        "spawn_mode": spawn_mode,
        "per_segment": per_segment,
        "n_rejected": spawner.n_rejected,
        "n_exhausted": spawner.n_exhausted,
        "clearance_threshold": spawner.clearance,
    }, indent=2))
    for srow in summary:
        print(
            f"  segment {srow['segment']} (gate {srow['target_gate']}): "
            f"passed target {srow['n_passed_target']}/{srow['n']} "
            f"({srow['frac_passed_target']:.2f}) gates+{srow['gates_from_spawn_mean']:.2f} "
            f"remaining done {srow['n_remaining_completed']} "
            f"causes [{srow['causes_without_pass']}]",
            flush=True,
        )
    print(f"Wrote {out}/episodes.csv")
    return out


if __name__ == "__main__":
    fire.Fire({"evaluate": evaluate, "evaluate_spawns": evaluate_spawns,
               "resummarize_spawns": resummarize_spawns})
