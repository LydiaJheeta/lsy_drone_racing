"""Phase 2d: closing R1. The two cheap checks phase 2c left open, and nothing else.

Phase 2c (`results/ppo2c_20261210_145829/FINDINGS.md`) ended with one measured surprise and one
hypothesis about it:

* **measured** - G12's nominal cell is its worst cell, 21 laps of 50, while every degraded cell of
  the same policy is at 49 or 50 of 50, and `d=1, k_end=1` is 50/50. The 29 failures all end with
  three gates passed and their commanded thrust pinned at the ceiling;
* **hypothesis** - `k_end = 1.0` has probability zero under `U(0.45, 1.0)`, so the undegraded world
  is out of G12's training distribution: it pre-compensates for a scale it does not get.

This module runs the two checks that cost minutes rather than hours.

1. `near_one` - the same grid at `k_end in {1.0, 0.99, 0.97, 0.95}`, d=0, 50 trials, for G11 and
   G12. If the hypothesis holds, G12's rate climbs steeply off 1.0 and G11's does not move, since
   1.0 is interior to neither policy's support but sits 0.05 from G11's edge and 0.55 from G12's.
   This is evidence about the shape of the edge, not a test of the mechanism; only a policy trained
   with an atom at exactly 1.0 (G13, explicitly NOT run here) would be that.
2. `gate_states` - where the drone is, how fast it is going and how far it is tilted at the moment
   it crosses each gate, for the failures and for the successes of the same cell. `n_gates_passed`
   counts gates **passed**, so a failure with `n_gates = 3` crossed the third gate and died on the
   way to the fourth: the third crossing is the last state the two groups share, and the question
   is whether the failures arrive there already different.

The crossing state is interpolated, not sampled. The gate plane is `x = 0` in the gate frame, so
with the pre-step and post-step positions either side of it the crossing is
`alpha = x_prev / (x_prev - x_now)` along the segment; at 50 Hz and 3 m/s the raw post-step sample
would be up to 6 cm past the plane, which is a tenth of the gate opening.
"""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from rl.phase2b import N_TRIALS, new_out_dir_named, policy_grid, summary, write_rows
from rl.phase2c import G11_CKPT, PHASE2B_DIR

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
PHASE2C_DIR = "results/ppo2c_20261210_145829"
G12_CKPT = f"{PHASE2C_DIR}/G12/ckpt_final.pt"

# --- check 1: the shape of the edge at k_end = 1 ------------------------------------------------
K_NEAR = (1.0, 0.99, 0.97, 0.95)
NEAR_POLICIES = {"G11": G11_CKPT, "G12": G12_CKPT}

# --- check 2: the state at the gate crossings ---------------------------------------------------
GATE_SLOT = 3  # the slot in the gate sequence; `n_gates_passed` goes 2 -> 3 when it is crossed
MAX_STEPS = 1600
FREQ = 50.0

CROSS_FIELDS = (
    "label", "world", "slot", "gate_id", "step", "t_s", "success", "n_gates", "cause",
    "x", "y", "z", "through", "lateral", "vertical", "clearance",
    "vx", "vy", "vz", "speed", "v_through", "v_lateral", "v_vertical", "tilt_deg",
)
# The free opening of a gate: the columns of `rl.env.GATE_BOXES` start at 0.20 m from the centre.
GATE_HALF_OPENING = 0.20
COMPARE_COLS = (
    "lateral", "vertical", "clearance", "speed", "v_through", "v_lateral", "v_vertical",
    "tilt_deg", "t_s",
)

STAGES = ("a", "b", "c")


def _rows(path: Path) -> list[dict[str, Any]]:
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def _truthy(v: Any) -> bool:
    return str(v).strip().lower() in {"true", "1", "yes"}


# ----------------------------------------------------------------------------------------------
# a: k_end just below 1
# ----------------------------------------------------------------------------------------------


def near_one(
    out_dir: str,
    policies: dict[str, str] | None = None,
    num_envs: int = N_TRIALS,
    seed: int = 0,
    device: str = "cpu",
) -> list[Path]:
    """Stage a: each policy over `K_NEAR` at d=0, through phase 2b's grid unchanged."""
    out = Path(out_dir)
    paths = []
    for label, ckpt in (NEAR_POLICIES if policies is None else policies).items():
        print(f"\n=== near-1 grid: {label}", flush=True)
        paths.append(policy_grid(
            ckpt, str(out / f"grid_{label}_near1"), f"{label}_near1", num_envs=num_envs,
            seed=seed, device=device, delays=(0,), k_ends=K_NEAR,
        ))
    return paths


def near_markdown(out_dir: str, labels: Sequence[str] | None = None) -> str:
    """The near-1 rates as one markdown table, one row a policy."""
    from rl.robust import wilson

    out = Path(out_dir)
    found = sorted(p for p in out.glob("grid_*_near1/scenarios.csv"))
    rows = []
    for path in found:
        label = path.parent.name[len("grid_"):-len("_near1")]
        if labels is not None and label not in labels:
            continue
        by_k = {float(r["k_end"]): r for r in _rows(path)}
        cells = []
        for k in K_NEAR:
            r = by_k.get(k)
            if r is None:
                cells.append("-")
                continue
            laps, n = int(r["laps"]), int(r["n"])
            lo, hi = wilson(laps, n)
            cells.append(f"{laps}/{n} [{lo:.2f}, {hi:.2f}]")
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    head = "| policy | " + " | ".join(f"k={k:g}" for k in K_NEAR) + " |"
    rule = "|---" * (len(K_NEAR) + 1) + "|"
    return "\n".join([head, rule, *rows])


# ----------------------------------------------------------------------------------------------
# b: the state at each gate crossing
# ----------------------------------------------------------------------------------------------


def tilt_deg(quat: np.ndarray) -> np.ndarray:
    """Angle between the body z axis and world up, in degrees, from xyzw quaternions."""
    from rl.env import quat_to_matrix_np

    cos = np.clip(quat_to_matrix_np(np.asarray(quat, dtype=np.float64))[..., 2, 2], -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def gate_frame(p: np.ndarray, gate_pos: np.ndarray, gate_quat: np.ndarray) -> np.ndarray:
    """A point (or a velocity, with `gate_pos = 0`) in the gate frame: through, lateral, vertical."""
    from rl.env import quat_to_matrix_np

    rot = quat_to_matrix_np(np.asarray(gate_quat, dtype=np.float64))
    return rot.T @ (np.asarray(p, dtype=np.float64) - np.asarray(gate_pos, dtype=np.float64))


def gate_rollout(
    ckpt: str,
    label: str,
    num_envs: int = N_TRIALS,
    config: str = "att_level0.toml",
    seed: int = 0,
    device: str = "cpu",
    max_steps: int = MAX_STEPS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """One nominal episode a world; return `(episodes, crossings)`.

    No perturbation at all: this is the `d=0, k_end=1` cell, the one G12 fails. A crossing is
    recorded for every world whose `n_gates_passed` rises in a step and which does not finish in
    that same step - a world that autoresets has already been moved, so its post-step state is not
    on the track it just flew.
    """
    import torch

    from rl.env import CAUSE_NAMES, make_train_env
    from rl.ppo import load_agent

    env = make_train_env(num_envs, config=config, seed=seed, perturb=None, device=device)
    agent = load_agent(ckpt, device=device)
    n_passes = env.unwrapped.n_passes
    core = env.unwrapped
    gates_pos = np.asarray(core.data.gates_pos[0], dtype=np.float64)
    gates_quat = np.asarray(core.data.gates_quat[0], dtype=np.float64)
    sequence = np.asarray(core.data.gate_sequence, dtype=np.int64).reshape(-1)

    done_once = np.zeros(num_envs, dtype=bool)
    length = np.zeros(num_envs, dtype=np.int64)
    out: list[dict[str, Any] | None] = [None] * num_envs
    crossings: list[dict[str, Any]] = []
    try:
        obs, _ = env.reset(seed=seed)
        state = core.dict_obs()
        prev = {k: np.asarray(state[k], dtype=np.float64).copy() for k in ("pos", "vel", "quat")}
        prev_passed = np.asarray(state["n_gates_passed"], dtype=np.int64).copy()
        for step in range(max_steps):
            with torch.no_grad():
                action, _, _, _ = agent.get_action_and_value(
                    torch.as_tensor(np.asarray(obs), dtype=torch.float32), deterministic=True
                )
            raw = action.cpu().numpy()
            obs, _, terminated, truncated, info = env.step(raw)
            active = ~np.asarray(info["dummy"], dtype=bool)
            counting = active & ~done_once
            length += counting
            done = (np.asarray(terminated) | np.asarray(truncated)) & active & ~done_once
            state = core.dict_obs()
            pos = np.asarray(state["pos"], dtype=np.float64)
            vel = np.asarray(state["vel"], dtype=np.float64)
            quat = np.asarray(state["quat"], dtype=np.float64)
            passed = np.asarray(info["n_gates_passed"], dtype=np.int64)
            crossed = counting & ~done & (passed > prev_passed)
            for w in np.flatnonzero(crossed):
                for slot in range(int(prev_passed[w]), int(passed[w])):
                    gate_id = int(sequence[slot])
                    g_pos, g_quat = gates_pos[gate_id], gates_quat[gate_id]
                    a = gate_frame(prev["pos"][w], g_pos, g_quat)
                    b = gate_frame(pos[w], g_pos, g_quat)
                    denom = a[0] - b[0]
                    alpha = float(np.clip(a[0] / denom, 0.0, 1.0)) if abs(denom) > 1e-12 else 1.0
                    local = a + alpha * (b - a)
                    p = prev["pos"][w] + alpha * (pos[w] - prev["pos"][w])
                    v = prev["vel"][w] + alpha * (vel[w] - prev["vel"][w])
                    v_local = gate_frame(v, np.zeros(3), g_quat)
                    t_prev, t_now = tilt_deg(prev["quat"][w]), tilt_deg(quat[w])
                    crossings.append({
                        "label": label, "world": int(w), "slot": slot + 1, "gate_id": gate_id,
                        "step": step, "t_s": (step + alpha) / FREQ,
                        "x": p[0], "y": p[1], "z": p[2],
                        "through": local[0], "lateral": local[1], "vertical": local[2],
                        "clearance": GATE_HALF_OPENING - max(abs(local[1]), abs(local[2])),
                        "vx": v[0], "vy": v[1], "vz": v[2],
                        "speed": float(np.linalg.norm(v)),
                        "v_through": v_local[0], "v_lateral": v_local[1],
                        "v_vertical": v_local[2],
                        "tilt_deg": float(t_prev + alpha * (t_now - t_prev)),
                    })
            for w in np.flatnonzero(done):
                gates = int(passed[w])
                out[w] = {
                    "label": label, "world": int(w), "steps": int(length[w]),
                    "time_s": float(length[w]) / FREQ, "n_gates": gates,
                    "success": bool(terminated[w] and gates >= n_passes),
                    "timeout": bool(truncated[w] and not terminated[w]),
                    "cause": CAUSE_NAMES[int(np.asarray(info["cause"])[w])],
                }
            done_once |= done
            prev = {"pos": pos.copy(), "vel": vel.copy(), "quat": quat.copy()}
            prev_passed = passed.copy()
            if done_once.all():
                break
    finally:
        env.close()

    missing = [w for w, r in enumerate(out) if r is None]
    if missing:
        raise RuntimeError(f"{len(missing)} worlds did not finish inside {max_steps} steps")
    episodes = [r for r in out if r is not None]
    by_world = {r["world"]: r for r in episodes}
    for c in crossings:  # the outcome of the episode each crossing belongs to
        ep = by_world[c["world"]]
        c["success"], c["n_gates"], c["cause"] = ep["success"], ep["n_gates"], ep["cause"]
    return episodes, crossings


def gate_states(
    out_dir: str,
    policies: dict[str, str] | None = None,
    num_envs: int = N_TRIALS,
    seed: int = 0,
    device: str = "cpu",
) -> Path:
    """Stage b: the nominal cell of each policy, with every gate crossing recorded."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    episodes: list[dict[str, Any]] = []
    crossings: list[dict[str, Any]] = []
    for label, ckpt in (NEAR_POLICIES if policies is None else policies).items():
        print(f"\n=== gate states: {label} (nominal cell, {num_envs} worlds)", flush=True)
        eps, cross = gate_rollout(ckpt, label, num_envs=num_envs, seed=seed, device=device)
        n_ok = sum(1 for e in eps if e["success"])
        print(f"  [{label}] {n_ok}/{len(eps)} laps, {len(cross)} gate crossings recorded",
              flush=True)
        episodes.extend(eps)
        crossings.extend(cross)
    write_rows(out / "gate_episodes.csv", episodes)
    write_rows(out / "gate_crossings.csv", crossings, CROSS_FIELDS)
    return out / "gate_crossings.csv"


def _stats(values: Sequence[float]) -> dict[str, float]:
    a = np.asarray(list(values), dtype=np.float64)
    if a.size == 0:
        nan = float("nan")
        return {"n": 0, "mean": nan, "std": nan, "min": nan, "max": nan}
    return {"n": int(a.size), "mean": float(a.mean()),
            "std": float(a.std(ddof=1)) if a.size > 1 else 0.0,
            "min": float(a.min()), "max": float(a.max())}


def compare_slot(
    out_dir: str, label: str = "G12", slot: int = GATE_SLOT, cols: Sequence[str] = COMPARE_COLS
) -> list[dict[str, Any]]:
    """Failures against successes at one gate crossing, one row a quantity.

    `d` is the difference of the means in units of the pooled standard deviation (Cohen's d), the
    cheapest honest way to say "these two groups are not in the same place" without claiming a
    test the sample sizes do not support.
    """
    rows = [r for r in _rows(Path(out_dir) / "gate_crossings.csv")
            if r["label"] == label and int(r["slot"]) == slot]
    ok = [r for r in rows if _truthy(r["success"])]
    bad = [r for r in rows if not _truthy(r["success"])]
    table: list[dict[str, Any]] = []
    for col in cols:
        s_ok, s_bad = _stats([float(r[col]) for r in ok]), _stats([float(r[col]) for r in bad])
        pooled = math.sqrt((s_ok["std"] ** 2 + s_bad["std"] ** 2) / 2) if ok and bad else float("nan")
        d = (s_bad["mean"] - s_ok["mean"]) / pooled if pooled and pooled > 1e-12 else float("nan")
        table.append({
            "label": label, "slot": slot, "quantity": col,
            "n_success": s_ok["n"], "success_mean": s_ok["mean"], "success_std": s_ok["std"],
            "success_min": s_ok["min"], "success_max": s_ok["max"],
            "n_fail": s_bad["n"], "fail_mean": s_bad["mean"], "fail_std": s_bad["std"],
            "fail_min": s_bad["min"], "fail_max": s_bad["max"],
            "delta": s_bad["mean"] - s_ok["mean"], "cohen_d": d,
        })
    return table


def compare_markdown(table: Sequence[dict[str, Any]]) -> str:
    head = ("| quantity | successes (mean +- sd) | failures (mean +- sd) | difference | d |\n"
            "|---|---|---|---|---|")
    lines = [head]
    for r in table:
        lines.append(
            f"| `{r['quantity']}` | {r['success_mean']:.3f} +- {r['success_std']:.3f} "
            f"(n={r['n_success']}) | {r['fail_mean']:.3f} +- {r['fail_std']:.3f} "
            f"(n={r['n_fail']}) | {r['delta']:+.3f} | {r['cohen_d']:+.2f} |"
        )
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------
# c: the report
# ----------------------------------------------------------------------------------------------


def report(out_dir: str, labels: Sequence[str] = ("G12", "G11")) -> Path:
    """Stage c: the summary table, the near-1 table and the gate comparison, printed and written."""
    out = Path(out_dir)
    summary(str(out))
    print("\n### k_end just below 1 (d=0, successes/50, Wilson 95%)\n", flush=True)
    print(near_markdown(str(out)), flush=True)
    table: list[dict[str, Any]] = []
    for label in labels:
        rows = compare_slot(str(out), label=label)
        table.extend(rows)
        n_fail = rows[0]["n_fail"] if rows else 0
        print(f"\n### {label}: the crossing of gate {GATE_SLOT}, failures against successes "
              f"({n_fail} failures)\n", flush=True)
        print(compare_markdown(rows) if n_fail else "no failures in this cell: nothing to compare",
              flush=True)
    write_rows(out / "gate_compare.csv", table)
    return out / "gate_compare.csv"


def main(
    out_dir: str | None = None,
    stages: str = "abc",
    num_envs: int = N_TRIALS,
    seed: int = 0,
    device: str = "cpu",
) -> Path:
    """Run the stages in order into a fresh (or given) results folder."""
    out = Path(out_dir) if out_dir else new_out_dir_named("ppo2d")
    out.mkdir(parents=True, exist_ok=True)
    (out / "params.json").write_text(json.dumps({
        "stages": stages, "num_envs": num_envs, "seed": seed, "device": device,
        "k_near": list(K_NEAR), "policies": NEAR_POLICIES, "gate_slot": GATE_SLOT,
        "phase2b_dir": PHASE2B_DIR, "phase2c_dir": PHASE2C_DIR,
    }, indent=2))
    done: dict[str, Any] = {}
    for stage in STAGES:
        if stage not in stages:
            continue
        t0 = time.perf_counter()
        print(f"\n{'=' * 90}\n=== stage {stage}  {time.strftime('%Y-%m-%d %H:%M:%S')}\n",
              flush=True)
        if stage == "a":
            near_one(str(out), num_envs=num_envs, seed=seed, device=device)
        elif stage == "b":
            gate_states(str(out), num_envs=num_envs, seed=seed, device=device)
        else:
            report(str(out))
        done[stage] = round(time.perf_counter() - t0, 1)
        (out / "stages.json").write_text(json.dumps(done, indent=2))
        print(f"\n=== stage {stage} OK in {done[stage]:.0f}s", flush=True)
    return out


if __name__ == "__main__":
    import fire

    fire.Fire({
        "main": main,
        "near_one": near_one,
        "near_markdown": near_markdown,
        "gate_states": gate_states,
        "compare_slot": compare_slot,
        "report": report,
    })
