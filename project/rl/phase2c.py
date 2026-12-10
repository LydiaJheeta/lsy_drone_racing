"""Phase 2c: closing R1. Is the cliff at `k_end = 0.55` the edge of the randomization?

Phase 2b left two questions that its grid could not answer (`results/ppo2b_20261204_003153/
FINDINGS.md`, "Still open"):

1. **G10 and G11 go from 1.00 at `k_end = 0.7` to 0.00 at 0.55, and training drew
   `k_end ~ U(0.6, 1.0)`.** If the cliff is the edge of the training support and nothing else,
   widening the support must move it. **G12** is G11's configuration with
   `dr_k_end_range = (0.45, 1.0)`, warm-started from G11's checkpoint for 10M steps - the one
   change, so that the comparison is the support and not the recipe.
2. **The speed-robustness front had three policy points and two MPC points.** The MPC's lap is
   the duration of its reference spline, so `T_traj` is its speed knob: `T_traj` in
   {18.75, 16, 14, 12} x {default, rpy30} gives eight MPC points, each with a nominal cell, d=1,
   d=2 and a `k_end` curve, against the same curve for G9, G11 and G12.

Everything here keeps phase 2b's rules unchanged, because the point is to extend its table:

* **one `T_end` rule**: the nominal cell (d=0, `k_end=1`) of every grid runs first and its
  measured mean lap time is the `T_end` of that grid's ramp cells. A faster MPC therefore gets a
  shorter ramp, which is what makes the `k_end` axis comparable across `T_traj`;
* the same `n = 50` trials a cell, the same Wilson 95% score intervals, the same thrust
  distribution columns (`rl.robust.thrust_metrics`), the same per-cell traces in
  `thrust_traces.npz`;
* nothing runs beside the training, and the MPC is parallel over the seeds only after it.

### The hover floor

Hovering costs `HOVER_N = 0.4258 N` of collective thrust and the command ceiling is 0.8 N, so
the degraded ceiling `0.8 * k` drops below hover at `k < K_HOVER = 0.53225`. Cells at
`k_end in {0.5, 0.45}` are therefore below the floor *at the end of the ramp*, and a successful
episode there is only possible because the ramp is still above it for most of the lap:
`k_at_finish` reports `k(t)` at each successful episode's own finishing time, so that "succeeded
at k_end = 0.45" is never read as "flew a lap on 0.36 N".
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from rl.phase2b import (
    GRID_DELAYS,
    N_TRIALS,
    RPY_SCALE_RETUNED,
    T_TRAJ,
    WORKERS_DEFAULT,
    g9_plus_dr,
    mpc_grid,
    new_out_dir_named,
    policy_grid,
    summary,
    train_and_evaluate,
    write_rows,
)

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
PHASE2B_DIR = "results/ppo2b_20261204_003153"
G9_CKPT = "results/ppo1c20m_g9_20261203_173005/G9/ckpt_final.pt"
G11_CKPT = f"{PHASE2B_DIR}/G11/ckpt_final.pt"

# --- G12: the one change from G11 ---------------------------------------------------------------
DR_K_END_WIDE = (0.45, 1.0)  # G11 trained on (0.6, 1.0); 0.45 is below the hover floor
G12_STEPS = 10_000_000

# --- the hover floor ----------------------------------------------------------------------------
HOVER_N = 0.4258  # collective thrust needed to hover (given)
THRUST_CEILING_N = 0.8  # the command ceiling of the attitude interface
K_HOVER = HOVER_N / THRUST_CEILING_N  # 0.53225: below this, full thrust does not hold a hover

# --- the extra k_end cells (task 1 of this phase) -----------------------------------------------
K_EXTRA = (0.5, 0.45)
XK_K_ENDS = (1.0, *K_EXTRA)  # 1.0 is in it because it measures T_end, not as a result
XK_CELLS = tuple(f"d{d}_k{k:g}" for d in GRID_DELAYS for k in K_EXTRA)

# --- the front (task 2 of this phase) -----------------------------------------------------------
FRONT_T_TRAJ = (T_TRAJ, 16.0, 14.0, 12.0)
FRONT_K_ENDS = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)
FRONT_RPY = (1.0, RPY_SCALE_RETUNED)
# The MPC plan per (T_traj, rpy): the k_end curve at d=0, plus d=1 and d=2 at k_end=1. Eight
# cells, not the 18 of the full product: the front needs one curve and the two delay points.
FRONT_MPC_CELLS = (*(f"d0_k{k:g}" for k in FRONT_K_ENDS), "d1_k1", "d2_k1")
FRONT_POLICIES = ("G9", "G11", "G12")
CRITICAL_RATE = 0.9  # "critical k" = the smallest k_end on the curve still at this rate or better

STAGES = ("a", "b", "c", "d", "e")


def runs() -> dict[str, dict[str, Any]]:
    """The one training run of this phase: G11's configuration with a wider `k_end` support."""
    return {
        "G12": {
            **g9_plus_dr(),
            "dr_k_end_range": DR_K_END_WIDE,
            "total_timesteps": G12_STEPS,
            "init_from": G11_CKPT,
        }
    }


def mpc_label(T_traj: float, rpy: float) -> str:
    """`mpcT16_rpy30` - the folder name of one MPC point of the front."""
    return f"mpcT{T_traj:g}_{'default' if rpy == 1.0 else f'rpy{rpy:g}'}"


def resolve(path: str) -> str:
    """A repo-relative checkpoint path as an absolute one, checked."""
    p = Path(path)
    if not p.is_absolute():
        p = RESULTS_DIR.parent / p
    p = p.resolve()
    if not p.exists():
        raise FileNotFoundError(f"checkpoint not found: {p}")
    return str(p)


# ----------------------------------------------------------------------------------------------
# a: G12
# ----------------------------------------------------------------------------------------------


def train_g12(out_dir: str, seed: int = 0, device: str = "cpu") -> Path:
    """Stage a: train G12 and run the periodic evaluations, through phase 2b's own path."""
    cfg = dict(runs()["G12"])
    return train_and_evaluate("G12", out_dir, seed=seed, device=device, cfg=cfg)


# ----------------------------------------------------------------------------------------------
# b, c: the 12 cells for G12, then the two extra k_end columns for four controllers
# ----------------------------------------------------------------------------------------------


def grid_g12(out_dir: str, num_envs: int = N_TRIALS, device: str = "cpu") -> Path:
    """Stage b: G12 on phase 2b's own 12 cells, so its column slots into that table."""
    out = Path(out_dir)
    return policy_grid(resolve(str(out / "G12" / "ckpt_final.pt")), str(out / "grid_G12"), "G12",
                       num_envs=num_envs, device=device)


def extra_k(out_dir: str, num_envs: int = N_TRIALS, device: str = "cpu",
            workers: int | None = None, seeds: int = N_TRIALS) -> list[Path]:
    """Stage c: `k_end` in {0.5, 0.45} x d in {0, 1, 2} for G11, G12 and both MPC variants.

    The `k_end = 1.0` cell runs in each grid because the `T_end` rule needs it; it is also a free
    reproduction of the same cell in phase 2b, measured by the same code a week later.
    """
    out = Path(out_dir)
    workers = WORKERS_DEFAULT if workers is None else workers
    written: list[Path] = []
    for label, ckpt in (("G11", G11_CKPT), ("G12", str(out / "G12" / "ckpt_final.pt"))):
        written.append(policy_grid(
            resolve(ckpt), str(out / f"grid_{label}_xk"), f"{label}_xk",
            num_envs=num_envs, device=device, k_ends=XK_K_ENDS,
        ))
    for rpy in FRONT_RPY:
        name = "mpc_default" if rpy == 1.0 else f"mpc_rpy{rpy:g}"
        written.append(mpc_grid(
            str(out / f"grid_{name}_xk"), rpy_weight_scale=rpy, label=f"{name}_xk", seeds=seeds,
            t_end="lap", workers=workers, k_ends=XK_K_ENDS,
            only=("d0_k1", *XK_CELLS),
        ))
    return written


# ----------------------------------------------------------------------------------------------
# d: the speed-robustness front
# ----------------------------------------------------------------------------------------------


def front_mpc(out_dir: str, workers: int | None = None, seeds: int = N_TRIALS,
              t_trajs: Sequence[float] = FRONT_T_TRAJ) -> list[Path]:
    """Stage d, MPC half: eight cells for each of `T_traj` x {default, rpy30}."""
    out = Path(out_dir)
    workers = WORKERS_DEFAULT if workers is None else workers
    written = []
    for T in t_trajs:
        for rpy in FRONT_RPY:
            label = mpc_label(T, rpy)
            written.append(mpc_grid(
                str(out / f"grid_{label}"), rpy_weight_scale=rpy, label=label, seeds=seeds,
                T_traj=float(T), t_end="lap", workers=workers,
                k_ends=FRONT_K_ENDS, only=FRONT_MPC_CELLS,
            ))
    return written


def front_policies(out_dir: str, num_envs: int = N_TRIALS, device: str = "cpu") -> list[Path]:
    """Stage d, policy half: the same `k_end` curve at d=0 for G9, G11 and G12.

    The d=1 and d=2 points of these three policies are not re-run: they are already measured at
    n=50 on the 12-cell grids (phase 2b for G9 and G11, stage b here for G12), by this same code
    and under this same `T_end` rule, so the front reads them from there.
    """
    out = Path(out_dir)
    ckpts = {"G9": G9_CKPT, "G11": G11_CKPT, "G12": str(out / "G12" / "ckpt_final.pt")}
    return [
        policy_grid(resolve(ckpts[label]), str(out / f"grid_{label}_kcurve"), f"{label}_kcurve",
                    num_envs=num_envs, device=device, delays=(0,), k_ends=FRONT_K_ENDS)
        for label in FRONT_POLICIES
    ]


def front(out_dir: str, workers: int | None = None, seeds: int = N_TRIALS,
          num_envs: int = N_TRIALS, device: str = "cpu") -> list[Path]:
    """Stage d: the policies first (seconds), then the eight MPC points (the long part)."""
    return [*front_policies(out_dir, num_envs=num_envs, device=device),
            *front_mpc(out_dir, workers=workers, seeds=seeds)]


# ----------------------------------------------------------------------------------------------
# e: the front table, the plot, and k(t) at the finish line
# ----------------------------------------------------------------------------------------------

FRONT_FIELDS = (
    "point", "family", "T_traj", "rpy_weight_scale", "nominal_lap_s", "nominal_lap_std_s",
    "nominal_rate", "critical_k", "critical_k_monotone", "curve_monotone",
    "rate_d1", "ci_d1_low", "ci_d1_high", "rate_d2", "ci_d2_low", "ci_d2_high",
    "k_curve", "curve_source", "delay_source",
)


def _rows(path: Path) -> list[dict[str, Any]]:
    return list(csv.DictReader(path.open())) if path.exists() else []


def _cell(rows: list[dict[str, Any]], delay: int, k_end: float) -> dict[str, Any] | None:
    for r in rows:
        if int(float(r["delay"])) == delay and abs(float(r["k_end"]) - k_end) < 1e-9:
            return r
    return None


def critical_k(curve: list[tuple[float, float]], rate: float = CRITICAL_RATE) -> dict[str, Any]:
    """The critical `k_end` of one curve of `(k_end, success_rate)` pairs at a fixed delay.

    * `critical_k`: the SMALLEST `k_end` on the curve whose rate is at least `rate` - the brief's
      definition, taken literally;
    * `critical_k_monotone`: the smallest `k_end` from which every larger one is also at or above
      `rate`, i.e. the edge of the unbroken run that contains `k_end = 1`. The two differ only
      when the curve dips and recovers, and `curve_monotone` says whether that happened. Both are
      reported because a dip is a real property of the controller, not a defect of the metric.
    """
    pts = sorted(curve, reverse=True)  # k_end descending, i.e. increasingly degraded
    ok = [k for k, r in pts if r >= rate]
    run: list[float] = []
    for k, r in pts:
        if r < rate:
            break
        run.append(k)
    nan = float("nan")
    return {
        "critical_k": min(ok) if ok else nan,
        "critical_k_monotone": min(run) if run else nan,
        "curve_monotone": bool(ok) and len(ok) == len(run),
    }


def front_table(out_dir: str) -> Path:
    """Collect every point of the front into `front.csv`: lap time, critical k, d=1 and d=2."""
    out = Path(out_dir)
    phase2b = RESULTS_DIR.parent / PHASE2B_DIR
    rows: list[dict[str, Any]] = []

    def add(point: str, family: str, T_traj: Any, rpy: Any,
            curve_rows: list[dict[str, Any]], curve_src: str,
            delay_rows: list[dict[str, Any]], delay_src: str) -> None:
        nominal = _cell(curve_rows, 0, 1.0)
        curve = [(float(r["k_end"]), float(r["lap_rate"]))
                 for r in curve_rows if int(float(r["delay"])) == 0]
        d1, d2 = _cell(delay_rows, 1, 1.0), _cell(delay_rows, 2, 1.0)
        nan = float("nan")
        rows.append({
            "point": point, "family": family, "T_traj": T_traj, "rpy_weight_scale": rpy,
            "nominal_lap_s": float(nominal["lap_time_mean_s"]) if nominal else nan,
            "nominal_lap_std_s": float(nominal["lap_time_std_s"]) if nominal else nan,
            "nominal_rate": float(nominal["lap_rate"]) if nominal else nan,
            **critical_k(curve),
            "rate_d1": float(d1["lap_rate"]) if d1 else nan,
            "ci_d1_low": float(d1["ci_low"]) if d1 else nan,
            "ci_d1_high": float(d1["ci_high"]) if d1 else nan,
            "rate_d2": float(d2["lap_rate"]) if d2 else nan,
            "ci_d2_low": float(d2["ci_low"]) if d2 else nan,
            "ci_d2_high": float(d2["ci_high"]) if d2 else nan,
            "k_curve": ";".join(f"{k:g}={r:.2f}" for k, r in sorted(curve, reverse=True)),
            "curve_source": curve_src, "delay_source": delay_src,
        })

    for label in FRONT_POLICIES:
        curve_dir = out / f"grid_{label}_kcurve"
        grid_dir = (out / "grid_G12") if label == "G12" else (phase2b / f"grid_{label}")
        curve_rows = _rows(curve_dir / "scenarios.csv")
        if not curve_rows:
            print(f"[skip] {label}: no {curve_dir}/scenarios.csv", flush=True)
            continue
        add(label, "policy", "", "", curve_rows, f"{curve_dir.name}/scenarios.csv",
            _rows(grid_dir / "scenarios.csv"), str(grid_dir.name) + "/scenarios.csv")

    for T in FRONT_T_TRAJ:
        for rpy in FRONT_RPY:
            label = mpc_label(T, rpy)
            cond = _rows(out / f"grid_{label}" / "conditions.csv")
            if not cond:
                print(f"[skip] {label}: no conditions.csv", flush=True)
                continue
            add(label, "mpc", f"{T:g}", f"{rpy:g}", cond, f"grid_{label}/conditions.csv",
                cond, f"grid_{label}/conditions.csv")

    write_rows(out / "front.csv", rows, FRONT_FIELDS)
    print(f"\nWrote {out}/front.csv ({len(rows)} points)", flush=True)
    print(front_markdown(rows), flush=True)
    return out / "front.csv"


def front_markdown(rows: list[dict[str, Any]]) -> str:
    """The front as one markdown table, fastest first."""
    md = ["", "| point | nominal lap | critical k | d=1 | d=2 | k curve |",
          "|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda x: float(x["nominal_lap_s"])):
        ck = float(r["critical_k"])
        md.append(
            f"| `{r['point']}` | {float(r['nominal_lap_s']):.2f} s | "
            f"{'none' if not np.isfinite(ck) else f'{ck:g}'} | "
            f"{float(r['rate_d1']):.2f} [{float(r['ci_d1_low']):.2f}, "
            f"{float(r['ci_d1_high']):.2f}] | {float(r['rate_d2']):.2f} | {r['k_curve']} |"
        )
    return "\n".join(md)


def plot_front(out_dir: str) -> list[Path]:
    """Two panels: critical k against nominal lap time, and the d=1 rate with its CI."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    rows = _rows(out / "front.csv")
    if not rows:
        raise FileNotFoundError(f"{out}/front.csv is missing: run front_table first")

    styles = {  # family -> (marker, colour, label)
        "policy": ("o", "tab:blue", "PPO policy"),
        "mpc_default": ("s", "tab:red", "MPC default"),
        "mpc_rpy30": ("^", "tab:orange", "MPC rpy30"),
    }

    def group(r: dict[str, Any]) -> str:
        if r["family"] == "policy":
            return "policy"
        return "mpc_default" if float(r["rpy_weight_scale"]) == 1.0 else "mpc_rpy30"

    # A point whose curve never reached the rate has no critical k. It is drawn hollow, on a
    # line of its own BELOW the smallest k that was measured, so that it cannot be misread as
    # "critical k = 0.5" - which is a real and quite different result.
    none_level = min(FRONT_K_ENDS) - 0.06

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
    seen: set[str] = set()
    for i, r in enumerate(sorted(rows, key=lambda x: float(x["nominal_lap_s"]))):
        g = group(r)
        marker, colour, name = styles[g]
        x = float(r["nominal_lap_s"])
        ck = float(r["critical_k"])
        lbl = None if g in seen else name
        seen.add(g)
        tag = r["point"].replace("mpcT", "T=").replace("_", " ")
        dy = 6 if i % 2 == 0 else -11  # alternate, so neighbouring points stay readable
        y1 = ck if np.isfinite(ck) else none_level
        ax1.plot(x, y1, marker=marker, color=colour, ms=9, label=lbl, ls="none",
                 mfc=colour if np.isfinite(ck) else "none")
        ax1.annotate(tag, (x, y1), fontsize=7, textcoords="offset points", xytext=(5, dy))
        d1, lo, hi = (float(r["rate_d1"]), float(r["ci_d1_low"]), float(r["ci_d1_high"]))
        if np.isfinite(d1):
            ax2.errorbar(x, d1, yerr=[[d1 - lo], [hi - d1]], marker=marker, color=colour,
                         ms=9, capsize=3, ls="none")
            ax2.annotate(tag, (x, d1), fontsize=7, textcoords="offset points", xytext=(5, dy))

    ax1.axhline(K_HOVER, color="grey", ls=":", lw=1)
    ax1.axhline(none_level, color="grey", ls="-", lw=0.6, alpha=0.4)
    ax1.set_yticks([*FRONT_K_ENDS[1:], none_level])
    ax1.set_yticklabels([f"{k:g}" for k in FRONT_K_ENDS[1:]] + ["none"])
    ax1.set_ylim(none_level - 0.04, 1.0)
    ax1.annotate(f"hover floor k={K_HOVER:.3f}", (0.02, K_HOVER), xycoords=("axes fraction",
                 "data"), fontsize=7, color="grey", textcoords="offset points", xytext=(0, 3))
    ax1.set_xlabel("nominal lap time (s)")
    ax1.set_ylabel(f"critical $k_{{end}}$  (smallest with rate $\\geq$ {CRITICAL_RATE:g})")
    ax1.set_title("Speed against thrust-degradation tolerance\n"
                  "(\"none\" = no measured k reached the rate)", fontsize=10)
    ax1.legend(fontsize=8, loc="lower right")
    ax1.grid(alpha=0.3)

    ax2.axhline(CRITICAL_RATE, color="grey", ls=":", lw=1)
    ax2.set_xlabel("nominal lap time (s)")
    ax2.set_ylabel("success rate at d=1 (Wilson 95%)")
    ax2.set_title("Speed against one step of command delay", fontsize=10)
    ax2.set_ylim(-0.05, 1.05)
    ax2.grid(alpha=0.3)

    fig.suptitle("Phase 2c: the speed-robustness front, n=50 a cell, each controller's ramp "
                 "fitted to its own lap", fontsize=11)
    fig.tight_layout()
    paths = [out / "front.png", out / "front.pdf"]
    for p in paths:
        fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {paths[0]} and {paths[1]}", flush=True)
    return paths


K_FINISH_FIELDS = ("controller", "cell", "k_end", "T_end", "trial", "lap_time_s",
                   "ramp_fraction", "k_at_finish", "thrust_ceiling_N", "holds_hover")


def k_at_finish(out_dir: str, k_below: float = 0.55) -> Path:
    """`k(t)` at the finish line of every SUCCESSFUL episode whose cell has `k_end < k_below`.

    `k(t) = 1 + (k_end - 1) * min(t / T_end, 1)`, with `T_end` that grid's measured nominal lap,
    so an episode that takes longer than the nominal lap finishes at exactly `k_end` and a faster
    one finishes above it. The point of the column is the hover floor: `0.8 * k` is the thrust
    still available, and below `HOVER_N = 0.4258 N` the drone cannot hold altitude at all.
    """
    out = Path(out_dir)
    rows: list[dict[str, Any]] = []
    for path in sorted(out.glob("grid_*/episodes.csv")):
        controller = path.parent.name.removeprefix("grid_")
        for r in _rows(path):
            k_end, t_end = float(r["k_end"]), float(r["T_end"])
            ok = str(r["success"]).strip().lower() in {"true", "1", "yes"}
            if not ok or k_end >= k_below or not np.isfinite(t_end) or t_end <= 0:
                continue
            lap = float(r["time_s"])
            frac = min(lap / t_end, 1.0)
            k_fin = 1.0 + (k_end - 1.0) * frac
            rows.append({
                "controller": controller,
                "cell": r.get("scenario") or r.get("condition", ""),
                "k_end": k_end, "T_end": round(t_end, 4),
                "trial": r.get("world", r.get("seed", "")),
                "lap_time_s": round(lap, 3), "ramp_fraction": round(frac, 4),
                "k_at_finish": round(k_fin, 4),
                "thrust_ceiling_N": round(THRUST_CEILING_N * k_fin, 4),
                "holds_hover": THRUST_CEILING_N * k_fin >= HOVER_N,
            })
    write_rows(out / "k_at_finish.csv", rows, K_FINISH_FIELDS)
    print(f"\nWrote {out}/k_at_finish.csv ({len(rows)} successful episodes with "
          f"k_end < {k_below:g})", flush=True)
    print(k_finish_markdown(rows), flush=True)
    return out / "k_at_finish.csv"


def k_finish_markdown(rows: list[dict[str, Any]]) -> str:
    """One line per (controller, cell): how many succeeded and what `k` they finished on."""
    if not rows:
        return ("\nNo successful episode in any cell with k_end < 0.55: nothing finished a lap "
                f"below the hover floor k = {K_HOVER:.5f}.")
    md = ["", f"Hover needs {HOVER_N:g} N of {THRUST_CEILING_N:g} N, so k must stay at or above "
              f"{K_HOVER:.5f} for full thrust to hold a hover.", "",
          "| controller | cell | k_end | n ok | k at finish (min/mean/max) | "
          "thrust ceiling at finish | holds hover |", "|---|---|---|---|---|---|---|"]
    keys = sorted({(r["controller"], r["cell"], r["k_end"]) for r in rows},
                  key=lambda t: (t[0], -t[2], t[1]))
    for controller, cell, k_end in keys:
        sub = [r for r in rows if (r["controller"], r["cell"], r["k_end"]) == (controller, cell,
                                                                              k_end)]
        kf = [r["k_at_finish"] for r in sub]
        holds = sum(r["holds_hover"] for r in sub)
        md.append(
            f"| `{controller}` | `{cell}` | {k_end:g} | {len(sub)} | "
            f"{min(kf):.4f} / {float(np.mean(kf)):.4f} / {max(kf):.4f} | "
            f"{THRUST_CEILING_N * float(np.mean(kf)):.4f} N | {holds}/{len(sub)} |"
        )
    return "\n".join(md)


def report(out_dir: str) -> Path:
    """Stage e: the one summary table, the front table, the plot and the hover-floor reading."""
    path = summary(out_dir)
    for step in (front_table, k_at_finish, plot_front):
        try:
            step(out_dir)
        except Exception as exc:  # noqa: BLE001  # a missing grid must not lose the summary
            print(f"[warn] {step.__name__} failed: {type(exc).__name__}: {exc}", flush=True)
    return path


# ----------------------------------------------------------------------------------------------
# driver
# ----------------------------------------------------------------------------------------------


def new_out_dir() -> Path:
    """A fresh timestamped `results/ppo2c_<ts>/` folder."""
    return new_out_dir_named("ppo2c")


def main(
    out_dir: str | None = None,
    stages: str = "abcde",
    seed: int = 0,
    device: str = "cpu",
    num_envs: int = N_TRIALS,
    seeds: int = N_TRIALS,
    workers: int | None = None,
) -> Path:
    """Run the stages in order. A failing stage is reported and the next one still runs.

    Stage a is the only training, and nothing else runs beside it: the MPC of stages c and d is
    parallel over the seeds, and both come after a.
    """
    from datetime import datetime

    out = Path(out_dir) if out_dir else new_out_dir()
    out.mkdir(parents=True, exist_ok=True)
    wanted = [s for s in STAGES if s in stages.lower()]
    n_workers = WORKERS_DEFAULT if workers is None else int(workers)
    (out / "params.json").write_text(json.dumps({
        "stages": wanted, "seed": seed, "num_envs": num_envs, "seeds": seeds,
        "workers": n_workers, "runs": runs(),
        "xk_k_ends": list(XK_K_ENDS), "xk_cells": list(XK_CELLS),
        "front_t_traj": list(FRONT_T_TRAJ), "front_k_ends": list(FRONT_K_ENDS),
        "front_rpy": list(FRONT_RPY), "front_mpc_cells": list(FRONT_MPC_CELLS),
        "front_policies": list(FRONT_POLICIES),
        "hover_N": HOVER_N, "k_hover": K_HOVER, "critical_rate": CRITICAL_RATE,
        "started": datetime.now().isoformat(timespec="seconds"),
    }, indent=2, default=str))
    jobs = {
        "a": lambda: train_g12(str(out), seed=seed, device=device),
        "b": lambda: grid_g12(str(out), num_envs=num_envs, device=device),
        "c": lambda: extra_k(str(out), num_envs=num_envs, device=device,
                             workers=n_workers, seeds=seeds),
        "d": lambda: front(str(out), workers=n_workers, seeds=seeds,
                           num_envs=num_envs, device=device),
        "e": lambda: report(str(out)),
    }
    status_of: dict[str, str] = {}
    for stage in wanted:
        t0 = time.perf_counter()
        print(f"\n{'=' * 90}\n=== stage {stage}  ({datetime.now():%Y-%m-%d %H:%M:%S})\n"
              f"{'=' * 90}", flush=True)
        try:
            jobs[stage]()
            status_of[stage] = f"ok in {time.perf_counter() - t0:.0f}s"
        except Exception as exc:  # noqa: BLE001  # one stage must not take the others with it
            status_of[stage] = (f"FAILED after {time.perf_counter() - t0:.0f}s: "
                                f"{type(exc).__name__}: {exc}")
            print(f"[error] stage {stage}: {status_of[stage]}", flush=True)
            import traceback

            traceback.print_exc()
        (out / "stages.json").write_text(json.dumps(status_of, indent=2))
    print(f"\n{'=' * 90}\nstages: {json.dumps(status_of, indent=2)}\n-> {out}", flush=True)
    return out


def status(out_dir: str) -> dict[str, Any]:
    """What is finished in `out_dir` (for monitoring a run from another shell)."""
    out = Path(out_dir)
    info: dict[str, Any] = {"out_dir": str(out), "exists": out.exists()}
    if (out / "stages.json").exists():
        info["stages"] = json.loads((out / "stages.json").read_text())
    prog = out / "G12" / "progress.csv"
    if prog.exists():
        rows = _rows(prog)
        if rows:
            last = rows[-1]
            info["G12"] = {"rows": len(rows), "global_step": last.get("global_step"),
                           "elapsed_s": last.get("elapsed_s") or last.get("time_s")}
    info["grids"] = sorted(p.parent.name for p in
                           [*out.glob("grid_*/scenarios.csv"), *out.glob("grid_*/conditions.csv")])
    for name in ("summary.csv", "front.csv", "k_at_finish.csv", "front.png", "front.pdf"):
        info[name] = (out / name).exists()
    print(json.dumps(info, indent=2), flush=True)
    return info


if __name__ == "__main__":
    import fire

    fire.Fire({
        "main": main,
        "status": status,
        "train_g12": train_g12,
        "grid_g12": grid_g12,
        "extra_k": extra_k,
        "front": front,
        "front_mpc": front_mpc,
        "front_policies": front_policies,
        "front_table": front_table,
        "plot_front": plot_front,
        "k_at_finish": k_at_finish,
        "report": report,
        "summary": summary,
    })
