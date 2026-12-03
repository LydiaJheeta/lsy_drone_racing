"""Plot the PPO training curves from a `progress.csv` written by `rl.ppo`.

Usage:
    cd project
    env -u PYTHONPATH pixi run -e tests --frozen python -m rl.plot_progress \
        --run=results/ppo_<ts>
"""

from __future__ import annotations

import csv
from pathlib import Path

import fire
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# (keys, y label, ylim); several keys in one panel are plotted as separate lines
PANELS: list[tuple[tuple[str, ...], str, tuple[float, float] | None]] = [
    (("ep_reward_mean",), "mean episode reward", None),
    (("gates_mean", "gates_max", "gates_gained_mean_nom", "gates_gained_mean_seg"),
     "gates passed (mean, max; gained per start type)", (0, 5)),
    (("frac_success",), "episodes ending in success", (0, 1)),
    (
        ("frac_cause_gate", "frac_cause_obstacle", "frac_cause_floor", "frac_cause_oob",
         "frac_timeout"),
        "termination cause",
        (0, 1),
    ),
    (("policy_std", "entropy"), "policy std (exp logstd) and entropy", None),
    (("explained_variance",), "critic explained variance", None),
    (("approx_kl", "clipfrac"), "approx KL and clip fraction", None),
    (("sps_loop",), "steps/s (env + policy + update)", None),
]
# progress.csv of the smoke run called it `explained_var`; accept both
ALIASES = {"explained_variance": "explained_var", "explained_var": "explained_variance"}


def _read(path: Path) -> dict[str, np.ndarray]:
    """Read progress.csv into float columns (empty cells become NaN)."""
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path} has no data rows")
    out: dict[str, np.ndarray] = {}
    for key in rows[0]:
        vals = []
        for r in rows:
            try:
                vals.append(float(r[key]))
            except (TypeError, ValueError):
                vals.append(float("nan"))
        out[key] = np.asarray(vals)
    return out


def plot(run: str, out: str | None = None) -> Path:
    """Write `curves.png` next to the run's `progress.csv`."""
    run_dir = Path(run)
    data = _read(run_dir / "progress.csv")
    x = data["global_step"]
    fig, axes = plt.subplots(4, 2, figsize=(11, 12), sharex=True)
    for ax, (keys, label, ylim) in zip(axes.ravel(), PANELS, strict=True):
        keys = [k for k in keys if k in data or ALIASES.get(k) in data]
        for i, key in enumerate(keys):
            y = data[key] if key in data else data[ALIASES[key]]
            single = len(keys) == 1
            ax.plot(x, y, lw=1.0, alpha=0.5 if single else 0.9,
                    color=f"C{i}", label=None if single else key)
            if single and np.isfinite(y).sum() > 10:  # running mean over ~10 updates
                w = max(3, len(y) // 25)
                kernel = np.ones(w) / w
                pad = np.convolve(np.nan_to_num(y, nan=np.nanmean(y)), kernel, mode="same")
                ax.plot(x, pad, lw=1.8, color="tab:orange", label=f"mean of {w}")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="best", fontsize=7)
        ax.set_ylabel(label, fontsize=9)
        ax.grid(alpha=0.3)
        if ylim:
            ax.set_ylim(*ylim)
    for ax in axes[-1]:
        ax.set_xlabel("environment steps")
    fig.suptitle(f"PPO gate-progress, {run_dir.name}", fontsize=11)
    fig.tight_layout()
    path = Path(out) if out else run_dir / "curves.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"Wrote {path}")
    return path


if __name__ == "__main__":
    fire.Fire({"plot": plot})
