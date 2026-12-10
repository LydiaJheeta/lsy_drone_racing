"""The seed replication of the G9 -> G11 chain: what is trained, from what, and judged how."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

import rl.seeds as seeds
from rl.phase1c import GRID as PHASE1C_GRID
from rl.phase2b import GRID_DELAYS, GRID_K_ENDS, cells, g9_plus_dr
from rl.seeds import (
    G9_STEPS,
    G11_STEPS,
    PLAN,
    SEED0_GRIDS,
    SEED0_RUNS,
    SEEDS,
    cfg_for,
    g9_cfg,
    g11_cfg,
    grid_facts,
    run_name,
    seed_markdown,
    seed_table,
)

ROOT = Path(__file__).resolve().parents[1]


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def scenario(delay: int, k: float, laps: int, lap_s: float = 5.5) -> dict:
    return {"scenario": f"d{delay}_k{k:g}", "delay": delay, "k_end": k, "n": 50, "laps": laps,
            "lap_rate": laps / 50, "lap_time_mean_s": lap_s, "lap_time_std_s": 0.04}


# region what is trained


def test_g9_is_the_phase_1c_cell_at_20m_without_randomization():
    cfg = g9_cfg()
    assert cfg["total_timesteps"] == G9_STEPS == 20_000_000
    assert cfg["init_from"] is None, "G9 is trained from scratch"
    assert "dr" not in cfg, "G9 is the baseline: no domain randomization"
    base = {k: v for k, v in cfg.items() if k not in {"total_timesteps", "init_from"}}
    assert base == PHASE1C_GRID["G9"], "only the length changes from phase 1c's G9"


def test_g11_is_g9_plus_randomization_at_10m():
    cfg = g11_cfg("somewhere/ckpt_final.pt")
    assert cfg["total_timesteps"] == G11_STEPS == 10_000_000
    assert cfg["dr"] is True
    assert cfg["init_from"] == "somewhere/ckpt_final.pt"
    base = {k: v for k, v in cfg.items() if k not in {"total_timesteps", "init_from", "dr"}}
    assert base == {k: v for k, v in g9_plus_dr().items() if k != "dr"}


def test_g11_warm_starts_from_its_own_seed_not_from_seed_zero():
    for seed in SEEDS:
        cfg = cfg_for("G11", seed, "results/run")
        assert cfg["init_from"] == f"results/run/G9s{seed}/ckpt_final.pt"
    assert cfg_for("G11", 1, "r")["init_from"] != cfg_for("G11", 2, "r")["init_from"]


def test_the_plan_is_each_seed_s_chain_in_order():
    assert PLAN == (("a", "G9", 1), ("b", "G11", 1), ("c", "G9", 2), ("d", "G11", 2))
    for stage, family, seed in PLAN:
        if family == "G11":
            g9_stage = next(s for s, f, sd in PLAN if f == "G9" and sd == seed)
            assert g9_stage < stage, "a seed's G9 has to be trained before its G11"


def test_the_seeds_are_new_ones():
    assert 0 not in SEEDS, "seed 0 is the chain already on disk"
    assert len(set(SEEDS)) == len(SEEDS)


def test_the_run_folders_are_named_by_family_and_seed():
    assert run_name("G9", 1) == "G9s1"
    assert run_name("G11", 2) == "G11s2"
    assert len({run_name(f, s) for _, f, s in PLAN}) == len(PLAN)


def test_the_seed_zero_runs_that_the_table_compares_against_exist():
    for family, path in {**SEED0_RUNS, **SEED0_GRIDS}.items():
        assert (ROOT / path).exists(), f"{family}: {path} is missing"
    for family, path in SEED0_GRIDS.items():
        assert (ROOT / path / "scenarios.csv").exists()


# endregion
# region refusals and wiring


def test_a_g11_without_its_g9_fails_loudly(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="G9 stage of seed 1"):
        seeds.train_one(str(tmp_path), "G11", 1)


def test_training_passes_the_seed_to_both_the_run_and_the_config(tmp_path: Path, monkeypatch):
    seen = {}

    def fake_train(name, out_dir, seed=0, device="cpu", cfg=None):
        seen.update({"name": name, "seed": seed, "cfg": cfg})
        (Path(out_dir) / name).mkdir(parents=True, exist_ok=True)
        return Path(out_dir) / name

    monkeypatch.setattr(seeds, "train_run", fake_train)
    monkeypatch.setattr(seeds, "eval_progress", lambda *a, **k: Path(tmp_path))
    seeds.train_one(str(tmp_path), "G9", 2)
    assert seen["name"] == "G9s2"
    assert seen["seed"] == 2, "the training seed is the point of the whole run"
    assert seen["cfg"]["total_timesteps"] == G9_STEPS


def test_the_grids_judge_every_run_on_the_same_worlds(tmp_path: Path, monkeypatch):
    seen = []
    for _, family, seed in PLAN:
        d = tmp_path / run_name(family, seed)
        d.mkdir(parents=True)
        (d / "ckpt_final.pt").write_bytes(b"")

    def fake_grid(ckpt, out_dir, label, **kw):
        seen.append({"label": label, "seed": kw.get("seed"), "num_envs": kw.get("num_envs")})
        return Path(out_dir)

    monkeypatch.setattr(seeds, "policy_grid", fake_grid)
    seeds.grids(str(tmp_path))
    assert [s["label"] for s in seen] == ["G9s1", "G11s1", "G9s2", "G11s2"]
    assert {s["seed"] for s in seen} == {0}, "the EVALUATION seed stays 0 for every run"
    assert {s["num_envs"] for s in seen} == {50}


def test_a_run_that_did_not_finish_is_skipped_not_invented(tmp_path: Path, monkeypatch):
    d = tmp_path / "G9s1"
    d.mkdir(parents=True)
    (d / "ckpt_final.pt").write_bytes(b"")
    seen = []
    monkeypatch.setattr(seeds, "policy_grid",
                        lambda c, o, label, **kw: seen.append(label) or Path(o))
    seeds.grids(str(tmp_path))
    assert seen == ["G9s1"]


def test_the_grid_is_phase_2b_s_twelve_cells():
    assert len(cells()) == 12
    assert len(GRID_DELAYS) * len(GRID_K_ENDS) == 12


def test_main_runs_one_stage_at_a_time_and_records_the_plan(tmp_path: Path, monkeypatch):
    calls = []
    monkeypatch.setattr(seeds, "train_one",
                        lambda o, f, s, **kw: calls.append((f, s)) or Path(o))
    monkeypatch.setattr(seeds, "grids", lambda *a, **k: calls.append("grids") or [])
    monkeypatch.setattr(seeds, "report", lambda *a, **k: calls.append("report") or Path(o := tmp_path))
    out = seeds.main(out_dir=str(tmp_path))
    assert calls == [("G9", 1), ("G11", 1), ("G9", 2), ("G11", 2), "grids", "report"]
    params = json.loads((out / "params.json").read_text())
    assert params["seeds"] == list(SEEDS)
    assert [p["family"] for p in params["plan"]] == ["G9", "G11", "G9", "G11"]
    assert set(json.loads((out / "stages.json").read_text())) == set("abcde")


def test_a_single_stage_trains_only_that_run(tmp_path: Path, monkeypatch):
    calls = []
    monkeypatch.setattr(seeds, "train_one", lambda o, f, s, **kw: calls.append((f, s)))
    monkeypatch.setattr(seeds, "grids", lambda *a, **k: calls.append("grids"))
    monkeypatch.setattr(seeds, "report", lambda *a, **k: calls.append("report"))
    seeds.main(out_dir=str(tmp_path), stages="c")
    assert calls == [("G9", 2)]


# endregion
# region the table


def test_the_grid_facts_read_the_nominal_cell_and_count_the_rest(tmp_path: Path):
    rows = [scenario(0, 1.0, 50, 5.49), scenario(0, 0.85, 50), scenario(1, 1.0, 44),
            scenario(2, 0.55, 0)]
    write(tmp_path / "scenarios.csv", rows)
    facts = grid_facts(tmp_path / "scenarios.csv")
    assert facts["nominal_lap_s"] == pytest.approx(5.49)
    assert facts["nominal_rate"] == pytest.approx(1.0)
    assert facts["cells"] == 4
    assert facts["cells_at_rate"] == 2, "44/50 = 0.88 is below 0.9"


def test_the_table_puts_the_new_seeds_beside_seed_zero(tmp_path: Path):
    write(tmp_path / "grid_G9s1" / "scenarios.csv", [scenario(0, 1.0, 50, 5.30)])
    rows = seed_table(str(tmp_path))
    keys = [(r["family"], r["train_seed"]) for r in rows]
    assert ("G9", 0) in keys and ("G11", 0) in keys, "the existing chain is the comparison"
    assert keys[-4:] == [("G9", 1), ("G11", 1), ("G9", 2), ("G11", 2)]
    g9s1 = next(r for r in rows if (r["family"], r["train_seed"]) == ("G9", 1))
    assert g9s1["nominal_lap_s"] == pytest.approx(5.30)
    g11s2 = next(r for r in rows if (r["family"], r["train_seed"]) == ("G11", 2))
    assert not g11s2["cells"], "a run that has not happened reports nothing"


def test_a_run_that_has_not_happened_says_so_rather_than_printing_a_number(tmp_path: Path):
    md = seed_markdown(seed_table(str(tmp_path)))
    assert "not run" in md
    assert md.count("not run") == 4, "the four new runs, and not the two on disk"


def test_the_seed_zero_rows_carry_the_measured_phase_2b_numbers(tmp_path: Path):
    rows = {(r["family"], r["train_seed"]): r for r in seed_table(str(tmp_path))}
    g11 = rows[("G11", 0)]
    assert g11["nominal_lap_s"] == pytest.approx(5.4924, abs=1e-3)
    assert g11["cells_at_rate"] == 9, "phase 2b measured 9 of 12 cells at or above 0.9"
    assert rows[("G9", 0)]["cells_at_rate"] == 2


# endregion
# region the night script


def script_body() -> str:
    """The script with its header comment stripped: what actually runs."""
    text = (ROOT / "rl" / "run_seeds.sh").read_text()
    return "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith("#"))


def test_the_script_maps_every_stage_to_its_run():
    body = " ".join(script_body().split())
    for stage, family, seed in PLAN:
        assert f'{stage}) args=(train_one --out_dir="$OUT" --family={family} --seed={seed})' in body
    assert 'e) args=(main --out_dir="$OUT" --stages=e)' in body


def test_the_start_and_watch_commands_are_in_the_header():
    text = (ROOT / "rl" / "run_seeds.sh").read_text()
    header = text[: text.index("set -u")]
    assert "setsid nohup bash rl/run_seeds.sh" in header
    assert "rl.seeds status" in header
    assert "tail -f" in header


def test_the_script_runs_one_python_process_a_stage_and_backgrounds_nothing():
    body = script_body()
    assert body.count("python -m rl.seeds") == 1, "one PY array, reused per stage"
    assert " &\n" not in body and not body.rstrip().endswith("&"), (
        "nothing inside the script is backgrounded: the stages are sequential"
    )
    assert body.count("t0=$SECONDS") == 1 and "SECONDS - t0" in body, "each stage is timed"


# endregion
