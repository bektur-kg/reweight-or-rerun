"""Checks on the real plan files in configs/."""

from pathlib import Path

import pytest
import yaml

from ror.run import resolve

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
PLANS = sorted(p for p in CONFIGS.glob("*.yaml") if "runs" in yaml.safe_load(p.read_text()))


def load(name):
    return resolve(yaml.safe_load((CONFIGS / name).read_text()))


@pytest.mark.parametrize("path", PLANS, ids=lambda p: p.name)
def test_one_backend_per_format(path):
    # A format's generation and its exact rescoring must do the same arithmetic (G2),
    # so every run of one format in one plan uses the same backend settings.
    seen = {}
    for cfg in resolve(yaml.safe_load(path.read_text())):
        key = (cfg["model"], cfg["format"])
        assert seen.setdefault(key, cfg["backend"]) == cfg["backend"], cfg["run_id"]


@pytest.mark.parametrize("batched, exact", [
    ("pilot_7b.yaml", "pilot_7b_exact.yaml"),
    ("labpc_7b.yaml", "labpc_7b_exact.yaml"),
])
def test_exact_fallback_reuses_the_same_generate_runs(batched, exact):
    # Otherwise ror.run refuses them ("differs from the plan") instead of skipping them.
    gens = lambda name: [c for c in load(name) if c["kind"] == "generate"]
    assert gens(batched) == gens(exact)


def test_lab_pc_gpu_split_is_applied():
    by_format = {c["format"]: c["backend"]["n_gpu_layers"] for c in load("labpc_7b.yaml")}
    assert set(by_format) == {"FP16", "Q8_0", "Q6_K", "Q4_K_S"}
    assert by_format["Q4_K_S"] == -1  # the only 7B file that fits fully in 6 GB
