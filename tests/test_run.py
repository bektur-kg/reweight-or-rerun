import json

import pytest

from ror import tasks
from ror.run import episode_plan, read_jsonl, resolve

BACKEND = {"n_ctx": 3072, "n_batch": 512, "n_ubatch": 512, "n_gpu_layers": 0}


def plan(*runs, **defaults):
    base = {"model": "m", "temperature": 0.7, "max_tokens": 64, "group": "single_turn",
            "split": "dev", "backend": BACKEND}
    return {"defaults": {**base, **defaults}, "runs": list(runs)}


GEN = {"run_id": "a", "kind": "generate", "format": "FP16", "n_episodes": 4, "sampling_seed": 1}
SCORE = {"run_id": "s", "kind": "score", "format": "Q4_K_S", "source_run": "a",
         "rescore_mode": "batched"}


def test_resolve_merges_defaults_and_drops_keys_of_the_other_kind():
    gen, score = resolve(plan(GEN, SCORE))
    assert gen["temperature"] == 0.7 and gen["backend"] == BACKEND
    assert "temperature" not in score and "split" not in score


def test_resolve_rejects_unknown_and_missing_keys():
    with pytest.raises(ValueError, match="unknown"):
        resolve(plan({**GEN, "temprature": 1.0}))
    bad = dict(GEN)
    del bad["sampling_seed"]
    with pytest.raises(ValueError, match="missing"):
        resolve(plan(bad))


def test_two_generate_runs_cannot_share_a_sampling_seed():
    with pytest.raises(ValueError, match="sampling_seed"):
        resolve(plan(GEN, {**GEN, "run_id": "b", "format": "Q4_K_S"}))


def test_duplicate_run_ids_are_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        resolve(plan(GEN, {**GEN, "sampling_seed": 2}))


def test_episode_plan_is_deterministic_and_draws_with_replacement():
    ids = ["t0", "t1", "t2"]
    a, b = episode_plan(ids, 50, 7), episode_plan(ids, 50, 7)
    assert a == b
    assert [e["episode"] for e in a] == list(range(50))
    assert {e["task_id"] for e in a} == set(ids)
    assert len({e["seed"] for e in a}) == 50
    assert episode_plan(ids, 50, 8) != a
    assert episode_plan(ids, 10, 7) == a[:10]  # a smoke test is a prefix of the real plan


def test_read_jsonl_cuts_a_torn_last_line(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text(json.dumps({"episode": 0}) + "\n" + '{"episode": 1, "tok')
    assert read_jsonl(path) == [{"episode": 0}]
    assert path.read_text() == json.dumps({"episode": 0}) + "\n"


def test_heldout_is_locked_until_the_protocol_is_frozen(tmp_path):
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps({"groups": {"g": {"dev": ["a"], "heldout": ["b"]}}}))
    frozen = tmp_path / "protocol-frozen.md"
    assert tasks.load_split("g", "dev", splits, frozen) == ["a"]
    with pytest.raises(PermissionError):
        tasks.load_split("g", "heldout", splits, frozen)
    frozen.write_text("frozen")
    assert tasks.load_split("g", "heldout", splits, frozen) == ["b"]


def test_make_splits_is_disjoint_and_twenty_percent_dev():
    ids = {"simple_python": [f"sp_{i}" for i in range(400)],
           "multiple": [f"m_{i}" for i in range(200)]}
    s = tasks.make_splits(3, ids.__getitem__)["groups"]["single_turn"]
    assert len(s["dev"]) == 40 and len(s["heldout"]) == 160
    assert not set(s["dev"]) & set(s["heldout"])
    assert sum(t.startswith("m_") for t in s["dev"]) == 20
    assert tasks.make_splits(3, ids.__getitem__) == tasks.make_splits(3, ids.__getitem__)
