"""Task selection and the development / held-out split (decision A8).

configs/splits.json is made once by scripts/make_splits.py and committed.
Runs read task IDs only from that file, never from the BFCL data directly.

Held-out tasks stay held out (proposal 3.6 and 3.7): they can be loaded
only after docs/protocol-frozen.md exists (gate G5).
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ROOT / "configs" / "splits.json"
FROZEN = ROOT / "docs" / "protocol-frozen.md"

# Decision A8: per category, how many tasks are drawn. 20% of each goes to development.
PLAN = {"single_turn": {"simple_python": 100, "multiple": 100}}
DEV_FRACTION = 0.2


def make_splits(seed: int, list_ids) -> dict:
    """Draw tasks per category with a fixed seed and split them 20 / 80.

    list_ids(category) returns all task IDs of that category in file order.
    """
    rng = np.random.default_rng(seed)
    groups = {}
    for group, categories in PLAN.items():
        dev, heldout = [], []
        for category, n in categories.items():
            ids = list_ids(category)
            if n > len(ids):
                raise ValueError(f"{category} has {len(ids)} tasks, {n} requested")
            chosen = [ids[i] for i in rng.permutation(len(ids))[:n]]
            n_dev = round(n * DEV_FRACTION)
            dev += chosen[:n_dev]
            heldout += chosen[n_dev:]
        groups[group] = {"dev": dev, "heldout": heldout}
    return {"seed": seed, "plan": PLAN, "dev_fraction": DEV_FRACTION, "groups": groups}


def load_split(group: str, split: str, splits_path=SPLITS, frozen_path=FROZEN) -> list[str]:
    """Task IDs of one group and split. Refuses held-out before the freeze."""
    if split not in ("dev", "heldout"):
        raise ValueError(f"split must be 'dev' or 'heldout', got {split!r}")
    if split == "heldout" and not Path(frozen_path).exists():
        raise PermissionError(
            "held-out tasks are locked until docs/protocol-frozen.md is committed (gate G5)"
        )
    return json.loads(Path(splits_path).read_text())["groups"][group][split]
