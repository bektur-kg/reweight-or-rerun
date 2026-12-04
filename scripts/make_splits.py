"""Write configs/splits.json once (decision A8). Commit the result.

Usage:
    python scripts/make_splits.py            # refuses to overwrite
    python scripts/make_splits.py --check    # recompute and compare
"""

import argparse
import json
import sys

from ror.bfcl_adapter import list_task_ids
from ror.tasks import SPLITS, make_splits

SEED = 20261204  # fixed on 2026-12-04, the day decision A8 was made


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    splits = make_splits(SEED, list_task_ids)
    text = json.dumps(splits, indent=2) + "\n"
    if args.check:
        same = SPLITS.read_text() == text
        print("OK: splits.json matches" if same else "MISMATCH: splits.json differs")
        return 0 if same else 1
    if SPLITS.exists():
        print(f"{SPLITS} exists; not overwriting. Use --check.", file=sys.stderr)
        return 1
    SPLITS.write_text(text)
    for group, s in splits["groups"].items():
        print(f"{group}: dev {len(s['dev'])}, heldout {len(s['heldout'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
