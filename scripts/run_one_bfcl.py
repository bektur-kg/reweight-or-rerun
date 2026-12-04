"""Run one BFCL task end to end with one model file and print the score.

Usage:
    python scripts/run_one_bfcl.py --name qwen2.5-1.5b-FP16 --task simple_python_0
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from ror import backend
from ror.bfcl_adapter import build_prompt, load_task, score
from ror.sampling import generate

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "models" / "manifest.json"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="manifest entry name")
    parser.add_argument("--task", default="simple_python_0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=256)
    args = parser.parse_args()

    entry = json.loads(MANIFEST.read_text())[args.name]
    llm = backend.load(MANIFEST.parent / entry["file"], n_ctx=2048)
    task = load_task(args.task)
    prompt_ids = backend.tokenize(llm, build_prompt(task, backend.chat_template(llm)))

    stops = backend.stop_ids(llm)
    tokens, logps, reason = generate(
        llm, prompt_ids, args.temperature, args.max_tokens,
        np.random.default_rng(args.seed), stops,
    )
    text = backend.detokenize(llm, [t for t in tokens if t not in stops])
    print("prompt tokens:", len(prompt_ids), "| generated:", len(tokens), "| stop:", reason)
    print("sum log p:", round(sum(logps), 4))
    print("output:", text)
    print("success:", score(task, text))
    return 0


if __name__ == "__main__":
    sys.exit(main())
