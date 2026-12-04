"""Smoke test: every format loads, generates, and can score tokens.

Usage:
    python scripts/smoke_logits.py --model qwen2.5-1.5b

For each format it prints:
  self   largest |difference| between a token's log probability at
         generation time and when the same model scores it again
         (should be about zero);
  logw   log importance weight of the FP16 episode under this format,
         i.e. sum(log p_format) - sum(log p_fp16). Zero means the two
         models find the episode equally likely.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from ror import backend
from ror.manifest import verify
from ror.sampling import generate, rescore

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "models" / "manifest.json"
TEMPERATURE = 0.7
PROMPT = (
    "<|im_start|>user\nExplain in two sentences why the sky is blue.<|im_end|>\n"
    "<|im_start|>assistant\n"
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-tokens", type=int, default=32)
    args = parser.parse_args()

    bad = verify(MANIFEST)
    if bad:
        print("manifest mismatch:", bad, file=sys.stderr)
        return 1
    manifest = json.loads(MANIFEST.read_text())
    files = {
        e["format"]: MANIFEST.parent / e["file"]
        for name, e in manifest.items()
        if name.startswith(args.model + "-")
    }

    fp16_tokens = fp16_logps = prompt_ids = None
    ok = True
    for fmt in ["FP16", "Q8_0", "Q6_K", "Q4_K_S"]:
        llm = backend.load(files[fmt], n_ctx=512)
        if prompt_ids is None:
            prompt_ids = backend.tokenize(llm, PROMPT)
        rng = np.random.default_rng(0)
        tokens, logps, reason = generate(
            llm, prompt_ids, TEMPERATURE, args.max_tokens, rng, backend.stop_ids(llm)
        )
        again = rescore(llm, prompt_ids, tokens, TEMPERATURE)
        self_diff = max(abs(a - b) for a, b in zip(logps, again))
        if fmt == "FP16":
            fp16_tokens, fp16_logps = tokens, logps
            print("FP16 text:", repr(backend.detokenize(llm, tokens)))
        cross = rescore(llm, prompt_ids, fp16_tokens, TEMPERATURE)
        logw = sum(cross) - sum(fp16_logps)
        finite = all(math.isfinite(x) for x in logps + again + cross)
        ok = ok and finite
        print(
            f"{fmt:7s} tokens={len(tokens):3d} stop={reason:10s} "
            f"self={self_diff:.2e} logw={logw:+.4f} finite={finite}"
        )
        del llm
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
