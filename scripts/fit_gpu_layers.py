"""Find how many layers of each format fit on this machine's GPU.

Usage:
    python scripts/fit_gpu_layers.py --model qwen2.5-7b
    python scripts/fit_gpu_layers.py --model qwen2.5-7b --formats FP16 Q8_0

Why: the lab PC's GTX 1660 Super has 6 GB. Of the 7B files only Q4_K_S
(about 4.5 GB) can sit fully on it; FP16, Q8_0 and Q6_K must keep some
layers on the CPU. n_gpu_layers says how many of the model's layers go to
the GPU (-1 = all of them, including the output layer).

How: each attempt runs in a fresh child process, because a CUDA
out-of-memory error inside llama.cpp can abort the whole process instead of
raising a Python exception. An attempt loads the file with the plan's
context settings, pushes one full n_batch of tokens through the network and
then one more token. It passes if the child exits cleanly. The largest
passing value is found by binary search.

The output is a YAML block to paste into the `gpu_layers:` section of
configs/labpc_7b.yaml. One margin layer is taken off when not every layer
fits, so that the desktop or another program taking a little VRAM later
does not crash a long run.
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

FORMATS = ["FP16", "Q8_0", "Q6_K", "Q4_K_S"]


def child(path: str, n_gpu_layers: int, n_ctx: int, n_batch: int) -> None:
    """Runs inside the child process. Exits non-zero (or crashes) if it does not fit."""
    from llama_cpp import Llama

    from ror import backend

    # Same settings as backend.load, but verbose, so llama.cpp's own message
    # (for example "cudaMalloc failed: out of memory") reaches stderr.
    llm = Llama(model_path=path, n_ctx=n_ctx, n_gpu_layers=n_gpu_layers, n_batch=n_batch,
                n_ubatch=n_batch, logits_all=False, verbose=True)
    # Ordinary text; the content does not matter. (A run of end-of-sequence tokens
    # makes llama_decode return -3, so it cannot be used as filler.)
    ids = backend.tokenize(llm, "The function returns the weather for a city. " * 200)
    ids = ids[: n_batch + 1]
    backend.feed(llm, ids[:n_batch], [n_batch - 1], lambda i, row: float(row[0]))
    backend.feed(llm, ids[n_batch:], [0], lambda i, row: float(row[0]))


def fits(path: Path, n_gpu_layers: int, n_ctx: int, n_batch: int) -> bool:
    r = subprocess.run(
        [sys.executable, __file__, "--child", str(path), str(n_gpu_layers),
         str(n_ctx), str(n_batch)],
        capture_output=True, text=True,
    )
    ok = r.returncode == 0
    why = ""
    if not ok:
        # Show the cause, so an out-of-memory failure can be told apart from
        # anything else (a driver timeout, a missing file, a build problem).
        out = (r.stderr + r.stdout).splitlines()
        why = f"  (exit code {r.returncode})"
        for word in ("out of memory", "error", "failed"):
            hit = next((x.strip() for x in out if word in x.lower()), None)
            if hit:
                why = f"  ({hit[:150]})"
                break
    print(f"    n_gpu_layers={n_gpu_layers:>3}: {'fits' if ok else 'does not fit'}{why}",
          flush=True)
    return ok


def block_count(path: Path) -> int:
    from llama_cpp import Llama

    llm = Llama(model_path=str(path), vocab_only=True, verbose=False)
    key = next(k for k in llm.metadata if k.endswith(".block_count"))
    return int(llm.metadata[key])


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(sys.argv[2], *map(int, sys.argv[3:6]))
        return 0

    from ror.run import MANIFEST, model_entries

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--formats", nargs="+", default=FORMATS)
    parser.add_argument("--n-ctx", type=int, default=3072)   # the plans' setting
    parser.add_argument("--n-batch", type=int, default=512)  # the plans' setting
    args = parser.parse_args()

    result = {}
    for fmt in args.formats:
        path = MANIFEST.parent / model_entries(args.model, fmt)[0][1]["file"]
        print(f"{fmt}: {path.name}", flush=True)
        if fits(path, -1, args.n_ctx, args.n_batch):
            result[fmt] = -1
            continue
        lo, hi = 0, block_count(path)  # lo always fits (CPU only); hi is known not to
        if not fits(path, lo, args.n_ctx, args.n_batch):
            print(f"{fmt}: fails even with no GPU layers; check RAM and the error by running",
                  file=sys.stderr)
            print(f"  {sys.executable} {__file__} --child {path} 0 {args.n_ctx} {args.n_batch}",
                  file=sys.stderr)
            return 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if fits(path, mid, args.n_ctx, args.n_batch):
                lo = mid
            else:
                hi = mid
        result[fmt] = max(lo - 1, 0)  # one layer of margin

    print("\nPaste into the gpu_layers: section of configs/labpc_7b.yaml (and _exact.yaml):\n")
    print("gpu_layers:")
    for fmt, n in result.items():
        print(f"  {fmt + ':':<8} &{fmt:<7} {{n_gpu_layers: {n}}}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
