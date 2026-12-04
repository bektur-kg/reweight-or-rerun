"""Download a model's FP16 GGUF and derive the quantized formats from it.

Usage:
    python scripts/prepare_models.py --model qwen2.5-1.5b

Result: models/<model>/*.gguf plus entries in models/manifest.json.
A file gets a manifest entry only after it was written completely.
"""

import argparse
import subprocess
import sys
from pathlib import Path

import yaml
from huggingface_hub import hf_hub_download

from ror.manifest import add_entry

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "models" / "manifest.json"
QUANTIZE = ROOT / "third_party" / "llama.cpp" / "build" / "bin" / "llama-quantize"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    args = parser.parse_args()

    config = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text())
    spec = config["models"][args.model]
    out_dir = ROOT / "models" / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    source = f"{spec['repo']}@{spec['revision']}"

    # 1. Download the FP16 file(s), unless already present (for example fetched
    #    with a resumable curl on a slow connection; see docs/pins.md).
    #    hf_hub_download only returns after the whole file is on disk.
    fp16_paths = []
    for i, filename in enumerate(spec["fp16_files"], start=1):
        path = out_dir / filename
        if not path.is_file():
            path = Path(
                hf_hub_download(
                    spec["repo"], filename, revision=spec["revision"], local_dir=out_dir
                )
            )
        suffix = "" if len(spec["fp16_files"]) == 1 else f"-part{i}"
        add_entry(MANIFEST, f"{args.model}-FP16{suffix}", path, "FP16", source)
        fp16_paths.append(path)
        print(f"FP16 ready: {path.name}")

    # 2. Quantize. For a split model, llama-quantize takes the first part.
    if not QUANTIZE.is_file():
        print(f"llama-quantize not found at {QUANTIZE}; see docs/pins.md", file=sys.stderr)
        return 1
    for fmt in config["quantize_formats"]:
        final = out_dir / f"{args.model}-{fmt}.gguf"
        if not final.exists():
            partial = final.with_suffix(".partial")
            subprocess.run([str(QUANTIZE), str(fp16_paths[0]), str(partial), fmt], check=True)
            partial.rename(final)  # only a finished file gets the final name
        add_entry(MANIFEST, f"{args.model}-{fmt}", final, fmt, f"llama-quantize from {source}")
        print(f"{fmt} ready: {final.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
