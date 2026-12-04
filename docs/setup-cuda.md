# CUDA setup on the university PC (GTX 1660 Super)

**Status: written, not yet tested on that machine.** The operating system of the PC is not known yet. Record what actually worked here.

## Needed first

- NVIDIA driver and CUDA Toolkit (check with `nvidia-smi` and `nvcc --version`).
- A C++ compiler: Visual Studio Build Tools on Windows, `build-essential` on Linux.
- Python 3.10 or newer, git.

## Steps

```
git clone <this repository> reweight-or-rerun && cd reweight-or-rerun
python -m venv .venv
```

Install with the CUDA flag. Only `llama-cpp-python` is compiled differently from the MacBook.

Linux:
```
CMAKE_ARGS="-DGGML_CUDA=on" .venv/bin/pip install --no-cache-dir -r requirements.txt
.venv/bin/pip install -e .
```

Windows PowerShell:
```
$env:CMAKE_ARGS="-DGGML_CUDA=on"
.venv\Scripts\pip install --no-cache-dir -r requirements.txt
.venv\Scripts\pip install -e .
```

Then follow "Rebuilding third_party/" in `docs/pins.md` (use `-DGGML_CUDA=on` instead of `-DGGML_METAL=OFF`), run `scripts/prepare_models.py --model qwen2.5-1.5b`, and check:

```
pytest -q
python scripts/smoke_logits.py --model qwen2.5-1.5b
```

To use the GPU, `ror.backend.load` takes `n_gpu_layers`; `-1` puts every layer on the GPU. The 1.5B FP16 model is about 3.6 GB and should fit in 6 GB together with a 2,048-token context. That is an estimate until measured.

## What to write down

- `nvidia-smi` output, CUDA version, compiler version.
- Whether the quantized files have the same SHA-256 as on the MacBook (`python -m ror.manifest models/manifest.json`). If they differ, quantization is not bit-reproducible across machines, and all formats must be produced on one machine.
- Tokens per second for generation and for rescoring.
- Whether CPU and GPU log probabilities for the same tokens agree, and by how much.
