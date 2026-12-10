#!/usr/bin/env bash
# Set up a Linux (or WSL2) machine with an NVIDIA GPU: the lab PC (GTX 1660 Super)
# or a rented instance. See docs/setup-cuda.md for what to install first.
# STATUS: written 2026-12-04, renamed and generalised 2026-12-10, NOT yet run on a
# real NVIDIA machine. Keep setup.log; note anything that had to be changed.
#
# Needs: NVIDIA driver, CUDA toolkit with nvcc, git, curl, a C++ compiler.
# Run from the repository root:
#     bash scripts/setup_gpu.sh 2>&1 | tee setup.log
# Optional: CUDA_ARCH=75 (GTX 16xx/RTX 20xx; default: detect), JOBS=4 (build jobs).
set -euo pipefail
CUDA_ARCH=${CUDA_ARCH:-native}
JOBS=${JOBS:-$(nproc)}
export CMAKE_BUILD_PARALLEL_LEVEL=$JOBS

LLAMA_COMMIT=a956a852c9c8bc1fb07206364838ddef299178c0   # docs/pins.md
BFCL_COMMIT=6ea57973c7a6097fd7c5915698c54c17c5b1b6c8    # docs/pins.md
PYTHON_VERSION=3.14.7                                    # docs/pins.md (MacBook)

echo "== 1. Hardware and toolchain"
command -v nvidia-smi >/dev/null || { echo "STOP: nvidia-smi not found (no NVIDIA driver visible)"; exit 1; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
if ! command -v nvcc >/dev/null && [ -x /usr/local/cuda/bin/nvcc ]; then
  export PATH="/usr/local/cuda/bin:$PATH"
fi
command -v nvcc >/dev/null || { echo "STOP: nvcc not found; install the CUDA toolkit (docs/setup-cuda.md)"; exit 1; }
nvcc --version | tail -1
command -v c++ >/dev/null || { echo "STOP: no C++ compiler; sudo apt install build-essential"; exit 1; }
df -h . | tail -1
free_gb=$(df -Pk . | awk 'NR==2 {print int($4/1048576)}')
[ "$free_gb" -ge 60 ] || echo "WARNING: only ${free_gb} GB free; the 7B files need about 34 GB, 60 GB is safer"
case "$(pwd)" in /mnt/*) echo "WARNING: repository is on a Windows drive (/mnt/...). Hashing 34 GB there is very slow; clone into ~ instead.";; esac
grep -qi microsoft /proc/version 2>/dev/null && echo "Running under WSL2"
free -g | head -2
echo "CPU threads: $(nproc), build jobs: $JOBS, CUDA arch: $CUDA_ARCH"

echo "== 2. Python $PYTHON_VERSION through uv (cloud images ship older Pythons)"
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
uv python install "$PYTHON_VERSION"
uv venv --allow-existing --python "$PYTHON_VERSION" .venv

echo "== 3. Packages; llama-cpp-python compiled with CUDA (slowest step, 10-25 min)"
# "native" compiles kernels only for this machine's GPU, which cuts the build time.
# If detection fails (for example no GPU visible during the build), set CUDA_ARCH=75.
CMAKE_ARGS="-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=$CUDA_ARCH" uv pip install --python .venv/bin/python \
  --no-cache --no-binary llama-cpp-python -r requirements.txt
uv pip install --python .venv/bin/python -e .
.venv/bin/python -c "import llama_cpp; assert llama_cpp.__version__ == '0.3.37'; \
assert llama_cpp.llama_supports_gpu_offload(), 'built without GPU support'; print('llama_cpp', llama_cpp.__version__, 'GPU ok')"

echo "== 4. BFCL at the pinned commit"
mkdir -p third_party
if [ ! -d third_party/gorilla ]; then
  git clone -q https://github.com/ShishirPatil/gorilla.git third_party/gorilla
fi
git -C third_party/gorilla checkout -q "$BFCL_COMMIT"

echo "== 5. llama-quantize at the pinned commit (CPU build; quantizing does not need the GPU)"
if [ ! -x third_party/llama.cpp/build/bin/llama-quantize ]; then
  mkdir -p third_party/llama.cpp && cd third_party/llama.cpp
  git init -q && git remote add origin https://github.com/ggml-org/llama.cpp.git
  git fetch -q --depth 1 origin "$LLAMA_COMMIT" && git checkout -q FETCH_HEAD
  ../../.venv/bin/cmake -S . -B build -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DCMAKE_BUILD_TYPE=Release
  ../../.venv/bin/cmake --build build --target llama-quantize -j "$JOBS"
  cd ../..
fi

echo "== 6. Tests and split check"
.venv/bin/pytest -q
.venv/bin/python scripts/make_splits.py --check

echo "== Setup finished. Next steps: docs/setup-cuda.md, section 'Runs'."
