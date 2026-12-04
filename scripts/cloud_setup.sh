#!/usr/bin/env bash
# Set up a rented Linux GPU instance for the G3 pilot.
# STATUS: written 2026-12-04, NOT yet run on a real instance. Keep setup.log;
# note anything that had to be changed.
#
# Needs: an NVIDIA GPU with 24 GB, a CUDA *devel* image (nvcc present),
# git, curl, a C++ compiler. Run from the repository root:
#     bash scripts/cloud_setup.sh 2>&1 | tee setup.log
set -euo pipefail

LLAMA_COMMIT=a956a852c9c8bc1fb07206364838ddef299178c0   # docs/pins.md
BFCL_COMMIT=6ea57973c7a6097fd7c5915698c54c17c5b1b6c8    # docs/pins.md
PYTHON_VERSION=3.14.7                                    # docs/pins.md (MacBook)

echo "== 1. Hardware and toolchain"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
nvcc --version | tail -1
df -h . | tail -1
nproc

echo "== 2. Python $PYTHON_VERSION through uv (cloud images ship older Pythons)"
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
uv python install "$PYTHON_VERSION"
uv venv --python "$PYTHON_VERSION" .venv

echo "== 3. Packages; llama-cpp-python compiled with CUDA (slowest step, 10-25 min)"
# "native" compiles kernels only for this machine's GPU, which cuts the build time.
CMAKE_ARGS="-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=native" uv pip install --python .venv/bin/python \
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
  ../../.venv/bin/cmake --build build --target llama-quantize -j "$(nproc)"
  cd ../..
fi

echo "== 6. Tests and split check"
.venv/bin/pytest -q
.venv/bin/python scripts/make_splits.py --check

echo "== Setup finished. Next: .venv/bin/python scripts/prepare_models.py --model qwen2.5-7b"
