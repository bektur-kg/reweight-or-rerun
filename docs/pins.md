# Pins

Everything a result depends on, with the exact version. Change a pin only on purpose, and record it in `deviations.md` once the protocol is frozen.

| Thing | Pin | How it was obtained |
|---|---|---|
| Python | 3.14.7 (MacBook) | `python3 --version` |
| Python packages | `requirements.txt` | `pip freeze` on 2026-11-17 |
| llama-cpp-python | 0.3.37 | built from source on the MacBook. Note (2026-12-10): despite `CMAKE_ARGS="-DGGML_METAL=OFF"`, the installed build contains the Metal backend (`libggml-metal.dylib`). With `n_gpu_layers: 0`, as in every MacBook run, it is not used (Metal compute buffer 0 MiB, checked on the 1.5B Q4_K_S file on 2026-12-10), so the MacBook results are CPU results. On the lab PC: built with CUDA, see `setup-cuda.md` |
| llama.cpp | `a956a852c9c8bc1fb07206364838ddef299178c0` | the commit vendored by llama-cpp-python v0.3.37 (GitHub API, `vendor/llama.cpp` at tag `v0.3.37`) |
| llama-quantize | built from the llama.cpp commit above | see below |
| BFCL (gorilla) | `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8` (23 Mar 2026), data files `BFCL_v4_*` | `git clone --depth 1` on 2026-11-17 |
| Qwen2.5-1.5B-Instruct-GGUF | revision `91cad51170dc346986eccefdc2dd33a9da36ead9` | `configs/models.yaml` |
| Qwen2.5-7B-Instruct-GGUF | revision `bb5d59e06d9551d752d08b292a50eb208b07ab1f` | `configs/models.yaml` |

Expected SHA-256 of `qwen2.5-1.5b-instruct-fp16.gguf` according to Hugging Face: `fc89e330deb3fd8fa560f1c0f35a1e2b8da96d59e13445559ed190307a6f5649` (3,560,416,288 bytes).

## Rebuilding third_party/

```
# llama.cpp at the pinned commit, quantize tool only
mkdir -p third_party/llama.cpp && cd third_party/llama.cpp
git init -q && git remote add origin https://github.com/ggml-org/llama.cpp.git
git fetch --depth 1 origin a956a852c9c8bc1fb07206364838ddef299178c0 && git checkout FETCH_HEAD
cmake -S . -B build -DGGML_METAL=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF \
      -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-quantize -j 8

# BFCL
git clone https://github.com/ShishirPatil/gorilla.git third_party/gorilla
git -C third_party/gorilla checkout 6ea57973c7a6097fd7c5915698c54c17c5b1b6c8
```

`cmake` comes from the virtual environment (`.venv/bin/cmake`).

## Slow connection

`hf_hub_download` stalled on this network on 2026-11-17. A resumable download works:

```
curl -L -C - --retry 50 --retry-all-errors -o FILE.partial \
  https://huggingface.co/<repo>/resolve/<revision>/<file> && mv FILE.partial FILE
```

`scripts/prepare_models.py` skips the download when the file is already in `models/<model>/`. Compare its SHA-256 with the value above.
