# Lab PC: setup and runs (GTX 1660 Super, 6 GB VRAM, 32 GB RAM)

**Status (2026-12-10): written, not yet tested on the lab PC.** The operating system of the lab PC is not known yet. Write down what actually worked, and what you had to change, at the end of this file.

Decided 2026-12-10: the G3 pilot on the 7B model runs here instead of on a rented GPU (no cloud spending before the pre-defence). The 7B FP16 file is about 15 GB and the card has 6 GB, so FP16, Q8_0 and Q6_K keep some layers on the CPU. Only Q4_K_S fits fully. That makes the runs slower and the arithmetic a CPU/GPU mix. The plan files handle both points.

**No keys or accounts are needed.** The GitHub repository is public, and both Qwen2.5 GGUF repositories on Hugging Face are public and not gated (checked 2026-12-10). The only thing you may need is **admin rights** on the lab PC to install WSL2 or the CUDA toolkit. If you don't have them, ask the lab administrator to do step 0 for you.

## 0. Find out what the PC has

Run in a terminal (PowerShell on Windows):

```
nvidia-smi
```

It should list "NVIDIA GeForce GTX 1660 SUPER", a driver version and "CUDA Version: 12.x" or newer. Send that output to the assistant. Then follow **A** (Windows) or **B** (Linux).

Also check free disk space: you need **about 60 GB** (7B files 34 GB, 1.5B files 8 GB, build files and Python packages).

### A. Windows: use WSL2 (recommended over native Windows)

WSL2 runs a real Ubuntu inside Windows, and the GPU works in it through the normal Windows NVIDIA driver. All scripts in this repository are bash scripts, so this is the shortest path.

1. In PowerShell **as administrator**: `wsl --install -d Ubuntu-24.04`, reboot, then open "Ubuntu" from the Start menu and create a Linux user name and password.
2. Give WSL enough memory. The FP16 7B file is mostly held in RAM, and WSL gets only half of the PC's RAM by default. Create the file `C:\Users\<you>\.wslconfig` with:
   ```
   [wsl2]
   memory=24GB
   ```
   Then run `wsl --shutdown` in PowerShell and open Ubuntu again.
3. In Ubuntu, check that the GPU is visible: `nvidia-smi`. It should show the same card.
4. Install the build tools and the CUDA **toolkit** (the compiler, not a driver):
   ```
   sudo apt update && sudo apt install -y build-essential git curl tmux
   wget https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb
   sudo dpkg -i cuda-keyring_1.1-1_all.deb
   sudo apt update && sudo apt install -y cuda-toolkit-12-8
   ```
   **Do not** install a package named `cuda`, `cuda-drivers` or `nvidia-driver-*` inside WSL. It would replace the driver that Windows provides, and the GPU would stop working in WSL.
5. Clone the repository **inside the Linux home folder**, not under `/mnt/c/...` (reading 34 GB of model files through `/mnt/c` is very slow):
   ```
   cd ~ && git clone https://github.com/bektur-kg/reweight-or-rerun.git && cd reweight-or-rerun
   ```

Native Windows without WSL is possible, but every script would have to be translated by hand: Visual Studio 2022 Build Tools (C++), the CUDA 12.x toolkit, then the commands of `scripts/setup_gpu.sh` in PowerShell, with `$env:CMAKE_ARGS="-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=75"`. Use it only if WSL2 is not allowed on the lab PC.

### B. Linux (Ubuntu 22.04 or 24.04)

1. `nvidia-smi` must work (the driver is installed). Don't reinstall the driver.
2. Install build tools and the CUDA toolkit from NVIDIA's repository (Ubuntu's own `nvidia-cuda-toolkit` is often too old). Use `ubuntu2404` or `ubuntu2204` in the URL to match your system:
   ```
   sudo apt update && sudo apt install -y build-essential git curl tmux
   wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
   sudo dpkg -i cuda-keyring_1.1-1_all.deb
   sudo apt update && sudo apt install -y cuda-toolkit-12-8
   ```
3. Clone: `cd ~ && git clone https://github.com/bektur-kg/reweight-or-rerun.git && cd reweight-or-rerun`

## 1. Build everything (about 30–60 min, mostly compiling)

From the repository root, in Ubuntu or Linux:

```
CUDA_ARCH=75 bash scripts/setup_gpu.sh 2>&1 | tee setup.log
```

`CUDA_ARCH=75` is the GTX 1660 Super's architecture (Turing). The script checks the GPU and `nvcc`, installs Python 3.14.7 with `uv`, compiles llama-cpp-python with CUDA, clones BFCL at the pinned commit, builds `llama-quantize`, then runs the tests and checks the task split. It stops with a `STOP:` line if something is missing. If the compiler runs out of memory, run it again with `JOBS=4` in front.

## 2. Rehearsal on the 1.5B model (about 1 hour)

This proves the whole pipeline on this machine before the long run, and measures Finding 1 and G2 on a GPU for the first time. The 1.5B model fits fully in 6 GB. It is a debugging model, so these numbers are never reported as results, but they go into STATUS.

```
.venv/bin/python scripts/prepare_models.py --model qwen2.5-1.5b
git diff models/manifest.json
.venv/bin/python -m ror.run configs/labpc_1.5b.yaml --smoke 3
.venv/bin/python -m ror.run configs/labpc_1.5b.yaml
.venv/bin/python analysis/pilot_report.py configs/labpc_1.5b.yaml
```

- `prepare_models.py` downloads the FP16 file (3.6 GB) and makes the three quantized files with the pinned `llama-quantize`.
- `git diff models/manifest.json` answers an open question: **if it shows no change**, quantizing gives bit-identical files on the MacBook and the lab PC. **If the Q8_0/Q6_K/Q4_K_S hashes changed**, quantization is not reproducible across machines. Write down which, then keep the lab PC's manifest for runs on the lab PC.
- Read `analysis/out/lab15/report.md`. Check: no non-finite values; the G2 table (exact self-rescoring) passes; the Finding 1 row (batched vs exact gap) on the GPU.

## 3. The 7B pilot (G2 + G3)

### 3a. Download and quantize (about 1–2 hours, depends on the network)

```
.venv/bin/python scripts/prepare_models.py --model qwen2.5-7b
```

It downloads 15.2 GB in four parts and writes Q8_0, Q6_K and Q4_K_S. Afterwards, record the four FP16 hashes from `models/manifest.json` in `docs/pins.md` and compare them with the SHA-256 values Hugging Face lists on each file's page.

### 3b. Find the GPU layer split (about 15 min)

```
.venv/bin/python scripts/fit_gpu_layers.py --model qwen2.5-7b
```

For each format it tries how many of the 28 layers fit on the GPU (each try in a separate process, so an out-of-memory crash is harmless) and prints a `gpu_layers:` block. **Copy those four numbers into both `configs/labpc_7b.yaml` and `configs/labpc_7b_exact.yaml`**, replacing the estimates there. Close other programs that use the GPU (browser, games) before this step and during the runs.

Why each format has one fixed split: a format's generation and its exact rescoring must do the same arithmetic, or G2 fails for a reason that has nothing to do with the method. A test (`tests/test_plans.py`) checks this.

### 3c. Smoke test, then the full run

Use `tmux`, so closing the window or a dropped remote session does not stop the run (`tmux new -s pilot`; detach with Ctrl-b then d; come back with `tmux attach -t pilot`).

```
.venv/bin/python -m ror.run configs/labpc_7b.yaml --smoke 3
.venv/bin/python -m ror.run configs/labpc_7b.yaml
```

**Stop and ask** if the smoke run errors or any value is non-finite. Also look at one line of `runs/g3lab-gen-fp16-smoke/trajectories.jsonl`: `output_text` should contain a `<tool_call>` with JSON. A large FP16 placebo difference (FP16 rescoring its own logs, batched) is not a reason to stop here: with layers split between CPU and GPU it may well be large, and decision A3 in the report deals with it.

The full run is 500 generated and 1,150 scored episodes. **Time estimate: roughly 2–6 hours, not measured.** FP16 is the slowest part, because most of its layers run on the CPU. Running it overnight is safe. If it stops for any reason (power, crash, Ctrl-C), run the same command again: finished episodes are skipped.

If the GPU runs out of memory in the middle of a run (an error mentioning `out of memory` or `cudaMalloc`), lower that format's number in **both** lab plan files by 2, delete the folders of that format's runs (`rm -r runs/g3lab-*q8_0*`, for example) and start again. A run whose settings changed is refused until its old folder is gone.

### 3d. Report and decision A3

```
.venv/bin/python analysis/pilot_report.py configs/labpc_7b.yaml
```

Read `analysis/out/g3lab/report.md`. If its A3 section says to switch to exact rescoring:

```
mv analysis/out/g3lab analysis/out/g3lab-batched
.venv/bin/python -m ror.run configs/labpc_7b_exact.yaml
.venv/bin/python analysis/pilot_report.py configs/labpc_7b_exact.yaml
```

This adds about as much time as generating the FP16 logs again.

### 3e. Bring the results to the MacBook

Copy these to a USB stick or a cloud drive and put them in the same places in the MacBook's repository:

- `runs/g3lab-*/` (the `*.jsonl` files are large and stay out of git; keep a backup copy of them)
- `analysis/out/g3lab*/`
- `models/manifest.json` (now with the 7B hashes), `setup.log`, `docs/pins.md` if you edited it there

Commit from the MacBook. This way the lab PC does not need your GitHub login. After copying, check that the `output_sha256` values in each `meta.json` match the copied files (`shasum -a 256 runs/g3lab-gen-fp16/trajectories.jsonl`).

## What to write down (paste it at the end of this file)

- Operating system, `nvidia-smi` output, `nvcc --version`, compiler version.
- Anything in `setup.log` that failed and what fixed it.
- Whether the quantized hashes matched the MacBook's (step 2).
- The layer split from `fit_gpu_layers.py`.
- Wall time of the full 7B run (it is also in each `meta.json`).

## Results log

(empty until the first run on the lab PC)
