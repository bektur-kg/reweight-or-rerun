# Reweight or Rerun

Code for the bachelor thesis "Reweight or Rerun? Accuracy and Cost of Offline Evaluation for Quantized Tool-Calling Agents" (Bektur Toktobekov, Ala-Too International University, 2026–2027).

- `docs/pins.md`: exact versions of everything the results depend on.

## Setup

```
python3 -m venv .venv
CMAKE_ARGS="-DGGML_METAL=OFF" .venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .
.venv/bin/pytest -q
```

For the lab PC (GTX 1660 Super, CUDA) see `docs/setup-cuda.md`: setup, the 1.5B rehearsal and the 7B pilot (`configs/labpc_*.yaml`).
