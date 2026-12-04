"""Config-driven, seeded, resumable runs.

Usage:
    python -m ror.run configs/pilot_7b.yaml                 # every run in the file
    python -m ror.run configs/pilot_7b.yaml --only ID       # one run
    python -m ror.run configs/pilot_7b.yaml --smoke 5       # 5 episodes per run, into runs/<id>-smoke/

A plan file holds shared `defaults` and a list of `runs`. Each run is resolved
to one flat config, which is copied to runs/<run_id>/config.yaml.

kind: generate   a format plays episodes and logs its own token log probabilities
                 -> runs/<run_id>/trajectories.jsonl
kind: score      a format rescores the tokens of an earlier generate run
                 -> runs/<run_id>/scores.jsonl

Resuming: rerunning the same command skips episodes already written. The
episode plan (which task, which seed) is computed from sampling_seed alone,
so it is identical on every attempt.
"""

import argparse
import copy
import json
import math
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
MANIFEST = ROOT / "models" / "manifest.json"
EXPECTED_LLAMA_CPP_PYTHON = "0.3.37"
LLAMA_CPP_COMMIT = "a956a852c9c8bc1fb07206364838ddef299178c0"  # docs/pins.md

GENERATE_KEYS = {"run_id", "kind", "model", "format", "group", "split", "n_episodes",
                 "sampling_seed", "temperature", "max_tokens", "backend"}
SCORE_KEYS = {"run_id", "kind", "model", "format", "source_run", "rescore_mode",
              "backend", "max_episodes"}
BACKEND_KEYS = {"n_ctx", "n_batch", "n_ubatch", "n_gpu_layers"}


# ---------------------------------------------------------------- planning

def resolve(plan: dict) -> list[dict]:
    """Merge defaults into each run and check every key. Returns flat configs."""
    defaults = plan.get("defaults", {})
    out, ids, seeds = [], set(), {}
    for run in plan["runs"]:
        cfg = copy.deepcopy(defaults)
        backend = {**cfg.get("backend", {}), **run.get("backend", {})}
        cfg.update(run)
        cfg["backend"] = backend
        kind = cfg.get("kind")
        allowed = {"generate": GENERATE_KEYS, "score": SCORE_KEYS}.get(kind)
        if allowed is None:
            raise ValueError(f"{cfg.get('run_id')}: kind must be generate or score")
        cfg = {k: v for k, v in cfg.items() if k in allowed or k not in GENERATE_KEYS | SCORE_KEYS}
        unknown = set(cfg) - allowed
        required = allowed - {"max_episodes"}
        missing = required - set(cfg)
        if unknown or missing:
            raise ValueError(f"{cfg.get('run_id')}: unknown keys {unknown}, missing {missing}")
        if set(cfg["backend"]) != BACKEND_KEYS:
            raise ValueError(f"{cfg['run_id']}: backend needs exactly {sorted(BACKEND_KEYS)}")
        if cfg["run_id"] in ids:
            raise ValueError(f"duplicate run_id {cfg['run_id']}")
        ids.add(cfg["run_id"])
        if kind == "generate":
            # Independent runs need independent draws (proposal 3.3).
            if cfg["sampling_seed"] in seeds:
                raise ValueError(
                    f"{cfg['run_id']} reuses sampling_seed of {seeds[cfg['sampling_seed']]}"
                )
            seeds[cfg["sampling_seed"]] = cfg["run_id"]
        out.append(cfg)
    return out


def episode_plan(task_ids: list[str], n_episodes: int, sampling_seed: int) -> list[dict]:
    """Each episode draws a task uniformly with replacement and a fresh seed (proposal 3.3).

    Draws are made episode by episode, so a shorter plan is a prefix of a
    longer one: a smoke test of n episodes plays the first n of the real plan.
    """
    rng = np.random.default_rng(sampling_seed)
    plan = []
    for i in range(n_episodes):
        task = int(rng.integers(len(task_ids)))
        seed = int(rng.integers(2**63 - 1))
        plan.append({"episode": i, "task_id": task_ids[task], "seed": seed})
    return plan


# ---------------------------------------------------------------- files

def read_jsonl(path: Path) -> list[dict]:
    """Read complete records. A torn last line from a crash is cut off and reported."""
    if not path.exists():
        return []
    raw = path.read_bytes()
    records, good_bytes = [], 0
    for line in raw.splitlines(keepends=True):
        if not line.endswith(b"\n"):
            break
        records.append(json.loads(line))
        good_bytes += len(line)
    if good_bytes < len(raw):
        print(f"note: cutting an incomplete last line from {path.name}; that episode reruns")
        with open(path, "r+b") as f:
            f.truncate(good_bytes)
    return records


def append_jsonl(f, record: dict) -> None:
    f.write(json.dumps(record) + "\n")
    f.flush()
    os.fsync(f.fileno())


def model_entries(model: str, fmt: str) -> list[tuple[str, dict]]:
    """Manifest entries of one model file; a split FP16 file has several parts."""
    manifest = json.loads(MANIFEST.read_text())
    name = f"{model}-{fmt}"
    entries = sorted(
        (k, v) for k, v in manifest.items() if k == name or k.startswith(name + "-part")
    )
    if not entries:
        raise KeyError(f"{name} not in {MANIFEST}; run scripts/prepare_models.py first")
    return entries


def verify_entries(entries) -> None:
    from ror.manifest import sha256_file

    for name, e in entries:
        path = MANIFEST.parent / e["file"]
        if not path.is_file() or sha256_file(path) != e["sha256"]:
            raise RuntimeError(f"model file {name} missing or hash mismatch")


def git_state() -> dict:
    def git(*args):
        r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None

    status = git("status", "--porcelain", "--untracked-files=no")
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(status) if status is not None else None}


def host_state() -> dict:
    gpu = None
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        gpu = r.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        pass
    return {"hostname": platform.node(), "platform": platform.platform(),
            "python": platform.python_version(), "gpu": gpu}


# ---------------------------------------------------------------- running

def _load(cfg):
    import llama_cpp

    from ror import backend

    if llama_cpp.__version__ != EXPECTED_LLAMA_CPP_PYTHON:
        raise RuntimeError(
            f"llama-cpp-python {llama_cpp.__version__}, pinned {EXPECTED_LLAMA_CPP_PYTHON}"
        )
    entries = model_entries(cfg["model"], cfg["format"])
    verify_entries(entries)
    t = time.perf_counter()
    llm = backend.load(MANIFEST.parent / entries[0][1]["file"], **cfg["backend"])
    load_seconds = time.perf_counter() - t
    return llm, entries, load_seconds


def run_generate(cfg, out_dir: Path, limit=None) -> dict:
    from ror import backend
    from ror.bfcl_adapter import build_prompt, failure_types, load_task, score
    from ror.sampling import generate
    from ror.tasks import load_split

    plan = episode_plan(
        load_split(cfg["group"], cfg["split"]), cfg["n_episodes"], cfg["sampling_seed"]
    )[:limit]
    path = out_dir / "trajectories.jsonl"
    done = {r["episode"] for r in read_jsonl(path)}
    todo = [e for e in plan if e["episode"] not in done]
    print(f"{cfg['run_id']}: {len(done)} done, {len(todo)} to go")
    if not todo:
        return {"episodes_written": 0}
    llm, entries, load_seconds = _load(cfg)
    stops, template = backend.stop_ids(llm), backend.chat_template(llm)
    sha = [e["sha256"] for _, e in entries]
    with open(path, "a") as f:
        for ep in todo:
            task = load_task(ep["task_id"])
            prompt_ids = backend.tokenize(llm, build_prompt(task, template))
            timings = {}
            t = time.perf_counter()
            tokens, logps, reason = generate(
                llm, prompt_ids, cfg["temperature"], cfg["max_tokens"],
                np.random.default_rng(ep["seed"]), stops, timings=timings,
            )
            gen_seconds = time.perf_counter() - t
            text = backend.detokenize(llm, [x for x in tokens if x not in stops])
            finite = all(math.isfinite(x) for x in logps)
            append_jsonl(f, {
                "run_id": cfg["run_id"], "episode": ep["episode"], "task_id": ep["task_id"],
                "group": cfg["group"], "split": cfg["split"], "seed": ep["seed"],
                "model_sha256": sha, "format": cfg["format"], "backend_commit": LLAMA_CPP_COMMIT,
                "temperature": cfg["temperature"], "max_tokens": cfg["max_tokens"],
                "prompt_ids": prompt_ids, "token_ids": tokens,
                "assistant_mask": [1] * len(tokens), "logp_ref": logps,
                "stop_reason": reason, "n_generated": len(tokens), "output_text": text,
                # A non-finite log probability is a method failure, never repaired (proposal 3.4).
                "nonfinite": not finite,
                "reward": bool(score(task, text)), **failure_types(task, text),
                "gen_seconds": gen_seconds, "prefill_seconds": timings.get("prefill_seconds"),
                "prefill_tokens": len(prompt_ids),
            })
    return {"episodes_written": len(todo), "load_seconds": load_seconds,
            "backend": backend.info(llm)}


def run_score(cfg, out_dir: Path, limit=None, source_dir=None) -> dict:
    from ror import backend
    from ror.sampling import rescore

    source = read_jsonl((source_dir or RUNS / cfg["source_run"]) / "trajectories.jsonl")
    if not source:
        raise FileNotFoundError(f"no trajectories in source run {cfg['source_run']}")
    source = sorted(source, key=lambda r: r["episode"])
    n = min(x for x in (len(source), cfg.get("max_episodes"), limit) if x is not None)
    source = source[:n]
    path = out_dir / "scores.jsonl"
    done = {r["episode"] for r in read_jsonl(path)}
    todo = [r for r in source if r["episode"] not in done]
    print(f"{cfg['run_id']}: {len(done)} done, {len(todo)} to go")
    if not todo:
        return {"episodes_written": 0}
    llm, entries, load_seconds = _load(cfg)
    sha = [e["sha256"] for _, e in entries]
    with open(path, "a") as f:
        for r in todo:
            t = time.perf_counter()
            logps = rescore(llm, r["prompt_ids"], r["token_ids"], r["temperature"],
                            mode=cfg["rescore_mode"])
            score_seconds = time.perf_counter() - t
            append_jsonl(f, {
                "run_id": cfg["run_id"], "source_run": cfg["source_run"],
                "episode": r["episode"], "task_id": r["task_id"], "seed": r["seed"],
                "target_format": cfg["format"], "target_sha256": sha,
                "rescore_mode": cfg["rescore_mode"], "logp_target": logps,
                "nonfinite": not all(math.isfinite(x) for x in logps),
                "score_seconds": score_seconds,
                "scored_tokens": len(r["prompt_ids"]) + len(r["token_ids"]) - 1,
            })
    return {"episodes_written": len(todo), "load_seconds": load_seconds,
            "backend": backend.info(llm)}


def execute(cfg, smoke=None) -> Path:
    run_id = cfg["run_id"] + ("-smoke" if smoke else "")
    out_dir = RUNS / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_file = out_dir / "config.yaml"
    text = yaml.safe_dump(cfg, sort_keys=True)
    if cfg_file.exists() and cfg_file.read_text() != text:
        raise RuntimeError(f"{cfg_file} differs from the plan; a changed run needs a new run_id")
    cfg_file.write_text(text)

    started = datetime.now(timezone.utc).isoformat()
    t = time.perf_counter()
    if cfg["kind"] == "generate":
        result = run_generate(cfg, out_dir, limit=smoke)
    else:
        source_dir = RUNS / (cfg["source_run"] + ("-smoke" if smoke else ""))
        result = run_score(cfg, out_dir, limit=smoke, source_dir=source_dir)
    from ror.manifest import sha256_file

    # Raw logs stay out of git; their hash in meta.json (which is committed)
    # proves later that a copied file is the file this session wrote.
    output = out_dir / ("trajectories.jsonl" if cfg["kind"] == "generate" else "scores.jsonl")
    session = {"started": started, "wall_seconds": time.perf_counter() - t,
               "git": git_state(), "host": host_state(), **result,
               "output_sha256": sha256_file(output) if output.exists() else None}
    meta_path = out_dir / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"sessions": []}
    meta["sessions"].append(session)  # one entry per attempt, so resumes are visible
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return out_dir


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("plan")
    parser.add_argument("--only", help="run_id to execute")
    parser.add_argument("--smoke", type=int, help="episodes per run, written to <run_id>-smoke")
    args = parser.parse_args(argv)
    configs = resolve(yaml.safe_load(Path(args.plan).read_text()))
    if args.only:
        configs = [c for c in configs if c["run_id"] == args.only]
        if not configs:
            print(f"no run {args.only} in {args.plan}", file=sys.stderr)
            return 1
    if git_state()["dirty"]:
        print("warning: uncommitted changes; meta.json will record dirty=true", file=sys.stderr)
    for cfg in configs:
        out = execute(cfg, smoke=args.smoke)
        print(f"{cfg['run_id']}: done -> {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
