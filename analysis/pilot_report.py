"""Turn the runs of one plan file into the G3 pilot report.

Usage:
    python analysis/pilot_report.py configs/pilot_7b.yaml

Writes analysis/out/<prefix>/report.md, spread.png and CSV tables, where
<prefix> is the part of the run IDs before the first dash.

Every number comes from runs/<run_id>/*.jsonl and meta.json. Deliberately
absent: IS, SNIS and ESS estimates. Estimators must pass the toy-environment
test (G1) before they touch model output.
"""

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ror.run import RUNS, read_jsonl, resolve  # noqa: E402

A3_RATIO = 0.1  # decision A3: self drift sd must be below 1/10 of the real spread
G2_TOKEN, G2_EPISODE = 1e-4, 1e-2  # gate G2 tolerances (proposal 3.8)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def load(cfg):
    d = RUNS / cfg["run_id"]
    name = "trajectories.jsonl" if cfg["kind"] == "generate" else "scores.jsonl"
    records = sorted(read_jsonl(d / name), key=lambda r: r["episode"])
    meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else None
    return records, meta


def log_weights(source: dict, scores: list[dict]) -> tuple[np.ndarray, list[np.ndarray]]:
    """Episode log weights and per-token log ratios: target minus logging policy."""
    total, per_token = [], []
    for s in scores:
        ref = np.array(source[s["episode"]]["logp_ref"], dtype=np.float64)
        tgt = np.array(s["logp_target"], dtype=np.float64)
        per_token.append(tgt - ref)
        total.append(float(np.sum(tgt) - np.sum(ref)))
    return np.array(total), per_token


def fmt(x, digits=3):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x:.{digits}g}" if isinstance(x, float) else str(x)


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(fmt(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main(plan_path: str) -> int:
    configs = resolve(yaml.safe_load(Path(plan_path).read_text()))
    prefix = configs[0]["run_id"].split("-")[0]
    out = ROOT / "analysis" / "out" / prefix
    out.mkdir(parents=True, exist_ok=True)

    gens = {c["run_id"]: c for c in configs if c["kind"] == "generate"}
    scores = [c for c in configs if c["kind"] == "score"]
    data = {c["run_id"]: load(c) for c in configs}
    missing = [rid for rid, (recs, _) in data.items() if not recs]
    ref_id = next(rid for rid, c in gens.items() if c["format"] == "FP16")
    ref = {r["episode"]: r for r in data[ref_id][0]}
    lines = [f"# G3 pilot report: `{plan_path}`", ""]
    if missing:
        lines += [f"**Incomplete:** no records yet for {', '.join(missing)}.", ""]

    # --- inventory
    inv = []
    for c in configs:
        recs, meta = data[c["run_id"]]
        last = meta["sessions"][-1] if meta else {}
        inv.append([c["run_id"], c["kind"], c["format"], len(recs),
                    sum(r.get("nonfinite", False) for r in recs),
                    (last.get("git", {}).get("commit") or "")[:8],
                    last.get("git", {}).get("dirty") if meta else "",
                    (last.get("host") or {}).get("gpu") or "CPU"])
    lines += ["## Runs", "", table(
        ["run", "kind", "format", "episodes", "non-finite", "commit", "dirty", "device"], inv), ""]

    # --- live success and failure types
    live = []
    for rid, c in gens.items():
        recs = data[rid][0]
        n, k = len(recs), sum(r["reward"] for r in recs)
        lo, hi = wilson(k, n)
        rate = lambda key: sum(r[key] for r in recs) / n if n else math.nan  # noqa: E731
        live.append([c["format"], n, k, k / n if n else math.nan, lo, hi,
                     rate("missed_call"), rate("out_of_list_tool"), rate("schema_invalid"),
                     float(np.mean([r["n_generated"] for r in recs])) if n else math.nan,
                     sum(r["stop_reason"] == "max_tokens" for r in recs)])
    head = ["format", "n", "successes", "success rate", "Wilson lo", "Wilson hi",
            "missed call", "out-of-list", "schema-invalid", "mean tokens", "hit cap"]
    write_csv(out / "live_success.csv", head, live)
    lines += ["## Live success by format (development tasks)", "",
              "Episodes draw tasks with replacement, so the interval ignores task clustering. "
              "It is a pilot sanity check, not a result.", "", table(head, live), ""]

    # --- log-weight spread on FP16 logs (batched)
    # One scoring run per target on FP16's logs: batched if present, else exact
    # (the exact addendum plan has only exact runs).
    on_ref = {}
    for c in sorted((c for c in scores if c["source_run"] == ref_id),
                    key=lambda c: c["rescore_mode"] != "batched"):
        on_ref.setdefault(c["format"], c)
    modes = sorted({c["rescore_mode"] for c in on_ref.values()})
    spread_rows, per_token_by_fmt, real_sd = [], {}, {}
    for f, c in on_ref.items():
        lw, per_tok = log_weights(ref, data[c["run_id"]][0])
        if not len(lw):
            continue
        per_token_by_fmt[f] = per_tok
        real_sd[f] = float(np.std(lw, ddof=1)) if len(lw) > 1 else math.nan
        tok = np.concatenate(per_tok)
        spread_rows.append([f, len(lw), float(np.mean(lw)), real_sd[f], float(np.median(lw)),
                            float(np.min(lw)), float(np.max(lw)), float(np.mean(np.abs(lw) > 1)),
                            float(np.std(tok, ddof=1)) if len(tok) > 1 else math.nan])
    head = ["target", "episodes", "mean log w", "sd log w", "median", "min", "max",
            "share |log w| > 1", "per-token sd"]
    write_csv(out / "log_weight_spread.csv", head, spread_rows)
    lines += [f"## Log-weight spread on FP16's logs ({', '.join(modes)} rescoring)", "",
              "log w = sum of target log probabilities minus FP16's logged ones. "
              "The FP16 row is the placebo (A11): arithmetic noise only.", "",
              table(head, spread_rows), ""]

    # --- A3 self drift
    a3_rows, switch = [], False
    quantized_sd = [v for f, v in real_sd.items() if f != "FP16" and not math.isnan(v)]
    for c in scores:
        src = gens.get(c["source_run"])
        if not src or src["format"] != c["format"] or c["rescore_mode"] != "batched":
            continue
        source = {r["episode"]: r for r in data[c["source_run"]][0]}
        lw, _ = log_weights(source, data[c["run_id"]][0])
        if len(lw) < 2:
            continue
        drift = float(np.std(lw, ddof=1))
        # FP16 has no "real spread" of its own; compare with the smallest
        # quantized spread, the strictest reading. Flagged in the report.
        against = real_sd.get(c["format"]) if c["format"] != "FP16" else (
            min(quantized_sd) if quantized_sd else math.nan)
        ratio = drift / against if against and not math.isnan(against) else math.nan
        fails = not (ratio < A3_RATIO)
        switch = switch or fails
        a3_rows.append([c["format"], len(lw), drift, against, ratio, "FAIL" if fails else "pass"])
    head = ["format", "episodes", "self-drift sd", "real spread sd", "ratio", f"< {A3_RATIO}?"]
    write_csv(out / "a3_self_drift.csv", head, a3_rows)
    verdict = ("**Switch the study to exact rescoring** (decision A3)." if switch else
               "Batched rescoring stays (decision A3).")
    lines += ["## Decision A3: self drift against real spread", "", table(head, a3_rows), "",
              verdict if a3_rows else "Not computable yet.", "",
              "Reading used for the FP16 row: its self drift is compared with the smallest "
              "quantized spread. Decisions.md does not say which spread FP16 is compared with; "
              "this is the strictest choice and is open to correction.", ""]

    # --- G2: a format rescoring its own tokens must reproduce the logged values
    g2_rows = []
    for c in scores:
        src = gens.get(c["source_run"])
        if not src or src["format"] != c["format"]:
            continue
        source = {r["episode"]: r for r in data[c["source_run"]][0]}
        lw, per_tok = log_weights(source, data[c["run_id"]][0])
        if not len(lw):
            continue
        tok_max = float(max(np.max(np.abs(x)) for x in per_tok))
        ep_max = float(np.max(np.abs(lw)))
        ok = tok_max <= G2_TOKEN and ep_max <= G2_EPISODE
        g2_rows.append([c["format"], c["rescore_mode"], len(lw), tok_max, ep_max,
                        "pass" if ok else "FAIL"])
    head = ["format", "mode", "episodes", "max per-token |diff|", "max episode |diff|",
            f"within {G2_TOKEN:g} / {G2_EPISODE:g}?"]
    write_csv(out / "g2_self_rescoring.csv", head, g2_rows)
    g2_modes = sorted({r[1] for r in g2_rows if r[0] == "FP16" and r[5] == "pass"})
    lines += ["## G2: self-rescoring tolerance", "",
              "Each row: a format rescores its own logged tokens. The difference should be zero in "
              "exact arithmetic. G2 needs FP16 within the tolerance in the mode the study uses.", "",
              table(head, g2_rows), ""]

    # --- Finding 1 on this hardware
    f1 = []
    for c in scores:
        if c["rescore_mode"] != "exact":
            continue
        twin = next((s for s in scores if s["source_run"] == c["source_run"]
                     and s["format"] == c["format"] and s["rescore_mode"] == "batched"), None)
        if not twin:
            continue
        exact = {r["episode"]: r for r in data[c["run_id"]][0]}
        batched = {r["episode"]: r for r in data[twin["run_id"]][0]}
        common = sorted(set(exact) & set(batched))
        if not common:
            continue
        tok = [max(abs(a - b) for a, b in zip(exact[e]["logp_target"], batched[e]["logp_target"]))
               for e in common]
        ep = [sum(exact[e]["logp_target"]) - sum(batched[e]["logp_target"]) for e in common]
        te = float(np.mean([exact[e]["score_seconds"] for e in common]))
        tb = float(np.mean([batched[e]["score_seconds"] for e in common]))
        f1.append([c["format"], len(common), float(max(tok)), float(np.std(ep, ddof=1))
                   if len(ep) > 1 else math.nan, te, tb, te / tb])
    head = ["format", "episodes", "max per-token |exact - batched|", "sd of episode difference",
            "exact s/episode", "batched s/episode", "exact / batched time"]
    lines += ["## Finding 1 on this hardware: exact vs batched rescoring", "", table(head, f1), ""]

    # --- throughput for G4
    tp = []
    for c in configs:
        recs, meta = data[c["run_id"]]
        if not recs:
            continue
        load_s = (meta["sessions"][0].get("load_seconds") if meta else None)
        if c["kind"] == "generate":
            gen = sum(r["gen_seconds"] for r in recs)
            pre = sum(r["prefill_seconds"] or 0 for r in recs)
            ntok = sum(r["n_generated"] for r in recs)
            tp.append([c["run_id"], c["format"], len(recs), gen / len(recs),
                       pre / len(recs), ntok / (gen - pre) if gen > pre else math.nan,
                       sum(r["prefill_tokens"] for r in recs) / pre if pre else math.nan,
                       3600 * len(recs) / gen, load_s])
        else:
            sec = sum(r["score_seconds"] for r in recs)
            tp.append([c["run_id"], c["format"], len(recs), sec / len(recs), math.nan,
                       math.nan, sum(r["scored_tokens"] for r in recs) / sec,
                       3600 * len(recs) / sec, load_s])
    head = ["run", "format", "episodes", "s/episode", "prefill s/episode", "decode tok/s",
            "prompt or scored tok/s", "episodes per hour", "load s"]
    write_csv(out / "throughput.csv", head, tp)
    lines += ["## Throughput (input to gate G4)", "",
              "Single-sequence timing (decision A4). Prefill time includes the first sample. "
              "Model loading is reported separately (proposal 3.5).", "", table(head, tp), ""]

    # --- figure: spread of cumulative log ratio against token position
    fig_ok = False
    if per_token_by_fmt:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7, 6), sharex=True,
                                      gridspec_kw={"height_ratios": [3, 1]})
        rows = []
        for f, per_tok in per_token_by_fmt.items():
            cums = [np.cumsum(x) for x in per_tok]
            T = max(len(c) for c in cums)
            sd, alive = [], []
            for t in range(T):
                vals = [c[t] for c in cums if len(c) > t]
                alive.append(len(vals))
                sd.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else math.nan)
                rows.append([f, t + 1, len(vals), sd[-1]])
            ax.plot(range(1, T + 1), sd, label=f)
            ax2.plot(range(1, T + 1), alive, label=f)
        write_csv(out / "spread_by_position.csv", ["target", "position", "episodes", "sd"], rows)
        ax.set_ylabel("sd of cumulative log ratio")
        ax.set_yscale("symlog", linthresh=1e-3)
        ax.legend()
        ax.set_title("Overlap decay: spread of log w against generated-token position")
        ax2.set_ylabel("episodes")
        ax2.set_xlabel("generated-token position")
        fig.tight_layout()
        fig.savefig(out / "spread.png", dpi=150)
        fig_ok = True
    lines += ["## Figure", "", "![spread](spread.png)" if fig_ok else "Not available yet.", ""]

    # --- G3 checklist
    has_both = all(0 < row[2] < row[1] for row in live) if live else False
    q_scored = all(f in per_token_by_fmt for f in ("Q8_0", "Q4_K_S"))
    finite = sum(row[4] for row in inv) == 0
    # An all-exact plan is A3's fallback, so it already is the exact study, even though
    # it has no self runs to recompute A3 from.
    all_exact = bool(scores) and all(c["rescore_mode"] == "exact" for c in scores)
    study_mode = "exact" if switch or all_exact else "batched"
    check = [
        [f"G2: FP16 self-rescoring within tolerance in the study's mode ({study_mode})",
         "yes" if study_mode in g2_modes else "no"],
        ["successes and failures in every format", "yes" if has_both else "no"],
        ["Q8 and Q4 scoring runs exist", "yes" if q_scored else "no"],
        ["log-ratio spread figure", "yes" if fig_ok else "no"],
        ["no non-finite log probabilities", "yes" if finite else "no"],
        ["cloud spend under $15", "check the provider's bill"],
    ]
    lines[2:2] = ["## G3 checklist", "", table(["criterion", "met"], check), ""]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {(out / 'report.md').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
