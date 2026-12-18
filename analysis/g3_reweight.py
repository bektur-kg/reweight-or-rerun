"""Weighted estimates for the G3 lab pilot (decision A17).

Usage:
    python analysis/g3_reweight.py [--runs DIR] [--out DIR]

For each target format, FP16's 200 logged answers are weighted by the target's
exact rescoring (A3), and SNIS (main, A10) and IS estimate the target's success
rate. Next to them: the target's own live success and the unweighted FP16 score.
Descriptive only: development tasks, one batch per format, no test, no threshold.

Writes <out>/report.md and <out>/weighted.csv. Stops with exit code 1 if the
FP16-on-FP16 placebo does not reproduce FP16's own success rate exactly.
"""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ror.estimators import live_estimate  # noqa: E402
from ror.run import read_jsonl  # noqa: E402
from ror.weighting import pair, summarise  # noqa: E402

REF_RUN = "g3lab-gen-fp16"
# (target, exact score run on FP16's logs, the target's own live run)
TARGETS = [
    ("FP16", "g3lab-exact-fp16-on-fp16", "g3lab-gen-fp16"),  # placebo (A11)
    ("Q8_0", "g3lab-exact-q8_0-on-fp16", "g3lab-gen-q8_0"),
    ("Q6_K", "g3lab-exact-q6_k-on-fp16", "g3lab-gen-q6_k"),
    ("Q4_K_S", "g3lab-exact-q4_k_s-on-fp16", "g3lab-gen-q4_k_s"),
]


def records(runs: Path, run_id: str) -> tuple[list[dict], dict]:
    d = runs / run_id
    name = "scores.jsonl" if (d / "scores.jsonl").exists() else "trajectories.jsonl"
    path = d / name
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    meta = json.loads((d / "meta.json").read_text())["sessions"][-1]
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    return read_jsonl(path), {"run": run_id, "file": name, "sha256": sha[:12],
                              "commit": (meta.get("git") or {}).get("commit", "")[:8],
                              "dirty": (meta.get("git") or {}).get("dirty")}


def f(x, d=3):
    return "n/a" if x != x else f"{x:.{d}f}"


def interval(e, d=3):
    return f"{f(e.value, d)} [{f(e.lo, d)}, {f(e.hi, d)}]"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=ROOT / "runs")
    ap.add_argument("--out", type=Path, default=ROOT / "analysis" / "out" / "g3lab_weighted")
    args = ap.parse_args(argv)

    fp16, ref_info = records(args.runs, REF_RUN)
    unweighted = live_estimate([float(r["reward"]) for r in fp16])
    rows, sources = [], [ref_info]
    for target, score_run, live_run in TARGETS:
        scores, s_info = records(args.runs, score_run)
        live_recs, l_info = records(args.runs, live_run)
        sources += [s_info] if live_run == REF_RUN else [s_info, l_info]
        log_w, reward = pair(fp16, scores)
        row = summarise(log_w, reward)
        row["live"] = live_estimate([float(r["reward"]) for r in live_recs])
        row["live_n"] = len(live_recs)
        row["live_k"] = int(sum(r["reward"] for r in live_recs))
        rows.append((target, row))

    placebo = rows[0][1]
    if placebo["snis"].value != unweighted.value or placebo["is"].value != unweighted.value:
        print(f"placebo check FAILED: SNIS {placebo['snis'].value}, IS {placebo['is'].value}, "
              f"FP16 success {unweighted.value}", file=sys.stderr)
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    head = ["target", "n", "SNIS", "SNIS lo", "SNIS hi", "IS", "IS lo", "IS hi",
            "mean weight", "mean weight lo", "mean weight hi", "ESS", "q_max",
            "min log w", "max log w", "live n", "live successes", "live", "live lo",
            "live hi", "unweighted FP16", "SNIS - live"]
    with open(args.out / "weighted.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        for t, r in rows:
            w.writerow([t, r["n"], *r["snis"][:1], r["snis"].lo, r["snis"].hi,
                        r["is"].value, r["is"].lo, r["is"].hi, r["mean_weight"].value,
                        r["mean_weight"].lo, r["mean_weight"].hi, r["ess"], r["q_max"],
                        r["log_w_min"], r["log_w_max"], r["live_n"], r["live_k"],
                        r["live"].value, r["live"].lo, r["live"].hi, unweighted.value,
                        r["snis"].value - r["live"].value])

    k = int(sum(r["reward"] for r in fp16))
    tasks = {r["task_id"] for r in fp16}
    fail_tasks = sorted({r["task_id"] for r in fp16 if not r["reward"]})
    answers = {(r["task_id"], r["output_text"]) for r in fp16}
    lines = [
        "# G3 lab pilot: weighted estimates (decision A17)", "",
        f"FP16's {len(fp16)} logged answers on development tasks ({k} correct), weighted to each "
        "target by that target's exact rescoring (A3). SNIS is the main estimate (A10); IS is "
        "shown next to it. 95% intervals: normal for SNIS (Eq. 3.6) and IS, Wilson for live "
        "success. Nothing is clipped. One batch per format: these are pilot numbers, not a test.", "",
        f"**Read the intervals as too narrow.** Tasks are drawn with replacement, so the "
        f"{len(fp16)} episodes cover only {len(tasks)} distinct tasks and {len(answers)} distinct "
        f"(task, answer) pairs, and the {len(fp16) - k} failures come from "
        f"{len(fail_tasks)} task(s): {', '.join(fail_tasks)}. Every interval here treats "
        "episodes as independent, which they are not.", "",
        "## Estimates against live success", "",
        "| target | SNIS from FP16 logs | IS from FP16 logs | live success (own runs) "
        "| unweighted FP16 | SNIS − live |",
        "|---|---|---|---|---|---|",
    ]
    for t, r in rows:
        lines.append(f"| {t} | {interval(r['snis'])} | {interval(r['is'])} | "
                     f"{interval(r['live'])} ({r['live_k']}/{r['live_n']}) | "
                     f"{f(unweighted.value)} | {r['snis'].value - r['live'].value:+.3f} |")
    lines += [
        "", "The FP16 row is the placebo: its weights are all exactly 1, so SNIS and IS must "
        "equal FP16's own success rate. They do (checked by the script).", "",
        "The live runs drew their tasks separately from FP16's log (tasks are drawn with "
        "replacement), so a gap between SNIS and live success includes task-sampling noise "
        "from both arms, not only estimator error.", "",
        "## Weight diagnostics", "",
        "| target | n | mean raw weight [95%] | ESS | ESS / n | q_max | min log w | max log w |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for t, r in rows:
        lines.append(f"| {t} | {r['n']} | {interval(r['mean_weight'])} | {r['ess']:.1f} | "
                     f"{r['ess'] / r['n']:.3f} | {r['q_max']:.4f} | {r['log_w_min']:.3f} | "
                     f"{r['log_w_max']:.3f} |")
    lines += [
        "", "Mean raw weight should be near 1; well below 1 would mean the target writes answers "
        "FP16 never logged. ESS is how many equally weighted answers the batch is worth; "
        "q_max is the largest single answer's share of the total weight.", "",
        "## Sources", "",
        "| run | file | sha256 (first 12) | code commit | dirty |", "|---|---|---|---|---|",
    ]
    lines += [f"| {s['run']} | {s['file']} | {s['sha256']} | {s['commit']} | {s['dirty']} |"
              for s in sources]
    lines += ["", "Runs marked dirty had result files, not code, uncommitted on the lab PC "
              "(see docs/STATUS.md, G3 lab pilot)."]
    (args.out / "report.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {args.out / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
