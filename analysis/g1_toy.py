"""Gate G1: do IS and SNIS recover a known answer, and do their 95% intervals cover it?

Usage: PYTHONPATH=src python analysis/g1_toy.py
Writes analysis/out/g1/: report.md, summary.csv, diagnostics.csv, confirmation.csv,
g1_coverage.png, g1_rmse.png.

For every case of the toy world (src/ror/toy_env.py) and every batch size n,
the script repeats REPS times: draw n FP16 logs, reweight them to Q4 with IS and
SNIS; separately draw n live Q4 episodes. It compares each estimate and its
interval with the exact truth. Bias, RMSE and coverage are averages over the
REPS repetitions.

The pass rule and the predictions for the two hard cases are fixed below. They
were committed before the script first produced any numbers (see git log), so
the verdict cannot be tuned to fit the results.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ror.estimators import (  # noqa: E402
    ess,
    is_estimate,
    live_estimate,
    log_weights,
    mean_weight,
    q_max,
    snis_estimate,
)
from ror.toy_env import (  # noqa: E402
    CASES,
    FP16,
    answer_second_moment,
    filler_second_moment,
    sample_live,
    sample_logs,
)

OUT = ROOT / "analysis" / "out" / "g1"
SEED = 20261217
REPS = 1000
SIZES = (25, 100, 400, 1600)
METHODS = ("IS", "SNIS", "live")

# ---------------------------------------------------------------------------
# Pre-declared pass rule (decision A16 in docs/decisions.md).
# G1 passes when, for both judged cases, every judged n, and both IS and SNIS:
#   (1) no batch fails (non-finite result),
#   (2) |bias| <= max(3 Monte Carlo standard errors, 0.005): the average over
#       REPS repetitions is the truth up to simulation noise; 0.005 (half a
#       point) is far below the ~1-point half-width of the planned reference run,
#   (3) coverage of the nominal 95% interval is within [0.93, 0.97]. One
#       coverage over 1,000 repetitions has a Monte Carlo sd of 0.7 points.
# n = 25 is reported but not judged: the intervals are large-sample
# approximations, and decision A12 never cuts a batch below 100 episodes.
# The live arm (Wilson) is reported for comparison; G1 is about reweighting.
JUDGED_CASES = ("q8_like", "q4_like")
JUDGED_SIZES = (100, 400, 1600)
COVERAGE_BAND = (0.93, 0.97)
BIAS_FLOOR = 0.005
BIAS_MCSE = 3

# Pre-declared predictions for the hard cases, worked out by hand before the
# first run. They are not part of the pass rule: they test whether we
# understand where reweighting breaks and what the diagnostics show.
#
# low_overlap: Q4 writes the correct answer {"height": 5, "base": 10} 30% of
# the time, FP16 0.2%. A batch of n logs lacks it with probability 0.998^n
# (0.82 at n=100, 0.45 at n=400). In those batches IS sees only the other
# correct answers (about 0.40 instead of 0.70) and SNIS about 0.40/0.70 = 0.57,
# both with narrow intervals that miss the truth. ESS and q_max look healthy
# there, because the weights that are present are all between 0.5 and 2.
# Only the mean raw weight shows the missing 30% (about 0.70 instead of 1).
#
# horizon: q4_like plus L filler tokens. Each filler token multiplies
# E_FP16[w^2] by 1.111, so the population ESS fraction is about 0.37 at L=8,
# 0.03 at L=32 and 1e-6 at L=128. The truth does not change.
PREDICTIONS = (
    ("L1", "low_overlap: IS and SNIS coverage below 0.80 at n = 100 and n = 400"),
    ("L2", "low_overlap, batches without the rare answer, n >= 100: median ESS/n above 0.5 "
           "and median q_max below 0.05 (ESS and q_max do not warn)"),
    ("L3", "low_overlap, batches without the rare answer, n >= 100: median mean raw weight "
           "between 0.6 and 0.8 (the mean weight does warn; it should be near 1)"),
    ("L4", "low_overlap: SNIS bias below -0.05 at n = 100"),
    ("L5", "low_overlap: median IS estimate at n = 100 at most 0.50 (truth 0.70)"),
    ("H1", "q4_horizon_8: IS and SNIS coverage within [0.93, 0.97] at n = 400 and 1600"),
    ("H2", "horizon: median ESS/n at n = 1600 falls as L grows (8 > 32 > 128)"),
    ("H3", "q4_horizon_128: IS and SNIS coverage below 0.80 at every n"),
    ("H4", "horizon: SNIS RMSE at n = 400 grows with L (0 < 8 < 32 < 128)"),
)

# ---------------------------------------------------------------------------
# Amendment A16b, written on 2026-12-17 AFTER the first run failed one check
# (q8_like, n = 100, IS coverage 0.929 against the 0.93 floor; commit 4889686).
# The band ignored that 12 coverages are judged at once, each with a Monte
# Carlo sd of 0.7 points. The confirmation keeps the band and the judged cells
# but uses CONFIRM_REPS repetitions per cell (sd about 0.2 points) and a fresh
# seed. Both verdicts are reported; the original one is not replaced.
CONFIRM_SEED = 20261218
CONFIRM_REPS = 10_000
# ---------------------------------------------------------------------------

RARE_LOGP = np.log(FP16[5])  # FP16 log probability of the rare correct answer


def _one_batch(case, n, rng):
    """One repetition: the three estimates and the weight diagnostics."""
    logp_q4, logp_fp16, reward = sample_logs(case, n, rng)
    log_w = log_weights(logp_q4, logp_fp16)
    estimates = {
        "IS": is_estimate(log_w, reward),
        "SNIS": snis_estimate(log_w, reward),
        "live": live_estimate(sample_live(case, n, rng)),
    }
    diagnostics = {
        "ess_frac": ess(log_w) / n,
        "q_max": q_max(log_w),
        "mean_weight": mean_weight(log_w),
        "has_rare": bool(np.any(logp_fp16[:, 0] == RARE_LOGP)),
    }
    return estimates, diagnostics


def _summarise(case, n, batches):
    """Bias, RMSE and coverage per method over all repetitions."""
    truth = case.true_value()
    rows = []
    for method in METHODS:
        est = [b[0][method] for b in batches]
        ok = [e for e in est if e.ok]
        values = np.array([e.value for e in ok])
        covered = np.array([e.lo <= truth <= e.hi for e in ok], dtype=int)
        # Coverage counts a failed batch as not covering.
        covered_all = np.concatenate([covered, np.zeros(len(est) - len(ok), dtype=int)])
        cov = live_estimate(covered_all)  # Wilson interval for the coverage itself
        rows.append({
            "case": case.name, "n": n, "method": method, "truth": truth,
            "mean_estimate": values.mean(), "median_estimate": np.median(values),
            "bias": values.mean() - truth,
            "mcse": values.std(ddof=1) / np.sqrt(len(values)),
            "rmse": np.sqrt(np.mean((values - truth) ** 2)),
            "coverage": cov.value, "coverage_lo": cov.lo, "coverage_hi": cov.hi,
            "mean_width": np.mean([e.hi - e.lo for e in ok]),
            "failures": len(est) - len(ok),
        })
    return rows


def _diagnostic_rows(case, n, batches):
    """Median diagnostics over all batches, and over batches without the rare answer."""
    rows = []
    groups = {"all": [b[1] for b in batches],
              "without rare answer": [b[1] for b in batches if not b[1]["has_rare"]]}
    for label, diags in groups.items():
        row = {"case": case.name, "n": n, "batches": label, "count": len(diags)}
        for key in ("ess_frac", "q_max", "mean_weight"):
            row["median_" + key] = np.median([d[key] for d in diags]) if diags else np.nan
        rows.append(row)
    return rows


def _passes(row):
    bias_ok = abs(row["bias"]) <= max(BIAS_MCSE * row["mcse"], BIAS_FLOOR)
    cov_ok = COVERAGE_BAND[0] <= row["coverage"] <= COVERAGE_BAND[1]
    return row["failures"] == 0 and bias_ok and cov_ok


def _check_predictions(summary, diag):
    def s(case, n, method, key):
        return next(r[key] for r in summary
                    if r["case"] == case and r["n"] == n and r["method"] == method)

    def d(case, n, key, batches="all"):
        return next(r[key] for r in diag
                    if r["case"] == case and r["n"] == n and r["batches"] == batches)

    lo, hi = COVERAGE_BAND
    lacking = "without rare answer"
    horizon = ("q4_like", "q4_horizon_8", "q4_horizon_32", "q4_horizon_128")
    return {
        "L1": all(s("low_overlap", n, m, "coverage") < 0.80
                  for n in (100, 400) for m in ("IS", "SNIS")),
        "L2": all(d("low_overlap", n, "median_ess_frac", lacking) > 0.5
                  and d("low_overlap", n, "median_q_max", lacking) < 0.05
                  for n in SIZES if n >= 100),
        "L3": all(0.6 <= d("low_overlap", n, "median_mean_weight", lacking) <= 0.8
                  for n in SIZES if n >= 100),
        "L4": s("low_overlap", 100, "SNIS", "bias") < -0.05,
        "L5": s("low_overlap", 100, "IS", "median_estimate") <= 0.50,
        "H1": all(lo <= s("q4_horizon_8", n, m, "coverage") <= hi
                  for n in (400, 1600) for m in ("IS", "SNIS")),
        "H2": d("q4_horizon_8", 1600, "median_ess_frac")
              > d("q4_horizon_32", 1600, "median_ess_frac")
              > d("q4_horizon_128", 1600, "median_ess_frac"),
        "H3": all(s("q4_horizon_128", n, m, "coverage") < 0.80
                  for n in SIZES for m in ("IS", "SNIS")),
        "H4": all(s(a, 400, "SNIS", "rmse") < s(b, 400, "SNIS", "rmse")
                  for a, b in zip(horizon, horizon[1:])),
    }


def _write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in row.items()})


def _figures(summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = {"IS": "#257de0", "SNIS": "#f47230", "live": "#00b894"}  # validated slots 1-3
    for key, name, ylabel in (("coverage", "g1_coverage.png", "Coverage of the 95% interval"),
                              ("rmse", "g1_rmse.png", "RMSE (success-rate points / 100)")):
        fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey=(key == "coverage"))
        for ax, case in zip(axes.flat, CASES):
            if key == "coverage":
                ax.axhspan(*COVERAGE_BAND, color="#e8e8e8", lw=0)
                ax.axhline(0.95, color="#9c9c9c", lw=1)
            for method in METHODS:
                rows = [r for r in summary if r["case"] == case and r["method"] == method]
                ax.plot([r["n"] for r in rows], [r[key] for r in rows], lw=2, marker="o",
                        ms=5, color=colours[method], label=method)
            ax.set_xscale("log")
            if key == "rmse":
                ax.set_yscale("log")
            ax.set_xticks(SIZES, [str(n) for n in SIZES])
            ax.set_title(f"{case}   (truth {CASES[case].true_value():.3f})", fontsize=10)
            ax.grid(alpha=0.25, lw=0.5)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        for ax in axes[1]:
            ax.set_xlabel("Episodes per batch, n")
        for ax in axes[:, 0]:
            ax.set_ylabel(ylabel)
        axes[0, 0].legend(frameon=False)
        band = " Grey band: pass range 0.93-0.97." if key == "coverage" else ""
        fig.suptitle(f"G1 toy world (simple_python_0, made-up probabilities), {REPS} repetitions "
                     f"per point.{band}", fontsize=11)
        fig.tight_layout()
        fig.savefig(OUT / name, dpi=150)
        plt.close(fig)


def _fmt(x, digits=3):
    return f"{x:.{digits}f}"


def _confirm():
    """A16b: the judged cells again, with CONFIRM_REPS repetitions and CONFIRM_SEED."""
    rng = np.random.default_rng(CONFIRM_SEED)
    rows = []
    for name in JUDGED_CASES:
        for n in JUDGED_SIZES:
            batches = [_one_batch(CASES[name], n, rng) for _ in range(CONFIRM_REPS)]
            rows += [r for r in _summarise(CASES[name], n, batches) if r["method"] != "live"]
            print(f"confirm {name:9s} n={n:5d} done", flush=True)
    return rows


def _confirm_section(summary, verdict_rows, confirm_rows):
    missed = [r for r in verdict_rows if not _passes(r)]
    q8_25 = [r for r in summary if r["case"] == "q8_like" and r["n"] == 25]
    lines = [
        "",
        "## Amendment A16b: confirmation run (written after the first verdict was seen)",
        "",
        "The verdict above follows the rule fixed before the first run and stands. Checks "
        "that missed: " + ("; ".join(
            f"{r['case']}, n = {r['n']}, {r['method']}: coverage {r['coverage']:.3f}"
            for r in missed) or "none") + ".",
        "",
        "Why a confirmation: the band [0.93, 0.97] was applied to 12 coverages at once, each "
        f"estimated from {REPS} repetitions (Monte Carlo sd about 0.7 points). The bias check "
        "allowed for that (3 se); the coverage check did not. Amendment A16b, dated 2026-12-17 "
        "and committed before this section's numbers existed, repeats exactly the judged cells "
        f"and rule with {CONFIRM_REPS} repetitions each (sd about 0.2 points) and a fresh seed "
        f"({CONFIRM_SEED}).",
        "",
        f"### Confirmation verdict: **{'PASS' if all(map(_passes, confirm_rows)) else 'FAIL'}**",
        "",
        "| case | n | method | bias | 3 MC se | coverage (Wilson 95%) | failures | pass |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in confirm_rows:
        lines.append(
            f"| {r['case']} | {r['n']} | {r['method']} | {r['bias']:+.4f} | {3 * r['mcse']:.4f} | "
            f"{_fmt(r['coverage'])} ({_fmt(r['coverage_lo'])}-{_fmt(r['coverage_hi'])}) | "
            f"{r['failures']} | {'yes' if _passes(r) else '**no**'} |")
    lines += [
        "",
        "What to take from it, either way: the nominal 95% intervals of IS and SNIS are "
        "large-sample approximations and run slightly short at small batches. For q8_like at "
        "n = 25 the first run measured coverage "
        + ", ".join(f"{r['method']} {r['coverage']:.3f}" for r in q8_25)
        + ". The thesis should report interval coverage next to every small-batch result "
        "instead of assuming 95%.",
    ]
    return lines


def _report(summary, diag, verdict_rows, passed, predictions, confirm_rows):
    lines = [
        "# Gate G1: toy world report",
        "",
        "Generated by `analysis/g1_toy.py` (seed "
        f"{SEED}, {REPS} repetitions per point). Toy world: `src/ror/toy_env.py`, BFCL task "
        "`simple_python_0` reduced to six possible answers with made-up FP16 and Q4 "
        "probabilities (teaching numbers, not measurements). Truth is exact.",
        "",
        f"## Verdict: **{'PASS' if passed else 'FAIL'}**",
        "",
        "Criterion (ASSISTANT.md Section 7, made precise in decision A16 before the first run): "
        "for cases " + ", ".join(JUDGED_CASES) + " at n = "
        + ", ".join(map(str, JUDGED_SIZES)) + ", IS and SNIS have no failed batch, "
        f"|bias| <= max({BIAS_MCSE} Monte Carlo se, {BIAS_FLOOR}), and coverage of the nominal 95% "
        f"interval within [{COVERAGE_BAND[0]}, {COVERAGE_BAND[1]}].",
        "",
        "| case | n | method | truth | bias | 3 MC se | coverage (Wilson 95%) | failures | pass |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in verdict_rows:
        lines.append(
            f"| {r['case']} | {r['n']} | {r['method']} | {_fmt(r['truth'])} | {r['bias']:+.4f} | "
            f"{3 * r['mcse']:.4f} | {_fmt(r['coverage'])} ({_fmt(r['coverage_lo'])}-"
            f"{_fmt(r['coverage_hi'])}) | {r['failures']} | {'yes' if _passes(r) else '**no**'} |")
    lines += _confirm_section(summary, verdict_rows, confirm_rows)
    lines += [
        "",
        "## Pre-declared predictions for the hard cases",
        "",
        "Not part of the pass rule. They were written before the first run and check that "
        "reweighting breaks where we expect and that we know what the diagnostics show.",
        "",
        "| id | prediction | held |",
        "|---|---|---|",
    ]
    for pid, text in PREDICTIONS:
        lines.append(f"| {pid} | {text} | {'yes' if predictions[pid] else '**no**'} |")
    lines += [
        "",
        "## All results",
        "",
        "Bias, RMSE and coverage per case, batch size and method (`summary.csv` has more columns). "
        "Width is the mean interval width.",
        "",
        "| case | n | method | mean | median | bias | RMSE | coverage | width | failures |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in summary:
        lines.append(
            f"| {r['case']} | {r['n']} | {r['method']} | {_fmt(r['mean_estimate'])} | "
            f"{_fmt(r['median_estimate'])} | {r['bias']:+.4f} | {r['rmse']:.4f} | "
            f"{_fmt(r['coverage'])} | {r['mean_width']:.3f} | {r['failures']} |")
    lines += [
        "",
        "## Weight diagnostics (medians over repetitions)",
        "",
        "ESS/n and q_max are Eq. 3.7; mean raw weight should be near 1 when Q4 only writes "
        "answers FP16 also writes. Population ESS fraction = 1 / E_FP16[w^2], exact from the "
        "toy probabilities.",
        "",
        "| case | n | batches | count | ESS/n | q_max | mean weight | population ESS fraction |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in diag:
        case = CASES[r["case"]]
        pop = 1 / (answer_second_moment(case) * filler_second_moment(case))
        lines.append(
            f"| {r['case']} | {r['n']} | {r['batches']} | {r['count']} | "
            f"{r['median_ess_frac']:.3g} | {r['median_q_max']:.3g} | "
            f"{r['median_mean_weight']:.3g} | {pop:.3g} |")
    lines += [
        "",
        "Figures: `g1_coverage.png` (coverage against n), `g1_rmse.png` (RMSE against n).",
        "",
    ]
    return "\n".join(lines)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    summary, diag = [], []
    for case in CASES.values():
        for n in SIZES:
            batches = [_one_batch(case, n, rng) for _ in range(REPS)]
            summary += _summarise(case, n, batches)
            diag += _diagnostic_rows(case, n, batches)
            print(f"{case.name:15s} n={n:5d} done", flush=True)

    verdict_rows = [r for r in summary if r["case"] in JUDGED_CASES
                    and r["n"] in JUDGED_SIZES and r["method"] in ("IS", "SNIS")]
    passed = all(_passes(r) for r in verdict_rows)
    predictions = _check_predictions(summary, diag)
    confirm_rows = _confirm()

    _write_csv(OUT / "summary.csv", summary)
    _write_csv(OUT / "diagnostics.csv", diag)
    _write_csv(OUT / "confirmation.csv", confirm_rows)
    _figures(summary)
    (OUT / "report.md").write_text(_report(summary, diag, verdict_rows, passed, predictions, confirm_rows))
    print(f"G1 {'PASS' if passed else 'FAIL'}; confirmation (A16b) "
          f"{'PASS' if all(map(_passes, confirm_rows)) else 'FAIL'}; predictions held: "
          + ", ".join(f"{k}={'yes' if v else 'no'}" for k, v in predictions.items()))


if __name__ == "__main__":
    main()
