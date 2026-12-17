"""The toy world: a finite version of BFCL task simple_python_0 with a known answer."""

import numpy as np
import pytest

from ror import bfcl_adapter
from ror.estimators import is_estimate, log_weights, snis_estimate
from ror.toy_env import ANSWERS, CASES, FP16, filler_second_moment, sample_live, sample_logs


def test_probabilities_are_distributions_over_the_same_answers():
    for policy in [FP16, *(c.target for c in CASES.values())]:
        assert len(policy) == len(ANSWERS)
        assert sum(policy) == pytest.approx(1.0)
        assert min(policy) > 0  # full support: every weight is finite


def test_true_values_are_computed_exactly():
    # V = sum over answers of P_Q4(answer) * reward(answer).
    assert CASES["q8_like"].true_value() == pytest.approx(0.580 + 0.21 + 0.002)
    assert CASES["q4_like"].true_value() == pytest.approx(0.450 + 0.20 + 0.004)
    assert CASES["low_overlap"].true_value() == pytest.approx(0.300 + 0.10 + 0.30)


def test_filler_tokens_do_not_change_the_truth():
    assert CASES["q4_horizon_32"].true_value() == CASES["q4_like"].true_value()


def test_sampled_logs_have_the_runner_shapes():
    rng = np.random.default_rng(0)
    logp_q4, logp_fp16, reward = sample_logs(CASES["q4_horizon_8"], 5, rng)
    assert logp_q4.shape == logp_fp16.shape == (5, 1 + 8)  # answer + 8 filler tokens
    assert set(reward) <= {0, 1}
    assert np.all(logp_fp16 < 0) and np.all(logp_q4 < 0)


def test_answer_log_ratio_matches_the_table():
    rng = np.random.default_rng(1)
    case = CASES["q4_like"]
    logp_q4, logp_fp16, reward = sample_logs(case, 50, rng)
    ratio = np.array(case.target) / np.array(FP16)
    possible = {round(float(np.log(r)), 12) for r in ratio}
    assert {round(float(x), 12) for x in log_weights(logp_q4, logp_fp16)} <= possible


def test_filler_second_moment_multiplies_over_tokens():
    # E_FP16[w^2] for one filler token = 0.8^2/0.9 + 0.2^2/0.1; L tokens multiply.
    one = 0.8**2 / 0.9 + 0.2**2 / 0.1
    assert filler_second_moment(CASES["q4_horizon_8"]) == pytest.approx(one**8)
    assert filler_second_moment(CASES["q4_like"]) == pytest.approx(1.0)


def test_reweighting_recovers_the_truth_with_many_logs():
    # One large batch: IS and SNIS land near the exact Q4 success rate.
    rng = np.random.default_rng(2)
    case = CASES["q4_like"]
    logp_q4, logp_fp16, reward = sample_logs(case, 200_000, rng)
    log_w = log_weights(logp_q4, logp_fp16)
    assert is_estimate(log_w, reward).value == pytest.approx(case.true_value(), abs=0.01)
    assert snis_estimate(log_w, reward).value == pytest.approx(case.true_value(), abs=0.01)
    assert reward.mean() == pytest.approx(0.80, abs=0.01)  # FP16's own success rate


def test_live_runs_sample_the_target():
    rng = np.random.default_rng(3)
    case = CASES["low_overlap"]
    assert sample_live(case, 200_000, rng).mean() == pytest.approx(case.true_value(), abs=0.01)


@pytest.mark.skipif(not bfcl_adapter.BFCL_ROOT.is_dir(), reason="third_party/gorilla not cloned")
def test_rewards_agree_with_the_bfcl_checker():
    task = bfcl_adapter.load_task("simple_python_0")
    for answer in ANSWERS:
        assert bfcl_adapter.score(task, answer.text) == bool(answer.reward), answer.text
