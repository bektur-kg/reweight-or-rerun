"""Estimators on hand-computed batches, before they touch model output (ASSISTANT.md 6).

The running example is a batch of four FP16 episodes of `simple_python_0`.
Their weights w = P_Q4(episode) / P_FP16(episode) are 0.5, 2, 1, 4 and the
BFCL checker scored them 1, 0, 1, 1. Every expected number below was worked
out by hand on paper first (shown in the comments).
"""

import math

import numpy as np
import pytest

from ror.estimators import (
    Z95,
    ess,
    is_estimate,
    live_estimate,
    log_weights,
    mean_weight,
    q_max,
    snis_estimate,
)

LOG_W = np.log([0.5, 2.0, 1.0, 4.0])
R = np.array([1, 0, 1, 1])


def test_z95_is_the_normal_quantile():
    assert Z95 == pytest.approx(1.959964, abs=1e-6)


# --- log weights from per-token log probabilities (Eq. 3.2) -----------------


def test_log_weight_is_sum_of_target_minus_sum_of_reference():
    # Two episodes of different length, as in scores.jsonl / trajectories.jsonl.
    logp_q4 = [[-0.1, -0.2], [-1.0, -0.5, -0.25]]
    logp_fp16 = [[-0.3, -0.1], [-0.5, -0.5, -0.5]]
    assert log_weights(logp_q4, logp_fp16) == pytest.approx([-0.3 + 0.4, -1.75 + 1.5])


def test_log_weights_rejects_mismatched_episodes():
    with pytest.raises(ValueError):
        log_weights([[-0.1, -0.2]], [[-0.1]])
    with pytest.raises(ValueError):
        log_weights([[-0.1]], [[-0.1], [-0.2]])


# --- IS (Eq. 3.4) with the normal-approximation interval (3.6) --------------


def test_is_hand_computed():
    # w*R = 0.5, 0, 1, 4; mean = 5.5 / 4 = 1.375 (above 1: IS is not clipped).
    # Sample variance (n-1) of w*R = 9.6875 / 3; se = sqrt(9.6875 / 3 / 4).
    est = is_estimate(LOG_W, R)
    se = math.sqrt(9.6875 / 3 / 4)
    assert est.value == pytest.approx(1.375)
    assert est.se == pytest.approx(se)
    assert est.lo == pytest.approx(1.375 - Z95 * se)
    assert est.hi == pytest.approx(1.375 + Z95 * se)
    assert est.ok


# --- SNIS (Eq. 3.4) with the delta-method interval (Eq. 3.6) ----------------


def test_snis_hand_computed():
    # SNIS = 5.5 / 7.5. w*(R - V) = 0.5*(4/15), 2*(-11/15), 1*(4/15), 4*(4/15);
    # squares sum to 760/225. w_bar = 7.5 / 4.  se^2 = (760/225) / (4*3*w_bar^2).
    est = snis_estimate(LOG_W, R)
    se = math.sqrt((760 / 225) / (4 * 3 * (7.5 / 4) ** 2))
    assert est.value == pytest.approx(5.5 / 7.5)
    assert est.se == pytest.approx(se)
    assert (est.lo, est.hi) == pytest.approx((5.5 / 7.5 - Z95 * se, 5.5 / 7.5 + Z95 * se))


def test_snis_with_equal_weights_is_the_plain_mean():
    # Q4 = FP16 (every log weight 0): SNIS and IS are the success rate.
    r = np.array([1, 0, 1, 1, 0])
    for est in (snis_estimate(np.zeros(5), r), is_estimate(np.zeros(5), r)):
        assert est.value == pytest.approx(0.6)


def test_snis_all_failures_has_zero_width_interval():
    # Every episode failed: SNIS = 0 and its delta-method se is 0. Allowed, but
    # the interval cannot cover a positive truth (worth knowing at small n).
    est = snis_estimate(LOG_W, np.zeros(4))
    assert (est.value, est.se, est.lo, est.hi) == (0.0, 0.0, 0.0, 0.0)


# --- diagnostics (Eq. 3.7) and mean raw weight ------------------------------


def test_diagnostics_hand_computed():
    # sum w = 7.5, sum w^2 = 0.25 + 4 + 1 + 16 = 21.25.
    assert ess(LOG_W) == pytest.approx(7.5**2 / 21.25)
    assert q_max(LOG_W) == pytest.approx(4 / 7.5)
    assert mean_weight(LOG_W) == pytest.approx(7.5 / 4)


def test_equal_weights_give_full_ess():
    assert ess(np.zeros(10)) == pytest.approx(10)
    assert q_max(np.zeros(10)) == pytest.approx(0.1)


# --- log-space stability ------------------------------------------------------


def test_snis_and_diagnostics_ignore_a_common_shift():
    # Adding 800 to every log weight would overflow exp() if done naively
    # (exp(800) = inf in float64). SNIS, ESS and q_max only use weight ratios.
    for shift in (800.0, -800.0):
        assert snis_estimate(LOG_W + shift, R).value == pytest.approx(5.5 / 7.5)
        assert snis_estimate(LOG_W + shift, R).se == pytest.approx(snis_estimate(LOG_W, R).se)
        assert ess(LOG_W + shift) == pytest.approx(7.5**2 / 21.25)
        assert q_max(LOG_W + shift) == pytest.approx(4 / 7.5)


def test_is_keeps_its_scale_for_tiny_weights():
    # Weights near exp(-700) (about 1e-304) are still float64 numbers; IS must
    # return them at full relative precision. Below about exp(-745) a weight is
    # smaller than any float64 and IS honestly becomes 0.
    est = is_estimate(LOG_W - 700, R)
    assert est.ok
    assert math.log(est.value) == pytest.approx(math.log(1.375) - 700, abs=1e-9)


def test_is_overflow_is_a_method_failure_not_clipped():
    # IS keeps its scale: with weights around exp(800) the estimate itself is
    # not a float64 number. That is reported as a failure (proposal 3.4).
    est = is_estimate(LOG_W + 800, R)
    assert not est.ok
    assert not math.isfinite(est.value)


def test_one_dominating_episode_takes_all_the_weight():
    # One episode with log weight 1000 above the others: q_max -> 1, ESS -> 1.
    log_w = np.array([0.0, 0.0, 1000.0])
    assert q_max(log_w) == pytest.approx(1.0)
    assert ess(log_w) == pytest.approx(1.0)
    assert snis_estimate(log_w, np.array([0, 0, 1])).value == pytest.approx(1.0)


def test_zero_weight_episode_is_allowed():
    # log w = -inf: Q4 gives the FP16 episode probability 0. The weight is 0.
    log_w = np.array([0.0, -np.inf])
    assert snis_estimate(log_w, np.array([1, 0])).value == pytest.approx(1.0)
    assert is_estimate(log_w, np.array([1, 0])).value == pytest.approx(0.5)


# --- non-finite handling: the whole batch fails, nothing is dropped -----------


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_nan_or_plus_inf_log_weight_fails_the_whole_batch(bad):
    log_w = np.array([0.0, bad, 0.0])
    r = np.array([1, 1, 0])
    for est in (is_estimate(log_w, r), snis_estimate(log_w, r)):
        assert not est.ok
        assert math.isnan(est.value)
    assert math.isnan(ess(log_w))
    assert math.isnan(q_max(log_w))
    assert math.isnan(mean_weight(log_w))


def test_all_zero_weights_fail():
    # Q4 gives probability 0 to every logged episode: SNIS divides 0 by 0.
    log_w = np.full(3, -np.inf)
    assert not snis_estimate(log_w, np.array([1, 0, 1])).ok
    assert not is_estimate(log_w, np.array([1, 0, 1])).ok
    assert math.isnan(ess(log_w))


def test_single_episode_has_no_interval():
    # The n - 1 in the variance: one episode gives a value but no interval.
    for est in (is_estimate(np.zeros(1), np.ones(1)), snis_estimate(np.zeros(1), np.ones(1))):
        assert est.value == pytest.approx(1.0)
        assert not est.ok


def test_inputs_are_checked():
    with pytest.raises(ValueError):
        is_estimate(np.zeros(3), np.ones(2))
    with pytest.raises(ValueError):
        snis_estimate(np.zeros(0), np.zeros(0))
    with pytest.raises(ValueError):
        snis_estimate(np.zeros(2), np.array([1.0, np.nan]))


# --- live evaluation: Wilson interval -----------------------------------------


def test_wilson_hand_computed():
    # 8 of 10 live Q4 episodes succeed. Textbook Wilson 95%: (0.4902, 0.9433).
    est = live_estimate(np.array([1] * 8 + [0] * 2))
    assert est.value == pytest.approx(0.8)
    assert est.lo == pytest.approx(0.4902, abs=1e-4)
    assert est.hi == pytest.approx(0.9433, abs=1e-4)


def test_wilson_stays_inside_zero_one_when_all_succeed():
    est = live_estimate(np.ones(20))
    assert est.value == 1.0
    assert 0.8 < est.lo < 1.0
    assert est.hi == pytest.approx(1.0)


def test_live_rewards_must_be_zero_or_one():
    with pytest.raises(ValueError):
        live_estimate(np.array([0.5, 1.0]))
