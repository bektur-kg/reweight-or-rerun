"""IS, SNIS, live evaluation and weight diagnostics (proposal Eqs. 3.2-3.7).

Every function takes one batch of episodes. For reweighting, an episode is an
FP16 log with its BFCL reward R (1 = the checker accepted the call) and its log
weight log w = sum(logp_Q4) - sum(logp_FP16) over the generated tokens.

Weights are never exponentiated directly. Over a 30-token episode the log
weight can reach hundreds, and exp(800) is not a float64 number. So each batch
is shifted by its largest log weight m first: w = exp(m) * w_s, where
w_s = exp(log w - m) lies in [0, 1]. SNIS, its interval, ESS and q_max are
ratios of weights, so exp(m) cancels. IS keeps it (IS is not normalised).

Proposal 3.4: no clipping. A NaN or +inf log weight, or a result that is not a
finite number, is a method failure for the whole batch (`Estimate.ok` is False).
No episode is ever dropped.
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import NamedTuple

import numpy as np

Z95 = NormalDist().inv_cdf(0.975)  # 1.959964: half-width of a 95% normal interval in se units
NAN = float("nan")


class Estimate(NamedTuple):
    value: float
    se: float
    lo: float
    hi: float

    @property
    def ok(self) -> bool:
        """False when the method failed: any part is NaN or infinite."""
        return all(math.isfinite(x) for x in self)


FAILED = Estimate(NAN, NAN, NAN, NAN)


def log_weights(logp_target, logp_ref) -> np.ndarray:
    """Eq. 3.2: per-episode log weight = sum of target minus sum of reference token log probs.

    Each argument is one sequence of token log probabilities per episode (a 2-D
    array or a list of lists of different lengths), summed in float64.
    """
    if len(logp_target) != len(logp_ref):
        raise ValueError("different number of episodes")
    if isinstance(logp_target, np.ndarray) and logp_target.ndim == 2:
        # Equal-length episodes (the toy world): the same sums, row by row, in one call.
        if logp_target.shape != np.shape(logp_ref):
            raise ValueError("target and reference scored different tokens")
        return logp_target.sum(axis=1, dtype=np.float64) - np.sum(logp_ref, axis=1, dtype=np.float64)
    out = []
    for target, ref in zip(logp_target, logp_ref):
        if len(target) != len(ref):
            raise ValueError("target and reference scored different tokens")
        out.append(np.sum(target, dtype=np.float64) - np.sum(ref, dtype=np.float64))
    return np.array(out, dtype=np.float64)


def _shift(log_w):
    """Return (m, w_s) with w = exp(m) * w_s, or None if the weights are unusable.

    Unusable: a NaN or +inf log weight, or every weight is 0 (all log w = -inf).
    A single -inf is fine: Q4 gives that FP16 episode probability 0, weight 0.
    """
    log_w = np.asarray(log_w, dtype=np.float64)
    if log_w.size == 0 or np.isnan(log_w).any() or np.isposinf(log_w).any():
        return None
    m = log_w.max()
    if m == -np.inf:
        return None
    return m, np.exp(log_w - m)


def _check(log_w, rewards) -> np.ndarray:
    rewards = np.asarray(rewards, dtype=np.float64)
    if rewards.ndim != 1 or len(rewards) != len(log_w) or len(rewards) == 0:
        raise ValueError("need one reward per log weight, at least one episode")
    if not np.isfinite(rewards).all():
        raise ValueError("rewards must be finite")
    return rewards


def _unshift(m: float, x: float) -> float:
    """x * exp(m), computed as sign(x) * exp(m + log|x|) so that exp(m) alone never overflows."""
    if x == 0:
        return 0.0
    with np.errstate(over="ignore"):
        return float(math.copysign(np.exp(m + math.log(abs(x))), x))


def _normal(value: float, se: float) -> Estimate:
    return Estimate(value, se, value - Z95 * se, value + Z95 * se)


def is_estimate(log_w, rewards) -> Estimate:
    """Eq. 3.4 ordinary IS, mean of w*R, with a normal interval from the sample sd of w*R (3.6)."""
    rewards = _check(log_w, rewards)
    shifted = _shift(log_w)
    if shifted is None:
        return FAILED
    m, w_s = shifted
    n = len(rewards)
    value = _unshift(m, np.mean(w_s * rewards))
    se = _unshift(m, np.std(w_s * rewards, ddof=1) / math.sqrt(n)) if n > 1 else NAN
    return _normal(value, se)


def snis_estimate(log_w, rewards) -> Estimate:
    """Eq. 3.4 self-normalised IS, sum(w*R) / sum(w), with the delta-method se of Eq. 3.6.

    Eq. 3.6: se^2 = sum[(w_i (R_i - V))^2] / (n (n-1) w_bar^2), with w_bar = sum(w)/n.
    Written with shifted weights it is n * sum[(w_s (R - V))^2] / ((n-1) sum(w_s)^2).
    """
    rewards = _check(log_w, rewards)
    shifted = _shift(log_w)
    if shifted is None:
        return FAILED
    _, w_s = shifted
    n = len(rewards)
    value = np.sum(w_s * rewards) / np.sum(w_s)
    if n == 1:
        return Estimate(float(value), NAN, NAN, NAN)
    se2 = n * np.sum((w_s * (rewards - value)) ** 2) / ((n - 1) * np.sum(w_s) ** 2)
    return _normal(float(value), float(math.sqrt(se2)))


def live_estimate(rewards) -> Estimate:
    """Live evaluation: the success rate of Q4's own episodes with a Wilson 95% interval."""
    rewards = np.asarray(rewards, dtype=np.float64)
    if rewards.ndim != 1 or len(rewards) == 0 or not np.isin(rewards, (0, 1)).all():
        raise ValueError("live rewards must be a non-empty list of 0s and 1s")
    n, p = len(rewards), float(rewards.mean())
    z2 = Z95**2
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = Z95 / (1 + z2 / n) * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return Estimate(p, math.sqrt(p * (1 - p) / n), centre - half, centre + half)


def ess(log_w) -> float:
    """Eq. 3.7 effective sample size, (sum w)^2 / sum w^2. Between 1 and n."""
    shifted = _shift(log_w)
    if shifted is None:
        return NAN
    w_s = shifted[1]
    return float(np.sum(w_s) ** 2 / np.sum(w_s**2))


def q_max(log_w) -> float:
    """Eq. 3.7 largest normalised weight, max w / sum w. Near 1: one log decides the estimate."""
    shifted = _shift(log_w)
    if shifted is None:
        return NAN
    w_s = shifted[1]
    return float(w_s.max() / np.sum(w_s))


def mean_weight(log_w) -> float:
    """Mean raw weight, sum(w) / n (proposal 3.7). Its expectation is 1 when Q4 only writes
    answers FP16 can also write; a value well below 1 means Q4 puts probability on answers
    missing from the logs. The only one of these diagnostics that can see missing support."""
    shifted = _shift(log_w)
    if shifted is None:
        return NAN
    m, w_s = shifted
    return _unshift(m, np.mean(w_s))
