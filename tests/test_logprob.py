import math

import numpy as np
import pytest

from ror.logprob import log_softmax, token_logprob


def test_uniform_logits_give_equal_probabilities():
    out = log_softmax(np.zeros(4), temperature=1.0)
    assert out.dtype == np.float64
    assert np.allclose(out, math.log(0.25))


def test_known_two_token_distribution():
    logits = np.array([0.0, math.log(3.0)])
    assert token_logprob(logits, 0, 1.0) == pytest.approx(math.log(0.25))
    assert token_logprob(logits, 1, 1.0) == pytest.approx(math.log(0.75))


def test_temperature_sharpens_the_distribution():
    # Dividing logits by 0.5 squares the odds: 1:3 becomes 1:9.
    logits = np.array([0.0, math.log(3.0)])
    assert token_logprob(logits, 0, 0.5) == pytest.approx(math.log(0.1))
    assert token_logprob(logits, 1, 0.5) == pytest.approx(math.log(0.9))


def test_large_float32_logits_stay_finite():
    logits = np.array([1e4, 1e4 - 1.0, -1e4], dtype=np.float32)
    out = log_softmax(logits, temperature=0.7)
    assert np.isfinite(out[:2]).all()
    assert np.exp(out).sum() == pytest.approx(1.0)


def test_masked_token_is_minus_inf_not_nan():
    logits = np.array([0.0, -np.inf, 0.0])
    out = log_softmax(logits, temperature=1.0)
    assert out[1] == -np.inf
    assert not np.isnan(out).any()
    assert np.exp(out).sum() == pytest.approx(1.0)


@pytest.mark.parametrize("bad", [0.0, -1.0])
def test_non_positive_temperature_raises(bad):
    with pytest.raises(ValueError):
        log_softmax(np.zeros(3), temperature=bad)


def test_token_id_out_of_range_raises():
    with pytest.raises(IndexError):
        token_logprob(np.zeros(3), 3, 1.0)
