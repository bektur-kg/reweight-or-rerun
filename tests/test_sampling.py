"""Tests for generate/rescore with the fake model in tests/fakes.py."""

import numpy as np
import pytest

from fakes import TABLE, VOCAB, FakeLlama, fake_feed
from ror import sampling
from ror.logprob import log_softmax
from ror.sampling import generate, rescore


@pytest.fixture(autouse=True)
def _fake_backend(monkeypatch):
    monkeypatch.setattr(sampling, "feed", fake_feed)


def test_generate_records_the_probability_of_each_sampled_token():
    tokens, logps, reason = generate(
        FakeLlama(), [1, 2], 0.7, 6, np.random.default_rng(1), stop_ids={99}
    )
    assert reason == "max_tokens" and len(tokens) == len(logps) == 6
    previous = 2
    for token, logp in zip(tokens, logps):
        expected = log_softmax(TABLE[previous].astype(np.float32), 0.7)[token]
        assert logp == pytest.approx(expected)
        previous = token


@pytest.mark.parametrize("mode", ["batched", "exact"])
def test_rescoring_with_the_same_model_reproduces_the_logged_values(mode):
    tokens, logps, _ = generate(
        FakeLlama(), [1, 2], 0.7, 8, np.random.default_rng(2), stop_ids={99}
    )
    assert rescore(FakeLlama(), [1, 2], tokens, 0.7, mode=mode) == pytest.approx(logps)


def test_rescoring_with_a_different_model_gives_different_values():
    tokens, logps, _ = generate(
        FakeLlama(), [1, 2], 0.7, 8, np.random.default_rng(2), stop_ids={99}
    )
    other = FakeLlama(TABLE + np.random.default_rng(3).normal(scale=0.1, size=TABLE.shape))
    assert rescore(other, [1, 2], tokens, 0.7) != pytest.approx(logps)


def test_exact_mode_matches_generation_when_batching_changes_the_arithmetic():
    """Finding 1 in miniature: batched rescoring drifts, exact does not."""
    prompt = [1, 2, 3]
    tokens, logps, _ = generate(
        FakeLlama(batch_drift=1e-2), prompt, 0.7, 8, np.random.default_rng(4), stop_ids={99}
    )
    exact = rescore(FakeLlama(batch_drift=1e-2), prompt, tokens, 0.7, mode="exact")
    batched = rescore(FakeLlama(batch_drift=1e-2), prompt, tokens, 0.7, mode="batched")
    assert exact == logps  # bit for bit
    assert batched != pytest.approx(logps, abs=1e-6)


def test_exact_mode_uses_generations_layout():
    prompt, tokens = [1, 2, 3, 4], [0, 1, 2]
    llm = FakeLlama(n_batch=3)
    rescore(llm, prompt, tokens, 0.7, mode="exact")
    assert llm.calls == [3, 1, 1, 1]  # prompt in chunks of 3, then one token per pass
    gen = FakeLlama(n_batch=3)
    generate(gen, prompt, 0.7, 3, np.random.default_rng(0), stop_ids={99})
    assert gen.calls == llm.calls


def test_batched_rescoring_handles_several_chunks():
    tokens, logps, _ = generate(
        FakeLlama(), [1, 2], 0.7, 9, np.random.default_rng(5), stop_ids={99}
    )
    assert rescore(FakeLlama(n_batch=4), [1, 2], tokens, 0.7) == pytest.approx(logps)


def test_unknown_rescore_mode_is_rejected():
    with pytest.raises(ValueError):
        rescore(FakeLlama(), [1], [2], 0.7, mode="fast")


def test_generation_stops_at_a_stop_token_and_keeps_it():
    table = np.full((VOCAB, VOCAB), -50.0)
    table[:, 4] = 50.0  # every step almost surely samples token 4
    tokens, logps, reason = generate(
        FakeLlama(table), [0], 1.0, 10, np.random.default_rng(0), stop_ids={4}
    )
    assert (tokens, reason) == ([4], "stop_token")
    assert len(logps) == 1


def test_same_seed_gives_the_same_episode():
    a = generate(FakeLlama(), [1], 0.7, 8, np.random.default_rng(7), stop_ids={99})
    b = generate(FakeLlama(), [1], 0.7, 8, np.random.default_rng(7), stop_ids={99})
    assert a == b
