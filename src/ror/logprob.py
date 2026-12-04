"""Log probabilities of tokens under temperature sampling.

The thesis depends on the exact probability a model gave to each sampled
token. We compute it ourselves from raw logits, in float64, so that the
number does not depend on what a sampler chooses to report.
"""

import numpy as np


def log_softmax(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Return log p(token) for every token, where p = softmax(logits / T)."""
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    z = np.asarray(logits, dtype=np.float64) / temperature
    # Subtracting the maximum first keeps exp() from overflowing.
    # Mathematically it changes nothing: the shift cancels in the ratio.
    z = z - np.max(z)
    return z - np.log(np.sum(np.exp(z)))


def token_logprob(logits: np.ndarray, token_id: int, temperature: float) -> float:
    """Return log p(token_id) under softmax(logits / T)."""
    if not 0 <= token_id < len(logits):
        raise IndexError(f"token_id {token_id} outside vocabulary of {len(logits)}")
    return float(log_softmax(logits, temperature)[token_id])
