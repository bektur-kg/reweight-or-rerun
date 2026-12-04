"""Generate with our own sampler and score existing tokens (teacher forcing).

generate():  the model writes tokens; we record the log probability it gave
             to each token it wrote.
rescore():   a model reads tokens someone else wrote; we record the log
             probability it would have given to each of them.

The importance weight of an episode is exp(sum(rescore) - sum(generate)).
"""

import time

import numpy as np

from ror.backend import feed
from ror.logprob import log_softmax

RESCORE_MODES = ("batched", "exact")


def generate(llm, prompt_ids, temperature, max_tokens, rng, stop_ids, timings=None):
    """Sample up to max_tokens tokens. Return (token_ids, logps, stop_reason).

    Sampling uses the full distribution: no top-k, top-p or penalties.
    A sampled stop token is included, because sampling it had a probability.
    Layout: the prompt in chunks of n_batch, then one token per pass.
    If a dict is passed as timings, timings["prefill_seconds"] is set to the
    time spent on the prompt (for the cost model, decision A4).
    """
    t0 = time.perf_counter()
    llm.reset()
    prompt_ids = list(prompt_ids)
    tokens, logps = [], []

    def sample(_, logits):
        logp = log_softmax(logits, temperature)
        token = int(rng.choice(len(logp), p=np.exp(logp)))
        tokens.append(token)
        logps.append(float(logp[token]))

    feed(llm, prompt_ids, [len(prompt_ids) - 1], sample)
    if timings is not None:
        timings["prefill_seconds"] = time.perf_counter() - t0
    while tokens[-1] not in stop_ids:
        if len(tokens) == max_tokens:
            return tokens, logps, "max_tokens"
        feed(llm, [tokens[-1]], [0], sample)
    return tokens, logps, "stop_token"


def rescore(llm, prompt_ids, token_ids, temperature, mode="batched"):
    """Return the log probability of each token in token_ids, given the prompt.

    mode="batched": one pass over prompt + tokens in chunks of n_batch. Fast,
        but on quantized CPU kernels it differs from generation (Finding 1).
    mode="exact": replays generation's layout, the prompt in chunks and then
        one token per pass. Matches generate() exactly; costs about as much as
        generating. Decision A3 says when the study switches to it.
    No sampling happens in either mode.
    """
    if mode not in RESCORE_MODES:
        raise ValueError(f"mode must be one of {RESCORE_MODES}, got {mode!r}")
    llm.reset()
    prompt_ids, token_ids = list(prompt_ids), list(token_ids)
    if not token_ids:
        return []

    def logp_of(token):
        return lambda _, logits: float(log_softmax(logits, temperature)[token])

    if mode == "exact":
        out = feed(llm, prompt_ids, [len(prompt_ids) - 1], logp_of(token_ids[0]))
        for prev, token in zip(token_ids[:-1], token_ids[1:]):
            out += feed(llm, [prev], [0], logp_of(token))
        return out

    # The prediction after the last token is not needed, so it is not fed.
    sequence = prompt_ids + token_ids[:-1]
    first = len(prompt_ids) - 1  # row that predicts token_ids[0]
    return feed(
        llm,
        sequence,
        range(first, len(sequence)),
        lambda i, logits: float(log_softmax(logits, temperature)[token_ids[i - first]]),
    )
