"""A fake model for tests, so no model file is needed.

Its logits depend only on the last token, so correct log probabilities are
easy to compute by hand. With batch_drift > 0 it imitates Finding 1: tokens
that pass through the network in a chunk of more than one token get slightly
different logits than tokens fed one at a time.
"""

import numpy as np

VOCAB = 5
TABLE = np.random.default_rng(0).normal(size=(VOCAB, VOCAB))  # row = last token


class FakeLlama:
    def __init__(self, table=TABLE, n_batch=512, batch_drift=0.0, n_ctx=4096):
        self.table = np.asarray(table, dtype=np.float32)
        self.n_batch = n_batch
        self.batch_drift = batch_drift
        self._n_ctx = n_ctx
        self.n_tokens = 0
        self.calls = []  # chunk sizes, to check the layout

    def reset(self):
        self.n_tokens = 0

    def n_ctx(self):
        return self._n_ctx

    def n_vocab(self):
        return self.table.shape[1]


def fake_feed(llm, token_ids, rows, fn):
    """Same contract as ror.backend.feed, for FakeLlama."""
    token_ids, wanted, out = list(token_ids), set(rows), []
    for start in range(0, len(token_ids), llm.n_batch):
        chunk = token_ids[start : start + llm.n_batch]
        llm.calls.append(len(chunk))
        # A drift that differs per vocabulary entry (a constant shift would
        # cancel in the softmax).
        drift = llm.batch_drift if len(chunk) > 1 else 0.0
        tilt = np.arange(llm.n_vocab(), dtype=np.float32)
        for j, token in enumerate(chunk):
            if start + j in wanted:
                out.append(fn(start + j, llm.table[token] + np.float32(drift) * tilt))
        llm.n_tokens += len(chunk)
    return out
