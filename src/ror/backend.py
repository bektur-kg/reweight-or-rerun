"""The only place that talks to llama.cpp.

Verified against llama-cpp-python 0.3.37 (llama_cpp/llama.py, _internals.py).

Logits are requested only at the positions we need (decision A6). We build
each llama.cpp batch ourselves, mark which positions should produce output,
and read those rows with llama_get_logits_ith. This uses the library's
internal batch and context objects (Llama._batch, Llama._ctx), which is why
the library version is pinned.

Before, the model was loaded with logits_all=True, which copies one full
vocabulary row (about 152k floats) for every token, prompt included.
"""

import llama_cpp
import numpy as np
from llama_cpp import Llama


def load(
    path, n_ctx: int = 2048, n_gpu_layers: int = 0, n_batch: int = 512, n_ubatch: int = 512
) -> Llama:
    """Load a GGUF model.

    n_batch is how many tokens go through the network in one pass. It changes
    the numbers: measured on CPU on 2026-11-17, rescoring in one batch differs
    from token-by-token generation by up to 3e-3 per token for FP16 and about
    1 nat for Q4_K_S. See docs/STATUS.md, Finding 1, and decisions A2/A3.
    n_ubatch is the physical batch size inside llama.cpp; it is recorded too.
    """
    return Llama(
        model_path=str(path),
        n_ctx=n_ctx,
        n_gpu_layers=n_gpu_layers,
        n_batch=n_batch,
        n_ubatch=n_ubatch,
        logits_all=False,
        verbose=False,
    )


def info(llm: Llama) -> dict:
    """Settings that change the numbers, for meta.json."""
    p = llm.context_params
    return {
        "llama_cpp_python": llama_cpp.__version__,
        "n_ctx": llm.n_ctx(),
        "n_batch": llm.n_batch,
        "n_ubatch": p.n_ubatch,
        "n_gpu_layers": llm.model_params.n_gpu_layers,
    }


def tokenize(llm: Llama, text: str) -> list[int]:
    """Tokenize a fully rendered prompt. Special tokens like <|im_start|> are parsed."""
    return llm.tokenize(text.encode("utf-8"), add_bos=False, special=True)


def feed(llm: Llama, token_ids, rows, fn) -> list:
    """Append tokens to the context and return [fn(i, logits_i) for i in rows].

    rows are indices into token_ids, sorted ascending. logits_i is the model's
    raw prediction for the token that would follow token_ids[i]. It is a view
    into llama.cpp's buffer that is only valid inside fn, so fn must reduce it
    (for example to one log probability) instead of keeping it.

    Tokens go through the network in chunks of llm.n_batch, exactly as
    Llama.eval does, so the arithmetic layout matches the library's own.
    """
    token_ids, rows = list(token_ids), list(rows)
    if rows != sorted(set(rows)) or (rows and not 0 <= rows[0] <= rows[-1] < len(token_ids)):
        raise ValueError("rows must be sorted, unique indices into token_ids")
    if llm.n_tokens + len(token_ids) > llm.n_ctx():
        raise ValueError(f"context overflow: {llm.n_tokens} + {len(token_ids)} > {llm.n_ctx()}")

    wanted = set(rows)
    out = []
    n_vocab = llm.n_vocab()
    batch = llm._batch.batch
    llm._ctx.kv_cache_seq_rm(-1, llm.n_tokens, -1)  # drop anything after our position
    for start in range(0, len(token_ids), llm.n_batch):
        chunk = token_ids[start : start + llm.n_batch]
        n_past = llm.n_tokens
        batch.n_tokens = len(chunk)
        flagged = []
        for j, token in enumerate(chunk):
            batch.token[j] = token
            batch.pos[j] = n_past + j
            batch.seq_id[j][0] = 0
            batch.n_seq_id[j] = 1
            batch.logits[j] = (start + j) in wanted
            if batch.logits[j]:
                flagged.append(j)
        llm._ctx.decode(llm._batch)
        for j in flagged:
            row = np.ctypeslib.as_array(llm._ctx.get_logits_ith(j), shape=(n_vocab,))
            out.append(fn(start + j, row))
        llm.input_ids[n_past : n_past + len(chunk)] = chunk
        llm.n_tokens += len(chunk)
    return out


def chat_template(llm: Llama) -> str:
    return llm.metadata["tokenizer.chat_template"]


def stop_ids(llm: Llama) -> set[int]:
    """Tokens that end an assistant turn: end-of-sequence and <|im_end|>."""
    return {llm.token_eos(), *tokenize(llm, "<|im_end|>")}


def detokenize(llm: Llama, token_ids: list[int]) -> str:
    return llm.detokenize(token_ids, special=True).decode("utf-8", errors="replace")
