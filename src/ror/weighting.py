"""From FP16's logs and a target's scores to weighted estimates (decision A17).

FP16 wrote each answer and logged, per token, how likely it was to write that
token. A target format (Q8_0, Q6_K, Q4_K_S) then reread the same tokens and gave
its own log probability. For one episode,

    log w = sum of the target's log probabilities - sum of FP16's,

counting only the agent's own tokens (assistant_mask). `pair` builds these log
weights and refuses to guess when the two files disagree; `summarise` hands them
to the G1-tested estimators in ror.estimators.
"""

import numpy as np

from ror.estimators import ess, is_estimate, q_max, snis_estimate


def pair(fp16_records: list[dict], score_records: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Episode log weights and rewards, in FP16's episode order.

    Every FP16 episode needs exactly one score record with the same task, seed and
    token count. Anything else is an error: an episode is never dropped or guessed.
    """
    scores = {}
    for s in score_records:
        if s["episode"] in scores:
            raise ValueError(f"episode {s['episode']} scored twice")
        scores[s["episode"]] = s
    fp16 = sorted(fp16_records, key=lambda r: r["episode"])
    episodes = {r["episode"] for r in fp16}
    if missing := sorted(episodes - scores.keys()):
        raise ValueError(f"missing scores for episodes {missing[:10]}")
    if extra := sorted(scores.keys() - episodes):
        raise ValueError(f"extra scores for episodes {extra[:10]} that FP16 never logged")

    log_w, reward = [], []
    for r in fp16:
        s = scores[r["episode"]]
        e = r["episode"]
        if s["task_id"] != r["task_id"]:
            raise ValueError(f"episode {e}: task {s['task_id']} scored, {r['task_id']} logged")
        if s["seed"] != r["seed"]:
            raise ValueError(f"episode {e}: seed differs between log and scores")
        n = len(r["token_ids"])
        if not (len(r["logp_ref"]) == len(r["assistant_mask"]) == len(s["logp_target"]) == n):
            raise ValueError(f"episode {e}: token counts differ between log and scores")
        mask = np.asarray(r["assistant_mask"], dtype=bool)
        tgt = np.asarray(s["logp_target"], dtype=np.float64)[mask]
        ref = np.asarray(r["logp_ref"], dtype=np.float64)[mask]
        log_w.append(float(np.sum(tgt) - np.sum(ref)))
        reward.append(float(r["reward"]))
    return np.array(log_w), np.array(reward)


def summarise(log_w: np.ndarray, reward: np.ndarray) -> dict:
    """One row of the pilot table: estimates with 95% intervals and the diagnostics.

    The mean raw weight is IS with every reward set to 1, so it comes with the same
    interval. Its expectation is 1 unless the target writes answers FP16 never does.
    """
    log_w = np.asarray(log_w, dtype=np.float64)
    finite = log_w[np.isfinite(log_w)]
    return {
        "n": len(log_w),
        "snis": snis_estimate(log_w, reward),
        "is": is_estimate(log_w, reward),
        "mean_weight": is_estimate(log_w, np.ones_like(log_w)),
        "ess": ess(log_w),
        "q_max": q_max(log_w),
        "log_w_min": float(finite.min()) if len(finite) else float("nan"),
        "log_w_max": float(finite.max()) if len(finite) else float("nan"),
    }
