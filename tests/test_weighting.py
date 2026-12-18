"""Pairing FP16's logs with a target's scores, then weighting (decision A17).

The running example is three FP16 episodes of BFCL tasks. FP16 wrote each answer
and logged its own log probability per token; a target (say Q4) then reread the
same tokens. Every expected number below is worked out by hand in the comments.
"""

import math

import numpy as np
import pytest

from ror.weighting import pair, summarise


def gen(episode, task, seed, logp_ref, reward, mask=None):
    return {"episode": episode, "task_id": task, "seed": seed,
            "token_ids": list(range(len(logp_ref))), "logp_ref": logp_ref,
            "assistant_mask": mask if mask is not None else [True] * len(logp_ref),
            "reward": reward}


def score(episode, task, seed, logp_target):
    return {"episode": episode, "task_id": task, "seed": seed, "logp_target": logp_target}


FP16 = [
    gen(0, "simple_python_0", 11, [-0.1, -0.2], True),
    gen(1, "simple_python_7", 12, [-0.5], False),
    gen(2, "simple_python_3", 13, [-0.3, -0.3, -0.4], True),
]
# Q4 is more sure of episode 0's tokens and less sure of episode 2's.
Q4 = [
    score(0, "simple_python_0", 11, [-0.1, -0.2 + math.log(2)]),   # log w = log 2
    score(1, "simple_python_7", 12, [-0.5]),                       # log w = 0
    score(2, "simple_python_3", 13, [-0.3, -0.3, -0.4 - math.log(2)]),  # log w = -log 2
]


def test_pair_gives_episode_log_weights_and_rewards():
    log_w, reward = pair(FP16, Q4)
    assert log_w == pytest.approx([math.log(2), 0.0, -math.log(2)], abs=1e-12)
    assert reward.tolist() == [1.0, 0.0, 1.0]


def test_pair_matches_by_episode_not_by_file_order():
    log_w, _ = pair(FP16, list(reversed(Q4)))
    assert log_w == pytest.approx([math.log(2), 0.0, -math.log(2)], abs=1e-12)


def test_pair_counts_only_the_agents_own_tokens():
    # Token 1 is not the agent's (mask False), so its log ratio of log 3 is ignored.
    ref = [gen(0, "t", 1, [-0.1, -0.2], True, mask=[True, False])]
    tgt = [score(0, "t", 1, [-0.1 + math.log(2), -0.2 + math.log(3)])]
    log_w, _ = pair(ref, tgt)
    assert log_w == pytest.approx([math.log(2)], abs=1e-12)


@pytest.mark.parametrize("bad, words", [
    (Q4[:2], "missing"),                                            # an episode dropped
    (Q4 + [score(3, "simple_python_9", 14, [-0.1])], "extra"),      # one too many
    ([Q4[0], score(1, "simple_python_8", 12, [-0.5]), Q4[2]], "task"),
    ([Q4[0], score(1, "simple_python_7", 99, [-0.5]), Q4[2]], "seed"),
    ([Q4[0], score(1, "simple_python_7", 12, [-0.5, -0.1]), Q4[2]], "token"),
    ([Q4[0], Q4[0], Q4[1], Q4[2]], "twice"),
])
def test_pair_refuses_to_guess(bad, words):
    with pytest.raises(ValueError, match=words):
        pair(FP16, bad)


def test_placebo_weights_reproduce_the_logged_success_rate_exactly():
    # FP16 rescoring itself: every log w is 0, every weight 1.
    rewards = np.array([1, 1, 0, 1, 1, 1, 0, 1], dtype=float)
    row = summarise(np.zeros(8), rewards)
    assert row["snis"].value == 6 / 8
    assert row["is"].value == 6 / 8
    assert row["ess"] == 8
    assert row["q_max"] == 1 / 8
    assert row["mean_weight"].value == 1.0
    assert row["mean_weight"].se == 0.0


def test_summarise_on_the_hand_example():
    # w = 2, 1, 0.5 and rewards 1, 0, 1.
    # SNIS = (2 + 0.5) / 3.5 = 5/7.  IS = 2.5 / 3.  Mean weight = 3.5 / 3.
    # ESS = 3.5^2 / (4 + 1 + 0.25) = 12.25 / 5.25 = 7/3.  q_max = 2 / 3.5 = 4/7.
    log_w = np.log([2.0, 1.0, 0.5])
    row = summarise(log_w, np.array([1.0, 0.0, 1.0]))
    assert row["n"] == 3
    assert row["snis"].value == pytest.approx(5 / 7)
    assert row["is"].value == pytest.approx(2.5 / 3)
    assert row["mean_weight"].value == pytest.approx(3.5 / 3)
    assert row["ess"] == pytest.approx(7 / 3)
    assert row["q_max"] == pytest.approx(4 / 7)
    assert row["log_w_min"] == pytest.approx(math.log(0.5))
    assert row["log_w_max"] == pytest.approx(math.log(2.0))


def test_summarise_does_not_clip_or_drop_a_nonfinite_episode():
    row = summarise(np.array([0.0, np.nan, 0.0]), np.array([1.0, 1.0, 0.0]))
    assert not row["snis"].ok and not row["is"].ok
    assert row["n"] == 3
