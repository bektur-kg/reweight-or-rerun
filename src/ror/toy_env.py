"""A toy world with a known answer, for gate G1: BFCL task simple_python_0 made finite.

The task asks for the area of a triangle with base 10 and height 5. In the toy,
FP16 and Q4 can only write the six answers in ANSWERS, each in one go. Their
probabilities are made up (teaching numbers, not measurements); the rewards are
what BFCL's own checker says (tests/test_toy_env.py checks this). Because the
world is finite, Q4's true success rate is exact: V = sum_a P_Q4(a) * R(a).

Real episodes have about 30 generated tokens and the weight multiplies over all
of them. To show that (the horizon effect), a case can add L "filler" tokens
after the answer: whitespace inside the JSON arguments, which the checker
ignores. At each filler token FP16 writes no space with probability 0.9 and Q4
with probability 0.8. Filler changes the weight but never the reward, so the
truth stays the same while the weights get noisier.

The samplers return the same shapes the runner logs: per-token log
probabilities under Q4 (`logp_target`, as in scores.jsonl) and FP16
(`logp_ref`, as in trajectories.jsonl), plus the reward.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Answer:
    text: str
    reward: int  # 1 = BFCL checker accepts it


def _call(arguments: str) -> str:
    return (
        '<tool_call>\n{"name": "calculate_triangle_area", "arguments": '
        + arguments
        + "}\n</tool_call>"
    )


ANSWERS = (
    Answer(_call('{"base": 10, "height": 5}'), 1),
    Answer(_call('{"base": 10, "height": 5, "unit": "units"}'), 1),
    Answer(_call('{"base": 5, "height": 10}'), 0),  # base and height swapped
    Answer(_call('{"base": 10, "height": 5, "unit": "cm"}'), 0),  # unit not allowed
    Answer("The area of the triangle is 25 square units.", 0),  # no tool call
    Answer(_call('{"height": 5, "base": 10}'), 1),  # correct, but FP16 almost never writes it
)

# P_FP16(answer), in the order of ANSWERS. FP16 succeeds 80% of the time.
FP16 = (0.598, 0.200, 0.100, 0.050, 0.050, 0.002)

# One filler token (no space, space): FP16 and Q4 probabilities.
FILLER_FP16 = (0.9, 0.1)
FILLER_TARGET = (0.8, 0.2)


@dataclass(frozen=True)
class Case:
    name: str
    target: tuple  # P_target(answer), in the order of ANSWERS
    n_filler: int = 0  # filler tokens after the answer

    def true_value(self) -> float:
        """Exact success rate of the target: sum of P_target(answer) * reward."""
        return float(sum(p * a.reward for p, a in zip(self.target, ANSWERS)))


_Q4 = (0.450, 0.200, 0.170, 0.080, 0.096, 0.004)

CASES = {
    c.name: c
    for c in (
        # Near-clone: weights between 0.96 and 1.1.
        Case("q8_like", (0.580, 0.210, 0.110, 0.050, 0.048, 0.002)),
        # Clear shift (V 0.80 -> 0.654), weights between 0.75 and 2.
        Case("q4_like", _Q4),
        # Low overlap: Q4 writes the rare correct answer 30% of the time, FP16 0.2%
        # (weight 150). Most small batches of FP16 logs never contain it.
        Case("low_overlap", (0.300, 0.100, 0.170, 0.080, 0.050, 0.300)),
        # Horizon: q4_like plus filler tokens. Same truth, weights multiply over tokens.
        Case("q4_horizon_8", _Q4, 8),
        Case("q4_horizon_32", _Q4, 32),
        Case("q4_horizon_128", _Q4, 128),
    )
}


def sample_logs(case: Case, n: int, rng: np.random.Generator):
    """n FP16 episodes, scored by both policies: (logp_target, logp_ref, reward).

    logp_* have shape (n, 1 + n_filler): column 0 is the answer, the rest filler tokens.
    """
    answer = rng.choice(len(ANSWERS), size=n, p=FP16)
    filler = rng.choice(2, size=(n, case.n_filler), p=FILLER_FP16)
    logp_ref = np.column_stack([np.log(FP16)[answer], np.log(FILLER_FP16)[filler]])
    logp_target = np.column_stack([np.log(case.target)[answer], np.log(FILLER_TARGET)[filler]])
    reward = np.array([a.reward for a in ANSWERS])[answer]
    return logp_target, logp_ref, reward


def sample_live(case: Case, n: int, rng: np.random.Generator) -> np.ndarray:
    """Rewards of n episodes written by the target itself (live evaluation)."""
    answer = rng.choice(len(ANSWERS), size=n, p=case.target)
    return np.array([a.reward for a in ANSWERS])[answer]


def filler_second_moment(case: Case) -> float:
    """E_FP16[w^2] of the filler part: one token's value to the power L.

    One token: sum over choices of P_Q4^2 / P_FP16. With the answer's own factor,
    1 / E[w^2] is the population ESS fraction (ESS / n for very large n).
    """
    one = sum(t * t / r for t, r in zip(FILLER_TARGET, FILLER_FP16))
    return float(one**case.n_filler)


def answer_second_moment(case: Case) -> float:
    """E_FP16[w^2] of the answer choice: sum over answers of P_target^2 / P_FP16."""
    return float(sum(t * t / r for t, r in zip(case.target, FP16)))
