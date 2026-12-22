"""From a row of uncertain digits to the most believable number.

What it is: a beam search over score = audio + lambda * language model
- penalty per dropped piece. With a check digit it keeps only numbers that
add up. It also reports how far ahead the winner is.

Why it exists in a voice agent: the best number isn't always the best digit in
every place. And if two numbers are close, the agent should ask.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from p05_seqprob.capstone.case_number import check_digit_ok
from p05_seqprob.seq.ngram import END, NGramLM, fit_tuned

LM_ORDER = 3
LOG_CHANCE = np.log(0.1)      # a digit score of 0 means "no better than a random guess"


@dataclass(frozen=True)
class Settings:
    """Chosen on dev calls only: ./vl -m p05_seqprob tune"""
    lm_weight: float = 1.0
    drop_penalty: float = 1.0      # cost of calling a piece of sound "not a digit"
    margin: float = 2.0            # the winner must lead by this much, in nats
    beam: int = 300
    use_check_digit: bool = True

    def with_(self, **changes) -> "Settings":
        return replace(self, **changes)


@dataclass(frozen=True)
class Reading:
    number: str
    margin: float                  # score of the winner minus score of the runner-up
    ranked: tuple                  # ((number, score), ...), best first


def placed(number: str) -> tuple:
    """'261' -> ((0,'2'), (1,'6'), (2,'1')): the model learns what belongs at each place."""
    return tuple(enumerate(number))


def number_lm(numbers: list[str], order: int = LM_ORDER) -> NGramLM:
    longest = max(map(len, numbers))
    return fit_tuned(order, [placed(n) for n in numbers], {(i, d) for i in range(longest) for d in "0123456789"})


def greedy(logprobs: np.ndarray) -> str:
    """Audio only: the best digit for every piece of sound."""
    return "".join(str(int(np.argmax(row))) for row in logprobs)


class Decoder:
    """Keeps the language model's answers, because a sweep asks the same things again and again."""

    def __init__(self, lm: NGramLM | None):
        self.lm, self.memo = lm, {}

    def next_logprobs(self, number: str) -> tuple[np.ndarray, float]:
        """(ln P(each digit next), ln P(the number ends here))."""
        if self.lm is None:
            return np.zeros(10), 0.0
        key = (len(number), number[-(self.lm.n - 1):] if self.lm.n > 1 else "")
        if key not in self.memo:
            with np.errstate(divide="ignore"):
                logs = np.log(self.lm.next_probs(placed(number)))
            floor = logs[np.isfinite(logs)].min()
            digits = [self.lm.index.get((len(number), d)) for d in "0123456789"]
            self.memo[key] = (np.array([logs[i] if i is not None else floor for i in digits]), logs[self.lm.index[END]])
        return self.memo[key]

    # [S17] the beam: extend, merge, keep the best
    def search(self, logprobs: np.ndarray, s: Settings) -> list[tuple[str, float]]:
        """A number is kept as an integer with a 1 in front (261 -> 1261), so NumPy can merge equal ones."""
        codes, scores = np.array([1], dtype=np.int64), np.zeros(1)
        for row in logprobs:
            prior = np.array([self.next_logprobs(str(c)[1:])[0] for c in codes.tolist()])
            longer = scores[:, None] + (row - LOG_CHANCE) + s.lm_weight * prior
            all_codes = np.concatenate([codes, (codes[:, None] * 10 + np.arange(10)).ravel()])
            all_scores = np.concatenate([scores - s.drop_penalty, longer.ravel()])
            order = np.argsort(-all_scores, kind="stable")
            _, first = np.unique(all_codes[order], return_index=True)       # the best way to reach each number
            keep = order[np.sort(first)[:s.beam]]
            codes, scores = all_codes[keep], all_scores[keep]
        numbers = [str(c)[1:] for c in codes.tolist()]
        done = [(n, float(v) + s.lm_weight * self.next_logprobs(n)[1]) for n, v in zip(numbers, scores)]
        return sorted(done, key=lambda pair: -pair[1])

    # [S20] the winner, and how far ahead it is
    def read(self, logprobs: np.ndarray, s: Settings) -> Reading:
        ranked = self.search(logprobs, s)
        if s.use_check_digit:
            ranked = [(n, v) for n, v in ranked if check_digit_ok(n)]
        if not ranked:
            return Reading("", 0.0, ())
        lead = ranked[0][1] - ranked[1][1] if len(ranked) > 1 else np.inf
        return Reading(ranked[0][0], float(lead), tuple(ranked[:5]))
