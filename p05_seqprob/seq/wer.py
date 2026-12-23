"""Word error rate and character error rate, with the mistakes lined up.

What it is: the edit-distance table (Levenshtein), a walk back through it to
name every mistake, and WER = (S + D + I) / words in the reference.

Why it exists in a voice agent: it is the standard score for speech
recognition. It can pass 100%, because extra words count as mistakes too.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

HIT, SUB, DEL, INS = "=", "S", "D", "I"


@dataclass(frozen=True)
class Score:
    hits: int
    subs: int
    dels: int
    ins: int

    @property
    def errors(self) -> int:
        return self.subs + self.dels + self.ins

    @property
    def rate(self) -> float:
        """Errors per reference symbol. An empty reference gives 0 when the guess is empty too, else infinity."""
        length = self.hits + self.subs + self.dels
        return self.errors / length if length else (float("inf") if self.ins else 0.0)


# [S9] the table: cheapest way to turn ref[:i] into hyp[:j]
def distance_table(ref: Sequence, hyp: Sequence) -> np.ndarray:
    d = np.zeros((len(ref) + 1, len(hyp) + 1), dtype=int)
    d[:, 0], d[0, :] = np.arange(len(ref) + 1), np.arange(len(hyp) + 1)
    for i, r in enumerate(ref, 1):
        for j, h in enumerate(hyp, 1):
            d[i, j] = min(d[i - 1, j - 1] + (r != h), d[i - 1, j] + 1, d[i, j - 1] + 1)
    return d


# [S9] walk back from the corner and name each step
def align(ref: Sequence, hyp: Sequence) -> list[tuple[str, object, object]]:
    d, i, j, steps = distance_table(ref, hyp), len(ref), len(hyp), []
    while i or j:
        if i and j and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            steps.append((HIT if ref[i - 1] == hyp[j - 1] else SUB, ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i and d[i, j] == d[i - 1, j] + 1:
            steps.append((DEL, ref[i - 1], None))
            i -= 1
        else:
            steps.append((INS, None, hyp[j - 1]))
            j -= 1
    return steps[::-1]


def score(ref: Sequence, hyp: Sequence) -> Score:
    kinds = [kind for kind, _, _ in align(ref, hyp)]
    return Score(*(kinds.count(k) for k in (HIT, SUB, DEL, INS)))


def wer(ref: str, hyp: str) -> float:
    return score(ref.split(), hyp.split()).rate


def cer(ref: str, hyp: str) -> float:
    return score(list(ref), list(hyp)).rate


def pretty(ref: Sequence, hyp: Sequence) -> str:
    """Three lines: reference, guess, and S, D or I under each mistake."""
    rows = [[], [], []]
    for kind, r, h in align(ref, hyp):
        cells = ["*" if r is None else str(r), "*" if h is None else str(h), "" if kind == HIT else kind]
        width = max(map(len, cells))
        for row, cell in zip(rows, cells):
            row.append(cell.ljust(width))
    return "\n".join(f"{name}  {' '.join(row)}".rstrip() for name, row in zip(("REF", "HYP", "   "), rows))
