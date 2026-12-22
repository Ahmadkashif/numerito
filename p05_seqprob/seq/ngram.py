"""An n-gram language model: count what follows what, then divide.

What it is: NGramLM(n, smoothing) over any symbols (letters, words or digits).
"none" is the plain count ratio, "addk" adds k to every count, and "interp"
mixes the orders 1..n so an unseen context falls back to shorter ones.

Why it exists in a voice agent: the audio says "five or nine"; the language
model says which one belongs at this place in a case number.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Hashable, Iterable, Sequence

import numpy as np

START, END, UNKNOWN = "<s>", "</s>", "<unk>"
SMOOTHINGS = ("none", "addk", "interp")
DEFAULT_K = 0.1
TUNE_EVERY = 10          # one sequence in ten sets the mixing weights
Symbols = Sequence[Hashable]


class NGramLM:
    def __init__(self, n: int, smoothing: str = "addk", k: float = DEFAULT_K, weights: Sequence[float] | None = None):
        if n < 1 or smoothing not in SMOOTHINGS:
            raise ValueError(f"n must be at least 1 and smoothing one of {SMOOTHINGS}")
        self.n, self.smoothing, self.k = n, smoothing, k
        # Weight of order 1, 2, .. n. By default each order counts three times as much as the one below.
        raw = np.array(weights if weights is not None else [3.0 ** i for i in range(n)])
        self.weights = raw / raw.sum()

    # [S5] fitting is counting
    def fit(self, sequences: Iterable[Symbols], vocab: Iterable[Hashable] | None = None) -> "NGramLM":
        sequences = [tuple(s) for s in sequences]
        seen = set(vocab) if vocab is not None else {x for s in sequences for x in s}
        self.vocab = sorted(seen, key=str) + ([UNKNOWN] if vocab is not None else []) + [END]
        self.index = {x: i for i, x in enumerate(self.vocab)}
        self.counts = [defaultdict(Counter) for _ in range(self.n)]      # counts[order-1][context][symbol]
        for s in sequences:
            padded = (START,) * (self.n - 1) + tuple(self.known(x) for x in s) + (END,)
            for at in range(self.n - 1, len(padded)):
                for order in range(1, self.n + 1):
                    self.counts[order - 1][padded[at - order + 1:at]][padded[at]] += 1
        self.totals = [{c: sum(row.values()) for c, row in table.items()} for table in self.counts]
        self._memo: dict[tuple, np.ndarray] = {}
        return self

    def known(self, symbol: Hashable) -> Hashable:
        return symbol if symbol in self.index or UNKNOWN not in self.index else UNKNOWN

    def _ratio(self, order: int, context: tuple, k: float) -> np.ndarray:
        """(count + k) / (total + k * V) for every symbol, using the last order-1 symbols."""
        context = context[len(context) - (order - 1):]
        row, total = self.counts[order - 1].get(context, {}), self.totals[order - 1].get(context, 0)
        counts = np.zeros(len(self.vocab))
        for symbol, count in row.items():
            counts[self.index[symbol]] = count
        bottom = total + k * len(self.vocab)
        return (counts + k) / bottom if bottom > 0 else np.zeros(len(self.vocab))

    # [S6] smoothing: leave some probability for what was never seen
    def next_probs(self, context: Symbols) -> np.ndarray:
        """P(next symbol | the last n-1 symbols), in the order of self.vocab."""
        padded = (START,) * (self.n - 1) + tuple(self.known(x) for x in context)
        key = padded[len(padded) - (self.n - 1):]
        if key not in self._memo:
            self._memo[key] = self._mixed(key) if self.smoothing == "interp" else self._ratio(
                self.n, key, self.k if self.smoothing == "addk" else 0.0)
        return self._memo[key]

    def _mixed(self, key: tuple) -> np.ndarray:
        """Orders whose context was never seen hand their weight to the others."""
        usable = [o for o in range(1, self.n + 1) if o == 1 or self.totals[o - 1].get(key[len(key) - (o - 1):], 0)]
        weights = np.array([self.weights[o - 1] for o in usable])
        parts = [self._ratio(o, key, self.k if o == 1 else 0.0) for o in usable]
        return np.einsum("i,ij->j", weights / weights.sum(), np.array(parts))

    # [S6] learn the mixing weights on text the counts have not seen
    def tune_weights(self, sequences: Iterable[Symbols], rounds: int = 30) -> "NGramLM":
        """EM: each order's new weight is the share of the credit it earned for the symbols that came next."""
        rows = []
        for s in sequences:
            padded = (START,) * (self.n - 1) + tuple(self.known(x) for x in s) + (END,)
            for at in range(self.n - 1, len(padded)):
                context, symbol = padded[at - self.n + 1:at], self.index[padded[at]]
                rows.append([self._ratio(o, context, self.k if o == 1 else 0.0)[symbol] for o in range(1, self.n + 1)])
        table = np.array(rows)
        for _ in range(rounds):
            credit = table * self.weights
            self.weights = np.mean(credit / credit.sum(axis=1, keepdims=True), axis=0)
        self._memo = {}
        return self

    def symbol_logprobs(self, sequence: Symbols) -> list[float]:
        """ln P of each symbol and of the end mark. minus infinity means "impossible"."""
        steps, sequence = [], tuple(sequence)
        with np.errstate(divide="ignore"):
            for i, symbol in enumerate(sequence + (END,)):
                at = self.index.get(self.known(symbol))
                p = self.next_probs(sequence[:i])[at] if at is not None else 0.0
                steps.append(float(np.log(p)))
        return steps

    def logprob(self, sequence: Symbols) -> float:
        return float(sum(self.symbol_logprobs(sequence)))

    # [S7] perplexity: the average surprise, turned back into a number of choices
    def nats_per_symbol(self, sequences: Iterable[Symbols]) -> float:
        steps = [lp for s in sequences for lp in self.symbol_logprobs(s)]
        return -float(np.mean(steps))

    def perplexity(self, sequences: Iterable[Symbols]) -> float:
        return float(np.exp(self.nats_per_symbol(sequences)))

    # [S8] temperature and top-k
    def sample(self, rng: np.random.Generator, temperature: float = 1.0, top_k: int | None = None,
               max_len: int = 200) -> list:
        out: list = []
        while len(out) < max_len:
            symbol = self.vocab[draw(self.next_probs(out), rng, temperature, top_k)]
            if symbol == END:
                break
            out.append(symbol)
        return out


def fit_tuned(n: int, sequences: list, vocab: Iterable[Hashable] | None = None, k: float = DEFAULT_K) -> NGramLM:
    """Interpolated model: weights learned on every tenth sequence, then counts taken from all of them."""
    vocab = set(vocab) if vocab is not None else {x for s in sequences for x in s}
    kept = [s for i, s in enumerate(sequences) if i % TUNE_EVERY]
    tuned = NGramLM(n, "interp", k).fit(kept, vocab).tune_weights(sequences[::TUNE_EVERY])
    return NGramLM(n, "interp", k, tuned.weights).fit(sequences, vocab)


def reshape(probs: np.ndarray, temperature: float = 1.0, top_k: int | None = None) -> np.ndarray:
    """p^(1/T), cut to the k largest, and rescaled. T = 0 means: always the largest."""
    if temperature <= 0 or top_k == 1:
        return np.eye(len(probs))[int(np.argmax(probs))]
    with np.errstate(divide="ignore"):
        logs = np.log(probs) / temperature
    if top_k is not None and top_k < len(probs):
        kept = np.argsort(-probs, kind="stable")[:top_k]
        cut = np.full(len(probs), -np.inf)
        cut[kept] = logs[kept]
        logs = cut
    powered = np.exp(logs - logs.max())
    return powered / powered.sum()


def draw(probs: np.ndarray, rng: np.random.Generator, temperature: float = 1.0, top_k: int | None = None) -> int:
    return int(rng.choice(len(probs), p=reshape(probs, temperature, top_k)))
