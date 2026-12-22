"""Hidden Markov models, in log space.

What it is: a start vector, a transition table and a score for each state at
each step. forward() adds up every path, viterbi() keeps the best one, and
posteriors() gives the chance of each state at each step.

Why it exists in a voice agent: speech doesn't flicker between "talking" and
"silent" every 10 ms. The transition table puts that fact into the decoder.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

LOG_2PI = np.log(2 * np.pi)


def logsumexp(a: np.ndarray, axis: int | None = None) -> np.ndarray:
    """ln(sum(exp(a))) without leaving log space."""
    top = np.max(a, axis=axis, keepdims=True)
    top = np.where(np.isfinite(top), top, 0.0)
    with np.errstate(divide="ignore"):
        out = np.log(np.sum(np.exp(a - top), axis=axis, keepdims=True)) + top
    return out.reshape(()) if axis is None else np.squeeze(out, axis=axis)


def safe_log(p) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return np.log(np.asarray(p, dtype=float))


@dataclass(frozen=True)
class HMM:
    """start[i], trans[i, j]: probabilities. Every method takes log_obs[t, i] = ln p(x_t | state i)."""
    start: np.ndarray
    trans: np.ndarray

    # [S11] add up every path, one column at a time
    def forward(self, log_obs: np.ndarray) -> tuple[float, np.ndarray]:
        log_a, alpha = safe_log(self.trans), np.empty_like(log_obs, dtype=float)
        alpha[0] = safe_log(self.start) + log_obs[0]
        for t in range(1, len(log_obs)):
            alpha[t] = logsumexp(alpha[t - 1][:, None] + log_a, axis=0) + log_obs[t]
        return float(logsumexp(alpha[-1])), alpha

    def backward(self, log_obs: np.ndarray) -> np.ndarray:
        log_a, beta = safe_log(self.trans), np.zeros_like(log_obs, dtype=float)
        for t in range(len(log_obs) - 2, -1, -1):
            beta[t] = logsumexp(log_a + log_obs[t + 1] + beta[t + 1], axis=1)
        return beta

    def posteriors(self, log_obs: np.ndarray) -> np.ndarray:
        """P(state at t | the whole sequence). Each row adds to 1."""
        total, alpha = self.forward(log_obs)
        return np.exp(alpha + self.backward(log_obs) - total)

    # [S12] the same loop with max in place of sum, plus a note of where each best came from
    def viterbi(self, log_obs: np.ndarray) -> tuple[float, np.ndarray]:
        log_a, best = safe_log(self.trans), safe_log(self.start) + log_obs[0]
        came_from = np.zeros(log_obs.shape, dtype=int)
        for t in range(1, len(log_obs)):
            options = best[:, None] + log_a
            came_from[t] = np.argmax(options, axis=0)
            best = options[came_from[t], np.arange(len(best))] + log_obs[t]
        path = np.empty(len(log_obs), dtype=int)
        path[-1] = np.argmax(best)
        for t in range(len(log_obs) - 1, 0, -1):
            path[t - 1] = came_from[t, path[t]]
        return float(best.max()), path


# [S13] the version without logs, kept to show it failing
def forward_no_log(model: HMM, obs: np.ndarray) -> float:
    alpha = model.start * obs[0]
    for row in obs[1:]:
        alpha = (alpha @ model.trans) * row
    return float(alpha.sum())


def every_path(model: HMM, log_obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The slow truth: all states^T paths and the log probability of each."""
    steps, states = log_obs.shape
    paths = np.array(list(product(range(states), repeat=steps)))
    scores = safe_log(model.start)[paths[:, 0]] + log_obs[np.arange(steps), paths].sum(axis=1)
    scores = scores + safe_log(model.trans)[paths[:, :-1], paths[:, 1:]].sum(axis=1)
    return paths, scores


def discrete_log_obs(emissions: np.ndarray, symbols: np.ndarray) -> np.ndarray:
    """emissions[state, symbol] -> log_obs[t, state]."""
    return safe_log(emissions)[:, symbols].T


def gaussian_log_obs(x: np.ndarray, means: np.ndarray, variances: np.ndarray) -> np.ndarray:
    """Independent Gaussians per feature: x[t, d], means[state, d] -> log_obs[t, state]."""
    gap = x[:, None, :] - means[None]
    return -0.5 * np.sum(LOG_2PI + np.log(variances) + gap ** 2 / variances, axis=2)


def random_hmm(rng: np.random.Generator, states: int, symbols: int) -> tuple[HMM, np.ndarray]:
    rows = lambda n, m: rng.dirichlet(np.ones(m), size=n)
    return HMM(rows(1, states)[0], rows(states, states)), rows(states, symbols)
