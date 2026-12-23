"""Surprise, perplexity, and the two units people mix up.

What it is: perplexity is 2^(bits per symbol) or e^(nats per symbol). Both give
the same number. Entropy, cross-entropy and KL come from P4 and are in nats.

Why it exists in a voice agent: perplexity says how many equally likely choices
the model is stuck between. For a digit with no pattern, the answer is 10.
"""
from __future__ import annotations

import numpy as np

from p04_gradlab.learn.calibrate import cross_entropy, entropy, kl  # noqa: F401  (re-exported, in nats)

NATS_PER_BIT = np.log(2.0)


# [S7] one surprise, two units
def to_bits(nats: float) -> float:
    return nats / NATS_PER_BIT


def perplexity_from_bits(bits_per_symbol: float) -> float:
    return float(2.0 ** bits_per_symbol)


def perplexity_from_nats(nats_per_symbol: float) -> float:
    return float(np.exp(nats_per_symbol))
