"""Text to fit the language models on, already split into fit and held-out parts.

What it is: makemore's list of names (letters) and LibriSpeech dev-clean
transcripts (words), split so that no reader is on both sides.
Why it exists in a voice agent: perplexity on text the model has already read
says nothing.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from p05_seqprob import DATA_DIR, DEFAULT_SEED

HELD_OUT_SHARE = 0.2
MIN_WORD_COUNT = 2       # rarer words become <unk>


def names(seed: int = DEFAULT_SEED) -> tuple[list, list]:
    words = sorted(set((DATA_DIR / "text" / "names.txt").read_text().split()))
    order = np.random.default_rng(seed).permutation(len(words))
    cut = int(len(words) * HELD_OUT_SHARE)
    return [tuple(words[i]) for i in order[cut:]], [tuple(words[i]) for i in order[:cut]]


def librispeech(seed: int = DEFAULT_SEED) -> tuple[list, list]:
    """Sentences as word tuples; whole readers are held out."""
    root = DATA_DIR / "LibriSpeech" / "dev-clean"
    readers = sorted(p.name for p in root.iterdir() if p.is_dir())
    held = set(np.random.default_rng(seed).permutation(readers)[:int(len(readers) * HELD_OUT_SHARE)])
    parts = ([], [])
    for path in sorted(root.glob("*/*/*.trans.txt")):
        for line in path.read_text().splitlines():
            parts[path.parts[-3] in held].append(tuple(line.lower().split()[1:]))
    return parts


def common_words(sentences: list) -> set:
    counts = Counter(w for s in sentences for w in s)
    return {w for w, c in counts.items() if c >= MIN_WORD_COUNT}
