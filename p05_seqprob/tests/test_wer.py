"""Our word error rate against jiwer, and the cases people get wrong."""
import jiwer
import numpy as np
import pytest

from p05_seqprob.seq.wer import align, cer, pretty, score, wer

WORDS = "one two three four five six".split()


def test_matches_jiwer_on_200_random_pairs():
    rng = np.random.default_rng(5)
    for _ in range(200):
        ref = " ".join(rng.choice(WORDS, rng.integers(1, 12)))
        hyp = " ".join(rng.choice(WORDS, rng.integers(1, 12)))
        ours, theirs = score(ref.split(), hyp.split()), jiwer.process_words(ref, hyp)
        # Two alignments can tie, so S, D and I may differ. Their sum may not.
        assert ours.errors == theirs.substitutions + theirs.deletions + theirs.insertions
        assert wer(ref, hyp) == pytest.approx(jiwer.wer(ref, hyp))
        assert cer(ref, hyp) == pytest.approx(jiwer.cer(ref, hyp))


def test_can_pass_100_percent():
    assert wer("yes", "oh yes it is") == 3.0


def test_empty_sides():
    assert wer("a b", "") == 1.0 and wer("", "") == 0.0 and wer("", "a") == float("inf")


def test_printout_names_each_mistake():
    ref, hyp = "the cat sat on".split(), "the bat sat on it".split()
    assert [k for k, _, _ in align(ref, hyp)] == ["=", "S", "=", "=", "I"]
    assert pretty(ref, hyp).splitlines()[2].split() == ["S", "I"]
    assert pretty("ab", "a").splitlines()[1].split() == ["HYP", "a", "*"]
