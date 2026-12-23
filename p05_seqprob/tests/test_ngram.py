"""The language model: probabilities add up, smoothing works, sampling obeys temperature."""
import numpy as np
import pytest

from p05_seqprob.seq import corpora
from p05_seqprob.seq.info import cross_entropy, entropy, kl, perplexity_from_bits, perplexity_from_nats, to_bits
from p05_seqprob.seq.ngram import END, NGramLM, fit_tuned, reshape

TINY = [tuple("abab"), tuple("abba"), tuple("aab")]


@pytest.mark.parametrize("smoothing", ["none", "addk", "interp"])
@pytest.mark.parametrize("n", [1, 2, 3])
def test_probabilities_add_to_one(n, smoothing):
    lm = NGramLM(n, smoothing).fit(TINY)
    for context in ("", "a", "ab", "ba"):
        assert lm.next_probs(tuple(context)).sum() == pytest.approx(1.0, abs=1e-12)


def test_bigram_matches_hand_counts():
    lm = NGramLM(2, "none").fit(TINY)      # the last symbol is dropped, so only one letter of context counts
    # a is followed by: b, b, b, </s>, a, b  -> b 4, a 1, end 1
    p = dict(zip(lm.vocab, lm.next_probs("a")))
    assert (p["b"], p["a"], p[END]) == pytest.approx((4 / 6, 1 / 6, 1 / 6))


def test_unsmoothed_bigram_is_infinitely_surprised():
    assert NGramLM(2, "none").fit(TINY).perplexity([tuple("bbb")]) == np.inf
    assert np.isfinite(NGramLM(2, "addk").fit(TINY).perplexity([tuple("bbb")]))


def test_longer_context_helps_on_held_out_names():
    fit, held = corpora.names()
    assert not set(fit) & set(held)
    uni, bi, tri = (fit_tuned(n, fit).perplexity(held) for n in (1, 2, 3))
    assert tri <= bi < uni


def test_longer_context_helps_on_held_out_readers():
    fit, held = corpora.librispeech()
    words = corpora.common_words(fit)
    uni, bi, tri = (fit_tuned(n, fit, words).perplexity(held) for n in (1, 2, 3))
    assert tri <= bi < uni


def test_bits_and_nats_give_the_same_perplexity():
    rng = np.random.default_rng(0)
    for _ in range(50):
        p, q = rng.dirichlet(np.ones(10)), rng.dirichlet(np.ones(10))
        for nats in (float(entropy(p)), float(cross_entropy(p, q))):
            assert perplexity_from_bits(to_bits(nats)) == pytest.approx(perplexity_from_nats(nats), rel=1e-9)
        assert float(cross_entropy(p, q) - entropy(p)) == pytest.approx(float(kl(p, q)), abs=1e-9)


def test_temperature_towards_zero_is_argmax():
    lm, rng = NGramLM(3, "addk").fit(corpora.names()[0]), np.random.default_rng(1)
    greedy = lm.sample(rng, temperature=0)
    assert greedy == lm.sample(rng, temperature=1e-4) == lm.sample(rng, top_k=1)
    p = np.array([0.5, 0.3, 0.2])
    assert reshape(p, 1e-3).argmax() == 0 and reshape(p, 1e-3)[0] == pytest.approx(1.0)
    assert np.count_nonzero(reshape(p, 1.0, top_k=2)) == 2
    assert np.allclose(reshape(p, 1.0), p)
