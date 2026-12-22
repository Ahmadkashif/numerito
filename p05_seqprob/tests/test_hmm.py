"""The HMM against brute force and against hmmlearn."""
import numpy as np
import pytest
from hmmlearn.hmm import CategoricalHMM, GaussianHMM

from p05_seqprob.seq.hmm import (HMM, discrete_log_obs, every_path, forward_no_log, gaussian_log_obs, logsumexp,
                                 random_hmm)

CASES = [(states, steps, seed) for states in (2, 3) for steps in (1, 2, 5, 8) for seed in range(3)]


@pytest.mark.parametrize("states,steps,seed", CASES)
def test_forward_and_viterbi_match_every_path(states, steps, seed):
    rng = np.random.default_rng(seed)
    model, emissions = random_hmm(rng, states, 4)
    log_obs = discrete_log_obs(emissions, rng.integers(0, 4, steps))
    paths, scores = every_path(model, log_obs)
    total, _ = model.forward(log_obs)
    assert np.exp(total) == pytest.approx(np.exp(scores).sum(), rel=1e-10)
    best, path = model.viterbi(log_obs)
    assert best == pytest.approx(scores.max(), rel=1e-10)
    assert path.tolist() == paths[scores.argmax()].tolist()


def test_posteriors_match_every_path():
    rng = np.random.default_rng(9)
    model, emissions = random_hmm(rng, 3, 4)
    log_obs = discrete_log_obs(emissions, rng.integers(0, 4, 6))
    paths, scores = every_path(model, log_obs)
    share = np.exp(scores - logsumexp(scores))
    slow = np.array([[share[paths[:, t] == s].sum() for s in range(3)] for t in range(6)])
    assert np.allclose(model.posteriors(log_obs), slow, atol=1e-12)


def test_gaussian_matches_hmmlearn():
    rng = np.random.default_rng(2)
    model, _ = random_hmm(rng, 3, 2)
    means, variances, x = rng.normal(size=(3, 2)), rng.uniform(0.3, 2, (3, 2)), rng.normal(size=(400, 2))
    theirs = GaussianHMM(3, covariance_type="diag")
    theirs.startprob_, theirs.transmat_, theirs.means_, theirs.covars_ = model.start, model.trans, means, variances
    log_obs = gaussian_log_obs(x, means, variances)
    assert model.forward(log_obs)[0] == pytest.approx(theirs.score(x), abs=1e-6)
    best, path = model.viterbi(log_obs)
    their_best, their_path = theirs.decode(x)
    assert best == pytest.approx(their_best, abs=1e-6) and path.tolist() == their_path.tolist()
    assert np.allclose(model.posteriors(log_obs), theirs.predict_proba(x), atol=1e-8)


def test_discrete_matches_hmmlearn():
    rng = np.random.default_rng(3)
    model, emissions = random_hmm(rng, 2, 5)
    symbols = rng.integers(0, 5, 300)
    theirs = CategoricalHMM(2, n_features=5)
    theirs.startprob_, theirs.transmat_, theirs.emissionprob_ = model.start, model.trans, emissions
    assert model.forward(discrete_log_obs(emissions, symbols))[0] == pytest.approx(theirs.score(symbols[:, None]), abs=1e-6)


def test_without_logs_long_sequences_vanish():
    rng = np.random.default_rng(4)
    model, emissions = random_hmm(rng, 2, 5)
    symbols = rng.integers(0, 5, 2000)
    assert forward_no_log(model, emissions[:, symbols].T) == 0.0
    assert np.isfinite(model.forward(discrete_log_obs(emissions, symbols))[0])


def test_impossible_moves_stay_impossible():
    model = HMM(np.array([1.0, 0.0]), np.array([[1.0, 0.0], [0.5, 0.5]]))
    _, path = model.viterbi(np.zeros((6, 2)))
    assert path.tolist() == [0] * 6
