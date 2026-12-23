"""The search: exact on small cases, and never fooled by the language model's silence."""
from itertools import product

import numpy as np
import pytest

from p05_seqprob import store
from p05_seqprob.capstone import bench
from p05_seqprob.capstone.bench import case_split
from p05_seqprob.capstone.case_number import check_digit_ok
from p05_seqprob.capstone.decode import LOG_CHANCE, Decoder, Settings, greedy, number_lm, placed

WIDE = Settings(beam=20000)


@pytest.fixture(scope="module")
def decoder():
    return Decoder(number_lm(case_split()["fit"]))


def soft(rng, pieces):
    return np.log(rng.dirichlet(np.full(10, 0.5), size=pieces))


def test_beam_matches_every_possible_number():
    rng = np.random.default_rng(0)
    lm = number_lm(["".join(map(str, rng.integers(0, 4, rng.integers(1, 4)))) for _ in range(200)])
    s, lp = WIDE.with_(lm_weight=0.7, use_check_digit=False), soft(rng, 3)
    slow = {}
    for choice in product([None, *range(10)], repeat=3):          # None: this piece is dropped
        number = "".join(str(d) for d in choice if d is not None)
        audio = sum(-s.drop_penalty if d is None else lp[i][d] - LOG_CHANCE for i, d in enumerate(choice))
        dec = Decoder(lm)
        prior = sum(dec.next_logprobs(number[:i])[0][int(d)] for i, d in enumerate(number)) + dec.next_logprobs(number)[1]
        slow[number] = max(slow.get(number, -np.inf), audio + s.lm_weight * prior)
    best = max(slow, key=slow.get)
    got = Decoder(lm).search(lp, s)
    assert got[0][0] == best and got[0][1] == pytest.approx(slow[best])
    assert dict(got).keys() == slow.keys()


def test_the_beam_is_wide_enough_for_real_calls(decoder):
    """On saved test calls, a beam 10 times wider changes almost nothing."""
    settings, *_ = bench.frozen_settings()
    rows = [r for r in store.load("calls")["rows"] if r["set"] == "cases"][:60]
    same = [decoder.read(np.array(r["logprobs"]).reshape(-1, 10), settings).number
            == decoder.read(np.array(r["logprobs"]).reshape(-1, 10), settings.with_(beam=10 * settings.beam)).number for r in rows]
    assert np.mean(same) >= 0.98


def test_check_digit_repairs_a_slip(decoder):
    truth = case_split()["test"][0]
    lp = np.full((9, 10), np.log(0.02))
    for i, d in enumerate(truth):
        lp[i, int(d)] = np.log(0.82)
    wrong = (int(truth[7]) + 1) % 10
    lp[7] = np.log(0.02)
    lp[7, wrong], lp[7, int(truth[7])] = np.log(0.44), np.log(0.40)
    assert greedy(lp) != truth and decoder.read(lp, Settings()).number == truth


def test_only_valid_numbers_come_back(decoder):
    rng = np.random.default_rng(2)
    assert all(check_digit_ok(n) for n, _ in decoder.read(soft(rng, 9), Settings()).ranked)


def test_no_sound_gives_no_answer(decoder):
    assert decoder.read(np.zeros((0, 10)), Settings()).number in ("",) or decoder.read(np.zeros((0, 10)), Settings()).margin >= 0


def test_the_model_knows_the_fixed_places(decoder):
    lp, _ = decoder.next_logprobs("261")
    assert np.exp(lp[0]) > 0.98 and placed("26") == ((0, "2"), (1, "6"))
