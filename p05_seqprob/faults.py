"""Planted mistakes, each with the symptom that gives it away.

What it is: one function per fault. Each runs the right version and the broken
one and returns the two numbers to compare.

Why it exists in a voice agent: none of these crash. A wrong record sounds
exactly as confident as a right one.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from p05_seqprob import DEFAULT_SEED
from p05_seqprob.capstone import bench, calls
from p05_seqprob.capstone.decode import greedy
from p05_seqprob.capstone.digit_model import model_for
from p05_seqprob.capstone.phone_digits import listen
from p05_seqprob.seq import corpora, hmm
from p05_seqprob.seq.ngram import NGramLM
from p05_seqprob.seq.wer import score

PROBE_CALLS = 24
LOST_SHARE = 0.2


@dataclass
class Symptom:
    fault: str
    measured: str
    right: float
    broken: float
    lesson: str


@lru_cache(maxsize=None)       # most faults compare against the same healthy calls
def _probe(**changes) -> list[tuple[str, np.ndarray]]:
    """The same 24 dev calls at 20 dB, with something changed. Returns (truth, digit scores)."""
    settings, ear, splitter, temperature = bench.frozen_settings()
    out, names = [], calls.speakers()
    for i, number in enumerate(bench.case_split()["dev"][:PROBE_CALLS]):
        who, rng = names[i % 6], np.random.default_rng(i)
        messages = list(calls.twilio_messages(calls.make_call(number, who, 20.0, DEFAULT_SEED + i, "dev")))
        if changes.get("lost"):
            messages = [m for m in messages if m["event"] != "media" or rng.random() >= changes["lost"]]
        heard = listen(messages, model_for(None if changes.get("leak") else who), changes.get("ear", ear), temperature,
                       changes.get("wrong_codec", False), splitter)
        out.append((number, heard.logprobs))
    return out


def _der(heard: list, read=greedy) -> float:
    return sum(score(t, read(lp)).errors for t, lp in heard) / sum(len(t) for t, _ in heard)


def unsmoothed() -> Symptom:
    fit, held = corpora.names()
    good, bad = (NGramLM(3, s).fit(fit).perplexity(held) for s in ("addk", "none"))
    return Symptom("unsmoothed", "trigram perplexity on new names", good, bad, "one unseen triple makes a whole text impossible")


def no_log() -> Symptom:
    rng = np.random.default_rng(DEFAULT_SEED)
    model, emissions = hmm.random_hmm(rng, 2, 4)
    symbols = rng.integers(0, 4, 2000)
    good, _ = model.forward(hmm.discrete_log_obs(emissions, symbols))
    return Symptom("no-log", "2000 steps: ln P, and plain P", good, hmm.forward_no_log(model, emissions[:, symbols].T),
                   "2000 small numbers multiplied together round to zero")


def lm_too_strong() -> Symptom:
    settings, *_ = bench.frozen_settings()
    heard, decoder = _probe(), bench.decoder_for("cases")
    good, bad = (_der(heard, lambda lp: decoder.read(lp, s).number) for s in (settings, settings.with_(lm_weight=30.0)))
    return Symptom("lm-too-strong", "digit errors after search", good, bad, "the model stops listening and invents a likely number")


def wrong_codec() -> Symptom:
    return Symptom("wrong-codec", "digit errors, audio only", _der(_probe()), _der(_probe(wrong_codec=True)),
                   "mu-law bytes read as linear samples are loud noise")


def lost_frames() -> Symptom:
    return Symptom("lost-frames", "digit errors, audio only", _der(_probe()), _der(_probe(lost=LOST_SHARE)),
                   "one message in five lost: the sound is cut up and pauses shrink")


def short_hangover() -> Symptom:
    ear = bench.frozen_settings()[1]
    pieces = lambda heard: float(np.mean([len(lp) for _, lp in heard]))
    return Symptom("short-hangover", "pieces found per nine digits", pieces(_probe()), pieces(_probe(ear=replace(ear, hangover_ms=10))),
                   "the silence inside 'six' or 'eight' ends the digit too early")


def no_reject() -> Symptom:
    settings, *_ = bench.frozen_settings()
    rows = [{"set": "cases", "number": t, "logprobs": lp.tolist()} for t, lp in _probe()]
    good, bad = (bench.outcomes(rows, s)["wrong record"] for s in (settings, settings.with_(margin=0.0)))
    return Symptom("no-reject", "wrong record read out", good, bad, "it always answers, so close calls become somebody else's case")


def speaker_leak() -> Symptom:
    return Symptom("speaker-leak", "digit errors, audio only", _der(_probe()), _der(_probe(leak=True)),
                   "the caller was in the training set, so the score is flattering and false")


FAULTS = {"unsmoothed": unsmoothed, "no-log": no_log, "lm-too-strong": lm_too_strong, "wrong-codec": wrong_codec,
          "lost-frames": lost_frames, "short-hangover": short_hangover, "no-reject": no_reject, "speaker-leak": speaker_leak}
