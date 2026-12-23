"""P4's network, trained on digits as a phone line delivers them.

What it is: every training clip is cut, given noise and stray edges, passed
through mu-law, and turned into 131 numbers: P2's 78, its MFCCs again in four
time slices, and the length. One model per caller, trained on everybody else.

Why it exists in a voice agent: a model that has heard the caller before looks
far better than it will be on the next stranger.
"""
from __future__ import annotations

import pickle
from functools import lru_cache

import numpy as np

from p01_phoneline.g711 import g711_ulaw_decode, g711_ulaw_encode
from p01_phoneline.io import float_to_int16, int16_to_float
from p02_features.datasets import fsdd_clips
from p02_features.embed import FSDD_CONFIG, clip_logmel, pool
from p02_features.mfcc import mfcc_from_logmel
from p03_endpointer.mixing import mean_power, noise_gain, scale_to_rms_dbfs
from p04_gradlab.learn.softmax import log_softmax
from p04_gradlab.learn.train import Fitted, TrainConfig, fit
from p05_seqprob import CACHE_DIR, DATA_DIR, DEFAULT_SEED, PHONE_RATE_HZ
from p05_seqprob.capstone.calls import SPEECH_DBFS, noise_piece, phone_clip

DIGITS = "zero one two three four five six seven eight nine".split()
TRAIN_SNRS_DB = (None, 20.0, 10.0, 5.0)      # each training clip appears once per condition
EDGE_MS = 20                                 # up to this much line noise is left on each side
MIN_CLIP_S = 0.1
TIME_SLICES = 4                              # P2's averages forget the order of sounds; the slices keep it
CONFIG = TrainConfig(hidden=(128,), lr=0.05, epochs=15, batch=64, l2=1e-2)
EXTRA_PER_DIGIT = 500
SC_DIR = DATA_DIR / "speech_commands_v0.02"


def over_the_phone(x: np.ndarray) -> np.ndarray:
    return int16_to_float(g711_ulaw_decode(g711_ulaw_encode(float_to_int16(np.clip(x, -0.99, 0.99)))))


# [S4] what the network sees
def features(x: np.ndarray) -> np.ndarray:
    """131 numbers for one piece of 8 kHz audio, after setting it to a standard level."""
    shortest = int(MIN_CLIP_S * PHONE_RATE_HZ)
    x = np.pad(x, (0, max(0, shortest - len(x))))
    x = scale_to_rms_dbfs(x, SPEECH_DBFS) if np.any(x) else x
    mfcc = mfcc_from_logmel(clip_logmel(x, FSDD_CONFIG), FSDD_CONFIG.n_mfcc)
    return np.concatenate([pool(mfcc), time_slices(mfcc), [np.log(mfcc.shape[1])]])


def time_slices(mfcc: np.ndarray) -> np.ndarray:
    """Average MFCC in each quarter of the clip: "six" ends in a hiss, "seven" starts with one."""
    edges = np.linspace(0, mfcc.shape[1], TIME_SLICES + 1)
    return np.concatenate([mfcc[:, int(a):max(int(a) + 1, int(np.ceil(b)))].mean(axis=1) for a, b in zip(edges, edges[1:])])


def roughen(x: np.ndarray, snr_db: float | None, rng: np.random.Generator) -> np.ndarray:
    """What the voice detector would hand over: loose edges, noise, codec."""
    edges = rng.integers(0, EDGE_MS * PHONE_RATE_HZ // 1000 + 1, 2)
    x = np.pad(scale_to_rms_dbfs(x, SPEECH_DBFS), tuple(edges))
    if snr_db is not None:
        noise = noise_piece(rng, len(x), "dev")
        x = x + noise * noise_gain(10 ** (SPEECH_DBFS / 10), max(mean_power(noise), 1e-12), snr_db)
    return over_the_phone(x)


def _cached(name: str, build):
    path = CACHE_DIR / f"{name}.pkl"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(build()))
    return pickle.loads(path.read_bytes())


def table(paths: list, seed: int = DEFAULT_SEED) -> np.ndarray:
    """(clips, conditions, 131)."""
    rng = np.random.default_rng(seed)
    return np.array([[features(roughen(phone_clip(p), snr, rng)) for snr in TRAIN_SNRS_DB] for p in paths])


@lru_cache(maxsize=1)
def fsdd_table() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    clips = fsdd_clips()
    x = _cached("fsdd_phone", lambda: table([c.path for c in clips]))
    return x, np.array([c.digit for c in clips]), np.array([c.speaker for c in clips])


@lru_cache(maxsize=1)
def commands_table() -> tuple[np.ndarray, np.ndarray]:
    """500 Speech Commands recordings of each digit: about 1,800 extra voices."""
    rng = np.random.default_rng(DEFAULT_SEED)
    paths, labels = [], []
    for digit, word in enumerate(DIGITS):
        files = sorted((SC_DIR / word).glob("*.wav"))
        paths += [files[i] for i in rng.permutation(len(files))[:EXTRA_PER_DIGIT]]
        labels += [digit] * EXTRA_PER_DIGIT
    return _cached("commands_phone", lambda: table(paths)), np.array(labels)


def flat(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return x.reshape(-1, x.shape[-1]), np.repeat(y, x.shape[1])


# [S4] leave the caller out
def train_without(caller: str | None, extra: bool = False, config: TrainConfig = CONFIG) -> Fitted:
    """caller=None trains on everybody, including whoever calls: the leak."""
    x, y, who = fsdd_table()
    parts = [flat(x[who != caller], y[who != caller])] + ([flat(*commands_table())] if extra else [])
    return fit(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]), config, len(DIGITS))


@lru_cache(maxsize=16)
def model_for(caller: str | None, extra: bool = False) -> Fitted:
    return _cached(f"model_{caller or 'everybody'}{'_extra' if extra else ''}", lambda: train_without(caller, extra))


def digit_logprobs(model: Fitted, x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """ln P(digit | this piece of audio)."""
    return log_softmax(model.scores(features(x)[None]) / temperature)[0]
