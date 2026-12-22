"""Build a phone call: one caller, one number, a noisy line, all in 20 ms messages.

What it is: recorded digits from one speaker, random pauses, background noise
at an exact SNR, then P1's mu-law codec and Twilio-shaped JSON messages.

Why it exists in a voice agent: the reader must be tested on what the phone
network really delivers, from callers it has never heard.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Iterator

import numpy as np

from p01_phoneline.frames import DEMO_STREAM_SID, pack_media_messages
from p01_phoneline.g711 import g711_ulaw_encode
from p01_phoneline.io import float_to_int16, load_audio
from p01_phoneline.resample import resample_to
from p02_features.datasets import fsdd_clips
from p03_endpointer.mixing import mean_power, noise_gain, scale_to_rms_dbfs
from p03_endpointer.sources import load_noise_half, noise_files, trim_silence
from p05_seqprob import PHONE_RATE_HZ

SPEECH_DBFS = -24.0
LEAD_S, TAIL_S = 0.8, 1.6
PAUSE_MS = (150, 400)
DEV_TAKES = range(0, 25)          # settings are chosen on calls made from these recordings
TEST_TAKES = range(25, 50)        # and scored on calls made from these


@dataclass(frozen=True)
class Call:
    number: str
    speaker: str
    snr_db: float
    audio: np.ndarray                 # float, 8 kHz, before the codec
    spans: tuple                      # (start_s, end_s) of every spoken digit
    note: str = field(default="")

    def mulaw(self) -> bytes:
        return g711_ulaw_encode(float_to_int16(self.audio)).tobytes()


def speakers() -> list[str]:
    return sorted({c.speaker for c in fsdd_clips()})


@lru_cache(maxsize=1)
def _digit_paths() -> dict:
    """(speaker, digit, take) -> path. Names look like 7_jackson_0.wav."""
    return {(c.speaker, c.digit, int(c.path.stem.split("_")[2])): c.path for c in fsdd_clips()}


@lru_cache(maxsize=4000)
def phone_clip(path) -> np.ndarray:
    """One recording at 8 kHz with quiet edges cut off."""
    x, rate_hz = load_audio(path)
    x = np.asarray(x, dtype=float)
    return trim_silence(x if rate_hz == PHONE_RATE_HZ else resample_to(x, rate_hz, PHONE_RATE_HZ))


def digit_clip(speaker: str, digit: int, take: int) -> np.ndarray:
    return phone_clip(_digit_paths()[speaker, digit, take])


@lru_cache(maxsize=16)
def noise_at_8k(index: int, half: str) -> np.ndarray:
    """dev half: for training and tuning. test half: for the scored calls."""
    x, _ = load_noise_half(noise_files()[index], half)
    return resample_to(np.asarray(x, dtype=float), 16000, PHONE_RATE_HZ)


def noise_piece(rng: np.random.Generator, n: int, half: str) -> np.ndarray:
    source = noise_at_8k(int(rng.integers(len(noise_files()))), half)
    at = int(rng.integers(len(source) - n))
    return source[at:at + n]


# [S15] a call: silence, digit, pause, digit, ... plus noise at an exact SNR
def assemble(clips: list[np.ndarray], number: str, speaker: str, snr_db: float | None, rng: np.random.Generator,
             half: str = "test", note: str = "") -> Call:
    silence = lambda seconds: np.zeros(int(seconds * PHONE_RATE_HZ))
    parts, spans, at = [silence(LEAD_S)], [], int(LEAD_S * PHONE_RATE_HZ)
    for i, clip in enumerate(clips):
        gap = silence(rng.uniform(*PAUSE_MS) / 1000 if i < len(clips) - 1 else TAIL_S)
        spans.append((at / PHONE_RATE_HZ, (at + len(clip)) / PHONE_RATE_HZ))
        parts += [clip, gap]
        at += len(clip) + len(gap)
    speech, x = np.concatenate(clips), np.concatenate(parts)
    x = x * np.sqrt(mean_power(scale_to_rms_dbfs(speech, SPEECH_DBFS)) / mean_power(speech))
    if snr_db is not None:
        noise = noise_piece(rng, len(x), half)
        x = x + noise * noise_gain(10 ** (SPEECH_DBFS / 10), mean_power(noise), snr_db)
    return Call(number, speaker, snr_db if snr_db is not None else float("inf"), np.clip(x, -0.99, 0.99), tuple(spans), note)


def make_call(number: str, speaker: str, snr_db: float | None, seed: int, split: str = "test") -> Call:
    rng = np.random.default_rng([seed, int(number), speakers().index(speaker)])     # same pauses at every SNR
    takes = rng.choice(TEST_TAKES if split == "test" else DEV_TAKES, len(number))
    clips = [digit_clip(speaker, int(d), int(t)) for d, t in zip(number, takes)]
    return assemble(clips, number, speaker, snr_db, rng, split)


# [S15] what Twilio sends: start, then 50 media messages a second, then stop
def twilio_messages(call: Call) -> Iterator[dict]:
    yield {"event": "start", "sequenceNumber": "1", "streamSid": DEMO_STREAM_SID,
           "start": {"mediaFormat": {"encoding": "audio/x-mulaw", "sampleRate": PHONE_RATE_HZ, "channels": 1}}}
    media = pack_media_messages(call.mulaw())
    yield from media
    yield {"event": "stop", "sequenceNumber": str(len(media) + 2), "streamSid": DEMO_STREAM_SID}
