"""The phone agent's ear: Twilio messages in, a case record or a question out.

What it is: decode 20 ms of mu-law, find speech, name each digit, and when the
caller stops, search for the number. Every stage has its own stopwatch.

Why it exists in a voice agent: this is the whole path from the wire to an
answer, and the caller waits for all of it.
"""
from __future__ import annotations

import base64
import time
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from p01_phoneline.g711 import g711_ulaw_decode
from p01_phoneline.io import int16_to_float
from p03_endpointer.vad.energy_vad import EnergyVAD, VadConfig
from p03_endpointer.vad.state_machine import Event
from p04_gradlab.learn.train import Fitted
from p05_seqprob import PHONE_RATE_HZ
from p05_seqprob.capstone import tracker
from p05_seqprob.capstone.decode import Decoder, Reading, Settings
from p05_seqprob.capstone.digit_model import digit_logprobs

EAR = VadConfig(onset_db=4.0, offset_db=2.0, hangover_ms=100, min_speech_ms=80)      # `tune` replaces these
END_OF_NUMBER_MS = 800       # this much quiet after a digit means the caller has finished
EDGE_MS = 20                 # keep a little sound on each side of a digit
SPLIT_MARGIN_S = 0.12        # never cut closer than this to either end
LEVEL_WINDOW_S = 0.05        # loudness is averaged over this before looking for the quietest point
ANSWER, REPEAT, NOT_FOUND = "answer", "ask again", "not on file"


@dataclass(frozen=True)
class Splitter:
    """Two digits run together when noise fills the pause. Too long for one digit means: cut at the dip."""
    longest_s: float = 0.7
    dip_db: float = 6.0            # the quietest point must be this far below the loudest


# [S16] one long piece may be two digits
def split_long(x: np.ndarray, start_s: float, end_s: float, rule: Splitter) -> list[tuple[float, float]]:
    """x is the whole call so far. Returns one or more (start, end) in seconds."""
    if end_s - start_s <= rule.longest_s:
        return [(start_s, end_s)]
    piece, width = x[int(start_s * PHONE_RATE_HZ):int(end_s * PHONE_RATE_HZ)], int(LEVEL_WINDOW_S * PHONE_RATE_HZ)
    level = 10 * np.log10(np.convolve(piece ** 2, np.ones(width) / width, "same") + 1e-12)
    margin = int(SPLIT_MARGIN_S * PHONE_RATE_HZ)
    inside = level[margin:len(level) - margin]
    if not len(inside) or level.max() - inside.min() < rule.dip_db:
        return [(start_s, end_s)]
    cut_s = start_s + (margin + int(np.argmin(inside))) / PHONE_RATE_HZ
    return split_long(x, start_s, cut_s, rule) + split_long(x, cut_s, end_s, rule)


@dataclass(frozen=True)
class Piece:
    """One stretch of speech and what it might be."""
    start_s: float
    end_s: float
    heard_s: float                 # call time at which the detector let go of it
    logprobs: np.ndarray


@dataclass
class Heard:
    pieces: list = field(default_factory=list)
    clock: dict = field(default_factory=lambda: defaultdict(list))      # stage -> seconds per use
    audio_s: float = 0.0
    done_s: float | None = None    # call time at which we decided the caller had finished

    @property
    def logprobs(self) -> np.ndarray:
        return np.array([p.logprobs for p in self.pieces]).reshape(-1, 10)


class DigitReader:
    """Feed it messages one at a time."""

    def __init__(self, model: Fitted, ear: VadConfig = EAR, temperature: float = 1.0, wrong_codec: bool = False,
                 splitter: Splitter = Splitter()):
        self.model, self.temperature, self.wrong_codec = model, temperature, wrong_codec
        self.splitter = splitter
        self.vad = EnergyVAD(PHONE_RATE_HZ, config=ear)
        self.heard, self.audio, self.started_s = Heard(), np.zeros(0), None

    # [S16] one message, three stages, three stopwatches
    def feed(self, message: dict) -> Piece | None:
        if message["event"] != "media":
            return self._close(self.vad.flush()) if message["event"] == "stop" else None
        clock, t0 = self.heard.clock, time.perf_counter()
        payload = base64.b64decode(message["media"]["payload"])
        chunk = self._to_audio(payload)
        t1 = time.perf_counter()
        self.audio = np.concatenate([self.audio, chunk])
        self.heard.audio_s = len(self.audio) / PHONE_RATE_HZ
        events = self.vad.process(chunk)
        clock["decode"].append(t1 - t0)
        clock["detect"].append(time.perf_counter() - t1)
        piece = self._close(events)
        self._watch_for_the_end()
        return piece

    def _to_audio(self, payload: bytes) -> np.ndarray:
        if self.wrong_codec:         # fault: read mu-law bytes as if they were 8-bit linear samples
            return (np.frombuffer(payload, dtype=np.uint8).astype(float) - 128) / 128
        return int16_to_float(g711_ulaw_decode(np.frombuffer(payload, dtype=np.uint8)))

    def _close(self, events: list[Event]) -> Piece | None:
        piece = None
        for event in events:
            if event.kind == "speech_start":
                self.started_s = event.time_s
            elif self.started_s is not None:
                for start_s, end_s in split_long(self.audio, self.started_s, event.time_s, self.splitter):
                    piece = self._name_digit(start_s, end_s)
                self.started_s = None
        return piece

    def _name_digit(self, start_s: float, end_s: float) -> Piece:
        t0, edge = time.perf_counter(), EDGE_MS / 1000
        cut = self.audio[int(max(0, start_s - edge) * PHONE_RATE_HZ):int((end_s + edge) * PHONE_RATE_HZ)]
        piece = Piece(start_s, end_s, self.heard.audio_s, digit_logprobs(self.model, cut, self.temperature))
        self.heard.pieces.append(piece)
        self.heard.clock["name"].append(time.perf_counter() - t0)
        return piece

    def _watch_for_the_end(self) -> None:
        quiet = self.heard.pieces and self.started_s is None
        if quiet and self.heard.done_s is None and self.heard.audio_s - self.heard.pieces[-1].end_s >= END_OF_NUMBER_MS / 1000:
            self.heard.done_s = self.heard.audio_s
        elif not quiet:
            self.heard.done_s = None


def listen(messages, model: Fitted, ear: VadConfig = EAR, temperature: float = 1.0, wrong_codec: bool = False,
           splitter: Splitter = Splitter()) -> Heard:
    reader = DigitReader(model, ear, temperature, wrong_codec, splitter)
    for message in messages:
        reader.feed(message)
    return reader.heard


@dataclass(frozen=True)
class Reply:
    action: str
    reading: Reading
    case: tracker.Case | None = None


# [S20] answer, or ask again
def decide(reading: Reading, db, s: Settings) -> Reply:
    """A wrong record is worse than a repeated question, so every doubt ends in a question."""
    if not reading.number or reading.margin < s.margin:
        return Reply(REPEAT, reading)
    case = tracker.look_up(db, reading.number)
    return Reply(ANSWER, reading, case) if case else Reply(NOT_FOUND, reading)


def answer(heard: Heard, decoder: Decoder, db, s: Settings) -> Reply:
    t0 = time.perf_counter()
    reading = decoder.read(heard.logprobs, s)
    t1 = time.perf_counter()
    reply = decide(reading, db, s)
    heard.clock["search"].append(t1 - t0)
    heard.clock["look up"].append(time.perf_counter() - t1)
    return reply
