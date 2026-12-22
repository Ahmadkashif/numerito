"""A voice detector with two hidden states: silence and speech.

What it is: P3's frame features (level above the noise floor, zero crossings),
one Gaussian per state, and a transition table counted from labelled audio.
Viterbi labels a whole recording. The forward pass alone gives a live version.

Why it exists in a voice agent: P3 cleans up a flickering decision afterwards
with timers. Here the cost of switching state is part of the decision.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from p01_phoneline.io import read_wav
from p03_endpointer import LABEL_HOP_MS
from p03_endpointer.vad import eval as p3_eval
from p03_endpointer.vad.bench import load_manifest
from p03_endpointer.vad.energy_vad import EnergyVAD
from p03_endpointer.vad.state_machine import Event, events_offline, labels_from_events
from p05_seqprob.seq.hmm import HMM, gaussian_log_obs

SILENCE, SPEECH = 0, 1
MIN_VARIANCE = 1e-6
# The next three were chosen on P3's dev clips only.
SMOOTH_FRAMES = 3        # features are averaged over this many frames (30 ms), past only
MIN_MARGIN_DB = 0.5      # below this the log of the margin says nothing useful
EVIDENCE_SCALE = 0.3     # neighbouring frames repeat each other, so each counts as 0.3 of a fresh one


def frame_features(x: np.ndarray, vad: EnergyVAD | None = None) -> np.ndarray:
    """(frames, 2): log of the dB above the noise floor, and zero-crossing rate, each a 30 ms running mean."""
    a = (vad or EnergyVAD()).analyse(x)
    raw = np.c_[np.log(np.maximum(a["energy_db"] - a["floor_db"], MIN_MARGIN_DB)), a["zcr"]]
    padded = np.r_[np.repeat(raw[:1], SMOOTH_FRAMES - 1, axis=0), raw]
    sums = np.cumsum(np.r_[np.zeros((1, 2)), padded], axis=0)
    return (sums[SMOOTH_FRAMES:] - sums[:-SMOOTH_FRAMES]) / SMOOTH_FRAMES


@dataclass(frozen=True)
class HmmVad:
    model: HMM
    means: np.ndarray
    variances: np.ndarray
    scale: float = EVIDENCE_SCALE

    # [S14] fitting with labels is counting again
    @staticmethod
    def fit(features: list[np.ndarray], labels: list[np.ndarray]) -> "HmmVad":
        x, y = np.concatenate(features), np.concatenate(labels).astype(int)
        moves = np.zeros((2, 2))
        for lab in labels:
            np.add.at(moves, (lab[:-1].astype(int), lab[1:].astype(int)), 1)
        starts = np.bincount([int(lab[0]) for lab in labels], minlength=2) + 1.0
        return HmmVad(HMM(starts / starts.sum(), moves / moves.sum(axis=1, keepdims=True)),
                      np.array([x[y == s].mean(axis=0) for s in (SILENCE, SPEECH)]),
                      np.array([x[y == s].var(axis=0) + MIN_VARIANCE for s in (SILENCE, SPEECH)]))

    def with_stay(self, stay: float) -> "HmmVad":
        """Force the chance of staying in the same state. 0.5 means no memory at all."""
        return replace(self, model=HMM(self.model.start, np.array([[stay, 1 - stay], [1 - stay, stay]])))

    def log_obs(self, features: np.ndarray) -> np.ndarray:
        return self.scale * gaussian_log_obs(features, self.means, self.variances)

    def label_features(self, features: np.ndarray) -> np.ndarray:
        return self.model.viterbi(self.log_obs(features))[1] == SPEECH

    def label(self, x: np.ndarray) -> np.ndarray:
        return self.label_features(frame_features(x))

    # [S14] live: only the past is known, so use the forward pass
    def live_speech_probability(self, x: np.ndarray) -> np.ndarray:
        _, alpha = self.model.forward(self.log_obs(frame_features(x)))
        return 1 / (1 + np.exp(np.clip(alpha[:, SILENCE] - alpha[:, SPEECH], -500, 500)))


def to_events(labels: np.ndarray, hangover: int = 1) -> list[Event]:
    return events_offline(labels, np.ones(len(labels), dtype=bool), hangover, 1)


def load_split(split: str, snr_db: float | None = None) -> list[dict]:
    """P3's noise benchmark with audio and truth attached."""
    rows = load_manifest("noise", split, snr_db)
    return [r | {"x": read_wav(r["wav"])[0], "truth": p3_eval.truth_labels(r)} for r in rows]


def fit_on_dev() -> HmmVad:
    rows = load_split("dev")
    pairs = [(frame_features(r["x"])[:len(r["truth"])], r["truth"]) for r in rows]
    return HmmVad.fit([p[0] for p in pairs], [p[1][:len(p[0])] for p in pairs])


# [S14] both detectors on the same clips
def compare(detector: HmmVad, split: str = "test", snrs_db=(20.0, 10.0, 5.0, 0.0)) -> list[dict]:
    p3, out = EnergyVAD(), []
    for snr_db in snrs_db:
        rows = load_split(split, snr_db)
        for name in ("p3", "hmm"):
            tally, guesses = p3_eval.SegmentTally([], []), []
            for r in rows:
                events = p3.events(r["x"]) if name == "p3" else to_events(detector.label(r["x"]))
                guesses.append(labels_from_events(events, len(r["truth"])))
                p3_eval.tally_segments(tally, r, events)
            frames = p3_eval.frame_metrics(np.concatenate([r["truth"] for r in rows]), np.concatenate(guesses))
            out.append({"snr_db": snr_db, "detector": name, "f1": frames["f1"], "spurious": tally.false_triggers,
                        "missed": tally.missed, "words": tally.words, "minutes": tally.minutes})
    return out


def mean_stay_ms(detector: HmmVad) -> np.ndarray:
    """Average length of one visit to each state: hop / (1 - stay)."""
    return LABEL_HOP_MS / (1 - np.diag(detector.model.trans))
