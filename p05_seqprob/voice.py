"""A synthetic Spanish voice, for the demo and for one clearly labelled score.

What it is: Kokoro-82M (Apache-2.0) as an ONNX file, run by the onnxruntime
that is already installed. The usual text-to-phoneme step needs espeak-ng,
so the few words used here are written as phonemes by hand (Latin American
Spanish: "cero" starts with an s).

Why it exists in a voice agent: the agent has to say the number back. P15
builds a text-to-speech system properly.
"""
from __future__ import annotations

import json
import urllib.request
from functools import lru_cache

import numpy as np

from p01_phoneline.resample import resample_to
from p05_seqprob import DATA_DIR, PHONE_RATE_HZ

REVISION = "1939ad2a8e416c0acfeecc08a694d14ef25f2231"
URL = f"https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/{REVISION}"
ROOT = DATA_DIR / "kokoro_onnx"
VOICES = ("ef_dora", "em_alex", "em_santa")
FILES = ("onnx/model.onnx", "tokenizer.json", *(f"voices/{v}.bin" for v in VOICES))
VOICE_RATE_HZ = 24000
STYLE_SIZE = 256

DIGIT_PHONEMES = ("sˈeɾo", "ˈuno", "dˈos", "tɾˈes", "kwˈatɾo", "sˈiŋko", "sˈeis", "sjˈete", "ˈoʧo", "nwˈeβe")
PHRASES = {     # what the agent says -> how it sounds
    "Un momento, por favor.": "ˈun momˈento, poɾ faβˈoɾ.",
    "No estoy segura. ¿Puede repetir el número?": "nˈo estˈoj seɣˈuɾa. pwˈeðe repetˈiɾ el nˈumeɾo?",
    "Enviado al IRS. Todavía sin carta.": "embjˈaðo al ˈi ˈere ˈese. toðaβˈia sin kˈaɾta.",
}


def fetch() -> None:
    for name in FILES:
        path = ROOT / name
        if not path.exists():
            print(f"downloading {name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(".part")
            urllib.request.urlretrieve(f"{URL}/{name}", part)
            part.rename(path)


@lru_cache(maxsize=1)
def _engine():
    import onnxruntime

    if not (ROOT / FILES[0]).exists():
        raise FileNotFoundError("Kokoro is missing; run: ./vl -m p05_seqprob spanish --fetch")
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    vocab = json.loads((ROOT / "tokenizer.json").read_text())["model"]["vocab"]
    return onnxruntime.InferenceSession(str(ROOT / FILES[0]), options, providers=["CPUExecutionProvider"]), vocab


def say(phonemes: str, voice: str = VOICES[0], speed: float = 1.0) -> np.ndarray:
    """Phonemes to 8 kHz audio."""
    engine, vocab = _engine()
    unknown = [c for c in phonemes if c not in vocab]
    if unknown:
        raise ValueError(f"Kokoro has no symbol for {unknown}")
    ids = [0, *(vocab[c] for c in phonemes), 0]
    styles = np.fromfile(ROOT / f"voices/{voice}.bin", dtype=np.float32).reshape(-1, 1, STYLE_SIZE)
    audio = engine.run(None, {"input_ids": np.array([ids], dtype=np.int64), "style": styles[len(ids) - 2],
                              "speed": np.array([speed], dtype=np.float32)})[0]
    return resample_to(np.asarray(audio, dtype=float).ravel(), VOICE_RATE_HZ, PHONE_RATE_HZ)


def say_digits(number: str, voice: str = VOICES[0], speed: float = 1.0) -> list[np.ndarray]:
    return [say(DIGIT_PHONEMES[int(d)] + ".", voice, speed) for d in number]
