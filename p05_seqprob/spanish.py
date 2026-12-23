"""Real Spanish digits: fetch, split by speaker, train, and score once.

What it is: the ten digit words from the Spanish part of the Multilingual
Spoken Words Corpus (CC BY 4.0), cut by a machine out of Common Voice
sentences. People are split 80/20, so nobody is on both sides.

Why it exists in a voice agent: the firm's callers speak Spanish. English
digits say nothing about how well "seis" and "siete" are told apart.
"""
from __future__ import annotations

import csv
import io
import tarfile
import urllib.request
from collections import Counter

import numpy as np
import soundfile

from p01_phoneline.resample import resample_to
from p03_endpointer.sources import trim_silence
from p04_gradlab.learn.train import fit
from p05_seqprob import DATA_DIR, DEFAULT_SEED, PHONE_RATE_HZ
from p05_seqprob.capstone import digit_model
from p05_seqprob.capstone.digit_model import CONFIG, TRAIN_SNRS_DB, _cached, features, flat, roughen

WORDS = "cero uno dos tres cuatro cinco seis siete ocho nueve".split()
ROOT = DATA_DIR / "mswc_es"
CLIPS, ARCHIVES, INDEX = ROOT / "digits", ROOT / "archives", ROOT / "digits.csv"
REVISION = "0bc9df68e92fd6bb54176bf7eb29e2b9e97cb218"
AUDIO_URL = f"https://huggingface.co/datasets/MLCommons/ml_spoken_words/resolve/{REVISION}/data/opus/es"
INDEX_URL = "https://mswc.mlcommons-storage.org/splits/es.tar.gz"
PARTS = [(split, i) for split in ("dev", "test") for i in range(3)]
TOTAL_GB = 1.76
TEST_SHARE = 0.2


def _download(url: str, path) -> None:
    if path.exists():
        return
    print(f"downloading {path.name}")
    part = path.with_suffix(".part")
    urllib.request.urlretrieve(url, part)
    part.rename(path)


def fetch(dry_run: bool = False) -> None:
    """Keep only the ten digit words, then delete the archives."""
    print(f"MSWC Spanish, dev and test archives: about {TOTAL_GB} GB to transfer, tens of MB kept in data/mswc_es/digits")
    if dry_run or INDEX.exists():
        print("dry run: nothing fetched" if dry_run else "already here")
        return
    for folder in (ARCHIVES, CLIPS):
        folder.mkdir(parents=True, exist_ok=True)
    _download(INDEX_URL, ARCHIVES / "splits.tar.gz")
    for split, i in PARTS:
        _download(f"{AUDIO_URL}/{split}/audio/{i}.tar.gz", ARCHIVES / f"{split}_{i}.tar.gz")
        _keep_digits(ARCHIVES / f"{split}_{i}.tar.gz")
    _write_index()
    for path in ARCHIVES.iterdir():
        path.unlink()
    ARCHIVES.rmdir()


def _keep_digits(archive) -> None:
    with tarfile.open(archive) as tar:
        for member in tar:
            name = member.name.split("/")[-1]
            if member.isfile() and name.split("_common_voice")[0] in WORDS:
                (CLIPS / name).write_bytes(tar.extractfile(member).read())


def _write_index() -> None:
    """file, digit, person. The person is only a running number: the corpus's speaker codes are not kept."""
    people, lines = {}, []
    with tarfile.open(ARCHIVES / "splits.tar.gz") as tar:
        for split in ("dev", "test"):
            for row in csv.DictReader(io.TextIOWrapper(tar.extractfile(f"es_{split}.csv"), "utf-8")):
                name = row["LINK"].replace("/", "_") if "/" in row["LINK"] else row["LINK"]
                if row["WORD"] in WORDS and (CLIPS / name).exists():
                    person = people.setdefault(row["SPEAKER"], len(people))
                    lines.append(f"{name},{WORDS.index(row['WORD'])},{person}")
    INDEX.write_text("file,digit,person\n" + "\n".join(sorted(set(lines))) + "\n")


def index() -> tuple[list, np.ndarray, np.ndarray]:
    if not INDEX.exists():
        raise FileNotFoundError(f"{INDEX.name} is missing; run: ./vl -m p05_seqprob spanish --fetch")
    rows = list(csv.DictReader(INDEX.open()))
    return [CLIPS / r["file"] for r in rows], np.array([int(r["digit"]) for r in rows]), np.array([int(r["person"]) for r in rows])


def load_clip(path) -> np.ndarray:
    x, rate_hz = soundfile.read(path)
    return trim_silence(resample_to(np.asarray(x, dtype=float), rate_hz, PHONE_RATE_HZ))


def spanish_table() -> np.ndarray:
    rng = np.random.default_rng(DEFAULT_SEED)
    return np.array([[features(roughen(load_clip(p), snr, rng)) for snr in TRAIN_SNRS_DB] for p in index()[0]])


def test_people(person: np.ndarray, seed: int = DEFAULT_SEED) -> np.ndarray:
    everyone = np.unique(person)
    return np.random.default_rng(seed).permutation(everyone)[:int(len(everyone) * TEST_SHARE)]


# [S21] Spanish: real recordings, new people
def score_model() -> dict:
    x, (_, y, person) = _cached("spanish_phone", spanish_table), index()
    held = np.isin(person, test_people(person))
    model = _cached("model_spanish", lambda: fit(*flat(x[~held], y[~held]), CONFIG, len(WORDS)))
    right = {str(snr): (model.scores(x[held][:, k]).argmax(1) == y[held]) for k, snr in enumerate(TRAIN_SNRS_DB)}
    guess = model.scores(x[held][:, 1]).argmax(1)
    confusion = np.zeros((10, 10), dtype=int)
    np.add.at(confusion, (y[held], guess), 1)
    english = digit_model.model_for(None).scores(x[held][:, 1]).argmax(1)
    counts = Counter(y.tolist())
    return {"clips": len(y), "people": len(np.unique(person)), "train": int((~held).sum()), "test": int(held.sum()),
            "test_people": len(np.unique(person[held])), "per_digit": [counts[d] for d in range(10)],
            "accuracy": {k: float(v.mean()) for k, v in right.items()},
            "balanced_20db": float(np.mean(np.diag(confusion) / confusion.sum(axis=1))),
            "always_most_common": float(np.bincount(y[held]).max() / held.sum()),
            "confusion_20db": confusion.tolist(), "english_model_20db": float((english == y[held]).mean())}


def score_synthetic() -> dict:
    """Kokoro's three Spanish voices, ten digits each. Never used for training or the headline."""
    from p05_seqprob import voice
    model, rng, out = _cached("model_spanish", lambda: None), np.random.default_rng(DEFAULT_SEED), {}
    for name in voice.VOICES:
        heard = [features(roughen(trim_silence(x), 20.0, rng)) for x in voice.say_digits("0123456789", name)]
        out[name] = int((model.scores(np.array(heard)).argmax(1) == np.arange(10)).sum())
    return out
