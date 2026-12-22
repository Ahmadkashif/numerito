"""The data and audio behind the deck's widgets.

What it is: small tables from the same code and saved runs as the report,
written as one JavaScript file, plus short clips.
Why it exists in a voice agent: a slider that runs the real numbers teaches
more than a drawing of them.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from p01_phoneline.io import write_wav
from p03_endpointer.vad.energy_vad import EnergyVAD
from p05_seqprob import DEFAULT_SEED, PHONE_RATE_HZ, store
from p05_seqprob.capstone import bench, calls
from p05_seqprob.capstone.decode import greedy
from p05_seqprob.capstone.digit_model import over_the_phone
from p05_seqprob.capstone.phone_digits import ANSWER, REPEAT
from p05_seqprob.demo import find_call
from p05_seqprob.seq import corpora, hmm_vad
from p05_seqprob.seq.ngram import NGramLM

LETTERS = "abcdefghijklmnopqrstuvwxyz"
VAD_SNR_DB = 10.0
VAD_SECONDS = 9
WIDGET_CALLS = 14
SPANISH_WORDS = (("seis", 6), ("siete", 7), ("dos", 2), ("nueve", 9))


def letter_counts() -> dict:
    """counts[context][next] on fit and held-out names. Index 26 is the start (as context) or the end (as next)."""
    out = {}
    for name, part in zip(("fit", "held"), corpora.names()):
        lm, rows = NGramLM(2, "none").fit(part, LETTERS), []
        for context in (*LETTERS, "<s>"):
            row = lm.counts[1].get((context,), {})
            rows.append([row.get(x, 0) for x in (*LETTERS, "</s>")])
        out[name] = rows
    tri = NGramLM(3, "none").fit(corpora.names()[0], LETTERS)
    index = {x: i for i, x in enumerate((*LETTERS, "</s>"))} | {"<s>": 26}
    out["tri"] = {f"{index[a]},{index[b]}": [row.get(x, 0) for x in (*LETTERS, "</s>")] for (a, b), row in tri.counts[2].items()}
    return out


def detector_clip() -> dict:
    """One noisy test clip: how much each frame looks like speech, the truth, and P3's answer."""
    detector, row = hmm_vad.fit_on_dev(), hmm_vad.load_split("test", VAD_SNR_DB)[1]
    n = min(VAD_SECONDS * 100, len(row["truth"]))
    logs = detector.log_obs(hmm_vad.frame_features(row["x"]))[:n]
    bits = lambda labels: "".join("1" if v else "0" for v in labels[:n])
    return {"evidence": np.round(logs[:, 1] - logs[:, 0], 2).tolist(), "truth": bits(row["truth"]),
            "p3": bits(EnergyVAD().label(row["x"])), "hmm": bits(detector.label(row["x"])),
            "stay": np.diag(detector.model.trans).round(4).tolist(), "start": detector.model.start.round(3).tolist()}


def search_tables() -> dict:
    """The case-number language model as a table: place and last two digits -> ln P of the next digit."""
    decoder, table = bench.decoder_for("cases"), {}
    for place in range(12):
        for last in ([""] if place == 0 else [str(d) for d in range(10)] if place == 1 else [f"{d:02d}" for d in range(100)]):
            digits, end = decoder.next_logprobs("0" * (place - len(last)) + last)
            table[f"{place}|{last}"] = [round(max(float(v), -30.0), 2) for v in (*digits, end)]
    return table


def widget_calls() -> list[dict]:
    """The first test calls at each noise level where every digit was found, so the picture lines up."""
    out = []
    for snr in bench.SNRS_DB:
        rows = [r for r in store.load("calls")["rows"] if r["set"] == "cases" and r["snr_db"] == snr and len(r["pieces"]) == 9]
        out += [{"truth": r["number"], "speaker": r["speaker"], "snr": int(snr), "logprobs": np.round(r["logprobs"], 2).tolist()}
                for r in rows[:WIDGET_CALLS]]
    return out


def frame() -> dict:
    call = calls.make_call(bench.case_split()["test"][0], "theo", 20.0, DEFAULT_SEED)
    start = int((call.spans[0][0] + 0.12) / 0.02)
    message = [m for m in calls.twilio_messages(call) if m["event"] == "media"][start]
    return {"message": message, "digit": call.number[0]}


def clips(folder: Path) -> dict:
    from p05_seqprob import spanish, voice
    folder.mkdir(parents=True, exist_ok=True)
    good = find_call("theo", 20.0, lambda r: r[2].action == ANSWER and greedy(r[1].logprobs) != r[0].number
                     and r[2].reading.number == r[0].number)
    bad = find_call("theo", 5.0, lambda r: r[2].action == REPEAT and len(r[1].pieces) == 9)
    out = {}
    for name, (call, heard, reply) in (("good", good), ("bad", bad)):
        write_wav(folder / f"call_{name}.wav", over_the_phone(call.audio), PHONE_RATE_HZ)
        out[name] = {"truth": call.number, "greedy": greedy(heard.logprobs), "number": reply.reading.number, "action": reply.action,
                     "speaker": call.speaker, "snr": call.snr_db, "margin": reply.reading.margin,
                     "says": reply.case.sentence() if reply.case else "", "ranked": reply.reading.ranked[:3]}
    files, digits, person = spanish.index()
    held = np.isin(person, spanish.test_people(person))
    for word, digit in SPANISH_WORDS:
        path = files[int(np.flatnonzero(held & (digits == digit))[0])]
        write_wav(folder / f"es_{word}.wav", spanish.load_clip(path), PHONE_RATE_HZ)
    write_wav(folder / "es_synthetic.wav", np.concatenate(voice.say_digits("0123456789")), PHONE_RATE_HZ)
    write_wav(folder / "es_repeat.wav", voice.say(voice.PHRASES["No estoy segura. ¿Puede repetir el número?"]), PHONE_RATE_HZ)
    return out


def write(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    result = store.load("bench")
    data = {"letters": letter_counts(), "detector": detector_clip(), "lm": search_tables(), "calls": widget_calls(),
            "frame": frame(), "table": result["table"], "margin": result["margin_sweep"], "outcomes": result["outcomes"],
            "settings": {k: store.load("settings")[k] for k in ("decoder", "temperature")},
            "spanish": store.load("spanish"), "audio": clips(folder / "audio")}
    (folder / "data.js").write_text("window.P05=" + json.dumps(data, separators=(",", ":")) + ";\n")
    print(f"wrote {(folder / 'data.js').stat().st_size // 1024} KB and {len(list((folder / 'audio').iterdir()))} clips")
