"""The scoreboard: hundreds of calls from callers the model has never heard.

What it is: builds the calls, listens to each one once, then scores every way
of decoding them. Settings come from dev calls. Test calls use other
recordings, other noise and other numbers.

Why it exists in a voice agent: digit error rate says how good the ear is.
Whole-number exact match and wrong-record rate say whether to trust it.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product

import numpy as np

from p03_endpointer.vad.energy_vad import EnergyVAD, VadConfig
from p04_gradlab.learn.calibrate import fit_temperature
from p04_gradlab.learn.softmax import log_softmax
from p05_seqprob import DEFAULT_SEED, MAX_WORKERS, PHONE_RATE_HZ, store
from p05_seqprob.capstone import calls, tracker
from p05_seqprob.capstone.case_number import SETS, draw_set, every_number, split_numbers
from p05_seqprob.capstone.decode import Decoder, Settings, greedy, number_lm
from p05_seqprob.capstone.digit_model import model_for, over_the_phone
from p05_seqprob.capstone.phone_digits import ANSWER, EAR, Splitter, decide, listen, split_long
from p05_seqprob.seq.wer import score

SNRS_DB = (20.0, 10.0, 5.0)
DEV_CALLS, TEST_CALLS = 120, 200           # per number set
LM_NUMBERS = 4000                          # numbers the language model reads, never a dev or test one
ON_FILE_SHARE = 0.8                        # one caller in five gives a number the firm doesn't have
FILE_SHARE = 0.5                           # half of all possible numbers are on file, so a wrong guess often hits one
SYSTEMS = ("audio only", "audio + LM", "audio + LM + check digit")
BOOTSTRAPS = 2000


@lru_cache(maxsize=1)
def case_split(seed: int = DEFAULT_SEED) -> dict[str, list[str]]:
    fit, held = split_numbers(np.random.default_rng(seed), DEV_CALLS + TEST_CALLS)
    return {"fit": fit, "dev": held[:DEV_CALLS], "test": held[DEV_CALLS:]}


def call_numbers(kind: str, split: str, seed: int = DEFAULT_SEED) -> list[str]:
    if kind == "cases":
        return case_split(seed)[split]
    rng = np.random.default_rng([seed, SETS.index(kind), ("fit", "dev", "test").index(split)])
    return draw_set(kind, rng, {"fit": LM_NUMBERS, "dev": DEV_CALLS, "test": TEST_CALLS}[split])


@lru_cache(maxsize=4)
def decoder_for(kind: str) -> Decoder:
    return Decoder(number_lm(call_numbers(kind, "fit")))


@lru_cache(maxsize=1)
def firm_tracker():
    """The firm's file: 80% of the numbers callers give, and other cases up to half of all possible numbers."""
    rng, on_file = np.random.default_rng(DEFAULT_SEED), []
    asked = case_split()["dev"] + case_split()["test"]
    for split in ("dev", "test"):
        numbers = case_split()[split]
        on_file += numbers[:int(len(numbers) * ON_FILE_SHARE)]
    others = sorted(set(every_number()) - set(asked))
    extra = rng.permutation(len(others))[:int(len(every_number()) * FILE_SHARE) - len(on_file)]
    return tracker.build(sorted(on_file + [others[i] for i in extra]))


# ---------------------------------------------------------------- listening (slow, done once)
def _hear(job: tuple) -> dict:
    kind, split, i, number, speaker, snr_db, extra, ear, splitter, temperature = job
    call = calls.make_call(number, speaker, snr_db, DEFAULT_SEED + i, split)
    heard = listen(calls.twilio_messages(call), model_for(speaker, extra), ear, temperature,
                   splitter=splitter)
    return {"set": kind, "split": split, "number": number, "speaker": speaker, "snr_db": snr_db,
            "spans": [[round(v, 3) for v in s] for s in call.spans],
            "pieces": [[round(p.start_s, 3), round(p.end_s, 3)] for p in heard.pieces],
            "logprobs": np.round(heard.logprobs, 4).tolist()}


def hear_all(kinds, split: str, snrs_db=SNRS_DB, extra: bool = False, workers: int = 1, ear: VadConfig = EAR,
             splitter: Splitter = Splitter(), temperature: float = 1.0) -> list[dict]:
    names, jobs = calls.speakers(), []
    for kind in kinds:
        for i, number in enumerate(call_numbers(kind, split)):
            jobs += [(kind, split, i, number, names[i % len(names)], snr, extra, ear, splitter, temperature) for snr in snrs_db]
    for name in names:
        model_for(name, extra)             # train or load before the processes split up
    if workers <= 1:
        return [_hear(j) for j in jobs]
    with ProcessPoolExecutor(min(workers, MAX_WORKERS)) as pool:
        return list(pool.map(_hear, jobs, chunksize=12))


# ---------------------------------------------------------------- scoring (fast)
def read_call(row: dict, system: str, s: Settings):
    """(digits, reading or None)."""
    logprobs = np.array(row["logprobs"]).reshape(-1, 10)
    if system == "audio only":
        return greedy(logprobs), None
    check = system.endswith("check digit") and row["set"] == "cases"
    reading = decoder_for(row["set"]).read(logprobs, s.with_(use_check_digit=check))
    return reading.number, reading


def marks(rows: list[dict], system: str, s: Settings) -> list[dict]:
    out = []
    for r in rows:
        number, reading = read_call(r, system, s)
        out.append({"errors": score(r["number"], number).errors, "digits": len(r["number"]),
                    "exact": number == r["number"], "speaker": r["speaker"], "guess": number, "truth": r["number"],
                    "margin": reading.margin if reading else None})
    return out


def rates(m: list[dict]) -> dict:
    return {"der": sum(x["errors"] for x in m) / sum(x["digits"] for x in m), "exact": float(np.mean([x["exact"] for x in m]))}


# [S19] how sure are we? Redraw the callers, then their calls
def interval(m: list[dict], key: str, seed: int = DEFAULT_SEED) -> list[float]:
    """95% range from redrawing speakers, then calls within each speaker."""
    rng, groups = np.random.default_rng(seed), {}
    for x in m:
        groups.setdefault(x["speaker"], []).append((x["errors"], x["digits"]) if key == "der" else (x["exact"], 1))
    tables, out = [np.array(g, dtype=float) for g in groups.values()], []
    for _ in range(BOOTSTRAPS):
        picked = [tables[i] for i in rng.integers(len(tables), size=len(tables))]
        sums = sum(t[rng.integers(len(t), size=len(t))].sum(axis=0) for t in picked)
        out.append(sums[0] / sums[1])
    return [float(v) for v in np.percentile(out, [2.5, 97.5])]


# [S20] three outcomes for a caller, and only one of them is dangerous
def outcomes(rows: list[dict], s: Settings, nearest_case: bool = False) -> dict:
    db, tally = firm_tracker(), {"right record": 0, "asked again": 0, "wrong record": 0, "correctly not on file": 0}
    for r in rows:
        _, reading = read_call(r, SYSTEMS[2], s)
        reply, on_file = decide(reading, db, s), tracker.look_up(db, r["number"]) is not None
        case = tracker.nearest(db, greedy(np.array(r["logprobs"]).reshape(-1, 10))) if nearest_case else reply.case
        if case and (nearest_case or reply.action == ANSWER):
            tally["right record" if case.number == r["number"] else "wrong record"] += 1
        elif not on_file and reading.number == r["number"] and reading.margin >= s.margin:
            tally["correctly not on file"] += 1
        else:
            tally["asked again"] += 1
    return {k: v / len(rows) for k, v in tally.items()}


# ---------------------------------------------------------------- tuning, on dev calls only
def cut_report(cut: list, spans: tuple) -> dict:
    """How the pieces line up with the spoken digits."""
    touching = lambda a, b: a[0] < b[1] and a[1] > b[0]
    per_digit = [sum(touching(p, s) for p in cut) for s in spans]
    per_piece = [sum(touching(p, s) for s in spans) for p in cut]
    joined = sum(max(0, n - 1) for n in per_piece)
    return {"split": sum(n > 1 for n in per_digit), "missed": sum(n == 0 for n in per_digit), "joined": joined,
            "extra": sum(n == 0 for n in per_piece), "found": all(n == 1 for n in per_digit) and joined == 0}


def tune_ear(n_calls: int = 48) -> tuple[VadConfig, Splitter, list[dict]]:
    """Pick the settings that find every digit exactly once most often. Extra sounds count a little."""
    made = []
    for i, number in enumerate(call_numbers("cases", "dev")[:n_calls]):
        for snr in SNRS_DB:
            c = calls.make_call(number, calls.speakers()[i % 6], snr, DEFAULT_SEED + i, "dev")
            made.append((c, over_the_phone(c.audio)))
    table = []
    for onset, offset, hang, shortest in product((2, 3, 4, 6), (0, 1, 2, 4), (60, 100), (50, 80)):
        if offset > onset:
            continue
        ear = VadConfig(onset_db=float(onset), offset_db=float(offset), hangover_ms=hang, min_speech_ms=shortest)
        raw = [[(a.time_s, b.time_s) for a, b in _pairs(EnergyVAD(PHONE_RATE_HZ, config=ear).events(x))] for _, x in made]
        for longest, dip in product((0.6, 0.7, 0.8, 9.0), (3.0, 6.0, 9.0)):
            rule = Splitter(longest, dip)
            reports = [cut_report([q for p in pieces for q in split_long(x, *p, rule)], c.spans)
                       for pieces, (c, x) in zip(raw, made)]
            table.append({"ear": ear.__dict__, "splitter": rule.__dict__,
                          **{k: int(sum(r[k] for r in reports)) for k in ("split", "missed", "joined", "extra")},
                          "found": float(np.mean([r["found"] for r in reports]))})
    table.sort(key=lambda r: -(r["found"] - r["extra"] / len(made) / 100))
    return VadConfig(**table[0]["ear"]), Splitter(**table[0]["splitter"]), table


def _pairs(events):
    return [(a, b) for a, b in zip(events, events[1:]) if a.kind == "speech_start" and b.kind == "speech_end"]


def dev_temperature(rows: list[dict]) -> float:
    """One temperature, from dev calls where every digit was found once."""
    clean = [r for r in rows if len(r["pieces"]) == len(r["number"])]
    logits = np.concatenate([np.array(r["logprobs"]) for r in clean])
    return float(fit_temperature(logits, np.array([int(d) for r in clean for d in r["number"]])))


LM_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
DROP_PENALTIES = (0.0, 1.0, 2.0, 3.0, 5.0)
MARGINS = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0)
MAX_WRONG_ON_DEV = 0.01
TUNING_BEAM = 60


def lm_sweep(rows: list[dict], s: Settings, system: str = SYSTEMS[1]) -> list[dict]:
    return [{"lm_weight": w, **rates(marks(rows, system, s.with_(lm_weight=w)))} for w in LM_WEIGHTS]


def margin_sweep(rows: list[dict], s: Settings) -> list[dict]:
    return [{"margin": m, **outcomes(rows, s.with_(margin=m))} for m in MARGINS]


def _goodness(job: tuple) -> float:
    rows, s = job
    r = rates(marks(rows, SYSTEMS[1], s))
    return r["exact"] - r["der"] / 100          # exact match first, digit errors break ties


def tune_decoder(rows: list[dict], workers: int = 1) -> tuple[Settings, dict]:
    """rows: dev calls of all three sets. LM weight and penalty by exact match, then the margin by wrong records."""
    options = [Settings(lm_weight=w, drop_penalty=p, margin=0.0) for w in LM_WEIGHTS for p in DROP_PENALTIES]
    with ProcessPoolExecutor(min(workers, MAX_WORKERS)) as pool:
        good = list(pool.map(_goodness, [(rows, s.with_(beam=TUNING_BEAM)) for s in options]))
    best = options[int(np.argmax(good))]
    sweep = margin_sweep([r for r in rows if r["set"] == "cases"], best)
    safe = [m for m in sweep if m["wrong record"] <= MAX_WRONG_ON_DEV]
    return best.with_(margin=safe[0]["margin"] if safe else MARGINS[-1]), {"margin": sweep}


def tune_all(workers: int = 1) -> dict:
    """Everything the test calls will use, decided before they are heard."""
    ear, splitter, table = tune_ear()
    rows = hear_all(SETS, "dev", workers=workers, ear=ear, splitter=splitter)
    temperature = dev_temperature(rows)
    rows = [r | {"logprobs": log_softmax(np.array(r["logprobs"]).reshape(-1, 10) / temperature).tolist()} for r in rows]
    decoder, sweeps = tune_decoder(rows, workers)
    cases = [r for r in rows if r["set"] == "cases"]
    return {"ear": ear.__dict__, "splitter": splitter.__dict__, "temperature": temperature, "decoder": decoder.__dict__,
            "ear_table": table[:10], "margin_sweep": sweeps["margin"], "lm_sweep": lm_sweep(cases, decoder),
            "dev": {name: rates(marks(cases, name, decoder)) for name in SYSTEMS}}


def frozen() -> dict:
    return store.load("settings")


def frozen_settings() -> tuple[Settings, VadConfig, Splitter, float]:
    f = frozen()
    return Settings(**f["decoder"]), VadConfig(**f["ear"]), Splitter(**f["splitter"]), f["temperature"]
