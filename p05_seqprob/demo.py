"""The guided call: a caller reads a case number, and the agent answers or asks again.

What it is: eight short steps, from one Twilio message to the scoreboard.

    ./vl -m p05_seqprob demo
    ./vl -m p05_seqprob demo --no-pause --no-play
    ./vl -m p05_seqprob demo --speaker george --snr 5

Why it exists in a voice agent: the owner can show the whole path in four
minutes, including the call the agent refuses to guess.
"""
from __future__ import annotations

import json

import numpy as np

from p01_phoneline.console import kv, print_table
from p01_phoneline.demo import Stepper
from p01_phoneline.io import write_wav
from p05_seqprob import CACHE_DIR, DEFAULT_SEED, PHONE_RATE_HZ, commands as c, store
from p05_seqprob.capstone import bench, calls, case_number as cn
from p05_seqprob.capstone.digit_model import over_the_phone
from p05_seqprob.capstone.phone_digits import ANSWER, REPEAT

N_STEPS = 8
SEARCH_LIMIT = 40            # how many test calls to try when looking for a good example


def _run(number: str, speaker: str, snr_db: float, seed: int):
    settings, ear, splitter, temperature = bench.frozen_settings()
    return c.one_call(number, speaker, snr_db, seed, settings, ear, splitter, temperature)


def find_call(speaker: str, snr_db: float, wanted) -> tuple:
    """The first test call by this caller that shows what we want. The scoreboard step gives the averages."""
    last = None
    on_file = bench.case_split()["test"][:int(bench.TEST_CALLS * bench.ON_FILE_SHARE)]
    for i, number in enumerate(on_file[:SEARCH_LIMIT]):
        last = _run(number, speaker, snr_db, DEFAULT_SEED + i)
        if wanted(last):
            break
    return last


def _play(step: Stepper, call, name: str, label: str) -> None:
    path = CACHE_DIR / f"demo_{name}.wav"
    write_wav(path, over_the_phone(call.audio), PHONE_RATE_HZ)
    step.listen(label, path)


def step_problem(step: Stepper) -> None:
    step.start("The customer's problem",
               "A tax prep firm files W-7 forms for Spanish-speaking clients. They keep calling to ask\n"
               "'where is my application?'. This agent hears a case number and reads out the firm's own\n"
               "note. It can't ask the IRS, and every name and case here is invented.")


def step_message(step: Stepper, call) -> None:
    step.start("One message from the phone network", "Twilio sends 50 of these a second. The payload is 160 bytes of mu-law sound, as text.")
    message = next(m for m in calls.twilio_messages(call) if m["event"] == "media")
    short = message | {"media": message["media"] | {"payload": message["media"]["payload"][:24] + "..."}}
    print(json.dumps(short, indent=1))


def step_call(step: Stepper, call, heard, reply) -> None:
    step.start(f"{call.speaker} reads a number", "The digit model has never heard this person. Read each row: best guess, second guess.")
    _play(step, call, "good", f"the call at {call.snr_db:.0f} dB")
    c.show_call(call, heard, reply)


def step_format(step: Stepper, number: str) -> None:
    step.start("Why the number itself helps", "Season, office, two fixed zeros, case, check digit. The zeros also make sure it can't be anybody's SSN.")
    print(f"  {number[:2]}      {number[2]}       {number[3:5]}     {number[5:8]}   {number[8]}\n  season  office  fixed  case  check digit")
    wrong = number[:6] + str((int(number[6]) + 1) % 10) + number[7:]
    kv(f"check digit fits {number}", cn.check_digit_ok(number))
    kv(f"check digit fits {wrong} (one digit changed)", cn.check_digit_ok(wrong))


def step_doubt(step: Stepper, call, heard, reply) -> None:
    step.start("A bad line: ask again", "Two numbers are too close. A wrong record is worse than a repeated question.")
    _play(step, call, "bad", "the same caller on a noisy line")
    c.show_call(call, heard, reply)
    print_table(["candidate", "behind the best by"], [[n, reply.reading.ranked[0][1] - v] for n, v in reply.reading.ranked[:3]])
    if step.play_audio:
        _say_sorry(step)


def _say_sorry(step: Stepper) -> None:
    from p05_seqprob import voice
    try:
        path = CACHE_DIR / "demo_sorry.wav"
        write_wav(path, voice.say(voice.PHRASES["No estoy segura. ¿Puede repetir el número?"]), PHONE_RATE_HZ)
    except FileNotFoundError:
        return
    step.listen("synthetic voice: 'No estoy segura. ¿Puede repetir el número?'", path)


def step_latency(step: Stepper) -> None:
    step.start("How long the caller waits", "Almost all of it is waiting to be sure the caller has finished.")
    r = store.load("latency")
    kv("computing", f"{r['compute_ms']:.0f}", "ms")
    kv("waiting for silence", r["wait_ms"], "ms")
    kv("compute time / audio time", f"{r['rtf']:.3f}")


def step_scores(step: Stepper) -> None:
    step.start("The scoreboard", "600 case-number calls: 200 numbers, three noise levels, six callers the model never heard.")
    r = store.load("bench")
    c.print_bench({"table": [t for t in r["table"] if t["set"] == "cases"], "outcomes": r["outcomes"]})


def step_spanish(step: Stepper) -> None:
    step.start("What about Spanish?", "Real recorded Spanish digits, one at a time, from people the model never heard.")
    r = store.load("spanish")
    kv("real Spanish digits right, 20 dB", c.pct(r["accuracy"]["20.0"]))
    kv("people in that test", r["test_people"])
    print("The calls you just heard are English. No Spanish caller has read a whole number to this agent yet.")


def run(args) -> None:
    step = Stepper(pause=not args.no_pause, play=not args.no_play, total=N_STEPS)
    if args.number and not cn.is_safe(args.number):
        raise SystemExit("refused: that could be somebody's real tax number. Use a case number.")
    good = (_run(args.number, args.speaker, args.snr, DEFAULT_SEED) if args.number else
            find_call(args.speaker, args.snr, lambda r: r[2].action == ANSWER and c.greedy(r[1].logprobs) != r[0].number
                      and r[2].reading.number == r[0].number))
    bad = find_call(args.speaker, 5.0, lambda r: r[2].action == REPEAT and len(r[1].pieces) == cn.LENGTH)
    shows = [(step_problem,), (step_message, good[0]), (step_call, *good), (step_format, good[0].number), (step_doubt, *bad),
             (step_latency,), (step_scores,), (step_spanish,)]
    for show, *given in shows:
        show(step, *given)
        step.wait()
