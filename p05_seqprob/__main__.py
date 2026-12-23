"""Command line for P5 Sequence Probability (Numerito).

    ./vl -m p05_seqprob demo                         the guided call
    ./vl -m p05_seqprob read --speaker theo --snr 5  one call, step by step
    ./vl -m p05_seqprob <subcommand> -h

Every knob is a flag here.
"""
from __future__ import annotations

import argparse
import contextlib
import re
import sys
from pathlib import Path

from p05_seqprob import DEFAULT_SEED, MAX_WORKERS, OUTPUT_DIR, PACKAGE_DIR, commands as c
from p05_seqprob.capstone.case_number import SETS
from p05_seqprob.faults import FAULTS
from p05_seqprob.seq.ngram import DEFAULT_K, SMOOTHINGS

LOCAL_DATA = re.compile(re.escape(str(PACKAGE_DIR.parent.parent)) + r"/[^/]+/data/")
INJECTIONS = ("none", "lm-too-strong", "wrong-codec", "lost-frames", "short-hangover", "no-reject", "speaker-leak")
CALLERS = ("george", "jackson", "lucas", "nicolas", "theo", "yweweler")
TEXTS = ("names", "librispeech", "cases")

# Everything the deck shows. `all` runs these and saves each printout to outputs/<name>.txt.
# `tune` and `latency` are left out: settings stay frozen, and timing needs a quiet machine.
ALL_RUNS = [
    ("lm_names", ["lm"]), ("lm_names_none", ["lm", "--smoothing", "none", "--n", "3"]),
    ("lm_librispeech", ["lm", "--data", "librispeech", "--n", "3"]), ("lm_cases", ["lm", "--data", "cases", "--n", "3"]),
    ("sample", ["sample"]), ("sample_cases", ["sample", "--data", "cases"]),
    ("wer", ["wer", "--ref", "two six one zero zero four", "--hyp", "two six five one zero zero"]),
    ("hmm", ["hmm"]), ("hmm_vad", ["hmm-vad"]), ("tracker", ["tracker", "--list", "8"]),
    ("bench", ["bench", "--workers", "4"]), ("bench_extra", ["bench", "--extra-voices", "--workers", "4"]),
    ("trap", ["trap"]), ("spanish", ["spanish"]), ("faults", ["faults"]),
    ("demo", ["demo", "--no-pause", "--no-play"]), ("report", ["report"]),
]


class Tee:
    """Print to the screen and to a file, without this computer's folder names."""

    def __init__(self, *streams) -> None:
        self.streams = streams

    def write(self, text: str) -> None:
        for s in self.streams:
            s.write(LOCAL_DATA.sub("data/", text))

    def flush(self) -> None:
        for s in self.streams:
            s.flush()

    def isatty(self) -> bool:
        return False


def run_logged(name: str, argv: list[str]) -> None:
    with open(OUTPUT_DIR / f"{name}.txt", "w") as log, contextlib.redirect_stdout(Tee(sys.stdout, log)):
        print("$ ./vl -m p05_seqprob " + " ".join(argv))
        main(argv)


def run_all(args) -> None:
    for name, argv in ALL_RUNS:
        if not args.only or name in args.only:
            run_logged(name, argv)


def add_toolkit(sub) -> None:
    p = sub.add_parser("lm", help="fit language models and compare perplexity on held-out text")
    p.add_argument("--data", choices=TEXTS, default="names")
    p.add_argument("--n", type=int, default=4, help="longest n-gram")
    p.add_argument("--smoothing", choices=SMOOTHINGS, default="interp")
    p.add_argument("--k", type=float, default=DEFAULT_K, help="added to every count")
    p.set_defaults(run=c.run_lm)
    p = sub.add_parser("sample", help="write new names, sentences or case numbers")
    p.add_argument("--data", choices=TEXTS, default="names")
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-k", type=int)
    p.add_argument("--count", type=int, default=8)
    p.set_defaults(run=c.run_sample)
    p = sub.add_parser("wer", help="score a transcript and line up the mistakes")
    p.add_argument("--ref", required=True)
    p.add_argument("--hyp", required=True)
    p.add_argument("--chars", action="store_true", help="count characters instead of words")
    p.set_defaults(run=c.run_wer)
    p = sub.add_parser("hmm", help="a small hidden Markov model, checked against every path")
    p.add_argument("--states", type=int, default=2)
    p.add_argument("--steps", type=int, default=8)
    p.set_defaults(run=c.run_hmm)
    p = sub.add_parser("hmm-vad", help="the two-state voice detector against P3's")
    p.add_argument("--snr", type=float, nargs="*")
    p.add_argument("--stay", type=float, help="force the chance of staying in the same state")
    p.add_argument("--split", choices=("dev", "test"), default="test")
    p.set_defaults(run=c.run_hmm_vad)


def add_agent(sub) -> None:
    p = sub.add_parser("read", help="one call through the whole pipeline")
    p.add_argument("--number", help="default: the first test number")
    p.add_argument("--speaker", choices=CALLERS, default="theo")
    p.add_argument("--snr", type=float, default=10.0)
    for flag, kind in (("--lm-weight", float), ("--beam", int), ("--drop-penalty", float), ("--margin", float)):
        p.add_argument(flag, type=kind, help="default: the frozen setting")
    p.add_argument("--no-check-digit", action="store_true")
    p.add_argument("--inject", choices=INJECTIONS, default="none")
    p.set_defaults(run=c.run_read)
    p = sub.add_parser("tracker", help="the invented case file")
    p.add_argument("--number", default="261000018")
    p.add_argument("--list", type=int, nargs="?", const=8)
    p.add_argument("--language", choices=("en", "es"), default="en")
    p.set_defaults(run=c.run_tracker)
    p = sub.add_parser("tune", help="choose every setting on dev calls and freeze it")
    p.add_argument("--workers", type=int, default=1, help=f"processes, at most {MAX_WORKERS}")
    p.set_defaults(run=c.run_tune)
    p = sub.add_parser("bench", help="600 numbers at three noise levels")
    p.add_argument("--set", choices=SETS, nargs="*")
    p.add_argument("--snr", type=float, nargs="*", choices=(20.0, 10.0, 5.0))
    p.add_argument("--extra-voices", action="store_true", help="train on 5,000 Speech Commands digits too")
    p.add_argument("--workers", type=int, default=1, help=f"processes, at most {MAX_WORKERS}")
    p.set_defaults(run=c.run_bench)
    sub.add_parser("trap", help="what if it opened the most similar case?").set_defaults(run=c.run_trap)
    p = sub.add_parser("latency", help="time per stage; run it on a quiet machine")
    p.add_argument("--repeats", type=int, default=60)
    p.add_argument("--busy", help="a note on machine load, saved with the result")
    p.set_defaults(run=c.run_latency)
    p = sub.add_parser("spanish", help="real Spanish digits, and synthetic ones apart")
    p.add_argument("--fetch", action="store_true", help="download the corpus parts and the synthetic voice")
    p.add_argument("--dry-run", action="store_true", help="only say what --fetch would download")
    p.set_defaults(run=c.run_spanish)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="./vl -m p05_seqprob", description="Read a case number, or ask again.")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("demo", help="the guided call")
    p.add_argument("--no-pause", action="store_true")
    p.add_argument("--no-play", action="store_true")
    p.add_argument("--number", help="a case number to read")
    p.add_argument("--speaker", choices=CALLERS, default="theo")
    p.add_argument("--snr", type=float, default=20.0)
    p.set_defaults(run=c.run_demo)
    add_toolkit(sub)
    add_agent(sub)
    p = sub.add_parser("faults", help="planted mistakes and their symptoms")
    p.add_argument("--only", choices=list(FAULTS), nargs="*")
    p.set_defaults(run=c.run_faults)
    sub.add_parser("report", help="rebuild the plots and REPORT.md from saved results").set_defaults(run=c.run_report)
    p = sub.add_parser("deck-data", help="write the data behind the deck's widgets")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(run=c.run_deck_data)
    p = sub.add_parser("all", help="run everything the deck shows and save the printouts")
    p.add_argument("--only", nargs="*")
    p.set_defaults(run=run_all)
    for name in ("sample", "hmm", "read"):
        sub.choices[name].add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        return args.run(args) or 0
    except FileNotFoundError as error:
        print(f"missing: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
