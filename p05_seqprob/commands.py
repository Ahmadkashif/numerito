"""What each subcommand prints and saves.

What it is: one run_* function per subcommand. __main__ holds the flags.
Why it exists in a voice agent: every number in the deck comes from one of
these printouts.
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import jiwer
import numpy as np

from p01_phoneline.console import heading, kv, print_table
from p04_gradlab.learn.softmax import log_softmax
from p05_seqprob import DEFAULT_SEED, store
from p05_seqprob.capstone import bench, calls, case_number as cn, tracker
from p05_seqprob.capstone.decode import Settings, greedy, number_lm, placed
from p05_seqprob.capstone.digit_model import DIGITS, model_for
from p05_seqprob.capstone.phone_digits import END_OF_NUMBER_MS, answer, listen
from p05_seqprob.seq import corpora, hmm, hmm_vad
from p05_seqprob.seq.info import entropy, to_bits
from p05_seqprob.seq.ngram import END, NGramLM, fit_tuned
from p05_seqprob.seq.wer import pretty, score

SNR_NAMES = {20.0: "20 dB", 10.0: "10 dB", 5.0: "5 dB"}
pct = lambda v, places=1: f"{100 * v:.{places}f}%"


# ---------------------------------------------------------------- the toolkit
def _text(name: str) -> tuple[list, list, set | None]:
    if name == "names":
        return *corpora.names(), None
    if name == "librispeech":
        fit, held = corpora.librispeech()
        return fit, held, corpora.common_words(fit)
    split = bench.case_split()
    return [placed(n) for n in split["fit"]], [placed(n) for n in split["dev"]], None


def run_lm(args) -> None:
    fit, held, vocab = _text(args.data)
    heading(f"{args.data}: {len(fit)} sequences to fit, {len(held)} held out")
    rows, saved = [], []
    for n in range(1, args.n + 1):
        lm = (fit_tuned(n, fit, vocab, args.k) if args.smoothing == "interp"
              else NGramLM(n, args.smoothing, args.k).fit(fit, vocab))
        nats = lm.nats_per_symbol(held)
        rows.append([f"{n}-gram", args.smoothing, float(np.exp(nats)), to_bits(nats), nats,
                     " ".join(f"{w:.2f}" for w in lm.weights) if args.smoothing == "interp" else ""])
        saved.append({"n": n, "perplexity": float(np.exp(nats)), "bits": to_bits(nats), "nats": nats})
    print_table(["model", "smoothing", "perplexity", "bits", "nats", "weights"], rows)
    if args.smoothing == "none":
        print("\ninf means: one held-out pair was never seen, so the model called the text impossible.")
    if args.data == "cases":
        free = len(cn.SEASONS) * len(cn.OFFICES) * cn.CASES_PER_OFFICE
        print(f"\nNine free digits hold {9 * np.log2(10):.1f} bits. This format holds {np.log2(free):.1f}: only {free} numbers exist.")
    store.save(f"lm_{args.data}_{args.smoothing}", saved)


def run_sample(args) -> None:
    fit, _, vocab = _text(args.data)
    lm, rng = fit_tuned(args.n, fit, vocab), np.random.default_rng(args.seed)
    first = lm.next_probs(())
    print(f"first symbol: {to_bits(float(entropy(first))):.2f} bits of doubt")
    for _ in range(args.count):
        s = lm.sample(rng, args.temperature, args.top_k)
        print("  " + ("".join(d for _, d in s) if args.data == "cases" else ("" if args.data == "names" else " ").join(s)))


def run_wer(args) -> None:
    ref, hyp = (list(args.ref), list(args.hyp)) if args.chars else (args.ref.split(), args.hyp.split())
    s = score(ref, hyp)
    print(pretty(ref, hyp))
    print(f"\n{s.subs} substitutions, {s.dels} deletions, {s.ins} insertions over {len(ref)}: {pct(s.rate)}")
    theirs = (jiwer.cer if args.chars else jiwer.wer)(args.ref, args.hyp) if ref else float("nan")
    kv("jiwer says", pct(theirs))


def run_hmm(args) -> None:
    rng = np.random.default_rng(args.seed)
    model, emissions = hmm.random_hmm(rng, args.states, 4)
    symbols = rng.integers(0, 4, args.steps)
    log_obs = hmm.discrete_log_obs(emissions, symbols)
    total, alpha = model.forward(log_obs)
    best, path = model.viterbi(log_obs)
    heading(f"{args.states} hidden states, {args.steps} steps, symbols {symbols.tolist()}")
    print_table(["step", *(f"ln alpha {i}" for i in range(args.states)), "best path"],
                [[t, *(float(v) for v in alpha[t]), int(path[t])] for t in range(args.steps)])
    kv("forward, ln P(all paths)", f"{total:.10f}")
    kv("Viterbi, ln P(best path)", f"{best:.10f}")
    if args.states ** args.steps <= 200000:
        paths, scores = hmm.every_path(model, log_obs)
        kv(f"every one of {len(paths)} paths, added up", f"{float(hmm.logsumexp(scores)):.10f}")
        kv("best of them", f"{scores.max():.10f}")
    kv("without logs, 2000 steps", hmm.forward_no_log(model, emissions[:, rng.integers(0, 4, 2000)].T))


def run_hmm_vad(args) -> None:
    detector = hmm_vad.fit_on_dev()
    stay = np.diag(detector.model.trans)
    detector = detector.with_stay(args.stay) if args.stay else detector
    heading("Two states, counted from P3's dev clips")
    kv("chance to stay silent, per 10 ms", f"{stay[0]:.4f}")
    kv("chance to stay in speech, per 10 ms", f"{stay[1]:.4f}")
    rows = hmm_vad.compare(detector, args.split, args.snr or (20.0, 10.0, 5.0, 0.0))
    print_table(["SNR dB", "detector", "frame F1", "false alarms", "missed words", "words"],
                [[r["snr_db"], r["detector"], r["f1"], r["spurious"], r["missed"], r["words"]] for r in rows])
    if args.split == "test" and not args.stay and not args.snr:
        store.save("hmm_vad", {"stay": stay.tolist(), "rows": rows, "means": detector.means.tolist()})


# ---------------------------------------------------------------- the phone agent
def run_tracker(args) -> None:
    db = bench.firm_tracker()
    if args.list:
        cases = tracker.all_cases(db)
        print(f"{len(cases)} invented cases. The first {args.list}:")
        print_table(["number", "invented name", "status", "since"], [[c.number, c.name, c.status, c.since] for c in cases[:args.list]])
        return
    case = tracker.look_up(db, args.number)
    print(case.sentence(args.language) if case else "That number isn't in our file.")
    kv("check digit fits", cn.check_digit_ok(args.number))
    kv("could be an ITIN", cn.could_be_itin(args.number))
    kv("could be a Social Security number", cn.could_be_ssn(args.number))


def run_tune(args) -> None:
    start, r = time.time(), bench.tune_all(args.workers)
    store.save("settings", r)
    heading("Chosen on dev calls, now frozen")
    for name in ("onset_db", "offset_db", "hangover_ms", "min_speech_ms"):
        kv(name, r["ear"][name])
    for part in ("splitter", "decoder"):
        for k, v in r[part].items():
            kv(k, v)
    kv("temperature", r["temperature"])
    heading("Dev calls, case numbers")
    print_table(["system", "digit errors", "all nine right"], [[k, pct(v["der"]), pct(v["exact"])] for k, v in r["dev"].items()])
    heading("How sure must it be? (dev)")
    print_table(["margin", "right record", "asked again", "wrong record", "not on file, said so"],
                [[m["margin"], *(pct(m[k]) for k in ("right record", "asked again", "wrong record", "correctly not on file"))]
                 for m in r["margin_sweep"]])
    print(f"\ntook {time.time() - start:.0f} s")


def run_bench(args) -> None:
    settings, ear, splitter, temperature = bench.frozen_settings()
    start = time.time()
    kinds, snrs = args.set or cn.SETS, args.snr or bench.SNRS_DB
    rows = bench.hear_all(kinds, "test", snrs, args.extra_voices, args.workers, ear, splitter, temperature)
    whole = not args.set and not args.snr
    if whole:
        store.save("calls_extra" if args.extra_voices else "calls", {"rows": rows})
    result = summarise(rows, settings)
    if whole:
        store.save("bench_extra" if args.extra_voices else "bench", result)
    print_bench(result)
    print(f"\n{len(rows)} calls in {time.time() - start:.0f} s")


def summarise(rows: list[dict], settings: Settings) -> dict:
    table, by_speaker, sweeps = [], [], {}
    groups = defaultdict(list)
    for r in rows:
        groups[r["set"], r["snr_db"]].append(r)
    for (kind, snr), part in groups.items():
        for system in bench.SYSTEMS[:3 if kind == "cases" else 2]:
            m = bench.marks(part, system, settings)
            table.append({"set": kind, "snr_db": snr, "system": system, "calls": len(m), **bench.rates(m),
                          "der_95": bench.interval(m, "der"), "exact_95": bench.interval(m, "exact")})
            for who in sorted({x["speaker"] for x in m}):
                by_speaker.append({"set": kind, "snr_db": snr, "system": system, "speaker": who,
                                   **bench.rates([x for x in m if x["speaker"] == who])})
        sweeps[f"{kind}_{snr:.0f}"] = bench.lm_sweep(part, settings)
    out = {"table": table, "by_speaker": by_speaker, "lm_sweep": sweeps}
    cases = [r for r in rows if r["set"] == "cases"]
    if cases:
        out["outcomes"] = {f"{snr:.0f}": bench.outcomes([r for r in cases if r["snr_db"] == snr], settings)
                           for snr in sorted({r["snr_db"] for r in cases}, reverse=True)}
        out["margin_sweep"] = bench.margin_sweep(cases, settings)
        out["found_all"] = float(np.mean([len(r["pieces"]) == len(r["number"]) for r in cases]))
    return out


def print_bench(result: dict) -> None:
    for kind in dict.fromkeys(r["set"] for r in result["table"]):
        heading(kind)
        print_table(["SNR", "system", "digit errors", "95% range", "whole number right", "95% range"],
                    [[SNR_NAMES[r["snr_db"]], r["system"], pct(r["der"]), " to ".join(pct(v, 0) for v in r["der_95"]),
                      pct(r["exact"]), " to ".join(pct(v, 0) for v in r["exact_95"])] for r in result["table"] if r["set"] == kind])
    if "outcomes" in result:
        heading("What the caller gets (case numbers, one caller in five not on file)")
        print_table(["SNR", *next(iter(result["outcomes"].values()))],
                    [[f"{snr} dB", *(pct(v) for v in o.values())] for snr, o in result["outcomes"].items()])


def run_trap(args) -> None:
    """The nearest-case shortcut, measured once on the saved test calls."""
    settings, *_ = bench.frozen_settings()
    rows = [r for r in store.load("calls")["rows"] if r["set"] == "cases"]
    ours, trap = bench.outcomes(rows, settings), bench.outcomes(rows, settings, nearest_case=True)
    strangers = [r for r in rows if tracker.look_up(bench.firm_tracker(), r["number"]) is None]
    on_strangers = bench.outcomes(strangers, settings, nearest_case=True)["wrong record"]
    heading(f"{len(rows)} test calls: ask again, or open the most similar case?")
    print_table(["agent", *ours], [["asks again", *(pct(v) for v in ours.values())],
                                   ["nearest case", *(pct(v) for v in trap.values())]])
    print(f"\nWhen the caller's number isn't on file, the nearest-case agent opens a stranger's record {pct(on_strangers)} of the time.")
    store.save("trap", {"ours": ours, "nearest": trap, "strangers": on_strangers, "calls": len(rows)})


def one_call(number: str, speaker: str, snr_db: float | None, seed: int, settings: Settings, ear, splitter, temperature,
             leak: bool = False, wrong_codec: bool = False, lost: float = 0.0):
    """Build a call, stream it, decide. Returns (call, heard, reply)."""
    call = calls.make_call(number, speaker, snr_db, seed)
    messages, rng = calls.twilio_messages(call), np.random.default_rng(seed)
    if lost:
        messages = [m for m in messages if m["event"] != "media" or rng.random() >= lost]
    heard = listen(messages, model_for(None if leak else speaker), ear, temperature, wrong_codec, splitter)
    return call, heard, answer(heard, bench.decoder_for("cases"), bench.firm_tracker(), settings)


def run_read(args) -> None:
    settings, ear, splitter, temperature = bench.frozen_settings()
    changes = {"lm_weight": args.lm_weight, "beam": args.beam, "drop_penalty": args.drop_penalty, "margin": args.margin}
    settings = settings.with_(**{k: v for k, v in changes.items() if v is not None}, use_check_digit=not args.no_check_digit)
    if args.inject == "lm-too-strong":
        settings = settings.with_(lm_weight=30.0)
    if args.inject == "no-reject":
        settings = settings.with_(margin=0.0)
    if args.inject == "short-hangover":
        ear = type(ear)(**(ear.__dict__ | {"hangover_ms": 10}))
    number = args.number or bench.case_split()["test"][0]
    if not cn.is_safe(number):
        raise SystemExit("refused: that could be somebody's real ITIN or Social Security number. Use a case number.")
    call, heard, reply = one_call(number, args.speaker, args.snr, args.seed, settings, ear, splitter, temperature,
                                  args.inject == "speaker-leak", args.inject == "wrong-codec",
                                  0.2 if args.inject == "lost-frames" else 0.0)
    show_call(call, heard, reply)


def show_call(call, heard, reply) -> None:
    print(f"caller {call.speaker}, {call.snr_db:.0f} dB, says {call.number}")
    print_table(["from s", "to s", "best", "chance", "second", "chance"],
                [[p.start_s, p.end_s, *(v for i in np.argsort(-p.logprobs)[:2] for v in (str(i), pct(np.exp(p.logprobs[i]), 0)))]
                 for p in heard.pieces])
    kv("audio only", greedy(heard.logprobs))
    kv("with language model and check digit", f"{reply.reading.number}   lead {reply.reading.margin:.1f}")
    kv("agent", reply.action + (f": {reply.case.sentence()}" if reply.case else ""))


# [S19] where the time goes
def run_latency(args) -> None:
    settings, ear, splitter, temperature = bench.frozen_settings()
    names, stages, waits, factors = calls.speakers(), defaultdict(list), [], []
    for i in range(args.repeats):
        number = bench.case_split()["dev"][i % len(bench.case_split()["dev"])]
        _, heard, _ = one_call(number, names[i % 6], 10.0, DEFAULT_SEED + i, settings, ear, splitter, temperature)
        for stage, seconds in heard.clock.items():
            stages[stage] += seconds
        factors.append(sum(sum(v) for v in heard.clock.values()) / heard.audio_s)
        last_ms = heard.clock["name"][-1] + heard.clock["search"][0] + heard.clock["look up"][0]
        waits.append(1000 * last_ms)
    rows = {k: {"uses": len(v) // args.repeats, "median_ms": 1000 * float(np.median(v)), "p95_ms": 1000 * float(np.percentile(v, 95))}
            for k, v in stages.items()}
    result = {"stages": rows, "rtf": float(np.median(factors)), "compute_ms": float(np.median(waits)),
              "wait_ms": END_OF_NUMBER_MS, "repeats": args.repeats, "busy": args.busy}
    heading(f"{args.repeats} calls at 10 dB, one process, shared machine")
    print_table(["stage", "uses per call", "median ms", "95th percentile ms"],
                [[k, v["uses"], f"{v['median_ms']:.3f}", f"{v['p95_ms']:.3f}"] for k, v in rows.items()])
    kv("real-time factor (compute / audio)", f"{result['rtf']:.4f}")
    kv("computing the answer after the last digit", f"{result['compute_ms']:.1f}", "ms")
    kv("waiting to be sure the caller has finished", END_OF_NUMBER_MS, "ms")
    kv("end of speech to answer", f"{result['compute_ms'] + END_OF_NUMBER_MS:.0f}", "ms")
    kv("machine load before the run", args.busy or "not recorded")
    store.save("latency", result)


# ---------------------------------------------------------------- Spanish
def run_spanish(args) -> None:
    from p05_seqprob import spanish, voice
    if args.fetch or args.dry_run:
        spanish.fetch(args.dry_run)
        if not args.dry_run:
            voice.fetch()
        return
    r = spanish.score_model()
    r["synthetic"] = spanish.score_synthetic()
    heading(f"Real Spanish digits: {r['clips']} clips, {r['people']} people, {r['test_people']} of them only in the test")
    print_table(["digit", *spanish.WORDS], [["clips", *map(str, r["per_digit"])]])
    print_table(["line noise", "digits right"], [["none" if k == "None" else f"{float(k):.0f} dB", pct(v)] for k, v in r["accuracy"].items()])
    kv("average over the ten digits, 20 dB", pct(r["balanced_20db"]))
    kv("always guessing the most common digit", pct(r["always_most_common"]))
    kv("the English model on the same clips", pct(r["english_model_20db"]))
    heading("Synthetic voices (Kokoro), scored apart")
    print_table(["voice", "digits right of 10, 20 dB"], [[k, str(v)] for k, v in r["synthetic"].items()])
    store.save("spanish", r)


def run_faults(args) -> None:
    from p05_seqprob import faults
    chosen = args.only or list(faults.FAULTS)
    out = [faults.FAULTS[name]() for name in chosen]
    print_table(["fault", "measured", "right", "broken"], [[f.fault, f.measured, f"{f.right:.4g}", f"{f.broken:.4g}"] for f in out])
    print()
    for f in out:
        print(f"{f.fault}: {f.lesson}")
    if not args.only:
        store.save("faults", [f.__dict__ for f in out])


def run_demo(args) -> None:
    from p05_seqprob import demo
    demo.run(args)


def run_report(args) -> None:
    from p05_seqprob import plots, report
    plots.all_figures()
    print(f"wrote {report.write().name}")


def run_deck_data(args) -> None:
    from p05_seqprob import deck_data
    deck_data.write(Path(args.out))
