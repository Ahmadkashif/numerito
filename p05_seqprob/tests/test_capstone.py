"""The phone path, and the saved scoreboard it produced."""
import json

import numpy as np
import pytest

from p03_endpointer.vad.energy_vad import EnergyVAD
from p05_seqprob import store
from p05_seqprob.capstone import bench, calls, tracker
from p05_seqprob.capstone.decode import Reading, Settings
from p05_seqprob.capstone.digit_model import fsdd_table, over_the_phone
from p05_seqprob.capstone.phone_digits import (ANSWER, NOT_FOUND, REPEAT, DigitReader, Splitter, decide, listen,
                                               split_long)
from p05_seqprob.commands import one_call
from p05_seqprob.faults import FAULTS
from p05_seqprob.seq import hmm_vad


@pytest.fixture(scope="module")
def clean_call():
    return calls.make_call(bench.case_split()["dev"][0], "theo", 20.0, 5, "dev")


def test_messages_look_like_twilio_and_survive_the_trip(clean_call):
    messages = [json.loads(json.dumps(m)) for m in calls.twilio_messages(clean_call)]
    assert messages[0]["event"] == "start" and messages[-1]["event"] == "stop"
    assert messages[0]["start"]["mediaFormat"] == {"encoding": "audio/x-mulaw", "sampleRate": 8000, "channels": 1}
    reader = DigitReader(None)
    got = np.concatenate([reader._to_audio(__import__("base64").b64decode(m["media"]["payload"])) for m in messages[1:-1]])
    want = over_the_phone(clean_call.audio)
    assert np.array_equal(got[:len(want)], want)


def test_snr_is_exact():
    noisy, quiet = (calls.make_call("261000018", "george", snr, 7, "dev") for snr in (10.0, None))
    speech = np.concatenate([quiet.audio[round(a * 8000):round(b * 8000)] for a, b in quiet.spans])
    noise = noisy.audio - quiet.audio
    assert 10 * np.log10(np.mean(speech ** 2) / np.mean(noise ** 2)) == pytest.approx(10.0, abs=0.1)


def test_live_pieces_match_the_whole_file_route(clean_call):
    settings, ear, splitter, temperature = bench.frozen_settings()
    live = listen(calls.twilio_messages(clean_call), bench.model_for("theo"), ear, temperature, splitter=splitter)
    x = over_the_phone(clean_call.audio)
    x = np.pad(x, (0, -len(x) % 160))
    whole = [q for a, b in bench._pairs(EnergyVAD(8000, config=ear).events(x)) for q in split_long(x, a.time_s, b.time_s, splitter)]
    np.testing.assert_allclose([(p.start_s, p.end_s) for p in live.pieces], whole)


def test_the_splitter_cuts_two_digits_apart():
    tone = np.sin(np.arange(3200) * 0.5)
    x = np.concatenate([tone, 0.01 * tone[:800], tone])
    cut = split_long(x, 0.0, 0.9, Splitter(0.7, 6.0))
    assert len(cut) == 2 and 0.4 <= cut[0][1] <= 0.5
    assert split_long(tone, 0.0, 0.4, Splitter(0.7, 6.0)) == [(0.0, 0.4)]


def test_agent_answers_asks_or_says_not_found():
    db = tracker.build(["261000018"])
    s = Settings(margin=2.0)
    assert decide(Reading("261000018", 3.0, ()), db, s).action == ANSWER
    assert decide(Reading("261000018", 1.0, ()), db, s).action == REPEAT
    assert decide(Reading("261000026", 3.0, ()), db, s).action == NOT_FOUND
    assert decide(Reading("", 9.0, ()), db, s).action == REPEAT


def test_one_call_end_to_end(clean_call):
    settings, ear, splitter, temperature = bench.frozen_settings()
    call, heard, reply = one_call(clean_call.number, "theo", 20.0, 5, settings, ear, splitter, temperature)
    assert {"decode", "detect", "name", "search", "look up"} <= set(heard.clock)
    assert heard.done_s is not None and heard.done_s > call.spans[-1][1]
    assert reply.action in (ANSWER, REPEAT, NOT_FOUND)


# ---------------------------------------------------------------- saved runs
def test_scoreboard_is_complete_and_the_model_helps():
    table = store.load("bench")["table"]
    for snr in bench.SNRS_DB:
        rows = [next(r for r in table if r["set"] == "cases" and r["snr_db"] == snr and r["system"] == s) for s in bench.SYSTEMS]
        assert all(r["calls"] == bench.TEST_CALLS for r in rows)
        assert rows[1]["der"] < rows[0]["der"] and rows[2]["exact"] > rows[0]["exact"]


def test_no_caller_leak_and_no_shared_numbers():
    rows = store.load("calls")["rows"]
    dev, fit = set(bench.case_split()["dev"]), set(bench.case_split()["fit"])
    numbers = {r["number"] for r in rows if r["set"] == "cases"}
    assert not numbers & dev and not numbers & fit
    assert not set(calls.DEV_TAKES) & set(calls.TEST_TAKES)
    assert set(fsdd_table()[2]) == set(calls.speakers())


def test_fast_enough_and_every_stage_timed():
    r = store.load("latency")
    assert r["rtf"] < 0.5
    assert set(r["stages"]) == {"decode", "detect", "name", "search", "look up"}
    assert r["compute_ms"] > 0 and r["wait_ms"] == 800


def test_every_fault_has_its_symptom():
    f = {r["fault"]: r for r in store.load("faults")}
    assert set(f) == set(FAULTS)
    assert f["unsmoothed"]["broken"] == float("inf") and f["no-log"]["broken"] == 0
    for name in ("lm-too-strong", "wrong-codec", "lost-frames", "short-hangover", "no-reject"):
        assert f[name]["broken"] > f[name]["right"], name
    assert f["speaker-leak"]["broken"] < f["speaker-leak"]["right"]


def test_spanish_people_are_on_one_side_only():
    from p05_seqprob import spanish
    _, _, person = spanish.index()
    held = spanish.test_people(person)
    assert 0 < len(held) < len(np.unique(person)) and store.load("spanish")["test_people"] == len(held)


# ---------------------------------------------------------------- the HMM detector
def _vad_rows():
    rows = store.load("hmm_vad")["rows"]
    return [(next(r for r in rows if r["snr_db"] == snr and r["detector"] == "hmm"),
             next(r for r in rows if r["snr_db"] == snr and r["detector"] == "p3")) for snr in (10.0, 5.0)]


def test_hmm_detector_has_fewer_false_alarms():
    assert all(h["spurious"] < p["spurious"] for h, p in _vad_rows())


@pytest.mark.xfail(reason="fewer false alarms, but lower frame F1 than P3 on the test clips (0.65 against 0.71 at 10 dB); "
                          "on the dev clips it was level or better (within 0.002). Not tuned further on the test set.", strict=True)
def test_hmm_detector_keeps_frame_f1():
    assert all(h["f1"] >= p["f1"] for h, p in _vad_rows())


def test_live_probability_uses_only_the_past():
    detector = hmm_vad.fit_on_dev()
    x = hmm_vad.load_split("dev", 20.0)[0]["x"][:48000]
    whole, half = detector.live_speech_probability(x), detector.live_speech_probability(x[:32000])
    assert np.allclose(whole[:len(half)], half)
