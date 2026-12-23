# PLAN: P5 Sequence Probability (Numerito)

Status: waiting for approval. No build code exists yet. Numbers marked "checked" come from throwaway runs on 22 Dec 2026. They show what is feasible and are not results. All other numbers are estimates.

## a. Scope

**From the spec**

- An n-gram language model for characters and words: counting, add-k, interpolation, perplexity, sampling with temperature and top-k.
- Entropy, cross-entropy, KL and perplexity in bits and nats. P4's functions are reused; perplexity is new.
- WER and CER with an aligned printout of substitutions, deletions and insertions. Matches `jiwer`.
- An HMM in log space: forward, backward, posteriors, Viterbi, discrete and Gaussian. Matches brute force and `hmmlearn`.
- A two-state HMM voice detector, fitted from P3's labels and compared with P3's detector.
- The phone-line digit reader: Twilio-format frames in, digits out, with beam search, LM weight and latency per stage.
- `REPORT.md` and a two-minute spoken walkthrough.

**From the customer brief (wins over the spec)**

- The reader takes a 9-digit case number and looks it up in a mock SQLite tracker of the firm's own cases.
- The headline is digit error rate and whole-number exact match on held-out speakers.
- Spanish callers: real Spanish digits, reported separately (section d).

**What the checks say**

| Question | Checked |
|---|---|
| P4's network, retrained on mu-law audio, on a speaker it never heard | 77% of digits right; 64% to 90% by speaker |
| The same, plus 5,000 Speech Commands digits | 80%; two speakers get worse |
| All nine digits right at 77% each, if errors were independent | about 10% |

So exact match will be low without help. The project's real question is how much the structure of the number can repair, and when the agent should ask again instead of guessing.

**Out of scope:** the Whisper, ARPA/CTC, Baum-Welch and websocket stretches. The agent can't check IRS status, and says so.

## b. Files and modules

All under `p05_seqprob/`. `seq/` and `capstone/` follow the spec.

| File | Role |
|---|---|
| `__init__.py`, `__main__.py`, `commands.py` | Constants; the argparse CLI |
| `seq/ngram.py` | `NGramLM(n, smoothing)`: `fit`, `logprob`, `perplexity`, `sample` |
| `seq/info.py` | Perplexity in bits and nats; re-exports P4's entropy, cross-entropy, KL |
| `seq/wer.py` | Edit-distance table, backtrace, WER, CER, aligned printout |
| `seq/hmm.py` | Log-space forward, backward, posteriors, Viterbi; discrete and Gaussian |
| `seq/hmm_vad.py` | Two-state detector: means, variances and run lengths from P3's dev labels |
| `capstone/case_number.py` | Number format, check digit, ITIN and SSN guards, generators |
| `capstone/tracker.py` | The mock SQLite tracker with invented cases; parameterized lookup |
| `capstone/twilio.py` | Generator of `start`, `media`, `stop` messages: base64 mu-law, 8 kHz, 20 ms |
| `capstone/digit_model.py` | P4's network trained on phone-line digits, one per held-out speaker |
| `capstone/decode.py` | Greedy, beam and exact search; LM weight, insertion penalty, check digit |
| `capstone/phone_digits.py` | The streaming pipeline and its per-stage clock |
| `capstone/bench.py` | Builds the test calls, scores them, sweeps the LM weight |
| `spanish.py` | Spanish digit clips: fetch, speaker-safe split, scoring |
| `faults.py`, `plots.py`, `report.py`, `demo.py`, `deck_data.py` | As in P4 |
| `tests/`, `outputs/` | Tests; captured stdout, JSON and plots |

Imported: `g711`, `resample`, `io`, `player` (P1); `embed` (P2); `EnergyVAD`, `load_manifest`, `mixing`, noise loaders (P3); `Net`, `fit`, temperature, entropy (P4). All four stay on their branches and are never edited.

## c. CLI

Run as `./vl -m p05_seqprob <subcommand>`. Random commands take `--seed`.

| Subcommand | Does | Main flags |
|---|---|---|
| `demo` | The guided call | `--no-pause --no-play --number --speaker --snr` |
| `lm` | Fit, perplexity table, entropy | `--data names\|librispeech\|cases --n --smoothing none\|addk\|interp --k` |
| `sample` | Text or numbers from the model | `--temperature --top-k --count` |
| `wer` | Aligned score of two strings | `--ref --hyp --chars` |
| `hmm` | Toy model by hand, brute-force check, `hmmlearn` check | `--steps --states` |
| `hmm-vad` | Fit, decode, compare with P3 | `--snr --stay` |
| `read` | One call through the pipeline | `--number --speaker --snr --lm-weight --beam --insert-penalty --no-check-digit --vad p3\|hmm --inject` |
| `bench` | All test calls | `--set cases\|templates\|uniform --snr --workers` |
| `latency` | Real-time factor and per-stage table | `--repeats` |
| `tracker` | Look up or list invented cases | `--number --list` |
| `spanish` | Fetch, train, score | `--fetch --dry-run` |
| `faults`, `report`, `deck-data`, `all` | Rebuild outputs | `--only --workers` |

**Fault injections (`--inject`):**

| Fault | What it shows |
|---|---|
| `unsmoothed` | One unseen pair gives infinite perplexity |
| `no-log` | Probabilities underflow to zero on a long sequence |
| `lm-too-strong` | The LM overrules clear audio and invents a plausible number |
| `wrong-codec` | Mu-law bytes read as linear PCM: noise |
| `lost-frames` | Dropped messages delete digits |
| `short-hangover` | The detector splits one digit in two |
| `no-reject` | The agent answers on a doubtful number: wrong record |
| `speaker-leak` | The caller was in training, and scores jump |

## d. Data and downloads

| Set | Use | Licence |
|---|---|---|
| `names.txt` (present) | Character LM | makemore, MIT repo |
| LibriSpeech dev-clean transcripts (present) | Word LM, split by speaker | CC BY 4.0 |
| P3 benchmark (present) | HMM voice detector | as listed in P3 |
| FSDD (present) | Capstone audio, one speaker held out at a time | CC BY-SA 4.0 |
| Speech Commands noise and digits (present) | Noise; optional extra training voices | CC BY 4.0 |
| Multilingual Spoken Words, Spanish | Real Spanish digits | CC BY 4.0 |
| Kokoro-82M ONNX weights, 3 Spanish voices | A Spanish caller and the agent's voice in the demo | Apache-2.0 |

### Spanish: real recordings exist, so TTS is not the only path

**Multilingual Spoken Words Corpus (MLCommons).** One-second Spanish words cut from Common Voice. Checked in its index: all ten digits, 27,212 clips, 6,479 speakers.

- The `dev` and `test` archives hold 5,450 digit clips and cost 1.65 GB to transfer. Only the digits are kept, a few tens of MB. I recommend these two.
- 735 speakers appear in both archives. I pool them and split again **by speaker**, 80/20.
- "Cero" is the rarest, about 230 clips.
- Limits: words were cut out of sentences by a machine, so some cuts will be bad. Few speakers have all ten digits, so a nine-digit Spanish string mixes voices. It is not a real caller and will be labelled so.
- Speaker codes are used only to split. Nobody is identified.

**Spanish TTS, dry runs only. Nothing was installed.**

| Option | Result |
|---|---|
| `kokoro==0.9.4` | Resolves: 42 new packages, no change to installed ones. Spanish needs espeak-ng, which comes as a pip wheel (`espeakng-loader==0.2.4`), so no system install |
| `piper-tts==1.9.2` | Resolves: 2 new packages. Voice cards: `davefx` CC0, `carlfm` public domain, `ald` Unlicense, `sharvard` CC BY 3.0, `daniela` CC BY-SA 4.0 |
| **Kokoro ONNX weights with the installed `onnxruntime`** | **No new package.** The ten digit words and a few fixed sentences are written as phonemes by hand. Every Spanish sound needed is in Kokoro's symbol list (checked) |

I recommend the third for P5. Voices: `ef_dora`, `em_alex`, `em_santa`. **Pin for P15:** `kokoro==0.9.4` with `hexgrad/Kokoro-82M` at `f3ff3571`. P5 uses the ONNX export of the same model, `onnx-community/Kokoro-82M-v1.0-ONNX` at `1939ad2a`. I have not run it yet. If the hand-written phonemes sound wrong, the demo stays in English and says so.

TTS digits are never used for training or for the headline. They are labelled synthetic and scored in their own row.

## e. Packages

**Nothing to install.** `hmmlearn` 0.3.3, `jiwer` 4.0.0 and `onnxruntime` are present.

## f. Case numbers and the tracker

**The number.** Nine digits: `YY O 00 SSS C`.

| Part | Meaning |
|---|---|
| `YY` | Season: 24, 25 or 26 |
| `O` | Office, 1 to 4 |
| `00` | Always zero |
| `SSS` | Case in that season |
| `C` | Check digit (Luhn) |

- It starts with 2, so it can never be an ITIN.
- **It can never be a Social Security number either.** Avoiding ITINs is not enough: most random nine-digit numbers that don't start with 9 could be somebody's SSN. SSNs never have 00 as digits 4 and 5, so the fixed 00 rules them out.
- One test checks both rules on every number the format can make (12,000).
- The spec's other strings (4 to 10 digits) use PIN rules and the 555-01xx fictional phone range. Nine-digit random strings get 00 in the same place.

**What the fixed part does to the score.** The format makes exact match easier, because the year and the 00 are predictable. So the report always shows three rows: audio only, audio with the LM, and audio with the LM and check digit. A uniform-random set is the control, where the LM should not help.

**The tracker.** SQLite, about 150 invented cases: number, invented name, status, date. The LM is trained on generated numbers that are not in the test calls.

**When to answer.** Reading out the wrong record is worse than asking again. The agent answers only if the check digit fits, the best number beats the second best by a margin, and the number is in the tracker. Otherwise it asks the caller to repeat. It reads the digits back first, and never says a name. The margin is set on dev calls. I report three rates: right record, asked again, **wrong record**. One call in five uses a number that is not in the tracker.

**The tracker is not used as a word list for decoding.** Matching to the nearest existing case would raise exact match, but it would also turn a stranger's number into somebody's record. I will measure it once and show it as a trap.

## g. Benchmark, fixed before the build

- 200 case numbers, 200 template strings, 200 uniform strings, each at 20, 10 and 5 dB.
- Each call uses one FSDD speaker, and the digit model was trained without that speaker. Six models in all.
- Pauses between digits: 150 to 400 ms. The caller speaks digit by digit. Connected speech is not covered, and the deck says so.
- LM weight, insertion penalty, hangover and margin are chosen on separate dev calls, then frozen.
- FSDD is not blind: P4 and the checks above have used it. The report says so. Spanish test speakers are scored once, at the end.
- Reported: digit error rate (WER on digits), exact match, wrong-record rate, per speaker and per SNR, with intervals that resample speakers and calls.

## h. Tests

| Criterion | Test | Risk |
|---|---|---|
| [E] Held-out perplexity: trigram ≤ bigram < unigram | `test_ngram.py` | Low |
| [V] Unsmoothed bigram gives infinite perplexity | `test_ngram.py` | Low |
| [V] 2^bits equals e^nats to 1e-9 | `test_info.py` | Low |
| [V] Temperature towards 0 is argmax | `test_ngram.py` | Low |
| [V] WER equals `jiwer` on 200 pairs, with printout | `test_wer.py`, plus one case over 100% | Low; counts can differ on ties, so the error total is what must match |
| [V] Forward equals brute force (1e-10), T ≤ 8 | `test_hmm.py` | Low |
| [V] Viterbi equals the brute-force best path | `test_hmm.py` | Low |
| [V] Gaussian HMM matches `hmmlearn` to 1e-6 | `test_hmm.py` | Low |
| [E] HMM detector: fewer spurious segments than P3 at equal or better F1, 5 to 10 dB | `test_hmm_vad.py` | **May xfail**: P3's detector was tuned on this benchmark |
| [E] Real-time factor under 0.5 | `test_capstone.py`, reads the saved run | Low |
| [E] LM lowers digit error at one or more SNRs | `test_capstone.py` | Low on case numbers |
| Per-stage latency and end-of-speech to result | `test_capstone.py`, table complete | Low |
| Brief: exact match on held-out speakers | `test_capstone.py`, no speaker leak, table complete | No pass mark is set |
| Brief: no number is an ITIN or SSN | `test_case_number.py`, all 12,000 | Low |

Also: streaming equals offline, base64 mu-law round trip, lookup is safe against SQL injection, every fault has its symptom, no test number is in LM training.

## i. The demo, about 4 minutes with sound

| Time | The user sees | The user hears |
|---|---|---|
| 0:00 | The customer's problem, and what the agent can't do (check the IRS) | |
| 0:20 | One Twilio message: JSON, base64, 160 bytes, 20 ms | |
| 0:40 | A call streams in; each digit appears with its probability | A held-out caller reads a number |
| 1:20 | Audio only against LM and check digit: one digit is repaired | |
| 2:00 | The tracker's answer, for example "sent on 3 Feb, no letter yet" | |
| 2:20 | A noisy call: the agent asks again instead of guessing | The noisy call |
| 3:00 | Latency by stage | |
| 3:20 | Scores: digit error, exact match, wrong record | |
| 3:40 | A Spanish number, marked synthetic | Kokoro voice, if it works |

## j. Deck outline

`tours/p05.html`, about 23 slides.

| # | Slide | Widget |
|---|---|---|
| 1 to 3 | Title "One wrong digit is the wrong person"; watch it run; where it fits | |
| 4 | Digit accuracy to the power of nine | Slider |
| 5 | Count pairs, get a language model | Pick a letter, see what follows |
| 6 | Smoothing | k slider, infinite perplexity at 0 |
| 7 | Perplexity and bits | Same number, two units |
| 8 | Sampling | Temperature slider |
| 9 | Edit distance | Type two strings, see the table |
| 10 | Hidden states | Toy HMM |
| 11 | Forward | Step through the table |
| 12 | Viterbi against forward | Best path |
| 13 | Why logs | Sequence length slider |
| 14 | HMM voice detector | Stay-probability slider |
| 15 | A Twilio frame | Decode one |
| 16 | The pipeline and its clock | |
| 17 | Audio plus LM | LM weight slider on real calls |
| 18 | The number format and check digit | Change a digit, see it fail |
| 19 | Results | Pick set and SNR |
| 20 | Answer or ask again | Margin slider: wrong record against repeats |
| 21 | Spanish | Real clips and synthetic, apart |
| 22 | Break it, files, defend aloud | Reveal questions |
| 23 | Quick check | Seven questions |

## k. Compute, risks, questions, build order

**Compute**

| Command | Estimate |
|---|---|
| LM, WER, HMM checks | Seconds each |
| HMM voice detector on P3's benchmark | Under 1 min |
| Phone-line features and six digit models (checked: 4 s features; about 1 s per small fit) | Under 1 min |
| `bench`, all sets and SNRs, about 2.5 h of audio | 3 to 6 min in one process; `--workers 4` for less |
| Spanish fetch | 1.65 GB, 140 MB of it already fetched for the check |
| `latency` | About 2 min, in a quiet window |

Only `latency` claims the window. Before each multi-process step I check the lock again.

**Risks**

1. Exact match may stay low for weak speakers. It is reported as measured, per speaker.
2. Six FSDD speakers is a tiny sample.
3. A missed or split digit breaks a nine-digit number. The decoder allows insertions, but not deletions: a short string means "please repeat".
4. Spanish cuts may be poor. If so, I report that and keep the English core.

**Questions**

1. **Number format.** OK with `YY O 00 SSS C`, to rule out SSNs as well as ITINs?
2. **Spanish.** OK to transfer 1.65 GB of the CC BY 4.0 corpus for real Spanish digits, with synthetic digits only in the demo and their own row?
3. **Kokoro.** OK to use the ONNX weights with no new package here, and pin `kokoro==0.9.4` for P15?
4. **Extra voices.** Default: the headline model trains on FSDD only, as in P4. A second row adds Speech Commands digits. OK?
5. **Asking again.** OK to report wrong-record rate beside exact match, and to keep the tracker out of the decoder?

**Build order**

1. `info`, `ngram`, `wer`, `hmm`, with parity tests.
2. HMM voice detector.
3. Case numbers and tracker.
4. Twilio frames, digit models, pipeline, decoder.
5. Dev calls, then freeze the settings, then the benchmark.
6. Spanish: fetch, train, score once.
7. Latency in a quiet window.
8. Faults, demo, report, README, `NOTICE.md`.
9. Deck. Then push, open the PR and send the finish report.
