# Numerito

Reads a case number off a phone call and answers the status question from the firm's own records.

P5 of a 20-build voice AI portfolio: **Sequence Probability**. Written with Claude Code; `CLAUDE.md` holds the rules the agent follows.

**Customer:** Spanish-language tax prep firms filing 50-200+ ITIN (W-7) applications a season.

**The problem, in their words** (paraphrased from research notes): "Clients call us over and over about their ITIN, and the IRS line is the only way to check it."

**Status:** Built. It is not ready for real callers: it asks people to repeat too often. Read "What this does not show" first.

## What it does

It builds language models, edit distance and hidden Markov models from scratch. Then it uses them on one job. A caller reads a nine-digit case number down a phone line. The agent finds the digits, uses the number's own pattern and check digit to repair mistakes, and looks up the case. If two numbers are too close, it asks again.

## Results

Whole numbers fully right, for callers the digit model never heard. 200 numbers, each at three noise levels.

| Line noise | Sound alone | + language model | + check digit | Digit errors, full system |
|---|---|---|---|---|
| 20 dB | 12.0% | 33.0% | **65.5%** | 10.8% |
| 10 dB | 3.5% | 10.5% | **37.0%** | 22.6% |
| 5 dB | 0.5% | 3.0% | **15.0%** | 35.8% |

What the caller gets:

| Line noise | Right record | Correctly not on file | Asked again | Wrong record |
|---|---|---|---|---|
| 20 dB | 30.5% | 8.0% | 61.0% | 0.5% |
| 10 dB | 13.0% | 4.0% | 81.5% | 1.5% |
| 5 dB | 3.5% | 1.0% | 94.0% | 1.5% |

- **The tempting shortcut fails.** Opening the most similar case instead of asking again gives the right record in 18.3% of calls, up from 15.7%. It also opens a wrong record in 81.7%, up from 1.2%.
- **More voices.** With 5,000 Speech Commands digits added to training, the full system gets 76.0% of numbers right at 20 dB, 56.0% at 10 dB and 28.5% at 5 dB.
- **Speed.** One second of audio takes 12 ms of computing. From end of speech to the answer takes about 810 ms, and 800 ms of that is waiting to be sure the caller has finished. Timed on a shared machine.
- **Spanish, one digit at a time.** A second model gets 86.4% of real Spanish digits right at 20 dB, on 639 people it never heard.

All tables, ranges and plots: `REPORT.md`.

## What this does not show

- It **can't check IRS status**. It reads the firm's own notes, and here those are invented.
- The callers in the main results speak **English**. No Spanish caller has read a whole number to it.
- There are six callers, so the ranges are wide. We chose the digit features using recordings of all six, so the scores are slightly flattering.
- Callers say one digit at a time, with pauses. Running digits together, or saying "twenty-six", is not covered.
- Half of all possible case numbers are on file in the test. That is harsher than a real office.
- The hidden Markov voice detector raises fewer false alarms than P3's, but its frame F1 is lower. The spec wanted both, so that test is an expected failure. The agent uses P3's detector.
- The customer problem has no source. A model wrote the research note.
- Not built, from the stretch goals: Whisper, CTC rescoring, Baum-Welch and a real WebSocket server.

## The case number

`YY O 00 SSS C`: season, office, two fixed zeros, case, check digit. It starts with 2, so it can't be an ITIN. Digits 4 and 5 are always 00, which no Social Security number has. A test checks all 12,000 numbers. The commands refuse any number that could be a real ITIN or SSN.

## Run it

From this folder:

```
./vl -m p05_seqprob demo                        # the guided call; add --no-play for no sound
./vl -m p05_seqprob read --speaker george --snr 5
./vl -m p05_seqprob read --inject no-reject     # break it on purpose
./vl -m p05_seqprob lm --data names --smoothing none
./vl -m p05_seqprob trap                        # the nearest-case shortcut
./vl -m p05_seqprob faults                      # eight planted mistakes
./vl -m p05_seqprob report                      # rebuild REPORT.md
./vl -m pytest p05_seqprob -q
```

To get the Spanish digits and the synthetic voice, run `./vl -m p05_seqprob spanish --fetch`. It moves about 2 GB and keeps about 370 MB. Add `--dry-run` to see the list first.

The slowest commands are `tune --workers 4` (7 min) and `bench --workers 4` (6 min), each timed once on a shared, busy machine. You don't need either one to run the demo: their results are saved in `p05_seqprob/outputs/`.

It imports P1 (phone codec), P2 (features), P3 (voice detector) and P4 (digit network). `./vl` runs the shared environment of the study-track workspace on 8 of the 16 cores at low priority. Outside that workspace, use any Python 3.12 environment with numpy, scipy, matplotlib, soundfile, onnxruntime, torch (CPU), jiwer and hmmlearn. This build installed nothing new.

**For P15:** the candidate voice pin is `kokoro==0.9.4` with `hexgrad/Kokoro-82M` at `f3ff3571`. P15 makes the final call, because it would bring in 42 packages.

## Read more

- `REPORT.md`: every table and plot, and a two-minute walkthrough script. The recording is for the owner to make.
- `PLAN.md`: the plan this build followed.
- `docs/BRIEF.md`: the customer brief. `docs/SPEC.md`: the roadmap spec.
- Deck: `../../study-track/tours/p05.html`

## Licence

Code and docs: MIT (see `LICENSE`). Third-party data and anything derived from it keep their own licences, listed in `NOTICE.md`.

## Contributing

Commits and pull requests follow `~/Desktop/code/GITHUB-WORKFLOW.md`. Read it before any git or GitHub command.
