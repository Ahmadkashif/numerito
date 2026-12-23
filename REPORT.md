# Report: P5 Sequence Probability (Numerito)

This file is written by `./vl -m p05_seqprob report` from the saved results in `p05_seqprob/outputs/`.

## The answer

On a line with 20 dB of signal over noise, from callers the model never heard, the full system gets all nine digits right in **65.5%** of calls. Audio alone manages 12.0%. At 5 dB the full system gets 15.0%.

The agent opened somebody else's record in 0.5% to 1.5% of calls, depending on the noise. It pays for that by asking again: 61.0% of calls at 20 dB and 94.0% at 5 dB. That is too often for a real phone line. The weak part is the digit model, which learned from only five English speakers.

## Digits and whole numbers

| Numbers | SNR | System | Digit errors | 95% range | Whole number right | 95% range |
|---|---|---|---|---|---|---|
| cases | 20 dB | audio only | 22.6% | 19% to 26% | 12.0% | 5% to 21% |
| cases | 20 dB | audio + LM | 12.9% | 10% to 16% | 33.0% | 23% to 44% |
| cases | 20 dB | audio + LM + check digit | 10.8% | 7% to 15% | 65.5% | 54% to 77% |
| cases | 10 dB | audio only | 36.4% | 27% to 45% | 3.5% | 0% to 8% |
| cases | 10 dB | audio + LM | 22.7% | 17% to 28% | 10.5% | 5% to 17% |
| cases | 10 dB | audio + LM + check digit | 22.6% | 17% to 29% | 37.0% | 25% to 49% |
| cases | 5 dB | audio only | 49.9% | 40% to 60% | 0.5% | 0% to 2% |
| cases | 5 dB | audio + LM | 33.8% | 26% to 43% | 3.0% | 0% to 6% |
| cases | 5 dB | audio + LM + check digit | 35.8% | 27% to 46% | 15.0% | 7% to 24% |

200 numbers, each read at three noise levels, by six callers in turn. Ranges come from redrawing callers, then calls. With six callers they are wide, and rightly so.

![Whole numbers right](p05_seqprob/outputs/exact_match.png)

### By caller

| Caller | 20 dB, audio only | 20 dB, full | 10 dB, full | 5 dB, full |
|---|---|---|---|---|
| george | 9% | 47% | 18% | 3% |
| jackson | 12% | 68% | 56% | 18% |
| lucas | 12% | 88% | 42% | 27% |
| nicolas | 0% | 58% | 30% | 12% |
| theo | 30% | 70% | 33% | 6% |
| yweweler | 9% | 64% | 42% | 24% |

### What the caller gets

| SNR | Right record | Asked again | Wrong record | Correctly not on file |
|---|---|---|---|---|
| 20 dB | 30.5% | 61.0% | 0.5% | 8.0% |
| 10 dB | 13.0% | 81.5% | 1.5% | 4.0% |
| 5 dB | 3.5% | 94.0% | 1.5% | 1.0% |

One caller in five gives a number that isn't on file. Half of all possible case numbers are on file, which is harsher than a real office: a wrong guess lands on somebody's record half the time.

![Asking again](p05_seqprob/outputs/ask_again.png)

### The tempting shortcut

An agent that opens the most similar case instead of asking again gets the right record in 18.3% of calls, against 15.7%. It also opens a wrong record in 81.7% of calls, against 1.2%. When the number isn't on file, it opens a stranger's record 100.0% of the time.

### Does the language model help, and only where it should?

| Numbers | SNR | System | Digit errors | 95% range | Whole number right | 95% range |
|---|---|---|---|---|---|---|
| templates | 20 dB | audio only | 23.9% | 19% to 29% | 25.5% | 17% to 34% |
| templates | 20 dB | audio + LM | 9.4% | 7% to 13% | 59.0% | 49% to 69% |
| templates | 10 dB | audio only | 36.0% | 29% to 44% | 14.0% | 6% to 22% |
| templates | 10 dB | audio + LM | 19.3% | 11% to 30% | 43.0% | 29% to 55% |
| templates | 5 dB | audio only | 48.9% | 41% to 57% | 6.5% | 2% to 12% |
| templates | 5 dB | audio + LM | 30.9% | 18% to 45% | 25.0% | 14% to 38% |
| uniform | 20 dB | audio only | 25.8% | 21% to 31% | 25.0% | 17% to 33% |
| uniform | 20 dB | audio + LM | 25.2% | 20% to 30% | 24.5% | 17% to 32% |
| uniform | 10 dB | audio only | 41.4% | 34% to 48% | 6.0% | 2% to 12% |
| uniform | 10 dB | audio + LM | 40.8% | 34% to 47% | 5.5% | 1% to 10% |
| uniform | 5 dB | audio only | 55.4% | 47% to 62% | 2.5% | 0% to 5% |
| uniform | 5 dB | audio + LM | 54.3% | 46% to 62% | 3.5% | 0% to 8% |

"Templates" are PINs, dates and fictional 555-01xx phone numbers. "Uniform" has no pattern, so any gain there comes only from knowing how long a number can be and from dropping stray sounds.

![Language model weight](p05_seqprob/outputs/lm_weight.png)

### More voices in training

The same calls, with 5,000 Speech Commands digits added to the training set:

| Numbers | SNR | System | Digit errors | 95% range | Whole number right | 95% range |
|---|---|---|---|---|---|---|
| cases | 20 dB | audio only | 20.5% | 14% to 27% | 18.5% | 6% to 33% |
| cases | 20 dB | audio + LM | 10.6% | 7% to 14% | 41.0% | 25% to 59% |
| cases | 20 dB | audio + LM + check digit | 7.5% | 3% to 12% | 76.0% | 62% to 88% |
| cases | 10 dB | audio only | 28.6% | 23% to 35% | 9.0% | 2% to 17% |
| cases | 10 dB | audio + LM | 17.4% | 12% to 23% | 23.5% | 14% to 34% |
| cases | 10 dB | audio + LM + check digit | 15.7% | 9% to 23% | 56.0% | 41% to 71% |
| cases | 5 dB | audio only | 40.6% | 31% to 50% | 3.5% | 0% to 8% |
| cases | 5 dB | audio + LM | 27.5% | 20% to 36% | 10.0% | 4% to 17% |
| cases | 5 dB | audio + LM + check digit | 27.6% | 19% to 37% | 28.5% | 15% to 43% |

## Speed

| Stage | Uses per call | Median ms | 95th percentile ms |
|---|---|---|---|
| decode | 410 | 0.019 | 0.033 |
| detect | 410 | 0.071 | 0.123 |
| name | 9 | 0.867 | 4.499 |
| search | 1 | 8.145 | 20.488 |
| look up | 1 | 0.007 | 0.056 |

Real-time factor 0.012: one second of audio takes 12 ms of computing. From the end of speech to the answer takes about 810 ms. Of that, 800 ms is waiting to be sure the caller has finished. Measured on 60 calls on one core of a shared machine (cores 0 to 7 were 98% busy before the run).

## Spanish

| Line noise | Digits right |
|---|---|
| none | 87.5% |
| 20 dB | 86.4% |
| 10 dB | 81.3% |
| 5 dB | 73.9% |

These are 5450 real recordings of the ten digits from 3198 people (Multilingual Spoken Words Corpus). 639 people are only in the test. A machine cut the words out of read sentences, so some cuts are bad. Always guessing the most common digit scores 22.9%. The English model scores 14.4% on the same clips.

This is one digit at a time. **No Spanish caller has read a whole number to this agent.** Synthetic voices are scored apart and used nowhere else: ef_dora 9 of 10, em_alex 9 of 10, em_santa 8 of 10.

## The voice detector as a hidden Markov model

| SNR | Detector | Frame F1 | False alarms | Missed words of 487 |
|---|---|---|---|---|
| 20 dB | P3 (timers) | 0.752 | 59 | 0 |
| 20 dB | HMM | 0.712 | 21 | 0 |
| 10 dB | P3 (timers) | 0.713 | 63 | 0 |
| 10 dB | HMM | 0.649 | 27 | 0 |
| 5 dB | P3 (timers) | 0.689 | 67 | 0 |
| 5 dB | HMM | 0.603 | 28 | 1 |
| 0 dB | P3 (timers) | 0.622 | 70 | 30 |
| 0 dB | HMM | 0.483 | 30 | 128 |

The HMM raises fewer false alarms than P3 at every noise level, but its frame F1 is lower. The spec asked for both, so that test is marked xfail. The likely reason: it has one Gaussian for speech at every loudness, so quiet word edges look like silence. Its settings came from the dev clips. The test clips were scored twice, once before and once after that choice.

## Language models

| Text | Model | Perplexity | Bits per symbol |
|---|---|---|---|
| names | 1-gram | 16.71 | 4.06 |
| names | 2-gram | 11.61 | 3.54 |
| names | 3-gram | 9.27 | 3.21 |
| names | 4-gram | 8.09 | 3.02 |
| librispeech | 1-gram | 206.06 | 7.69 |
| librispeech | 2-gram | 149.36 | 7.22 |
| librispeech | 3-gram | 147.37 | 7.20 |
| cases | 1-gram | 32.22 | 5.01 |
| cases | 2-gram | 3.23 | 1.69 |
| cases | 3-gram | 3.26 | 1.70 |

For case numbers, a trigram is no better than a bigram: given its place, a digit depends on almost nothing before it. The check digit does depend on all eight others, which no short n-gram can see. That is why it's checked separately.

## How it was kept honest

- Six digit models, one per caller, each trained without that caller.
- Detector settings, language model weight, penalties and the margin were chosen on dev calls, then frozen (`settings.json`). Dev and test calls use different recordings, different halves of the noise files and different numbers. They do share the six voices.
- The digit features were chosen by leave-one-caller-out accuracy on all FSDD recordings, including those later used in test calls. So the headline is slightly flattering.
- The language model never saw a test number.
- Digits are spoken one at a time with 150 to 400 ms pauses. People who run digits together, or say "twenty-six", are not covered.

## Two-minute walkthrough (for the owner to record)

1. "A tax firm's clients keep calling about their case. My agent reads a nine-digit number off a phone line and looks it up."
2. "Twilio sends 50 small messages a second. I decode them, find speech, and score each digit. On audio alone, all nine are right in 12% of calls at 20 dB."
3. "But the number has structure. A small language model knows which digit belongs at each place, and a check digit catches slips. That takes it to 66%."
4. "I designed the number so it can never be a real tax ID. Digits four and five are always zero, and no Social Security number has that."
5. "The metric I care about most is the wrong-record rate. If two numbers are close, it asks again. Opening the most similar case looks better on accuracy, but it reads out the wrong person's record in 82% of calls."
6. "What's weak: five training voices, English digits in the calls, and it asks again too often. The next step is more voices, starting with Spanish."
