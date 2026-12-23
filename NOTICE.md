# Third-party material

The code and docs in this repo are MIT-licensed (see `LICENSE`). Datasets and models are downloaded at build time and are never committed. No audio is committed here.

## Files derived from datasets

These files in `p05_seqprob/outputs/` hold scores, counts and printouts computed from the sources below. They keep the licence of their source.

| Files | Source | Licence |
|---|---|---|
| `calls.json`, `calls_extra.json`, `bench*`, `settings.json`, `latency*`, `trap*`, `faults*`, `demo.txt`, `exact_match.png`, `lm_weight.png`, `ask_again.png` | Free Spoken Digit Dataset (FSDD), Zohar Jackson and others, https://github.com/Jakobovski/free-spoken-digit-dataset | CC BY-SA 4.0 |
| `bench_extra*` (training only) | Speech Commands v0.02, Pete Warden, Google, https://arxiv.org/abs/1804.03209 | CC BY 4.0 |
| `lm_librispeech*`, `hmm_vad*` | LibriSpeech, Vassil Panayotov and others, https://www.openslr.org/12 | CC BY 4.0 |
| `lm_names*`, `sample.txt` | `names.txt` from makemore, Andrej Karpathy, https://github.com/karpathy/makemore, drawn from US Social Security Administration baby-name lists | MIT |
| `spanish*` | Multilingual Spoken Words Corpus (MSWC), MLCommons, https://mlcommons.org/datasets/multilingual-spoken-words/, built from Mozilla Common Voice | CC BY 4.0 |

The calls and the voice-detector test also mix in the `_background_noise_` recordings of Speech Commands (CC BY 4.0). No ESC-50 audio is used in this build.

No speaker codes from MSWC or Common Voice are stored in this repo. Common Voice asks its users not to try to identify the people who recorded it. Please respect that.

## Models used, not committed

- Kokoro-82M (hexgrad, Apache-2.0), as ONNX weights from `onnx-community/Kokoro-82M-v1.0-ONNX`. It makes the synthetic Spanish digits and three phrases.

## In the deck, outside this repo

The deck's call clips come from FSDD (CC BY-SA 4.0), mixed with Speech Commands background noise (CC BY 4.0). Its real Spanish clips come from MSWC (CC BY 4.0), resampled to 8 kHz.

## Telemetry in onnxruntime

The shared environment has onnxruntime 1.31.1, which includes a client for Microsoft's telemetry collector and keeps a device ID and an event queue in `~/.cache/Microsoft/DeveloperTools/.onnxruntime/`. `./vl` sets `ORT_DISABLE_TELEMETRY=1`, so any run here that loads onnxruntime, directly or through another library, leaves it off. In a test with a fresh cache folder, that setting stopped it writing either file. Runs made before 24 December 2026 did not have it set.
