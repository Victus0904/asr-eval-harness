# asr-eval-harness

A small, readable evaluation harness for speech recognition (ASR) models.
It runs one or more models over a fixed test set, scores every output, and
writes a reproducible results folder with a report.

The code is deliberately short. Each file is a single idea and explains it at
the top, so the harness doubles as a way to learn how evaluation works.

## What it does

```
config.yaml ──> load dataset (manifest) ──> for each model: transcribe every sample
                                                  │
                                normalize text ──> score (WER, CER, error types, RTF)
                                                  │
                     results/<timestamp>_<run_name>/  (outputs, summary, report)
```

- **Datasets** are JSONL manifests: one line per sample with `id`, `audio` and `text`.
- **Models** sit behind one interface: `transcribe(audio, sample_rate) -> str`.
  Any Hugging Face ASR checkpoint (Whisper, wav2vec2, ...) works through `hf_pipeline`.
- **Metrics**: corpus-level WER and CER, WER split into substitutions, deletions
  and insertions, and real-time factor.
- **Reproducibility**: each run saves the exact config, package versions and git
  commit next to the raw outputs.
- **Resumable**: outputs are written as they are produced, so `--resume` picks
  up an interrupted run without redoing finished samples.
- **Failures are recorded, not fatal**: a sample that raises an error is logged
  and counted, and the run continues.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Smoke test with synthetic audio and fake models (no downloads):

```bash
asr-eval toy-data data/toy
asr-eval run configs/smoke.yaml
```

Real models on LibriSpeech test-clean (downloads about 350 MB of audio plus model weights):

```bash
pip install -e ".[hf]"
python scripts/prepare_librispeech.py --subset test-clean
asr-eval run configs/librispeech_baseline.yaml
```

The report is written to `results/<timestamp>_<run_name>/report.md`.

## Results folder

```
results/20260101-120000_librispeech-baseline/
  config.yaml              exact config used
  environment.json         Python, platform, package versions, git commit
  predictions/<model>.jsonl  per sample: reference, output, normalized texts, error counts, timing
  summary.json             corpus-level metrics per model
  report.md                results table and each model's worst utterances
```

Rebuild the summary and report from saved predictions (for example after changing
the report code) with `asr-eval report results/<run>`.

## Config

```yaml
run_name: my-run
output_dir: results
seed: 0                 # fixes the random subset
normalizer: basic       # "basic" or "none"

dataset:
  manifest: data/librispeech/test-clean/manifest.jsonl
  limit: 200            # random subset size; null for everything

models:
  - name: whisper-tiny
    type: hf_pipeline
    model_id: openai/whisper-tiny
    revision: null      # pin a commit hash for exact reproducibility
    device: cpu         # cuda:0 / mps
    generate_kwargs: {language: en, task: transcribe}
```

## Adding things

**A dataset**: write a script that produces a manifest
(see `scripts/prepare_librispeech.py`). Audio paths are relative to the manifest file.

```json
{"id": "utt1", "audio": "audio/utt1.wav", "text": "reference transcript", "meta": {"speaker": "s1"}}
```

**A model type**: subclass `ASRModel` in `asr_eval/models/`, decorate it with
`@register("my_type")`, import it in `asr_eval/models/__init__.py`, then use
`type: my_type` in a config.

**A normalizer**: add a function to `NORMALIZERS` in `asr_eval/normalize.py`.

## Things to know when reading results

- **Normalization changes WER a lot.** `basic` lowercases and strips punctuation,
  but does not turn "20" into "twenty" or "Mr." into "mister". Compare models
  only under the same normalizer.
- **Corpus WER is not the average of per-utterance WER.** It is total errors over
  total reference words, so long utterances count more.
- **WER can exceed 100%** because insertions are counted.
- **wav2vec2-base-960h was fine-tuned on LibriSpeech**, so LibriSpeech flatters it.
  Testing models on data like what they were trained on is a common way to
  overstate quality.
- **RTF includes the first call**, which is slower (model warm-up).
- **Small test sets are noisy.** A difference of a fraction of a percent on 200
  utterances may not be real.

## Layout

```
asr_eval/
  cli.py          command line entry point
  runner.py       config -> run folder (the main loop)
  data.py         manifests and audio loading
  normalize.py    text normalizers
  metrics.py      WER, CER, error types, RTF
  report.py       Markdown report
  toy.py          synthetic dataset for testing
  models/         model interface and adapters
configs/          example run configs
scripts/          dataset preparation
tests/            unit and end-to-end tests
```
