import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from asr_eval import data, metrics
from asr_eval.models import ASRModel, build_model, register
from asr_eval.normalize import basic
from asr_eval.runner import load_predictions, run
from asr_eval.toy import make_toy_dataset

ROOT = Path(__file__).resolve().parents[1]


# ---------- normalization ----------

def test_basic_normalizer():
    assert basic("Mr. Smith paid $20!") == "mr smith paid 20"
    assert basic("It's  the  END.") == "it's the end"
    assert basic("\u2018quoted\u2019 words") == "quoted words"
    assert basic("CAF\u00c9") == "caf\u00e9"


# ---------- metrics ----------

def test_utterance_scores_counts_each_error_type():
    s = metrics.utterance_scores("the cat sat on the mat", "the cat sit on mat")
    assert (s["substitutions"], s["deletions"], s["insertions"]) == (1, 1, 0)
    assert s["ref_words"] == 6
    assert s["wer"] == pytest.approx(2 / 6)

    s = metrics.utterance_scores("good morning", "good morning everyone")
    assert (s["substitutions"], s["deletions"], s["insertions"]) == (0, 0, 1)
    assert s["wer"] == pytest.approx(1 / 2)  # WER can exceed what you'd expect: insertions count too


def test_empty_hypothesis_is_all_deletions():
    s = metrics.utterance_scores("hello world", "")
    assert s["deletions"] == 2 and s["wer"] == 1.0


def test_empty_reference_rejected():
    with pytest.raises(ValueError):
        metrics.utterance_scores("", "anything")


def test_corpus_wer_is_weighted_by_words_not_averaged():
    rows = []
    for ref, hyp in [("a", "b"), ("one two three four five six seven eight nine ten",
                                  "one two three four five six seven eight nine ten")]:
        rows.append({**metrics.utterance_scores(ref, hyp), "seconds": 1.0, "audio_seconds": 2.0})
    s = metrics.corpus_scores(rows)
    assert s["wer"] == pytest.approx(1 / 11)  # mean of per-utterance WER would be 0.5
    assert s["rtf"] == pytest.approx(0.5)


# ---------- data ----------

def test_load_audio_resamples_and_downmixes(tmp_path):
    stereo = np.zeros((22_050, 2), dtype=np.float32)
    sf.write(tmp_path / "x.wav", stereo, 22_050)
    audio = data.load_audio(tmp_path / "x.wav")
    assert audio.ndim == 1 and len(audio) == 16_000 and audio.dtype == np.float32


def test_manifest_subset_is_reproducible(tmp_path):
    manifest = make_toy_dataset(tmp_path)
    a = [s.id for s in data.load_manifest(manifest, limit=3, seed=1)]
    b = [s.id for s in data.load_manifest(manifest, limit=3, seed=1)]
    assert a == b and len(a) == 3


def test_manifest_rejects_duplicate_ids(tmp_path):
    row = json.dumps({"id": "x", "audio": "a.wav", "text": "t"})
    (tmp_path / "m.jsonl").write_text(row + "\n" + row + "\n")
    with pytest.raises(ValueError):
        data.load_manifest(tmp_path / "m.jsonl")


# ---------- runner (end to end with fake models) ----------

def _write_config(tmp_path, models):
    import yaml
    manifest = make_toy_dataset(tmp_path / "toy")
    cfg = {"run_name": "t", "output_dir": str(tmp_path / "results"), "normalizer": "basic",
           "dataset": {"manifest": str(manifest)}, "models": models}
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_end_to_end_run(tmp_path):
    cfg = _write_config(tmp_path, [{"name": "cat", "type": "constant", "text": "The cat sat on the mat."}])
    run_dir = run(cfg, log=lambda *a: None)
    rows = load_predictions(run_dir, "cat")
    assert len(rows) == 5
    assert next(r for r in rows if r["id"] == "toy0")["wer"] == 0.0
    summary = json.loads((run_dir / "summary.json").read_text())
    assert 0 < summary["models"]["cat"]["wer"] < 1.5
    assert (run_dir / "report.md").exists() and (run_dir / "environment.json").exists()


@register("test_flaky")
class FlakyModel(ASRModel):
    calls = 0

    def transcribe(self, audio, sample_rate):
        FlakyModel.calls += 1
        if FlakyModel.calls == 2:
            raise RuntimeError("boom")
        return "hello"


def test_failures_are_recorded_and_resume_skips_done(tmp_path):
    cfg = _write_config(tmp_path, [{"name": "flaky", "type": "test_flaky"}])
    FlakyModel.calls = 0
    run_dir = run(cfg, log=lambda *a: None)
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["models"]["flaky"]["failures"] == 1
    assert summary["models"]["flaky"]["utterances"] == 4

    calls_before = FlakyModel.calls
    run(cfg, resume=run_dir, log=lambda *a: None)
    assert FlakyModel.calls == calls_before  # nothing re-transcribed


def test_unknown_model_type():
    with pytest.raises(ValueError):
        build_model({"type": "does-not-exist"})


# ---------- LibriSpeech manifest builder ----------

def test_librispeech_manifest_builder(tmp_path):
    spec = importlib.util.spec_from_file_location("prep", ROOT / "scripts" / "prepare_librispeech.py")
    prep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prep)

    chapter = tmp_path / "LibriSpeech" / "test-clean" / "1089" / "134686"
    chapter.mkdir(parents=True)
    (chapter / "1089-134686.trans.txt").write_text(
        "1089-134686-0000 HE HOPED THERE WOULD BE STEW\n1089-134686-0001 STUFF IT INTO YOU\n")
    for utt in ("1089-134686-0000", "1089-134686-0001"):
        sf.write(chapter / f"{utt}.flac", np.zeros(1600, dtype=np.float32), 16_000)

    manifest = tmp_path / "manifest.jsonl"
    assert prep.build_manifest(tmp_path / "LibriSpeech" / "test-clean", manifest) == 2
    samples = data.load_manifest(manifest)
    assert samples[0].reference == "HE HOPED THERE WOULD BE STEW"
    assert samples[0].audio_path.exists() and samples[0].meta["speaker"] == "1089"
