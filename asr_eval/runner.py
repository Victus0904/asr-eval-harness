"""The runner: config in, results folder out.

For each model in the config it transcribes every sample, scores it, and
writes one JSON line per sample. Each run gets its own folder:

    results/<timestamp>_<run_name>/
        config.yaml          exact config used
        environment.json     Python, package versions, git commit
        predictions/<model>.jsonl   one row per sample: reference, output, scores
        summary.json         corpus-level metrics per model
        report.md            human-readable report

Saving raw outputs (not just the final numbers) lets you re-score later and
read the actual mistakes.
"""

from __future__ import annotations

import json
import platform
import re
import subprocess
import sys
import time
from datetime import datetime
from importlib import metadata
from pathlib import Path

import yaml

from . import data, metrics, report
from .models import build_model
from .normalize import get_normalizer


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key in ("dataset", "models"):
        if key not in cfg:
            raise ValueError(f"config is missing '{key}'")
    if "manifest" not in cfg["dataset"]:
        raise ValueError("config dataset needs a 'manifest' path")
    names = [m.get("name", m["type"]) for m in cfg["models"]]
    if len(names) != len(set(names)):
        raise ValueError("model names in a config must be unique")
    cfg.setdefault("run_name", Path(path).stem)
    cfg.setdefault("output_dir", "results")
    cfg.setdefault("seed", 0)
    cfg.setdefault("normalizer", "basic")
    return cfg


def environment_info() -> dict:
    def version(pkg):
        try:
            return metadata.version(pkg)
        except metadata.PackageNotFoundError:
            return None

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
            cwd=Path(__file__).parent, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "harness_git_commit": commit,
        "packages": {p: version(p) for p in ("asr-eval", "numpy", "jiwer", "torch", "transformers")},
    }


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)


def _done_ids(pred_file: Path) -> set[str]:
    if not pred_file.exists():
        return set()
    with pred_file.open(encoding="utf-8") as f:
        return {json.loads(line)["id"] for line in f if line.strip()}


def run(config_path: str | Path, resume: str | Path | None = None, log=print) -> Path:
    cfg = load_config(config_path)
    normalize = get_normalizer(cfg["normalizer"])
    ds = cfg["dataset"]
    samples = data.load_manifest(ds["manifest"], limit=ds.get("limit"), seed=cfg["seed"])
    log(f"dataset: {len(samples)} samples from {ds['manifest']}")

    if resume:
        run_dir = Path(resume)
        saved = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
        if saved != cfg:
            raise ValueError("config differs from the one saved in the run being resumed")
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        run_dir = Path(cfg["output_dir"]) / f"{stamp}_{_safe(cfg['run_name'])}"
        (run_dir / "predictions").mkdir(parents=True)
        (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        (run_dir / "environment.json").write_text(json.dumps(environment_info(), indent=2))
    log(f"run folder: {run_dir}")

    for spec in cfg["models"]:
        name = spec.get("name", spec["type"])
        pred_file = run_dir / "predictions" / f"{_safe(name)}.jsonl"
        done = _done_ids(pred_file)
        todo = [s for s in samples if s.id not in done]
        if not todo:
            log(f"[{name}] already complete")
            continue

        log(f"[{name}] loading model")
        model = build_model(spec)
        log(f"[{name}] transcribing {len(todo)} samples")
        with pred_file.open("a", encoding="utf-8") as out:
            for i, sample in enumerate(todo, 1):
                audio = data.load_audio(sample.audio_path)
                row = {
                    "id": sample.id,
                    "meta": sample.meta,
                    "audio_seconds": len(audio) / data.TARGET_SR,
                    "reference": sample.reference,
                }
                start = time.perf_counter()
                try:
                    hyp = model.transcribe(audio, data.TARGET_SR)
                    row["seconds"] = time.perf_counter() - start
                    row["hypothesis"] = hyp
                    row["ref_norm"] = normalize(sample.reference)
                    row["hyp_norm"] = normalize(hyp)
                    row.update(metrics.utterance_scores(row["ref_norm"], row["hyp_norm"]))
                except Exception as e:  # record the failure and keep going
                    row["seconds"] = time.perf_counter() - start
                    row["error"] = f"{type(e).__name__}: {e}"
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()  # so a crash loses at most one sample
                if i % 25 == 0 or i == len(todo):
                    log(f"[{name}] {i}/{len(todo)}")

    summary = summarize(run_dir, cfg)
    report.write_report(run_dir, cfg, summary)
    log(f"report: {run_dir / 'report.md'}")
    return run_dir


def load_predictions(run_dir: Path, model_name: str) -> list[dict]:
    pred_file = Path(run_dir) / "predictions" / f"{_safe(model_name)}.jsonl"
    with pred_file.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def summarize(run_dir: Path, cfg: dict) -> dict:
    summary = {"run_name": cfg["run_name"], "normalizer": cfg["normalizer"], "models": {}}
    for spec in cfg["models"]:
        name = spec.get("name", spec["type"])
        rows = load_predictions(run_dir, name)
        ok = [r for r in rows if "error" not in r]
        summary["models"][name] = {**metrics.corpus_scores(ok), "failures": len(rows) - len(ok)}
    (Path(run_dir) / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
