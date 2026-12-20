"""Turn a run's summary and predictions into a Markdown report."""

from __future__ import annotations

from pathlib import Path


def _pct(x) -> str:
    return "-" if x is None else f"{100 * x:.2f}%"


def _num(x, digits=3) -> str:
    return "-" if x is None else f"{x:.{digits}f}"


def _cell(text: str) -> str:
    return (text or "").replace("|", "\\|").replace("\n", " ")


def write_report(run_dir: Path, cfg: dict, summary: dict) -> Path:
    from .runner import load_predictions  # local import avoids a cycle

    run_dir = Path(run_dir)
    lines = [
        f"# ASR eval report: {summary['run_name']}",
        "",
        f"- Dataset manifest: `{cfg['dataset']['manifest']}`"
        + (f" (random subset of {cfg['dataset']['limit']}, seed {cfg['seed']})"
           if cfg["dataset"].get("limit") else ""),
        f"- Text normalizer: `{summary['normalizer']}`",
        "",
        "## Results",
        "",
        "| Model | Utterances | WER | Sub | Del | Ins | CER | RTF | Failures |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, s in summary["models"].items():
        if not s.get("utterances"):
            lines.append(f"| {name} | 0 | - | - | - | - | - | - | {s['failures']} |")
            continue
        lines.append(
            f"| {name} | {s['utterances']} | {_pct(s['wer'])} | {_pct(s['sub_rate'])} | "
            f"{_pct(s['del_rate'])} | {_pct(s['ins_rate'])} | {_pct(s['cer'])} | "
            f"{_num(s['rtf'])} | {s['failures']} |"
        )
    lines += [
        "",
        "WER = (substitutions + deletions + insertions) / reference words, summed over the "
        "whole dataset. Sub/Del/Ins are each error type as a share of reference words. "
        "RTF = processing time / audio length (below 1 is faster than real time; it includes "
        "the first, slower call).",
    ]

    n_worst = cfg.get("report", {}).get("worst_examples", 10)
    for name in summary["models"]:
        rows = load_predictions(run_dir, name)
        ok = [r for r in rows if "error" not in r]
        failed = [r for r in rows if "error" in r]
        worst = sorted(
            ok, key=lambda r: (r["substitutions"] + r["deletions"] + r["insertions"]), reverse=True
        )[:n_worst]
        lines += ["", f"## {name}: worst {len(worst)} utterances", "",
                  "| ID | Errors | Reference (normalized) | Output (normalized) |",
                  "|---|---:|---|---|"]
        for r in worst:
            errs = r["substitutions"] + r["deletions"] + r["insertions"]
            lines.append(f"| {r['id']} | {errs} | {_cell(r['ref_norm'])} | {_cell(r['hyp_norm'])} |")
        if failed:
            lines += ["", f"**{len(failed)} failed samples**, for example `{failed[0]['id']}`: "
                          f"{_cell(failed[0]['error'])}"]

    path = run_dir / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
