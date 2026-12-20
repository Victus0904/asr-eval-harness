"""Metrics.

WER (word error rate) = (substitutions + deletions + insertions) / reference words.
CER is the same at character level.
RTF (real-time factor) = processing time / audio duration; below 1 is faster than real time.

Corpus-level WER is total errors divided by total reference words. It is NOT
the average of per-utterance WERs, which would let short utterances dominate.
"""

from __future__ import annotations

import jiwer


def utterance_scores(reference: str, hypothesis: str) -> dict:
    """Error counts for one normalized reference/hypothesis pair."""
    if not reference:
        raise ValueError("reference is empty after normalization; WER is undefined")
    w = jiwer.process_words(reference, hypothesis)
    c = jiwer.process_characters(reference, hypothesis)
    return {
        "ref_words": len(reference.split()),
        "substitutions": w.substitutions,
        "deletions": w.deletions,
        "insertions": w.insertions,
        "wer": w.wer,
        "ref_chars": len(reference),
        "char_errors": c.substitutions + c.deletions + c.insertions,
    }


def corpus_scores(rows: list[dict]) -> dict:
    """Aggregate per-utterance rows (as produced by the runner) into one summary."""
    if not rows:
        return {}
    ref_words = sum(r["ref_words"] for r in rows)
    sub = sum(r["substitutions"] for r in rows)
    dele = sum(r["deletions"] for r in rows)
    ins = sum(r["insertions"] for r in rows)
    ref_chars = sum(r["ref_chars"] for r in rows)
    char_err = sum(r["char_errors"] for r in rows)
    audio_s = sum(r["audio_seconds"] for r in rows)
    proc_s = sum(r["seconds"] for r in rows)
    return {
        "utterances": len(rows),
        "ref_words": ref_words,
        "wer": (sub + dele + ins) / ref_words,
        "sub_rate": sub / ref_words,
        "del_rate": dele / ref_words,
        "ins_rate": ins / ref_words,
        "cer": char_err / ref_chars if ref_chars else None,
        "audio_seconds": audio_s,
        "rtf": proc_s / audio_s if audio_s else None,
    }
