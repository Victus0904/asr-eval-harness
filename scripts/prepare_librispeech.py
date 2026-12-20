"""Download a LibriSpeech subset and write a harness manifest.

    python scripts/prepare_librispeech.py --subset test-clean
    python scripts/prepare_librispeech.py --subset test-other
    python scripts/prepare_librispeech.py --archive ~/Downloads/test-clean.tar.gz

LibriSpeech (Panayotov et al., 2015) is read English audiobook speech, CC BY 4.0,
distributed at https://www.openslr.org/12. test-clean is about 350 MB.

Output: data/librispeech/<subset>/manifest.jsonl, with audio paths relative to it.
"""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

BASE_URL = "https://www.openslr.org/resources/12"


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"downloading {url}")

    def progress(blocks, block_size, total):
        if total > 0:
            pct = min(100, blocks * block_size * 100 // total)
            print(f"\r  {pct}%", end="", flush=True)

    urllib.request.urlretrieve(url, tmp, reporthook=progress)
    print()
    tmp.rename(dest)


def extract(archive: Path, out_dir: Path) -> None:
    print(f"extracting {archive}")
    with tarfile.open(archive) as tar:
        if sys.version_info >= (3, 12):
            tar.extractall(out_dir, filter="data")  # refuses unsafe paths
        else:
            for member in tar.getmembers():
                target = (out_dir / member.name).resolve()
                if not str(target).startswith(str(out_dir.resolve())):
                    raise RuntimeError(f"unsafe path in archive: {member.name}")
            tar.extractall(out_dir)


def build_manifest(subset_dir: Path, manifest: Path) -> int:
    """subset_dir holds <speaker>/<chapter>/<speaker>-<chapter>.trans.txt plus .flac files."""
    rows = []
    for trans in sorted(subset_dir.rglob("*.trans.txt")):
        speaker, chapter = trans.parent.parent.name, trans.parent.name
        for line in trans.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            utt_id, text = line.split(" ", 1)
            audio = trans.parent / f"{utt_id}.flac"
            if not audio.exists():
                raise FileNotFoundError(audio)
            rows.append({
                "id": utt_id,
                "audio": audio.relative_to(manifest.parent).as_posix(),
                "text": text.strip(),
                "meta": {"speaker": speaker, "chapter": chapter},
            })
    if not rows:
        raise RuntimeError(f"no transcripts found under {subset_dir}")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subset", default="test-clean",
                    choices=["test-clean", "test-other", "dev-clean", "dev-other"])
    ap.add_argument("--data-dir", default="data/librispeech", type=Path)
    ap.add_argument("--archive", type=Path, help="use an already downloaded .tar.gz")
    ap.add_argument("--base-url", default=BASE_URL, help="mirror to download from")
    args = ap.parse_args()

    out = args.data_dir / args.subset
    subset_dir = out / "LibriSpeech" / args.subset
    if not subset_dir.exists():
        archive = args.archive or (args.data_dir / f"{args.subset}.tar.gz")
        if not archive.exists():
            download(f"{args.base_url}/{args.subset}.tar.gz", archive)
        extract(archive, out)

    manifest = out / "manifest.jsonl"
    n = build_manifest(subset_dir, manifest)
    print(f"wrote {n} utterances to {manifest}")


if __name__ == "__main__":
    main()
