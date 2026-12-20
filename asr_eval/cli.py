"""Command line interface.

    asr-eval run configs/smoke.yaml            run an evaluation
    asr-eval run configs/x.yaml --resume DIR   continue an interrupted run
    asr-eval report results/<run>              rebuild summary + report from predictions
    asr-eval toy-data data/toy                 write the synthetic test dataset
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="asr-eval", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="run an evaluation from a config file")
    p_run.add_argument("config")
    p_run.add_argument("--resume", metavar="RUN_DIR", help="continue an interrupted run")

    p_rep = sub.add_parser("report", help="rebuild summary.json and report.md for a run")
    p_rep.add_argument("run_dir")

    p_toy = sub.add_parser("toy-data", help="write a tiny synthetic dataset")
    p_toy.add_argument("out_dir", nargs="?", default="data/toy")

    args = parser.parse_args(argv)

    if args.command == "run":
        from .runner import run
        run(args.config, resume=args.resume)
    elif args.command == "report":
        from . import report
        from .runner import summarize
        run_dir = Path(args.run_dir)
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
        summary = summarize(run_dir, cfg)
        print(report.write_report(run_dir, cfg, summary))
    elif args.command == "toy-data":
        from .toy import make_toy_dataset
        print(make_toy_dataset(args.out_dir))


if __name__ == "__main__":
    main()
