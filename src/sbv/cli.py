"""Command-line entry point."""

import argparse
import logging
import signal
import sys
from collections.abc import Sequence
from pathlib import Path
from types import FrameType

from sbv import __version__
from sbv.config import ConfigError
from sbv.provenance import ProvenanceError
from sbv.report import ComparisonRefused, comparison, summary
from sbv.runner import dry_run_commands, run_experiment
from sbv.store import StoreError


def _exit_on_signal(number: int, _frame: FrameType | None) -> None:
    sys.exit(128 + number)


def _install_signal_handlers() -> None:
    # A background job of a non-interactive shell inherits SIGINT as ignored, and Python
    # then never raises KeyboardInterrupt. SIGTERM would otherwise skip `finally` blocks,
    # which are what stops llama-server.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, _exit_on_signal)


def _run(args: argparse.Namespace) -> int:
    out: Path = args.out or Path("runs") / args.config.stem
    if args.dry_run:
        for config_id, command in dry_run_commands(args.config, out):
            print(f"# config {config_id}")
            print(command)
        return 0
    errors = run_experiment(args.config, out)
    if errors:
        print(f"sbv: {errors} error record(s) in {out}", file=sys.stderr)
    return 1 if errors else 0


def _report(args: argparse.Namespace) -> int:
    print(comparison(args.run, args.compare) if args.compare else summary(args.run))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sbv", description=__doc__)
    parser.add_argument("--version", action="version", version=f"sbv {__version__}")
    commands = parser.add_subparsers(title="commands")
    run = commands.add_parser("run", help="run or resume an experiment")
    run.add_argument("config", type=Path, help="experiment TOML file")
    run.add_argument("--out", type=Path, help="run directory (default: runs/<config name>)")
    run.add_argument(
        "--dry-run", action="store_true", help="print the server commands and start nothing"
    )
    run.set_defaults(handler=_run)
    report = commands.add_parser("report", help="summarise a run, or compare two runs")
    report.add_argument("run", type=Path, help="run directory")
    report.add_argument(
        "--compare", type=Path, metavar="OTHER", help="compare token by token with another run"
    )
    report.set_defaults(handler=_report)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    _install_signal_handlers()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "handler"):
        parser.print_help()
        return 0
    try:
        code: int = args.handler(args)
    except ComparisonRefused as refusal:
        print(f"sbv: {refusal}", file=sys.stderr)
        return 2
    except (ConfigError, ProvenanceError, StoreError, OSError) as error:
        print(f"sbv: error: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("sbv: interrupted. Run the same command again to resume.", file=sys.stderr)
        return 130
    return code
