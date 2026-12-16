"""Command-line entry point."""

import argparse
import signal
import sys
from collections.abc import Sequence
from types import FrameType

from sbv import __version__


def _exit_on_signal(number: int, _frame: FrameType | None) -> None:
    sys.exit(128 + number)


def _install_signal_handlers() -> None:
    # A background job of a non-interactive shell inherits SIGINT as ignored, and Python
    # then never raises KeyboardInterrupt. SIGTERM would otherwise skip `finally` blocks,
    # which are what stops llama-server.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, _exit_on_signal)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sbv", description=__doc__)
    parser.add_argument("--version", action="version", version=f"sbv {__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    _install_signal_handlers()
    parser = build_parser()
    parser.parse_args(argv)
    parser.print_help()
    return 0
