import signal
import subprocess
import sys
from collections.abc import Iterator

import pytest

from sbv import __version__
from sbv.cli import main


@pytest.fixture(autouse=True)
def restore_signal_handlers() -> Iterator[None]:
    saved = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    yield
    for number, handler in saved.items():
        signal.signal(number, handler)


def test_version_flag_prints_package_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])

    assert exit_info.value.code == 0
    assert capsys.readouterr().out.strip() == f"sbv {__version__}"


def test_no_arguments_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    assert "usage: sbv" in capsys.readouterr().out


def signal_child_after_main(number: signal.Signals) -> tuple[int, str]:
    """Run `main` in a child that inherited SIGINT as ignored, then send it `number`."""
    script = """
import signal, sys, time
from sbv.cli import main
assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN
main([])
print("ready", flush=True)
try:
    time.sleep(10)
except KeyboardInterrupt:
    sys.exit(42)
finally:
    print("unwound", flush=True)
"""
    with subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        text=True,
        preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_IGN),
    ) as child:
        assert child.stdout is not None
        for line in child.stdout:
            if line == "ready\n":
                break
        child.send_signal(number)
        output, _ = child.communicate(timeout=30)
    return child.returncode, output


def test_sigint_interrupts_a_process_that_inherited_it_as_ignored() -> None:
    assert signal_child_after_main(signal.SIGINT) == (42, "unwound\n")


def test_sigterm_unwinds_through_finally_blocks() -> None:
    assert signal_child_after_main(signal.SIGTERM) == (143, "unwound\n")
