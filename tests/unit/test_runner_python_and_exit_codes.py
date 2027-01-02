"""scripts/run_regressions.sh: the git check runs through uv, and failures keep their exit code.

The runner runs from a copy with stubbed uv, build_at_commit.sh and download_models.sh, so no
engine is built or started and no model is downloaded. The stubs only log their argv and exit
with the code a test asks for.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BASE_PYTHON = Path(sys.base_prefix) / "bin" / "python3"

# T6 rows for candidates 5 then 3: (candidate, side, commit), in the order the runner runs them.
_T6_ROWS = [
    ("5", "buggy", "e5983d67043bf989e1d28e037951da559119f479"),
    ("5", "fixed", "210791069bf5460bef3c09b982ee6f0aa9967404"),
    ("3", "buggy", "a1de614ba37d0ee4028c82d71cbcfb47bf1c6938"),
    ("3", "fixed", "08618ff8e735141d8e4e5be28e6d6af170e4757b"),
]

_STUBS = {
    # Fails once, on its first call, with $STUB_DOWNLOAD_FAIL_ONCE (0 = never).
    "scripts/download_models.sh": (
        'echo "download $*" >> "$STUB_LOG"\n'
        'if [[ "$STUB_DOWNLOAD_FAIL_ONCE" != 0 && ! -e "$STUB_LOG.download-failed" ]]; then\n'
        '  touch "$STUB_LOG.download-failed"; exit "$STUB_DOWNLOAD_FAIL_ONCE"\n'
        "fi"
    ),
    # Fails with $STUB_BUILD_FAIL_CODE for the commit $STUB_BUILD_FAIL_COMMIT.
    "scripts/build_at_commit.sh": (
        'echo "build $*" >> "$STUB_LOG"\n'
        '[[ "$1" != "$STUB_BUILD_FAIL_COMMIT" ]] || exit "$STUB_BUILD_FAIL_CODE"'
    ),
    # `uv run python -` runs the test's interpreter; a repro whose argv contains
    # $STUB_REPRO_FAIL_MATCH exits with $STUB_REPRO_FAIL_CODE.
    "bin/uv": (
        'if [[ "$1 $2 $3" == "run python -" ]]; then shift 2; exec "$STUB_PYTHON" "$@"; fi\n'
        'echo "uv $*" >> "$STUB_LOG"\n'
        'if [[ -n "$STUB_REPRO_FAIL_MATCH" && "$*" == *"$STUB_REPRO_FAIL_MATCH"* ]]; then\n'
        '  exit "$STUB_REPRO_FAIL_CODE"\n'
        "fi"
    ),
}


def _write_stubs(tmp_path: Path, root: Path) -> None:
    for rel, body in _STUBS.items():
        path = (root if rel.startswith("scripts/") else tmp_path) / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"#!/usr/bin/env bash\n{body}\n", encoding="utf-8")
        path.chmod(0o755)


_GIT_IDENTITY = ("-c", "user.name=t", "-c", "user.email=t@example.invalid")


def _git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(root), *_GIT_IDENTITY, "-c", "commit.gpgsign=false", *args],
        check=True,
        capture_output=True,
    )


def _run_runner(
    tmp_path: Path, *args: str, env_extra: dict[str, str] | None = None, git_repo: bool = False
) -> tuple[subprocess.CompletedProcess[str], Path]:
    root = tmp_path / "root"
    (root / "scripts").mkdir(parents=True)
    shutil.copy(_REPO_ROOT / "scripts/run_regressions.sh", root / "scripts")
    shutil.copy(_REPO_ROOT / "scripts/models.tsv", root / "scripts")
    _write_stubs(tmp_path, root)
    if git_repo:
        (root / ".gitignore").write_text("out/\n", encoding="utf-8")
        _git(root, "init", "-q")
        _git(root, "add", ".")
        _git(root, "commit", "-q", "-m", "init")
    log = tmp_path / "calls.log"
    log.touch()
    env = {
        **os.environ,
        "PATH": f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}",
        "PYTHONPATH": os.pathsep.join([str(_REPO_ROOT / "src"), str(_REPO_ROOT)]),
        "STUB_LOG": str(log),
        "STUB_PYTHON": sys.executable,
        "STUB_DOWNLOAD_FAIL_ONCE": "0",
        "STUB_BUILD_FAIL_COMMIT": "none",
        "STUB_BUILD_FAIL_CODE": "0",
        "STUB_REPRO_FAIL_MATCH": "",
        "STUB_REPRO_FAIL_CODE": "0",
        **(env_extra or {}),
    }
    proc = subprocess.run(
        ["bash", str(root / "scripts/run_regressions.sh"), *args],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc, root


def _manifest(root: Path) -> dict[str, Any]:
    doc: dict[str, Any] = json.loads((root / "out/manifest.json").read_text(encoding="utf-8"))
    return doc


def _repro_calls(tmp_path: Path) -> list[str]:
    lines = (tmp_path / "calls.log").read_text(encoding="utf-8").splitlines()
    return [line for line in lines if line.startswith("uv run python -m regressions.")]


def test_round2_git_check_runs_through_uv_when_python3_cannot_import_sbv(
    tmp_path: Path,
) -> None:
    # A python3 that runs stdlib code but has no sbv: isolated mode ignores PYTHONPATH.
    fake = tmp_path / "bin/python3"
    fake.parent.mkdir(parents=True)
    fake.write_text(f'#!/usr/bin/env bash\nexec "{_BASE_PYTHON}" -I "$@"\n', encoding="utf-8")
    fake.chmod(0o755)
    env_path = f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}"
    env = {**os.environ, "PATH": env_path}
    assert shutil.which("python3", path=env_path) == str(fake)
    probe = subprocess.run(
        ["python3", "-c", "import sbv"], env=env, capture_output=True, text=True, check=False
    )
    assert probe.returncode != 0 and "sbv" in probe.stderr
    stdlib = subprocess.run(
        ["python3", "-c", "import json; print(json.dumps([1]))"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert stdlib.stdout == "[1]\n"

    proc, root = _run_runner(tmp_path, "--round2", "out", "5", git_repo=True)

    assert "No package metadata" not in proc.stderr
    assert "ModuleNotFoundError" not in proc.stderr
    doc = _manifest(root)
    assert doc["sbv_git_dirty_start"] is False
    assert doc["sbv_git_dirty_end"] is False
    assert doc["sbv_git_dirty"] is False
    assert len(doc["entries"]) == 2
    assert len(_repro_calls(tmp_path)) == 2


def _entries_by_row(root: Path) -> dict[tuple[str, str], dict[str, Any]]:
    entries = _manifest(root)["entries"]
    assert [(e["candidate"], e["side"], e["engine_commit"]) for e in entries] == _T6_ROWS
    return {(e["candidate"], e["side"]): e for e in entries}


def _assert_later_rows_ran(tmp_path: Path, rows: dict[tuple[str, str], dict[str, Any]]) -> None:
    for candidate, side, commit in _T6_ROWS[1:]:
        entry = rows[(candidate, side)]
        assert (entry["status"], entry["exit_code"], entry["error"]) == ("ok", 0, None)
        assert any(f"engines/{commit[:12]}/" in line for line in _repro_calls(tmp_path))


def test_model_download_failure_records_its_exit_code_and_later_rows_run(
    tmp_path: Path,
) -> None:
    proc, root = _run_runner(tmp_path, "out", "5", "3", env_extra={"STUB_DOWNLOAD_FAIL_ONCE": "7"})
    assert proc.returncode == 1
    rows = _entries_by_row(root)
    first = rows[("5", "buggy")]
    assert first["status"] == "failed"
    assert first["exit_code"] == 7
    assert first["download_exit_code"] == 7
    assert first["error"] == "download_models.sh failed for tinyllama-1.1b-chat Q4_K_M (exit 7)"
    assert first["build_command"] is None
    assert not any("engines/e5983d67043b/" in line for line in _repro_calls(tmp_path))
    _assert_later_rows_ran(tmp_path, rows)
    for key in list(rows)[1:]:
        assert rows[key]["download_exit_code"] == 0


def test_build_failure_records_its_exit_code_and_later_rows_run(tmp_path: Path) -> None:
    commit = _T6_ROWS[0][2]
    env = {"STUB_BUILD_FAIL_COMMIT": commit, "STUB_BUILD_FAIL_CODE": "5"}
    proc, root = _run_runner(tmp_path, "out", "5", "3", env_extra=env)
    assert proc.returncode == 1
    rows = _entries_by_row(root)
    first = rows[("5", "buggy")]
    assert first["status"] == "failed"
    assert first["exit_code"] == 5
    assert first["build_exit_code"] == 5
    assert first["error"] == f"build_at_commit.sh failed for {commit} cpu (exit 5)"
    assert not any("engines/e5983d67043b/" in line for line in _repro_calls(tmp_path))
    _assert_later_rows_ran(tmp_path, rows)
    for key in list(rows)[1:]:
        assert rows[key]["build_exit_code"] == 0


def test_repro_failure_records_its_exit_code_and_later_rows_run(tmp_path: Path) -> None:
    env = {"STUB_REPRO_FAIL_MATCH": "engines/e5983d67043b/", "STUB_REPRO_FAIL_CODE": "9"}
    proc, root = _run_runner(tmp_path, "out", "5", "3", env_extra=env)
    assert proc.returncode == 1
    rows = _entries_by_row(root)
    first = rows[("5", "buggy")]
    assert first["status"] == "failed"
    assert first["exit_code"] == 9
    assert first["error"] == "repro command exited with status 9"
    assert first["build_exit_code"] == 0 and first["download_exit_code"] == 0
    assert "failed with exit 9" in proc.stderr
    assert any("engines/e5983d67043b/" in line for line in _repro_calls(tmp_path))
    _assert_later_rows_ran(tmp_path, rows)
