"""Unit tests for round-2 manifest sbv_git_dirty start/end flags in scripts/run_regressions.sh."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
_RUNNER = _REPO_ROOT / "scripts" / "run_regressions.sh"


def _extract_manifest_helpers() -> str:
    src = _RUNNER.read_text(encoding="utf-8")
    start = src.index("git_dirty_json() {")
    end = src.index("\nlookup_model_file() {", start)
    return src[start:end]


def _init_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", str(repo)], check=True, capture_output=True, text=True)
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.email", "test@example.com"],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.name", "Test User"],
        check=True,
        capture_output=True,
        text=True,
    )
    (repo / "tracked.txt").write_text("initial\n", encoding="utf-8")
    subprocess.run(
        ["git", "-C", str(repo), "add", "tracked.txt"],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "-C", str(repo), "commit", "-m", "init"],
        check=True,
        capture_output=True,
        text=True,
    )


def _run_bash(helpers: str, body: str, *, root: Path, manifest_path: Path) -> dict[str, Any]:
    script = "\n".join(
        [
            "set -euo pipefail",
            f'ROOT="{_REPO_ROOT}"',
            f'CHECKOUT="{root}"',
            f'MANIFEST_PATH="{manifest_path}"',
            'REQUESTED_CANDIDATES=("10")',
            helpers,
            body,
        ]
    )
    proc = subprocess.run(["bash", "-c", script], check=True, capture_output=True, text=True)
    assert proc.returncode == 0
    result: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    return result


def test_clean_repo_records_false(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    manifest = tmp_path / "manifest.json"
    helpers = _extract_manifest_helpers()

    doc = _run_bash(
        helpers,
        """
start_dirty="$(git_dirty_json "$CHECKOUT")"
init_manifest "2027-01-01T00:00:00Z" "abc123" "round2" "$start_dirty"
end_dirty="$(git_dirty_json "$CHECKOUT")"
finalize_manifest "2027-01-01T00:01:00Z" "$end_dirty"
""",
        root=repo,
        manifest_path=manifest,
    )
    assert doc["sbv_git_dirty_start"] is False
    assert doc["sbv_git_dirty_end"] is False
    assert doc["sbv_git_dirty"] is False


def test_dirty_tracked_and_untracked_record_true(tmp_path: Path) -> None:
    helpers = _extract_manifest_helpers()

    # Modified tracked file
    repo_mod = tmp_path / "repo_mod"
    _init_git_repo(repo_mod)
    (repo_mod / "tracked.txt").write_text("modified\n", encoding="utf-8")
    doc_mod = _run_bash(
        helpers,
        """
start_dirty="$(git_dirty_json "$CHECKOUT")"
init_manifest "2027-01-01T00:00:00Z" "abc123" "round2" "$start_dirty"
end_dirty="$(git_dirty_json "$CHECKOUT")"
finalize_manifest "2027-01-01T00:01:00Z" "$end_dirty"
""",
        root=repo_mod,
        manifest_path=tmp_path / "mod.json",
    )
    assert doc_mod["sbv_git_dirty_start"] is True
    assert doc_mod["sbv_git_dirty_end"] is True
    assert doc_mod["sbv_git_dirty"] is True

    # Untracked file
    repo_untracked = tmp_path / "repo_untracked"
    _init_git_repo(repo_untracked)
    (repo_untracked / "new.txt").write_text("untracked\n", encoding="utf-8")
    doc_untracked = _run_bash(
        helpers,
        """
start_dirty="$(git_dirty_json "$CHECKOUT")"
init_manifest "2027-01-01T00:00:00Z" "abc123" "round2" "$start_dirty"
end_dirty="$(git_dirty_json "$CHECKOUT")"
finalize_manifest "2027-01-01T00:01:00Z" "$end_dirty"
""",
        root=repo_untracked,
        manifest_path=tmp_path / "untracked.json",
    )
    assert doc_untracked["sbv_git_dirty_start"] is True
    assert doc_untracked["sbv_git_dirty_end"] is True
    assert doc_untracked["sbv_git_dirty"] is True


def test_start_and_end_recorded_independently_on_mid_run_change(tmp_path: Path) -> None:
    helpers = _extract_manifest_helpers()

    # Clean at start, dirty at end
    repo_a = tmp_path / "repo_a"
    _init_git_repo(repo_a)
    doc_a = _run_bash(
        helpers,
        """
start_dirty="$(git_dirty_json "$CHECKOUT")"
init_manifest "2027-01-01T00:00:00Z" "abc123" "round2" "$start_dirty"
printf 'changed\n' > "$CHECKOUT/untracked.txt"
end_dirty="$(git_dirty_json "$CHECKOUT")"
finalize_manifest "2027-01-01T00:01:00Z" "$end_dirty"
""",
        root=repo_a,
        manifest_path=tmp_path / "a.json",
    )
    assert doc_a["sbv_git_dirty_start"] is False
    assert doc_a["sbv_git_dirty_end"] is True
    assert doc_a["sbv_git_dirty"] is True

    # Dirty at start, clean at end
    repo_b = tmp_path / "repo_b"
    _init_git_repo(repo_b)
    (repo_b / "untracked.txt").write_text("temp\n", encoding="utf-8")
    doc_b = _run_bash(
        helpers,
        """
start_dirty="$(git_dirty_json "$CHECKOUT")"
init_manifest "2027-01-01T00:00:00Z" "abc123" "round2" "$start_dirty"
rm -f "$CHECKOUT/untracked.txt"
end_dirty="$(git_dirty_json "$CHECKOUT")"
finalize_manifest "2027-01-01T00:01:00Z" "$end_dirty"
""",
        root=repo_b,
        manifest_path=tmp_path / "b.json",
    )
    assert doc_b["sbv_git_dirty_start"] is True
    assert doc_b["sbv_git_dirty_end"] is False
    assert doc_b["sbv_git_dirty"] is True


def test_non_repo_records_unverified_and_t6_mode_unchanged(tmp_path: Path) -> None:
    helpers = _extract_manifest_helpers()
    not_repo = tmp_path / "plain_dir"
    not_repo.mkdir()
    doc_unv = _run_bash(
        helpers,
        """
start_dirty="$(git_dirty_json "$CHECKOUT")"
init_manifest "2027-01-01T00:00:00Z" "abc123" "round2" "$start_dirty"
end_dirty="$(git_dirty_json "$CHECKOUT")"
finalize_manifest "2027-01-01T00:01:00Z" "$end_dirty"
""",
        root=not_repo,
        manifest_path=tmp_path / "unv.json",
    )
    assert doc_unv["sbv_git_dirty_start"] == "unverified"
    assert doc_unv["sbv_git_dirty_end"] == "unverified"
    assert doc_unv["sbv_git_dirty"] == "unverified"

    doc_t6 = _run_bash(
        helpers,
        """
init_manifest "2027-01-01T00:00:00Z" "abc123" "t6"
finalize_manifest "2027-01-01T00:01:00Z"
""",
        root=not_repo,
        manifest_path=tmp_path / "t6.json",
    )
    assert "sbv_git_dirty" not in doc_t6
    assert "sbv_git_dirty_start" not in doc_t6
    assert "sbv_git_dirty_end" not in doc_t6
