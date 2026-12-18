"""The model manifest and the script that downloads from it."""

import hashlib
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
CONTENT = b"not really a model"


def manifest_rows() -> list[list[str]]:
    lines = (SCRIPTS / "models.tsv").read_text().splitlines()
    return [line.split("\t") for line in lines if line and not line.startswith("#")]


def upstream_rows() -> list[list[str]]:
    return [row for row in manifest_rows() if row[2] != "derived"]


def test_manifest_covers_every_model_at_every_quantization() -> None:
    models = ["tinyllama-1.1b-chat", "qwen2.5-1.5b-instruct", "llama-3.2-3b-instruct"]
    expected = {(m, q) for m in models for q in ["F16", "Q8_0", "Q4_K_M"]}
    assert {(row[0], row[1]) for row in upstream_rows()} == expected
    assert len(upstream_rows()) == len(expected)


@pytest.mark.parametrize("row", manifest_rows(), ids=lambda row: f"{row[0]}-{row[1]}")
def test_manifest_row_is_pinned(row: list[str]) -> None:
    _name, _quant, repo, revision, filename, sha256 = row
    # A derived row's revision is the SHA-256 of the upstream file it was made from.
    if repo == "derived":
        assert revision in {upstream[5] for upstream in upstream_rows()}
    else:
        assert re.fullmatch(r"[0-9a-f]{40}", revision)
    assert re.fullmatch(r"[0-9a-f]{64}|unverified", sha256)
    assert "/" not in filename and filename.endswith(".gguf")


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    """A copy of the script beside a fake manifest, with a curl that writes CONTENT."""
    (tmp_path / "scripts").mkdir()
    shutil.copy(SCRIPTS / "download_models.sh", tmp_path / "scripts")
    rows = [
        ["good", "Q4", "org/repo", "a" * 40, "good.gguf", hashlib.sha256(CONTENT).hexdigest()],
        ["bad", "Q4", "org/repo", "a" * 40, "bad.gguf", "0" * 64],
        ["local", "F16", "org/repo", "a" * 40, "local.gguf", "unverified"],
        ["good", "Q4-flip", "derived", hashlib.sha256(CONTENT).hexdigest(), "f.gguf", "b" * 64],
    ]
    (tmp_path / "scripts" / "models.tsv").write_text("".join("\t".join(r) + "\n" for r in rows))
    (tmp_path / "bin").mkdir()
    curl = tmp_path / "bin" / "curl"
    curl.write_text(
        "#!/usr/bin/env bash\n"
        'echo "$@" >>"$(dirname "$0")/curl.calls"\n'
        "while [[ $# -gt 0 ]]; do\n"
        '  [[ $1 == --output ]] && { printf %s "not really a model" >"$2"; exit; }\n'
        "  shift\n"
        "done\n"
        "exit 1\n"
    )
    curl.chmod(0o755)
    return tmp_path


def download(tree: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PATH": f"{tree / 'bin'}:{os.environ['PATH']}"}
    command = ["bash", str(tree / "scripts" / "download_models.sh"), *args]
    return subprocess.run(command, env=env, capture_output=True, text=True, timeout=30)


def test_download_places_a_verified_file(tree: Path) -> None:
    result = download(tree, "good", "Q4")
    assert result.returncode == 0, result.stderr
    assert (tree / "models" / "good.gguf").read_bytes() == CONTENT
    calls = (tree / "bin" / "curl.calls").read_text()
    assert f"https://huggingface.co/org/repo/resolve/{'a' * 40}/good.gguf" in calls


def test_existing_verified_file_is_not_downloaded_again(tree: Path) -> None:
    (tree / "models").mkdir()
    (tree / "models" / "good.gguf").write_bytes(CONTENT)
    assert download(tree, "good", "Q4").returncode == 0
    assert not (tree / "bin" / "curl.calls").exists()


def test_checksum_mismatch_leaves_no_model_file(tree: Path) -> None:
    result = download(tree, "bad", "Q4")
    assert result.returncode != 0
    assert "sha256" in result.stderr
    assert not (tree / "models" / "bad.gguf").exists()


def test_existing_file_with_wrong_contents_is_refused_and_kept(tree: Path) -> None:
    (tree / "models").mkdir()
    (tree / "models" / "good.gguf").write_bytes(b"something else")
    result = download(tree, "good", "Q4")
    assert result.returncode != 0
    assert (tree / "models" / "good.gguf").read_bytes() == b"something else"


def test_unverified_row_is_never_downloaded(tree: Path) -> None:
    result = download(tree, "local", "F16")
    assert result.returncode != 0
    assert "docs/models.md" in result.stderr
    assert not (tree / "bin" / "curl.calls").exists()


def test_derived_row_is_never_downloaded(tree: Path) -> None:
    result = download(tree, "good", "Q4-flip")
    assert result.returncode != 0
    assert "scripts/flip_model_bits.py" in result.stderr
    assert "never downloaded" in result.stderr
    assert not (tree / "bin" / "curl.calls").exists()


def test_unknown_row_is_named(tree: Path) -> None:
    result = download(tree, "nope", "Q4")
    assert result.returncode != 0
    assert "nope" in result.stderr
