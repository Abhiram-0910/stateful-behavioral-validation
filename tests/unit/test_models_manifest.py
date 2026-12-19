"""The model manifest and the script that downloads from it."""

import hashlib
import os
import re
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
CONTENT = b"not really a model"


COMMIT = re.compile(r"[0-9a-f]{40}")
SHA256 = re.compile(r"[0-9a-f]{64}")
REPO = re.compile(r"[\w.-]+/[\w.-]+")


def _upstream_problems(repo: str, revision: str, sha256: str) -> Iterator[str]:
    if not REPO.fullmatch(repo):
        yield f"repository {repo!r} is not org/name"
    if not COMMIT.fullmatch(revision):
        yield f"revision {revision!r} is not 40 hex digits"
    if not (SHA256.fullmatch(sha256) or sha256 == "unverified"):
        yield f"sha256 {sha256!r} is not 64 hex digits"


def _derived_problems(revision: str, sha256: str, sources: set[str]) -> Iterator[str]:
    if revision not in sources:
        yield "derived revision is not the SHA-256 of an upstream row"
    if not SHA256.fullmatch(sha256):
        yield f"derived sha256 {sha256!r} is not 64 hex digits"


def _row_problems(row: list[str], sources: set[str]) -> Iterator[str]:
    if len(row) != 6:
        yield f"{len(row)} columns, expected 6"
        return
    name, quant, repo, revision, filename, sha256 = row
    if not (name and quant):
        yield "empty name or quant"
    if "/" in filename or not filename.endswith(".gguf"):
        yield f"filename {filename!r} must be a bare .gguf name"
    if repo == "derived":
        yield from _derived_problems(revision, sha256, sources)
    else:
        yield from _upstream_problems(repo, revision, sha256)


def manifest_problems(text: str) -> list[str]:
    """Every format problem in a models.tsv text. Rows are free to come and go; their form is not.

    Upstream rows: an org/name repository, a 40-hex revision and a 64-hex SHA-256, or
    `unverified` for a file nobody has produced yet. Derived rows (made by
    scripts/flip_model_bits.py): repository `derived`, revision = the SHA-256 of an upstream row,
    and their own 64-hex SHA-256.
    """
    rows = [
        (number, line.split("\t"))
        for number, line in enumerate(text.splitlines(), 1)
        if line and not line.startswith("#")
    ]
    sources = {
        row[5]
        for _, row in rows
        if len(row) == 6 and row[2] != "derived" and SHA256.fullmatch(row[5])
    }
    problems: list[str] = []
    seen: set[tuple[str, ...]] = set()
    for number, row in rows:
        problems += [f"line {number}: {problem}" for problem in _row_problems(row, sources)]
        if tuple(row[:2]) in seen:
            problems.append(f"line {number}: duplicate {' '.join(row[:2])}")
        seen.add(tuple(row[:2]))
    return problems


def test_every_manifest_row_is_well_formed() -> None:
    text = (SCRIPTS / "models.tsv").read_text()
    assert manifest_problems(text) == []
    assert any(line and not line.startswith("#") for line in text.splitlines())


GOOD = "\t".join(["m", "Q4", "org/repo", "a" * 40, "m.gguf", "b" * 64])
# An upstream file nobody has produced yet, like TinyLlama F16.
PENDING = "\t".join(["m", "F16", "org/repo", "a" * 40, "m16.gguf", "unverified"])
BASE = f"# comment\n{GOOD}\n{PENDING}\n"


@pytest.mark.parametrize(
    ("row", "problem"),
    [
        ("\t".join(["m", "Q8", "org/repo", "a" * 40, "m8.gguf"]), "5 columns"),
        ("\t".join(["m", "Q8", "org/repo", "a" * 39, "m8.gguf", "b" * 64]), "revision"),
        ("\t".join(["m", "Q8", "org/repo", "A" * 40, "m8.gguf", "b" * 64]), "revision"),
        ("\t".join(["m", "Q8", "org/repo", "a" * 40, "m8.gguf", "b" * 63]), "sha256"),
        ("\t".join(["m", "Q8", "repo", "a" * 40, "m8.gguf", "b" * 64]), "org/name"),
        ("\t".join(["m", "Q8", "org/repo", "a" * 40, "dir/m8.gguf", "b" * 64]), "filename"),
        ("\t".join(["m", "Q8", "org/repo", "a" * 40, "m8.bin", "b" * 64]), "filename"),
        ("\t".join(["m", "", "org/repo", "a" * 40, "m8.gguf", "b" * 64]), "empty"),
        (GOOD.replace("m.gguf", "other.gguf"), "duplicate"),
        ("\t".join(["m", "Q4-flip", "derived", "c" * 64, "f.gguf", "d" * 64]), "derived revision"),
        ("\t".join(["m", "Q4-flip", "derived", "b" * 64, "f.gguf", "unverified"]), "derived sha"),
        # A derived row cannot point at an unverified upstream digest.
        (
            "\t".join(["m", "Q4-flip", "derived", "unverified", "f.gguf", "d" * 64]),
            "derived revision",
        ),
    ],
)
def test_malformed_row_fails(row: str, problem: str) -> None:
    assert manifest_problems(BASE) == []
    problems = manifest_problems(f"{BASE}{row}\n")
    assert len(problems) == 1
    assert problem in problems[0]
    assert problems[0].startswith("line 4:")


def test_derived_row_with_unverified_digests_fails() -> None:
    row = "\t".join(["m", "Q4-flip", "derived", "unverified", "f.gguf", "unverified"])
    problems = manifest_problems(f"{BASE}{row}\n")
    assert problems == [
        "line 4: derived revision is not the SHA-256 of an upstream row",
        "line 4: derived sha256 'unverified' is not 64 hex digits",
    ]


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
