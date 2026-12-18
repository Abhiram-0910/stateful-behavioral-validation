"""scripts/flip_model_bits.py on a tiny GGUF file that the test writes itself."""

import hashlib
import json
import random
import struct
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/flip_model_bits.py"
TARGET = "blk.11.attn_v.weight"
ALIGNMENT = 64
# F32 [8] = 32 bytes at offset 0; Q8_0 [64, 2] = 2 rows of 2 blocks of 34 bytes at offset 64.
TENSORS = [("a.weight", 0, (8,), 0), (TARGET, 8, (64, 2), 64)]
TARGET_RANGE = (64, 64 + 136)


def _string(text: str) -> bytes:
    data = text.encode()
    return struct.pack("<Q", len(data)) + data


def _write_gguf(path: Path) -> int:
    """Write a GGUF v3 file and return the absolute offset of its data section."""
    header = b"GGUF" + struct.pack("<IQQ", 3, len(TENSORS), 4)
    header += _string("general.name") + struct.pack("<I", 8) + _string("tiny")
    header += _string("general.alignment") + struct.pack("<II", 4, ALIGNMENT)
    header += _string("tokenizer.ggml.scores") + struct.pack("<IIQ3f", 9, 6, 3, 0.1, 0.2, 0.3)
    header += _string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2)
    header += _string("<s>") + _string("</s>")
    for name, kind, dims, offset in TENSORS:
        header += _string(name) + struct.pack("<I", len(dims))
        header += struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", kind, offset)
    start = -(-len(header) // ALIGNMENT) * ALIGNMENT
    data = random.Random(7).randbytes(TARGET_RANGE[1] + 24)
    path.write_bytes(header + bytes(start - len(header)) + data)
    return start


def _flip(source: Path, out: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(source), str(out), *args],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("bits", [1, 8, 64])
def test_flips_exactly_k_bits_inside_the_tensor(tmp_path: Path, bits: int) -> None:
    source, out = tmp_path / "m.gguf", tmp_path / "flipped.gguf"
    start = _write_gguf(source)
    original = source.read_bytes()
    result = _flip(source, out, "--tensor", TARGET, "--bits", str(bits), "--seed", "3")
    assert result.returncode == 0, result.stderr
    assert source.read_bytes() == original
    changed = {
        i: a ^ b for i, (a, b) in enumerate(zip(original, out.read_bytes(), strict=True)) if a != b
    }
    assert sum(x.bit_count() for x in changed.values()) == bits
    low, high = start + TARGET_RANGE[0], start + TARGET_RANGE[1]
    assert all(low <= i < high for i in changed)
    record = json.loads(Path(f"{out}.json").read_text())
    assert (record["tensor"], record["type"], record["seed"]) == (TARGET, "Q8_0", 3)
    assert (record["data_offset"], record["nbytes"]) == (low, 136)
    assert record["sha256_before"] == hashlib.sha256(original).hexdigest()
    assert record["sha256_after"] == hashlib.sha256(out.read_bytes()).hexdigest()
    flips = {(f["offset"], f["bit"]) for f in record["flips"]}
    assert len(flips) == bits
    assert {offset: 0 for offset, _ in flips}.keys() == changed.keys()
    for offset, mask in changed.items():
        assert mask == sum(1 << bit for o, bit in flips if o == offset)


def test_same_seed_gives_the_same_file(tmp_path: Path) -> None:
    source = tmp_path / "m.gguf"
    _write_gguf(source)
    for name in ("x.gguf", "y.gguf"):
        assert _flip(source, tmp_path / name, "--tensor", TARGET, "--bits", "8").returncode == 0
    assert (tmp_path / "x.gguf").read_bytes() == (tmp_path / "y.gguf").read_bytes()


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--tensor", "missing.weight", "--bits", "1"], "missing.weight"),
        (["--tensor", TARGET, "--bits", "1089"], "1088 bits"),
        (["--tensor", TARGET, "--bits", "0"], "at least 1"),
    ],
)
def test_refuses_bad_requests(tmp_path: Path, args: list[str], message: str) -> None:
    source, out = tmp_path / "m.gguf", tmp_path / "flipped.gguf"
    _write_gguf(source)
    result = _flip(source, out, *args)
    assert result.returncode != 0
    assert message in result.stderr
    assert not out.exists()


def test_never_overwrites(tmp_path: Path) -> None:
    source = tmp_path / "m.gguf"
    _write_gguf(source)
    original = source.read_bytes()
    result = _flip(source, source, "--tensor", TARGET, "--bits", "1")
    assert result.returncode != 0
    assert "exists" in result.stderr
    assert source.read_bytes() == original


def test_refuses_a_file_that_is_not_gguf(tmp_path: Path) -> None:
    source = tmp_path / "m.gguf"
    source.write_bytes(b"GGML" + bytes(60))
    result = _flip(source, tmp_path / "o.gguf", "--tensor", TARGET, "--bits", "1")
    assert result.returncode != 0
    assert "not a GGUF" in result.stderr
