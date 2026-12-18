"""Corrupting chosen bytes of a saved slot file."""

import hashlib
from pathlib import Path

import pytest

from sbv.errors import ProbeError
from sbv.slotfile import corrupt

DATA = bytes([0x67, 0x67, 0x73, 0x71, 0x01, 0x80])


@pytest.fixture
def slot(tmp_path: Path) -> Path:
    path = tmp_path / "c.slot"
    path.write_bytes(DATA)
    return path


@pytest.mark.parametrize(
    ("offset", "position"), [(0, 0), (4, 4), (5, 5), (-1, 5), (-2, 4), (-6, 0)]
)
def test_one_byte_is_xored_and_recorded_at_its_absolute_offset(
    slot: Path, offset: int, position: int
) -> None:
    event = corrupt(slot, offset, 0xFF)
    expected = bytearray(DATA)
    expected[position] ^= 0xFF
    assert slot.read_bytes() == expected
    assert event == {
        "event": "corrupt",
        "filename": "c.slot",
        "changes": [{"offset": position, "old": DATA[position], "new": DATA[position] ^ 0xFF}],
        "sha256_before": hashlib.sha256(DATA).hexdigest(),
        "sha256_after": hashlib.sha256(expected).hexdigest(),
    }


def test_xor_with_one_flips_the_lowest_bit(slot: Path) -> None:
    (change,) = corrupt(slot, 4, 1)["changes"]
    assert (change["old"], change["new"]) == (1, 0)


@pytest.mark.parametrize("offset", [6, 100, -7, -100])
def test_an_offset_outside_the_file_is_a_probe_error_and_changes_nothing(
    slot: Path, offset: int
) -> None:
    with pytest.raises(ProbeError, match=rf"offset {offset} is outside c\.slot, which has 6 bytes"):
        corrupt(slot, offset, 0xFF)
    assert slot.read_bytes() == DATA
