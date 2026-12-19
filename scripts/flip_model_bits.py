#!/usr/bin/env python3
"""Copy a GGUF model with k bits of one named tensor flipped, and record every change.

Usage: scripts/flip_model_bits.py MODEL OUT --tensor NAME --bits K [--seed S]

Writes OUT and OUT.json. MODEL is only read. Standard library only.
"""

import argparse
import hashlib
import json
import random
import struct
import sys
from pathlib import Path
from typing import Any, BinaryIO

# ggml type id -> (name, elements per block, bytes per block). Ids from ggml/include/ggml.h and
# sizes from the static_asserts in ggml/src/ggml-common.h at the pinned commit 1579b02.
GGML_TYPES = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    30: ("BF16", 1, 2),
}
# GGUF metadata scalar types (ggml/include/gguf.h): 8 is a string and 9 an array.
SCALARS = {
    0: "B",
    1: "b",
    2: "H",
    3: "h",
    4: "I",
    5: "i",
    6: "f",
    7: "?",
    10: "Q",
    11: "q",
    12: "d",
}
DEFAULT_ALIGNMENT = 32


class GGUFError(ValueError):
    pass


def _read(f: BinaryIO, fmt: str) -> Any:
    size = struct.calcsize("<" + fmt)
    data = f.read(size)
    if len(data) != size:
        raise GGUFError(f"{f.name}: file ends inside the header")
    return struct.unpack("<" + fmt, data)[0]


def _string(f: BinaryIO) -> str:
    size = _read(f, "Q")
    return f.read(size).decode()


def _value(f: BinaryIO, kind: int) -> Any:
    if kind == 8:
        return _string(f)
    if kind == 9:
        item, count = _read(f, "I"), _read(f, "Q")
        return [_value(f, item) for _ in range(count)]
    if kind not in SCALARS:
        raise GGUFError(f"{f.name}: unknown metadata type {kind}")
    return _read(f, SCALARS[kind])


def read_tensors(path: Path) -> tuple[int, dict[str, tuple[int, int, int]]]:
    """Return the data section's offset and, per tensor, (ggml type, relative offset, bytes)."""
    with path.open("rb") as f:
        if f.read(4) != b"GGUF":
            raise GGUFError(f"{path} is not a GGUF file")
        version, n_tensors, n_kv = _read(f, "I"), _read(f, "Q"), _read(f, "Q")
        if version != 3:
            raise GGUFError(f"{path}: GGUF version {version}, only 3 is supported")
        alignment = DEFAULT_ALIGNMENT
        for _ in range(n_kv):
            key, kind = _string(f), _read(f, "I")
            value = _value(f, kind)
            if key == "general.alignment":
                alignment = value
        tensors = {}
        for _ in range(n_tensors):
            name, n_dims = _string(f), _read(f, "I")
            dims = [_read(f, "Q") for _ in range(n_dims)]
            kind, offset = _read(f, "I"), _read(f, "Q")
            tensors[name] = (kind, offset, _nbytes(name, kind, dims))
        start = -(-f.tell() // alignment) * alignment
    _check_layout(path, start, tensors)
    return start, tensors


def _nbytes(name: str, kind: int, dims: list[int]) -> int:
    if kind not in GGML_TYPES:
        raise GGUFError(f"tensor {name}: ggml type {kind} is not in the size table")
    _, block, size = GGML_TYPES[kind]
    if dims[0] % block:
        raise GGUFError(f"tensor {name}: row of {dims[0]} is not a multiple of {block}")
    count = 1
    for dim in dims:
        count *= dim
    return count // block * size


def _check_layout(path: Path, start: int, tensors: dict[str, tuple[int, int, int]]) -> None:
    """Each tensor must end before the next begins, which catches a wrong size table."""
    ends = sorted((offset, offset + nbytes, name) for name, (_, offset, nbytes) in tensors.items())
    limits = [nxt for nxt, _, _ in ends[1:]] + [path.stat().st_size - start]
    for (_, end, name), limit in zip(ends, limits, strict=True):
        if end > limit:
            raise GGUFError(f"tensor {name} would end at {end}, past {limit}")


def flip(source: Path, out: Path, tensor: str, bits: int, seed: int) -> dict[str, Any]:
    start, tensors = read_tensors(source)
    if tensor not in tensors:
        raise GGUFError(f"{source} has no tensor {tensor}")
    kind, offset, nbytes = tensors[tensor]
    if not 1 <= bits <= nbytes * 8:
        raise GGUFError(f"--bits must be at least 1 and at most {nbytes * 8} bits, got {bits}")
    data = bytearray(source.read_bytes())
    before = hashlib.sha256(data).hexdigest()
    flips = []
    for index in random.Random(seed).sample(range(nbytes * 8), bits):
        position, bit = start + offset + index // 8, index % 8
        old = data[position]
        data[position] ^= 1 << bit
        flips.append({"offset": position, "bit": bit, "old": old, "new": data[position]})
    with out.open("xb") as f:
        f.write(data)
    return {
        "source": source.name,
        "tensor": tensor,
        "type": GGML_TYPES[kind][0],
        "data_offset": start + offset,
        "nbytes": nbytes,
        "seed": seed,
        "bits": bits,
        "flips": flips,
        "sha256_before": before,
        "sha256_after": hashlib.sha256(data).hexdigest(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--tensor", required=True)
    parser.add_argument("--bits", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    record_path = Path(f"{args.out}.json")
    for path in (args.out, record_path):
        if path.exists():
            print(f"error: {path} exists; refusing to overwrite it", file=sys.stderr)
            return 1
    try:
        record = flip(args.model, args.out, args.tensor, args.bits, args.seed)
    except (GGUFError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    record_path.write_text(json.dumps(record, indent=1) + "\n")
    print(f"{args.out}: {args.bits} bit(s) of {args.tensor}, sha256 {record['sha256_after']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
