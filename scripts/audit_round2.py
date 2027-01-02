"""Read-only audit of one T8 round-2 output directory, made from the raw repro records.

Usage: uv run python scripts/audit_round2.py OUT_DIR

Reports what the round-2 summary does not show: index lists missing from a completion, any
non-finite log-prob anywhere in a record (also after the first divergence, and on the fixed
side), and model or LoRA hashes that differ from scripts/models.tsv. Changes nothing.
Exit code: 0 clean, 1 something to look at, 2 the directory cannot be audited.
"""

import argparse
import json
import math
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

_MODELS_TSV = Path(__file__).resolve().parent / "models.tsv"
# The key that marks a completion, and the prefix of that completion's index lists.
_COMPLETION_KEYS = {"generated_token_ids": "", "stream_tokens": "stream_"}
_INDEX_LISTS = ("null_indexes", "ambiguous_indexes", "non_finite_indexes")


def declared_hashes(manifest: Path) -> dict[tuple[str, str], str]:
    rows = (line.split("\t") for line in manifest.read_text(encoding="utf-8").splitlines())
    return {(row[0], row[1]): row[5] for row in rows if len(row) == 6 and row[0][:1] != "#"}


def completions(node: object, path: str = "") -> Iterator[tuple[str, str, Mapping[str, Any]]]:
    """Every completion in a record, with its path and index-list prefix."""
    if isinstance(node, Mapping):
        for key, prefix in _COMPLETION_KEYS.items():
            if isinstance(node.get(key), list):
                yield path or "record", prefix, node
        for key, value in node.items():
            yield from completions(value, f"{path}.{key}" if path else str(key))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from completions(value, f"{path}[{index}]")


def _raw_non_finite(node: object) -> bool:
    if isinstance(node, float):
        return not math.isfinite(node)
    if isinstance(node, Mapping):
        return any(map(_raw_non_finite, node.values()))
    return isinstance(node, list) and any(map(_raw_non_finite, node))


def audit_record(record: Mapping[str, Any]) -> tuple[int, list[str]]:
    """How many completions the record holds, and what is wrong with them."""
    findings, count = [], 0
    for path, prefix, completion in completions(record):
        count += 1
        for name in _INDEX_LISTS:
            if not isinstance(completion.get(prefix + name), list):
                findings.append(f"{path}: {prefix}{name} is missing")
        marked = completion.get(f"{prefix}non_finite_indexes")
        if marked:
            findings.append(f"{path}: NON-FINITE at token indexes {marked}")
    if _raw_non_finite(record):
        findings.append("record holds a raw NaN or Inf")
    if not count:
        findings.append("no completion found")
    return count, findings


def _hash_findings(
    entry: Mapping[str, Any], record: Mapping[str, Any], declared: Mapping[tuple[str, str], str]
) -> Iterator[str]:
    for name, quant, field in (
        ("model_name", "model_quant", "model_sha256"),
        ("lora_name", "lora_quant", "lora_sha256"),
    ):
        # Candidate 9 makes its own LoRA, so its entries name none and there is no declared hash.
        if field == "lora_sha256" and name not in entry:
            continue
        expected = declared.get((str(entry.get(name)), str(entry.get(quant))))
        if expected is None or record.get(field) != expected:
            yield f"{field} is {record.get(field)}, scripts/models.tsv says {expected}"


def audit(out_dir: Path, declared: Mapping[tuple[str, str], str]) -> int:
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    print(f"audit {out_dir.name}: git_head {manifest.get('git_head')}")
    total = 0
    for entry in manifest["entries"]:
        label = f"#{entry['candidate']} [{entry['variant']}] {entry['side']}"
        if entry["status"] == "skipped_unreproduced_in_t6":
            print(f"{label}: skipped, not run")
            continue
        if entry["status"] != "ok":
            print(f"{label}: status {entry['status']}")
            total += 1
            continue
        # Resolved from the directory given, so a moved archive can be audited too.
        base = Path(entry["out_base"])
        index_path = out_dir / base.parent.name / base.name
        index = json.loads(index_path.read_text(encoding="utf-8"))
        completion_count, findings = 0, []
        for item in index["entries"]:
            record = json.loads((index_path.parent / item["out"]).read_text(encoding="utf-8"))
            count, problems = audit_record(record)
            completion_count += count
            problems += _hash_findings(entry, record, declared)
            findings += [f"  {item['prompt_id']}: {problem}" for problem in problems]
        records = len(index["entries"])
        if not records:
            findings.append("  no records")
        print(
            f"{label}: {records} records, {completion_count} completions, {len(findings)} findings"
        )
        for line in findings:
            print(line)
        total += len(findings)
    print(f"{'CLEAN' if total == 0 else 'LOOK'}: {total} findings")
    return 1 if total else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    try:
        return audit(args.out_dir, declared_hashes(_MODELS_TSV))
    except (OSError, KeyError, TypeError, ValueError) as error:
        print(f"error: cannot audit {args.out_dir}: {error!r}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
