"""Plain summary of a run, and token-by-token comparison of runs. No verdicts."""

import shlex
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path
from typing import Any

from sbv.store import read_run

Record = Mapping[str, Any]
_BUILD_INFO_FIELDS = ("backend", "binary_sha256", "cmake_args")
_BUILD_FIELDS = ("cuda_toolkit_version", "cxx_compiler", "devices")


class ComparisonRefused(RuntimeError):
    """The two runs differ in a way that makes a token comparison meaningless."""


def _kind(record: Record) -> str:
    # Schema 1 records were all stateful and have no kind.
    kind: str = record.get("kind", "stateful")
    return kind


def _configs(records: Sequence[Record]) -> dict[str, list[Record]]:
    grouped: dict[str, list[Record]] = {}
    for record in records:
        grouped.setdefault(record["config_id"], []).append(record)
    return grouped


def _greedy_violations(record: Record) -> Iterator[str]:
    """Tokens whose logprob is lower than the best finite logprob among their candidates."""
    for turn in record["turns"]:
        columns = (turn["generated_token_ids"], turn["logprobs"], turn["top_logprobs"])
        for index, (token, logprob, top) in enumerate(zip(*columns, strict=True)):
            finite = [c for c in top or () if c["logprob"] is not None]
            if logprob is None or not finite:
                continue
            best = max(finite, key=lambda candidate: float(candidate["logprob"]))
            if logprob < best["logprob"]:
                yield (
                    f"{record['key']} turn {turn['index']} token {index}: id {token} "
                    f"logprob {logprob}, top id {best['id']} logprob {best['logprob']}"
                )


@dataclass
class _Tally:
    """Token-by-token agreement over any number of record pairs."""

    pairs: int = 0
    tokens: int = 0
    identical: int = 0
    probability_differences: int = 0

    def add(self, label: str, a: Record, b: Record) -> Iterator[str]:
        """Count one pair of records. Yields a line for anything that is not identical."""
        for side, record in (("A", a), ("B", b)):
            if record["error"]:
                yield f"  {label}: error in {side} ({record['error']['type']}), not compared"
                return
            if record["status"] == "skipped":
                yield f"  {label}: skipped in {side}, not compared"
                return
        if len(a["turns"]) != len(b["turns"]):
            yield f"  {label}: {len(a['turns'])} vs {len(b['turns'])} turns, not compared"
            return
        for left, right in zip(a["turns"], b["turns"], strict=True):
            where = f"  {label} turn {left['index']}"
            if left["prompt_token_ids"] != right["prompt_token_ids"]:
                yield f"{where}: prompt token ids differ, not compared"
                continue
            self.pairs += 1
            yield from self._compare_turn(where, left, right)

    def _compare_turn(self, where: str, left: Record, right: Record) -> Iterator[str]:
        ours, theirs = left["generated_token_ids"], right["generated_token_ids"]
        self.tokens += max(len(ours), len(theirs))
        for index, (x, y) in enumerate(zip_longest(ours, theirs, fillvalue="end")):
            if x != y:
                yield f"{where}: first divergent token at index {index}: {x} vs {y}"
                return
            # Only counted up to a divergence: after it the two contexts differ.
            self.identical += 1
            self.probability_differences += (
                left["logprobs"][index] != right["logprobs"][index]
                or left["top_logprobs"][index] != right["top_logprobs"][index]
            )

    def line(self) -> str:
        if not self.pairs:
            return "no pairs compared"
        counts = f"identical {self.identical}/{self.tokens} tokens in {self.pairs} pair(s)"
        if self.probability_differences:
            return f"{counts}; logprobs or top-k differ at {self.probability_differences} token(s)"
        return f"{counts}; logprobs and top-k identical on those tokens"


def _repeat_lines(records: Sequence[Record]) -> Iterator[str]:
    first: dict[str, Record] = {}
    tally = _Tally()
    # A replay is compared with its stateful turn, never with another repeat.
    for record in (r for r in records if _kind(r) == "stateful"):
        baseline = first.setdefault(record["case_id"], record)
        if baseline is not record:
            label = f"{record['case_id']} repeat {baseline['repeat']} vs {record['repeat']}"
            yield from tally.add(label, baseline, record)
    yield f"  repeats: {tally.line()}"


def _config_lines(config_id: str, records: Sequence[Record]) -> Iterator[str]:
    turns = [turn for record in records for turn in record["turns"]]

    def count(field: str) -> int:
        return sum(len(turn[field]) for turn in turns)

    tops = [len(top) for turn in turns for top in turn["top_logprobs"] if top is not None]
    yield f"config {config_id}"
    yield f"  server: {shlex.join(records[0]['server_args'])}"
    yield f"  seed: {', '.join(str(seed) for seed in sorted({r['seed'] for r in records}))}"
    yield from _record_counts(records)
    tokens = sum(len(turn["generated_token_ids"]) for turn in turns)
    spread = f"{min(tops)}-{max(tops)} candidates each" if tops else "no candidates"
    yield f"  tokens: {tokens}; with top-k logprobs: {len(tops)} ({spread})"
    yield (
        f"  null: {count('null_indexes')}  ambiguous: {count('ambiguous_indexes')}  "
        f"non-finite: {count('non_finite_indexes')}  "
        f"truncated turns: {sum(turn['truncated'] for turn in turns)}"
    )
    violations = [line for record in records for line in _greedy_violations(record)]
    yield f"  greedy violations: {len(violations)}"
    for line in violations:
        yield f"    {line}"
    for record in records:
        if record["error"]:
            error = record["error"]
            yield f"  error: {record['key']} {error['type']}: {error['message']}"
        if record["status"] == "skipped":
            yield f"  skipped: {record['key']}: {record['reason']}"
    yield from _repeat_lines(records)


def _record_counts(records: Sequence[Record]) -> Iterator[str]:
    def count(kind: str, status: str) -> int:
        return sum(_kind(r) == kind and r["status"] == status for r in records)

    stateful = sum(_kind(r) == "stateful" for r in records)
    yield (
        f"  cases x repeats: {stateful} records, {count('stateful', 'ok')} ok, "
        f"{count('stateful', 'error')} error"
    )
    yield (
        f"  replays: {len(records) - stateful} records, {count('replay', 'ok')} ok, "
        f"{count('replay', 'error')} error, {count('replay', 'skipped')} skipped"
    )


def _header_lines(
    directory: Path, manifest: Mapping[str, Any], records: Sequence[Record], torn: bytes
) -> Iterator[str]:
    build, model = manifest["build"], manifest["model"]
    info = build["build_info"]
    planned = len(manifest["plan"])
    yield f"run: {directory}"
    incomplete = "" if len(records) == planned else " (incomplete)"
    yield f"records: {len(records)}/{planned}{incomplete}"
    if torn:
        yield "the last line is incomplete; resuming the run will quarantine it"
    quarantined = sorted(path.name for path in directory.glob("records.jsonl.torn-*"))
    yield f"torn lines quarantined: {', '.join(quarantined) or 'none'}"
    yield f"sbv: {manifest['sbv_version']} commit {manifest['sbv_git_commit']}"
    yield f"sbv source sha256: {manifest['sbv_source_sha256']}"
    if manifest["sbv_git_dirty"] is not False:
        yield (
            f"LIMITATION: sbv_git_dirty is {manifest['sbv_git_dirty']}, so the recorded commit "
            "may not be the code that produced these records"
        )
    yield f"engine commit: {info.get('commit')}"
    for field in _BUILD_INFO_FIELDS:
        yield f"{field}: {info.get(field)}"
    for field in _BUILD_FIELDS:
        yield f"{field}: {build.get(field)}"
    yield f"model: {model['name']} {model['quant']} sha256 {model['sha256']}"
    machine = manifest["machine"]
    yield (
        f"machine {manifest['machine_fingerprint']}: {machine['cpu_model']} | "
        f"{machine['gpu_name']} | driver {machine['nvidia_driver_version']}"
    )


def summary(directory: Path) -> str:
    manifest, records, torn = read_run(directory)
    lines = list(_header_lines(directory, manifest, records, torn))
    for config_id, group in _configs(records).items():
        lines += ["", *_config_lines(config_id, group)]
    return "\n".join(lines)


def _differences(a: Mapping[str, Any], b: Mapping[str, Any], fields: Sequence[str]) -> list[str]:
    return [f"  {f}: {a.get(f)} vs {b.get(f)}" for f in fields if a.get(f) != b.get(f)]


def _require_comparable(a: Mapping[str, Any], b: Mapping[str, Any]) -> None:
    # The machine block is compared as well as its fingerprint, so an edited block is caught.
    machine = _differences(a["machine"], b["machine"], sorted(a["machine"] | b["machine"]))
    machine += _differences(a, b, ["machine_fingerprint"])
    if machine:
        raise ComparisonRefused("\n".join(["refusing to compare: different machine", *machine]))
    commit = _differences(a["build"]["build_info"], b["build"]["build_info"], ["commit"])
    if commit:
        raise ComparisonRefused(
            "\n".join(["refusing to compare: different engine commit", *commit])
        )


Position = tuple[int, str, int, str, int | None]


def _by_position(records: Sequence[Record]) -> dict[Position, Record]:
    """Records keyed by configuration position, because a configuration id includes the backend.
    A replay is keyed by the turn it replays, so it never takes its stateful record's place."""
    return {
        (
            position,
            record["case_id"],
            record["repeat"],
            _kind(record),
            record["replay_of"]["turn_index"] if _kind(record) == "replay" else None,
        ): record
        for position, group in enumerate(_configs(records).values())
        for record in group
    }


def comparison(first: Path, second: Path) -> str:
    manifest_a, records_a, _ = read_run(first)
    manifest_b, records_b, _ = read_run(second)
    _require_comparable(manifest_a, manifest_b)
    differences = [
        *_differences(
            manifest_a["build"]["build_info"], manifest_b["build"]["build_info"], _BUILD_INFO_FIELDS
        ),
        *_differences(manifest_a["build"], manifest_b["build"], _BUILD_FIELDS),
        *_differences(manifest_a["model"], manifest_b["model"], ["name", "quant", "sha256"]),
        *_differences(
            manifest_a, manifest_b, ["config_digest", "sbv_git_commit", "sbv_source_sha256"]
        ),
    ]
    lines = [f"A: {first}", f"B: {second}", "differences:", *(differences or ["  none"]), "tokens:"]
    left, right = _by_position(records_a), _by_position(records_b)
    tally = _Tally()
    for position, record in left.items():
        if position in right:
            lines += tally.add(record["key"], record, right[position])
        else:
            lines.append(f"  {record['key']}: only in A")
    lines += [f"  {r['key']}: only in B" for p, r in right.items() if p not in left]
    lines.append(f"  {tally.line()}")
    return "\n".join(lines)
