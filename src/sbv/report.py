"""Plain summary of a run, and token-by-token comparison of runs. No verdicts."""

import shlex
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from sbv.cases import MECHANISMS
from sbv.store import read_run
from sbv.tally import Tally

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


def _repeat_lines(records: Sequence[Record]) -> Iterator[str]:
    first: dict[str, Record] = {}
    tally = Tally()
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


def _stateful_turns(records: Sequence[Record]) -> Iterator[tuple[Record, Record]]:
    for record in records:
        if _kind(record) == "stateful":
            yield from ((record, turn) for turn in record["turns"])


def _state_lines(records: Sequence[Record]) -> Iterator[str]:
    """Each replay against the stateful turn it replays, and the evidence of state."""
    replays = [r for r in records if _kind(r) == "replay"]
    if replays:
        yield "stateful vs replay:"
        yield from _replay_lines(records, replays)
    else:
        yield "stateful vs replay: no replay records"
    yield from _evidence_lines(records)


def _replay_lines(records: Sequence[Record], replays: Sequence[Record]) -> Iterator[str]:
    by_key = {record["key"]: record for record in records}
    tally, shifts = Tally(), []
    for replay in (r for r in replays if r["status"] == "ok"):
        (turn,) = replay["turns"]
        stateful = by_key.get(replay["replay_of"]["key"], {"turns": []})
        source = next((t for t in stateful["turns"] if t["index"] == turn["index"]), None)
        if source is None:
            yield f"  {replay['key']}: stateful turn {turn['index']} not found, not compared"
            continue
        yield from tally.compare(f"  {replay['key']} turn {turn['index']}", source, turn)
        if source.get("context_shifts") != turn.get("context_shifts"):
            shifts.append(
                f"    {replay['key']} turn {turn['index']}: stateful {source.get('context_shifts')}"
                f" vs replay {turn.get('context_shifts')}"
            )
    yield f"  {tally.line()}"
    yield f"  identical pairs: {tally.identical_pairs}/{tally.pairs}"
    yield f"  skipped replays: {sum(r['status'] == 'skipped' for r in replays)}"
    yield f"  context shift mismatches: {len(shifts)}"
    yield from shifts


def _evidence_lines(records: Sequence[Record]) -> Iterator[str]:
    turns = list(_stateful_turns(records))
    yield "  exercised: " + ", ".join(
        f"{m} {sum(m in t.get('exercised', ()) for _, t in turns)}" for m in MECHANISMS
    )
    replayed = [(r, t) for r, t in turns if t.get("replayed")]
    missing = [(r, t) for r, t in replayed if t.get("not_exercised")]
    yield f"  not_exercised: {len(missing)} of {len(replayed)} replayed turn(s)"
    for record, turn in missing:
        expected = ", ".join(turn["expected"]) or "nothing"
        found = ", ".join(turn["exercised"]) or "nothing"
        yield f"    {record['key']} turn {turn['index']}: expected {expected}, exercised {found}"
    mismatches = [
        (r, t)
        for r, t in turns
        if "cache_n_expected" in t and t["cache_n"] != t["cache_n_expected"]
    ]
    yield f"  cache_n mismatches: {len(mismatches)}"
    for record, turn in mismatches:
        yield (
            f"    {record['key']} turn {turn['index']}: cache_n {turn['cache_n']}, "
            f"cache_n_expected {turn['cache_n_expected']}"
        )
    yield from _fault_lines(records)


def _fault_lines(records: Sequence[Record]) -> Iterator[str]:
    """Each corrupted slot file, with what the next restore did with it."""
    faults = []
    for record in (r for r in records if _kind(r) == "stateful"):
        events = [e for t in record["turns"] for e in t.get("state_events", ())]
        events += record.get("pending_events", [])
        for position, event in enumerate(events):
            if event["event"] != "corrupt":
                continue
            restore: Record = next((e for e in events[position:] if e["event"] == "restore"), {})
            outcomes: dict[object, str] = {
                True: "accepted",
                False: f"refused: {restore.get('message')}",
            }
            outcome = outcomes.get(restore.get("accepted"), "had no outcome")
            for change in event["changes"]:
                faults.append(
                    f"    {record['key']}: {event['filename']} offset {change['offset']}: "
                    f"{change['old']} -> {change['new']}; restore {outcome}"
                )
    yield f"  slot faults: {len(faults)}"
    yield from faults


def _flags(argv: Sequence[str]) -> dict[str, str]:
    """Each flag of a server command with its value, or "" for a switch."""
    return {
        arg: argv[i + 1] if i + 1 < len(argv) and not argv[i + 1].startswith("--") else ""
        for i, arg in enumerate(argv)
        if arg.startswith("--")
    }


def _cross_config_lines(records: Sequence[Record]) -> Iterator[str]:
    """Every configuration against the run's first, case by case. Stateful records only."""
    groups = list(_configs([r for r in records if _kind(r) == "stateful"]).items())
    if len(groups) < 2:
        yield "cross-config: one configuration, nothing to pair"
        return
    yield "cross-config:"
    (first_id, first), *others = groups
    baseline = {(r["case_id"], r["repeat"]): r for r in first}
    for config_id, group in others:
        yield f"  {first_id} vs {config_id}"
        a, b = _flags(first[0]["server_args"]), _flags(group[0]["server_args"])
        for flag in sorted((a.keys() | b.keys()) - {"--port"}):
            if a.get(flag) != b.get(flag):
                yield f"    {flag}: {a.get(flag, '(absent)')} vs {b.get(flag, '(absent)')}"
        tally = Tally()
        for record in group:
            other = baseline.get((record["case_id"], record["repeat"]))
            if other is not None:
                yield from ("  " + line for line in tally.add(record["key"], other, record))
        yield f"    comparable turns: {tally.pairs}; prompt ids differ: {tally.prompt_mismatches}"
        yield f"    {tally.line()}"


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
    lines += ["", *_state_lines(records), "", *_cross_config_lines(records)]
    return "\n".join(lines)


def _differences(a: Mapping[str, Any], b: Mapping[str, Any], fields: Sequence[str]) -> list[str]:
    return [f"  {f}: {a.get(f)} vs {b.get(f)}" for f in fields if a.get(f) != b.get(f)]


def _require_comparable(
    a: Mapping[str, Any], b: Mapping[str, Any], *, same_engine: bool = True
) -> None:
    # The machine block is compared as well as its fingerprint, so an edited block is caught.
    machine = _differences(a["machine"], b["machine"], sorted(a["machine"] | b["machine"]))
    machine += _differences(a, b, ["machine_fingerprint"])
    if machine:
        raise ComparisonRefused("\n".join(["refusing to compare: different machine", *machine]))
    if not same_engine:
        return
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
    tally = Tally()
    for position, record in left.items():
        if position in right:
            lines += tally.add(record["key"], record, right[position])
        else:
            lines.append(f"  {record['key']}: only in A")
    lines += [f"  {r['key']}: only in B" for p, r in right.items() if p not in left]
    lines.append(f"  {tally.line()}")
    return "\n".join(lines)
