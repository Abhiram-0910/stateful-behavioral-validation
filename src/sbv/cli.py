"""Command-line entry point."""

import argparse
import json
import logging
import signal
import sys
import tomllib
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, replace
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from types import FrameType

from sbv import __version__
from sbv.cases import Complete, parse_cases
from sbv.config import _expand_server
from sbv.errors import ConfigError
from sbv.heldout import BandCounts, evaluate_heldout
from sbv.provenance import ProvenanceError
from sbv.report import ComparisonRefused, _require_comparable, comparison, summary
from sbv.runner import dry_run_commands, run_experiment
from sbv.store import StoreError, read_run
from sbv.tally import Record
from sbv.verdict import (
    RATE_ALPHA,
    Calibration,
    CalibrationError,
    CalibrationKey,
    ExcludedSample,
    Generation,
    Group,
    NoMatchingCalibration,
    Outcome,
    Pair,
    Server,
    Side,
    Verdict,
    fit_calibration,
    heldout_matching_key,
    is_fitting_prompt,
    judge_pairs,
)

D24 = (
    "From round 3 on, the negative-control criterion is the measured held-out false-positive "
    "rate with its exact 95% (Clopper\u2013Pearson) upper bound, which must be at most 5%. "
    "The point estimate is always reported."
)


def _exit_on_signal(number: int, _frame: FrameType | None) -> None:
    sys.exit(128 + number)


def _install_signal_handlers() -> None:
    # A background job of a non-interactive shell inherits SIGINT as ignored, and Python
    # then never raises KeyboardInterrupt. SIGTERM would otherwise skip `finally` blocks,
    # which are what stops llama-server.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, _exit_on_signal)


def _run(args: argparse.Namespace) -> int:
    out: Path = args.out or Path("runs") / args.config.stem
    if args.dry_run:
        for config_id, command in dry_run_commands(args.config, out):
            print(f"# config {config_id}")
            print(command)
        return 0
    errors = run_experiment(args.config, out)
    if errors:
        print(f"sbv: {errors} error record(s) in {out}", file=sys.stderr)
    return 1 if errors else 0


def _report(args: argparse.Namespace) -> int:
    print(comparison(args.run, args.compare) if args.compare else summary(args.run))
    return 0


@dataclass(frozen=True)
class _VerdictRun:
    manifest: Record
    records: dict[str, Record]
    configs: dict[str, Server]
    work: tuple[tuple[str, int], ...]
    turn_lengths: dict[str, tuple[int | None, ...]]
    step_patterns: dict[str, tuple[str, ...]]
    replays: dict[tuple[str, int], str]
    sides: dict[tuple[str, int], Side]

    @property
    def engine_commit(self) -> str:
        commit: str = self.manifest["build"]["build_info"]["commit"]
        return commit

    def side(self, key: str, turn: int) -> Side:
        side = self.sides.get((key, turn))
        return side if side is not None else Side(key, error=_record_error(self.records.get(key)))

    def provenance(self, key: str) -> Record | None:
        record = self.records.get(key)
        if record is None:
            return None
        return {
            **{field: record.get(field) for field in ("engine", "model", "seed", "server_args")},
            "cmake_args": self.manifest["build"]["build_info"].get("cmake_args"),
        }


def _record_error(record: Record | None) -> str | None:
    if record is None or (record.get("error") is None and record["status"] != "error"):
        return None
    return str(record.get("error") or "error record")


def _generation(turn: Record) -> Generation:
    tokens = tuple(turn["generated_token_ids"])
    stopped_at_eos = turn.get("stop_type") == "eos"
    eos = turn.get("eos_token_id") if stopped_at_eos else None
    if eos is None and tokens and stopped_at_eos:
        # T3 stores the sampled EOS in the token stream, including when it emits no text.
        eos = tokens[-1]
    return Generation(
        tuple(turn["prompt_token_ids"]),
        turn["request"],
        tokens,
        tuple(turn["logprobs"]),
        tuple(
            None
            if top is None
            else tuple((candidate["id"], candidate["logprob"]) for candidate in top)
            for top in turn["top_logprobs"]
        ),
        eos_token_id=eos,
        # Ambiguous or unassigned entries can only identify a possible owner.
        non_finite_indexes=frozenset(turn.get("non_finite_indexes", ())).difference(
            turn.get("null_indexes", ())
        ),
        stopped_at_eos=stopped_at_eos,
    )


def _sides(records: Sequence[Record]) -> dict[tuple[str, int], Side]:
    groups: dict[tuple[str, str, str, int], list[tuple[Record, Generation]]] = {}
    for record in records:
        if record["status"] != "ok" or _record_error(record) is not None:
            continue
        for turn in record["turns"]:
            group = (
                record["config_id"],
                record["case_id"],
                record.get("kind", "stateful"),
                turn["index"],
            )
            groups.setdefault(group, []).append((record, _generation(turn)))
    return {
        (record["key"], index): Side(
            record["key"],
            generation,
            repeats=tuple(other for row, other in turns if row["repeat"] != record["repeat"]),
        )
        for (_, _, _, index), turns in groups.items()
        for record, generation in turns
    }


def _replay_links(plan: Sequence[str], records: Sequence[Record]) -> dict[tuple[str, int], str]:
    actual = {
        (row["replay_of"]["key"], row["replay_of"]["turn_index"]): row["key"]
        for row in records
        if row.get("kind") == "replay"
    }
    seen = set(actual.values())
    keys = (*plan, *(key for row in records for key in row.get("replays", ())))
    links: dict[tuple[str, int], str] = {}
    for key in keys:
        source, _, suffix = key.rpartition(":replay-")
        if source and key not in seen:
            links[source, int(suffix)] = key
    # The actual link takes precedence over the planned replay key.
    return links | actual


def _read_verdict_run(path: Path) -> _VerdictRun:
    manifest, records, _ = read_run(path)
    plan: list[str] = manifest["plan"]
    try:
        config = tomllib.loads(manifest["config_toml"])
        settings = _expand_server(config["server"])
        cases = parse_cases(config["cases"])
        stateful = [key.split(":") for key in plan if key.count(":") == 2]
        config_ids = dict.fromkeys(config_id for config_id, _, _ in stateful)
        backend: str = manifest["build"]["build_info"]["backend"]
        configs = {
            config_id: Server(backend, asdict(server))
            for config_id, server in zip(config_ids, settings, strict=True)
        }
        work = tuple(dict.fromkeys((case_id, int(repeat)) for _, case_id, repeat in stateful))
        default_length: int | None = config.get("run", {}).get("n_predict")
        lengths = {
            case.id: tuple(
                default_length if step.n_predict is None else step.n_predict
                for step in case.steps
                if isinstance(step, Complete)
            )
            for case in cases
        }
        return _VerdictRun(
            manifest,
            {r["key"]: r for r in records},
            configs,
            work,
            lengths,
            {
                case.id: tuple(step.do for step in case.steps if step.do != "corrupt")
                for case in cases
            },
            _replay_links(plan, records),
            _sides(records),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise StoreError(f"{path}: invalid verdict input: {error}") from error


def _case_probe(case: str) -> str:
    prefix = case.partition("-")[0]
    return prefix.upper() if prefix.startswith("p") and prefix[1:].isdigit() else case


def _cross_probe(left: Server, right: Server, case: str) -> str:
    if any(
        left.settings[field] != right.settings[field] for field in ("cache_type_k", "cache_type_v")
    ):
        return "P4"
    if left.settings["flash_attn"] != right.settings["flash_attn"]:
        return "P3"
    return _case_probe(case)


def _not_exercised(run: _VerdictRun, key: str, index: int) -> bool:
    record = run.records.get(key)
    return record is not None and any(
        turn["index"] == index and turn.get("not_exercised", False) for turn in record["turns"]
    )


def _cross_pairs(run: _VerdictRun, *, calibration: bool = False) -> Iterator[Pair]:
    configs = list(run.configs)
    config_pairs = (
        combinations(configs, 2) if calibration else ((configs[0], b) for b in configs[1:])
    )
    for a, b in config_pairs:
        server_a, server_b = run.configs[a], run.configs[b]
        for case, repeat in run.work:
            group = Group(_cross_probe(server_a, server_b, case), "cross_config", (a, b))
            key_a, key_b = f"{a}:{case}:{repeat}", f"{b}:{case}:{repeat}"
            for index, length in enumerate(run.turn_lengths[case]):
                not_exercised = _not_exercised(run, key_a, index) or _not_exercised(
                    run, key_b, index
                )
                yield Pair(
                    group,
                    case,
                    server_a,
                    server_b,
                    run.side(key_a, index),
                    run.side(key_b, index),
                    not_exercised=not_exercised,
                    turn_index=index,
                    planned_n_predict=length,
                )


def _replay_pairs(run: _VerdictRun) -> Iterator[Pair]:
    for (source, index), replay in run.replays.items():
        config, case, _ = source.split(":")
        server = run.configs[config]
        group = Group(_case_probe(case), "replay", (config, config))
        yield Pair(
            group,
            case,
            server,
            server,
            run.side(source, index),
            run.side(replay, index),
            not_exercised=_not_exercised(run, source, index),
            turn_index=index,
            planned_n_predict=run.turn_lengths[case][index],
            step_pattern=run.step_patterns[case],
        )


def _calibration_pairs(run: _VerdictRun) -> Iterator[Pair]:
    return _replay_pairs(run) if run.replays else _cross_pairs(run, calibration=True)


def _model_pairs(original: _VerdictRun, changed: _VerdictRun) -> Iterator[Pair]:
    matches = {
        a: b
        for a, left in original.configs.items()
        for b, right in changed.configs.items()
        if left == right
    }
    for config in sorted(original.configs.keys() - matches.keys()):
        print(f"model: original configuration {config} has no match")
    for config in sorted(changed.configs.keys() - set(matches.values())):
        print(f"model: changed configuration {config} has no match")
    work = dict.fromkeys((*original.work, *changed.work))
    for a, b in matches.items():
        group = Group("bit-flip", "model", (a, b))
        for case, repeat in work:
            key_a, key_b = f"{a}:{case}:{repeat}", f"{b}:{case}:{repeat}"
            lengths = max(
                original.turn_lengths.get(case, ()), changed.turn_lengths.get(case, ()), key=len
            )
            for index, length in enumerate(lengths):
                yield Pair(
                    group,
                    case,
                    original.configs[a],
                    changed.configs[b],
                    original.side(key_a, index),
                    changed.side(key_b, index),
                    turn_index=index,
                    planned_n_predict=length,
                )


def _excluded_line(group: Group | None, exclusion: ExcludedSample) -> str:
    prefix = f"{group.probe} {group.kind} " if group else ""
    a, b = exclusion.keys
    return f"{prefix}excluded {a} vs {b}: {exclusion.outcome} ({exclusion.reason})"


def _verdict_row(
    runs: tuple[_VerdictRun, _VerdictRun],
    pair: Pair,
    result: Verdict,
    calibration: Calibration | None,
    calibration_engine_commit: str,
) -> Record:
    run, other = runs
    a, b = result.keys
    return {
        "probe": result.group.probe,
        "kind": result.group.kind,
        "configs": result.group.configs,
        "key_a": a,
        "key_b": b,
        "turn_index": pair.turn_index,
        "step_pattern": pair.step_pattern if pair.group.kind == "replay" else None,
        "n_predict": result.group.n_predict,
        **asdict(result.evidence),
        "outcome": result.outcome,
        "reason": result.reason,
        "logprob_only": result.logprob_only,
        "delta": result.delta,
        "delta_mu": result.delta_mu,
        "delta_mu_samples": result.delta_mu_samples,
        "margin_uncalibrated": result.margin_uncalibrated,
        "calibration_prompts": result.calibration_prompts,
        "calibration_rate": calibration.r0 if calibration is not None else None,
        "calibration_rate_prompts": calibration.prompts if calibration is not None else 0,
        "calibration_divergent_prompts": calibration.divergent_prompts
        if calibration is not None
        else 0,
        "p_value": result.p_value,
        "judged_engine_commit": run.engine_commit,
        "calibration_engine_commit": calibration_engine_commit,
        "provenance_a": run.provenance(a),
        "provenance_b": other.provenance(b),
    }


def _print_verdicts(
    pairs: Sequence[Pair], results: Sequence[Verdict], calibrations: dict[Group, Calibration | None]
) -> None:
    counts: dict[tuple[str, str], Counter[Outcome]] = {}
    tested: set[Group] = set()
    for pair, verdict in zip(pairs, results, strict=True):
        if verdict.reason == "early_eos":
            continue
        summary_key = verdict.group.probe, verdict.group.kind
        counts.setdefault(summary_key, Counter())[verdict.outcome] += 1
        if verdict.p_value is not None:
            tested.add(verdict.group)
        if verdict.reason == "no_matching_calibration":
            a, b = verdict.keys
            print(
                f"{verdict.group.probe} {verdict.group.kind} unmatched {a} vs {b} turn "
                f"{pair.turn_index} (n_predict={verdict.group.n_predict}): no matching calibration"
            )
    for (probe, kind), outcomes in counts.items():
        print(
            f"{probe} {kind}: " + " ".join(f"{outcome}={outcomes[outcome]}" for outcome in Outcome)
        )
    if any(group.kind == "model" for group in calibrations):
        print(
            "Pooled ubatch_size contrasts count a calibration prompt as divergent "
            "if any contrast diverges."
        )
    for group, band in calibrations.items():
        if band is not None and group not in tested:
            print(
                f"{group.probe} {group.kind} {group.configs} (n_predict={group.n_predict}): "
                "no eligible prompts for rate test"
            )


def _write_verdicts(path: Path, rows: Iterable[Record]) -> None:
    with TemporaryDirectory(prefix=".verdict-", dir=path) as temporary:
        staged = Path(temporary) / "verdicts.jsonl"
        with staged.open("w", encoding="utf-8") as file:
            for row in rows:
                file.write(json.dumps(row, allow_nan=False) + "\n")
        staged.replace(path / staged.name)


def _fit_bands(
    pairs: Sequence[Pair], samples: Sequence[Pair], reference: Sequence[Pair] | None
) -> dict[Group, Calibration | None]:
    bands: dict[Group, Calibration | None] = {}
    for pair in pairs:
        # Finite early stops are excluded, and D18 anomalies need no band.
        if pair.group in bands or pair.early_eos:
            continue
        candidates = reference if reference is not None and pair.group.kind == "replay" else samples
        try:
            band = fit_calibration(pair, candidates)
        except NoMatchingCalibration:
            if pair.group.n_predict != 1:
                raise
            bands[pair.group] = None
        else:
            bands[pair.group] = band
            for exclusion in band.excluded:
                if exclusion.reason != "early_eos":
                    print(_excluded_line(pair.group, exclusion))
    return {pair.group: bands.get(pair.group) for pair in pairs}


def _heldout_label(key: CalibrationKey) -> str:
    endpoints = sorted(
        ", ".join(f"{name}={value}" for name, value in sorted(endpoint))
        for endpoint in key.settings
    )
    label = f"{key.backend} {key.kind} n_predict={key.n_predict} " + " vs ".join(endpoints)
    if key.step_pattern:
        label += f" steps={','.join(key.step_pattern)} turn={key.turn_index}"
    return label


def _false_positive_line(name: str, counts: BandCounts, *, apply_d24: bool = False) -> str:
    upper = counts.upper
    if upper is None:
        line = f"{name} 0/0 (no eligible applications)"
        return f"{line} target <= 5% MISS" if apply_d24 else line
    rate = 100 * counts.false_positives / counts.total
    line = f"{name} {counts.false_positives}/{counts.total} ({rate:.2f}%, 95% upper {upper:.4%})"
    if apply_d24:
        status = "PASS" if counts.passes_d24 else "MISS"
        line += f" target <= 5% {status}"
    return line


def _print_early_eos(path: Path, pairs: Sequence[Pair], *, calibration: bool) -> None:
    totals: dict[str, list[str]] = defaultdict(list)
    sets: dict[CalibrationKey | Group, dict[str, list[str]]] = {}
    for pair in pairs:
        early = pair.excluded_by_early_eos
        if not calibration and not early:
            continue
        key = heldout_matching_key(pair) or pair.group
        exclusions = sets.setdefault(key, defaultdict(list))
        if not early:
            continue
        half = "fitting" if is_fitting_prompt(pair.case_id) else "held-out"
        cohort = half if calibration else "judged"
        totals[cohort].append(pair.case_id)
        exclusions[cohort].append(pair.case_id)
    cohorts = ("fitting", "held-out") if calibration else ("judged",)
    for cohort in cohorts:
        ids = totals[cohort]
        print(f"early EOS {path} {cohort} excluded text IDs={len(set(ids))} pairs={len(ids)}")
    for key, exclusions in sets.items():
        label = _heldout_label(key) if isinstance(key, CalibrationKey) else str(key)
        for cohort in cohorts:
            ids = exclusions[cohort]
            print(f"  {label} {cohort} excluded text IDs={len(set(ids))} pairs={len(ids)}")


def _reported_calibration_samples(path: Path, run: _VerdictRun) -> list[Pair]:
    pairs = list(_calibration_pairs(run))
    _print_early_eos(path, pairs, calibration=True)
    return pairs


def _heldout_run(path: Path) -> BandCounts:
    print(f"held-out {path}")
    samples = _reported_calibration_samples(path, _read_verdict_run(path))
    sets, tests = evaluate_heldout(samples)
    for item in sets:
        print(_heldout_label(item.key))
        print("  " + _false_positive_line("delta", item.prefix))
        if item.calibration.delta_mu is None:
            print(f"  delta_mu uncalibrated ({item.calibration.delta_mu_samples} fitting samples)")
        else:
            print("  " + _false_positive_line("delta_mu", item.margin))
        print("  " + _false_positive_line("either band", item.combined))
        for exclusion in item.calibration.excluded:
            if exclusion.reason != "early_eos":
                print("  " + _excluded_line(None, exclusion))
        if item.excluded:
            print(f"  {item.excluded} ineligible held-out records")
    counts = BandCounts(
        sum(item.combined.false_positives for item in sets),
        sum(item.combined.total for item in sets),
    )
    print(_false_positive_line(f"run {path}", counts, apply_d24=True))
    if tests:
        threshold = RATE_ALPHA / len(tests)
        print(f"rate test {len(tests)} groups (Bonferroni alpha={float(threshold):.6g})")
        for item in sets:
            p_value = tests.get(item.group)
            if p_value is not None and p_value <= threshold:
                print(f"  rate significant {_heldout_label(item.key)} p={float(p_value):.6g}")
    return counts


def _heldout(paths: Sequence[Path]) -> int:
    if len({path.resolve() for path in paths}) != len(paths):
        raise StoreError("--heldout requires distinct calibration run directories")
    print(f'D24 (docs/decisions.md): "{D24}"')
    print(
        "Apply D24 per run and across all runs pooled. "
        "Count each pair once if either band flags it."
    )
    counts = [_heldout_run(path) for path in paths]
    pooled = BandCounts(
        sum(run.false_positives for run in counts), sum(run.total for run in counts)
    )
    print(_false_positive_line("pooled", pooled, apply_d24=True))
    passed = pooled.passes_d24 and all(run.passes_d24 for run in counts)
    print(f"Round 4 {'PASS' if passed else 'MISS'} (every run and pooled upper bound <= 5%)")
    return 0


def _read_reference(run: _VerdictRun, path: Path) -> _VerdictRun:
    if not run.replays:
        raise StoreError("--reference-engine requires a judged run with stateful/replay pairs")
    reference = _read_verdict_run(path)
    _require_comparable(run.manifest, reference.manifest, same_engine=False)
    if not reference.replays:
        raise StoreError(f"{path}: --reference-engine requires stateful/replay calibration pairs")
    if reference.manifest["model"]["sha256"] != run.manifest["model"]["sha256"]:
        raise StoreError(f"{path}: --reference-engine requires the judged run's model SHA-256")
    return reference


def _verdict_pairs(
    run: _VerdictRun, path: Path, compare: Path | None, calibration_runs: dict[Path, _VerdictRun]
) -> tuple[_VerdictRun, list[Pair]]:
    if compare is None:
        pairs = [*_replay_pairs(run), *_cross_pairs(run)]
        if not pairs:
            raise StoreError(f"{path}: no verdict pairs")
        return run, pairs
    other = _read_verdict_run(compare)
    _require_comparable(run.manifest, other.manifest)
    original_sha = run.manifest["model"]["sha256"]
    if other.manifest["model"]["sha256"] == original_sha:
        raise StoreError(f"model SHA-256 must differ between {path} and {compare}")
    for calibration_path, calibration in calibration_runs.items():
        if calibration.manifest["model"]["sha256"] != original_sha:
            raise StoreError(
                f"{calibration_path}: calibration must use the original model SHA-256 "
                f"{original_sha}"
            )
    return other, list(_model_pairs(run, other))


def _verdict(args: argparse.Namespace) -> int:
    if args.heldout is not None:
        if args.run is not None or args.compare is not None or args.reference_engine is not None:
            raise StoreError(
                "--heldout cannot be combined with RUN, --compare or --reference-engine"
            )
        return _heldout(args.heldout)
    if args.run is None or not (args.calibration or args.reference_engine):
        raise StoreError("specify RUN and --calibration or --reference-engine")
    if args.compare is not None and args.reference_engine is not None:
        raise StoreError("--reference-engine only calibrates stateful/replay verdicts")
    path: Path = args.run
    run = _read_verdict_run(path)
    calibration_runs = {path: _read_verdict_run(path) for path in args.calibration or ()}
    for calibration in calibration_runs.values():
        _require_comparable(run.manifest, calibration.manifest)
    reference = _read_reference(run, args.reference_engine) if args.reference_engine else None
    other, pairs = _verdict_pairs(run, path, args.compare, calibration_runs)
    samples = [
        sample
        for cal_path, calibration in calibration_runs.items()
        for sample in _reported_calibration_samples(cal_path, calibration)
    ]
    pairs = [
        replace(
            pair,
            group=replace(
                pair.group,
                n_predict=pair.n_predict,
                step_pattern=pair.step_pattern,
                turn_index=pair.turn_index if pair.group.kind == "replay" else None,
            ),
        )
        for pair in pairs
    ]
    reference_samples = (
        _reported_calibration_samples(args.reference_engine, reference)
        if reference is not None
        else None
    )
    _print_early_eos(path, pairs, calibration=False)
    calibrations = _fit_bands(pairs, samples, reference_samples)
    commits = {
        group: reference.engine_commit
        if reference and group.kind == "replay"
        else run.engine_commit
        for group in calibrations
    }
    results = judge_pairs(pairs, calibrations)
    _write_verdicts(
        path,
        (
            _verdict_row((run, other), pair, result, calibrations[pair.group], commits[pair.group])
            for pair, result in zip(pairs, results, strict=True)
        ),
    )
    if reference is not None:
        for pair, result in zip(pairs, results, strict=True):
            a, b = result.keys
            print(
                f"{result.group.kind} {a} vs {b} turn {pair.turn_index} {result.outcome} "
                f"judged_engine_commit={run.engine_commit} "
                f"calibration_engine_commit={commits[result.group]}"
            )
    _print_verdicts(pairs, results, calibrations)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sbv", description=__doc__)
    parser.add_argument("--version", action="version", version=f"sbv {__version__}")
    commands = parser.add_subparsers(title="commands")
    run = commands.add_parser("run", help="run or resume an experiment")
    run.add_argument("config", type=Path, help="experiment TOML file")
    run.add_argument("--out", type=Path, help="run directory (default: runs/<config name>)")
    run.add_argument(
        "--dry-run", action="store_true", help="print the server commands and start nothing"
    )
    run.set_defaults(handler=_run)
    report = commands.add_parser("report", help="summarise a run, or compare two runs")
    report.add_argument("run", type=Path, help="run directory")
    report.add_argument(
        "--compare", type=Path, metavar="OTHER", help="compare token by token with another run"
    )
    report.set_defaults(handler=_report)
    verdict = commands.add_parser("verdict", help="judge stored pairs against a calibration run")
    verdict.add_argument("run", nargs="?", type=Path, help="probe run directory")
    modes = verdict.add_mutually_exclusive_group()
    modes.add_argument(
        "--calibration",
        type=Path,
        action="append",
        metavar="CALRUN",
        help="calibration run directory (repeat for separate calibration runs)",
    )
    modes.add_argument(
        "--heldout",
        type=Path,
        action="append",
        metavar="CALRUN",
        help="check a calibration run's held-out half (repeat to also pool runs)",
    )
    verdict.add_argument(
        "--reference-engine",
        type=Path,
        metavar="CALRUN",
        help="use this fixed-commit calibration run for regression replays",
    )
    verdict.add_argument(
        "--compare", type=Path, metavar="CHANGED", help="run with the changed model"
    )
    verdict.set_defaults(handler=_verdict)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    _install_signal_handlers()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "handler"):
        parser.print_help()
        return 0
    try:
        code: int = args.handler(args)
    except ComparisonRefused as refusal:
        print(f"sbv: {refusal}", file=sys.stderr)
        return 2
    except CalibrationError as error:
        print(f"sbv: error: {error}", file=sys.stderr)
        for exclusion in error.excluded:
            print(_excluded_line(None, exclusion), file=sys.stderr)
        return 2
    except (ConfigError, ProvenanceError, StoreError, OSError) as error:
        print(f"sbv: error: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("sbv: interrupted. Run the same command again to resume.", file=sys.stderr)
        return 130
    return code
