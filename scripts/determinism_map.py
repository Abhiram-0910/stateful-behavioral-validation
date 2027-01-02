"""Build the determinism map from read-only stored runs."""

from __future__ import annotations

import argparse
import csv
import json
import tomllib
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass
from functools import cached_property, lru_cache
from io import BytesIO
from itertools import combinations, product
from math import expm1, log
from pathlib import Path
from typing import Any, BinaryIO

from sbv.cases import Complete, parse_cases
from sbv.cli import _generation, _record_error
from sbv.config import _expand_server
from sbv.heldout import _log_binomial_cdf
from sbv.report import ComparisonRefused, _require_comparable
from sbv.store import StoreError, _check_position, _parse
from sbv.tally import first_divergence
from sbv.verdict import (
    CalibrationError,
    Evidence,
    ExcludedSample,
    Group,
    Outcome,
    Pair,
    PairKind,
    Server,
    Side,
    _assess,
    fit_matching_set,
)

ERASE = ("complete", "save", "erase", "restore", "complete")
EXPECTED_ERASE = {
    ("cpu", "off"): (173, 227, "0.4078", "0.2911"),
    ("cpu", "on"): (161, 229, "0.3410", "0.2565"),
    ("cuda", "off"): (110, 227, "0.1710", "0.2184"),
    ("cuda", "on"): (116, 231, "0.2255", "0.1598"),
}
IDENTITY = Path("docs/results/controls/identity")
OUTPUT = Path("docs/results/determinism-map")
FIELDS = (
    "comparison", "backend", "probe", "step_pattern", "turn", "n_predict", "run_a", "run_b",
    "config_a", "config_b", "kind_a", "kind_b", "endpoint_a", "endpoint_b", "missing", "texts",
    "factor", "early_eos", "error", "prompt_mismatch", "prompt_mismatch_pairs", "non_finite",
    "request_mismatch", "unstable",
    "divergent", "rate",
    "ci95_low", "ci95_high", "logprobs_only", "t_median", "t_q1", "t_q3", "t_zero", "d_median",
    "d_p95", "d_max", "mu_median", "mu_p95", "mu_max", "delta", "delta_mu", "band_unavailable",
    "fitting_texts", "fitting_divergent",
)  # fmt: skip
Row = dict[str, Any]


def display_path(path: Path | str) -> str:
    return str(path).replace(f"{Path.home()}/", "~/")


def inventory(roots: Iterable[Path]) -> Iterator[tuple[object, ...]]:
    for root in roots:
        paths = {
            p.parent
            for name in ("records.jsonl", "manifest.json", "run.lock")
            for p in root.rglob(name)
        }
        for path in sorted(paths):
            manifest, records = path / "manifest.json", path / "records.jsonl"
            data = json.loads(manifest.read_text()) if manifest.is_file() else {}
            count: int | str = "missing"
            if records.is_file():
                with records.open("rb") as stream:
                    count = sum(1 for line in stream if line.strip())
            yield (
                display_path(path),
                count,
                data.get("sbv_git_commit", "unverified"),
                data.get("build", {}).get("build_info", {}).get("commit", "unverified"),
                len(data["plan"]) if "plan" in data else "unverified",
            )


def clopper_pearson(divergent: int, texts: int) -> tuple[float, float]:
    """Invert both binomial tails at 2.5%."""
    if texts < 1 or not 0 <= divergent <= texts:
        raise ValueError(f"invalid counts for Clopper-Pearson interval: {divergent}/{texts}")

    def upper(count: int) -> float:
        if count == texts:
            return 1.0
        alpha = log(0.025)
        if count == 0:
            return -expm1(alpha / texts)
        low, high = 0.0, 1.0
        for _ in range(60):
            mid = (low + high) / 2
            if mid in (low, high):
                break
            if _log_binomial_cdf(count, texts, mid) > alpha:
                low = mid
            else:
                high = mid
        return high

    lower = 0.025 ** (1 / texts) if divergent == texts else 1 - upper(texts - divergent)
    return lower, upper(divergent)


def percentiles(values: Iterable[float], *fractions: float) -> tuple[float | None, ...]:
    ordered = sorted(values)
    if not ordered:
        return (None,) * len(fractions)
    results = []
    for fraction in fractions:
        position = fraction * (len(ordered) - 1)
        low = int(position)
        high = min(low + 1, len(ordered) - 1)
        results.append(ordered[low] + (ordered[high] - ordered[low]) * (position - low))
    return tuple(results)


def exclusion(pair: Pair, excluded: ExcludedSample | None) -> str:
    a, b = pair.a.generation, pair.b.generation
    if a is not None and b is not None and a.prompt_tokens != b.prompt_tokens:
        return "prompt_mismatch"
    if excluded is not None:
        if excluded.reason == "early_eos":
            return "early_eos"
        if excluded.outcome == Outcome.UNSTABLE:
            return "unstable"
        if excluded.outcome == Outcome.ERROR:
            return "error"
        return "request_mismatch"
    return ""


def summarize(pairs: Iterable[Pair]) -> Row:
    prompts: dict[str, tuple[int, ...]] = {}
    eligible: dict[tuple[int, ...], tuple[Evidence, bool]] = {}
    excluded: dict[tuple[int, ...] | str, str] = {}
    mismatched_pairs = 0
    for pair in pairs:
        a, b = pair.a.generation, pair.b.generation
        generation = a or b
        text = generation.prompt_tokens if generation else pair.case_id
        if generation is not None:
            prompts.setdefault(pair.case_id, generation.prompt_tokens)
        evidence, ruled_out = _assess(pair)
        reason = exclusion(pair, ruled_out)
        if reason:
            excluded.setdefault(text, reason)
            mismatched_pairs += reason == "prompt_mismatch"
        else:
            assert a is not None and b is not None
            differs = a.logprobs != b.logprobs or a.top_logprobs != b.top_logprobs
            eligible.setdefault(a.prompt_tokens, (evidence, differs))
    excluded_texts: dict[tuple[int, ...] | str, str] = {}
    for text, reason in excluded.items():
        identity = prompts.get(text, text) if isinstance(text, str) else text
        if identity not in eligible:
            excluded_texts.setdefault(identity, reason)
    counts = Counter(excluded_texts.values())
    evidence_set = [ev for ev, _ in eligible.values()]
    starts = [ev.t_star for ev in evidence_set if ev.t_star is not None]
    texts, divergent = len(eligible), len(starts)
    low, high = clopper_pearson(divergent, texts) if texts else (None, None)
    values = {
        "t": percentiles(starts, 0.5, 0.25, 0.75),
        "d": percentiles((ev.d for ev in evidence_set if ev.d is not None), 0.5, 0.95, 1),
        "mu": percentiles((ev.mu for ev in evidence_set if ev.mu is not None), 0.5, 0.95, 1),
    }
    row = dict.fromkeys(
        ("early_eos", "error", "prompt_mismatch", "request_mismatch", "unstable"), 0
    )
    row.update(counts)
    return {
        **row,
        "texts": texts,
        "divergent": divergent,
        "rate": divergent / texts if texts else None,
        "ci95_low": low,
        "ci95_high": high,
        "logprobs_only": sum(ev.t_star is None and differs for ev, differs in eligible.values()),
        "t_zero": starts.count(0),
        "non_finite": sum(ev.non_finite for ev in evidence_set),
        "prompt_mismatch_pairs": mismatched_pairs,
        **dict(zip(("t_median", "t_q1", "t_q3"), values["t"], strict=True)),
        **dict(zip(("d_median", "d_p95", "d_max"), values["d"], strict=True)),
        **dict(zip(("mu_median", "mu_p95", "mu_max"), values["mu"], strict=True)),
    }


# Positions are shared across configurations, even when config IDs differ by backend.
Position = tuple[str, int, str, int]
Shape = tuple[int, int | None, tuple[str, ...]]


@dataclass(frozen=True)
class IndexedRun:
    path: Path
    manifest: Row
    configs: dict[str, Server]
    positions: dict[str, dict[Position, str]]
    lengths: dict[str, tuple[int | None, ...]]
    patterns: dict[str, tuple[str, ...]]
    offsets: dict[str, int]

    @property
    def complete(self) -> bool:
        return len(self.offsets) == len(self.manifest["plan"])

    def record(self, stream: BinaryIO, key: str) -> Row:
        stream.seek(self.offsets[key])
        record: Row = json.loads(stream.readline())
        return record

    def side(self, stream: BinaryIO, config: str, position: Position) -> Side:
        key = self.positions[config][position]
        record = self.record(stream, key)
        error = _record_error(record)
        if error is not None or record["status"] != "ok":
            return Side(key, error=error)
        case, repeat, kind, index = position
        turn = next((turn for turn in record["turns"] if turn["index"] == index), None)
        if turn is None:
            return Side(key)
        siblings = self.positions[config]
        # T1 records two repeats. The calibration runs record one.
        repeats = (
            self.record(stream, siblings[other])
            for other in ((case, value, kind, index) for value in self.repeats)
            if other in siblings and other[1] != repeat
        )
        return Side(
            key,
            _generation(turn),
            repeats=tuple(
                _generation(other_turn)
                for sibling in repeats
                if sibling["status"] == "ok" and _record_error(sibling) is None
                for other_turn in sibling["turns"]
                if other_turn["index"] == index
            ),
        )

    @cached_property
    def repeats(self) -> tuple[int, ...]:
        return tuple(
            dict.fromkeys(repeat for _, repeat, _, _ in next(iter(self.positions.values())))
        )


def record_offsets(path: Path, plan: list[str]) -> dict[str, int]:
    offsets: dict[str, int] = {}
    if not path.is_file():
        return offsets
    with path.open("rb") as stream:
        offset = 0
        for index, line in enumerate(stream):
            record = _parse(line)
            if isinstance(record, str):
                if not stream.peek(1):
                    break
                raise StoreError(f"{path} line {index + 1}: {record}")
            _check_position(f"{path} line {index + 1}", record, index, plan)
            offsets[record["key"]] = offset
            offset += len(line)
    return offsets


def index_run(path: Path) -> IndexedRun:
    try:
        manifest = json.loads((path / "manifest.json").read_text())
        plan = manifest["plan"]
        config = tomllib.loads(manifest["config_toml"])
        backend = manifest["build"]["build_info"]["backend"]
        config_ids = list(dict.fromkeys(key.split(":")[0] for key in plan))
        configs = dict(
            zip(
                config_ids,
                (
                    Server(backend, asdict(settings))
                    for settings in _expand_server(config["server"])
                ),
                strict=True,
            )
        )
        cases = parse_cases(config["cases"])
        default = config.get("run", {}).get("n_predict")
        lengths = {
            case.id: tuple(
                default if step.n_predict is None else step.n_predict
                for step in case.steps
                if isinstance(step, Complete)
            )
            for case in cases
        }
        patterns = {
            case.id: tuple(step.do for step in case.steps if step.do != "corrupt") for case in cases
        }
        positions: dict[str, dict[Position, str]] = {key: {} for key in configs}
        for key in plan:
            config_id, case_id, repeat, *replay = key.split(":")
            indexes: Iterable[int]
            if replay:
                indexes, kind = (int(replay[0].removeprefix("replay-")),), "replay"
            else:
                indexes, kind = range(len(lengths[case_id])), "stateful"
            for index in indexes:
                positions[config_id][case_id, int(repeat), kind, index] = key
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise StoreError(f"{path.name}: invalid manifest: {error}") from error
    return IndexedRun(
        path,
        manifest,
        configs,
        positions,
        lengths,
        patterns,
        record_offsets(path / "records.jsonl", plan),
    )


def contrasts(
    runs: tuple[IndexedRun, IndexedRun], comparison: str, probe: str
) -> Iterator[tuple[str, str, str]]:
    a, b = runs
    if comparison == "M4":
        yield from ((config, config, "cached_state") for config in a.configs)
        return
    combinations_of_ids = (
        combinations(a.configs, 2) if comparison == "M5" else product(a.configs, b.configs)
    )
    for left, right in combinations_of_ids:
        x, y = a.configs[left], b.configs[right]
        changes = {key for key in x.settings if x.settings[key] != y.settings[key]}
        if comparison == "M1" and not changes:
            yield left, right, "repeat"
        elif comparison == "M2" and changes <= {"gpu_layers", "device"}:
            yield left, right, "backend"
        elif comparison == "M3" and changes == {"ubatch_size"}:
            anchor = 32 if probe == "P2" else 512
            if x.settings["ubatch_size"] == anchor:
                yield left, right, "ubatch_size"
        elif (
            comparison == "M5"
            and len(changes) == 1
            and changes <= {"flash_attn", "cache_type_k", "cache_type_v"}
        ):
            yield left, right, next(iter(changes))


def selected_cells(
    runs: tuple[IndexedRun, IndexedRun], configs: tuple[str, str], comparison: str, probe: str
) -> dict[Shape, list[Position]]:
    groups: dict[Shape, list[Position]] = defaultdict(list)
    positions = [run.positions[config] for run, config in zip(runs, configs, strict=True)]
    for position in dict.fromkeys((*positions[0], *positions[1])):
        case, _, kind, index = position
        if comparison != "M1":
            required_kind = (
                "replay"
                if comparison in ("M4", "M5") or (comparison == "M2" and probe != "T1")
                else "stateful"
            )
            if kind != required_kind:
                continue
        owner = runs[0] if position in positions[0] else runs[1]
        pattern = () if comparison == "M1" else owner.patterns[case]
        groups[index, owner.lengths[case][index], pattern].append(position)
    return groups


@dataclass
class Identity:
    identical: int = 0
    total: int = 0

    def add(self, pair: Pair) -> None:
        a, b = pair.a.generation, pair.b.generation
        if a is not None and b is not None and a.prompt_tokens == b.prompt_tokens:
            first = first_divergence(a.tokens, b.tokens)
            self.identical += len(a.tokens) if first is None else first
            self.total += max(len(a.tokens), len(b.tokens))


@dataclass(frozen=True)
class Endpoint:
    run: IndexedRun
    stream: BinaryIO
    config: str

    @property
    def server(self) -> Server:
        return self.run.configs[self.config]

    def provenance(self, positions: list[Position]) -> str:
        by_kind: dict[str, object] = {}
        for position in positions:
            _, _, kind, _ = position
            if kind in by_kind:
                continue
            key = self.run.positions[self.config][position]
            row = self.run.record(self.stream, key)
            settings = dict(self.server.settings)
            if kind == "replay":
                settings["cache_prompt"] = False
            by_kind[kind] = {
                "sample_key": key,
                "settings": settings,
                "cmake_args": self.run.manifest["build"]["build_info"].get("cmake_args"),
                **{field: row.get(field) for field in ("engine", "model", "seed", "server_args")},
            }
        value = next(iter(by_kind.values())) if len(by_kind) == 1 else by_kind
        return display_path(json.dumps(value, sort_keys=True))


def observed_pairs(
    endpoints: tuple[Endpoint, Endpoint],
    positions: Iterable[tuple[Position, Position]],
    probe: str,
    shape: Shape,
    identity: Identity | None,
) -> Iterator[Pair]:
    a, b = endpoints
    index, length, pattern = shape
    kind: PairKind = "replay" if a.config == b.config and a.run is b.run else "cross_config"
    group = Group(probe, kind, (a.config, b.config))
    for left_position, right_position in positions:
        left = a.run.side(a.stream, a.config, left_position)
        right = b.run.side(b.stream, b.config, right_position)
        pair = Pair(
            group,
            left_position[0],
            a.server,
            b.server,
            left,
            right,
            turn_index=index,
            planned_n_predict=length,
            step_pattern=pattern,
        )
        if identity is not None:
            identity.add(pair)
        yield pair


def apply_bands(row: Row, pairs: list[Pair]) -> None:
    try:
        band = fit_matching_set(pairs[0].group, pairs)
    except CalibrationError as error:
        row["band_unavailable"] = str(error)
        return
    row.update(
        delta=band.delta,
        delta_mu=band.delta_mu,
        fitting_texts=band.prompts,
        fitting_divergent=band.divergent_prompts,
    )
    if band.delta_mu is None:
        row["band_unavailable"] = "delta_mu needs 20 fitting margins"


def contrast_rows(
    endpoints: tuple[Endpoint, Endpoint], info: Row, identity: Identity | None
) -> Iterator[Row]:
    a, b = endpoints
    comparison, probe = info["comparison"], info["probe"]
    runs, configs = (a.run, b.run), (a.config, b.config)
    incomplete = [display_path(run.path) for run in runs if not run.complete]
    for shape, right in selected_cells(runs, configs, comparison, probe).items():
        index, length, pattern = shape
        left = (
            [(case, repeat, "stateful", turn) for case, repeat, _, turn in right]
            if (comparison == "M4")
            else right
        )
        patterns = {a.run.patterns[p[0]] for p in left if p[0] in a.run.patterns}
        row = {
            **info,
            "config_a": a.config,
            "config_b": b.config,
            "turn": index,
            "n_predict": length,
            "step_pattern": "|".join(",".join(p) for p in sorted(patterns))
            if comparison == "M1"
            else ",".join(pattern),
            "kind_a": "|".join(sorted({pos[2] for pos in left})),
            "kind_b": "|".join(sorted({pos[2] for pos in right})),
        }
        absent = any(
            any(position not in ep.run.positions[ep.config] for position in positions)
            for ep, positions in ((a, left), (b, right))
        )
        if incomplete:
            row["missing"] = "incomplete run: " + ", ".join(dict.fromkeys(incomplete))
        elif absent:
            row["missing"] = "one endpoint's plan is missing matching turns"
        else:
            pairs = observed_pairs(endpoints, zip(left, right, strict=True), probe, shape, identity)
            if comparison == "M4":
                fitting_pairs = list(pairs)
                apply_bands(row, fitting_pairs)
                row.update(summarize(fitting_pairs))
            else:
                row.update(summarize(pairs))
            row.update(endpoint_a=a.provenance(left), endpoint_b=b.provenance(right))
        yield row


def open_records(run: IndexedRun) -> BinaryIO:
    return (run.path / "records.jsonl").open("rb") if run.complete else BytesIO()


def paired_cells(
    paths: tuple[Path, Path],
    comparison: str,
    probe: str,
    identity: Identity | None = None,
    *,
    load: Callable[[Path], IndexedRun] = index_run,
) -> list[Row]:
    a = load(paths[0])
    b = a if paths[0] == paths[1] else load(paths[1])
    _require_comparable(a.manifest, b.manifest)
    if a.manifest["model"] != b.manifest["model"]:
        raise StoreError("the two runs have different models")
    backend_a, backend_b = (next(iter(run.configs.values())).backend for run in (a, b))
    if comparison == "M1" and (backend_a != backend_b or a.configs != b.configs):
        raise StoreError("the two repeat runs have different server settings")
    if comparison == "M2" and (backend_a, backend_b) != ("cpu", "cuda"):
        raise StoreError(f"M2 requires CPU and CUDA runs, got {backend_a} and {backend_b}")
    info = {
        "comparison": comparison,
        "probe": probe,
        "backend": backend_a if backend_a == backend_b else f"{backend_a}/{backend_b}",
        "run_a": display_path(a.path),
        "run_b": display_path(b.path),
    }
    rows: list[Row] = []
    with open_records(a) as first, open_records(b) as second:
        for left, right, factor in contrasts((a, b), comparison, probe):
            endpoints = Endpoint(a, first, left), Endpoint(b, second, right)
            rows.extend(contrast_rows(endpoints, {**info, "factor": factor}, identity))
    return rows


def repeat_cells(paths: tuple[Path, Path], probe: str) -> tuple[list[Row], tuple[int, int]]:
    # The historical T1 identity check includes short EOS, both repeats and raw token counts.
    identity = Identity()
    rows = paired_cells(paths, "M1", probe, identity)
    return rows, (identity.identical, identity.total)


def check_erase(rows: list[Row]) -> bool:
    observed = {}
    for row in rows:
        if (
            row["comparison"] == "M4"
            and row["probe"] == "P5"
            and row.get("turn") == 1
            and row["step_pattern"] == ",".join(ERASE)
            and "fitting_texts" in row
        ):
            fa = json.loads(row["endpoint_a"])["settings"]["flash_attn"]
            observed[row["backend"], fa] = (
                row["fitting_divergent"],
                row["fitting_texts"],
                f"{row['delta']:.4f}",
                f"{row['delta_mu']:.4f}" if row["delta_mu"] is not None else None,
            )
    for key, expected in EXPECTED_ERASE.items():
        print(f"M4 erase {' FA '.join(key)}: {observed.get(key)} (expected {expected})")
    return observed == EXPECTED_ERASE


def missing_input(paths: tuple[Path, Path], comparison: str, probe: str, error: Exception) -> Row:
    return {
        "comparison": comparison,
        "probe": probe,
        "run_a": display_path(paths[0]),
        "run_b": display_path(paths[1]),
        "missing": display_path(str(error)),
    }


def available_pairs(
    paths: tuple[Path, Path],
    comparison: str,
    probe: str,
    identity: Identity | None = None,
    *,
    load: Callable[[Path], IndexedRun] = index_run,
) -> list[Row]:
    try:
        rows = paired_cells(paths, comparison, probe, identity, load=load)
        if not rows:
            raise StoreError("the stored plans contain no matching comparison cells")
        return rows
    except (OSError, StoreError, ComparisonRefused) as error:
        return [missing_input(paths, comparison, probe, error)]


def collect(round4: Path, root: Path) -> tuple[list[Row], bool]:
    rows: list[Row] = []
    identity = Identity()
    load = lru_cache(maxsize=4)(index_run)
    for report in sorted(IDENTITY.glob("*.txt")):
        name = report.stem
        paths = (root / f"{name}-a", root / f"{name}-b")
        probe = "T1" if "-" not in name else name.split("-")[1].upper()
        rows.extend(
            available_pairs(paths, "M1", probe, identity if name == "cpu" else None, load=load)
        )
    rows.extend(available_pairs((root / "cpu-a", root / "cuda-a"), "M2", "T1", load=load))
    for probe in ("p1", "p2", "p4", "p5"):
        cpu, cuda = (
            round4 / "runs" / f"t4-statecal4-{probe}-{backend}" for backend in ("cpu", "cuda")
        )
        rows.extend(available_pairs((cpu, cuda), "M2", probe.upper(), load=load))
        for backend, path in (("cpu", cpu), ("cuda", cuda)):
            if probe != "p5":
                calibration = root / f"t4-calib-{probe}-{backend}"
                rows.extend(
                    available_pairs((calibration, calibration), "M3", probe.upper(), load=load)
                )
            rows.extend(available_pairs((path, path), "M4", probe.upper(), load=load))
            rows.extend(available_pairs((path, path), "M5", probe.upper(), load=load))
    print(
        f"M1 cpu-a vs cpu-b: {identity.identical}/{identity.total} identical tokens"
        " (expected 1776/1776)"
    )
    return rows, check_erase(rows) and (identity.identical, identity.total) == (1776, 1776)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round4-root", type=Path, default=Path("~/sbv-r4-logs").expanduser())
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("~/NewProjects/stateful-behavioral-validation/runs").expanduser(),
    )
    parser.add_argument("--out-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    round4, root, out = (
        path.expanduser().resolve() for path in (args.round4_root, args.runs_root, args.out_dir)
    )
    if any(out.is_relative_to(path) for path in (round4, root)):
        parser.error("output directory must be outside the input roots")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "inputs.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("run", "records", "manifest_commit", "engine_commit", "planned_records"))
        writer.writerows(inventory((round4, root)))
    rows, matches = collect(round4, root)
    if not matches:
        return 1
    with (out / "cells.csv").open("w", newline="") as stream:
        cell_writer = csv.DictWriter(stream, FIELDS, lineterminator="\n")
        cell_writer.writeheader()
        cell_writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {display_path(out / 'cells.csv')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
