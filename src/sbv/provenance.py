"""Facts that make a run traceable: engine, model, build, machine and sbv itself.

A fact that cannot be read is recorded as "unverified". Nothing here is guessed.
"""

import json
import logging
import os
import re
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sbv.config import EngineRef, ModelRef
from sbv.hashing import canonical_digest, sha256_file

logger = logging.getLogger(__name__)

UNVERIFIED = "unverified"
_PROBE_TIMEOUT_S = 30
_MACHINE_FIELDS = ("cpu_model", "gpu_name", "nvidia_driver_version")


class ProvenanceError(RuntimeError):
    """An engine or model file is missing or is not the file it claims to be."""


@dataclass(frozen=True)
class Engine:
    ref: EngineRef
    directory: Path
    binary: Path
    binary_sha256: str
    build_info: dict[str, Any]


def child_env(environ: Mapping[str, str]) -> tuple[dict[str, str], list[str]]:
    """The environment for llama-server, and the names of the variables removed from it."""
    stripped = sorted(name for name in environ if name.startswith(("LLAMA_", "GGML_")))
    return {k: v for k, v in environ.items() if k not in stripped}, stripped


def find_engine(engines_root: Path, ref: EngineRef) -> Engine:
    directory = engines_root / ref.commit[:12] / ref.backend
    binary = directory / "bin" / "llama-server"
    if not binary.is_file():
        raise ProvenanceError(f"engine binary not found: {binary}")
    info_path = directory / "build-info.json"
    try:
        info = json.loads(info_path.read_text())
    except (OSError, ValueError) as error:
        raise ProvenanceError(f"cannot read {info_path}: {error}") from error
    if not isinstance(info, dict):
        raise ProvenanceError(f"{info_path} is not a JSON object")
    actual = {"commit": ref.commit, "backend": ref.backend, "binary_sha256": sha256_file(binary)}
    for field, value in actual.items():
        if info.get(field) != value:
            raise ProvenanceError(f"{field} is {value}, but {info_path} says {info.get(field)}")
    return Engine(ref, directory, binary, actual["binary_sha256"], info)


def find_model(models_dir: Path, model: ModelRef) -> Path:
    path = models_dir / model.filename
    if not path.is_file():
        raise ProvenanceError(f"model file not found: {path}")
    if model.sha256 == UNVERIFIED:
        raise ProvenanceError(f"{path} has an unverified sha256 in the manifest")
    actual = sha256_file(path)
    if actual != model.sha256:
        raise ProvenanceError(f"sha256 of {path} is {actual}, the manifest says {model.sha256}")
    return path


def _probe(command: list[str], env: Mapping[str, str] | None = None) -> str | None:
    """Stdout of `command`, or None if it ran and failed. FileNotFoundError propagates."""
    try:
        result = subprocess.run(
            command, env=env, capture_output=True, text=True, timeout=_PROBE_TIMEOUT_S, check=True
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        logger.warning("could not read a provenance fact: %s", error)
        return None
    return result.stdout


def _cmake_value(build_dir: Path, filename: str, variable: str) -> str:
    values = set()
    for path in build_dir.glob(f"CMakeFiles/*/{filename}"):
        match = re.search(rf'set\({variable} "([^"]+)"\)', path.read_text())
        if match:
            values.add(match.group(1))
    # Several CMake versions can leave several directories; only an unambiguous value counts.
    return values.pop() if len(values) == 1 else UNVERIFIED


def _devices(binary: Path, environ: Mapping[str, str]) -> list[str]:
    output = _probe([str(binary), "--list-devices"], environ)
    _, header, listing = (output or "").partition("Available devices:\n")
    if not header:
        return [UNVERIFIED]
    return [line.strip() for line in listing.splitlines() if line.strip()]


def build_facts(engine: Engine) -> dict[str, Any]:
    build_dir = engine.directory / "cmake"
    compiler = [
        _cmake_value(build_dir, "CMakeCXXCompiler.cmake", f"CMAKE_CXX_COMPILER_{part}")
        for part in ("ID", "VERSION")
    ]
    cuda = "none"
    if engine.ref.backend == "cuda":
        cuda = _cmake_value(build_dir, "CMakeCUDACompiler.cmake", "CMAKE_CUDA_COMPILER_VERSION")
    return {
        "build_info": engine.build_info,
        "cuda_toolkit_version": cuda,
        "cxx_compiler": UNVERIFIED if UNVERIFIED in compiler else " ".join(compiler),
        "devices": _devices(engine.binary, child_env(os.environ)[0]),
    }


def _cpu_model(cpuinfo: Path) -> str:
    try:
        match = re.search(r"^model name\s*:\s*(.+)$", cpuinfo.read_text(), re.MULTILINE)
    except OSError as error:
        logger.warning("could not read the CPU model: %s", error)
        return UNVERIFIED
    return match.group(1).strip() if match else UNVERIFIED


def machine_facts(
    cpuinfo: Path = Path("/proc/cpuinfo"), nvidia_smi: str = "nvidia-smi"
) -> dict[str, str]:
    gpu = driver = UNVERIFIED
    query = [nvidia_smi, "--query-gpu=name,driver_version", "--format=csv,noheader"]
    try:
        output = _probe(query)
    except FileNotFoundError:
        gpu = driver = "none"
    else:
        rows = [line.rsplit(",", 1) for line in (output or "").splitlines() if "," in line]
        if rows:
            gpu = "; ".join(row[0].strip() for row in rows)
            driver = "; ".join(sorted({row[1].strip() for row in rows}))
    return {"cpu_model": _cpu_model(cpuinfo), "gpu_name": gpu, "nvidia_driver_version": driver}


def machine_fingerprint(machine: Mapping[str, str]) -> str:
    """Identifies the hardware and driver only, so builds on one laptop stay comparable."""
    return canonical_digest({field: machine[field] for field in _MACHINE_FIELDS})[:16]


def source_digest(package: Path = Path(__file__).parent) -> str:
    """Hash of the package's .py files: identifies the code even when git cannot."""
    files = {p.relative_to(package).as_posix(): sha256_file(p) for p in package.rglob("*.py")}
    return canonical_digest(files)


def git_state(checkout: Path) -> tuple[str, bool | str]:
    """Commit of the sbv checkout and whether it has uncommitted changes."""
    git = ["git", "-C", str(checkout)]
    try:
        top = _probe([*git, "rev-parse", "--show-toplevel"])
    except FileNotFoundError:
        return UNVERIFIED, UNVERIFIED
    # An installed sbv may sit inside an unrelated repository, whose commit means nothing.
    if top is None or Path(top.strip()).resolve() != checkout.resolve():
        return UNVERIFIED, UNVERIFIED
    commit = _probe([*git, "rev-parse", "HEAD"])
    status = _probe([*git, "status", "--porcelain"])
    if commit is None or status is None:
        return UNVERIFIED, UNVERIFIED
    return commit.strip(), bool(status.strip())
