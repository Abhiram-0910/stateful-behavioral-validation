"""Engine, model, build and machine provenance."""

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from sbv.config import EngineRef, ModelRef
from sbv.provenance import (
    Engine,
    ProvenanceError,
    build_facts,
    child_env,
    find_engine,
    find_model,
    git_state,
    machine_facts,
    machine_fingerprint,
    source_digest,
)

COMMIT = "1579b02545274244eb159d204218d8dfab37baf0"
CUDA_LINE = "  CUDA0: NVIDIA GeForce RTX 4050 Laptop GPU (6140 MiB, 5000 MiB free)"


def executable(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(0o755)
    return path


def make_engine(root: Path, backend: str = "cpu", overrides: dict[str, str] | None = None) -> Path:
    out = root / COMMIT[:12] / backend
    device = CUDA_LINE if backend == "cuda" else "  (none)"
    binary = executable(out / "bin" / "llama-server", f"echo 'Available devices:'\necho '{device}'")
    info = {
        "commit": COMMIT,
        "backend": backend,
        "compiler": "c++ (Ubuntu 15.2.0) 15.2.0",
        "cmake_args": "-DGGML_VULKAN=OFF",
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        **(overrides or {}),
    }
    (out / "build-info.json").write_text(json.dumps(info))
    cmake = out / "cmake" / "CMakeFiles" / "4.2.0"
    cmake.mkdir(parents=True)
    (cmake / "CMakeCXXCompiler.cmake").write_text(
        'set(CMAKE_CXX_COMPILER "/usr/bin/c++")\n'
        'set(CMAKE_CXX_COMPILER_ID "GNU")\n'
        'set(CMAKE_CXX_COMPILER_VERSION "15.2.0")\n'
    )
    if backend == "cuda":
        (cmake / "CMakeCUDACompiler.cmake").write_text(
            'set(CMAKE_CUDA_COMPILER_VERSION "13.3.73")\n'
        )
    return out


def load(root: Path, backend: str = "cpu") -> Engine:
    return find_engine(root, EngineRef(COMMIT, backend))


def test_engine_is_found_and_its_hash_recomputed(tmp_path: Path) -> None:
    out = make_engine(tmp_path)
    engine = load(tmp_path)
    assert engine.binary == out / "bin" / "llama-server"
    assert engine.binary_sha256 == hashlib.sha256(engine.binary.read_bytes()).hexdigest()


def test_missing_binary_names_the_path(tmp_path: Path) -> None:
    with pytest.raises(ProvenanceError, match=r"1579b0254527/cpu/bin/llama-server"):
        load(tmp_path)


@pytest.mark.parametrize(
    ("field", "value"),
    [("binary_sha256", "0" * 64), ("commit", "d" * 40), ("backend", "vulkan")],
)
def test_build_info_that_disagrees_is_refused(tmp_path: Path, field: str, value: str) -> None:
    make_engine(tmp_path, overrides={field: value})
    with pytest.raises(ProvenanceError, match=field):
        load(tmp_path)


def test_unparseable_build_info_is_refused(tmp_path: Path) -> None:
    out = make_engine(tmp_path)
    (out / "build-info.json").write_text("{")
    with pytest.raises(ProvenanceError, match=r"build-info\.json"):
        load(tmp_path)


def test_model_with_the_pinned_hash_is_found(tmp_path: Path) -> None:
    (tmp_path / "tiny.gguf").write_bytes(b"weights")
    model = ModelRef("tiny", "Q4", "tiny.gguf", hashlib.sha256(b"weights").hexdigest())
    assert find_model(tmp_path, model) == tmp_path / "tiny.gguf"


@pytest.mark.parametrize(
    ("content", "sha256", "message"),
    [
        (None, "0" * 64, "not found"),
        (b"weights", "0" * 64, "sha256"),
        (b"weights", "unverified", "unverified"),
    ],
    ids=["missing", "mismatch", "unverified"],
)
def test_model_that_cannot_be_verified_is_refused(
    tmp_path: Path, content: bytes | None, sha256: str, message: str
) -> None:
    if content is not None:
        (tmp_path / "tiny.gguf").write_bytes(content)
    with pytest.raises(ProvenanceError, match=message):
        find_model(tmp_path, ModelRef("tiny", "Q4", "tiny.gguf", sha256))


def test_build_facts_of_a_cpu_build(tmp_path: Path) -> None:
    out = make_engine(tmp_path)
    facts = build_facts(load(tmp_path))
    assert facts == {
        "build_info": json.loads((out / "build-info.json").read_text()),
        "cuda_toolkit_version": "none",
        "cxx_compiler": "GNU 15.2.0",
        "devices": ["(none)"],
    }


def test_build_facts_of_a_cuda_build(tmp_path: Path) -> None:
    make_engine(tmp_path, "cuda")
    facts = build_facts(load(tmp_path, "cuda"))
    assert facts["cuda_toolkit_version"] == "13.3.73"
    assert facts["devices"] == [CUDA_LINE.strip()]


def test_missing_cmake_files_are_unverified_not_guessed(tmp_path: Path) -> None:
    out = make_engine(tmp_path, "cuda")
    for file in (out / "cmake").rglob("*.cmake"):
        file.unlink()
    facts = build_facts(load(tmp_path, "cuda"))
    assert facts["cuda_toolkit_version"] == "unverified"
    assert facts["cxx_compiler"] == "unverified"


def test_cmake_directories_that_disagree_are_unverified(tmp_path: Path) -> None:
    out = make_engine(tmp_path)
    second = out / "cmake" / "CMakeFiles" / "4.3.0"
    second.mkdir()
    (second / "CMakeCXXCompiler.cmake").write_text(
        'set(CMAKE_CXX_COMPILER_ID "Clang")\nset(CMAKE_CXX_COMPILER_VERSION "21.0.0")\n'
    )
    assert build_facts(load(tmp_path))["cxx_compiler"] == "unverified"


def test_devices_of_a_binary_that_fails_are_unverified(tmp_path: Path) -> None:
    out = make_engine(tmp_path)
    binary = executable(out / "bin" / "llama-server", "exit 3")
    info = json.loads((out / "build-info.json").read_text())
    info["binary_sha256"] = hashlib.sha256(binary.read_bytes()).hexdigest()
    (out / "build-info.json").write_text(json.dumps(info))
    assert build_facts(load(tmp_path))["devices"] == ["unverified"]


def test_child_env_drops_engine_variables_and_names_them() -> None:
    parent = {
        "PATH": "/usr/bin",
        "LD_LIBRARY_PATH": "/usr/lib/wsl/lib",
        "LLAMA_ARG_CTX_SIZE": "512",
        "GGML_CUDA_FORCE_MMQ": "1",
    }
    env, stripped = child_env(parent)
    assert env == {"PATH": "/usr/bin", "LD_LIBRARY_PATH": "/usr/lib/wsl/lib"}
    assert stripped == ["GGML_CUDA_FORCE_MMQ", "LLAMA_ARG_CTX_SIZE"]


@pytest.fixture
def cpuinfo(tmp_path: Path) -> Path:
    path = tmp_path / "cpuinfo"
    path.write_text("processor\t: 0\nmodel name\t: Example CPU @ 3.0GHz\nprocessor\t: 1\n")
    return path


def test_machine_facts_read_cpu_gpu_and_driver(tmp_path: Path, cpuinfo: Path) -> None:
    smi = executable(tmp_path / "nvidia-smi", "echo 'NVIDIA GeForce RTX 4050 Laptop GPU, 999.01'")
    assert machine_facts(cpuinfo, str(smi)) == {
        "cpu_model": "Example CPU @ 3.0GHz",
        "gpu_name": "NVIDIA GeForce RTX 4050 Laptop GPU",
        "nvidia_driver_version": "999.01",
    }


def test_missing_nvidia_smi_gives_none(tmp_path: Path, cpuinfo: Path) -> None:
    facts = machine_facts(cpuinfo, str(tmp_path / "no-such-nvidia-smi"))
    assert facts["gpu_name"] == facts["nvidia_driver_version"] == "none"


def test_failing_nvidia_smi_gives_unverified(tmp_path: Path, cpuinfo: Path) -> None:
    smi = executable(tmp_path / "nvidia-smi", "exit 9")
    facts = machine_facts(cpuinfo, str(smi))
    assert facts["gpu_name"] == facts["nvidia_driver_version"] == "unverified"


def test_unreadable_cpu_model_is_unverified(tmp_path: Path) -> None:
    facts = machine_facts(tmp_path / "absent", str(tmp_path / "no-such-nvidia-smi"))
    assert facts["cpu_model"] == "unverified"


MACHINE = {"cpu_model": "a", "gpu_name": "b", "nvidia_driver_version": "c"}


def test_fingerprint_is_stable_and_ignores_other_fields() -> None:
    assert machine_fingerprint(MACHINE) == machine_fingerprint(dict(reversed(MACHINE.items())))
    assert machine_fingerprint(MACHINE) == machine_fingerprint({**MACHINE, "backend": "cuda"})
    assert len(machine_fingerprint(MACHINE)) == 16


@pytest.mark.parametrize("field", MACHINE)
def test_fingerprint_changes_with_each_machine_field(field: str) -> None:
    assert machine_fingerprint({**MACHINE, field: "other"}) != machine_fingerprint(MACHINE)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    path = tmp_path / "checkout"
    path.mkdir()

    def git(*args: str) -> None:
        identity = ["-c", "user.name=test", "-c", "user.email=test@invalid"]
        subprocess.run(["git", "-C", str(path), *identity, *args], check=True, capture_output=True)

    git("init", "-q")
    (path / "code.py").write_text("x = 1\n")
    (path / ".gitignore").write_text("runs/\n")
    git("add", ".")
    git("-c", "commit.gpgsign=false", "commit", "-qm", "initial")
    return path


def test_clean_checkout(repo: Path) -> None:
    commit, dirty = git_state(repo)
    assert len(commit) == 40
    assert dirty is False


def test_modified_file_is_dirty(repo: Path) -> None:
    (repo / "code.py").write_text("x = 2\n")
    assert git_state(repo)[1] is True


def test_untracked_file_is_dirty(repo: Path) -> None:
    (repo / "new.py").write_text("")
    assert git_state(repo)[1] is True


def test_ignored_run_output_is_not_dirty(repo: Path) -> None:
    (repo / "runs").mkdir()
    (repo / "runs" / "records.jsonl").write_text("{}\n")
    assert git_state(repo)[1] is False


def test_outside_a_checkout_is_unverified(tmp_path: Path) -> None:
    assert git_state(tmp_path) == ("unverified", "unverified")


def test_directory_inside_someone_elses_checkout_is_unverified(repo: Path) -> None:
    nested = repo / "nested"
    nested.mkdir()
    assert git_state(nested) == ("unverified", "unverified")


def package(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    return root


FILES = {"__init__.py": "", "cli.py": "x = 1\n", "sub/mod.py": "y = 2\n"}


def test_source_digest_does_not_depend_on_where_the_package_is(tmp_path: Path) -> None:
    first = source_digest(package(tmp_path / "a", FILES))
    assert first == source_digest(package(tmp_path / "b", FILES))
    assert len(first) == 64


@pytest.mark.parametrize(
    "change",
    [{"cli.py": "x = 2\n"}, {"sub/mod.py": ""}, {"new.py": ""}],
    ids=["edited", "edited-nested", "added"],
)
def test_source_digest_changes_with_any_py_file(tmp_path: Path, change: dict[str, str]) -> None:
    before = source_digest(package(tmp_path / "a", FILES))
    assert before != source_digest(package(tmp_path / "b", {**FILES, **change}))


def test_source_digest_ignores_files_that_are_not_python_source(tmp_path: Path) -> None:
    extra = {"__pycache__/cli.cpython-311.pyc": "bytecode", "py.typed": ""}
    assert source_digest(package(tmp_path / "a", FILES)) == source_digest(
        package(tmp_path / "b", {**FILES, **extra})
    )
