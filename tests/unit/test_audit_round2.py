"""Tests for scripts/audit_round2.py on small synthetic round-2 directories."""

import importlib.util
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "audit_round2.py"
_spec = importlib.util.spec_from_file_location("audit_round2", _SCRIPT)
assert _spec is not None and _spec.loader is not None
audit_round2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(audit_round2)

DECLARED = {("m", "Q4"): "a" * 64, ("l", "F16"): "b" * 64}


def _completion(prefix: str = "") -> dict[str, Any]:
    tokens = "stream_tokens" if prefix else "generated_token_ids"
    lists = ("null_indexes", "ambiguous_indexes", "non_finite_indexes")
    return {tokens: [1, 2], f"{prefix}logprobs": [-0.1, None], **{prefix + n: [] for n in lists}}


def _write(tmp_path: Path, mutate: Callable[[dict[str, Any]], object]) -> Path:
    out = tmp_path / "round2"
    (out / "repro-13-a").mkdir(parents=True)
    record: dict[str, Any] = {
        "model_sha256": "a" * 64,
        "lora_sha256": "b" * 64,
        "steps": [{"reply": _completion()}],
        "stateful": _completion("stream_"),
    }
    mutate(record)
    index = {"entries": [{"prompt_id": "p1", "out": "fixed-p1.json"}]}
    entry = {
        "candidate": "13",
        "variant": "a",
        "side": "fixed",
        "status": "ok",
        "out_base": "/elsewhere/round2/repro-13-a/fixed.json",
        "model_name": "m",
        "model_quant": "Q4",
        "lora_name": "l",
        "lora_quant": "F16",
    }
    (out / "repro-13-a" / "fixed-p1.json").write_text(json.dumps(record))
    (out / "repro-13-a" / "fixed.json").write_text(json.dumps(index))
    (out / "manifest.json").write_text(json.dumps({"git_head": "x", "entries": [entry]}))
    return out


def test_a_clean_directory_passes_even_when_moved(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert audit_round2.audit(_write(tmp_path, lambda r: None), DECLARED) == 0
    assert "1 records, 2 completions, 0 findings" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda r: r["steps"][0]["reply"].update(non_finite_indexes=[1]), "NON-FINITE"),
        (lambda r: r["stateful"].update(stream_non_finite_indexes=[1]), "NON-FINITE"),
        (lambda r: r["steps"][0]["reply"].pop("null_indexes"), "null_indexes is missing"),
        (lambda r: r["stateful"].update(stream_ambiguous_indexes=None), "stream_ambiguous_indexes"),
        (lambda r: r["steps"][0]["reply"].update(logprobs=[float("-inf")]), "raw NaN or Inf"),
        (lambda r: r.update(model_sha256="c" * 64), "model_sha256 is cccc"),
        (lambda r: r.pop("lora_sha256"), "lora_sha256 is None"),
        (lambda r: (r.pop("steps"), r.pop("stateful")), "no completion found"),
    ],
)
def test_each_problem_is_reported(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    mutate: Callable[[dict[str, Any]], object],
    message: str,
) -> None:
    assert audit_round2.audit(_write(tmp_path, mutate), DECLARED) == 1
    assert message in capsys.readouterr().out


def test_the_declared_hashes_come_from_the_model_manifest() -> None:
    declared = audit_round2.declared_hashes(_SCRIPT.parent / "models.tsv")
    assert declared["tinyllama-1.1b-chat", "Q4_K_M"].startswith("9fecc3b3")
