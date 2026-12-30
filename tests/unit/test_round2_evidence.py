"""Synthetic unit tests for T8 Round 2 evidence, missing_evidence, early-EOS, and k rules."""

from __future__ import annotations

import importlib
import json
import math
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from sbv.cli import main as sbv_main
from sbv.client import parse_completion
from sbv.verdict import is_fitting_prompt

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from regressions.common import (  # noqa: E402
    _parse_top_list,
    completion_to_dict,
    extract_chunk_top_logprobs,
)
from regressions.to_pairs import ConvertOptions, _sanitize_case_id, convert_input  # noqa: E402

_ENGINE_COMMIT = "210791069bf5460bef3c09b982ee6f0aa9967404"
_BINARY_SHA = "38f3c278d89d605f4586de0315ee8a27ac574b7c5bae0dd8535604b17978f6a6"
_TINYLLAMA_SHA = "9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0"
_N_PREDICT = 4
_BUGGY_OPTS = ConvertOptions(variant="default", side="buggy")
_FIXED_OPTS = ConvertOptions(variant="default", side="fixed")


def _top_entry(
    tok_a: int, lp_a: float | None, tok_b: int, lp_b: float | None
) -> list[dict[str, Any]]:
    return [
        {"id": tok_a, "logprob": lp_a},
        {"id": tok_b, "logprob": lp_b},
    ]


def _make_completion(
    tokens: list[int],
    *,
    stop_type: str = "limit",
    alignment: str | None = "exact",
    **overrides: Any,
) -> dict[str, Any]:
    n = len(tokens)
    comp: dict[str, Any] = {
        "generated_token_ids": tokens,
        "generated_text": "ok",
        "logprobs": [-0.1] * n,
        "top_logprobs": [_top_entry(t, -0.1, t + 100, -1.0) for t in tokens],
        "stop_type": stop_type,
        "truncated": False,
        "tokens_evaluated": 3,
        "tokens_cached": 0,
    }
    if alignment is not None:
        comp["alignment"] = alignment
    comp.update({k: v for k, v in overrides.items() if v is not None})
    return comp


def _make_c5_record(
    prompt_id: str,
    *,
    prompt_tokens: list[int] | None = None,
    a_comp: dict[str, Any] | None = None,
    req_overrides: dict[str, Any] | None = None,
    drop_req_keys: tuple[str, ...] = (),
) -> dict[str, Any]:
    pt = prompt_tokens if prompt_tokens is not None else [1, 2, 3]
    base_req: dict[str, Any] = {
        "n_predict": _N_PREDICT,
        "n_probs": 5,
        "seed": 0,
        "temperature": 0.0,
        "cache_prompt": True,
    }
    if req_overrides:
        base_req.update(req_overrides)
    for key in drop_req_keys:
        base_req.pop(key, None)
    sf_req = dict(base_req)
    sf_req["cache_prompt"] = False
    default_comp = _make_completion([10, 11, 12, 13], non_finite_indexes=[])
    return {
        "candidate": 5,
        "engine_commit": _ENGINE_COMMIT,
        "binary_sha256": _BINARY_SHA,
        "model": "models/tinyllama-1.1b-chat-Q4_K_M.gguf",
        "model_sha256": _TINYLLAMA_SHA,
        "bos_prompts": True,
        "prompt_id": prompt_id,
        "prompts": {"full_tokens": pt},
        "requests": {"cached": base_req, "state_free": sf_req},
        "cases": {
            "a_mismatch": {"completion": a_comp if a_comp is not None else dict(default_comp)},
            "b_control": {"completion": dict(default_comp)},
            "c_state_free": {"completion": dict(default_comp)},
        },
        "ineligible_sides": [],
    }


def _write_index(
    root: Path,
    side: str,
    records: list[tuple[str, str, dict[str, Any]]],
    *,
    candidate: int = 5,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []
    for idx_num, (prompt_id, group, rec) in enumerate(records):
        fname = f"{side}-{idx_num}.json"
        (root / fname).write_text(json.dumps(rec, allow_nan=True), encoding="utf-8")
        entries.append(
            {
                "prompt_id": prompt_id,
                "prompt_group": group,
                "run": 1,
                "out": fname,
            }
        )
    idx = root / f"{side}.json"
    idx.write_text(json.dumps({"candidate": candidate, "entries": entries}), encoding="utf-8")
    return idx


def _build_calib_and_buggy(tmp_path: Path, buggy_a_comp: dict[str, Any]) -> tuple[Path, Path]:
    calib_recs: list[tuple[str, str, dict[str, Any]]] = []
    fit_idx = 0
    ho_idx = 0
    seq = 1
    while fit_idx < 24 or ho_idx < 24:
        pid = f"c5-{seq:02d}a"
        seq += 1
        pts = [1, seq + 10, seq + 20]
        if is_fitting_prompt(pid) and fit_idx < 24:
            calib_recs.append((pid, "fitting", _make_c5_record(pid, prompt_tokens=pts)))
            fit_idx += 1
        elif not is_fitting_prompt(pid) and ho_idx < 24:
            calib_recs.append((pid, "held_out", _make_c5_record(pid, prompt_tokens=pts)))
            ho_idx += 1
    calib_idx = _write_index(tmp_path / "calib_in", "fixed", calib_recs)
    calib_out = tmp_path / "calib_out"
    convert_input(calib_idx, calib_out, _FIXED_OPTS)
    calib_rs = calib_out / "c5-default-fixed-a_vs_c"

    buggy_rec = _make_c5_record("c5-02a", prompt_tokens=[1, 12, 22], a_comp=buggy_a_comp)
    buggy_idx = _write_index(tmp_path / "buggy_in", "buggy", [("c5-02a", "held_out", buggy_rec)])
    buggy_out = tmp_path / "buggy_out"
    convert_input(buggy_idx, buggy_out, _BUGGY_OPTS)
    buggy_rs = buggy_out / "c5-default-buggy-a_vs_c"
    return calib_rs, buggy_rs


def _read_records(rs: Path) -> list[dict[str, Any]]:
    lines = (rs / "records.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line]


def _run_verdict(buggy_rs: Path, calib_rs: Path) -> list[dict[str, Any]]:
    rc = sbv_main(["verdict", str(buggy_rs), "--reference-engine", str(calib_rs)])
    assert rc == 0, f"sbv verdict exited {rc}"
    lines = (buggy_rs / "verdicts.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _load_runner_helpers() -> dict[str, Any]:
    sh_path = _REPO_ROOT / "scripts" / "run_regressions.sh"
    sh_src = sh_path.read_text(encoding="utf-8")
    fn_start = sh_src.index("run_round2_postprocess() {")
    py_start = sh_src.index("<<'PY'\n", fn_start) + len("<<'PY'\n")
    py_end = sh_src.index("\nPY\n", py_start)
    py_code = sh_src[py_start:py_end]
    cutoff = py_code.index('\nif __name__ == "__main__":')
    ns: dict[str, Any] = {}
    exec(py_code[:cutoff], ns)
    return ns


def _load_summary_formatter() -> Any:
    return _load_runner_helpers()["format_round2_summary"]


def test_common_parse_top_list_and_chunk_preserve_missing_as_none() -> None:
    assert _parse_top_list(None) is None
    assert _parse_top_list("bad") is None
    parsed = _parse_top_list([{"id": 1}, {"id": 2, "logprob": None}])
    assert parsed == [{"id": 1, "logprob": None}, {"id": 2, "logprob": None}]

    lps, tops = extract_chunk_top_logprobs(
        {"completion_probabilities": [{"logprob": None}, {"top_logprobs": [{"id": 7}]}]}
    )
    assert lps == [None, None]
    assert tops == [None, [{"id": 7, "logprob": None}]]


def test_wire_parse_completion_non_finite_indexes_carried_to_verdict(tmp_path: Path) -> None:
    # 1. Wire reply with JSON null -> parse_completion -> completion_to_dict -> verdict
    wire_reply: dict[str, Any] = {
        "tokens": [10, 11, 12, 13],
        "content": "abcd",
        "completion_probabilities": [
            {
                "id": 10,
                "bytes": [97],
                "logprob": -0.1,
                "top_logprobs": [
                    {"id": 10, "bytes": [97], "logprob": -0.1},
                    {"id": 110, "bytes": [120], "logprob": -1.0},
                ],
            },
            {
                "id": 11,
                "bytes": [98],
                "logprob": None,
                "top_logprobs": [
                    {"id": 11, "bytes": [98], "logprob": None},
                    {"id": 111, "bytes": [121], "logprob": -1.0},
                ],
            },
            {
                "id": 12,
                "bytes": [99],
                "logprob": -0.1,
                "top_logprobs": [
                    {"id": 12, "bytes": [99], "logprob": -0.1},
                    {"id": 112, "bytes": [122], "logprob": -1.0},
                ],
            },
            {
                "id": 13,
                "bytes": [100],
                "logprob": -0.1,
                "top_logprobs": [
                    {"id": 13, "bytes": [100], "logprob": -0.1},
                    {"id": 113, "bytes": [119], "logprob": -1.0},
                ],
            },
        ],
        "stop_type": "limit",
        "truncated": False,
        "tokens_evaluated": 3,
        "tokens_cached": 0,
        "timings": {"cache_n": 0, "prompt_n": 3},
    }
    parsed = parse_completion(wire_reply)
    assert parsed.non_finite_indexes == (1,)
    a_comp = completion_to_dict(parsed)
    assert a_comp["non_finite_indexes"] == [1]

    calib_rs, buggy_rs = _build_calib_and_buggy(tmp_path, a_comp)
    st_rec = next(r for r in _read_records(buggy_rs) if r["kind"] == "stateful")
    assert st_rec["turns"][0]["non_finite_indexes"] == [1]
    assert st_rec["turns"][0]["logprobs"][1] is None

    verdicts = _run_verdict(buggy_rs, calib_rs)
    assert len(verdicts) == 1
    assert verdicts[0]["non_finite"] is True
    assert verdicts[0]["outcome"] == "ANOMALOUS"
    assert verdicts[0]["reason"] == "non_finite"


def test_missing_chosen_logprob_next_to_inf_top_candidate_is_missing_evidence(
    tmp_path: Path,
) -> None:
    # 2. Missing chosen logprob (None, NOT in non_finite_indexes) next to Inf unused top candidate.
    tops_with_inf: list[list[dict[str, Any]] | None] = [
        _top_entry(10, -0.1, 99, -1.0),
        _top_entry(11, -0.1, 99, math.inf),
        _top_entry(12, -0.1, 99, -1.0),
        _top_entry(13, -0.1, 99, -1.0),
    ]
    a_comp = _make_completion(
        [10, 11, 12, 13],
        logprobs=[-0.1, None, -0.1, -0.1],
        top_logprobs=tops_with_inf,
        non_finite_indexes=[],
    )
    calib_rs, buggy_rs = _build_calib_and_buggy(tmp_path, a_comp)
    st_rec = next(r for r in _read_records(buggy_rs) if r["kind"] == "stateful")
    assert st_rec["turns"][0]["non_finite_indexes"] == []
    assert st_rec["turns"][0]["logprobs"][1] is None

    verdicts = _run_verdict(buggy_rs, calib_rs)
    assert len(verdicts) == 1
    assert verdicts[0]["non_finite"] is False
    assert verdicts[0]["outcome"] == "ERROR"
    assert verdicts[0]["reason"] == "missing_evidence"


def test_missing_alignment_seed_n_probs_excluded_as_missing_evidence(tmp_path: Path) -> None:
    # 3. Missing alignment/seed/n_probs excludes only the affected pair without aborting siblings.
    rec_missing_align = _make_c5_record(
        "c5-02a",
        prompt_tokens=[1, 12, 22],
        a_comp=_make_completion([10, 11, 12, 13], alignment=None, non_finite_indexes=[]),
    )
    rec_missing_seed = _make_c5_record("c5-04a", prompt_tokens=[1, 14, 24], drop_req_keys=("seed",))
    rec_missing_np = _make_c5_record(
        "c5-06a", prompt_tokens=[1, 16, 26], drop_req_keys=("n_probs",)
    )
    rec_valid = _make_c5_record("c5-08a", prompt_tokens=[1, 18, 28])

    idx = _write_index(
        tmp_path / "mixed",
        "buggy",
        [
            ("c5-02a", "held_out", rec_missing_align),
            ("c5-04a", "held_out", rec_missing_seed),
            ("c5-06a", "held_out", rec_missing_np),
            ("c5-08a", "held_out", rec_valid),
        ],
    )
    res = convert_input(idx, tmp_path / "mixed_out", _BUGGY_OPTS)
    a_meta = next(r for r in res["runstores"] if r["arm"] == "a_vs_c")
    assert a_meta["pair_count"] == 1
    assert a_meta["missing_evidence_count"] == 3
    by_case = {m["case_id"]: m for m in a_meta["missing_evidence_pairs"]}
    assert by_case["p5-c5-02a"]["missing_fields"] == ["alignment"]
    assert by_case["p5-c5-04a"]["missing_fields"] == ["seed"]
    assert by_case["p5-c5-06a"]["missing_fields"] == ["n_probs"]
    rs_records = _read_records(tmp_path / "mixed_out" / a_meta["dir"])
    assert {r["case_id"] for r in rs_records} == {"p5-c5-08a"}

    # #10 streaming adapter without alignment must exclude as missing_evidence.
    c10_rec: dict[str, Any] = {
        "candidate": 10,
        "engine_commit": _ENGINE_COMMIT,
        "binary_sha256": _BINARY_SHA,
        "model": "models/tinyllama-1.1b-chat-Q4_K_M.gguf",
        "model_sha256": _TINYLLAMA_SHA,
        "bos_prompts": True,
        "prompts": {"bread_tokens": [1, 2, 3]},
        "state_free": {
            "request": {"n_predict": 4, "n_probs": 5, "seed": 0, "temperature": 0.0},
            "reply": _make_completion([10, 11, 12, 13], non_finite_indexes=[]),
        },
        "stateful": {
            "stream_request": {
                "n_predict": 4,
                "n_probs": 5,
                "seed": 0,
                "temperature": 0.0,
                "stream": True,
            },
            "stream_tokens": [10, 11, 12, 13],
            "stream_logprobs": [-0.1] * 4,
            "stream_top_logprobs": [_top_entry(t, -0.1, t + 100, -1.0) for t in [10, 11, 12, 13]],
            "stream_chunks": [
                {
                    "stop_type": "limit",
                    "truncated": False,
                    "tokens_evaluated": 3,
                    "tokens_cached": 0,
                }
            ],
        },
        "ineligible_sides": [],
    }
    c10_idx = _write_index(
        tmp_path / "c10_in", "buggy", [("c10-02a", "held_out", c10_rec)], candidate=10
    )
    c10_res = convert_input(c10_idx, tmp_path / "c10_out", _BUGGY_OPTS)
    c10_meta = c10_res["runstores"][0]
    assert c10_meta["dir"] is None
    assert c10_meta["pair_count"] == 0
    assert c10_meta["missing_evidence_count"] == 1
    assert c10_meta["missing_evidence_pairs"][0]["missing_fields"] == ["alignment"]


def test_round2_summary_keeps_variant_k_on_failure_and_applies_to_both_sides(
    tmp_path: Path,
) -> None:
    # 4. Failed verdict arm keeps full variant k=2; fixed held-out p=0.008 is NOT significant.
    format_round2_summary = _load_summary_formatter()
    cal_a = tmp_path / "cal_a"
    cal_b = tmp_path / "cal_b"
    bug_a = tmp_path / "bug_a"
    bug_b = tmp_path / "bug_b"
    log_path = tmp_path / "heldout.log"
    report = format_round2_summary(
        out_dir=tmp_path,
        entries=[
            {"candidate": "5", "variant": "default", "side": "fixed", "status": "ok"},
            {"candidate": "5", "variant": "default", "side": "buggy", "status": "ok"},
        ],
        variant_order=[("5", "default")],
        calib_stores={("5", "default", "a_vs_c"): cal_a, ("5", "default", "b_vs_c"): cal_b},
        buggy_stores={("5", "default", "a_vs_c"): bug_a, ("5", "default", "b_vs_c"): bug_b},
        calib_missing_counts={("5", "default", "a_vs_c"): 1, ("5", "default", "b_vs_c"): 0},
        buggy_missing_counts={("5", "default", "a_vs_c"): 2, ("5", "default", "b_vs_c"): 0},
        to_pairs_errors={},
        verdict_results={
            ("5", "default", "a_vs_c"): {
                "exit_code": 0,
                "outcomes": {"ANOMALOUS": 22},
                "p_values": [0.004],
                "divergent": 22,
                "eligible": 22,
                "verdict_missing_evidence": 1,
                "parse_error": None,
            },
            ("5", "default", "b_vs_c"): {
                "exit_code": 2,
                "outcomes": {},
                "p_values": [],
                "divergent": 0,
                "eligible": 0,
                "verdict_missing_evidence": 0,
                "parse_error": None,
            },
        },
        heldout_by_path={
            str(cal_a.resolve()): "1/24 (4.17%, 95% upper 18.2892%) target <= 5% MISS",
            str(cal_b.resolve()): "0/24 (0.00%, 95% upper 11.7346%) target <= 5% MISS",
        },
        heldout_p_by_path={
            str(cal_a.resolve()): Fraction(8, 1000),
            str(cal_b.resolve()): Fraction(1, 1),
        },
        heldout_exit=0,
        pooled_line="pooled 1/48 (2.08%, 95% upper 9.4857%) target <= 5% MISS",
        heldout_log_path=log_path,
    )
    a_line = next(line for line in report.splitlines() if "a_vs_c (BUG)" in line)
    b_line = next(line for line in report.splitlines() if "b_vs_c (CTRL)" in line)
    assert "missing_evidence=3 p=0.004 k=2 thresh=0.005 SIGNIFICANT=yes" in a_line
    assert "missing_evidence=1 p=0.008 k=2 thresh=0.005 SIGNIFICANT=no" in a_line
    assert "ERROR" in b_line
    assert "k=2 thresh=0.005 SIGNIFICANT=N/A" in b_line
    assert "p=1 k=2 thresh=0.005 SIGNIFICANT=no" in b_line


def test_clean_early_eos_keeps_generation_and_excludes_as_early_eos(tmp_path: Path) -> None:
    a_comp = _make_completion([10, 11], stop_type="eos", non_finite_indexes=[])
    calib_rs, buggy_rs = _build_calib_and_buggy(tmp_path, a_comp)
    st_rec = next(r for r in _read_records(buggy_rs) if r["kind"] == "stateful")
    assert st_rec["status"] == "ok"
    assert st_rec["error"] is None
    assert st_rec["turns"][0]["generated_token_ids"] == [10, 11]
    assert st_rec["turns"][0]["stop_type"] == "eos"

    verdicts = _run_verdict(buggy_rs, calib_rs)
    assert len(verdicts) == 1
    assert verdicts[0]["non_finite"] is False
    assert verdicts[0]["outcome"] == "ERROR"
    assert verdicts[0]["reason"] == "early_eos"


def test_early_eos_with_client_non_finite_still_flagged_anomalous(tmp_path: Path) -> None:
    a_comp = _make_completion(
        [10, 11],
        logprobs=[-0.1, None],
        stop_type="eos",
        non_finite_indexes=[1],
    )
    calib_rs, buggy_rs = _build_calib_and_buggy(tmp_path, a_comp)
    st_rec = next(r for r in _read_records(buggy_rs) if r["kind"] == "stateful")
    assert st_rec["status"] == "ok"
    assert st_rec["error"] is None
    assert st_rec["turns"][0]["generated_token_ids"] == [10, 11]
    assert st_rec["turns"][0]["non_finite_indexes"] == [1]

    verdicts = _run_verdict(buggy_rs, calib_rs)
    assert len(verdicts) == 1
    assert verdicts[0]["non_finite"] is True
    assert verdicts[0]["outcome"] == "ANOMALOUS"
    assert verdicts[0]["reason"] == "non_finite"


@pytest.mark.parametrize("bad_id", ["c5.01a", "c5/01a", "c5 01a", "c5:01a"])
def test_prompt_id_requiring_rewrite_raises(tmp_path: Path, bad_id: str) -> None:
    with pytest.raises(ValueError, match="without rewriting"):
        _sanitize_case_id(bad_id)

    rec = _make_c5_record(bad_id)
    idx = _write_index(tmp_path / "bad_id", "buggy", [(bad_id, "held_out", rec)])
    with pytest.raises(ValueError, match="without rewriting"):
        convert_input(idx, tmp_path / "out_bad_id", _BUGGY_OPTS)


def test_ambiguous_multi_owner_non_finite_stays_in_null_indexes_and_is_masked(
    tmp_path: Path,
) -> None:
    # Exact multi-owner pattern from tests/unit/test_alignment.py:249-253.
    e3 = 0xE3
    wire_reply: dict[str, Any] = {
        "tokens": [e3, 132, 132, e3],
        "content": "ぁ�",
        "completion_probabilities": [
            {
                "id": 132,
                "bytes": list("ぁ".encode()),
                "logprob": None,
                "top_logprobs": [
                    {"id": 132, "bytes": list("ぁ".encode()), "logprob": None},
                    {"id": 99, "bytes": [97], "logprob": -1.0},
                ],
            }
        ],
        "stop_type": "limit",
        "truncated": False,
        "tokens_evaluated": 3,
        "tokens_cached": 0,
        "timings": {"cache_n": 0, "prompt_n": 3},
    }
    parsed = parse_completion(wire_reply)
    assert parsed.ambiguous_indexes == (1, 2)
    assert parsed.non_finite_indexes == (1, 2)
    assert 1 in parsed.null_indexes and 2 in parsed.null_indexes

    a_comp = completion_to_dict(parsed)
    assert a_comp["ambiguous_indexes"] == [1, 2]
    assert 1 in a_comp["null_indexes"] and 2 in a_comp["null_indexes"]
    assert a_comp["non_finite_indexes"] == [1, 2]

    calib_rs, buggy_rs = _build_calib_and_buggy(tmp_path, a_comp)
    st_rec = next(r for r in _read_records(buggy_rs) if r["kind"] == "stateful")
    turn = st_rec["turns"][0]
    assert turn["ambiguous_indexes"] == [1, 2]
    assert 1 in turn["null_indexes"] and 2 in turn["null_indexes"]
    assert turn["non_finite_indexes"] == [1, 2]

    verdicts = _run_verdict(buggy_rs, calib_rs)
    assert len(verdicts) == 1
    assert verdicts[0]["non_finite"] is False
    assert verdicts[0]["outcome"] == "ERROR"
    assert verdicts[0]["reason"] == "missing_evidence"


def _make_c10_chunks(tokens: list[int], logprobs: list[float | None]) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for tok, lp in zip(tokens, logprobs, strict=True):
        chunks.append(
            {
                "content": "a",
                "tokens": [tok],
                "completion_probabilities": [
                    {
                        "id": tok,
                        "bytes": [97],
                        "logprob": lp,
                        "top_logprobs": [
                            {"id": tok, "bytes": [97], "logprob": lp},
                            {"id": tok + 100, "bytes": [98], "logprob": -1.0},
                        ],
                    }
                ],
                "stop": False,
                "tokens_evaluated": 3,
            }
        )
    chunks.append(
        {
            "content": "",
            "tokens": [],
            "stop": True,
            "stop_type": "limit",
            "truncated": False,
            "tokens_evaluated": 3,
            "tokens_cached": 7,
            "timings": {"cache_n": 0, "prompt_n": 3},
        }
    )
    return chunks


def _make_c10_stream_record(
    prompt_id: str,
    prompt_tokens: list[int],
    chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    repro10 = importlib.import_module("regressions.10.repro")
    parsed, toks, lps, tops, text, _ = repro10._collect_stream_outputs(chunks)
    req: dict[str, Any] = {"n_predict": 4, "n_probs": 5, "seed": 0, "temperature": 0.0}
    sf_reply = _make_completion(
        [10, 11, 12, 13],
        null_indexes=[],
        ambiguous_indexes=[],
        non_finite_indexes=[],
    )
    return {
        "candidate": 10,
        "engine_commit": _ENGINE_COMMIT,
        "binary_sha256": _BINARY_SHA,
        "model": "models/tinyllama-1.1b-chat-Q4_K_M.gguf",
        "model_sha256": _TINYLLAMA_SHA,
        "bos_prompts": True,
        "prompt_id": prompt_id,
        "prompts": {"bread_tokens": prompt_tokens},
        "state_free": {"request": req, "reply": sf_reply},
        "stateful": {
            "stream_request": {**req, "stream": True},
            "stream_chunks": chunks,
            "stream_tokens": toks,
            "stream_logprobs": lps,
            "stream_top_logprobs": tops,
            "stream_text": text,
            "stream_alignment": parsed.alignment,
            "stream_null_indexes": list(parsed.null_indexes),
            "stream_ambiguous_indexes": list(parsed.ambiguous_indexes),
            "stream_non_finite_indexes": list(parsed.non_finite_indexes),
        },
        "ineligible_sides": [],
    }


def test_c10_stream_helper_records_alignment_and_non_finite_through_verdict(
    tmp_path: Path,
) -> None:
    calib_recs: list[tuple[str, str, dict[str, Any]]] = []
    fit_idx = 0
    ho_idx = 0
    seq = 1
    clean_chunks = _make_c10_chunks([10, 11, 12, 13], [-0.1, -0.1, -0.1, -0.1])
    while fit_idx < 24 or ho_idx < 24:
        pid = f"c10-{seq:02d}a"
        seq += 1
        pts = [1, seq + 10, seq + 20]
        if is_fitting_prompt(pid) and fit_idx < 24:
            calib_recs.append((pid, "fitting", _make_c10_stream_record(pid, pts, clean_chunks)))
            fit_idx += 1
        elif not is_fitting_prompt(pid) and ho_idx < 24:
            calib_recs.append((pid, "held_out", _make_c10_stream_record(pid, pts, clean_chunks)))
            ho_idx += 1

    calib_idx = _write_index(tmp_path / "c10_cal_in", "fixed", calib_recs, candidate=10)
    cal_res = convert_input(calib_idx, tmp_path / "c10_cal_out", _FIXED_OPTS)
    assert cal_res["runstores"][0]["missing_evidence_count"] == 0
    calib_rs = tmp_path / "c10_cal_out" / cal_res["runstores"][0]["dir"]

    # Clean buggy stream -> CONSISTENT, missing_evidence_count == 0
    bug_clean_rec = _make_c10_stream_record("c10-02a", [1, 12, 22], clean_chunks)
    bug_clean_idx = _write_index(
        tmp_path / "c10_clean_in", "buggy", [("c10-02a", "held_out", bug_clean_rec)], candidate=10
    )
    bug_clean_res = convert_input(bug_clean_idx, tmp_path / "c10_clean_out", _BUGGY_OPTS)
    assert bug_clean_res["runstores"][0]["missing_evidence_count"] == 0
    bug_clean_rs = tmp_path / "c10_clean_out" / bug_clean_res["runstores"][0]["dir"]
    clean_verdicts = _run_verdict(bug_clean_rs, calib_rs)
    assert clean_verdicts[0]["outcome"] == "CONSISTENT"

    # Unambiguous JSON null in SSE stream -> non_finite / ANOMALOUS
    nan_chunks = _make_c10_chunks([10, 11, 12, 13], [-0.1, None, -0.1, -0.1])
    bug_nan_rec = _make_c10_stream_record("c10-02a", [1, 12, 22], nan_chunks)
    assert bug_nan_rec["stateful"]["stream_alignment"] == "exact"
    assert bug_nan_rec["stateful"]["stream_null_indexes"] == []
    assert bug_nan_rec["stateful"]["stream_ambiguous_indexes"] == []
    assert bug_nan_rec["stateful"]["stream_non_finite_indexes"] == [1]

    bug_nan_idx = _write_index(
        tmp_path / "c10_nan_in", "buggy", [("c10-02a", "held_out", bug_nan_rec)], candidate=10
    )
    bug_nan_res = convert_input(bug_nan_idx, tmp_path / "c10_nan_out", _BUGGY_OPTS)
    bug_nan_rs = tmp_path / "c10_nan_out" / bug_nan_res["runstores"][0]["dir"]
    nan_verdicts = _run_verdict(bug_nan_rs, calib_rs)
    assert nan_verdicts[0]["non_finite"] is True
    assert nan_verdicts[0]["outcome"] == "ANOMALOUS"
    assert nan_verdicts[0]["reason"] == "non_finite"


def test_fixed_rate_p_computed_independently_when_pooled_heldout_fails(tmp_path: Path) -> None:
    calib_rs, buggy_rs = _build_calib_and_buggy(
        tmp_path, _make_completion([10, 11, 12, 13], non_finite_indexes=[])
    )
    helpers = _load_runner_helpers()
    run_heldout_stage = helpers["run_heldout_stage"]
    format_round2_summary = helpers["format_round2_summary"]

    def _failing_runner(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, returncode=2, stdout="", stderr="pooled failed")

    verdicts_dir = tmp_path / "verdicts"
    verdicts_dir.mkdir()
    h_exit, h_by_path, h_p_by_path, h_errs, pooled_line, stage_failed = run_heldout_stage(
        [calib_rs], verdicts_dir, runner=_failing_runner
    )
    assert h_exit == 2
    assert stage_failed is True
    assert h_p_by_path[str(calib_rs.resolve())] == Fraction(1, 1)
    assert h_errs == {}

    report = format_round2_summary(
        out_dir=tmp_path,
        entries=[
            {"candidate": "5", "variant": "default", "side": "fixed", "status": "ok"},
            {"candidate": "5", "variant": "default", "side": "buggy", "status": "ok"},
        ],
        variant_order=[("5", "default")],
        calib_stores={("5", "default", "a_vs_c"): calib_rs},
        buggy_stores={("5", "default", "a_vs_c"): buggy_rs},
        calib_missing_counts={("5", "default", "a_vs_c"): 0},
        buggy_missing_counts={("5", "default", "a_vs_c"): 0},
        to_pairs_errors={},
        verdict_results={},
        heldout_by_path=h_by_path,
        heldout_p_by_path=h_p_by_path,
        heldout_errors_by_path=h_errs,
        heldout_exit=h_exit,
        pooled_line=pooled_line,
        heldout_log_path=verdicts_dir / "heldout.log",
    )
    a_line = next(line for line in report.splitlines() if "a_vs_c (BUG)" in line)
    assert "fixed heldout: ERROR missing_evidence=0 p=1 k=2 thresh=0.005 SIGNIFICANT=no" in a_line
    assert "Pooled D24 (exit=2):" in report
