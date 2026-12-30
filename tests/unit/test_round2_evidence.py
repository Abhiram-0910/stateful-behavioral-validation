"""Synthetic unit tests for T8 Round 2 evidence, defaults, early-EOS, and prompt-ID rules."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import pytest

from sbv.cli import main as sbv_main
from sbv.verdict import is_fitting_prompt

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from regressions.common import _parse_top_list, extract_chunk_top_logprobs  # noqa: E402
from regressions.to_pairs import ConvertOptions, _sanitize_case_id, convert_input  # noqa: E402

_ENGINE_COMMIT = "210791069bf5460bef3c09b982ee6f0aa9967404"
_BINARY_SHA = "38f3c278d89d605f4586de0315ee8a27ac574b7c5bae0dd8535604b17978f6a6"
_TINYLLAMA_SHA = "9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0"
_N_PREDICT = 4
_BUGGY_OPTS = ConvertOptions(variant="default", side="buggy")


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
    logprobs: list[float | None] | None = None,
    top_logprobs: list[list[dict[str, Any]] | None] | None = None,
    stop_type: str = "limit",
    alignment: str | None = "exact",
) -> dict[str, Any]:
    n = len(tokens)
    default_tops = [_top_entry(t, -0.1, t + 100, -1.0) for t in tokens]
    comp: dict[str, Any] = {
        "generated_token_ids": tokens,
        "generated_text": "ok",
        "logprobs": logprobs if logprobs is not None else [-0.1] * n,
        "top_logprobs": top_logprobs if top_logprobs is not None else default_tops,
        "stop_type": stop_type,
        "truncated": False,
        "tokens_evaluated": 3,
        "tokens_cached": 0,
    }
    if alignment is not None:
        comp["alignment"] = alignment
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
    default_comp = _make_completion([10, 11, 12, 13])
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
    idx.write_text(json.dumps({"candidate": 5, "entries": entries}), encoding="utf-8")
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
    convert_input(calib_idx, calib_out, ConvertOptions(variant="default", side="fixed"))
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


def test_common_parse_top_list_and_chunk_preserve_missing_as_none() -> None:
    assert _parse_top_list(None) is None
    assert _parse_top_list("bad") is None
    raw_items = [{"id": 1}, {"id": 2, "logprob": None}, {"id": 3, "logprob": math.nan}]
    parsed = _parse_top_list(raw_items)
    assert parsed is not None
    assert parsed[0] == {"id": 1, "logprob": None}
    assert parsed[1] == {"id": 2, "logprob": None}
    assert parsed[2]["id"] == 3 and math.isnan(parsed[2]["logprob"])

    lps, tops = extract_chunk_top_logprobs(
        {"completion_probabilities": [{"logprob": None}, {"top_logprobs": [{"id": 7}]}]}
    )
    assert lps == [None, None]
    assert tops == [None, [{"id": 7, "logprob": None}]]


def test_missing_logprob_is_missing_evidence_not_non_finite(tmp_path: Path) -> None:
    a_comp = _make_completion([10, 11, 12, 13], logprobs=[-0.1, None, -0.1, -0.1])
    calib_rs, buggy_rs = _build_calib_and_buggy(tmp_path, a_comp)
    st_rec = next(r for r in _read_records(buggy_rs) if r["kind"] == "stateful")
    assert st_rec["turns"][0]["non_finite_indexes"] == []
    assert st_rec["turns"][0]["logprobs"][1] is None

    verdicts = _run_verdict(buggy_rs, calib_rs)
    assert len(verdicts) == 1
    assert verdicts[0]["non_finite"] is False
    assert verdicts[0]["outcome"] == "ERROR"
    assert verdicts[0]["reason"] == "missing_evidence"


def test_omitted_candidate_logprob_and_missing_top_are_missing_evidence(tmp_path: Path) -> None:
    tops_omitted: list[list[dict[str, Any]] | None] = [
        _top_entry(10, -0.1, 99, -1.0),
        [{"id": 20}, {"id": 11, "logprob": -1.2}],
        _top_entry(12, -0.1, 99, -1.0),
        _top_entry(13, -0.1, 99, -1.0),
    ]
    a_comp = _make_completion([10, 20, 12, 13], top_logprobs=tops_omitted)
    calib_rs, buggy_rs = _build_calib_and_buggy(tmp_path / "omitted", a_comp)
    st_rec = next(r for r in _read_records(buggy_rs) if r["kind"] == "stateful")
    assert st_rec["turns"][0]["non_finite_indexes"] == []
    assert st_rec["turns"][0]["top_logprobs"][1][0]["logprob"] is None
    verdicts = _run_verdict(buggy_rs, calib_rs)
    assert verdicts[0]["non_finite"] is False
    assert verdicts[0]["outcome"] == "ERROR"
    assert verdicts[0]["reason"] == "missing_evidence"

    tops_none: list[list[dict[str, Any]] | None] = [
        _top_entry(10, -0.1, 99, -1.0),
        None,
        _top_entry(12, -0.1, 99, -1.0),
        _top_entry(13, -0.1, 99, -1.0),
    ]
    a_comp_none = _make_completion([10, 20, 12, 13], top_logprobs=tops_none)
    calib_rs2, buggy_rs2 = _build_calib_and_buggy(tmp_path / "top_none", a_comp_none)
    st_rec2 = next(r for r in _read_records(buggy_rs2) if r["kind"] == "stateful")
    assert st_rec2["turns"][0]["non_finite_indexes"] == []
    assert 1 in st_rec2["turns"][0]["null_indexes"]
    verdicts2 = _run_verdict(buggy_rs2, calib_rs2)
    assert verdicts2[0]["non_finite"] is False
    assert verdicts2[0]["outcome"] == "ERROR"
    assert verdicts2[0]["reason"] == "missing_evidence"


@pytest.mark.parametrize("bad_val", [math.nan, math.inf, -math.inf])
def test_engine_non_finite_chosen_logprob_flagged_anomalous(tmp_path: Path, bad_val: float) -> None:
    a_comp = _make_completion([10, 11, 12, 13], logprobs=[-0.1, bad_val, -0.1, -0.1])
    calib_rs, buggy_rs = _build_calib_and_buggy(tmp_path, a_comp)
    st_rec = next(r for r in _read_records(buggy_rs) if r["kind"] == "stateful")
    assert st_rec["turns"][0]["non_finite_indexes"] == [1]

    verdicts = _run_verdict(buggy_rs, calib_rs)
    assert len(verdicts) == 1
    assert verdicts[0]["non_finite"] is True
    assert verdicts[0]["outcome"] == "ANOMALOUS"
    assert verdicts[0]["reason"] == "non_finite"


def test_engine_non_finite_chosen_with_none_top_not_masked(tmp_path: Path) -> None:
    tops: list[list[dict[str, Any]] | None] = [
        _top_entry(10, -0.1, 99, -1.0),
        None,
        _top_entry(12, -0.1, 99, -1.0),
        _top_entry(13, -0.1, 99, -1.0),
    ]
    a_comp = _make_completion(
        [10, 11, 12, 13],
        logprobs=[-0.1, math.nan, -0.1, -0.1],
        top_logprobs=tops,
    )
    calib_rs, buggy_rs = _build_calib_and_buggy(tmp_path, a_comp)
    st_rec = next(r for r in _read_records(buggy_rs) if r["kind"] == "stateful")
    assert 1 in st_rec["turns"][0]["non_finite_indexes"]
    assert 1 not in st_rec["turns"][0]["null_indexes"]

    verdicts = _run_verdict(buggy_rs, calib_rs)
    assert verdicts[0]["non_finite"] is True
    assert verdicts[0]["outcome"] == "ANOMALOUS"
    assert verdicts[0]["reason"] == "non_finite"


def test_engine_non_finite_top_candidate_at_divergence_flagged_anomalous(tmp_path: Path) -> None:
    tops: list[list[dict[str, Any]] | None] = [
        _top_entry(10, -0.1, 99, -1.0),
        _top_entry(20, math.inf, 11, -1.2),
        _top_entry(12, -0.1, 99, -1.0),
        _top_entry(13, -0.1, 99, -1.0),
    ]
    a_comp = _make_completion([10, 20, 12, 13], top_logprobs=tops)
    calib_rs, buggy_rs = _build_calib_and_buggy(tmp_path, a_comp)
    st_rec = next(r for r in _read_records(buggy_rs) if r["kind"] == "stateful")
    assert st_rec["turns"][0]["non_finite_indexes"] == [1]

    verdicts = _run_verdict(buggy_rs, calib_rs)
    assert verdicts[0]["non_finite"] is True
    assert verdicts[0]["outcome"] == "ANOMALOUS"
    assert verdicts[0]["reason"] == "non_finite"


def test_missing_alignment_seed_and_n_probs_raise(tmp_path: Path) -> None:
    no_align = _make_c5_record("c5-02a", a_comp=_make_completion([10, 11, 12, 13], alignment=None))
    idx_align = _write_index(tmp_path / "no_align", "buggy", [("c5-02a", "held_out", no_align)])
    with pytest.raises(ValueError, match="alignment"):
        convert_input(idx_align, tmp_path / "out_align", _BUGGY_OPTS)

    no_seed = _make_c5_record("c5-02a", drop_req_keys=("seed",))
    idx_seed = _write_index(tmp_path / "no_seed", "buggy", [("c5-02a", "held_out", no_seed)])
    with pytest.raises(ValueError, match="seed"):
        convert_input(idx_seed, tmp_path / "out_seed", _BUGGY_OPTS)

    no_n_probs = _make_c5_record("c5-02a", drop_req_keys=("n_probs",))
    idx_np = _write_index(tmp_path / "no_n_probs", "buggy", [("c5-02a", "held_out", no_n_probs)])
    with pytest.raises(ValueError, match="n_probs"):
        convert_input(idx_np, tmp_path / "out_n_probs", _BUGGY_OPTS)

    bool_seed = _make_c5_record("c5-02a", req_overrides={"seed": True})
    idx_bool = _write_index(tmp_path / "bool_seed", "buggy", [("c5-02a", "held_out", bool_seed)])
    with pytest.raises(ValueError, match="seed"):
        convert_input(idx_bool, tmp_path / "out_bool", _BUGGY_OPTS)


def test_clean_early_eos_keeps_generation_and_excludes_as_early_eos(tmp_path: Path) -> None:
    a_comp = _make_completion([10, 11], stop_type="eos")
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


def test_early_eos_with_nan_still_flagged_non_finite_anomalous(tmp_path: Path) -> None:
    a_comp = _make_completion([10, 11], logprobs=[-0.1, math.nan], stop_type="eos")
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
