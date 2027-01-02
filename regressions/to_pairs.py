"""Convert T6/D25 regression JSON outputs into sbv schema-2 RunStore directories."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import re
import shutil
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sbv import __version__
from sbv.cases import parse_cases
from sbv.config import EngineRef, ModelRef, RunSettings, ServerSettings, _config_id, _expand_server
from sbv.hashing import canonical_digest
from sbv.provenance import (
    UNVERIFIED,
    _cmake_value,
    child_env,
    git_state,
    machine_facts,
    machine_fingerprint,
    source_digest,
)
from sbv.store import SCHEMA, RunStore

_REPO_ROOT = Path(__file__).resolve().parent.parent
_MODELS_TSV = _REPO_ROOT / "scripts" / "models.tsv"
_ENGINES_DIR = _REPO_ROOT / "engines"
_BACKEND = "cpu"
_NON_REPLAY_COMPARISONS = {
    9: ("lora_effect_scale0_vs_active",),
    13: ("lora_effect_scale0_vs_scale1",),
}
# Replay comparisons a record holds that are not planned arms; listed only for these candidates.
_UNPLANNED_COMPARISONS = {
    13: (
        "control_step4_vs_state_free_scale1",
        "step3_vs_state_free_scale1",
        "step5b_vs_state_free_scale1",
    ),
}


@dataclass(frozen=True)
class ModelEntry:
    name: str
    quant: str
    filename: str
    sha256: str


@dataclass(frozen=True)
class SideContext:
    label: str
    request: dict[str, Any]
    prompt_tokens: list[int]
    server_args: list[str]
    record_ineligible: Sequence[Mapping[str, Any]]


@dataclass(frozen=True)
class SideData:
    label: str
    request: dict[str, Any]
    prompt_tokens: list[int]
    generated_token_ids: list[int]
    logprobs: list[float | None]
    top_logprobs: list[list[dict[str, Any]] | None]
    stop_type: str
    truncated: bool
    tokens_evaluated: int
    tokens_cached: int
    alignment: str | None
    server_args: list[str]
    early_eos: dict[str, Any] | None
    null_indexes: tuple[int, ...] | None = None
    ambiguous_indexes: tuple[int, ...] | None = None
    non_finite_indexes: tuple[int, ...] = ()


@dataclass(frozen=True)
class ArmData:
    arm: str
    server: ServerSettings
    steps_toml: tuple[dict[str, Any], ...]
    turn_index: int
    n_predict: int
    normalizations: tuple[str, ...]
    stateful: SideData
    replay: SideData
    seed: int | None
    n_probs: int | None
    missing_evidence: tuple[str, ...] = ()


@dataclass(frozen=True)
class ConvertOptions:
    variant: str | None = None
    side: str | None = None
    probe_group: bool = False
    force: bool = False


@dataclass(frozen=True)
class InputUnit:
    candidate: int
    variant: str
    side: str
    case_id: str
    repeat: int
    prompt_group: str | None
    record_path: Path
    record: dict[str, Any]
    probe_grouped: bool = False


def _require_mapping(obj: object, what: str) -> Mapping[str, Any]:
    if not isinstance(obj, Mapping):
        raise ValueError(f"expected mapping for {what}, got {type(obj).__name__}")
    return obj


def _require_int_list(obj: object, what: str) -> list[int]:
    if not isinstance(obj, list) or not all(type(x) is int for x in obj):
        raise ValueError(f"missing or invalid int list for {what}")
    return list(obj)


def _require_str(obj: Mapping[str, Any], key: str, what: str) -> str:
    val = obj.get(key)
    if not isinstance(val, str) or not val:
        raise ValueError(f"missing or invalid string {key!r} in {what}")
    return val


def _opt_str(obj: Mapping[str, Any], key: str) -> str | None:
    val = obj.get(key)
    return val if isinstance(val, str) and val else None


def _opt_int(obj: Mapping[str, Any], key: str) -> int | None:
    val = obj.get(key)
    return val if type(val) is int else None


def _require_int(obj: Mapping[str, Any], key: str, what: str) -> int:
    val = obj.get(key)
    if type(val) is not int:
        raise ValueError(f"missing or invalid integer {key!r} in {what}")
    return val


def _parse_optional_index_list(
    obj: Mapping[str, Any], key: str, what: str
) -> tuple[int, ...] | None:
    """Read an optional list of integer token indexes verbatim."""
    raw = obj.get(key)
    if raw is None:
        return None
    if not isinstance(raw, list) or not all(type(x) is int for x in raw):
        raise ValueError(f"invalid {key!r} in {what}")
    return tuple(raw)


def _parse_client_non_finite_indexes(
    obj: Mapping[str, Any], what: str, *, key: str = "non_finite_indexes"
) -> tuple[int, ...]:
    """Read client-recorded non_finite_indexes verbatim; never infer from null or floats."""
    parsed = _parse_optional_index_list(obj, key, what)
    return () if parsed is None else tuple(sorted(set(parsed)))


def _arm_evidence(
    stateful: SideData, replay: SideData
) -> tuple[int | None, int | None, tuple[str, ...]]:
    missing: list[str] = []
    if stateful.alignment is None or replay.alignment is None:
        missing.append("alignment")
    st_seed = _opt_int(stateful.request, "seed")
    rp_seed = _opt_int(replay.request, "seed")
    if st_seed is None or rp_seed is None:
        missing.append("seed")
    st_np = _opt_int(stateful.request, "n_probs")
    rp_np = _opt_int(replay.request, "n_probs")
    if st_np is None or rp_np is None:
        missing.append("n_probs")
    seed = rp_seed if (st_seed is not None and rp_seed is not None) else None
    n_probs = rp_np if (st_np is not None and rp_np is not None) else None
    return seed, n_probs, tuple(missing)


def _base_server_settings(**overrides: Any) -> ServerSettings:
    params: dict[str, Any] = {
        "flash_attn": "off",
        "parallel": 1,
        "fit": "off",
        "kv_unified": False,
        "cache_ram": 0,
        "cache_prompt": False,
        "cache_idle_slots": False,
        "context_shift": False,
        "cache_reuse": 0,
        "checkpoint_min_step": 8192,
        "swa_full": False,
        "ctx_checkpoints": 0,
        "ctx_size": 4096,
        "gpu_layers": 0,
        "device": "none",
        "threads": 8,
        "batch_size": 512,
        "ubatch_size": 512,
        "cache_type_k": "f16",
        "cache_type_v": "f16",
    }
    params.update(overrides)
    return ServerSettings(**params)


def _load_models_tsv(manifest_path: Path) -> tuple[ModelEntry, ...]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"models manifest not found: {manifest_path}")
    entries: list[ModelEntry] = []
    for raw in manifest_path.read_text(encoding="utf-8").splitlines():
        if not raw or raw.startswith("#"):
            continue
        cols = raw.split("\t")
        if len(cols) != 6:
            continue
        entries.append(ModelEntry(name=cols[0], quant=cols[1], filename=cols[4], sha256=cols[5]))
    return tuple(entries)


def _resolve_model(models: Sequence[ModelEntry], *, model_sha256: str, model_ref: str) -> ModelRef:
    for entry in models:
        if entry.sha256 == model_sha256:
            return ModelRef(entry.name, entry.quant, entry.filename, model_sha256)
    basename = Path(model_ref).name
    for entry in models:
        if entry.filename == basename:
            return ModelRef(entry.name, entry.quant, entry.filename, model_sha256)
    raise ValueError(
        f"model sha256={model_sha256!r} ({basename!r}) not found in {_MODELS_TSV.name}"
    )


def _clean_request(
    raw_req: object,
    *,
    what: str,
    strip_keys: Sequence[str] = (),
) -> tuple[dict[str, Any], tuple[str, ...]]:
    req_map = _require_mapping(raw_req, what)
    _require_int(req_map, "n_predict", what)
    drop = {"prompt", *strip_keys}
    removed = tuple(sorted(k for k in drop if k != "prompt" and k in req_map))
    cleaned = {k: v for k, v in req_map.items() if k not in drop}
    return cleaned, removed


def _json_safe_logprob(value: object, *, what: str) -> float | None:
    """Keep None as None; encode raw non-finite floats as None for RunStore without flagging."""
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        num = float(value)
        return num if math.isfinite(num) else None
    raise ValueError(f"invalid logprob value {value!r} in {what}")


def _validate_top_entry(entry: object, *, what: str) -> list[dict[str, Any]] | None:
    if entry is None:
        return None
    if not isinstance(entry, list):
        raise ValueError(f"invalid top_logprobs entry in {what}")
    parsed: list[dict[str, Any]] = []
    for cand in entry:
        if not isinstance(cand, Mapping):
            raise ValueError(f"invalid top_logprobs candidate in {what}")
        parsed.append(
            {"id": int(cand["id"]), "logprob": _json_safe_logprob(cand.get("logprob"), what=what)}
        )
    return parsed


def _validate_completion_arrays(
    tokens: Sequence[int],
    raw_lps: object,
    raw_tops: object,
    *,
    what: str,
) -> tuple[list[float | None], list[list[dict[str, Any]] | None]]:
    if not isinstance(raw_lps, list) or len(raw_lps) != len(tokens):
        raise ValueError(f"logprobs length mismatch in {what}")
    if not isinstance(raw_tops, list) or len(raw_tops) != len(tokens):
        raise ValueError(f"top_logprobs length mismatch in {what}")
    lps = [_json_safe_logprob(raw_lp, what=what) for raw_lp in raw_lps]
    tops = [_validate_top_entry(entry, what=what) for entry in raw_tops]
    return lps, tops


def _detect_early_eos(
    *,
    label: str,
    generated_count: int,
    expected_n_predict: int,
    stop_type: str,
    record_ineligible: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    if generated_count < expected_n_predict:
        if stop_type == "eos":
            return {
                "type": "early_eos",
                "message": (
                    f"{label}: generated {generated_count}/{expected_n_predict} "
                    f"tokens (stop_type='eos')"
                ),
            }
        raise ValueError(
            f"{label}: short generation {generated_count}/{expected_n_predict} "
            f"with stop_type={stop_type!r}"
        )
    for item in record_ineligible:
        item_label = str(item.get("label", ""))
        if item_label == label or item_label.startswith(f"{label}:"):
            return {
                "type": str(item.get("reason", "early_eos")),
                "message": f"{item_label}: marked ineligible in source record",
            }
    return None


def _side_from_completion(comp_obj: object, ctx: SideContext) -> SideData:
    comp = _require_mapping(comp_obj, f"{ctx.label}.completion")
    tokens = _require_int_list(comp.get("generated_token_ids"), f"{ctx.label}.generated_token_ids")
    lps, tops = _validate_completion_arrays(
        tokens, comp.get("logprobs"), comp.get("top_logprobs"), what=ctx.label
    )
    null_idxs = _parse_optional_index_list(comp, "null_indexes", ctx.label)
    amb_idxs = _parse_optional_index_list(comp, "ambiguous_indexes", ctx.label)
    non_finite = _parse_client_non_finite_indexes(comp, ctx.label)
    stop_type = _require_str(comp, "stop_type", ctx.label)
    truncated = comp.get("truncated")
    if type(truncated) is not bool:
        raise ValueError(f"missing bool 'truncated' in {ctx.label}")
    evaluated = comp.get("tokens_evaluated")
    cached = comp.get("tokens_cached")
    if type(evaluated) is not int or type(cached) is not int:
        raise ValueError(f"missing integer token counts in {ctx.label}")
    early = _detect_early_eos(
        label=ctx.label,
        generated_count=len(tokens),
        expected_n_predict=int(ctx.request["n_predict"]),
        stop_type=stop_type,
        record_ineligible=ctx.record_ineligible,
    )
    return SideData(
        label=ctx.label,
        request=ctx.request,
        prompt_tokens=ctx.prompt_tokens,
        generated_token_ids=tokens,
        logprobs=lps,
        top_logprobs=tops,
        stop_type=stop_type,
        truncated=truncated,
        tokens_evaluated=evaluated,
        tokens_cached=cached,
        alignment=_opt_str(comp, "alignment"),
        server_args=ctx.server_args,
        early_eos=early,
        null_indexes=null_idxs,
        ambiguous_indexes=amb_idxs,
        non_finite_indexes=non_finite,
    )


def _side_from_c10_stream(
    stateful_obj: object,
    *,
    request: dict[str, Any],
    prompt_tokens: list[int],
    record_ineligible: Sequence[Mapping[str, Any]],
) -> SideData:
    st = _require_mapping(stateful_obj, "stateful")
    tokens = _require_int_list(st.get("stream_tokens"), "stateful.stream_tokens")
    lps, tops = _validate_completion_arrays(
        tokens, st.get("stream_logprobs"), st.get("stream_top_logprobs"), what="stateful"
    )
    null_idxs = _parse_optional_index_list(st, "stream_null_indexes", "stateful")
    amb_idxs = _parse_optional_index_list(st, "stream_ambiguous_indexes", "stateful")
    non_finite = _parse_client_non_finite_indexes(st, "stateful", key="stream_non_finite_indexes")
    chunks = st.get("stream_chunks")
    if not isinstance(chunks, list) or not chunks:
        raise ValueError("missing non-empty stateful.stream_chunks")
    last_chunk = _require_mapping(chunks[-1], "stateful.stream_chunks[-1]")
    stop_type = "none"
    for chunk in chunks:
        if isinstance(chunk, Mapping) and isinstance(chunk.get("stop_type"), str):
            stop_type = str(chunk["stop_type"])
    if stop_type == "none":
        raise ValueError("missing stop_type in stateful.stream_chunks")
    truncated = last_chunk.get("truncated")
    if type(truncated) is not bool:
        raise ValueError("missing bool 'truncated' in stateful.stream_chunks[-1]")
    evaluated = last_chunk.get("tokens_evaluated")
    cached = last_chunk.get("tokens_cached")
    if type(evaluated) is not int or type(cached) is not int:
        raise ValueError("missing token counts in stateful.stream_chunks[-1]")
    raw_argv = st.get("argv", [])
    argv = [str(a) for a in raw_argv] if isinstance(raw_argv, list) else []
    early = _detect_early_eos(
        label="stateful",
        generated_count=len(tokens),
        expected_n_predict=int(request["n_predict"]),
        stop_type=stop_type,
        record_ineligible=record_ineligible,
    )
    return SideData(
        label="stateful",
        request=request,
        prompt_tokens=prompt_tokens,
        generated_token_ids=tokens,
        logprobs=lps,
        top_logprobs=tops,
        stop_type=stop_type,
        truncated=truncated,
        tokens_evaluated=evaluated,
        tokens_cached=cached,
        alignment=_opt_str(st, "stream_alignment"),
        server_args=argv,
        early_eos=early,
        null_indexes=null_idxs,
        ambiguous_indexes=amb_idxs,
        non_finite_indexes=non_finite,
    )


def _extract_c10(rec: Mapping[str, Any]) -> list[ArmData]:
    prompts = _require_mapping(rec.get("prompts"), "c10.prompts")
    prompt_tokens = _require_int_list(prompts.get("bread_tokens"), "c10.prompts.bread_tokens")
    inelig = _ineligible_list(rec)
    sf_obj = _require_mapping(rec.get("state_free"), "c10.state_free")
    st_obj = _require_mapping(rec.get("stateful"), "c10.stateful")
    sf_req, _ = _clean_request(sf_obj.get("request"), what="c10.state_free.request")
    st_req, st_norm = _clean_request(
        st_obj.get("stream_request"), what="c10.stateful.stream_request", strip_keys=("stream",)
    )
    sf_argv_raw = sf_obj.get("argv", [])
    sf_argv = [str(a) for a in sf_argv_raw] if isinstance(sf_argv_raw, list) else []
    replay = _side_from_completion(
        sf_obj.get("reply"),
        SideContext("baseline", sf_req, prompt_tokens, sf_argv, inelig),
    )
    stateful = _side_from_c10_stream(
        st_obj, request=st_req, prompt_tokens=prompt_tokens, record_ineligible=inelig
    )
    n_pred = int(sf_req["n_predict"])
    return [
        ArmData(
            arm="stateful_vs_state_free",
            server=_base_server_settings(parallel=2, cache_ram=1024, cache_prompt=True),
            steps_toml=(
                {"do": "complete", "text": "prime", "n_predict": 4},
                {"do": "complete", "text": "target", "n_predict": n_pred},
            ),
            turn_index=1,
            n_predict=n_pred,
            normalizations=tuple(f"stripped {k} from stateful request" for k in st_norm),
            stateful=stateful,
            replay=replay,
            seed=_arm_evidence(stateful, replay)[0],
            n_probs=_arm_evidence(stateful, replay)[1],
            missing_evidence=_arm_evidence(stateful, replay)[2],
        )
    ]


def _extract_c5(rec: Mapping[str, Any]) -> list[ArmData]:
    prompts = _require_mapping(rec.get("prompts"), "c5.prompts")
    reqs = _require_mapping(rec.get("requests"), "c5.requests")
    cases = _require_mapping(rec.get("cases"), "c5.cases")
    inelig = _ineligible_list(rec)
    prompt_tokens = _require_int_list(prompts.get("full_tokens"), "c5.prompts.full_tokens")
    cached_req, _ = _clean_request(reqs.get("cached"), what="c5.requests.cached")
    sf_req, _ = _clean_request(reqs.get("state_free"), what="c5.requests.state_free")
    n_pred = int(sf_req["n_predict"])
    server = _base_server_settings(
        parallel=1,
        cache_ram=0,
        cache_prompt=True,
        flash_attn="on",
        cache_type_k="q8_0",
        cache_type_v="q8_0",
    )
    steps = (
        {"do": "complete", "text": "prefill", "n_predict": 1},
        {"do": "save"},
        {"do": "restart"},
        {"do": "restore"},
        {"do": "complete", "text": "continue", "n_predict": n_pred},
    )
    c_side = _side_from_completion(
        _require_mapping(cases.get("c_state_free"), "c5.c").get("completion"),
        SideContext("c_state_free", sf_req, prompt_tokens, [], inelig),
    )
    arms: list[ArmData] = []
    for arm_name, st_key in (("a_vs_c", "a_mismatch"), ("b_vs_c", "b_control")):
        st_side = _side_from_completion(
            _require_mapping(cases.get(st_key), f"c5.{st_key}").get("completion"),
            SideContext(st_key, cached_req, prompt_tokens, [], inelig),
        )
        arms.append(
            ArmData(
                arm=arm_name,
                server=server,
                steps_toml=steps,
                turn_index=1,
                n_predict=n_pred,
                normalizations=(),
                stateful=st_side,
                replay=c_side,
                seed=_arm_evidence(st_side, c_side)[0],
                n_probs=_arm_evidence(st_side, c_side)[1],
                missing_evidence=_arm_evidence(st_side, c_side)[2],
            )
        )
    return arms


def _extract_c3(rec: Mapping[str, Any]) -> list[ArmData]:
    prompts = _require_mapping(rec.get("prompts"), "c3.prompts")
    reqs = _require_mapping(rec.get("requests"), "c3.requests")
    cases = _require_mapping(rec.get("cases"), "c3.cases")
    inelig = _ineligible_list(rec)
    prompt_tokens = _require_int_list(prompts.get("verify_tokens"), "c3.prompts.verify_tokens")
    verify_req, _ = _clean_request(reqs.get("verify"), what="c3.requests.verify")
    n_pred = int(verify_req["n_predict"])
    server = _base_server_settings(
        parallel=2, cache_ram=0, cache_prompt=True, kv_unified=True, flash_attn="off", ctx_size=1024
    )
    steps = (
        {"do": "complete", "text": "prefill", "n_predict": 1},
        {"do": "save"},
        {"do": "restart"},
        {"do": "restore"},
        {"do": "complete", "text": "verify", "n_predict": n_pred},
    )
    c_side = _side_from_completion(
        _require_mapping(cases.get("c_state_free"), "c3.c").get("completion"),
        SideContext("c_state_free", verify_req, prompt_tokens, [], inelig),
    )
    arms: list[ArmData] = []
    for arm_name, st_key in (
        ("a_vs_c", "a_corrupted_restore"),
        ("b_vs_c", "b_control_clean_restore"),
    ):
        st_side = _side_from_completion(
            _require_mapping(cases.get(st_key), f"c3.{st_key}").get("completion"),
            SideContext(st_key, verify_req, prompt_tokens, [], inelig),
        )
        arms.append(
            ArmData(
                arm=arm_name,
                server=server,
                steps_toml=steps,
                turn_index=1,
                n_predict=n_pred,
                normalizations=(),
                stateful=st_side,
                replay=c_side,
                seed=_arm_evidence(st_side, c_side)[0],
                n_probs=_arm_evidence(st_side, c_side)[1],
                missing_evidence=_arm_evidence(st_side, c_side)[2],
            )
        )
    return arms


def _extract_c6(rec: Mapping[str, Any]) -> list[ArmData]:
    prompts = _require_mapping(rec.get("prompts"), "c6.prompts")
    reqs = _require_mapping(rec.get("requests"), "c6.requests")
    cases = _require_mapping(rec.get("cases"), "c6.cases")
    inelig = _ineligible_list(rec)
    shift_prompt = _require_int_list(
        _require_mapping(reqs.get("turn2_slot0"), "c6.turn2_slot0").get("prompt"),
        "c6.requests.turn2_slot0.prompt",
    )
    ctrl_prompt = _require_int_list(prompts.get("ctrl_tokens"), "c6.prompts.ctrl_tokens")
    shift_server = _base_server_settings(
        parallel=2, cache_ram=0, cache_prompt=True, context_shift=True, ctx_size=512
    )
    ctrl_server = _base_server_settings(
        parallel=2, cache_ram=0, cache_prompt=False, context_shift=False, ctx_size=1024
    )
    c_case = _require_mapping(cases.get("c_single_stream"), "c6.c_single_stream")
    c_req, _ = _clean_request(reqs.get("turn2_slot0"), what="c6.requests.turn2_slot0")
    c_req_no_slot, _ = _clean_request(
        reqs.get("turn2_slot0"), what="c6.requests.turn2_slot0", strip_keys=("id_slot",)
    )
    a_case = _require_mapping(cases.get("a_multistream_slot1"), "c6.a_multistream_slot1")
    a_req, a_norm = _clean_request(
        reqs.get("turn2_slot1"), what="c6.requests.turn2_slot1", strip_keys=("id_slot",)
    )
    b_case = _require_mapping(cases.get("b_multistream_slot0"), "c6.b_multistream_slot0")
    n_pred = int(c_req["n_predict"])
    shift_steps = (
        {"do": "complete", "text": "turn1", "n_predict": 4},
        {"do": "complete", "text": "turn2", "n_predict": n_pred},
    )
    ctrl2_case = _require_mapping(cases.get("control_2stream_no_shift"), "c6.ctrl2")
    ctrl1_case = _require_mapping(cases.get("control_1stream_no_shift"), "c6.ctrl1")
    ctrl_req, ctrl_norm = _clean_request(
        reqs.get("ctrl_state_free"), what="c6.requests.ctrl_state_free", strip_keys=("id_slot",)
    )

    def _c6_side(
        case_map: Mapping[str, Any], label: str, req: dict[str, Any], pt: list[int]
    ) -> SideData:
        raw_argv = case_map.get("argv", [])
        argv = [str(x) for x in raw_argv] if isinstance(raw_argv, list) else []
        return _side_from_completion(
            case_map.get("completion"),
            SideContext(label, req, pt, argv, inelig),
        )

    slot_note = tuple(
        f"stripped {k} on both sides (2-stream slot 1 vs 1-stream slot 0)" for k in a_norm
    )
    ctrl_note = tuple(
        f"stripped {k} on both sides (2-stream slot 1 vs 1-stream slot 0)" for k in ctrl_norm
    )
    return [
        ArmData(
            arm="a_vs_c",
            server=shift_server,
            steps_toml=shift_steps,
            turn_index=1,
            n_predict=n_pred,
            normalizations=slot_note,
            stateful=(a_side := _c6_side(a_case, "a_multistream_slot1", a_req, shift_prompt)),
            replay=(c_no_slot := _c6_side(c_case, "c_single_stream", c_req_no_slot, shift_prompt)),
            seed=_arm_evidence(a_side, c_no_slot)[0],
            n_probs=_arm_evidence(a_side, c_no_slot)[1],
            missing_evidence=_arm_evidence(a_side, c_no_slot)[2],
        ),
        ArmData(
            arm="b_vs_c",
            server=shift_server,
            steps_toml=shift_steps,
            turn_index=1,
            n_predict=n_pred,
            normalizations=(),
            stateful=(b_side := _c6_side(b_case, "b_multistream_slot0", c_req, shift_prompt)),
            replay=(c_slot := _c6_side(c_case, "c_single_stream", c_req, shift_prompt)),
            seed=_arm_evidence(b_side, c_slot)[0],
            n_probs=_arm_evidence(b_side, c_slot)[1],
            missing_evidence=_arm_evidence(b_side, c_slot)[2],
        ),
        ArmData(
            arm="control_no_shift_2stream_vs_1stream",
            server=ctrl_server,
            steps_toml=({"do": "complete", "text": "control", "n_predict": n_pred},),
            turn_index=0,
            n_predict=n_pred,
            normalizations=ctrl_note,
            stateful=(
                ctrl2 := _c6_side(ctrl2_case, "control_2stream_no_shift", ctrl_req, ctrl_prompt)
            ),
            replay=(
                ctrl1 := _c6_side(ctrl1_case, "control_1stream_no_shift", ctrl_req, ctrl_prompt)
            ),
            seed=_arm_evidence(ctrl2, ctrl1)[0],
            n_probs=_arm_evidence(ctrl2, ctrl1)[1],
            missing_evidence=_arm_evidence(ctrl2, ctrl1)[2],
        ),
    ]


def _extract_c1(rec: Mapping[str, Any]) -> list[ArmData]:
    prompts = _require_mapping(rec.get("prompts"), "c1.prompts")
    reqs = _require_mapping(rec.get("requests"), "c1.requests")
    cases = _require_mapping(rec.get("cases"), "c1.cases")
    inelig = _ineligible_list(rec)
    prompt_tokens = _require_int_list(prompts.get("p2_tokens"), "c1.prompts.p2_tokens")
    cached_req, _ = _clean_request(reqs.get("cached_p2"), what="c1.requests.cached_p2")
    sf_req, _ = _clean_request(reqs.get("state_free_p2"), what="c1.requests.state_free_p2")
    n_pred = int(sf_req["n_predict"])
    server = _base_server_settings(
        parallel=1,
        cache_ram=0,
        cache_prompt=True,
        ctx_checkpoints=8,
        checkpoint_min_step=1,
        swa_full=False,
        ctx_size=2048,
    )
    c_side = _side_from_completion(
        _require_mapping(cases.get("c_state_free"), "c1.c").get("reply"),
        SideContext("c_state_free", sf_req, prompt_tokens, [], inelig),
    )
    a_side = _side_from_completion(
        _require_mapping(cases.get("a_mismatch"), "c1.a").get("reply"),
        SideContext("a_mismatch", cached_req, prompt_tokens, [], inelig),
    )
    b_side = _side_from_completion(
        _require_mapping(cases.get("b_control"), "c1.b").get("reply"),
        SideContext("b_control", cached_req, prompt_tokens, [], inelig),
    )
    return [
        ArmData(
            arm="a_vs_c",
            server=server,
            steps_toml=(
                {"do": "complete", "text": "u5", "n_predict": 1},
                {"do": "complete", "text": "p1", "n_predict": 1},
                {"do": "complete", "text": "p2", "n_predict": n_pred},
            ),
            turn_index=2,
            n_predict=n_pred,
            normalizations=(),
            stateful=a_side,
            replay=c_side,
            seed=_arm_evidence(a_side, c_side)[0],
            n_probs=_arm_evidence(a_side, c_side)[1],
            missing_evidence=_arm_evidence(a_side, c_side)[2],
        ),
        ArmData(
            arm="b_vs_c",
            server=server,
            steps_toml=(
                {"do": "complete", "text": "p5", "n_predict": 1},
                {"do": "complete", "text": "p2", "n_predict": n_pred},
            ),
            turn_index=1,
            n_predict=n_pred,
            normalizations=(),
            stateful=b_side,
            replay=c_side,
            seed=_arm_evidence(b_side, c_side)[0],
            n_probs=_arm_evidence(b_side, c_side)[1],
            missing_evidence=_arm_evidence(b_side, c_side)[2],
        ),
    ]


def _c9_final_completion(case_map: Mapping[str, Any], what: str) -> object:
    steps = case_map.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError(f"missing non-empty 'steps' in {what}")
    return _require_mapping(steps[-1], f"{what}.steps[-1]").get("completion")


def _extract_c9(rec: Mapping[str, Any]) -> list[ArmData]:
    prompts = _require_mapping(rec.get("prompts"), "c9.prompts")
    reqs = _require_mapping(rec.get("requests"), "c9.requests")
    cases = _require_mapping(rec.get("cases"), "c9.cases")
    inelig = _ineligible_list(rec)
    prompt_tokens = _require_int_list(prompts.get("prompt_p_tokens"), "c9.prompts.prompt_p_tokens")
    cached_req, _ = _clean_request(reqs.get("target_cached"), what="c9.requests.target_cached")
    sf_req, _ = _clean_request(reqs.get("state_free"), what="c9.requests.state_free")
    n_pred = int(sf_req["n_predict"])
    server = _base_server_settings(parallel=1, cache_ram=1024, cache_prompt=True)
    steps = (
        {"do": "complete", "text": "prime_p", "n_predict": 8},
        {"do": "complete", "text": "evict_q", "n_predict": 8},
        {"do": "complete", "text": "target_p", "n_predict": n_pred},
    )
    c_side = _side_from_completion(
        _c9_final_completion(_require_mapping(cases.get("c_state_free"), "c9.c"), "c9.c"),
        SideContext("c_state_free", sf_req, prompt_tokens, [], inelig),
    )
    arms: list[ArmData] = []
    for arm_name, st_key in (("a_vs_c", "a_mismatch"), ("b_vs_c", "b_control")):
        st_side = _side_from_completion(
            _c9_final_completion(
                _require_mapping(cases.get(st_key), f"c9.{st_key}"), f"c9.{st_key}"
            ),
            SideContext(st_key, cached_req, prompt_tokens, [], inelig),
        )
        arms.append(
            ArmData(
                arm=arm_name,
                server=server,
                steps_toml=steps,
                turn_index=2,
                n_predict=n_pred,
                normalizations=(),
                stateful=st_side,
                replay=c_side,
                seed=_arm_evidence(st_side, c_side)[0],
                n_probs=_arm_evidence(st_side, c_side)[1],
                missing_evidence=_arm_evidence(st_side, c_side)[2],
            )
        )
    return arms


_C13_COMPARISONS = frozenset(
    {
        "control_scale0_vs_state_free_scale0",
        *_NON_REPLAY_COMPARISONS[13],
        *_UNPLANNED_COMPARISONS[13],
    }
)


def _c13_lora_scale(body: object, what: str) -> float:
    """The scale one recorded POST /lora-adapters body sets on adapter 0."""
    if not isinstance(body, list) or len(body) != 1:
        raise ValueError(f"{what}: expected one LoRA adapter entry")
    adapter = _require_mapping(body[0], f"{what}.body[0]")
    raw_scale = adapter.get("scale")
    if adapter.get("id") != 0 or not isinstance(raw_scale, (int, float)):
        raise ValueError(f"{what}: expected adapter id 0 with a numeric scale")
    if isinstance(raw_scale, bool):
        raise ValueError(f"{what}: expected adapter id 0 with a numeric scale")
    return float(raw_scale)


def _c13_completions(
    rec: Mapping[str, Any],
    trace_key: str,
    pattern: Sequence[tuple[bool, float]],
    prompt_tokens: list[int],
) -> list[dict[str, Any]]:
    """The first len(pattern) /completion bodies of one recorded request trace, checked.

    pattern[i] is (cache_prompt, LoRA scale last set by /lora-adapters) for completion i, as
    attempt 2 sends them. A trace that differs raises: the record is not the declared arm.
    """
    what = f"c13.requests.{trace_key}"
    trace = _require_mapping(rec.get("requests"), "c13.requests").get(trace_key)
    if not isinstance(trace, list):
        raise ValueError(f"missing request trace list {what}")
    scale: float | None = None
    bodies: list[dict[str, Any]] = []
    for pos, raw in enumerate(trace):
        if len(bodies) == len(pattern):
            break
        entry = _require_mapping(raw, f"{what}[{pos}]")
        path = entry.get("path")
        body = entry.get("body")
        if path == "/lora-adapters":
            scale = _c13_lora_scale(body, f"{what}[{pos}]")
            continue
        if path != "/completion":
            raise ValueError(f"{what}[{pos}]: unexpected request path {path!r}")
        req = _require_mapping(body, f"{what}[{pos}].body")
        want_cache, want_scale = pattern[len(bodies)]
        if req.get("cache_prompt") is not want_cache or scale != want_scale or "lora" in req:
            raise ValueError(
                f"{what}[{pos}]: expected cache_prompt={want_cache} at LoRA scale {want_scale} "
                f"with no per-request lora, got cache_prompt={req.get('cache_prompt')!r} "
                f"at scale {scale!r}"
            )
        if req.get("prompt") != prompt_tokens:
            raise ValueError(f"{what}[{pos}]: prompt is not the record's prompt_token_ids")
        bodies.append(dict(req))
    if len(bodies) != len(pattern):
        raise ValueError(f"{what}: expected at least {len(pattern)} /completion requests")
    return bodies


_C13_INDEX_LISTS = ("null_indexes", "ambiguous_indexes", "non_finite_indexes")


def _c13_absent_index_lists(comp_obj: object) -> tuple[str, ...]:
    """Index lists absent or null on a raw #13 completion; an empty list is valid evidence.

    Checked on the raw object because SideData turns an absent non_finite_indexes into ().
    """
    comp = comp_obj if isinstance(comp_obj, Mapping) else {}
    return tuple(name for name in _C13_INDEX_LISTS if comp.get(name) is None)


def _extract_c13(rec: Mapping[str, Any]) -> list[ArmData]:
    """#13 attempt 2 (--prompts): bug arm step 2 and the scale-0 healthy control, k = 2."""
    if rec.get("attempt") != 2:
        raise ValueError("c13: only attempt-2 --prompts records are supported")
    tok_req = _require_mapping(rec.get("tokenize_request"), "c13.tokenize_request")
    if tok_req.get("add_special") is not True:
        raise ValueError("c13: tokenize_request.add_special must be true")
    comparisons = _require_mapping(rec.get("comparisons"), "c13.comparisons")
    if set(comparisons) != _C13_COMPARISONS:
        raise ValueError(f"c13: unexpected comparisons {sorted(comparisons)}")
    prompt_tokens = _require_int_list(rec.get("prompt_token_ids"), "c13.prompt_token_ids")
    inelig = _ineligible_list(rec)
    seq = _require_mapping(rec.get("margin_sequence"), "c13.margin_sequence")
    state_free = _require_mapping(rec.get("state_free"), "c13.state_free")

    # Step 1a (scale 0, no cache), 1b (scale 1, no cache), then step 2 (scale 0, cache).
    seq_bodies = _c13_completions(
        rec, "margin_sequence", ((False, 0.0), (False, 1.0), (True, 0.0)), prompt_tokens
    )
    sf_body = _c13_completions(rec, "state_free_scale0", ((False, 0.0),), prompt_tokens)[0]
    ctrl_bodies = _c13_completions(
        rec, "control_scale0", ((False, 0.0), (True, 0.0)), prompt_tokens
    )
    step2_req, _ = _clean_request(seq_bodies[2], what="c13.requests.margin_sequence[step 2]")
    sf_req, _ = _clean_request(sf_body, what="c13.requests.state_free_scale0")
    ctrl_req, _ = _clean_request(ctrl_bodies[1], what="c13.requests.control_scale0[cached]")

    # Only an argv template (port 0, "<slot_dir>") is recorded, so no side claims a real argv.
    replay = _side_from_completion(
        state_free.get("scale0"),
        SideContext("state_free_scale0", sf_req, prompt_tokens, [], inelig),
    )
    step2 = _side_from_completion(
        seq.get("2_scale0_cache"),
        SideContext("step2_scale0_cache", step2_req, prompt_tokens, [], inelig),
    )
    control = _side_from_completion(
        rec.get("control_scale0"),
        SideContext("control_scale0", ctrl_req, prompt_tokens, [], inelig),
    )
    n_pred = int(sf_req["n_predict"])
    server = _base_server_settings(
        parallel=1, cache_ram=0, cache_prompt=True, ctx_size=2048, batch_size=1024
    )
    lora_sha = _require_str(rec, "lora_sha256", "c13")
    notes = (
        "LoRA scale changes (POST /lora-adapters before each step) cannot be expressed in the "
        "step list; the source record's request trace holds them",
        "per-request cache_prompt (false on the earlier steps, true on the compared turn) "
        "cannot be expressed in the step list",
        "every step re-sends the same prompt token ids, not the conversation so far",
        f"server flags --lora (sha256 {lora_sha}), --n-predict 64, --temp 0.0 and --seed 42 "
        "are outside ServerSettings; server_args are empty because only an argv template "
        "is recorded",
    )

    def _step(text: str, body: Mapping[str, Any]) -> dict[str, Any]:
        return {"do": "complete", "text": text, "n_predict": _require_int(body, "n_predict", text)}

    sf_gaps = _c13_absent_index_lists(state_free.get("scale0"))
    arms: list[ArmData] = []
    for arm_name, steps, stateful, st_gaps in (
        (
            "step2_vs_state_free_scale0",
            (
                _step("1a_scale0_nocache", seq_bodies[0]),
                _step("1b_scale1_nocache", seq_bodies[1]),
                _step("2_scale0_cache", seq_bodies[2]),
            ),
            step2,
            _c13_absent_index_lists(seq.get("2_scale0_cache")),
        ),
        (
            "control_scale0_vs_state_free_scale0",
            (
                _step("control_scale0_nocache", ctrl_bodies[0]),
                _step("control_scale0_cache", ctrl_bodies[1]),
            ),
            control,
            _c13_absent_index_lists(rec.get("control_scale0")),
        ),
    ):
        seed, n_probs, missing = _arm_evidence(stateful, replay)
        gaps = set(st_gaps) | set(sf_gaps)
        missing += tuple(name for name in _C13_INDEX_LISTS if name in gaps)
        arms.append(
            ArmData(
                arm=arm_name,
                server=server,
                steps_toml=steps,
                turn_index=len(steps) - 1,
                n_predict=n_pred,
                normalizations=notes,
                stateful=stateful,
                replay=replay,
                seed=seed,
                n_probs=n_probs,
                missing_evidence=missing,
            )
        )
    return arms


def _ineligible_list(rec: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    raw = rec.get("ineligible_sides")
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("invalid 'ineligible_sides' field")
    return [x for x in raw if isinstance(x, Mapping)]


_EXTRACTORS = {
    10: _extract_c10,
    5: _extract_c5,
    3: _extract_c3,
    6: _extract_c6,
    1: _extract_c1,
    9: _extract_c9,
    13: _extract_c13,
}


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-") or "default"


_VALID_CASE_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def _sanitize_case_id(value: str) -> str:
    if not _VALID_CASE_ID_RE.fullmatch(value):
        raise ValueError(
            f"invalid sbv case_id / prompt_id {value!r}: "
            f"must match {_VALID_CASE_ID_RE.pattern!r} without rewriting"
        )
    return value


def _toml_val(val: object) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, str):
        return json.dumps(val)
    raise TypeError(f"unsupported TOML scalar: {val!r}")


def _build_config_toml(
    *,
    run: RunSettings,
    engine_commit: str,
    model: ModelRef,
    server: ServerSettings,
    case_steps_by_id: Sequence[tuple[str, tuple[dict[str, Any], ...]]],
) -> str:
    lines = ["[run]"]
    for f in dataclasses.fields(run):
        lines.append(f"{f.name} = {_toml_val(getattr(run, f.name))}")
    lines += [
        "",
        "[engine]",
        f"commit = {_toml_val(engine_commit)}",
        f"backend = {_toml_val(_BACKEND)}",
    ]
    lines += ["", "[model]", f"name = {_toml_val(model.name)}", f"quant = {_toml_val(model.quant)}"]
    lines += ["", "[server]"]
    for f in dataclasses.fields(server):
        lines.append(f"{f.name} = {_toml_val(getattr(server, f.name))}")
    for case_id, steps in case_steps_by_id:
        lines += ["", "[[cases]]", f"id = {_toml_val(case_id)}"]
        for step in steps:
            lines.append("[[cases.steps]]")
            for key, val in step.items():
                lines.append(f"{key} = {_toml_val(val)}")
    text = "\n".join(lines) + "\n"
    parsed = tomllib.loads(text)
    _expand_server(parsed["server"])
    parse_cases(parsed["cases"])
    return text


def _build_facts_from_disk(engine_commit: str, binary_sha256: str) -> dict[str, Any]:
    eng_dir = _ENGINES_DIR / engine_commit[:12] / _BACKEND
    info_path = eng_dir / "build-info.json"
    cmake_args: Any = None
    build_info: dict[str, Any] = {
        "backend": _BACKEND,
        "commit": engine_commit,
        "binary_sha256": binary_sha256,
        "cmake_args": None,
    }
    if info_path.is_file():
        loaded = json.loads(info_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            build_info = {
                **loaded,
                "commit": engine_commit,
                "backend": _BACKEND,
                "binary_sha256": binary_sha256,
            }
            cmake_args = loaded.get("cmake_args")
    build_info.setdefault("cmake_args", cmake_args)
    cmake_dir = eng_dir / "cmake"
    if cmake_dir.is_dir():
        compiler = [
            _cmake_value(cmake_dir, "CMakeCXXCompiler.cmake", f"CMAKE_CXX_COMPILER_{p}")
            for p in ("ID", "VERSION")
        ]
        cxx_compiler = UNVERIFIED if UNVERIFIED in compiler else " ".join(compiler)
    else:
        cxx_compiler = UNVERIFIED
    return {
        "build_info": build_info,
        "cuda_toolkit_version": "none",
        "cxx_compiler": cxx_compiler,
        "devices": [UNVERIFIED],
    }


def _turn_dict(side: SideData, turn_index: int) -> dict[str, Any]:
    null_indexes = (
        list(side.null_indexes)
        if side.null_indexes is not None
        else [i for i, top in enumerate(side.top_logprobs) if top is None]
    )
    ambiguous_indexes = list(side.ambiguous_indexes) if side.ambiguous_indexes is not None else []
    non_finite_indexes = list(side.non_finite_indexes)
    return {
        "index": turn_index,
        "request": side.request,
        "prompt_token_ids": side.prompt_tokens,
        "generated_token_ids": side.generated_token_ids,
        "logprobs": side.logprobs,
        "top_logprobs": side.top_logprobs,
        "alignment": side.alignment,
        "null_indexes": null_indexes,
        "ambiguous_indexes": ambiguous_indexes,
        "non_finite_indexes": non_finite_indexes,
        "stop_type": side.stop_type,
        "truncated": side.truncated,
        "tokens_evaluated": side.tokens_evaluated,
        "tokens_cached": side.tokens_cached,
        "not_exercised": False,
    }


def _repo_rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(_REPO_ROOT).as_posix()
    except ValueError:
        return path.name


def _load_input_units(
    input_path: Path,
    *,
    variant_override: str | None,
    side_override: str | None,
    probe_group: bool = False,
) -> tuple[str, list[InputUnit], list[dict[str, Any]]]:
    data = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        raise ValueError(f"{input_path}: expected JSON object with 'entries' list")

    entries = data["entries"]
    if not entries:
        raise ValueError(f"{input_path}: 'entries' list is empty")

    sample = entries[0]
    if isinstance(sample, Mapping) and "output_files" in sample:
        if probe_group:
            raise ValueError("--probe-group is only valid for --prompts index JSON inputs")
        return _load_runner_manifest(input_path, entries)
    if isinstance(sample, Mapping) and "prompt_id" in sample and "out" in sample:
        variant = variant_override or input_path.parent.name
        side = side_override or input_path.stem
        if probe_group and side == "fixed":
            raise ValueError(
                "--probe-group must not be used on fixed calibration runs "
                "(it would break sbv.verdict.is_fitting_prompt)"
            )
        use_probe_group = probe_group or side == "buggy"
        return _load_calib_index(
            input_path, data, variant=variant, side=side, probe_group=use_probe_group
        )
    raise ValueError(f"{input_path}: unrecognized entries schema")


def _load_runner_manifest(
    manifest_path: Path, entries: Sequence[Mapping[str, Any]]
) -> tuple[str, list[InputUnit], list[dict[str, Any]]]:
    units: list[InputUnit] = []
    skipped: list[dict[str, Any]] = []
    for entry in entries:
        status = str(entry.get("status", ""))
        cand_raw = entry.get("candidate")
        cand = int(str(cand_raw))
        variant = str(entry.get("variant", "default"))
        side = str(entry.get("side", "unknown"))
        if status != "ok":
            skipped.append(
                {
                    "candidate": cand,
                    "variant": variant,
                    "side": side,
                    "status": status,
                    "error": entry.get("error"),
                }
            )
            continue
        json_paths = sorted(
            Path(p) for p in entry.get("output_files", ()) if str(p).endswith(".json")
        )
        if not json_paths:
            raise ValueError(f"manifest entry {cand}/{variant}/{side} has no JSON output_files")
        case_id = _sanitize_case_id(f"t6_c{cand}_{variant}")
        for idx, json_path in enumerate(json_paths):
            rec = json.loads(json_path.read_text(encoding="utf-8"))
            repeat = int(rec.get("run", idx + 1)) - 1 if "run" in rec else idx
            units.append(InputUnit(cand, variant, side, case_id, repeat, None, json_path, rec))
    return "runner_manifest", units, skipped


def _load_calib_index(
    index_path: Path,
    data: Mapping[str, Any],
    *,
    variant: str,
    side: str,
    probe_group: bool = False,
) -> tuple[str, list[InputUnit], list[dict[str, Any]]]:
    cand = int(data["candidate"])
    base_dir = index_path.parent
    units: list[InputUnit] = []
    for entry in data["entries"]:
        prompt_id = str(entry["prompt_id"])
        sanitized = _sanitize_case_id(prompt_id)
        case_id = f"p{cand}-{sanitized}" if probe_group else sanitized
        group = str(entry.get("prompt_group", "")) or None
        run_num = int(entry.get("run", 1))
        rec_path = base_dir / str(entry["out"])
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        units.append(
            InputUnit(
                candidate=cand,
                variant=variant,
                side=side,
                case_id=case_id,
                repeat=run_num - 1,
                prompt_group=group,
                record_path=rec_path,
                record=rec,
                probe_grouped=probe_group,
            )
        )
    return "calibration_index", units, []


def _side_record_error(err: dict[str, Any] | None) -> dict[str, Any] | None:
    return None if (err is None or err.get("type") == "early_eos") else err


def _append_pair_records(
    store: RunStore,
    common: Mapping[str, Any],
    st_key: str,
    arm_data: ArmData,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    rp_key = f"{st_key}:replay-{arm_data.turn_index}"
    st_err = arm_data.stateful.early_eos
    rp_err = arm_data.replay.early_eos
    for kind, key, side, err, link in (
        ("stateful", st_key, arm_data.stateful, st_err, {"replays": [rp_key]}),
        (
            "replay",
            rp_key,
            arm_data.replay,
            rp_err,
            {"replay_of": {"key": st_key, "turn_index": arm_data.turn_index}},
        ),
    ):
        rec_err = _side_record_error(err)
        store.append(
            {
                **common,
                "kind": kind,
                "key": key,
                **link,
                "status": "error" if rec_err is not None else "ok",
                "server_args": side.server_args,
                "turns": [_turn_dict(side, arm_data.turn_index)],
                "error": rec_err,
            }
        )
    return st_err, rp_err


def _unplanned_meta(candidate: int) -> dict[str, list[str]]:
    """The skipped_unplanned_comparisons key, only for candidates that have one."""
    if candidate not in _UNPLANNED_COMPARISONS:
        return {}
    return {"skipped_unplanned_comparisons": list(_UNPLANNED_COMPARISONS[candidate])}


def _missing_arm_meta(
    first: InputUnit,
    arm_name: str,
    sample_arm: ArmData,
    missing_details: list[dict[str, Any]],
    norm_set: list[str],
) -> dict[str, Any]:
    return {
        "dir": None,
        "candidate": first.candidate,
        "variant": first.variant,
        "side": first.side,
        "arm": arm_name,
        "probe_grouped": first.probe_grouped,
        "config_id": None,
        "engine_commit": _require_str(first.record, "engine_commit", str(first.record_path)),
        "model_sha256": _require_str(first.record, "model_sha256", str(first.record_path)),
        "step_pattern": [str(s["do"]) for s in sample_arm.steps_toml if s["do"] != "corrupt"],
        "turn_index": sample_arm.turn_index,
        "n_predict": sample_arm.n_predict,
        "pair_count": 0,
        "eligible_count": 0,
        "ineligible_count": len(missing_details),
        "ineligible_pairs": [],
        "missing_evidence_count": len(missing_details),
        "missing_evidence_pairs": missing_details,
        "normalizations": norm_set,
        "skipped_non_replay_comparisons": list(_NON_REPLAY_COMPARISONS.get(first.candidate, ())),
        **_unplanned_meta(first.candidate),
        "source_path": _repo_rel(first.record_path.parent),
    }


def _write_arm_runstore(
    *,
    target_dir: Path,
    units: Sequence[InputUnit],
    arm_name: str,
    models: Sequence[ModelEntry],
    force: bool,
) -> dict[str, Any]:
    if target_dir.exists():
        if not force:
            raise FileExistsError(f"output RunStore already exists: {target_dir} (pass --force)")
        shutil.rmtree(target_dir)

    first = units[0]
    extracted_pairs = [
        (u, next(a for a in _EXTRACTORS[u.candidate](u.record) if a.arm == arm_name)) for u in units
    ]
    valid_pairs = [(u, a) for u, a in extracted_pairs if not a.missing_evidence]
    missing_pairs = [(u, a) for u, a in extracted_pairs if a.missing_evidence]
    missing_details = [
        {
            "case_id": u.case_id,
            "repeat": u.repeat,
            "prompt_group": u.prompt_group,
            "reason": "missing_evidence",
            "missing_fields": list(a.missing_evidence),
        }
        for u, a in missing_pairs
    ]
    engine_commit = _require_str(first.record, "engine_commit", str(first.record_path))
    model_sha256 = _require_str(first.record, "model_sha256", str(first.record_path))
    norm_set = sorted({n for _, a in extracted_pairs for n in a.normalizations})

    if not valid_pairs:
        return _missing_arm_meta(first, arm_name, extracted_pairs[0][1], missing_details, norm_set)

    first_valid_unit, first_arm = valid_pairs[0]
    assert first_arm.seed is not None and first_arm.n_probs is not None
    binary_sha256 = _require_str(
        first_valid_unit.record, "binary_sha256", str(first_valid_unit.record_path)
    )
    model_ref = _resolve_model(
        models,
        model_sha256=model_sha256,
        model_ref=_require_str(first_valid_unit.record, "model", str(first_valid_unit.record_path)),
    )

    repeats = max(u.repeat for u, _ in valid_pairs) + 1
    run_cfg = RunSettings(
        seed=first_arm.seed,
        n_predict=first_arm.n_predict,
        n_probs=first_arm.n_probs,
        repeats=repeats,
        add_special=bool(
            first_valid_unit.record.get(
                "add_special", first_valid_unit.record.get("bos_prompts", True)
            )
        ),
        parse_special=False,
        startup_timeout_s=180,
        request_timeout_s=300,
        stop_timeout_s=10,
    )
    engine_ref = EngineRef(commit=engine_commit, backend=_BACKEND)
    config_id = _config_id(run_cfg, engine_ref, model_ref, first_arm.server)

    seen_cases: dict[str, tuple[dict[str, Any], ...]] = {}
    for u, arm_data in valid_pairs:
        if u.case_id not in seen_cases:
            seen_cases[u.case_id] = arm_data.steps_toml

    config_toml = _build_config_toml(
        run=run_cfg,
        engine_commit=engine_commit,
        model=model_ref,
        server=first_arm.server,
        case_steps_by_id=list(seen_cases.items()),
    )
    plan: list[str] = []
    for u, arm_data in valid_pairs:
        st_key = f"{config_id}:{u.case_id}:{u.repeat}"
        rp_key = f"{st_key}:replay-{arm_data.turn_index}"
        plan.extend((st_key, rp_key))

    machine = machine_facts()
    machine_fp = machine_fingerprint(machine)
    sbv_commit, sbv_dirty = git_state(_REPO_ROOT)
    build = _build_facts_from_disk(engine_commit, binary_sha256)
    model_meta = {"name": model_ref.name, "quant": model_ref.quant, "sha256": model_sha256}
    manifest: dict[str, Any] = {
        "schema": SCHEMA,
        "sbv_version": __version__,
        "sbv_git_commit": sbv_commit,
        "sbv_git_dirty": sbv_dirty,
        "sbv_source_sha256": source_digest(),
        "config_toml": config_toml,
        "config_digest": canonical_digest(tomllib.loads(config_toml)),
        "plan": plan,
        "machine": machine,
        "machine_fingerprint": machine_fp,
        "build": build,
        "model": model_meta,
        "stripped_env": child_env(os.environ)[1],
    }

    store = RunStore.open(target_dir, manifest)
    eligible_pairs = 0
    ineligible_pairs = 0
    ineligible_details: list[dict[str, Any]] = []
    for u, arm_data in valid_pairs:
        st_key = f"{config_id}:{u.case_id}:{u.repeat}"
        eng_meta = {
            "commit": engine_commit,
            "backend": _BACKEND,
            "binary_sha256": binary_sha256,
            "devices": build["devices"],
        }
        common = {
            "schema": SCHEMA,
            "config_id": config_id,
            "case_id": u.case_id,
            "repeat": u.repeat,
            "seed": arm_data.seed,
            "engine": eng_meta,
            "model": model_meta,
            "machine_fingerprint": machine_fp,
            "stripped_env": [],
        }
        st_err, rp_err = _append_pair_records(store, common, st_key, arm_data)
        if st_err is not None or rp_err is not None:
            ineligible_pairs += 1
            ineligible_details.append(
                {
                    "case_id": u.case_id,
                    "repeat": u.repeat,
                    "prompt_group": u.prompt_group,
                    "stateful_error": st_err,
                    "replay_error": rp_err,
                }
            )
        else:
            eligible_pairs += 1

    return {
        "dir": target_dir.name,
        "candidate": first.candidate,
        "variant": first.variant,
        "side": first.side,
        "arm": arm_name,
        "probe_grouped": first.probe_grouped,
        "config_id": config_id,
        "engine_commit": engine_commit,
        "model_sha256": model_sha256,
        "step_pattern": [str(s["do"]) for s in first_arm.steps_toml if s["do"] != "corrupt"],
        "turn_index": first_arm.turn_index,
        "n_predict": first_arm.n_predict,
        "pair_count": len(valid_pairs),
        "eligible_count": eligible_pairs,
        "ineligible_count": ineligible_pairs + len(missing_pairs),
        "ineligible_pairs": ineligible_details,
        "missing_evidence_count": len(missing_pairs),
        "missing_evidence_pairs": missing_details,
        "normalizations": norm_set,
        "skipped_non_replay_comparisons": list(_NON_REPLAY_COMPARISONS.get(first.candidate, ())),
        **_unplanned_meta(first.candidate),
        "source_path": _repo_rel(first.record_path.parent),
    }


def convert_input(
    input_path: Path,
    out_dir: Path,
    options: ConvertOptions | None = None,
) -> dict[str, Any]:
    """Convert a runner manifest or calibration index JSON into sbv RunStore directories."""
    opts = options or ConvertOptions()
    models = _load_models_tsv(_MODELS_TSV)
    input_kind, units, skipped = _load_input_units(
        input_path,
        variant_override=opts.variant,
        side_override=opts.side,
        probe_group=opts.probe_group,
    )
    grouped: dict[tuple[int, str, str], list[InputUnit]] = {}
    for unit in units:
        grouped.setdefault((unit.candidate, unit.variant, unit.side), []).append(unit)

    out_dir.mkdir(parents=True, exist_ok=True)
    runstores: list[dict[str, Any]] = []
    for (cand, var_name, side_name), group_units in grouped.items():
        arms = _EXTRACTORS[cand](group_units[0].record)
        for arm in arms:
            subdir = f"c{cand}-{_slug(var_name)}-{_slug(side_name)}-{_slug(arm.arm)}"
            meta = _write_arm_runstore(
                target_dir=out_dir / subdir,
                units=group_units,
                arm_name=arm.arm,
                models=models,
                force=opts.force,
            )
            runstores.append(meta)

    index = {
        "input_path": _repo_rel(input_path),
        "input_kind": input_kind,
        "runstores": runstores,
        "skipped_entries": skipped,
    }
    (out_dir / "index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    return index


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input_path", type=Path, help="Runner manifest.json or --prompts index JSON"
    )
    parser.add_argument(
        "out_dir", type=Path, help="Output directory for RunStore subdirs + index.json"
    )
    parser.add_argument("--variant", default=None, help="Override variant name for index inputs")
    parser.add_argument("--side", default=None, help="Override side name (e.g. fixed/buggy)")
    parser.add_argument(
        "--probe-group",
        action="store_true",
        help="Prefix prompt-index case_ids with p<cand>- for single-group Fisher rate testing "
        "(auto-enabled for side=buggy; forbidden for side=fixed).",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing RunStore subdirs")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    index = convert_input(
        args.input_path,
        args.out_dir,
        ConvertOptions(
            variant=args.variant,
            side=args.side,
            probe_group=args.probe_group,
            force=args.force,
        ),
    )
    print(
        json.dumps(
            {
                "input_kind": index["input_kind"],
                "runstore_count": len(index["runstores"]),
                "skipped_count": len(index["skipped_entries"]),
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
