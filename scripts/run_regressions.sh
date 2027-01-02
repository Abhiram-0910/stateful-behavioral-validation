#!/usr/bin/env bash
# Run all (or selected) T6 regression reproductions from docs/regression-results.md
# or execute the T8 Round 2 pipeline (repro -> to_pairs -> sbv verdict -> pooled heldout).
#
# Usage:
#   scripts/run_regressions.sh <out-dir> [candidate ...]
#   scripts/run_regressions.sh --round2 <out-dir> [candidate ...]
set -euo pipefail

readonly DEFAULT_CANDIDATES=(10 5 3 6 1 9)
# T8 round 2 only (attempt 2 with --prompts); plain T6 mode rejects them.
readonly ROUND2_ONLY_CANDIDATES=(13)
# LoRA model (name, quant) for the next run_row calls; empty for every other candidate.
ROW_LORA=()

usage() {
  cat >&2 <<EOF
usage:
  $0 <out-dir> [candidate ...]
  $0 --round2 <out-dir> [candidate ...]
valid candidates: ${DEFAULT_CANDIDATES[*]} (with --round2 also: ${ROUND2_ONLY_CANDIDATES[*]})
EOF
}

die_usage() {
  echo "error: $*" >&2
  usage
  exit 2
}

ROUND2_MODE=0
if [[ $# -ge 1 && "$1" == "--round2" ]]; then
  ROUND2_MODE=1
  shift
fi
readonly ROUND2_MODE

[[ $# -ge 1 ]] || die_usage "missing <out-dir>"
readonly OUT_DIR_ARG="$1"
shift

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
readonly ROOT

mkdir -p "$OUT_DIR_ARG"
OUT_DIR="$(cd "$OUT_DIR_ARG" && pwd)"
readonly OUT_DIR
readonly MANIFEST_PATH="$OUT_DIR/manifest.json"
if [[ "$ROUND2_MODE" -eq 1 ]]; then
  RUNS_PER_ROW=1
else
  RUNS_PER_ROW=3
fi
readonly RUNS_PER_ROW

if [[ $# -eq 0 ]]; then
  REQUESTED_CANDIDATES=("${DEFAULT_CANDIDATES[@]}")
  if [[ "$ROUND2_MODE" -eq 1 ]]; then
    REQUESTED_CANDIDATES+=("${ROUND2_ONLY_CANDIDATES[@]}")
  fi
else
  REQUESTED_CANDIDATES=()
  for cand in "$@"; do
    case "$cand" in
      10|5|3|6|1|9) REQUESTED_CANDIDATES+=("$cand") ;;
      13)
        [[ "$ROUND2_MODE" -eq 1 ]] ||
          die_usage "candidate 13 runs only with --round2 (T8 round 2, attempt 2 with --prompts); T6 mode has ${DEFAULT_CANDIDATES[*]}"
        REQUESTED_CANDIDATES+=("$cand")
        ;;
      *) die_usage "unknown candidate ID '$cand'" ;;
    esac
  done
fi

utc_now() {
  date -u +"%Y-%m-%dT%H:%M:%SZ"
}

git_dirty_json() {
  local checkout="$1"
  # sbv is importable only in the project environment, so run through uv as the verdict step
  # does; uv's own messages go to stderr and stdout stays the one JSON value callers capture.
  (cd "$ROOT" && PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" uv run python - "$checkout") <<'PY'
import json
import sys
from pathlib import Path

from sbv.provenance import git_state

_, dirty = git_state(Path(sys.argv[1]))
print(json.dumps(dirty))
PY
}

init_manifest() {
  local started_at="$1"
  local git_head="$2"
  local mode="$3"
  local dirty_start_json="${4:-}"
  local req_json
  req_json="$(printf '%s\n' "${REQUESTED_CANDIDATES[@]}" | python3 -c 'import json, sys; print(json.dumps([line.strip() for line in sys.stdin if line.strip()]))')"
  python3 - "$MANIFEST_PATH" "$started_at" "$git_head" "$req_json" "$mode" "$dirty_start_json" <<'PY'
import json
import os
import sys
from pathlib import Path

manifest_path = Path(sys.argv[1])
started_at = sys.argv[2]
git_head = sys.argv[3]
requested = json.loads(sys.argv[4])
mode = sys.argv[5]
dirty_start_raw = sys.argv[6]

doc = {
    "started_at": started_at,
    "ended_at": None,
    "git_head": git_head,
    "requested_candidates": requested,
    "entries": [],
}
if mode == "round2":
    doc["mode"] = "round2"
    dirty_start = json.loads(dirty_start_raw) if dirty_start_raw else "unverified"
    doc["sbv_git_dirty_start"] = dirty_start
    doc["sbv_git_dirty_end"] = None
    doc["sbv_git_dirty"] = dirty_start
tmp = manifest_path.with_suffix(".json.tmp")
tmp.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
os.replace(tmp, manifest_path)
PY
}

append_manifest_entry() {
  local payload_json="$1"
  python3 - "$MANIFEST_PATH" "$payload_json" <<'PY'
import json
import os
import sys
from pathlib import Path

manifest_path = Path(sys.argv[1])
entry = json.loads(sys.argv[2])
doc = json.loads(manifest_path.read_text(encoding="utf-8"))
doc["entries"].append(entry)
tmp = manifest_path.with_suffix(".json.tmp")
tmp.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
os.replace(tmp, manifest_path)
PY
}

finalize_manifest() {
  local ended_at="$1"
  local dirty_end_json="${2:-}"
  python3 - "$MANIFEST_PATH" "$ended_at" "$dirty_end_json" <<'PY'
import json
import os
import sys
from pathlib import Path

manifest_path = Path(sys.argv[1])
ended_at = sys.argv[2]
dirty_end_raw = sys.argv[3]
doc = json.loads(manifest_path.read_text(encoding="utf-8"))
doc["ended_at"] = ended_at
if doc.get("mode") == "round2":
    dirty_start = doc.get("sbv_git_dirty_start", "unverified")
    dirty_end = json.loads(dirty_end_raw) if dirty_end_raw else "unverified"
    doc["sbv_git_dirty_end"] = dirty_end
    if dirty_start is True or dirty_end is True:
        doc["sbv_git_dirty"] = True
    elif dirty_start is False:
        doc["sbv_git_dirty"] = dirty_end
    else:
        doc["sbv_git_dirty"] = dirty_start
tmp = manifest_path.with_suffix(".json.tmp")
tmp.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
os.replace(tmp, manifest_path)
PY
}

lookup_model_file() {
  local model_name="$1"
  local model_quant="$2"
  awk -F '\t' -v n="$model_name" -v q="$model_quant" \
    '!/^#/ && NF >= 6 && $1 == n && $2 == q { print $5; exit }' \
    "$ROOT/scripts/models.tsv"
}

record_skipped_entry() {
  local candidate="$1"
  local variant="$2"
  local side="$3"
  local commit="$4"
  local model_name="$5"
  local model_quant="$6"
  local status="$7"
  local exit_code="$8"
  local err_msg="$9"
  local out_base="${10}"
  local now
  now="$(utc_now)"
  local entry_json
  entry_json="$(python3 - "$candidate" "$variant" "$side" "$commit" "$model_name" "$model_quant" \
    "$status" "$exit_code" "$err_msg" "$now" "$now" "$out_base" "$RUNS_PER_ROW" <<'PY'
import json
import sys

print(json.dumps({
    "candidate": sys.argv[1],
    "variant": sys.argv[2],
    "side": sys.argv[3],
    "engine_commit": sys.argv[4],
    "model_name": sys.argv[5],
    "model_quant": sys.argv[6],
    "model_file": None,
    "build_command": None,
    "build_exit_code": None,
    "download_command": None,
    "download_exit_code": None,
    "command": None,
    "command_str": None,
    "status": sys.argv[7],
    "exit_code": int(sys.argv[8]),
    "error": sys.argv[9],
    "started_at": sys.argv[10],
    "ended_at": sys.argv[11],
    "out_base": sys.argv[12],
    "output_files": [],
    "runs": int(sys.argv[13]),
}))
PY
)"
  append_manifest_entry "$entry_json"
}

run_row() {
  local candidate="$1"
  local variant="$2"
  local side="$3"
  local commit="$4"
  local model_name="$5"
  local model_quant="$6"
  local out_rel="$7"
  shift 7
  local -a extra_args=("$@")

  local started_at ended_at sha12 server_bin out_base out_dir_sub stem
  started_at="$(utc_now)"
  sha12="${commit:0:12}"
  server_bin="engines/${sha12}/cpu/bin/llama-server"
  out_base="${OUT_DIR}/${out_rel}"
  out_dir_sub="$(dirname "$out_base")"
  stem="$(basename "$out_base" .json)"
  mkdir -p "$out_dir_sub"

  local build_cmd=""
  local build_exit=0
  local download_cmd=""
  local download_exit=0
  local model_file=""
  local status="ok"
  local exit_code=0
  local err_msg=""
  local -a cmd_argv=()

  model_file="$(lookup_model_file "$model_name" "$model_quant" || true)"
  if [[ -z "$model_file" ]]; then
    status="skipped_missing_model_row"
    exit_code=1
    err_msg="model '${model_name}' '${model_quant}' is missing from scripts/models.tsv"
    echo "error: candidate #${candidate} (${variant}, ${side}): ${err_msg}; skipping this row and continuing" >&2
    record_skipped_entry "$candidate" "$variant" "$side" "$commit" "$model_name" "$model_quant" \
      "$status" "$exit_code" "$err_msg" "$out_base"
    return 0
  fi

  local lora_name="" lora_quant="" lora_file="" lora_rel=""
  local lora_download_cmd="" lora_download_exit=0
  if [[ ${#ROW_LORA[@]} -gt 0 ]]; then
    lora_name="${ROW_LORA[0]}"
    lora_quant="${ROW_LORA[1]}"
    lora_file="$(lookup_model_file "$lora_name" "$lora_quant" || true)"
    if [[ -z "$lora_file" ]]; then
      status="skipped_missing_model_row"
      exit_code=1
      err_msg="LoRA model '${lora_name}' '${lora_quant}' is missing from scripts/models.tsv"
      echo "error: candidate #${candidate} (${variant}, ${side}): ${err_msg}; skipping this row and continuing" >&2
      record_skipped_entry "$candidate" "$variant" "$side" "$commit" "$model_name" "$model_quant" \
        "$status" "$exit_code" "$err_msg" "$out_base"
      return 0
    fi
    lora_rel="models/${lora_file}"
  fi

  local model_rel="models/${model_file}"
  if [[ ! -f "$ROOT/$model_rel" ]]; then
    download_cmd="${ROOT}/scripts/download_models.sh ${model_name} ${model_quant}"
    "$ROOT/scripts/download_models.sh" "$model_name" "$model_quant" || download_exit=$?
    if [[ "$download_exit" -ne 0 ]]; then
      status="failed"
      exit_code="$download_exit"
      err_msg="download_models.sh failed for ${model_name} ${model_quant} (exit ${download_exit})"
    fi
  fi

  if [[ "$status" == "ok" && -n "$lora_rel" && ! -f "$ROOT/$lora_rel" ]]; then
    lora_download_cmd="${ROOT}/scripts/download_models.sh ${lora_name} ${lora_quant}"
    "$ROOT/scripts/download_models.sh" "$lora_name" "$lora_quant" || lora_download_exit=$?
    if [[ "$lora_download_exit" -ne 0 ]]; then
      status="failed"
      exit_code="$lora_download_exit"
      err_msg="download_models.sh failed for ${lora_name} ${lora_quant} (exit ${lora_download_exit})"
    fi
  fi

  if [[ "$status" == "ok" && ! -x "$ROOT/$server_bin" ]]; then
    build_cmd="${ROOT}/scripts/build_at_commit.sh ${commit} cpu"
    "$ROOT/scripts/build_at_commit.sh" "$commit" cpu || build_exit=$?
    if [[ "$build_exit" -ne 0 ]]; then
      status="failed"
      exit_code="$build_exit"
      err_msg="build_at_commit.sh failed for ${commit} cpu (exit ${build_exit})"
    fi
  fi

  cmd_argv=(
    uv run python -m "regressions.${candidate}.repro"
    --server-bin "$server_bin"
    --model "$model_rel"
    --out "$out_base"
    --runs "$RUNS_PER_ROW"
    "${extra_args[@]}"
  )
  if [[ -n "$lora_rel" ]]; then
    cmd_argv+=(--lora "$lora_rel")
  fi

  if [[ "$status" == "ok" ]]; then
    echo "==> Running candidate #${candidate} [${variant}] (${side}: ${sha12}) ..."
    (cd "$ROOT" && "${cmd_argv[@]}") || exit_code=$?
    if [[ "$exit_code" -ne 0 ]]; then
      status="failed"
      err_msg="repro command exited with status ${exit_code}"
      echo "error: candidate #${candidate} (${variant}, ${side}) failed with exit ${exit_code}" >&2
    fi
  fi

  ended_at="$(utc_now)"
  local argv_json
  argv_json="$(printf '%s\n' "${cmd_argv[@]}" | python3 -c 'import json, sys; print(json.dumps([line.rstrip("\n") for line in sys.stdin]))')"

  local entry_json
  entry_json="$(python3 - "$candidate" "$variant" "$side" "$commit" "$model_name" "$model_quant" \
    "$model_file" "$build_cmd" "$build_exit" "$download_cmd" "$download_exit" "$argv_json" \
    "$status" "$exit_code" "$err_msg" "$started_at" "$ended_at" "$out_base" "$out_dir_sub" \
    "$stem" "$RUNS_PER_ROW" "$ROUND2_MODE" "$lora_name" "$lora_quant" "$lora_file" \
    "$lora_download_cmd" "$lora_download_exit" <<'PY'
import json
import shlex
import sys
from pathlib import Path

(
    candidate, variant, side, commit, model_name, model_quant, model_file,
    build_cmd, build_exit_s, dl_cmd, dl_exit_s, argv_json, status,
    exit_code_s, err_msg, started_at, ended_at, out_base, out_dir_sub,
    stem, runs_s, round2_s, lora_name, lora_quant, lora_file, lora_dl_cmd, lora_dl_exit_s,
) = sys.argv[1:]

is_round2 = round2_s == "1"
argv = json.loads(argv_json)
out_dir = Path(out_dir_sub)
output_files = sorted(
    str(p)
    for p in out_dir.iterdir()
    if p.is_file()
    and (
        (is_round2 and (p.name.startswith(f"{stem}-") or p.name == f"{stem}.json"))
        or (not is_round2 and (p.name.startswith(f"{stem}-run") or p.name == f"{stem}.json"))
    )
)
entry = {
    "candidate": candidate,
    "variant": variant,
    "side": side,
    "engine_commit": commit,
    "model_name": model_name,
    "model_quant": model_quant,
    "model_file": model_file,
    "build_command": build_cmd or None,
    "build_exit_code": int(build_exit_s) if build_cmd else None,
    "download_command": dl_cmd or None,
    "download_exit_code": int(dl_exit_s) if dl_cmd else None,
    "command": argv,
    "command_str": " ".join(shlex.quote(x) for x in argv),
    "status": status,
    "exit_code": int(exit_code_s),
    "error": err_msg or None,
    "started_at": started_at,
    "ended_at": ended_at,
    "out_base": out_base,
    "output_files": output_files,
    "runs": int(runs_s),
}
if lora_name:
    entry["lora_name"] = lora_name
    entry["lora_quant"] = lora_quant
    entry["lora_file"] = lora_file
    entry["lora_download_command"] = lora_dl_cmd or None
    entry["lora_download_exit_code"] = int(lora_dl_exit_s) if lora_dl_cmd else None
print(json.dumps(entry))
PY
)"
  append_manifest_entry "$entry_json"
}

run_round2_variant() {
  local candidate="$1"
  local variant="$2"
  local buggy="$3"
  local fixed="$4"
  local model_name="$5"
  local model_quant="$6"
  local prompts_file="$7"
  shift 7
  local -a extra_args=("$@")

  local out_dir_rel="repro-${candidate}-${variant}"
  run_row "$candidate" "$variant" "fixed" "$fixed" "$model_name" "$model_quant" \
    "${out_dir_rel}/fixed.json" \
    --prompts "$prompts_file" --prompt-group all "${extra_args[@]}"
  run_row "$candidate" "$variant" "buggy" "$buggy" "$model_name" "$model_quant" \
    "${out_dir_rel}/buggy.json" \
    --prompts "$prompts_file" --prompt-group held_out "${extra_args[@]}"
}

run_candidate() {
  local cand="$1"
  if [[ "$ROUND2_MODE" -eq 1 ]]; then
    case "$cand" in
      10)
        local buggy="69f201a2051ea9b9e9b50c3cc56afd9e2ae64414"
        local fixed="23b0202a189c44a54625aadcb37a946dd1d6278d"
        run_round2_variant 10 "default" "$buggy" "$fixed" "tinyllama-1.1b-chat" "Q4_K_M" "regressions/10/calib_prompts.jsonl"
        run_round2_variant 10 "bos-prompts" "$buggy" "$fixed" "tinyllama-1.1b-chat" "Q4_K_M" "regressions/10/calib_prompts.jsonl" --bos-prompts
        ;;
      5)
        local buggy="e5983d67043bf989e1d28e037951da559119f479"
        local fixed="210791069bf5460bef3c09b982ee6f0aa9967404"
        run_round2_variant 5 "default" "$buggy" "$fixed" "tinyllama-1.1b-chat" "Q4_K_M" "regressions/5/calib_prompts.jsonl"
        ;;
      3)
        local buggy="a1de614ba37d0ee4028c82d71cbcfb47bf1c6938"
        local fixed="08618ff8e735141d8e4e5be28e6d6af170e4757b"
        run_round2_variant 3 "default" "$buggy" "$fixed" "tinyllama-1.1b-chat" "Q4_K_M" "regressions/3/calib_prompts.jsonl"
        ;;
      6)
        local buggy="01612b74090df592663cfa01f661c9628f403b59"
        local fixed="d6fb3f6b49b27ef1c0f4cf5128e041f7e7dc03af"
        run_round2_variant 6 "default" "$buggy" "$fixed" "tinyllama-1.1b-chat" "Q4_K_M" "regressions/6/calib_prompts.jsonl"
        ;;
      1)
        local buggy="7951f601e89494f2ed12dbd4eb52e254b8401197"
        local fixed="f174553e1621c6a22a64e7bfcbb58d3a5c49e6fb"
        record_skipped_entry 1 "tinyllama" "fixed" "$fixed" "tinyllama-1.1b-chat" "Q4_K_M" \
          "skipped_unreproduced_in_t6" 0 "n_swa=0; never reproduced in T6" "${OUT_DIR}/repro-1-tinyllama/fixed.json"
        record_skipped_entry 1 "tinyllama" "buggy" "$buggy" "tinyllama-1.1b-chat" "Q4_K_M" \
          "skipped_unreproduced_in_t6" 0 "n_swa=0; never reproduced in T6" "${OUT_DIR}/repro-1-tinyllama/buggy.json"
        run_round2_variant 1 "gemma3" "$buggy" "$fixed" "gemma-3-1b-it" "Q4_K_M" "regressions/1/calib_prompts.jsonl"
        ;;
      9)
        local buggy="3574df84b776611928d9b227bf614be71fbb9849"
        local fixed="52975342ff6b85127ff31930d39e36725fd08809"
        run_round2_variant 9 "attempt1-scale1" "$buggy" "$fixed" "tinyllama-1.1b-chat" "Q4_K_M" "regressions/9/calib_prompts.jsonl"
        run_round2_variant 9 "attempt2-scale64" "$buggy" "$fixed" "tinyllama-1.1b-chat" "Q4_K_M" "regressions/9/calib_prompts.jsonl" --lora-scale 64.0 --ignore-eos
        ;;
      13)
        # Commits from docs/regressions-new.md (#13 attempt 2): bad 5a4afd80779b, fix 58a4a6b49ccc.
        local buggy="5a4afd80779ba51166b59986e61a0bfbb9e1a4c6"
        local fixed="58a4a6b49ccc5a8915da562e8f384760c817d8d9"
        ROW_LORA=("stories15m-moe-lora-shakespeare" "F16")
        run_round2_variant 13 "attempt2" "$buggy" "$fixed" "stories15m-moe" "F16" "regressions/13/calib_prompts.jsonl" --attempt 2
        ROW_LORA=()
        ;;
      *)
        die_usage "unknown candidate ID '$cand'"
        ;;
    esac
    return 0
  fi

  case "$cand" in
    10)
      local buggy="69f201a2051ea9b9e9b50c3cc56afd9e2ae64414"
      local fixed="23b0202a189c44a54625aadcb37a946dd1d6278d"
      run_row 10 "default" "buggy" "$buggy" "tinyllama-1.1b-chat" "Q4_K_M" "repro-10/buggy.json"
      run_row 10 "default" "fixed" "$fixed" "tinyllama-1.1b-chat" "Q4_K_M" "repro-10/fixed.json"
      run_row 10 "bos-prompts" "buggy" "$buggy" "tinyllama-1.1b-chat" "Q4_K_M" "repro-10/buggy-bos.json" --bos-prompts
      run_row 10 "bos-prompts" "fixed" "$fixed" "tinyllama-1.1b-chat" "Q4_K_M" "repro-10/fixed-bos.json" --bos-prompts
      ;;
    5)
      local buggy="e5983d67043bf989e1d28e037951da559119f479"
      local fixed="210791069bf5460bef3c09b982ee6f0aa9967404"
      run_row 5 "default" "buggy" "$buggy" "tinyllama-1.1b-chat" "Q4_K_M" "repro-5/buggy.json"
      run_row 5 "default" "fixed" "$fixed" "tinyllama-1.1b-chat" "Q4_K_M" "repro-5/fixed.json"
      ;;
    3)
      local buggy="a1de614ba37d0ee4028c82d71cbcfb47bf1c6938"
      local fixed="08618ff8e735141d8e4e5be28e6d6af170e4757b"
      run_row 3 "default" "buggy" "$buggy" "tinyllama-1.1b-chat" "Q4_K_M" "repro-3/buggy.json"
      run_row 3 "default" "fixed" "$fixed" "tinyllama-1.1b-chat" "Q4_K_M" "repro-3/fixed.json"
      ;;
    6)
      local buggy="01612b74090df592663cfa01f661c9628f403b59"
      local fixed="d6fb3f6b49b27ef1c0f4cf5128e041f7e7dc03af"
      run_row 6 "default" "buggy" "$buggy" "tinyllama-1.1b-chat" "Q4_K_M" "repro-6/buggy.json"
      run_row 6 "default" "fixed" "$fixed" "tinyllama-1.1b-chat" "Q4_K_M" "repro-6/fixed.json"
      ;;
    1)
      local buggy="7951f601e89494f2ed12dbd4eb52e254b8401197"
      local fixed="f174553e1621c6a22a64e7bfcbb58d3a5c49e6fb"
      run_row 1 "tinyllama" "buggy" "$buggy" "tinyllama-1.1b-chat" "Q4_K_M" "repro-1-tinyllama/buggy.json"
      run_row 1 "tinyllama" "fixed" "$fixed" "tinyllama-1.1b-chat" "Q4_K_M" "repro-1-tinyllama/fixed.json"
      run_row 1 "gemma3" "buggy" "$buggy" "gemma-3-1b-it" "Q4_K_M" "repro-1-gemma3/buggy.json"
      run_row 1 "gemma3" "fixed" "$fixed" "gemma-3-1b-it" "Q4_K_M" "repro-1-gemma3/fixed.json"
      ;;
    9)
      local buggy="3574df84b776611928d9b227bf614be71fbb9849"
      local fixed="52975342ff6b85127ff31930d39e36725fd08809"
      run_row 9 "attempt1-scale1" "buggy" "$buggy" "tinyllama-1.1b-chat" "Q4_K_M" "repro-9-attempt1/buggy.json"
      run_row 9 "attempt1-scale1" "fixed" "$fixed" "tinyllama-1.1b-chat" "Q4_K_M" "repro-9-attempt1/fixed.json"
      run_row 9 "attempt2-scale64" "buggy" "$buggy" "tinyllama-1.1b-chat" "Q4_K_M" "repro-9-attempt2/buggy.json" --lora-scale 64.0 --ignore-eos
      run_row 9 "attempt2-scale64" "fixed" "$fixed" "tinyllama-1.1b-chat" "Q4_K_M" "repro-9-attempt2/fixed.json" --lora-scale 64.0 --ignore-eos
      ;;
    *)
      die_usage "unknown candidate ID '$cand'"
      ;;
  esac
}

run_round2_postprocess() {
  local pairs_calib_root="$OUT_DIR/pairs/calib"
  local pairs_buggy_root="$OUT_DIR/pairs/buggy"
  local verdicts_dir="$OUT_DIR/verdicts"
  local summary_path="$OUT_DIR/round2-summary.txt"
  mkdir -p "$pairs_calib_root" "$pairs_buggy_root" "$verdicts_dir"

  (cd "$ROOT" && uv run python - "$MANIFEST_PATH" "$OUT_DIR" "$summary_path" <<'PY'
import json
import re
import subprocess
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

from sbv.cli import _calibration_pairs, _read_verdict_run
from sbv.heldout import evaluate_heldout

BUG_ARMS: dict[tuple[str, str], set[str]] = {
    ("10", "default"): {"stateful_vs_state_free"},
    ("10", "bos-prompts"): {"stateful_vs_state_free"},
    ("5", "default"): {"a_vs_c"},
    ("3", "default"): {"a_vs_c"},
    ("6", "default"): {"a_vs_c", "b_vs_c"},
    ("1", "gemma3"): {"a_vs_c"},
    ("9", "attempt1-scale1"): {"a_vs_c"},
    ("9", "attempt2-scale64"): {"a_vs_c"},
    ("13", "attempt2"): {"step2_vs_state_free_scale0"},
}

EXPECTED_VARIANT_ARMS: dict[tuple[str, str], tuple[str, ...]] = {
    ("10", "default"): ("stateful_vs_state_free",),
    ("10", "bos-prompts"): ("stateful_vs_state_free",),
    ("5", "default"): ("a_vs_c", "b_vs_c"),
    ("3", "default"): ("a_vs_c", "b_vs_c"),
    ("6", "default"): ("a_vs_c", "b_vs_c", "control_no_shift_2stream_vs_1stream"),
    ("1", "gemma3"): ("a_vs_c", "b_vs_c"),
    ("9", "attempt1-scale1"): ("a_vs_c", "b_vs_c"),
    ("9", "attempt2-scale64"): ("a_vs_c", "b_vs_c"),
    ("13", "attempt2"): ("step2_vs_state_free_scale0", "control_scale0_vs_state_free_scale0"),
}


def read_heldout_rate_p(cal_path: Path) -> Fraction | None:
    """Compute the exact held-out Fisher rate-test p_value using sbv's own evaluator."""
    run = _read_verdict_run(cal_path)
    _, tests = evaluate_heldout(list(_calibration_pairs(run)))
    unique = set(tests.values())
    if not unique:
        return None
    if len(unique) > 1:
        raise ValueError(
            f"{cal_path}: expected 1 distinct held-out rate-test p_value, "
            f"got {len(unique)}: {sorted(unique)}"
        )
    return next(iter(unique))


def collect_heldout_rate_ps(
    all_calib_paths: list[Path],
) -> tuple[dict[str, Fraction | None], dict[str, str], bool]:
    """Evaluate each calibration RunStore independently; isolate per-store failures."""
    p_by_path: dict[str, Fraction | None] = {}
    errors: dict[str, str] = {}
    failed = False
    for cal_path in all_calib_paths:
        resolved = str(cal_path.resolve())
        try:
            p_by_path[resolved] = read_heldout_rate_p(cal_path)
        except Exception as exc:
            p_by_path[resolved] = None
            errors[resolved] = str(exc) or type(exc).__name__
            failed = True
    return p_by_path, errors, failed


def run_heldout_stage(
    all_calib_paths: list[Path],
    verdicts_dir: Path,
    *,
    runner=subprocess.run,
) -> tuple[int | None, dict[str, str], dict[str, Fraction | None], dict[str, str], str, bool]:
    """Run pooled --heldout and independently compute each arm's fixed-side rate-test p."""
    heldout_log_path = verdicts_dir / "heldout.log"
    heldout_exit: int | None = None
    heldout_by_path: dict[str, str] = {}
    heldout_p_by_path: dict[str, Fraction | None] = {}
    heldout_errors_by_path: dict[str, str] = {}
    pooled_line = "(no fixed calibration RunStores produced)"
    stage_failed = False

    if all_calib_paths:
        cmd = ["uv", "run", "sbv", "verdict"]
        for cal_path in all_calib_paths:
            cmd.extend(["--heldout", str(cal_path)])
        print(f"==> sbv verdict --heldout ({len(all_calib_paths)} calibration RunStores) ...")
        proc = runner(cmd, capture_output=True, text=True)
        heldout_exit = proc.returncode
        combined = proc.stdout + (("\n" + proc.stderr) if proc.stderr else "")
        heldout_log_path.write_text(f"{combined}\n[exit_code={proc.returncode}]\n", encoding="utf-8")
        if proc.returncode != 0:
            stage_failed = True
        for line in proc.stdout.splitlines():
            m = re.match(r"^run\s+(\S+)\s+(.+)$", line)
            if m:
                heldout_by_path[str(Path(m.group(1)).resolve())] = m.group(2)
            if line.startswith("pooled "):
                pooled_line = line
        heldout_p_by_path, heldout_errors_by_path, p_failed = collect_heldout_rate_ps(
            all_calib_paths
        )
        if p_failed:
            stage_failed = True
    else:
        heldout_log_path.write_text("(no fixed calibration RunStores produced)\n", encoding="utf-8")

    return (
        heldout_exit,
        heldout_by_path,
        heldout_p_by_path,
        heldout_errors_by_path,
        pooled_line,
        stage_failed,
    )


def format_bonf_fields(p_value: float | Fraction | None, k: int) -> str:
    """Format rate-test p, full variant k, 0.01/k threshold, and SIGNIFICANT flag."""
    thresh_str = f"{0.01 / k:.6g}" if k > 0 else "none"
    if p_value is None:
        return f"p=N/A k={k} thresh={thresh_str} SIGNIFICANT=N/A"
    p_str = f"{float(p_value):.6g}"
    if k <= 0:
        return f"p={p_str} k={k} thresh={thresh_str} SIGNIFICANT=N/A"
    if isinstance(p_value, Fraction):
        is_sig = p_value <= Fraction(1, 100 * k)
    else:
        is_sig = p_value <= (0.01 / k)
    return f"p={p_str} k={k} thresh={thresh_str} SIGNIFICANT={'yes' if is_sig else 'no'}"


def _format_buggy_part(
    *,
    vr: dict | None,
    buggy_missing: int,
    buggy_exists: bool,
    k: int,
) -> str:
    if vr is None:
        if buggy_exists:
            return (
                f"buggy verdict: not run (missing fixed side) "
                f"missing_evidence={buggy_missing} {format_bonf_fields(None, k)}"
            )
        if buggy_missing > 0:
            return (
                f"buggy: ERROR (all pairs excluded) "
                f"missing_evidence={buggy_missing} {format_bonf_fields(None, k)}"
            )
        return (
            f"buggy verdict: ERROR (missing side) "
            f"missing_evidence={buggy_missing} {format_bonf_fields(None, k)}"
        )

    total_missing = buggy_missing + int(vr.get("verdict_missing_evidence", 0))
    if vr["exit_code"] != 0 or vr.get("parse_error"):
        err_label = vr.get("parse_error") or f"exit={vr['exit_code']}"
        return (
            f"buggy[exit={vr['exit_code']}] ERROR ({err_label}) "
            f"missing_evidence={total_missing} {format_bonf_fields(None, k)}"
        )

    p_vals = vr["p_values"]
    p_for_test = p_vals[0] if len(p_vals) == 1 else (min(p_vals) if p_vals else None)
    out_str = " ".join(f"{ok}={ov}" for ok, ov in sorted(vr["outcomes"].items())) or "none"
    return (
        f"buggy[exit={vr['exit_code']}] "
        f"div={vr['divergent']}/{vr['eligible']} {out_str} "
        f"missing_evidence={total_missing} {format_bonf_fields(p_for_test, k)}"
    )


def _format_fixed_part(
    *,
    cal_path: Path | None,
    calib_missing: int,
    heldout_by_path: dict[str, str],
    heldout_p_by_path: dict[str, Fraction | None],
    heldout_errors_by_path: dict[str, str],
    k: int,
) -> str:
    if cal_path is None:
        reason = "all pairs excluded" if calib_missing > 0 else "not run"
        return (
            f"fixed heldout: {reason} "
            f"missing_evidence={calib_missing} {format_bonf_fields(None, k)}"
        )
    resolved_cal = str(cal_path.resolve())
    if resolved_cal in heldout_errors_by_path:
        err = heldout_errors_by_path[resolved_cal]
        held_line = f"ERROR ({err})"
    else:
        held_line = heldout_by_path.get(resolved_cal, "ERROR")
    fixed_p = heldout_p_by_path.get(resolved_cal)
    return (
        f"fixed heldout: {held_line} "
        f"missing_evidence={calib_missing} {format_bonf_fields(fixed_p, k)}"
    )


def format_round2_summary(
    *,
    out_dir: Path,
    entries: list[dict],
    variant_order: list[tuple[str, str]],
    calib_stores: dict[tuple[str, str, str], Path],
    buggy_stores: dict[tuple[str, str, str], Path],
    calib_missing_counts: dict[tuple[str, str, str], int],
    buggy_missing_counts: dict[tuple[str, str, str], int],
    to_pairs_errors: dict[tuple[str, str, str], str],
    verdict_results: dict[tuple[str, str, str], dict],
    heldout_by_path: dict[str, str],
    heldout_p_by_path: dict[str, Fraction | None],
    heldout_errors_by_path: dict[str, str] | None = None,
    heldout_exit: int | None,
    pooled_line: str,
    heldout_log_path: Path,
) -> str:
    lines: list[str] = []
    lines.append(f"=== T8 Round 2 summary -> {out_dir} ===")
    repro_counts = Counter(str(e["status"]) for e in entries)
    lines.append(f"Repro entries: {len(entries)} | totals: {dict(repro_counts)}")
    for e in entries:
        if e["status"] == "skipped_unreproduced_in_t6":
            lines.append(
                f"  #{e['candidate']:>2} [{e['variant']}] {e['side']:<5} -> {e['status']} ({e['error']})"
            )
        elif e["status"] != "ok":
            lines.append(
                f"  #{e['candidate']:>2} [{e['variant']}] {e['side']:<5} -> {e['status']} "
                f"(exit={e['exit_code']}: {e.get('error')})"
            )

    lines.append("")
    lines.append("Per-candidate / variant / arm:")
    for cand, variant in variant_order:
        bug_arms = BUG_ARMS.get((cand, variant), set())
        observed_arms = (
            {a for c, v, a in calib_stores if (c, v) == (cand, variant)}
            | {a for c, v, a in buggy_stores if (c, v) == (cand, variant)}
            | {a for c, v, a in calib_missing_counts if (c, v) == (cand, variant)}
            | {a for c, v, a in buggy_missing_counts if (c, v) == (cand, variant)}
        )
        expected_arms = set(EXPECTED_VARIANT_ARMS.get((cand, variant), ()))
        arms = sorted(expected_arms | observed_arms)
        if not arms:
            errs = [
                f"{s}: {to_pairs_errors[(cand, variant, s)]}"
                for s in ("fixed", "buggy")
                if (cand, variant, s) in to_pairs_errors
            ]
            note = "; ".join(errs) if errs else "no completed RunStores"
            lines.append(f"  #{cand:>2} [{variant}] -> {note}")
            continue

        # k counts EVERY arm of this variant (controls included), even if a verdict call fails.
        k = len(arms)
        for arm in arms:
            role = "BUG" if arm in bug_arms else "CTRL"
            key = (cand, variant, arm)
            buggy_part = _format_buggy_part(
                vr=verdict_results.get(key),
                buggy_missing=buggy_missing_counts.get(key, 0),
                buggy_exists=key in buggy_stores,
                k=k,
            )
            held_part = _format_fixed_part(
                cal_path=calib_stores.get(key),
                calib_missing=calib_missing_counts.get(key, 0),
                heldout_by_path=heldout_by_path,
                heldout_p_by_path=heldout_p_by_path,
                heldout_errors_by_path=heldout_errors_by_path or {},
                k=k,
            )
            lines.append(f"  #{cand:>2} [{variant}] {arm} ({role}) | {buggy_part} | {held_part}")

    lines.append("")
    lines.append(f"Pooled D24 (exit={heldout_exit}): {pooled_line}")
    if heldout_log_path.is_file():
        lines.append(f"Held-out log: {heldout_log_path}")
    return "\n".join(lines) + "\n"


def _main() -> None:
    manifest_path = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    summary_path = Path(sys.argv[3])

    pairs_calib_root = out_dir / "pairs" / "calib"
    pairs_buggy_root = out_dir / "pairs" / "buggy"
    verdicts_dir = out_dir / "verdicts"

    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = doc["entries"]
    any_failed = any(e["status"] == "failed" for e in entries)

    variant_order: list[tuple[str, str]] = []
    variant_sides: dict[tuple[str, str], dict[str, dict]] = {}
    for e in entries:
        if e["status"] == "skipped_unreproduced_in_t6":
            continue
        key = (str(e["candidate"]), str(e["variant"]))
        if key not in variant_sides:
            variant_order.append(key)
            variant_sides[key] = {}
        variant_sides[key][str(e["side"])] = e

    # 1. Convert completed repro outputs with regressions.to_pairs.
    calib_stores: dict[tuple[str, str, str], Path] = {}
    buggy_stores: dict[tuple[str, str, str], Path] = {}
    calib_missing_counts: dict[tuple[str, str, str], int] = {}
    buggy_missing_counts: dict[tuple[str, str, str], int] = {}
    all_calib_paths: list[Path] = []
    to_pairs_errors: dict[tuple[str, str, str], str] = {}

    for cand, variant in variant_order:
        slug = f"{cand}-{variant}"
        sides = variant_sides[(cand, variant)]
        for side, root_dir, extra_flags, target_map, miss_map in (
            ("fixed", pairs_calib_root, [], calib_stores, calib_missing_counts),
            ("buggy", pairs_buggy_root, ["--probe-group"], buggy_stores, buggy_missing_counts),
        ):
            entry = sides.get(side)
            if not entry or entry.get("status") != "ok":
                continue
            index_json = Path(entry["out_base"])
            if not index_json.is_file():
                to_pairs_errors[(cand, variant, side)] = f"missing {index_json}"
                any_failed = True
                continue
            out_sub = root_dir / slug
            cmd = [
                "uv",
                "run",
                "python",
                "-m",
                "regressions.to_pairs",
                "--variant",
                variant,
                "--side",
                side,
                *extra_flags,
                "--force",
                str(index_json),
                str(out_sub),
            ]
            print(f"==> to_pairs #{cand} [{variant}] ({side}) ...")
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                any_failed = True
                err = (proc.stderr or proc.stdout).strip()
                to_pairs_errors[(cand, variant, side)] = f"exit={proc.returncode}: {err}"
                print(
                    f"error: to_pairs failed for #{cand} [{variant}] ({side}): {err}",
                    file=sys.stderr,
                )
                continue
            idx_doc = json.loads((out_sub / "index.json").read_text(encoding="utf-8"))
            for rs in idx_doc.get("runstores", []):
                arm = str(rs["arm"])
                miss_map[(cand, variant, arm)] = int(rs.get("missing_evidence_count", 0))
                if rs.get("dir") is None:
                    continue
                rs_path = out_sub / str(rs["dir"])
                target_map[(cand, variant, arm)] = rs_path
                if side == "fixed":
                    all_calib_paths.append(rs_path)

    # 2. Run sbv verdict for every (variant, arm) where both buggy and fixed RunStores exist.
    verdict_results: dict[tuple[str, str, str], dict] = {}
    for key in sorted(
        buggy_stores.keys(), key=lambda k: (variant_order.index((k[0], k[1])), k[2])
    ):
        if key not in calib_stores:
            continue
        cand, variant, arm = key
        slug = f"{cand}-{variant}"
        buggy_rs = buggy_stores[key]
        calib_rs = calib_stores[key]
        log_path = verdicts_dir / f"{slug}-{arm}.log"
        cmd = ["uv", "run", "sbv", "verdict", str(buggy_rs), "--reference-engine", str(calib_rs)]
        print(f"==> sbv verdict #{cand} [{variant}] {arm} ...")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        combined = proc.stdout + (("\n" + proc.stderr) if proc.stderr else "")
        log_path.write_text(f"{combined}\n[exit_code={proc.returncode}]\n", encoding="utf-8")
        if proc.returncode != 0:
            any_failed = True

        outcomes: Counter[str] = Counter()
        p_values: set[float] = set()
        divergent = 0
        eligible = 0
        verdict_missing_evidence = 0
        parse_error: str | None = None
        v_jsonl = buggy_rs / "verdicts.jsonl"
        if proc.returncode == 0:
            if not v_jsonl.is_file():
                parse_error = "missing verdicts.jsonl"
                any_failed = True
            else:
                try:
                    for raw in v_jsonl.read_text(encoding="utf-8").splitlines():
                        if not raw.strip():
                            continue
                        row = json.loads(raw)
                        outc = str(row.get("outcome"))
                        outcomes[outc] += 1
                        if outc == "ERROR" and row.get("reason") == "missing_evidence":
                            verdict_missing_evidence += 1
                        if outc in {"CONSISTENT", "EXPECTED", "ANOMALOUS"}:
                            eligible += 1
                            if row.get("t_star") is not None:
                                divergent += 1
                        if row.get("p_value") is not None:
                            p_values.add(float(row["p_value"]))
                except (OSError, ValueError, TypeError) as exc:
                    parse_error = f"unparseable verdicts.jsonl: {exc}"
                    any_failed = True
        verdict_results[key] = {
            "exit_code": proc.returncode,
            "outcomes": dict(outcomes),
            "p_values": sorted(p_values),
            "divergent": divergent,
            "eligible": eligible,
            "verdict_missing_evidence": verdict_missing_evidence,
            "parse_error": parse_error,
            "log": str(log_path),
        }

    # 3. Run ONE pooled held-out command across all produced fixed calibration RunStores.
    heldout_log_path = verdicts_dir / "heldout.log"
    (
        heldout_exit,
        heldout_by_path,
        heldout_p_by_path,
        heldout_errors_by_path,
        pooled_line,
        heldout_failed,
    ) = run_heldout_stage(all_calib_paths, verdicts_dir)
    if heldout_failed:
        any_failed = True

    # 4. Emit factual summary report (explicitly no D8 total count).
    report = format_round2_summary(
        out_dir=out_dir,
        entries=entries,
        variant_order=variant_order,
        calib_stores=calib_stores,
        buggy_stores=buggy_stores,
        calib_missing_counts=calib_missing_counts,
        buggy_missing_counts=buggy_missing_counts,
        to_pairs_errors=to_pairs_errors,
        verdict_results=verdict_results,
        heldout_by_path=heldout_by_path,
        heldout_p_by_path=heldout_p_by_path,
        heldout_errors_by_path=heldout_errors_by_path,
        heldout_exit=heldout_exit,
        pooled_line=pooled_line,
        heldout_log_path=heldout_log_path,
    )
    summary_path.write_text(report, encoding="utf-8")
    print("\n" + report, end="")

    if any_failed:
        sys.exit(1)


if __name__ == "__main__":
    _main()
PY
)
}

GIT_HEAD="$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo "unknown")"
MODE_NAME="t6"
SBV_GIT_DIRTY_START=""
if [[ "$ROUND2_MODE" -eq 1 ]]; then
  MODE_NAME="round2"
  SBV_GIT_DIRTY_START="$(git_dirty_json "$ROOT")"
fi
init_manifest "$(utc_now)" "$GIT_HEAD" "$MODE_NAME" "$SBV_GIT_DIRTY_START"

for cand in "${REQUESTED_CANDIDATES[@]}"; do
  run_candidate "$cand"
done

SBV_GIT_DIRTY_END=""
if [[ "$ROUND2_MODE" -eq 1 ]]; then
  SBV_GIT_DIRTY_END="$(git_dirty_json "$ROOT")"
fi
finalize_manifest "$(utc_now)" "$SBV_GIT_DIRTY_END"

if [[ "$ROUND2_MODE" -eq 1 ]]; then
  run_round2_postprocess
  exit $?
fi

python3 - "$MANIFEST_PATH" <<'PY'
import json
import sys
from pathlib import Path

doc = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
entries = doc["entries"]
print(f"\n=== run_regressions summary ({len(entries)} entries) -> {sys.argv[1]} ===")
counts = {"ok": 0, "failed": 0, "skipped_missing_model_row": 0}
for e in entries:
    st = e["status"]
    counts[st] = counts.get(st, 0) + 1
    note = f" ({e['error']})" if e.get("error") else ""
    print(f"  #{e['candidate']:>2} [{e['variant']}] {e['side']:<5} -> {st} (exit={e['exit_code']}, files={len(e['output_files'])}){note}")
print("Totals:", counts)
if counts.get("skipped_missing_model_row", 0) > 0:
    print("Note: Candidate #1 gemma3 was skipped because 'gemma-3-1b-it Q4_K_M' is absent from scripts/models.tsv.")
if counts.get("failed", 0) > 0:
    sys.exit(1)
PY
