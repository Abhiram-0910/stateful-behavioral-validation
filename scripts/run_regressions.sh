#!/usr/bin/env bash
# Run all (or selected) T6 regression reproductions from docs/regression-results.md
# and write a provenance/execution manifest to <out-dir>/manifest.json.
#
# Usage:  scripts/run_regressions.sh <out-dir> [candidate ...]
set -euo pipefail

readonly DEFAULT_CANDIDATES=(10 5 3 6 1 9)

usage() {
  echo "usage: $0 <out-dir> [candidate ...]  (valid candidates: ${DEFAULT_CANDIDATES[*]})" >&2
}

die_usage() {
  echo "error: $*" >&2
  usage
  exit 2
}

[[ $# -ge 1 ]] || die_usage "missing <out-dir>"
readonly OUT_DIR_ARG="$1"
shift

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
readonly ROOT

mkdir -p "$OUT_DIR_ARG"
OUT_DIR="$(cd "$OUT_DIR_ARG" && pwd)"
readonly OUT_DIR
readonly MANIFEST_PATH="$OUT_DIR/manifest.json"
readonly RUNS_PER_ROW=3

if [[ $# -eq 0 ]]; then
  REQUESTED_CANDIDATES=("${DEFAULT_CANDIDATES[@]}")
else
  REQUESTED_CANDIDATES=()
  for cand in "$@"; do
    case "$cand" in
      10|5|3|6|1|9) REQUESTED_CANDIDATES+=("$cand") ;;
      *) die_usage "unknown candidate ID '$cand'" ;;
    esac
  done
fi

utc_now() {
  date -u +"%Y-%m-%dT%H:%M:%SZ"
}

init_manifest() {
  local started_at="$1"
  local git_head="$2"
  local req_json
  req_json="$(printf '%s\n' "${REQUESTED_CANDIDATES[@]}" | python3 -c 'import json, sys; print(json.dumps([line.strip() for line in sys.stdin if line.strip()]))')"
  python3 - "$MANIFEST_PATH" "$started_at" "$git_head" "$req_json" <<'PY'
import json
import os
import sys
from pathlib import Path

manifest_path = Path(sys.argv[1])
started_at = sys.argv[2]
git_head = sys.argv[3]
requested = json.loads(sys.argv[4])

doc = {
    "started_at": started_at,
    "ended_at": None,
    "git_head": git_head,
    "requested_candidates": requested,
    "entries": [],
}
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
  python3 - "$MANIFEST_PATH" "$ended_at" <<'PY'
import json
import os
import sys
from pathlib import Path

manifest_path = Path(sys.argv[1])
ended_at = sys.argv[2]
doc = json.loads(manifest_path.read_text(encoding="utf-8"))
doc["ended_at"] = ended_at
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
    ended_at="$(utc_now)"
    local entry_json
    entry_json="$(python3 - "$candidate" "$variant" "$side" "$commit" "$model_name" "$model_quant" \
      "$status" "$exit_code" "$err_msg" "$started_at" "$ended_at" "$out_base" "$RUNS_PER_ROW" <<'PY'
import json, sys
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
    return 0
  fi

  local model_rel="models/${model_file}"
  if [[ ! -f "$ROOT/$model_rel" ]]; then
    download_cmd="${ROOT}/scripts/download_models.sh ${model_name} ${model_quant}"
    if ! "$ROOT/scripts/download_models.sh" "$model_name" "$model_quant"; then
      download_exit=$?
      status="failed"
      exit_code="$download_exit"
      err_msg="download_models.sh failed for ${model_name} ${model_quant} (exit ${download_exit})"
    fi
  fi

  if [[ "$status" == "ok" && ! -x "$ROOT/$server_bin" ]]; then
    build_cmd="${ROOT}/scripts/build_at_commit.sh ${commit} cpu"
    if ! "$ROOT/scripts/build_at_commit.sh" "$commit" cpu; then
      build_exit=$?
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

  if [[ "$status" == "ok" ]]; then
    echo "==> Running candidate #${candidate} [${variant}] (${side}: ${sha12}) ..."
    if ! (cd "$ROOT" && "${cmd_argv[@]}"); then
      exit_code=$?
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
    "$stem" "$RUNS_PER_ROW" <<'PY'
import json
import shlex
import sys
from pathlib import Path

(
    candidate, variant, side, commit, model_name, model_quant, model_file,
    build_cmd, build_exit_s, dl_cmd, dl_exit_s, argv_json, status,
    exit_code_s, err_msg, started_at, ended_at, out_base, out_dir_sub,
    stem, runs_s,
) = sys.argv[1:]

argv = json.loads(argv_json)
out_dir = Path(out_dir_sub)
output_files = sorted(
    str(p)
    for p in out_dir.iterdir()
    if p.is_file() and (p.name.startswith(f"{stem}-run") or p.name == f"{stem}.json")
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
print(json.dumps(entry))
PY
)"
  append_manifest_entry "$entry_json"
}

run_candidate() {
  local cand="$1"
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

GIT_HEAD="$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo "unknown")"
init_manifest "$(utc_now)" "$GIT_HEAD"

for cand in "${REQUESTED_CANDIDATES[@]}"; do
  run_candidate "$cand"
done

finalize_manifest "$(utc_now)"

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
