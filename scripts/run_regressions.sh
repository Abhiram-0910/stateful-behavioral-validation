#!/usr/bin/env bash
# Run all (or selected) T6 regression reproductions from docs/regression-results.md
# or execute the T8 Round 2 pipeline (repro -> to_pairs -> sbv verdict -> pooled heldout).
#
# Usage:
#   scripts/run_regressions.sh <out-dir> [candidate ...]
#   scripts/run_regressions.sh --round2 <out-dir> [candidate ...]
set -euo pipefail

readonly DEFAULT_CANDIDATES=(10 5 3 6 1 9)

usage() {
  cat >&2 <<EOF
usage:
  $0 <out-dir> [candidate ...]
  $0 --round2 <out-dir> [candidate ...]
valid candidates: ${DEFAULT_CANDIDATES[*]}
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
  local mode="$3"
  local req_json
  req_json="$(printf '%s\n' "${REQUESTED_CANDIDATES[@]}" | python3 -c 'import json, sys; print(json.dumps([line.strip() for line in sys.stdin if line.strip()]))')"
  python3 - "$MANIFEST_PATH" "$started_at" "$git_head" "$req_json" "$mode" <<'PY'
import json
import os
import sys
from pathlib import Path

manifest_path = Path(sys.argv[1])
started_at = sys.argv[2]
git_head = sys.argv[3]
requested = json.loads(sys.argv[4])
mode = sys.argv[5]

doc = {
    "started_at": started_at,
    "ended_at": None,
    "git_head": git_head,
    "requested_candidates": requested,
    "entries": [],
}
if mode == "round2":
    doc["mode"] = "round2"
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
    "$stem" "$RUNS_PER_ROW" "$ROUND2_MODE" <<'PY'
import json
import shlex
import sys
from pathlib import Path

(
    candidate, variant, side, commit, model_name, model_quant, model_file,
    build_cmd, build_exit_s, dl_cmd, dl_exit_s, argv_json, status,
    exit_code_s, err_msg, started_at, ended_at, out_base, out_dir_sub,
    stem, runs_s, round2_s,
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
from pathlib import Path

manifest_path = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
summary_path = Path(sys.argv[3])

pairs_calib_root = out_dir / "pairs" / "calib"
pairs_buggy_root = out_dir / "pairs" / "buggy"
verdicts_dir = out_dir / "verdicts"

BUG_ARMS: dict[tuple[str, str], set[str]] = {
    ("10", "default"): {"stateful_vs_state_free"},
    ("10", "bos-prompts"): {"stateful_vs_state_free"},
    ("5", "default"): {"a_vs_c"},
    ("3", "default"): {"a_vs_c"},
    ("6", "default"): {"a_vs_c", "b_vs_c"},
    ("1", "gemma3"): {"a_vs_c"},
    ("9", "attempt1-scale1"): {"a_vs_c"},
    ("9", "attempt2-scale64"): {"a_vs_c"},
}

doc = json.loads(manifest_path.read_text(encoding="utf-8"))
entries = doc["entries"]
any_failed = any(e["status"] == "failed" for e in entries)

# Group completed repro entries by (candidate, variant) preserving manifest order.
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
all_calib_paths: list[Path] = []
to_pairs_errors: dict[tuple[str, str, str], str] = {}

for cand, variant in variant_order:
    slug = f"{cand}-{variant}"
    sides = variant_sides[(cand, variant)]
    for side, root_dir, extra_flags, target_map in (
        ("fixed", pairs_calib_root, [], calib_stores),
        ("buggy", pairs_buggy_root, ["--probe-group"], buggy_stores),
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
            print(f"error: to_pairs failed for #{cand} [{variant}] ({side}): {err}", file=sys.stderr)
            continue
        idx_path = out_sub / "index.json"
        idx_doc = json.loads(idx_path.read_text(encoding="utf-8"))
        for rs in idx_doc.get("runstores", []):
            arm = str(rs["arm"])
            rs_path = out_sub / str(rs["dir"])
            target_map[(cand, variant, arm)] = rs_path
            if side == "fixed":
                all_calib_paths.append(rs_path)

# 2. Run sbv verdict for every (variant, arm) where both buggy and fixed RunStores exist.
verdict_results: dict[tuple[str, str, str], dict] = {}
for key in sorted(buggy_stores.keys(), key=lambda k: (variant_order.index((k[0], k[1])), k[2])):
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
    p_values: set[float | None] = set()
    divergent = 0
    eligible = 0
    v_jsonl = buggy_rs / "verdicts.jsonl"
    if v_jsonl.is_file():
        for raw in v_jsonl.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            row = json.loads(raw)
            outc = str(row.get("outcome"))
            outcomes[outc] += 1
            if outc in {"CONSISTENT", "EXPECTED", "ANOMALOUS"}:
                eligible += 1
                if row.get("t_star") is not None:
                    divergent += 1
            if row.get("p_value") is not None:
                p_values.add(float(row["p_value"]))
    verdict_results[key] = {
        "exit_code": proc.returncode,
        "outcomes": dict(outcomes),
        "p_values": sorted(p for p in p_values if p is not None),
        "divergent": divergent,
        "eligible": eligible,
        "log": str(log_path),
    }

# 3. Run ONE pooled held-out command across all produced fixed calibration RunStores.
heldout_log_path = verdicts_dir / "heldout.log"
heldout_exit: int | None = None
heldout_by_path: dict[str, str] = {}
pooled_line = "(no fixed calibration RunStores produced)"

if all_calib_paths:
    cmd = ["uv", "run", "sbv", "verdict"]
    for cal_path in all_calib_paths:
        cmd.extend(["--heldout", str(cal_path)])
    print(f"==> sbv verdict --heldout ({len(all_calib_paths)} calibration RunStores) ...")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    heldout_exit = proc.returncode
    combined = proc.stdout + (("\n" + proc.stderr) if proc.stderr else "")
    heldout_log_path.write_text(f"{combined}\n[exit_code={proc.returncode}]\n", encoding="utf-8")
    if proc.returncode != 0:
        any_failed = True
    for line in proc.stdout.splitlines():
        m = re.match(r"^run\s+(\S+)\s+(.+)$", line)
        if m:
            heldout_by_path[str(Path(m.group(1)).resolve())] = m.group(2)
        if line.startswith("pooled "):
            pooled_line = line
else:
    heldout_log_path.write_text("(no fixed calibration RunStores produced)\n", encoding="utf-8")

# 4. Emit factual summary report (explicitly no D8 total count).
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
    arms = sorted(
        {a for c, v, a in calib_stores if (c, v) == (cand, variant)}
        | {a for c, v, a in buggy_stores if (c, v) == (cand, variant)}
    )
    if not arms:
        errs = [
            f"{s}: {to_pairs_errors[(cand, variant, s)]}"
            for s in ("fixed", "buggy")
            if (cand, variant, s) in to_pairs_errors
        ]
        note = "; ".join(errs) if errs else "no completed RunStores"
        lines.append(f"  #{cand:>2} [{variant}] -> {note}")
        continue
    k = sum(1 for arm in arms if (cand, variant, arm) in verdict_results)
    thresh = (0.01 / k) if k > 0 else None
    for arm in arms:
        role = "BUG" if arm in bug_arms else "CTRL"
        key = (cand, variant, arm)
        vr = verdict_results.get(key)
        if vr is None:
            thresh_str = f"{thresh:.6g}" if thresh is not None else "none"
            buggy_part = f"buggy verdict: not run (missing side) k={k} thresh={thresh_str} SIGNIFICANT=no"
        else:
            p_vals = vr["p_values"]
            p_str = ",".join(f"{p:.6g}" for p in p_vals) if p_vals else "none"
            out_str = " ".join(f"{ok}={ov}" for ok, ov in sorted(vr["outcomes"].items())) or "none"
            p_for_test = p_vals[0] if len(p_vals) == 1 else (min(p_vals) if p_vals else None)
            significant = p_for_test is not None and thresh is not None and p_for_test <= thresh
            thresh_str = f"{thresh:.6g}" if thresh is not None else "none"
            sig_str = "yes" if significant else "no"
            buggy_part = (
                f"buggy[exit={vr['exit_code']}] p={p_str} "
                f"div={vr['divergent']}/{vr['eligible']} {out_str} "
                f"k={k} thresh={thresh_str} SIGNIFICANT={sig_str}"
            )
        cal_path = calib_stores.get(key)
        if cal_path is None:
            held_part = "fixed heldout: not run"
        else:
            held_part = f"fixed heldout: {heldout_by_path.get(str(cal_path.resolve()), 'missing')}"
        lines.append(f"  #{cand:>2} [{variant}] {arm} ({role}) | {buggy_part} | {held_part}")

lines.append("")
lines.append(f"Pooled D24 (exit={heldout_exit}): {pooled_line}")
if heldout_log_path.is_file():
    lines.append(f"Held-out log: {heldout_log_path}")

report = "\n".join(lines) + "\n"
summary_path.write_text(report, encoding="utf-8")
print("\n" + report, end="")

if any_failed:
    sys.exit(1)
PY
)
}

GIT_HEAD="$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo "unknown")"
MODE_NAME="t6"
if [[ "$ROUND2_MODE" -eq 1 ]]; then
  MODE_NAME="round2"
fi
init_manifest "$(utc_now)" "$GIT_HEAD" "$MODE_NAME"

for cand in "${REQUESTED_CANDIDATES[@]}"; do
  run_candidate "$cand"
done

finalize_manifest "$(utc_now)"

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
