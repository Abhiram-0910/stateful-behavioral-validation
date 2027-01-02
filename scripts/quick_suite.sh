#!/usr/bin/env bash
# Does a candidate llama.cpp commit handle cached state worse than a reference commit on this
# machine's CPU? Runs two probes on both builds and applies the T8 rule (T5 part B, D7).
#
# Usage:  scripts/quick_suite.sh <out-dir> <candidate-commit> [reference-commit]
#         Full commit hashes. The reference defaults to the pinned engine.
# Output: <out-dir>/{ref,probe}/ (the runs), the two configs used, and verdict.txt
# Exit:   0 PASS, 1 FAIL, 2 INCOMPLETE or not judged. Repeat the command to resume a stopped run.
set -euo pipefail
# Exit code 1 must only ever mean FAIL.
trap 'exit 2' ERR

readonly PINNED="1579b02545274244eb159d204218d8dfab37baf0"

die() {
  echo "error: $*" >&2
  exit 2
}

[[ $# -eq 2 || $# -eq 3 ]] || die "usage: $0 <out-dir> <candidate-commit> [reference-commit]"
declare -rA commits=([ref]="${3:-$PINNED}" [probe]="$2")
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
readonly root

for commit in "${commits[@]}"; do
  [[ "$commit" =~ ^[0-9a-f]{40}$ ]] || die "expected a full 40-character commit hash, got '$commit'"
  [[ -x "$root/engines/${commit:0:12}/cpu/bin/llama-server" ]] ||
    die "no CPU build of $commit. Build it with: scripts/build_at_commit.sh $commit cpu"
done

mkdir -p "$1"
out="$(cd "$1" && pwd)"
readonly out
# sbv finds engines/ and models/ from the working directory.
cd "$root"

for role in ref probe; do
  echo "==> $role: ${commits[$role]}"
  config="$out/quick-$role-cpu.toml"
  sed "s/^commit = .*/commit = \"${commits[$role]}\"/" "configs/quick-$role-cpu.toml" >"$config"
  status=0
  uv run sbv run "$config" --out "$out/$role" || status=$?
  # 1 means that the run holds error records, which the gate reports.
  [[ "$status" -le 1 ]] || die "sbv run of $role exited $status"
done

uv run sbv verdict "$out/probe" --reference-engine "$out/ref" >"$out/verdict.txt" ||
  die "INCOMPLETE: sbv verdict could not judge $out/probe"
status=0
uv run python scripts/quick_gate.py "$out/probe" "$out/ref" || status=$?
echo "wall time: ${SECONDS}s"
exit "$status"
