#!/usr/bin/env bash
# Fail if a contributor's pull request changes finished work that belongs to the project lead.
#
# Usage: scripts/check_protected_files.sh <base> <head>
#
# New files are allowed everywhere. In the paths below, existing files must stay as they are.
# SESSION-LOG.md may grow, but no existing line may be removed or edited.
set -euo pipefail

[[ $# -eq 2 ]] || {
  echo "usage: $0 <base> <head>" >&2
  exit 2
}
readonly base="$1" head="$2"

protected=(
  AGENTS.md CLAUDE.md ARCHITECTURE.md .github configs docs/tasks src tests pyproject.toml uv.lock
  scripts/check_protected_files.sh
  # T6 adds an extra_env argument here (docs/tasks/T6-reproduce-regressions.md).
  ':(exclude)src/sbv/server.py'
  ':(exclude)tests/unit/test_server.py'
)

failed=0
changed="$(git diff --no-renames --name-only --diff-filter=a "$base" "$head" -- "${protected[@]}")"
if [[ -n "$changed" ]]; then
  echo "error: these files belong to the project lead and must not be changed:" >&2
  echo "$changed" >&2
  failed=1
fi

removed="$(git diff --no-renames --numstat "$base" "$head" -- SESSION-LOG.md | cut -f 2)"
if [[ "${removed:-0}" != 0 ]]; then
  echo "error: SESSION-LOG.md lost or changed $removed existing line(s). Only add a new entry." >&2
  failed=1
fi
exit "$failed"
