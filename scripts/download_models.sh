#!/usr/bin/env bash
# Download one model listed in scripts/models.tsv and verify its SHA-256.
#
# Usage:  scripts/download_models.sh <name> <quant>
# Output: models/<filename>
set -euo pipefail

die() {
  echo "error: $*" >&2
  exit 1
}

[[ $# -eq 2 ]] || die "usage: $0 <name> <quant>"
readonly name="$1" quant="$2"

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
readonly root

row="$(awk -F '\t' -v n="$name" -v q="$quant" '!/^#/ && $1 == n && $2 == q' "$root/scripts/models.tsv")"
[[ -n "$row" ]] || die "no row for '$name' '$quant' in scripts/models.tsv"
IFS=$'\t' read -r _ _ repo revision filename expected <<<"$row"
[[ "$repo" != derived ]] ||
  die "$filename is made by scripts/flip_model_bits.py and never downloaded; see scripts/models.tsv"
[[ "$expected" != unverified ]] ||
  die "$filename has no verified upstream file; see docs/models.md for how to produce it"

check() {
  local actual
  actual="$(sha256sum "$1" | cut -d ' ' -f 1)"
  [[ "$actual" == "$expected" ]] || die "sha256 of $1 is $actual, manifest says $expected"
}

readonly target="$root/models/$filename"
if [[ -e "$target" ]]; then
  check "$target"
  echo "already present: $target"
  exit 0
fi

mkdir -p "$root/models"
curl --fail --location --show-error --output "$target.part" \
  "https://huggingface.co/$repo/resolve/$revision/$filename"
check "$target.part"
mv "$target.part" "$target"
echo "downloaded: $target"
