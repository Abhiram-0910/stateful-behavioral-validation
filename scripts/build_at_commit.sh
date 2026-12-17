#!/usr/bin/env bash
# Build llama-server from one llama.cpp commit for one backend.
#
# Usage:  scripts/build_at_commit.sh <commit|tag> <cpu|cuda|vulkan>
# Output: engines/<sha12>/<backend>/bin/llama-server
#         engines/<sha12>/<backend>/build-info.json
# Env:    SBV_JOBS        parallel compile jobs (default 4; each can use 1-2 GB RAM)
#         SBV_CMAKE_ARGS  extra CMake arguments, space separated
set -euo pipefail

readonly LLAMA_REPO="https://github.com/ggml-org/llama.cpp"

die() {
  echo "error: $*" >&2
  exit 1
}

has_cmake_option() {
  local opt="$1"
  shift
  local file
  for file in "$@"; do
    [[ -f "$file" ]] || continue
    if grep -Eq "^[[:space:]]*(option|set)[[:space:]]*\([[:space:]]*${opt}[[:space:]]+" "$file"; then
      return 0
    fi
  done
  return 1
}

detect_server_target() {
  local sdir="$1" cmake_file
  for cmake_file in "$sdir/tools/server/CMakeLists.txt" "$sdir/examples/server/CMakeLists.txt"; do
    [[ -f "$cmake_file" ]] || continue
    if grep -Eq "set[[:space:]]*\([[:space:]]*TARGET[[:space:]]+llama-server[[:space:]]*\)|add_executable[[:space:]]*\([[:space:]]*llama-server([[:space:]]|\))" "$cmake_file"; then
      echo "llama-server"
      return 0
    fi
    if grep -Eq "set[[:space:]]*\([[:space:]]*TARGET[[:space:]]+server[[:space:]]*\)|add_executable[[:space:]]*\([[:space:]]*server([[:space:]]|\))" "$cmake_file"; then
      echo "server"
      return 0
    fi
  done
  echo "llama-server"
}

find_built_binary() {
  local bdir="$1" target="$2" candidate
  for candidate in \
    "$bdir/bin/$target" \
    "$bdir/$target" \
    "$bdir/bin/llama-server" \
    "$bdir/bin/server" \
    "$bdir/llama-server" \
    "$bdir/server"; do
    if [[ -f "$candidate" ]]; then
      echo "$candidate"
      return 0
    fi
  done
  return 1
}

[[ $# -eq 2 ]] || die "usage: $0 <commit|tag> <cpu|cuda|vulkan>"
readonly ref="$1" backend="$2"
case "$backend" in
  cpu|cuda|vulkan) ;;
  *) die "unknown backend '$backend' (expected cpu, cuda or vulkan)" ;;
esac

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
readonly root
readonly clone="$root/engines/llama.cpp"

extra_args=()
read -r -a extra_args <<<"${SBV_CMAKE_ARGS:-}"

if [[ ! -d "$clone/.git" ]]; then
  git clone --filter=blob:none --no-checkout "$LLAMA_REPO" "$clone"
fi
git -C "$clone" rev-parse --verify --quiet "$ref^{commit}" >/dev/null ||
  git -C "$clone" fetch --tags origin
sha="$(git -C "$clone" rev-parse --verify "$ref^{commit}")" || die "commit '$ref' not found"
readonly sha

readonly out="$root/engines/${sha:0:12}/$backend"
readonly source_dir="$root/engines/${sha:0:12}/src"
readonly build_dir="$out/cmake"

[[ -d "$source_dir" ]] || git -C "$clone" worktree add --detach "$source_dir" "$sha"

cmake_files=(
  "$source_dir/CMakeLists.txt"
  "$source_dir/ggml/CMakeLists.txt"
  "$source_dir/tools/server/CMakeLists.txt"
  "$source_dir/examples/server/CMakeLists.txt"
)

cuda_supported=false
vulkan_supported=false
backend_args=()

if has_cmake_option GGML_CUDA "${cmake_files[@]}"; then
  cuda_supported=true
  case "$backend" in
    cuda) backend_args+=(-DGGML_CUDA=ON) ;;
    cpu|vulkan) backend_args+=(-DGGML_CUDA=OFF) ;;
  esac
elif has_cmake_option LLAMA_CUDA "${cmake_files[@]}"; then
  cuda_supported=true
  case "$backend" in
    cuda) backend_args+=(-DLLAMA_CUDA=ON) ;;
    cpu|vulkan) backend_args+=(-DLLAMA_CUDA=OFF) ;;
  esac
elif has_cmake_option LLAMA_CUBLAS "${cmake_files[@]}"; then
  cuda_supported=true
  case "$backend" in
    cuda) backend_args+=(-DLLAMA_CUBLAS=ON) ;;
    cpu|vulkan) backend_args+=(-DLLAMA_CUBLAS=OFF) ;;
  esac
fi

if has_cmake_option GGML_VULKAN "${cmake_files[@]}"; then
  vulkan_supported=true
  case "$backend" in
    vulkan) backend_args+=(-DGGML_VULKAN=ON) ;;
    cpu|cuda) backend_args+=(-DGGML_VULKAN=OFF) ;;
  esac
elif has_cmake_option LLAMA_VULKAN "${cmake_files[@]}"; then
  vulkan_supported=true
  case "$backend" in
    vulkan) backend_args+=(-DLLAMA_VULKAN=ON) ;;
    cpu|cuda) backend_args+=(-DLLAMA_VULKAN=OFF) ;;
  esac
fi

if [[ "$backend" == "cuda" && "$cuda_supported" != "true" ]]; then
  die "backend 'cuda' is not supported at commit ${sha:0:12}"
fi
if [[ "$backend" == "vulkan" && "$vulkan_supported" != "true" ]]; then
  die "backend 'vulkan' is not supported at commit ${sha:0:12}"
fi

mkdir -p "$out/bin"

opt_args=(
  -DCMAKE_BUILD_TYPE=Release
  -DBUILD_SHARED_LIBS=OFF
)
has_cmake_option LLAMA_BUILD_TESTS "${cmake_files[@]}" && opt_args+=(-DLLAMA_BUILD_TESTS=OFF)
if has_cmake_option LLAMA_BUILD_SERVER "${cmake_files[@]}"; then
  opt_args+=(-DLLAMA_BUILD_SERVER=ON)
elif has_cmake_option LLAMA_SERVER "${cmake_files[@]}"; then
  opt_args+=(-DLLAMA_SERVER=ON)
fi
has_cmake_option LLAMA_USE_PREBUILT_UI "${cmake_files[@]}" && opt_args+=(-DLLAMA_USE_PREBUILT_UI=OFF)
if has_cmake_option LLAMA_OPENSSL "${cmake_files[@]}"; then
  opt_args+=(-DLLAMA_OPENSSL=OFF)
elif has_cmake_option LLAMA_SERVER_SSL "${cmake_files[@]}"; then
  opt_args+=(-DLLAMA_SERVER_SSL=OFF)
fi
has_cmake_option LLAMA_CURL "${cmake_files[@]}" && opt_args+=(-DLLAMA_CURL=OFF)

server_target="$(detect_server_target "$source_dir")"

all_cmake_args=("${opt_args[@]}" "${backend_args[@]}" "${extra_args[@]}")
cmake_args_str="${all_cmake_args[*]}"

# Static libraries keep each binary independent of every other build.
cmake -S "$source_dir" -B "$build_dir" "${all_cmake_args[@]}"
cmake --build "$build_dir" --target "$server_target" -j "${SBV_JOBS:-4}"

built_bin="$(find_built_binary "$build_dir" "$server_target")" ||
  die "server binary '$server_target' not found under '$build_dir'"
install -m 755 "$built_bin" "$out/bin/llama-server"
cat >"$out/build-info.json" <<JSON
{
  "commit": "$sha",
  "backend": "$backend",
  "compiler": "$("${CXX:-c++}" --version | head -n 1)",
  "cmake_args": "$cmake_args_str",
  "binary_sha256": "$(sha256sum "$out/bin/llama-server" | cut -d ' ' -f 1)"
}
JSON
echo "built: $out/bin/llama-server"
