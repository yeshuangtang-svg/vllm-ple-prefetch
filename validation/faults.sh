#!/usr/bin/env bash
set -euo pipefail
src="${1:?vLLM source directory}"
scratch=$(mktemp -d)
trap 'rm -f "$scratch/test_reader.inc" "$scratch/test_reader"; rmdir "$scratch"' EXIT
# Use the actual reader with test-only seams for Linux calls and thread creation.
sed -e '/^\/\/ Own the Python views/,$d' -e 's/threads.emplace_back(/before_start(), threads.emplace_back(/' "$src/csrc/ple_aio.cpp" > "$scratch/test_reader.inc"
echo '#endif' >> "$scratch/test_reader.inc"
grep -q 'before_start()' "$scratch/test_reader.inc"
"${CXX:-g++}" -std=c++17 -Wall -pthread -I"$(python -c 'import sysconfig;print(sysconfig.get_path("include"))')" -I"$scratch" faults.cpp -o "$scratch/test_reader"
timeout 30 "$scratch/test_reader"
