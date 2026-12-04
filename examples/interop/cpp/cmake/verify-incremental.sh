#!/usr/bin/env bash
# Part of the Carbon Language project, under the Apache License v2.0 with LLVM
# Exceptions. See /LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

set -euo pipefail
export LC_ALL=C

if [[ $# != 1 || ! -x "$1" ]]; then
  printf 'Usage: bash verify-incremental.sh /path/to/bin/carbon\n' >&2
  exit 2
fi
case $1 in
  /*) carbon=$1 ;;
  *) carbon=$PWD/$1 ;;
esac

project_dir=$(cd -- "$(dirname -- "$0")" && pwd)
work_dir=$(mktemp -d "${TMPDIR:-/tmp}/carbon-cmake-incremental.XXXXXX")
printf 'Verification files and logs: %s\n' "$work_dir"
src_dir="$work_dir/source"
build_dir="$work_dir/build"
mkdir -p "$src_dir/cmake"
for file in CMakeLists.txt main.carbon legacy_math.cpp legacy_math.h carbon_bridge.h cmake/CheckOutput.cmake; do
  cp -- "$project_dir/$file" "$src_dir/$file"
done

cmake -S "$src_dir" -B "$build_dir" -G Ninja "-DCARBON_EXECUTABLE=$carbon"
cmake --build "$build_dir" 2>&1 | tee "$work_dir/clean-build.log"
env -u CARBON_CMAKE_EXPECTED_OUTPUT ctest --test-dir "$build_dir" --verbose \
  | tee "$work_dir/clean-test.log"

cmake --build "$build_dir" 2>&1 | tee "$work_dir/no-op-build.log"
grep -Fxq 'ninja: no work to do.' "$work_dir/no-op-build.log"

archive="$build_dir/liblegacy_math.a"
archive_before=$(stat -c '%y' "$archive")
grep -q 'return 2;' "$src_dir/carbon_bridge.h"
sed -i 's/return 2;/return 3;/' "$src_dir/carbon_bridge.h"
cmake --build "$build_dir" 2>&1 | tee "$work_dir/header-rebuild.log"
grep -Fq 'Compiling the Carbon consumer' "$work_dir/header-rebuild.log"
grep -Fq 'Linking the mixed Carbon and C++ executable' "$work_dir/header-rebuild.log"
test "$archive_before" = "$(stat -c '%y' "$archive")"

CARBON_CMAKE_EXPECTED_OUTPUT=43 ctest --test-dir "$build_dir" --verbose \
  | tee "$work_dir/header-test.log"

cmake --build "$build_dir" 2>&1 | tee "$work_dir/final-no-op-build.log"
grep -Fxq 'ninja: no work to do.' "$work_dir/final-no-op-build.log"
printf 'Verified separate compilation, no-op rebuilds, and header-only update (42 -> 43).\n'
