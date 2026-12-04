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
src_dir="$work_dir/source with spaces"
build_dir="$work_dir/build with spaces"
mkdir -p "$src_dir/cmake"
for file in CMakeLists.txt main.carbon legacy_math.cpp legacy_math.h carbon_bridge.h \
  carbon_adjustment.h cmake/CheckOutput.cmake; do
  cp -- "$project_dir/$file" "$src_dir/$file"
done
printf '// Not used by either compilation.\n' >"$src_dir/unrelated.h"

build() {
  cmake --build "$build_dir" 2>&1 | tee "$work_dir/$1.log"
}

expect_no_work() {
  build "$1"
  grep -Fxq 'ninja: no work to do.' "$work_dir/$1.log"
}

expect_carbon_rebuild() {
  local step=$1 expected=$2
  build "$step-build"
  grep -Fq 'Compiling the Carbon consumer' "$work_dir/$step-build.log"
  grep -Fq 'Linking the mixed Carbon and C++ executable' "$work_dir/$step-build.log"
  test "$archive_before" = "$(stat -c '%y' "$archive")"

  CARBON_CMAKE_EXPECTED_OUTPUT="$expected" ctest --test-dir "$build_dir" --verbose \
    | tee "$work_dir/$step-test.log"
}

cmake -S "$src_dir" -B "$build_dir" -G Ninja "-DCARBON_EXECUTABLE=$carbon"
build clean-build
env -u CARBON_CMAKE_EXPECTED_OUTPUT ctest --test-dir "$build_dir" --verbose \
  | tee "$work_dir/clean-test.log"
expect_no_work no-op-build

depfile="$build_dir/main.carbon.o.d"
for file in main.carbon carbon_bridge.h carbon_adjustment.h legacy_math.h; do
  grep -Fq "$file" "$depfile"
done
if grep -Eq 'unrelated\.h|late_adjustment\.h' "$depfile"; then
  printf 'The initial depfile includes an unused header.\n' >&2
  exit 1
fi

printf '// Edited but still unused.\n' >>"$src_dir/unrelated.h"
expect_no_work unrelated-header-build

archive="$build_dir/liblegacy_math.a"
archive_before=$(stat -c '%y' "$archive")
grep -q 'return 2;' "$src_dir/carbon_adjustment.h"
sed -i 's/return 2;/return 3;/' "$src_dir/carbon_adjustment.h"
expect_carbon_rebuild header 43
expect_no_work after-header-no-op-build

# Introduce a new transitive dependency after Ninja has loaded the first graph.
printf 'inline int CarbonAdjustment() { return 8; }\n' >"$src_dir/late_adjustment.h"
printf '#include "late_adjustment.h"\n' >"$src_dir/carbon_adjustment.h"
expect_carbon_rebuild discover-header 48
grep -Fq 'late_adjustment.h' "$depfile"
expect_no_work after-discovery-no-op-build

# Only the newly discovered header changes this time.
sed -i 's/return 8;/return 9;/' "$src_dir/late_adjustment.h"
expect_carbon_rebuild late-header 49
expect_no_work final-no-op-build
printf 'Verified incremental dependency discovery and rebuilds (42 -> 43 -> 48 -> 49).\n'
