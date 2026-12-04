#!/usr/bin/env bash
# Part of the Carbon Language project, under the Apache License v2.0 with LLVM
# Exceptions. See /LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

set -euo pipefail

check_gcc=false
case "${1:-}" in
  "") ;;
  --check-gcc-abi) check_gcc=true ;;
  *) printf 'Usage: %s [--check-gcc-abi]\n' "$0" >&2; exit 2 ;;
esac
if (( $# > 1 )); then
  printf 'Usage: %s [--check-gcc-abi]\n' "$0" >&2
  exit 2
fi

carbon=${CARBON:-carbon}
if ! command -v "$carbon" >/dev/null 2>&1; then
  printf 'Set CARBON to the Carbon executable or put carbon on PATH.\n' >&2
  exit 2
fi

source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
build=$(mktemp -d "${TMPDIR:-/tmp}/carbon-span.XXXXXXXX")
trap 'rm -rf -- "$build"' EXIT

"$carbon" version
cxx_flags=(-std=c++20 -O2 -Wall -Wextra -Wpedantic -Werror)
"$carbon" clang -- --driver-mode=g++ "${cxx_flags[@]}" \
  -c "$source_dir/span_api.cpp" -o "$build/span_api.o"
"$carbon" llvm ar rcs "$build/libspan_api.a" "$build/span_api.o"
"$carbon" compile --clang-arg=-std=c++20 "--clang-arg=-I$source_dir" \
  --output="$build/main.o" "$source_dir/main.carbon"
"$carbon" link --output="$build/span_demo" "$build/main.o" -- "$build/libspan_api.a"

if "$build/span_demo"; then
  printf 'PASS: Carbon-owned mutable span, subview and empty views\n'
  printf 'PASS: C++-owned const span callback, including wrong-address, wrong-size and wrong-value controls\n'
else
  status=$?
  printf 'Span check failed with exit code %s. See README.md for the exit codes.\n' "$status" >&2
  exit "$status"
fi

if $check_gcc; then
  gcc=${GXX:-g++}
  "$gcc" --version | sed -n '1p'
  "$gcc" "${cxx_flags[@]}" -c "$source_dir/span_api.cpp" -o "$build/span_api_gcc.o"
  "$carbon" llvm ar rcs "$build/libspan_api_gcc.a" "$build/span_api_gcc.o"
  if "$carbon" link --output="$build/span_demo_gcc" "$build/main.o" \
    -- "$build/libspan_api_gcc.a" >"$build/gcc_link.log" 2>&1; then
    "$build/span_demo_gcc"
    printf 'The GCC-built library linked and both span checks passed.\n'
    exit 0
  fi
  if ! grep -m1 -F 'undefined symbol: span_demo::Size(std::_C::span' "$build/gcc_link.log" ||
     ! grep -m1 -F 'undefined symbol: span_demo::CheckCppOwnedSpan(int (*)(std::_C::span' "$build/gcc_link.log"; then
    cat "$build/gcc_link.log" >&2
    printf 'The link failed for a different reason than the expected libc++/libstdc++ mismatch.\n' >&2
    exit 1
  fi
  printf 'PASS: the expected GCC/libstdc++ symbol mismatch was reproduced for both span types\n'
fi
