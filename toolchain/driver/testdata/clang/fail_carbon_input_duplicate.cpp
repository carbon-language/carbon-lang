// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// clang-format off
//
// ARGS: --include-diagnostic-kind clang --carbon-input=geometry.carbon --carbon-input=geometry.carbon -- --target=x86_64-unknown-linux-gnu -fsyntax-only main.cpp
//
// SET-CAPTURE-CONSOLE-OUTPUT
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/driver/testdata/clang/fail_carbon_input_duplicate.cpp
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/driver/testdata/clang/fail_carbon_input_duplicate.cpp

// --- geometry.carbon

// CHECK:STDERR:        ╭─┤ geometry.carbon:[[@LINE+9]]:1
// CHECK:STDERR: ->     │ package Geometry;
// CHECK:STDERR:        · ━━━━━━━━┳━━━━━━━━
// CHECK:STDERR:        ·         ┗━━┫ error: library's API previously provided by `geometry.carbon`
// CHECK:STDERR:        ·            ┃        [DuplicateLibraryApi]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
// CHECK:STDERR: error: compilation of Carbon code failed
// CHECK:STDERR: 1 error generated.
package Geometry;

fn Square(n: i32) -> i32 {
  return n * n;
}

// --- main.cpp

int UseSquare() { return Carbon::Geometry::Square(7); }
