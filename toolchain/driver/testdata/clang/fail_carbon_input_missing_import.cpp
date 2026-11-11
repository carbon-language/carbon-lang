// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// clang-format off
//
// Libraries imported by a Carbon input must also be provided as Carbon inputs.
//
// ARGS: --include-diagnostic-kind clang --carbon-input=fail_shapes.carbon -- --target=x86_64-unknown-linux-gnu -fsyntax-only main.cpp
//
// SET-CAPTURE-CONSOLE-OUTPUT
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/driver/testdata/clang/fail_carbon_input_missing_import.cpp
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/driver/testdata/clang/fail_carbon_input_missing_import.cpp

// --- geometry.carbon

package Geometry;

fn Square(n: i32) -> i32 {
  return n * n;
}

// --- fail_shapes.carbon

package Shapes;

// CHECK:STDERR:        ╭─┤ fail_shapes.carbon:[[@LINE+8]]:1
// CHECK:STDERR: ->     │ import Geometry;
// CHECK:STDERR:        · ━━━━━━━━┳━━━━━━━
// CHECK:STDERR:        ·         ┗━━┫ error: imported API 'Geometry' not found [ImportNotFound]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
// CHECK:STDERR: error: compilation of Carbon code failed
// CHECK:STDERR: 1 error generated.
import Geometry;

fn Area(side: i32) -> i32 {
  return Geometry.Square(side);
}

// --- main.cpp

int UseArea() { return Carbon::Shapes::Area(7); }
