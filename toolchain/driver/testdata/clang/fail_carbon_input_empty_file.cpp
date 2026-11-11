// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// clang-format off
//
// The CHECK lines are kept in a separate split so that the empty input stays
// empty.
//
// ARGS: --include-diagnostic-kind clang --carbon-input=fail_empty.carbon --carbon-input=geometry.carbon -- --target=x86_64-unknown-linux-gnu -fsyntax-only main.cpp
//
// SET-CAPTURE-CONSOLE-OUTPUT
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/driver/testdata/clang/fail_carbon_input_empty_file.cpp
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/driver/testdata/clang/fail_carbon_input_empty_file.cpp

// --- geometry.carbon

package Geometry;

fn Square(n: i32) -> i32 {
  return n * n;
}

// --- main.cpp

int UseSquare() { return Carbon::Geometry::Square(7); }

// --- fail_empty.carbon
// --- AUTOUPDATE-SPLIT

// CHECK:STDERR: fail_empty.carbon: error: library in `Main` package used from C++; add a `package` declaration [CppHostImportFromMainPackage]
// CHECK:STDERR:
// CHECK:STDERR: error: compilation of Carbon code failed
// CHECK:STDERR: 1 error generated.
