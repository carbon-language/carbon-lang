// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// clang-format off
//
// ARGS: clang --carbon-input=geometry.carbon -- --target=x86_64-unknown-linux-gnu -fsyntax-only -Xclang -ast-list fail_main.cpp
//
// SET-CAPTURE-CONSOLE-OUTPUT
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/driver/testdata/clang/fail_carbon_input_unsupported_action.cpp
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/driver/testdata/clang/fail_carbon_input_unsupported_action.cpp
// CHECK:STDERR: error: Carbon inputs are only supported when parsing C++ code, optionally generating code for it, or dumping or printing its AST
// CHECK:STDERR: 1 error generated.

// --- geometry.carbon

package Geometry;

fn Square(n: i32) -> i32 {
  return n * n;
}

// --- fail_main.cpp

int UseSquare() { return Carbon::Geometry::Square(7); }
