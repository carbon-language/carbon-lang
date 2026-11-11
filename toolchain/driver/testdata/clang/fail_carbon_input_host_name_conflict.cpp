// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// clang-format off
//
// A Carbon input can't have the name that's used for the Carbon file generated
// to host the C++ file.
//
// ARGS: clang --carbon-input=./main.cpp.carbon -- --target=x86_64-unknown-linux-gnu -fsyntax-only -fno-caret-diagnostics main.cpp
//
// SET-CAPTURE-CONSOLE-OUTPUT
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/driver/testdata/clang/fail_carbon_input_host_name_conflict.cpp
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/driver/testdata/clang/fail_carbon_input_host_name_conflict.cpp
// CHECK:STDERR: error: Carbon input './main.cpp.carbon' conflicts with the name of the Carbon file generated for this C++ file; rename the Carbon input

// --- main.cpp.carbon

package Geometry;

fn Square(n: i32) -> i32 {
  return n * n;
}

// --- main.cpp

int UseSquare() { return Carbon::Geometry::Square(7); }
