// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// clang-format off
//
// A C++ error when generating code shouldn't result in Carbon code being
// lowered into Clang's module.
//
// ARGS: clang --carbon-input=geometry.carbon -- --target=x86_64-unknown-linux-gnu -S -emit-llvm -o - -fno-caret-diagnostics fail_main.cpp
//
// SET-CAPTURE-CONSOLE-OUTPUT
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/driver/testdata/clang/fail_carbon_input_cpp_error_codegen.cpp
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/driver/testdata/clang/fail_carbon_input_cpp_error_codegen.cpp

// --- geometry.carbon

package Geometry;

fn Square(n: i32) -> i32 {
  return n * n;
}

// --- fail_main.cpp

int UseSquare() { return Carbon::Geometry::Square(7); }

// CHECK:STDERR: fail_main.cpp:[[@LINE+1]]:18: error: use of undeclared identifier 'undeclared'
int G() { return undeclared; }
