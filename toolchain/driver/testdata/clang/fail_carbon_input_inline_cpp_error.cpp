// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// clang-format off
//
// When C++ code in a Carbon input fails to compile, the C++ file isn't parsed,
// so no follow-on errors are produced for its uses of the Carbon library.
//
// ARGS: --include-diagnostic-kind clang --carbon-input=fail_geometry.carbon -- --target=x86_64-unknown-linux-gnu -fsyntax-only -fno-caret-diagnostics main.cpp
//
// SET-CAPTURE-CONSOLE-OUTPUT
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/driver/testdata/clang/fail_carbon_input_inline_cpp_error.cpp
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/driver/testdata/clang/fail_carbon_input_inline_cpp_error.cpp

// --- fail_geometry.carbon

package Geometry;

// CHECK:STDERR: fail_geometry.carbon:[[@LINE+1]]:23: error: use of undeclared identifier 'undeclared_name'
import Cpp inline "int Broken() { return undeclared_name; }";

fn Square(n: i32) -> i32 {
  return n * n;
}

// --- main.cpp

int UseSquare() { return Carbon::Geometry::Square(7); }
