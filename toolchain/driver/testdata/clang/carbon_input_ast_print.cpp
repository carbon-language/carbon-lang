// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// clang-format off
//
// TODO: Avoid creating many empty redeclarations of the `Carbon` namespace.
//
// ARGS: clang --carbon-input=geometry.carbon -- --target=x86_64-unknown-linux-gnu -fsyntax-only -Xclang -ast-print main.cpp
//
// SET-CAPTURE-CONSOLE-OUTPUT
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/driver/testdata/clang/carbon_input_ast_print.cpp
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/driver/testdata/clang/carbon_input_ast_print.cpp

// --- geometry.carbon

package Geometry;

fn Square(n: i32) -> i32 {
  return n * n;
}

// --- main.cpp

int UseSquare() { return Carbon::Geometry::Square(7); }

// CHECK:STDOUT: namespace Carbon {
// CHECK:STDOUT:     namespace Core {
// CHECK:STDOUT:     }
// CHECK:STDOUT:     namespace Geometry {
// CHECK:STDOUT:         inline int Square(int) {
// CHECK:STDOUT:             int return_storage;
// CHECK:STDOUT:             Square__carbon_thunk(function-parameter-0-0, return_storage);
// CHECK:STDOUT:             return return_storage;
// CHECK:STDOUT:         }
// CHECK:STDOUT:     }
// CHECK:STDOUT:     namespace Main {
// CHECK:STDOUT:     }
// CHECK:STDOUT: }
// CHECK:STDOUT: namespace Carbon {
// CHECK:STDOUT: }
// CHECK:STDOUT: namespace Carbon {
// CHECK:STDOUT: }
// CHECK:STDOUT: namespace Carbon {
// CHECK:STDOUT: }
// CHECK:STDOUT: namespace Carbon {
// CHECK:STDOUT: }
// CHECK:STDOUT: namespace Carbon {
// CHECK:STDOUT: }
// CHECK:STDOUT: namespace Carbon {
// CHECK:STDOUT: }
// CHECK:STDOUT: namespace Carbon {
// CHECK:STDOUT: }
// CHECK:STDOUT: namespace Carbon {
// CHECK:STDOUT: }
// CHECK:STDOUT: namespace Carbon {
// CHECK:STDOUT: }
// CHECK:STDOUT: namespace Carbon {
// CHECK:STDOUT: }
// CHECK:STDOUT: namespace Carbon {
// CHECK:STDOUT: }
// CHECK:STDOUT: namespace Carbon {
// CHECK:STDOUT: }
// CHECK:STDOUT: namespace Carbon {
// CHECK:STDOUT: }
// CHECK:STDOUT: namespace Carbon {
// CHECK:STDOUT: }
// CHECK:STDOUT: namespace Carbon {
// CHECK:STDOUT: }
// CHECK:STDOUT: namespace Carbon {
// CHECK:STDOUT: }
// CHECK:STDOUT: namespace Carbon {
// CHECK:STDOUT: }
// CHECK:STDOUT: namespace Carbon {
// CHECK:STDOUT: }
// CHECK:STDOUT: namespace Carbon {
// CHECK:STDOUT: }
// CHECK:STDOUT: namespace Carbon {
// CHECK:STDOUT: }
// CHECK:STDOUT: namespace Carbon {
// CHECK:STDOUT: }
// CHECK:STDOUT: namespace Carbon {
// CHECK:STDOUT: }
// CHECK:STDOUT: namespace Carbon {
// CHECK:STDOUT: }
// CHECK:STDOUT: namespace Carbon {
// CHECK:STDOUT: }
// CHECK:STDOUT: namespace Carbon {
// CHECK:STDOUT: }
// CHECK:STDOUT: namespace Carbon {
// CHECK:STDOUT: }
// CHECK:STDOUT: namespace Carbon {
// CHECK:STDOUT: }
// CHECK:STDOUT: namespace Carbon {
// CHECK:STDOUT: }
// CHECK:STDOUT: namespace Carbon {
// CHECK:STDOUT: }
// CHECK:STDOUT: namespace Carbon {
// CHECK:STDOUT: }
// CHECK:STDOUT: namespace Carbon {
// CHECK:STDOUT: }
// CHECK:STDOUT: namespace Carbon {
// CHECK:STDOUT:     namespace Geometry {
// CHECK:STDOUT:     }
// CHECK:STDOUT: }
// CHECK:STDOUT: int UseSquare() {
// CHECK:STDOUT:     return Carbon::Geometry::Square(7);
// CHECK:STDOUT: }
