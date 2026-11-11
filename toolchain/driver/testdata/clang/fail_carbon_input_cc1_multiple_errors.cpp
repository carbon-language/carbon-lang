// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// clang-format off
//
// An error in one input of a `-cc1` invocation doesn't prevent later inputs
// from being parsed.
//
// ARGS: clang --carbon-input=geometry.carbon -- -cc1 -triple x86_64-unknown-linux-gnu -fsyntax-only -fno-caret-diagnostics fail_first.cpp fail_second.cpp
//
// SET-CAPTURE-CONSOLE-OUTPUT
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/driver/testdata/clang/fail_carbon_input_cc1_multiple_errors.cpp
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/driver/testdata/clang/fail_carbon_input_cc1_multiple_errors.cpp

// --- geometry.carbon

package Geometry;

fn Square(n: i32) -> i32 {
  return n * n;
}

// --- fail_first.cpp

// CHECK:STDERR: fail_first.cpp:[[@LINE+1]]:40: error: no member named 'NoSuchFunction' in namespace 'Carbon::Geometry'
int First() { return Carbon::Geometry::NoSuchFunction(2); }

// --- fail_second.cpp

// CHECK:STDERR: fail_second.cpp:[[@LINE+1]]:41: error: no member named 'AlsoMissing' in namespace 'Carbon::Geometry'
int Second() { return Carbon::Geometry::AlsoMissing(3); }
