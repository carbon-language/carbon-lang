// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// clang-format off
//
// A single `-cc1` invocation can process multiple inputs. Each one gets its own
// copy of the Carbon inputs.
//
// ARGS: clang --carbon-input=geometry.carbon -- -cc1 -triple x86_64-unknown-linux-gnu -fsyntax-only first.cpp second.cpp
//
// SET-CAPTURE-CONSOLE-OUTPUT
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/driver/testdata/clang/carbon_input_cc1_multiple_inputs.cpp
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/driver/testdata/clang/carbon_input_cc1_multiple_inputs.cpp

// --- geometry.carbon

package Geometry;

fn Square(n: i32) -> i32 {
  return n * n;
}

// --- first.cpp

int First() { return Carbon::Geometry::Square(2); }

// --- second.cpp

int Second() { return Carbon::Geometry::Square(3); }
