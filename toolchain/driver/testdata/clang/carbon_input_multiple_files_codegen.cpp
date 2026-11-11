// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// clang-format off
//
// Two C++ files are compiled to object files as separate in-process `-cc1`
// jobs, each of which lowers its own copy of the Carbon inputs.
//
// ARGS: clang --carbon-input=geometry.carbon -- --target=x86_64-unknown-linux-gnu -c first.cpp second.cpp
//
// SET-CAPTURE-CONSOLE-OUTPUT
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/driver/testdata/clang/carbon_input_multiple_files_codegen.cpp
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/driver/testdata/clang/carbon_input_multiple_files_codegen.cpp

// --- geometry.carbon

package Geometry;

class Point {
  var x: i32;
  var y: i32;
}

fn ManhattanLength(p: Point, extra: i32 = 0) -> i32 {
  return p.x + p.y + extra;
}

// --- first.cpp

int InitGlobal();
int global_from_first = InitGlobal();

int First(Carbon::Geometry::Point p) {
  return Carbon::Geometry::ManhattanLength(p);
}

// --- second.cpp

int Second(Carbon::Geometry::Point p) {
  return Carbon::Geometry::ManhattanLength(p, 1);
}
