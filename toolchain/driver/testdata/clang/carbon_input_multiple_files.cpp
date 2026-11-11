// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// clang-format off
//
// Two C++ files are compiled as separate `-cc1` jobs, which both need to run
// in-process so that Carbon inputs are available to them.
//
// ARGS: clang --carbon-input=geometry.carbon -- --target=x86_64-unknown-linux-gnu -fsyntax-only first.cpp second.cpp
//
// SET-CAPTURE-CONSOLE-OUTPUT
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/driver/testdata/clang/carbon_input_multiple_files.cpp
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/driver/testdata/clang/carbon_input_multiple_files.cpp

// --- geometry.carbon

package Geometry;

class Point {
  var x: i32;
  var y: i32;
}

fn ManhattanLength(p: Point*) -> i32 {
  return p->x + p->y;
}

fn Square(n: i32) -> i32 {
  return n * n;
}

// --- first.cpp

int UsePoint(Carbon::Geometry::Point* p) {
  return Carbon::Geometry::ManhattanLength(p);
}

// --- second.cpp

int UseSquare() { return Carbon::Geometry::Square(7); }
