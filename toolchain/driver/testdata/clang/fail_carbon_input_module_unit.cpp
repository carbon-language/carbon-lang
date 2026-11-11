// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// clang-format off
//
// ARGS: clang --carbon-input=geometry.carbon -- --target=x86_64-unknown-linux-gnu -std=c++20 -fsyntax-only -fno-caret-diagnostics fail_named.cpp fail_global_fragment.cpp fail_directives_before_module.cpp fail_spliced.cpp -x c++-user-header fail_header_unit.h -x c++ fail_late_module.cpp
//
// SET-CAPTURE-CONSOLE-OUTPUT
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/driver/testdata/clang/fail_carbon_input_module_unit.cpp
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/driver/testdata/clang/fail_carbon_input_module_unit.cpp

// --- geometry.carbon

package Geometry;

fn Square(n: i32) -> i32 {
  return n * n;
}

// --- fail_named.cpp

// A comment before the module declaration.
export module M;

export int UseSquare() { return Carbon::Geometry::Square(7); }

// --- fail_global_fragment.cpp

module;

export module N;

export int UseSquare() { return Carbon::Geometry::Square(7); }

// --- fail_directives_before_module.cpp

#pragma clang diagnostic push
#line 10 "fail_directives_before_module.cpp"
#
export module AfterDirectives;

// --- fail_spliced.cpp

ex\
port mo\
dule Spliced;

// --- fail_header_unit.h

inline int InHeader() { return Carbon::Geometry::Square(3); }

// --- fail_late_module.cpp

// A misplaced module declaration after another declaration isn't rejected up
// front as a module unit, and is diagnosed by Clang during parsing.
int before_module;
// CHECK:STDERR: error: Carbon inputs are not supported when compiling a C++ module or header unit
// CHECK:STDERR: error: Carbon inputs are not supported when compiling a C++ module or header unit
// CHECK:STDERR: error: Carbon inputs are not supported when compiling a C++ module or header unit
// CHECK:STDERR: error: Carbon inputs are not supported when compiling a C++ module or header unit
// CHECK:STDERR: error: Carbon inputs are not supported when compiling a C++ module or header unit
// CHECK:STDERR: fail_late_module.cpp:[[@LINE+3]]:8: error: module declaration must not come from an #include directive
// CHECK:STDERR: fail_late_module.cpp:[[@LINE+2]]:8: error: module declaration must occur at the start of the translation unit
// CHECK:STDERR: <carbon hosted preamble>:1:1: note: add 'module;' to the start of the file to introduce a global module fragment
export module Late;
