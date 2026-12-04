// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// clang-format off
//
// Both Carbon libraries are dependencies of the C++ object. Clang handles
// escaping and phony targets for them just as it does for included headers.
//
// ARGS: clang --carbon-input=math#ops.carbon --carbon-input=types.carbon -- --target=x86_64-unknown-linux-gnu -fsyntax-only -MMD -MP -MF - -MT main.o main.cpp
//
// SET-CAPTURE-CONSOLE-OUTPUT
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/driver/testdata/clang/carbon_input_dependencies.cpp
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/driver/testdata/clang/carbon_input_dependencies.cpp
// CHECK:STDOUT: main.o: main.cpp header.h math\#ops.carbon types.carbon

// --- types.carbon

package Types;

fn Zero() -> i32 { return 0; }

// --- math#ops.carbon

package Math;

import Types;

fn Identity(n: i32) -> i32 { return n + Types.Zero(); }

// --- header.h
// CHECK:STDOUT: header.h:
// CHECK:STDOUT: math\#ops.carbon:
// CHECK:STDOUT: types.carbon:

#define VALUE 42

// --- main.cpp

#include "header.h"
int UseIdentity() { return Carbon::Math::Identity(VALUE); }
