// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// clang-format off
//
// -MD also records the installed prelude. Check its phony target so that the
// test is independent of makefile line wrapping and the installation path.
//
// ARGS: clang --carbon-input=math.carbon -- --target=x86_64-unknown-linux-gnu -fsyntax-only -MD -MP -MF - -MT main.o main.cpp
//
// SET-CAPTURE-CONSOLE-OUTPUT
// SET-CHECK-SUBSET
// NOAUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/driver/testdata/clang/carbon_input_system_dependencies.cpp
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/driver/testdata/clang/carbon_input_system_dependencies.cpp

// --- math.carbon

package Math;

fn Zero() -> i32 { return 0; }

// --- main.cpp

int Zero() { return Carbon::Math::Zero(); }

// CHECK:STDOUT: {{.*[/\\]prelude[/\\]}}types.carbon:
// CHECK:STDOUT: math.carbon:
