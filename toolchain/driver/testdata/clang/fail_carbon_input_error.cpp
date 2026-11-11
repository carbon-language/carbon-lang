// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// clang-format off
//
// ARGS: clang --carbon-input=fail_broken.carbon -- --target=x86_64-unknown-linux-gnu -fsyntax-only main.cpp
//
// SET-CAPTURE-CONSOLE-OUTPUT
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/driver/testdata/clang/fail_carbon_input_error.cpp
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/driver/testdata/clang/fail_carbon_input_error.cpp

// --- fail_broken.carbon

package Broken;

// CHECK:STDERR:        ╭─┤ fail_broken.carbon:[[@LINE+11]]:17
// CHECK:STDERR: ->     │ fn F() -> i32 { return "not an int"; }
// CHECK:STDERR:        ·                 ┳━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                 ┗━━┫ error: cannot implicitly convert expression of type `str`
// CHECK:STDERR:        ·                 │  ┃        to `i32`
// CHECK:STDERR:        ·                 ╰────┤ type `str` does not implement interface
// CHECK:STDERR:        ·                      │ `Core.ImplicitAs(i32)`
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
// CHECK:STDERR: error: compilation of Carbon code failed
// CHECK:STDERR: 1 error generated.
fn F() -> i32 { return "not an int"; }

// --- main.cpp

int G() { return Carbon::Broken::F(); }
