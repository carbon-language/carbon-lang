// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// clang-format off
//
// `Main` package libraries aren't imported by the host unit, so they, and impl
// files, can still be waiting for their own imports when the host's imports
// are ready. They must still be checked before the host.
//
// ARGS: --include-diagnostic-kind clang --carbon-input=fail_a.carbon --carbon-input=fail_b.carbon --carbon-input=fail_c.carbon --carbon-input=c.impl.carbon -- --target=x86_64-unknown-linux-gnu -fsyntax-only main.cpp
//
// SET-CAPTURE-CONSOLE-OUTPUT
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/driver/testdata/clang/fail_carbon_input_main_package_imports.cpp
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/driver/testdata/clang/fail_carbon_input_main_package_imports.cpp

// --- fail_a.carbon

// CHECK:STDERR:        ╭─┤ fail_a.carbon:[[@LINE+7]]:1
// CHECK:STDERR: ->     │ library "a";
// CHECK:STDERR:        · ┳━━━━━━━━━━━
// CHECK:STDERR:        · ┗━━┫ error: library in `Main` package used from C++; add a `package` declaration
// CHECK:STDERR:        ·    ┃        [CppHostImportFromMainPackage]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
library "a";

import library "b";

// --- fail_b.carbon

// CHECK:STDERR:        ╭─┤ fail_b.carbon:[[@LINE+7]]:1
// CHECK:STDERR: ->     │ library "b";
// CHECK:STDERR:        · ┳━━━━━━━━━━━
// CHECK:STDERR:        · ┗━━┫ error: library in `Main` package used from C++; add a `package` declaration
// CHECK:STDERR:        ·    ┃        [CppHostImportFromMainPackage]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
library "b";

// --- fail_c.carbon

// CHECK:STDERR:        ╭─┤ fail_c.carbon:[[@LINE+9]]:1
// CHECK:STDERR: ->     │ library "c";
// CHECK:STDERR:        · ┳━━━━━━━━━━━
// CHECK:STDERR:        · ┗━━┫ error: library in `Main` package used from C++; add a `package` declaration
// CHECK:STDERR:        ·    ┃        [CppHostImportFromMainPackage]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
// CHECK:STDERR: error: compilation of Carbon code failed
// CHECK:STDERR: 1 error generated.
library "c";

fn C() -> i32;

// --- c.impl.carbon

impl library "c";

fn C() -> i32 { return 1; }

// --- main.cpp

int Unused();
