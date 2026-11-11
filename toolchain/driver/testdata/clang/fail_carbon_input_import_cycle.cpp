// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// clang-format off
//
// Cycle diagnostics are reported on the cyclic Carbon inputs, not on the
// synthetic host unit.
//
// ARGS: --include-diagnostic-kind clang --carbon-input=fail_a.carbon --carbon-input=fail_b.carbon -- --target=x86_64-unknown-linux-gnu -fsyntax-only main.cpp
//
// SET-CAPTURE-CONSOLE-OUTPUT
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/driver/testdata/clang/fail_carbon_input_import_cycle.cpp
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/driver/testdata/clang/fail_carbon_input_import_cycle.cpp

// --- fail_a.carbon

package A;

// CHECK:STDERR:        ╭─┤ fail_a.carbon:[[@LINE+7]]:1
// CHECK:STDERR: ->     │ import B;
// CHECK:STDERR:        · ━┳━━━━━━━
// CHECK:STDERR:        ·  ┗━━┫ error: import cannot be used due to a cycle; cycle must be fixed to import
// CHECK:STDERR:        ·     ┃        [ImportCycleDetected]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
import B;

fn FromA() -> i32 { return 1; }

// --- fail_b.carbon

package B;

// CHECK:STDERR:        ╭─┤ fail_b.carbon:[[@LINE+9]]:1
// CHECK:STDERR: ->     │ import A;
// CHECK:STDERR:        · ━┳━━━━━━━
// CHECK:STDERR:        ·  ┗━━┫ error: import cannot be used due to a cycle; cycle must be fixed to import
// CHECK:STDERR:        ·     ┃        [ImportCycleDetected]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
// CHECK:STDERR: error: compilation of Carbon code failed
// CHECK:STDERR: 1 error generated.
import A;

fn FromB() -> i32 { return 2; }

// --- main.cpp

int UseA() { return Carbon::A::FromA(); }
