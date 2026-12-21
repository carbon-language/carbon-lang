// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/full.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/operators/overloaded/fail_error_recovery.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/operators/overloaded/fail_error_recovery.carbon

// Each of these should only produce one error, and shouldn't complain that
// `<error>` doesn't implement an operator.

fn F() {
  // CHECK:STDERR:        ╭─┤ fail_error_recovery.carbon:[[@LINE+6]]:3
  // CHECK:STDERR: ->     │   undeclared + 1;
  // CHECK:STDERR:        ·   ━━━━━┳━━━━
  // CHECK:STDERR:        ·        ┗━━┫ error: name `undeclared` not found [NameNotFound]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  undeclared + 1;
}

fn G(n: i32) {
  // CHECK:STDERR:        ╭─┤ fail_error_recovery.carbon:[[@LINE+6]]:7
  // CHECK:STDERR: ->     │   n + undeclared;
  // CHECK:STDERR:        ·       ━━━━━┳━━━━
  // CHECK:STDERR:        ·            ┗━━┫ error: name `undeclared` not found [NameNotFound]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  n + undeclared;
}
