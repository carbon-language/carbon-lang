// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/int.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/operators/builtin/fail_assignment_to_error.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/operators/builtin/fail_assignment_to_error.carbon

fn Main() {
  // CHECK:STDERR:        ╭─┤ fail_assignment_to_error.carbon:[[@LINE+6]]:3
  // CHECK:STDERR: ->     │   undeclared = 42;
  // CHECK:STDERR:        ·   ━━━━━┳━━━━
  // CHECK:STDERR:        ·        ┗━━┫ error: name `undeclared` not found [NameNotFound]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  undeclared = 42;
  // CHECK:STDERR:        ╭─┤ fail_assignment_to_error.carbon:[[@LINE+6]]:4
  // CHECK:STDERR: ->     │   *also_undeclared = 42;
  // CHECK:STDERR:        ·    ━━━━━━━┳━━━━━━━
  // CHECK:STDERR:        ·           ┗━━┫ error: name `also_undeclared` not found [NameNotFound]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  *also_undeclared = 42;
}
