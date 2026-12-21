// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/int.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/operators/builtin/fail_assignment_to_non_assignable.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/operators/builtin/fail_assignment_to_non_assignable.carbon

fn F() -> i32;

fn Main() {
  // CHECK:STDERR:        ╭─┤ fail_assignment_to_non_assignable.carbon:[[@LINE+6]]:3
  // CHECK:STDERR: ->     │   1 = 2;
  // CHECK:STDERR:        ·   ┳
  // CHECK:STDERR:        ·   ┗━━┫ error: expression is not assignable [AssignmentToNonAssignable]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  1 = 2;
  // CHECK:STDERR:        ╭─┤ fail_assignment_to_non_assignable.carbon:[[@LINE+6]]:3
  // CHECK:STDERR: ->     │   F() = 1;
  // CHECK:STDERR:        ·   ━┳━
  // CHECK:STDERR:        ·    ┗━━┫ error: expression is not assignable [AssignmentToNonAssignable]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  F() = 1;
  // CHECK:STDERR:        ╭─┤ fail_assignment_to_non_assignable.carbon:[[@LINE+6]]:3
  // CHECK:STDERR: ->     │   (1, 2) = (3, 4);
  // CHECK:STDERR:        ·   ━━━┳━━
  // CHECK:STDERR:        ·      ┗━━┫ error: expression is not assignable [AssignmentToNonAssignable]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  (1, 2) = (3, 4);
  var n: i32 = 0;
  // CHECK:STDERR:        ╭─┤ fail_assignment_to_non_assignable.carbon:[[@LINE+6]]:3
  // CHECK:STDERR: ->     │   (n, n) = (1, 2);
  // CHECK:STDERR:        ·   ━━━┳━━
  // CHECK:STDERR:        ·      ┗━━┫ error: expression is not assignable [AssignmentToNonAssignable]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  (n, n) = (1, 2);
  // CHECK:STDERR:        ╭─┤ fail_assignment_to_non_assignable.carbon:[[@LINE+6]]:3
  // CHECK:STDERR: ->     │   i32 = i32*;
  // CHECK:STDERR:        ·   ━┳━
  // CHECK:STDERR:        ·    ┗━━┫ error: expression is not assignable [AssignmentToNonAssignable]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  i32 = i32*;
  // CHECK:STDERR:        ╭─┤ fail_assignment_to_non_assignable.carbon:[[@LINE+6]]:3
  // CHECK:STDERR: ->     │   {.x = 1, .y = 2} = {.x = 3, .y = 4};
  // CHECK:STDERR:        ·   ━━━━━━━━┳━━━━━━━
  // CHECK:STDERR:        ·           ┗━━┫ error: expression is not assignable [AssignmentToNonAssignable]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  {.x = 1, .y = 2} = {.x = 3, .y = 4};
  // CHECK:STDERR:        ╭─┤ fail_assignment_to_non_assignable.carbon:[[@LINE+7]]:3
  // CHECK:STDERR: ->     │   (if true then 1 else 2) = 3;
  // CHECK:STDERR:        ·   ━━━━━━━━━━━┳━━━━━━━━━━━
  // CHECK:STDERR:        ·              ┗━━┫ error: expression is not assignable
  // CHECK:STDERR:        ·                 ┃        [AssignmentToNonAssignable]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  (if true then 1 else 2) = 3;

  // Under #911, if expressions are never reference expressions.
  var a: i32;
  // CHECK:STDERR:        ╭─┤ fail_assignment_to_non_assignable.carbon:[[@LINE+7]]:3
  // CHECK:STDERR: ->     │   (if true then a else a) = 10;
  // CHECK:STDERR:        ·   ━━━━━━━━━━━┳━━━━━━━━━━━
  // CHECK:STDERR:        ·              ┗━━┫ error: expression is not assignable
  // CHECK:STDERR:        ·                 ┃        [AssignmentToNonAssignable]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  (if true then a else a) = 10;
}
