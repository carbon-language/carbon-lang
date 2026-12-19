// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/full.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/operators/builtin/fail_unimplemented_op.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/operators/builtin/fail_unimplemented_op.carbon

fn Main() -> i32 {
  // CHECK:STDERR:        ╭─┤ fail_unimplemented_op.carbon:[[@LINE+9]]:10
  // CHECK:STDERR: ->     │   return {} + 34;
  // CHECK:STDERR:        ·          ┳━━━━━━
  // CHECK:STDERR:        ·          ┗━━┫ error: cannot access member of interface
  // CHECK:STDERR:        ·             ┃        `Core.AddWith(Core.IntLiteral)` in type `{}` that does not
  // CHECK:STDERR:        ·             ┃        implement that interface
  // CHECK:STDERR:        ·             ┃        [MissingImplInMemberAccess]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  return {} + 34;
}
