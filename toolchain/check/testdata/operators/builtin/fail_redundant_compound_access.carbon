// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/int.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/operators/builtin/fail_redundant_compound_access.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/operators/builtin/fail_redundant_compound_access.carbon

fn F() -> i32 { return 0; }

fn Main() {
  var a: i32 = 3;
  // CHECK:STDERR:        ╭─┤ fail_redundant_compound_access.carbon:[[@LINE+8]]:7
  // CHECK:STDERR: ->     │   a = a.(a);
  // CHECK:STDERR:        ·       ┳━━━━
  // CHECK:STDERR:        ·       ┗━━┫ error: member name of type `i32` in compound member access is not an
  // CHECK:STDERR:        ·          ┃        instance member or an interface member
  // CHECK:STDERR:        ·          ┃        [CompoundMemberAccessDoesNotUseBase]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  a = a.(a);
  // CHECK:STDERR:        ╭─┤ fail_redundant_compound_access.carbon:[[@LINE+8]]:7
  // CHECK:STDERR: ->     │   a = a.(F)();
  // CHECK:STDERR:        ·       ┳━━━━
  // CHECK:STDERR:        ·       ┗━━┫ error: member name of type `<type of F>` in compound member access is
  // CHECK:STDERR:        ·          ┃        not an instance member or an interface member
  // CHECK:STDERR:        ·          ┃        [CompoundMemberAccessDoesNotUseBase]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  a = a.(F)();
}
