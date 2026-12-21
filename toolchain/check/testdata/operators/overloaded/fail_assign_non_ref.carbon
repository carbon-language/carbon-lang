// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/full.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/operators/overloaded/fail_assign_non_ref.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/operators/overloaded/fail_assign_non_ref.carbon

package User;

class C {};

impl C as Core.Inc {
  fn Op(ref self: C);
}
impl C as Core.AddAssignWith(C) {
  fn Op(ref self: C, other: C);
}

fn TestIncNonRef(a: C) {
  // CHECK:STDERR:        ╭─┤ fail_assign_non_ref.carbon:[[@LINE+11]]:5
  // CHECK:STDERR:        │   fn Op(ref self: C);
  // CHECK:STDERR:        ·         ─────┬─────
  // CHECK:STDERR:        ·              ╰──┤ initializing function parameter [InCallToFunctionParam]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   ++a;
  // CHECK:STDERR:        ·     ┳
  // CHECK:STDERR:        ·     ┗━━┫ error: value expression passed to reference parameter
  // CHECK:STDERR:        ·        ┃        [ValueForRefParam]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  ++a;
}

fn TestAddAssignNonRef(a: C, b: C) {
  // CHECK:STDERR:        ╭─┤ fail_assign_non_ref.carbon:[[@LINE+10]]:3
  // CHECK:STDERR:        │   fn Op(ref self: C, other: C);
  // CHECK:STDERR:        ·         ─────┬─────
  // CHECK:STDERR:        ·              ╰──┤ initializing function parameter [InCallToFunctionParam]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   a += b;
  // CHECK:STDERR:        ·   ┳
  // CHECK:STDERR:        ·   ┗━━┫ error: value expression passed to reference parameter [ValueForRefParam]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  a += b;
}
