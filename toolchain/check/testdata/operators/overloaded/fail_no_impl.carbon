// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/full.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/operators/overloaded/fail_no_impl.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/operators/overloaded/fail_no_impl.carbon

package User;

class C {};

fn TestUnary(a: C) -> C {
  // CHECK:STDERR:        ╭─┤ fail_no_impl.carbon:[[@LINE+8]]:10
  // CHECK:STDERR: ->     │   return -a;
  // CHECK:STDERR:        ·          ┳━
  // CHECK:STDERR:        ·          ┗━━┫ error: cannot access member of interface `Core.Negate` in type `C`
  // CHECK:STDERR:        ·             ┃        that does not implement that interface
  // CHECK:STDERR:        ·             ┃        [MissingImplInMemberAccess]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  return -a;
}

fn TestBinary(a: C, b: C) -> C {
  // CHECK:STDERR:        ╭─┤ fail_no_impl.carbon:[[@LINE+8]]:10
  // CHECK:STDERR: ->     │   return a + b;
  // CHECK:STDERR:        ·          ┳━━━━
  // CHECK:STDERR:        ·          ┗━━┫ error: cannot access member of interface `Core.AddWith(C)` in type
  // CHECK:STDERR:        ·             ┃        `C` that does not implement that interface
  // CHECK:STDERR:        ·             ┃        [MissingImplInMemberAccess]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  return a + b;
}

fn TestRef(b: C) {
  var a: C = {};
  // CHECK:STDERR:        ╭─┤ fail_no_impl.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   a += b;
  // CHECK:STDERR:        ·   ┳━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot access member of interface `Core.AddAssignWith(C)` in type
  // CHECK:STDERR:        ·      ┃        `C` that does not implement that interface
  // CHECK:STDERR:        ·      ┃        [MissingImplInMemberAccess]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  a += b;
  // CHECK:STDERR:        ╭─┤ fail_no_impl.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   ++a;
  // CHECK:STDERR:        ·   ┳━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot access member of interface `Core.Inc` in type `C` that does
  // CHECK:STDERR:        ·      ┃        not implement that interface
  // CHECK:STDERR:        ·      ┃        [MissingImplInMemberAccess]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  ++a;
}
