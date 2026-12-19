// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/destroy.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/impl/custom_witness/trivial_destroy.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/impl/custom_witness/trivial_destroy.carbon

// Most tests are in `destruction/trivial` because they require integration testing.

// --- fail_incomplete_class.carbon
library "[[@TEST_NAME]]";

class Incomplete;
// CHECK:STDERR:        ╭─┤ fail_incomplete_class.carbon:[[@LINE+8]]:11
// CHECK:STDERR: ->     │ alias A = Incomplete as Core.TrivialDestroy;
// CHECK:STDERR:        ·           ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·           ┗━━┫ error: cannot convert type `Incomplete` into type implementing
// CHECK:STDERR:        ·              ┃        `Core.TrivialDestroy`
// CHECK:STDERR:        ·              ┃        [ConversionFailureTypeToFacet]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
alias A = Incomplete as Core.TrivialDestroy;

// --- fail_symbolic_type.carbon
library "[[@TEST_NAME]]";

fn Test(generic T: type) {
  // CHECK:STDERR:        ╭─┤ fail_symbolic_type.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   T as Core.TrivialDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `T` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.TrivialDestroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  T as Core.TrivialDestroy;
}

// --- todo_fail_impl_witness_detected.carbon
library "[[@TEST_NAME]]";

class C {
  // TODO: diagnose attempts to manually implement `Core.TrivialDestroy`.
  impl as Core.TrivialDestroyImpl {
    fn Op(unused self) {}
  }
}
