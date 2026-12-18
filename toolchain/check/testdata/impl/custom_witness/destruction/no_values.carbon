// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/destroy.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/impl/custom_witness/destruction/no_values.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/impl/custom_witness/destruction/no_values.carbon

// --- fail_incomplete.carbon
library "[[@TEST_NAME]]";

interface I {
  fn F();
}

alias AssociatedEntityType = typeof(I.F);
fn MakeAssociatedEntityType() -> AssociatedEntityType;
fn Consume(_: AssociatedEntityType);

fn Test() {
  // CHECK:STDERR:        ╭─┤ fail_incomplete.carbon:[[@LINE+14]]:11
  // CHECK:STDERR: ->     │   Consume(MakeAssociatedEntityType());
  // CHECK:STDERR:        ·           ┳━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·           ┗━━┫ error: cannot convert type `<associated entity in I>` into type
  // CHECK:STDERR:        ·              ┃        implementing `Core.Destroy`
  // CHECK:STDERR:        ·              ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        ├─┤ min_prelude/parts/destroy.carbon
  // CHECK:STDERR:        │ fn SelfDestruct[T: Destroy](ref t: T) {
  // CHECK:STDERR:        ·    ──────┬─────
  // CHECK:STDERR:        ·          ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·             │ [DeductionGenericHere]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Consume(MakeAssociatedEntityType());
}
