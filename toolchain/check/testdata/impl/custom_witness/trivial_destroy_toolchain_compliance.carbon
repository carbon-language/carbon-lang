// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/none.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/impl/custom_witness/trivial_destroy_toolchain_compliance.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/impl/custom_witness/trivial_destroy_toolchain_compliance.carbon

// --- fail_missing_subobject_destroy.carbon
package Core library "[[@TEST_NAME]]";

interface DestroyImpl {
  fn Op(ref self);
}

constraint Destroy {
  extend require impls DestroyImpl;
}

impl forall [T: type] T as DestroyImpl {
  fn Op(ref self) = "no_op";
}

interface TrivialDestroyImpl {}

constraint TrivialDestroy {
  extend require impls TrivialDestroyImpl;
  require impls Destroy;
}

// CHECK:STDERR:        ╭─┤ fail_missing_subobject_destroy.carbon:[[@LINE+16]]:29
// CHECK:STDERR: ->     │ let X: TrivialDestroyImpl = {};
// CHECK:STDERR:        ·                             ┳━
// CHECK:STDERR:        ·                             ┗━━┫ error: name `Core.SubobjectDestroy` implicitly
// CHECK:STDERR:        ·                                ┃        referenced here, but not found
// CHECK:STDERR:        ·                                ┃        [CoreNameNotFound]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
// CHECK:STDERR:        ╭─┤ fail_missing_subobject_destroy.carbon:[[@LINE+8]]:29
// CHECK:STDERR: ->     │ let X: TrivialDestroyImpl = {};
// CHECK:STDERR:        ·                             ┳━
// CHECK:STDERR:        ·                             ┗━━┫ error: cannot convert type `{}` into type
// CHECK:STDERR:        ·                                ┃        implementing `TrivialDestroyImpl`
// CHECK:STDERR:        ·                                ┃        [ConversionFailureTypeToFacet]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
let X: TrivialDestroyImpl = {};


// --- todo_fail_missing_require_impls_destroy.carbon
package Core library "[[@TEST_NAME]]";

interface SubobjectDestroy {
  fn Op(ref self);
}

// TODO: rename to `Destroy` when `require impls` adds a witness table entry.
interface DestroyImpl {
  // TODO: uncomment when `require impls` adds a witness table entry.
  // require impls SubobjectDestroy;

  // TODO: change `Self` to `partial Self`.
  fn Op(ref self);
}

constraint Destroy {
  extend require impls DestroyImpl;
  require impls SubobjectDestroy;
}

impl forall [T: type] T as DestroyImpl {
  fn Op(ref self) = "no_op";
}

// TODO: rename to `TrivialDestroy` when `require impls` adds a witness table entry.
interface TrivialDestroyImpl {}

// TODO: diagnose missing `require impls Destroy;`.
constraint TrivialDestroy {
  extend require impls TrivialDestroyImpl;
}
