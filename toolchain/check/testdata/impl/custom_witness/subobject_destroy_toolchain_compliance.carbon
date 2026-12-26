// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/none.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/impl/custom_witness/subobject_destroy_toolchain_compliance.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/impl/custom_witness/subobject_destroy_toolchain_compliance.carbon

// --- fail_missing_destroy_impl.carbon
package Core library "[[@TEST_NAME]]";

interface SubobjectDestroy {
  fn Op(ref self);
}

// CHECK:STDERR:        ╭─┤ fail_missing_destroy_impl.carbon:[[@LINE+8]]:27
// CHECK:STDERR: ->     │ let X: SubobjectDestroy = {};
// CHECK:STDERR:        ·                           ┳━
// CHECK:STDERR:        ·                           ┗━━┫ error: name `Core.DestroyImpl` implicitly
// CHECK:STDERR:        ·                              ┃        referenced here, but not found
// CHECK:STDERR:        ·                              ┃        [CoreNameNotFound]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
let X: SubobjectDestroy = {};

// --- todo_fail_prelude_without_trivial_destroy_interface.carbon
package Core library "[[@TEST_NAME]]";

interface SubobjectDestroy {
  fn Op(ref self);
}

// TODO: rename to `Destroy` when `require impls` adds a witness table entry.
interface DestroyImpl {
  fn Op(ref self);
}

impl forall [T: SubobjectDestroy] T as DestroyImpl {
  fn Op(ref self) = "no_op";
}

constraint Destroy {
  extend require impls DestroyImpl;
  require impls SubobjectDestroy;
}

class NoDestroy {}

fn F() {
  // TODO: add diagnostic to communicate that `GetDestroyFormat` can't
  // determine the destroy format because `TrivialDestroy` is missing.
  NoDestroy as SubobjectDestroy;
}
