// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/none.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/impl/custom_witness/destroy_toolchain_compliance.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/impl/custom_witness/destroy_toolchain_compliance.carbon

// This file tests that the toolchain checks `Core.Destroy` misimplementations.
// All splits in this file define something that's in the `Core` package, which
// requires the `none.carbon` prelude.

// --- fail_todo_prelude_without_destroy_blanket_impl.carbon
package Core library "[[@TEST_NAME]]";

interface SubobjectDestroy {
  fn Op(ref self);
}

// TODO: add diagnostic to communicate that `GetDestroyFormat` can't
// determine the destroy format because there isn't a blanket impl for
// `Destroy`.
// TODO: rename to `Destroy` when `require impls` adds a witness table entry.
interface DestroyImpl {
  fn Op(ref self);
}

constraint Destroy {
  extend require impls DestroyImpl;
  require impls SubobjectDestroy;
}

// TODO: rename to `TrivialDestroy` when `require impls` adds a witness table entry.
interface TrivialDestroyImpl {}

constraint TrivialDestroy {
  extend require impls TrivialDestroyImpl;
  require impls Destroy;
}

class NoDestroy {}

fn F() {
  // CHECK:STDERR:        ╭─┤ fail_todo_prelude_without_destroy_blanket_impl.carbon:[[@LINE+15]]:3
  // CHECK:STDERR: ->     │   NoDestroy as Destroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: `inst5000007C` declares a custom implementation for
  // CHECK:STDERR:        ·      ┃        `Core.Destroy`, but doesn't define `Core.Destroy.Op`
  // CHECK:STDERR:        ·      ┃        [MissingImplForCoreDestroyOp]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  // CHECK:STDERR:        ╭─┤ fail_todo_prelude_without_destroy_blanket_impl.carbon:[[@LINE+7]]:3
  // CHECK:STDERR: ->     │   NoDestroy as Destroy;
  // CHECK:STDERR:        ·   ━━┳━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·     ┗━━┫ error: cannot convert type `NoDestroy` into type implementing `Destroy`
  // CHECK:STDERR:        ·        ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  NoDestroy as Destroy;
}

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
  NoDestroy as Destroy;
}
