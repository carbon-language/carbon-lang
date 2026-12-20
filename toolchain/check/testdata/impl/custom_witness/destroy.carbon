// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/int.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/impl/custom_witness/destroy.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/impl/custom_witness/destroy.carbon

// --- destroy_type.carbon
library "[[@TEST_NAME]]";

fn F() {
  // This looks for a Destroy witness for a TypeType.
  type as Core.Destroy;
}

// --- destroy_facet_type.carbon
library "[[@TEST_NAME]]";

interface Z {}

fn F() {
  // This looks for a Destroy witness for a FacetType.
  (Z & Core.Destroy) as Core.Destroy;
}

// --- destroy_int_literal_type.carbon
library "[[@TEST_NAME]]";

fn F() {
  // This looks for a Destroy witness for an IntLiteralType.
  Core.IntLiteral as Core.Destroy;
}

// --- destroy_int_type.carbon
library "[[@TEST_NAME]]";

fn F() {
  // This looks for a Destroy witness for a class type that adapts IntType, and
  // has a symbolic CompleteTypeWitness.
  Core.Int(32) as Core.Destroy;
}

// --- destroy_symbolic_int_type.carbon
library "[[@TEST_NAME]]";

fn F(generic N: Core.IntLiteral) {
  // This looks for a Destroy witness for a class type that adapts IntType with a
  // symbolic type.
  Core.Int(N) as Core.Destroy;
}

// --- destroy_class_type.carbon
library "[[@TEST_NAME]]";

class C(T: type) {}

fn F() {
  // This looks for a Destroy witness for a class type.
  C({}) as Core.Destroy;
}

// --- fail_destroy_incomplete_class.carbon
library "[[@TEST_NAME]]";

class C(T: type);

fn F() {
  // This looks for a Destroy witness for an incomplete class type.
  // CHECK:STDERR:        ╭─┤ fail_destroy_incomplete_class.carbon:[[@LINE+8]]:9
  // CHECK:STDERR: ->     │   C({}) as Core.Destroy;
  // CHECK:STDERR:        ·         ┳━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·         ┗━━┫ error: cannot convert type `C({})` into type implementing
  // CHECK:STDERR:        ·            ┃        `Core.Destroy`
  // CHECK:STDERR:        ·            ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  C({}) as Core.Destroy;
}

// --- generic_destroy.carbon
library "[[@TEST_NAME]]";

// Constructing this type constructs a FacetValue containing a custom witness
// for Destroy that references a generated function `Destroy.Op`. If multiple
// functions are generated, they result in different `C` types.
class C(T: Core.Destroy) { adapt (); }

fn F() -> C(()) {
  return () as C(());
}

// --- generic_destroy_2.carbon
library "[[@TEST_NAME]]";

// Same as in generic_destroy.carbon. Allows us to import different witnesses
// for Core.Destroy and ensure they are all deduplicated.
class D(T: Core.Destroy) { adapt (); }

fn G() -> D(()) {
  return () as D(());
}

// --- imported_custom_witness_then_local_custom_witness_share_op_function.carbon
library "[[@TEST_NAME]]";

import library "generic_destroy";

fn H() {
  // Imports a witness of `() as Core.Destroy` for `C` from the call to `F()`.
  F();
  // Locally constructs a witness of `() as Core.Destroy` for `C` for the local
  // variable. And uses the imported witness for the return of `F`.
  //
  // The witnesses must use the same `Destroy.Op` function for the assignment
  // to work, as otherwise they are different types.
  let _: C(()) = F();
}

// --- local_custom_witness_then_imported_custom_witness_share_op_function.carbon
library "[[@TEST_NAME]]";

import library "generic_destroy";

fn H() {
  // Locally constructs a witness of `() as Core.Destroy` for `C` for the local
  // variable.
  var _: C(()) = () as C(());
  // Imports a witness of `() as Core.Destroy` for `C` from the call to `F()`.
  // And uses the local witness for the local variable.
  //
  // The witnesses must use the same `Destroy.Op` function for the assignment
  // to work, as otherwise they are different types.
  let _: C(()) = F();
}

// --- two_imported_custom_witnesses_share_op_function.carbon
library "[[@TEST_NAME]]";

import library "generic_destroy";
import library "generic_destroy_2";

// Verifies that we have the same facet value, and the same custom witness for
// Core.Destroy in both C(T) and D(T).
fn TestSameFacetValue[T: Core.Destroy](_: C(T), _: D(T)) {}

fn H() {
  // Imports a witness of `() as Core.Destroy` for `C` from the call to `F()`,
  // and for `D` from the call the `G()`. These each come from a different
  // library but they should be the same witness built on the canonical
  // `Core.Destroy.Op` generated function.
  TestSameFacetValue(F(), G());
}

// --- fail_tuple_destroy_used_before_element_destroy_impl_defined.carbon
library "[[@TEST_NAME]]";

class Element {}

impl Element as Core.DestroyImpl;

alias Tuple = (Element,);

fn F() {
  // TODO: remove ConversionFailureTypeToFacet error, or make it a note.
  // CHECK:STDERR:        ╭─┤ fail_tuple_destroy_used_before_element_destroy_impl_defined.carbon:[[@LINE+15]]:3
  // CHECK:STDERR: ->     │   Tuple as Core.Destroy;
  // CHECK:STDERR:        ·   ━━━━━━━━━━┳━━━━━━━━━━
  // CHECK:STDERR:        ·             ┗━━┫ error: accessing member from impl before it has a defined value
  // CHECK:STDERR:        ·                ┃        [ImplAccessMemberBeforeSet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  // CHECK:STDERR:        ╭─┤ fail_tuple_destroy_used_before_element_destroy_impl_defined.carbon:[[@LINE+8]]:9
  // CHECK:STDERR: ->     │   Tuple as Core.Destroy;
  // CHECK:STDERR:        ·         ┳━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·         ┗━━┫ error: cannot convert type `(Element,)` into type implementing
  // CHECK:STDERR:        ·            ┃        `Core.Destroy`
  // CHECK:STDERR:        ·            ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Tuple as Core.Destroy;
}

impl Element as Core.DestroyImpl {
  fn Op(unused ref self) {}
}

// --- fail_class_destroy_used_before_element_destroy_impl_defined.carbon
library "[[@TEST_NAME]]";

class Member {}

impl Member as Core.DestroyImpl;

class Class {
  var member: Member;
}

fn F() {
  // TODO: remove ConversionFailureTypeToFacet error, or make it a note.
  // the error, so `D`'s fields aren't checked again.
  // CHECK:STDERR:        ╭─┤ fail_class_destroy_used_before_element_destroy_impl_defined.carbon:[[@LINE+15]]:3
  // CHECK:STDERR: ->     │   Class as Core.Destroy;
  // CHECK:STDERR:        ·   ━━━━━━━━━━┳━━━━━━━━━━
  // CHECK:STDERR:        ·             ┗━━┫ error: accessing member from impl before it has a defined value
  // CHECK:STDERR:        ·                ┃        [ImplAccessMemberBeforeSet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  // CHECK:STDERR:        ╭─┤ fail_class_destroy_used_before_element_destroy_impl_defined.carbon:[[@LINE+8]]:9
  // CHECK:STDERR: ->     │   Class as Core.Destroy;
  // CHECK:STDERR:        ·         ┳━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·         ┗━━┫ error: cannot convert type `Class` into type implementing
  // CHECK:STDERR:        ·            ┃        `Core.Destroy`
  // CHECK:STDERR:        ·            ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Class as Core.Destroy;
}

impl Member as Core.DestroyImpl {
  fn Op(unused ref self) {}
}

// --- fail_destroy_impl_missing_op.carbon
library "[[@TEST_NAME]]";

class C {
  // CHECK:STDERR:        ╭─┤ fail_destroy_impl_missing_op.carbon:[[@LINE+12]]:3
  // CHECK:STDERR: ->     │   impl as Core.DestroyImpl {}
  // CHECK:STDERR:        ·   ━━━━━┳━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·        ┗━━┫ error: missing implementation of Op in impl of interface DestroyImpl
  // CHECK:STDERR:        ·           ┃        [ImplMissingFunction]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        ├─┤ min_prelude/parts/destroy.carbon
  // CHECK:STDERR:        │   fn Op(ref self);
  // CHECK:STDERR:        ·      ─┬
  // CHECK:STDERR:        ·       ╰──┤ associated function Op declared here [AssociatedFunctionHere]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  impl as Core.DestroyImpl {}
}

fn CheckTypeImplsDestroy(unused T: Core.Destroy) {}

fn F() {
  // CHECK:STDERR:        ╭─┤ fail_destroy_impl_missing_op.carbon:[[@LINE+13]]:25
  // CHECK:STDERR:        │ fn CheckTypeImplsDestroy(unused T: Core.Destroy) {}
  // CHECK:STDERR:        ·                                 ───────┬───────
  // CHECK:STDERR:        ·                                        ╰──┤ initializing function parameter
  // CHECK:STDERR:        ·                                           │ [InCallToFunctionParam]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   CheckTypeImplsDestroy((C,));
  // CHECK:STDERR:        ·                         ┳━━━
  // CHECK:STDERR:        ·                         ┗━━┫ error: cannot convert type `(C,)` into type
  // CHECK:STDERR:        ·                            ┃        implementing `Core.Destroy`
  // CHECK:STDERR:        ·                            ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  CheckTypeImplsDestroy((C,));
}

// --- fail_todo_prelude_without_destroy_impl.carbon
// A `Core` library with `SubobjectDestroy` and `DestroyImpl`, but no impl of
// `DestroyImpl`. Its name starts with `prelude` so that it doesn't import the
// prelude.
package Core library "[[@TEST_NAME]]";

interface SubobjectDestroy {
  fn Op(ref self);
}

interface DestroyImpl {
  fn Op(ref self);
}

class C {}

fn F() {
  // CHECK:STDERR:        ╭─┤ fail_todo_prelude_without_destroy_impl.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   (C,) as SubobjectDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: `inst66000052` declares a custom implementation for
  // CHECK:STDERR:        ·      ┃        `Core.Destroy`, but doesn't define `Core.Destroy.Op`
  // CHECK:STDERR:        ·      ┃        [MissingImplForCoreDestroyOp]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  (C,) as SubobjectDestroy;
}
