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

// Most tests are in `destruction/nontrivial` and `destruction/trivial` because they require integration
// testing.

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

// --- fail_incomplete_class.carbon
library "[[@TEST_NAME]]";

class Incomplete;

fn Test() {
  // CHECK:STDERR:        ╭─┤ fail_incomplete_class.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   Incomplete as Core.Destroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `Incomplete` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.Destroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Incomplete as Core.Destroy;
}

// --- fail_symbolic_type.carbon
library "[[@TEST_NAME]]";

fn Test(generic T: type) {
  // CHECK:STDERR:        ╭─┤ fail_symbolic_type.carbon:[[@LINE+7]]:3
  // CHECK:STDERR: ->     │   T as Core.Destroy;
  // CHECK:STDERR:        ·   ━━━━━┳━━━━━━━━━━━
  // CHECK:STDERR:        ·        ┗━━┫ error: cannot convert type `T` into type implementing `Core.Destroy`
  // CHECK:STDERR:        ·           ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  T as Core.Destroy;
}

// --- fail_associated_entity.carbon
library "[[@TEST_NAME]]";

interface I {
  fn F();
}

alias AssociatedEntityType = typeof(I.F);

fn Test() {
  // CHECK:STDERR:        ╭─┤ fail_associated_entity.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   AssociatedEntityType as Core.Destroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `AssociatedEntityType` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.Destroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  AssociatedEntityType as Core.Destroy;
}

// --- fail_function_with_self_type.carbon
library "[[@TEST_NAME]]";

interface I { fn F(self); }
impl () as I { fn F(unused self) {} }
alias FunctionTypeWithSelfType = typeof((() as I).F);

fn Test() {
  // CHECK:STDERR:        ╭─┤ fail_function_with_self_type.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   FunctionTypeWithSelfType as Core.Destroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `FunctionTypeWithSelfType` into type
  // CHECK:STDERR:        ·      ┃        implementing `Core.Destroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  FunctionTypeWithSelfType as Core.Destroy;
}

// --- fail_generic_interface.carbon
library "[[@TEST_NAME]]";

interface GenericInterface(T: type) {}
alias GenericInterfaceType = typeof(GenericInterface);

fn Test() {
  // CHECK:STDERR:        ╭─┤ fail_generic_interface.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   GenericInterfaceType as Core.Destroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `GenericInterfaceType` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.Destroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  GenericInterfaceType as Core.Destroy;
}

// --- fail_generic_named_constraint.carbon
library "[[@TEST_NAME]]";

constraint GenericClass(T: type) {}
alias GenericNamedConstraintType = typeof(GenericClass);

fn Test() {
  // CHECK:STDERR:        ╭─┤ fail_generic_named_constraint.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   GenericNamedConstraintType as Core.Destroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `GenericNamedConstraintType` into type
  // CHECK:STDERR:        ·      ┃        implementing `Core.Destroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  GenericNamedConstraintType as Core.Destroy;
}

// --- fail_namespace.carbon
library "[[@TEST_NAME]]";

namespace N;
alias NamespaceType = typeof(N);

fn Test() {
  // CHECK:STDERR:        ╭─┤ fail_namespace.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   NamespaceType as Core.Destroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `NamespaceType` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.Destroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  NamespaceType as Core.Destroy;
}

// --- fail_parameterised_class.carbon
library "[[@TEST_NAME]]";

class GenericClass(T: type) {}
alias ParameterizedClassType = typeof(GenericClass);

fn Test() {
  // CHECK:STDERR:        ╭─┤ fail_parameterised_class.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   ParameterizedClassType as Core.Destroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `ParameterizedClassType` into type
  // CHECK:STDERR:        ·      ┃        implementing `Core.Destroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  ParameterizedClassType as Core.Destroy;
}

// --- fail_tuple_access_with_facet_type_first.carbon
library "[[@TEST_NAME]]";

class HasTrivialDestruction {}

fn Test(generic T: (type, HasTrivialDestruction)) {
  alias TupleAccessFirst = T.0;
  // CHECK:STDERR:        ╭─┤ fail_tuple_access_with_facet_type_first.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   TupleAccessFirst as Core.Destroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `TupleAccessFirst` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.Destroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  TupleAccessFirst as Core.Destroy;
}

// --- fail_tuple_access_with_facet_type_second.carbon
library "[[@TEST_NAME]]";

class HasTrivialDestruction {}

fn Test(generic T: (HasTrivialDestruction, type)) {
  alias TupleAccessSecond = T.1;
  // CHECK:STDERR:        ╭─┤ fail_tuple_access_with_facet_type_second.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   TupleAccessSecond as Core.Destroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `TupleAccessSecond` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.Destroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  TupleAccessSecond as Core.Destroy;
}

// --- fail_unbound_element.carbon
library "[[@TEST_NAME]]";

class HasTrivialDestruction {}

class C {
  var x: HasTrivialDestruction;
}

alias UnboundElementType = typeof(C.x);

fn Test() {
  // CHECK:STDERR:        ╭─┤ fail_unbound_element.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   UnboundElementType as Core.Destroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `UnboundElementType` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.Destroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  UnboundElementType as Core.Destroy;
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
  // CHECK:STDERR:        ╭─┤ fail_tuple_destroy_used_before_element_destroy_impl_defined.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   Tuple as Core.Destroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `(Element,)` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.Destroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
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
  // CHECK:STDERR:        ╭─┤ fail_class_destroy_used_before_element_destroy_impl_defined.carbon:[[@LINE+14]]:3
  // CHECK:STDERR: ->     │   Class as Core.Destroy;
  // CHECK:STDERR:        ·   ━━━━━━━━━━┳━━━━━━━━━━
  // CHECK:STDERR:        ·             ┗━━┫ error: accessing member from impl before it has a defined value
  // CHECK:STDERR:        ·                ┃        [ImplAccessMemberBeforeSet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  // CHECK:STDERR:        ╭─┤ fail_class_destroy_used_before_element_destroy_impl_defined.carbon:[[@LINE+7]]:3
  // CHECK:STDERR: ->     │   Class as Core.Destroy;
  // CHECK:STDERR:        ·   ━┳━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·    ┗━━┫ error: cannot convert type `Class` into type implementing `Core.Destroy`
  // CHECK:STDERR:        ·       ┃        [ConversionFailureTypeToFacet]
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

// --- fail_todo_prelude_without_destroy_blanket_impl.carbon
package Core library "[[@TEST_NAME]]";

// TODO: add diagnostic to communicate that `GetDestroyFormat` can't
// determine the destroy format because there isn't a blanket impl for
// `Destroy`.

interface SubobjectDestroy {
  fn Op(ref self);
}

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
  // CHECK:STDERR:        ·   ┗━━┫ error: `inst6100007C` declares a custom implementation for
  // CHECK:STDERR:        ·      ┃        `Core.Destroy`, but doesn't define `Core.Destroy.Op`
  // CHECK:STDERR:        ·      ┃        [MissingImplForCoreDestroyOp]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  // CHECK:STDERR:        ╭─┤ fail_todo_prelude_without_destroy_blanket_impl.carbon:[[@LINE+7]]:3
  // CHECK:STDERR: ->     │   NoDestroy as Destroy;
  // CHECK:STDERR:        ·   ━━┳━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·     ┗━━┫ error: cannot convert type `NoDestroy` into type implementing `Destroy`
  // CHECK:STDERR:        ·        ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╭─┤ fail_todo_prelude_without_destroy_impl.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   (C,) as SubobjectDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: `inst66000052` declares a custom implementation for
  // CHECK:STDERR:        ·      ┃        `Core.Destroy`, but doesn't define `Core.Destroy.Op`
  // CHECK:STDERR:        ·      ┃        [MissingImplForCoreDestroyOp]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  NoDestroy as Destroy;
}

// --- todo_fail_prelude_without_trivial_destroy_interface.carbon
package Core library "[[@TEST_NAME]]";

// TODO: add diagnostic to communicate that `GetDestroyFormat` can't
// determine the destroy format because `TrivialDestroy` is missing.

interface SubobjectDestroy {
  fn Op(ref self);
}

// TODO: rename to `TrivialDestroy` when `require impls` adds a witness table entry.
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
  NoDestroy as Destroy;
}
