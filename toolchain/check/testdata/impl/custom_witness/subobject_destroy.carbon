// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/destroy.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/impl/custom_witness/subobject_destroy.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/impl/custom_witness/subobject_destroy.carbon

// Most tests are in `destruction/nontrivial` and `destruction/trivial` because they require integration
// testing.

// --- fail_incomplete_class.carbon
library "[[@TEST_NAME]]";

class Incomplete;

fn Test() {
  // CHECK:STDERR:        ╭─┤ fail_incomplete_class.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   Incomplete as Core.SubobjectDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `Incomplete` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.SubobjectDestroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Incomplete as Core.SubobjectDestroy;
}

// --- fail_symbolic_type.carbon
library "[[@TEST_NAME]]";

fn Test(generic T: type) {
  // CHECK:STDERR:        ╭─┤ fail_symbolic_type.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   T as Core.SubobjectDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `T` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.SubobjectDestroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  T as Core.SubobjectDestroy;
}

// --- fail_associated_entity.carbon
library "[[@TEST_NAME]]";

interface I {
  fn F();
}

alias AssociatedEntityType = typeof(I.F);

fn Test() {
  // CHECK:STDERR:        ╭─┤ fail_associated_entity.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   AssociatedEntityType as Core.SubobjectDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `AssociatedEntityType` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.SubobjectDestroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  AssociatedEntityType as Core.SubobjectDestroy;
}

// --- fail_function_with_self_type.carbon
library "[[@TEST_NAME]]";

interface I { fn F(self); }
impl () as I { fn F(unused self) {} }
alias FunctionTypeWithSelfType = typeof((() as I).F);

fn Test() {
  // CHECK:STDERR:        ╭─┤ fail_function_with_self_type.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   FunctionTypeWithSelfType as Core.SubobjectDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `FunctionTypeWithSelfType` into type
  // CHECK:STDERR:        ·      ┃        implementing `Core.SubobjectDestroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  FunctionTypeWithSelfType as Core.SubobjectDestroy;
}

// --- fail_generic_interface.carbon
library "[[@TEST_NAME]]";

interface GenericInterface(T: type) {}
alias GenericInterfaceType = typeof(GenericInterface);

fn Test() {
  // CHECK:STDERR:        ╭─┤ fail_generic_interface.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   GenericInterfaceType as Core.SubobjectDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `GenericInterfaceType` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.SubobjectDestroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  GenericInterfaceType as Core.SubobjectDestroy;
}

// --- fail_generic_named_constraint.carbon
library "[[@TEST_NAME]]";

constraint GenericClass(T: type) {}
alias GenericNamedConstraintType = typeof(GenericClass);

fn Test() {
  // CHECK:STDERR:        ╭─┤ fail_generic_named_constraint.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   GenericNamedConstraintType as Core.SubobjectDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `GenericNamedConstraintType` into type
  // CHECK:STDERR:        ·      ┃        implementing `Core.SubobjectDestroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  GenericNamedConstraintType as Core.SubobjectDestroy;
}

// --- fail_namespace.carbon
library "[[@TEST_NAME]]";

namespace N;
alias NamespaceType = typeof(N);

fn Test() {
  // CHECK:STDERR:        ╭─┤ fail_namespace.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   NamespaceType as Core.SubobjectDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `NamespaceType` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.SubobjectDestroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  NamespaceType as Core.SubobjectDestroy;
}

// --- fail_parameterised_class.carbon
library "[[@TEST_NAME]]";

class GenericClass(T: type) {}
alias ParameterizedClassType = typeof(GenericClass);

fn Test() {
  // CHECK:STDERR:        ╭─┤ fail_parameterised_class.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   ParameterizedClassType as Core.SubobjectDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `ParameterizedClassType` into type
  // CHECK:STDERR:        ·      ┃        implementing `Core.SubobjectDestroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  ParameterizedClassType as Core.SubobjectDestroy;
}

// --- fail_tuple_access_with_facet_type_first.carbon
library "[[@TEST_NAME]]";

class HasSubobjectDestruction {}

fn Test(generic T: (type, HasSubobjectDestruction)) {
  alias TupleAccessFirst = T.0;
  // CHECK:STDERR:        ╭─┤ fail_tuple_access_with_facet_type_first.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   TupleAccessFirst as Core.SubobjectDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `TupleAccessFirst` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.SubobjectDestroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  TupleAccessFirst as Core.SubobjectDestroy;
}

// --- fail_tuple_access_with_facet_type_second.carbon
library "[[@TEST_NAME]]";

// TODO: add `TupleAccess` to `IsBuiltinWithSubobjectDestruction`.

class HasSubobjectDestruction {}

fn Test(generic T: (HasSubobjectDestruction, type)) {
  alias TupleAccessSecond = T.1;
  // CHECK:STDERR:        ╭─┤ fail_tuple_access_with_facet_type_second.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   TupleAccessSecond as Core.SubobjectDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `TupleAccessSecond` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.SubobjectDestroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  TupleAccessSecond as Core.SubobjectDestroy;
}

// --- fail_unbound_element.carbon
library "[[@TEST_NAME]]";

class HasSubobjectDestruction {}

class C {
  var x: HasSubobjectDestruction;
}

alias UnboundElementType = typeof(C.x);

fn Test() {
  // CHECK:STDERR:        ╭─┤ fail_unbound_element.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   UnboundElementType as Core.SubobjectDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `UnboundElementType` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.SubobjectDestroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  UnboundElementType as Core.SubobjectDestroy;
}

// --- fail_destroy_impl_used_before_definition.carbon
library "[[@TEST_NAME]]";

class C {}

impl C as Core.DestroyImpl;

fn F() {
  C as Core.SubobjectDestroy;
}

// CHECK:STDERR:        ╭─┤ fail_destroy_impl_used_before_definition.carbon:[[@LINE+12]]:1
// CHECK:STDERR: ->     │ impl C as Core.DestroyImpl {}
// CHECK:STDERR:        · ━━━━━━━┳━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·        ┗━━┫ error: missing implementation of Op in impl of interface DestroyImpl
// CHECK:STDERR:        ·           ┃        [ImplMissingFunction]
// CHECK:STDERR:        ┆
// CHECK:STDERR:        ├─┤ min_prelude/parts/destroy.carbon
// CHECK:STDERR:        │   fn Op(ref self);
// CHECK:STDERR:        ·      ─┬
// CHECK:STDERR:        ·       ╰──┤ associated function Op declared here [AssociatedFunctionHere]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
impl C as Core.DestroyImpl {}

// --- todo_fail_impl_witness_detected.carbon
library "[[@TEST_NAME]]";

class C {
  // TODO: diagnose attempts to manually implement `Core.SubobjectDestroy`.
  impl as Core.SubobjectDestroy {
    fn Op(unused self) {}
  }
}

// --- fail_todo_prelude_without_destroy_blanket_impl.carbon
package Core library "[[@TEST_NAME]]";

// `Destroy` is missing its blanket impl, so `GetDestroyFormat` can't
// determine the destroy format for types that should have trivial
// destruction.
//
// TODO: signal that the blanket impl is missing instead of MissingImplForCoreDestroyOp.

interface SubobjectDestroy {
  fn Op(ref self);
}

// TODO: rename to `TrivialDestroy` when `require impls` adds a witness table entry.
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
  // CHECK:STDERR:        ╭─┤ fail_todo_prelude_without_destroy_blanket_impl.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   NoDestroy as SubobjectDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: `inst7200007C` declares a custom implementation for
  // CHECK:STDERR:        ·      ┃        `Core.Destroy`, but doesn't define `Core.Destroy.Op`
  // CHECK:STDERR:        ·      ┃        [MissingImplForCoreDestroyOp]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  NoDestroy as SubobjectDestroy;
}

// --- todo_fail_prelude_without_trivial_destroy_interface.carbon
package Core library "[[@TEST_NAME]]";

// `TrivialDestroy` is missing, so `GetDestroyFormat` can't determine the
// destroy format for types that should have trivial destruction.
//
// TODO: add diagnostic.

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
  NoDestroy as SubobjectDestroy;
}
