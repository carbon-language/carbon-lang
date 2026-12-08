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

// --- fail_associated_entity.carbon
library "[[@TEST_NAME]]";

interface I {
  fn F();
}

alias AssociatedEntityType = typeof(I.F);
fn MakeAssociatedEntityType() -> AssociatedEntityType;
fn Consume(_: AssociatedEntityType);

fn Test() {
  // CHECK:STDERR:        ╭─┤ fail_associated_entity.carbon:[[@LINE+14]]:11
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

// --- fail_function_with_self_type.carbon
library "[[@TEST_NAME]]";

interface I { fn F(self); }
impl () as I { fn F(unused self) {} }
alias FunctionTypeWithSelfType = typeof((() as I).F);

fn MakeFunctionTypeWithSelfType() -> FunctionTypeWithSelfType;
fn Consume(_: FunctionTypeWithSelfType);

fn Test() {
  // CHECK:STDERR:        ╭─┤ fail_function_with_self_type.carbon:[[@LINE+14]]:11
  // CHECK:STDERR: ->     │   Consume(MakeFunctionTypeWithSelfType());
  // CHECK:STDERR:        ·           ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·           ┗━━┫ error: cannot convert type `<type of F in () as I>` into type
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
  Consume(MakeFunctionTypeWithSelfType());
}

// --- fail_generic_interface.carbon
library "[[@TEST_NAME]]";

interface GenericInterface(T: type) {}
alias GenericInterfaceType = typeof(GenericInterface);

fn MakeGenericInterfaceType() -> GenericInterfaceType;
fn Consume(_: GenericInterfaceType);

fn Test() {
  // CHECK:STDERR:        ╭─┤ fail_generic_interface.carbon:[[@LINE+14]]:11
  // CHECK:STDERR: ->     │   Consume(MakeGenericInterfaceType());
  // CHECK:STDERR:        ·           ┳━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·           ┗━━┫ error: cannot convert type `<type of GenericInterface>` into type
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
  Consume(MakeGenericInterfaceType());
}

// --- fail_generic_named_constraint.carbon
library "[[@TEST_NAME]]";

constraint GenericClass(T: type) {}
alias GenericNamedConstraintType = typeof(GenericClass);

fn MakeGenericNamedConstraintType() -> GenericNamedConstraintType;
fn Consume(_: GenericNamedConstraintType);

fn Test() {
  // CHECK:STDERR:        ╭─┤ fail_generic_named_constraint.carbon:[[@LINE+14]]:11
  // CHECK:STDERR: ->     │   Consume(MakeGenericNamedConstraintType());
  // CHECK:STDERR:        ·           ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·           ┗━━┫ error: cannot convert type `<type of GenericClass>` into type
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
  Consume(MakeGenericNamedConstraintType());
}

// --- fail_namespace.carbon
library "[[@TEST_NAME]]";

namespace N;
alias NamespaceType = typeof(N);

fn Make() -> NamespaceType;

fn Test() {
  // CHECK:STDERR:        ╭─┤ fail_namespace.carbon:[[@LINE+14]]:3
  // CHECK:STDERR: ->     │   var _: NamespaceType = Make();
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `<namespace>` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.Destroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        ├─┤ min_prelude/parts/destroy.carbon
  // CHECK:STDERR:        │ fn SelfDestruct[T: Destroy](ref t: T) {
  // CHECK:STDERR:        ·    ──────┬─────
  // CHECK:STDERR:        ·          ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·             │ [DeductionGenericHere]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  var _: NamespaceType = Make();
}

// --- fail_parameterised_class.carbon
library "[[@TEST_NAME]]";

class GenericClass(T: type) {}
alias ParameterizedClassType = typeof(GenericClass);

fn MakeParameterizedClassType() -> ParameterizedClassType;
fn Consume(_: ParameterizedClassType);

fn Test() {
  // CHECK:STDERR:        ╭─┤ fail_parameterised_class.carbon:[[@LINE+14]]:11
  // CHECK:STDERR: ->     │   Consume(MakeParameterizedClassType());
  // CHECK:STDERR:        ·           ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·           ┗━━┫ error: cannot convert type `<type of GenericClass>` into type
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
  Consume(MakeParameterizedClassType());
}

// --- fail_unbound_element.carbon
library "[[@TEST_NAME]]";

class HasTrivialDestruction {}

class C {
  var x: HasTrivialDestruction;
}

alias UnboundElementType = typeof(C.x);
fn MakeUnboundElementType() -> UnboundElementType;
fn Consume(_: UnboundElementType);

fn Test() {
  // CHECK:STDERR:        ╭─┤ fail_unbound_element.carbon:[[@LINE+14]]:11
  // CHECK:STDERR: ->     │   Consume(MakeUnboundElementType());
  // CHECK:STDERR:        ·           ┳━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·           ┗━━┫ error: cannot convert type `<unbound element of class C>` into
  // CHECK:STDERR:        ·              ┃        type implementing `Core.Destroy`
  // CHECK:STDERR:        ·              ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        ├─┤ min_prelude/parts/destroy.carbon
  // CHECK:STDERR:        │ fn SelfDestruct[T: Destroy](ref t: T) {
  // CHECK:STDERR:        ·    ──────┬─────
  // CHECK:STDERR:        ·          ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·             │ [DeductionGenericHere]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Consume(MakeUnboundElementType());
}

// --- fail_destroy_impl_used_before_definition.carbon
library "[[@TEST_NAME]]";

class TupleMember {}
impl TupleMember as Core.DestroyImpl;

alias DestroyedBeforeMemberImplDefined = (TupleMember, );

fn Make() -> DestroyedBeforeMemberImplDefined;
fn Consume(_: DestroyedBeforeMemberImplDefined);

fn F() {
  // TODO: try to remove ConversionFailureTypeToFacet since ImplAccessMemberBeforeSet is the
  // overarching reason.
  // CHECK:STDERR:        ╭─┤ fail_destroy_impl_used_before_definition.carbon:[[@LINE+27]]:11
  // CHECK:STDERR: ->     │   Consume(Make());
  // CHECK:STDERR:        ·           ━━┳━━━
  // CHECK:STDERR:        ·             ┗━━┫ error: accessing member from impl before it has a defined value
  // CHECK:STDERR:        ·                ┃        [ImplAccessMemberBeforeSet]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        ├─┤ min_prelude/parts/destroy.carbon
  // CHECK:STDERR:        │ fn SelfDestruct[T: Destroy](ref t: T) {
  // CHECK:STDERR:        ·    ──────┬─────
  // CHECK:STDERR:        ·          ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·             │ [DeductionGenericHere]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  // CHECK:STDERR:        ╭─┤ fail_destroy_impl_used_before_definition.carbon:[[@LINE+14]]:11
  // CHECK:STDERR: ->     │   Consume(Make());
  // CHECK:STDERR:        ·           ┳━━━━━
  // CHECK:STDERR:        ·           ┗━━┫ error: cannot convert type `(TupleMember,)` into type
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
  Consume(Make());
}

impl TupleMember as Core.DestroyImpl {
  fn Op(unused ref self) {}
}
