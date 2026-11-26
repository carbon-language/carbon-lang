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

fn Test() {
  // CHECK:STDERR:        ╭─┤ fail_incomplete_class.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   Incomplete as Core.TrivialDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `Incomplete` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.TrivialDestroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Incomplete as Core.TrivialDestroy;
}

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

// --- fail_associated_entity.carbon
library "[[@TEST_NAME]]";

interface I {
  fn F();
}

alias AssociatedEntityType = typeof(I.F);

fn Test() {
  // CHECK:STDERR:        ╭─┤ fail_associated_entity.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   AssociatedEntityType as Core.TrivialDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `AssociatedEntityType` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.TrivialDestroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  AssociatedEntityType as Core.TrivialDestroy;
}

// --- fail_function_with_self_type.carbon
library "[[@TEST_NAME]]";

interface I { fn F(self); }
impl () as I { fn F(unused self) {} }
alias FunctionTypeWithSelfType = typeof((() as I).F);

fn Test() {
  // CHECK:STDERR:        ╭─┤ fail_function_with_self_type.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   FunctionTypeWithSelfType as Core.TrivialDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `FunctionTypeWithSelfType` into type
  // CHECK:STDERR:        ·      ┃        implementing `Core.TrivialDestroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  FunctionTypeWithSelfType as Core.TrivialDestroy;
}

// --- fail_generic_interface.carbon
library "[[@TEST_NAME]]";

interface GenericInterface(T: type) {}
alias GenericInterfaceType = typeof(GenericInterface);

fn Test() {
  // CHECK:STDERR:        ╭─┤ fail_generic_interface.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   GenericInterfaceType as Core.TrivialDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `GenericInterfaceType` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.TrivialDestroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  GenericInterfaceType as Core.TrivialDestroy;
}

// --- fail_generic_named_constraint.carbon
library "[[@TEST_NAME]]";

constraint GenericClass(T: type) {}
alias GenericNamedConstraintType = typeof(GenericClass);

fn Test() {
  // CHECK:STDERR:        ╭─┤ fail_generic_named_constraint.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   GenericNamedConstraintType as Core.TrivialDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `GenericNamedConstraintType` into type
  // CHECK:STDERR:        ·      ┃        implementing `Core.TrivialDestroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  GenericNamedConstraintType as Core.TrivialDestroy;
}

// --- fail_namespace.carbon
library "[[@TEST_NAME]]";

namespace N;
alias NamespaceType = typeof(N);

fn Test() {
  // CHECK:STDERR:        ╭─┤ fail_namespace.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   NamespaceType as Core.TrivialDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `NamespaceType` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.TrivialDestroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  NamespaceType as Core.TrivialDestroy;
}

// --- fail_parameterised_class.carbon
library "[[@TEST_NAME]]";

class GenericClass(T: type) {}
// CHECK:STDERR:        ╭─┤ fail_parameterised_class.carbon:[[@LINE+18]]:39
// CHECK:STDERR: ->     │ alias ParameterizedClassType = typeof(ParameterizedClassType);
// CHECK:STDERR:        ·                                       ┳━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                                       ┗━━┫ error: name `ParameterizedClassType`
// CHECK:STDERR:        ·                                          ┃        not found
// CHECK:STDERR:        ·                                          ┃        [NameNotFound]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
// CHECK:STDERR:        ╭─┤ fail_parameterised_class.carbon:[[@LINE+10]]:39
// CHECK:STDERR: ->     │ alias ParameterizedClassType = typeof(ParameterizedClassType);
// CHECK:STDERR:        ·       ───────────┬──────────          ┳━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                  │                    ┗━━┫ error: name `ParameterizedClassType`
// CHECK:STDERR:        ·                  │                       ┃        used before it was declared
// CHECK:STDERR:        ·                  │                       ┃        [NameUseBeforeDecl]
// CHECK:STDERR:        ·                  ╰─────────────────────────┤ declared here
// CHECK:STDERR:        ·                                            │ [NameUseBeforeDeclNote]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
alias ParameterizedClassType = typeof(ParameterizedClassType);

fn Test() {
  // CHECK:STDERR:        ╭─┤ fail_parameterised_class.carbon:[[@LINE+6]]:3
  // CHECK:STDERR: ->     │   ParameterizedClassType as Core.TrivialDestroy;
  // CHECK:STDERR:        ·   ━━━━━━━━━━━┳━━━━━━━━━━
  // CHECK:STDERR:        ·              ┗━━┫ error: name `ParameterizedClassType` not found [NameNotFound]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  ParameterizedClassType as Core.TrivialDestroy;
}

// --- fail_tuple_access_with_facet_type_first.carbon
library "[[@TEST_NAME]]";

class HasTrivialDestruction {}

fn Test(generic T: (type, HasTrivialDestruction)) {
  alias TupleAccessFirst = T.0;
  // CHECK:STDERR:        ╭─┤ fail_tuple_access_with_facet_type_first.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   TupleAccessFirst as Core.TrivialDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `TupleAccessFirst` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.TrivialDestroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  TupleAccessFirst as Core.TrivialDestroy;
}

// --- fail_tuple_access_with_facet_type_second.carbon
library "[[@TEST_NAME]]";

// TODO: add `TupleAccess` to `IsBuiltinWithTrivialDestruction`.

class HasTrivialDestruction {}

fn Test(generic T: (HasTrivialDestruction, type)) {
  alias TupleAccessSecond = T.1;
  // CHECK:STDERR:        ╭─┤ fail_tuple_access_with_facet_type_second.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   TupleAccessSecond as Core.TrivialDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `TupleAccessSecond` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.TrivialDestroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  TupleAccessSecond as Core.TrivialDestroy;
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
  // CHECK:STDERR: ->     │   UnboundElementType as Core.TrivialDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `UnboundElementType` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.TrivialDestroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  UnboundElementType as Core.TrivialDestroy;
}

// --- fail_destroy_impl_used_before_definition.carbon
library "[[@TEST_NAME]]";

class C {}

// CHECK:STDERR:        ╭─┤ fail_destroy_impl_used_before_definition.carbon:[[@LINE+7]]:1
// CHECK:STDERR: ->     │ impl C as Core.TrivialDestroyImpl;
// CHECK:STDERR:        · ━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                  ┗━━┫ error: impl declared but not defined
// CHECK:STDERR:        ·                     ┃        [ImplMissingDefinition]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
impl C as Core.TrivialDestroyImpl;

fn F() {
  // CHECK:STDERR:        ╭─┤ fail_destroy_impl_used_before_definition.carbon:[[@LINE+19]]:3
  // CHECK:STDERR: ->     │   C as Core.TrivialDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: found `impl` that would change the result of an earlier use of
  // CHECK:STDERR:        ·      ┃        `C as DestroyImpl`
  // CHECK:STDERR:        ·      ┃        [PoisonedImplLookupConcreteResult]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        │ impl C as Core.DestroyImpl {
  // CHECK:STDERR:        · ──────────────┬─────────────
  // CHECK:STDERR:        ·               ╰──┤ the use would select the `impl` here but it was not found yet
  // CHECK:STDERR:        ·                  │ [PoisonedImplLookupConcreteResultNoteBadImpl]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        ├─┤ min_prelude/parts/destroy.carbon
  // CHECK:STDERR:        │ impl forall [T: SubobjectDestroy] T as DestroyImpl {
  // CHECK:STDERR:        · ──────────────────────────┬─────────────────────────
  // CHECK:STDERR:        ·                           ╰──┤ the use had selected the `impl` here
  // CHECK:STDERR:        ·                              │ [PoisonedImplLookupConcreteResultNotePreviousImpl]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  C as Core.TrivialDestroy;
}

impl C as Core.DestroyImpl {
  fn Op(unused ref self) {}
}

// --- todo_fail_impl_witness_detected.carbon
library "[[@TEST_NAME]]";

class C {
  // TODO: diagnose attempts to manually implement `Core.TrivialDestroy`.
  impl as Core.TrivialDestroyImpl {
    fn Op(unused self) {}
  }
}
