// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/convert.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/impl/custom_witness/subobject_destroy.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/impl/custom_witness/subobject_destroy.carbon

// Most tests are in `destruction/nontrivial` and `destruction/trivial` because they require integration
// testing.

// --- fail_incomplete_class_not_subobject_destroy.carbon
library "[[@TEST_NAME]]";

class Incomplete;

// `Incomplete` can't be destroyed because it can't be constructed
// as an object. See `fail_incomplete_class_not_constructible.carbon`.
// CHECK:STDERR:        ╭─┤ fail_incomplete_class_not_subobject_destroy.carbon:[[@LINE+8]]:11
// CHECK:STDERR: ->     │ alias A = Incomplete as Core.SubobjectDestroy;
// CHECK:STDERR:        ·           ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·           ┗━━┫ error: cannot convert type `Incomplete` into type implementing
// CHECK:STDERR:        ·              ┃        `Core.SubobjectDestroy`
// CHECK:STDERR:        ·              ┃        [ConversionFailureTypeToFacet]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
alias A = Incomplete as Core.SubobjectDestroy;

// --- fail_incomplete_class_not_constructible.carbon
library "[[@TEST_NAME]]";

class Incomplete;

// CHECK:STDERR:        ╭─┤ fail_incomplete_class_not_constructible.carbon:[[@LINE+12]]:8
// CHECK:STDERR:        │ class Incomplete;
// CHECK:STDERR:        ·       ─────┬────
// CHECK:STDERR:        ·            ╰──┤ class was forward declared here [ClassForwardDeclaredHere]
// CHECK:STDERR:        ┆
// CHECK:STDERR: ->     │ var _: Incomplete = {};
// CHECK:STDERR:        ·        ┳━━━━━━━━━
// CHECK:STDERR:        ·        ┗━━┫ error: binding pattern has incomplete type `Incomplete` in name
// CHECK:STDERR:        ·           ┃        binding declaration
// CHECK:STDERR:        ·           ┃        [IncompleteTypeInBindingDecl]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
var _: Incomplete = {};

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

// --- fail_associated_entity_not_subobject_destroy.carbon
library "[[@TEST_NAME]]";

interface I {
  fn F();
}

alias AssociatedEntityType = typeof(I.F);

// `AssociatedEntityType` can't be destroyed because it can't be
// constructed as an object. See `fail_associated_entity_not_constructible.carbon`.
// CHECK:STDERR:        ╭─┤ fail_associated_entity_not_subobject_destroy.carbon:[[@LINE+8]]:11
// CHECK:STDERR: ->     │ alias A = AssociatedEntityType as Core.SubobjectDestroy;
// CHECK:STDERR:        ·           ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·           ┗━━┫ error: cannot convert type `AssociatedEntityType` into type
// CHECK:STDERR:        ·              ┃        implementing `Core.SubobjectDestroy`
// CHECK:STDERR:        ·              ┃        [ConversionFailureTypeToFacet]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
alias A = AssociatedEntityType as Core.SubobjectDestroy;

// --- fail_associated_entity_not_constructible.carbon
library "[[@TEST_NAME]]";

interface I {
  fn F();
}

alias AssociatedEntityType = typeof(I.F);
// CHECK:STDERR:        ╭─┤ fail_associated_entity_not_constructible.carbon:[[@LINE+8]]:31
// CHECK:STDERR: ->     │ var _: AssociatedEntityType = I.F;
// CHECK:STDERR:        ·                               ┳━━
// CHECK:STDERR:        ·                               ┗━━┫ error: cannot copy value of type
// CHECK:STDERR:        ·                                  ┃        `<associated entity in I>`
// CHECK:STDERR:        ·                                  ┃        [CopyOfUncopyableType]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
var _: AssociatedEntityType = I.F;

// --- fail_function_with_self_type_not_subobject_destroy.carbon
library "[[@TEST_NAME]]";

interface I { fn F(self); }
impl () as I { fn F(unused self) {} }
alias FunctionTypeWithSelfType = typeof((() as I).F);

// `FunctionTypeWithSelfType` can't be destroyed because it can't be
// constructed as an object. See `fail_function_with_self_type_not_constructible.carbon`.
// CHECK:STDERR:        ╭─┤ fail_function_with_self_type_not_subobject_destroy.carbon:[[@LINE+8]]:11
// CHECK:STDERR: ->     │ alias A = FunctionTypeWithSelfType as Core.SubobjectDestroy;
// CHECK:STDERR:        ·           ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·           ┗━━┫ error: cannot convert type `FunctionTypeWithSelfType` into type
// CHECK:STDERR:        ·              ┃        implementing `Core.SubobjectDestroy`
// CHECK:STDERR:        ·              ┃        [ConversionFailureTypeToFacet]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
alias A = FunctionTypeWithSelfType as Core.SubobjectDestroy;

// --- fail_function_with_self_type_not_constructible.carbon
library "[[@TEST_NAME]]";

interface I { fn F(self); }
impl () as I { fn F(unused self) {} }
alias FunctionTypeWithSelfType = typeof((() as I).F);

// CHECK:STDERR:        ╭─┤ fail_function_with_self_type_not_constructible.carbon:[[@LINE+8]]:35
// CHECK:STDERR: ->     │ var _: FunctionTypeWithSelfType = (() as I).F;
// CHECK:STDERR:        ·                                   ┳━━━━━━━━━━
// CHECK:STDERR:        ·                                   ┗━━┫ error: cannot copy value of type
// CHECK:STDERR:        ·                                      ┃        `<type of F in () as I>`
// CHECK:STDERR:        ·                                      ┃        [CopyOfUncopyableType]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
var _: FunctionTypeWithSelfType = (() as I).F;

// --- fail_generic_interface_not_subobject_destroy.carbon
library "[[@TEST_NAME]]";

interface GenericInterface(T: type) {}
alias GenericInterfaceType = typeof(GenericInterface);

// `GenericInterfaceType` can't be destroyed because it can't be constructed
// as an object. See `fail_generic_interface_not_constructible.carbon`.
// CHECK:STDERR:        ╭─┤ fail_generic_interface_not_subobject_destroy.carbon:[[@LINE+8]]:11
// CHECK:STDERR: ->     │ alias A = GenericInterfaceType as Core.SubobjectDestroy;
// CHECK:STDERR:        ·           ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·           ┗━━┫ error: cannot convert type `GenericInterfaceType` into type
// CHECK:STDERR:        ·              ┃        implementing `Core.SubobjectDestroy`
// CHECK:STDERR:        ·              ┃        [ConversionFailureTypeToFacet]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
alias A = GenericInterfaceType as Core.SubobjectDestroy;

// --- fail_generic_interface_not_constructible.carbon
library "[[@TEST_NAME]]";

interface GenericInterface(T: type) {}
alias GenericInterfaceType = typeof(GenericInterface);

// CHECK:STDERR:        ╭─┤ fail_generic_interface_not_constructible.carbon:[[@LINE+8]]:31
// CHECK:STDERR: ->     │ var _: GenericInterfaceType = GenericInterface;
// CHECK:STDERR:        ·                               ┳━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                               ┗━━┫ error: cannot copy value of type
// CHECK:STDERR:        ·                                  ┃        `<type of GenericInterface>`
// CHECK:STDERR:        ·                                  ┃        [CopyOfUncopyableType]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
var _: GenericInterfaceType = GenericInterface;

// --- fail_namespace_not_subobject_destroy.carbon
library "[[@TEST_NAME]]";

namespace N;
alias NamespaceType = typeof(N);

// `NamespaceType` can't be destroyed because it can't be constructed as an
// object. See `fail_namespace_not_constructible.carbon`.
// CHECK:STDERR:        ╭─┤ fail_namespace_not_subobject_destroy.carbon:[[@LINE+8]]:11
// CHECK:STDERR: ->     │ alias A = NamespaceType as Core.SubobjectDestroy;
// CHECK:STDERR:        ·           ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·           ┗━━┫ error: cannot convert type `NamespaceType` into type implementing
// CHECK:STDERR:        ·              ┃        `Core.SubobjectDestroy`
// CHECK:STDERR:        ·              ┃        [ConversionFailureTypeToFacet]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
alias A = NamespaceType as Core.SubobjectDestroy;

// --- fail_namespace_not_constructible.carbon
library "[[@TEST_NAME]]";

namespace N;
alias NamespaceType = typeof(N);

// CHECK:STDERR:        ╭─┤ fail_namespace_not_constructible.carbon:[[@LINE+7]]:24
// CHECK:STDERR: ->     │ var _: NamespaceType = N;
// CHECK:STDERR:        ·                        ┳
// CHECK:STDERR:        ·                        ┗━━┫ error: expression cannot be used as a value
// CHECK:STDERR:        ·                           ┃        [UseOfNonExprAsValue]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
var _: NamespaceType = N;

// --- fail_parameterised_class_not_subobject_destroy.carbon
library "[[@TEST_NAME]]";

class GenericClass(T: type) {}
alias ParameterizedClassType = typeof(GenericClass);

// `ParameterizedClassType` can't be destroyed because it can't be
// constructed as an object. See `fail_parameterised_class_not_constructible.carbon`.
// CHECK:STDERR:        ╭─┤ fail_parameterised_class_not_subobject_destroy.carbon:[[@LINE+8]]:11
// CHECK:STDERR: ->     │ alias A = ParameterizedClassType as Core.SubobjectDestroy;
// CHECK:STDERR:        ·           ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·           ┗━━┫ error: cannot convert type `ParameterizedClassType` into type
// CHECK:STDERR:        ·              ┃        implementing `Core.SubobjectDestroy`
// CHECK:STDERR:        ·              ┃        [ConversionFailureTypeToFacet]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
alias A = ParameterizedClassType as Core.SubobjectDestroy;

// --- fail_parameterised_class_not_constructible.carbon
library "[[@TEST_NAME]]";

class GenericClass(T: type) {}
alias ParameterizedClassType = typeof(GenericClass);

// CHECK:STDERR:        ╭─┤ fail_parameterised_class_not_constructible.carbon:[[@LINE+8]]:33
// CHECK:STDERR: ->     │ var _: ParameterizedClassType = GenericClass;
// CHECK:STDERR:        ·                                 ┳━━━━━━━━━━━
// CHECK:STDERR:        ·                                 ┗━━┫ error: cannot copy value of type
// CHECK:STDERR:        ·                                    ┃        `<type of GenericClass>`
// CHECK:STDERR:        ·                                    ┃        [CopyOfUncopyableType]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
var _: ParameterizedClassType = GenericClass;

// --- fail_tuple_access_with_facet_type_first_not_subobject_destroy.carbon
library "[[@TEST_NAME]]";

class HasSubobjectDestruction {}

fn Test(generic T: (type, HasSubobjectDestruction)) {
  alias TupleAccessFirst = T.0;

  // `TupleAccessFirst` can't be destroyed because it can't be constructed
  // as an object. See `fail_tuple_access_with_facet_type_first_not_constructible.carbon`.
  // CHECK:STDERR:        ╭─┤ fail_tuple_access_with_facet_type_first_not_subobject_destroy.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   TupleAccessFirst as Core.SubobjectDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `TupleAccessFirst` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.SubobjectDestroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  TupleAccessFirst as Core.SubobjectDestroy;
}

// --- fail_tuple_access_with_facet_type_first_not_constructible.carbon
library "[[@TEST_NAME]]";

class HasSubobjectDestruction {}

fn Test(generic T: (type, HasSubobjectDestruction)) {
  alias TupleAccessFirst = T.0;

  // CHECK:STDERR:        ╭─┤ fail_tuple_access_with_facet_type_first_not_constructible.carbon:[[@LINE+7]]:3
  // CHECK:STDERR: ->     │   var _: TupleAccessFirst = type;
  // CHECK:STDERR:        ·   ━━━━━━┳━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·         ┗━━┫ error: cannot implicitly convert expression of type `type` to `T.0`
  // CHECK:STDERR:        ·            ┃        [ConversionFailure]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  var _: TupleAccessFirst = type;
}

// --- fail_tuple_access_with_facet_type_second_not_subobject_destroy.carbon
library "[[@TEST_NAME]]";

class HasSubobjectDestruction {}

fn Test(generic T: (HasSubobjectDestruction, type)) {
  alias TupleAccessSecond = T.1;

  // `TupleAccessSecond` can't be destroyed because it can't be constructed
  // as an object. See `fail_tuple_access_with_facet_type_second_not_constructible.carbon`.
  // CHECK:STDERR:        ╭─┤ fail_tuple_access_with_facet_type_second_not_subobject_destroy.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   TupleAccessSecond as Core.SubobjectDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `TupleAccessSecond` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.SubobjectDestroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  TupleAccessSecond as Core.SubobjectDestroy;
}

// --- fail_tuple_access_with_facet_type_second_not_constructible.carbon
library "[[@TEST_NAME]]";

class HasSubobjectDestruction {}

fn Test(generic T: (HasSubobjectDestruction, type)) {
  alias TupleAccessSecond = T.1;

  // CHECK:STDERR:        ╭─┤ fail_tuple_access_with_facet_type_second_not_constructible.carbon:[[@LINE+7]]:3
  // CHECK:STDERR: ->     │   var _: TupleAccessSecond = type;
  // CHECK:STDERR:        ·   ━━━━━━┳━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·         ┗━━┫ error: cannot implicitly convert expression of type `type` to `T.1`
  // CHECK:STDERR:        ·            ┃        [ConversionFailure]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  var _: TupleAccessSecond = type;
}

// --- fail_unbound_element_not_subobject_destroy.carbon
library "[[@TEST_NAME]]";

class HasSubobjectDestruction {}

class C {
  var x: HasSubobjectDestruction;
}

alias UnboundElementType = typeof(C.x);

// `UnboundElementType` can't be destroyed because it can't be constructed
// as an object. See `fail_unbound_element_not_constructible.carbon`.
// CHECK:STDERR:        ╭─┤ fail_unbound_element_not_subobject_destroy.carbon:[[@LINE+8]]:11
// CHECK:STDERR: ->     │ alias A = UnboundElementType as Core.SubobjectDestroy;
// CHECK:STDERR:        ·           ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·           ┗━━┫ error: cannot convert type `UnboundElementType` into type
// CHECK:STDERR:        ·              ┃        implementing `Core.SubobjectDestroy`
// CHECK:STDERR:        ·              ┃        [ConversionFailureTypeToFacet]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
alias A = UnboundElementType as Core.SubobjectDestroy;

// --- fail_unbound_element_not_constructible.carbon
library "[[@TEST_NAME]]";

class HasSubobjectDestruction {}

class C {
  var x: HasSubobjectDestruction;
}

alias UnboundElementType = typeof(C.x);
// CHECK:STDERR:        ╭─┤ fail_unbound_element_not_constructible.carbon:[[@LINE+7]]:29
// CHECK:STDERR: ->     │ var _: UnboundElementType = C.x;
// CHECK:STDERR:        ·                             ━┳━
// CHECK:STDERR:        ·                              ┗━━┫ error: expression cannot be used as a value
// CHECK:STDERR:        ·                                 ┃        [UseOfNonExprAsValue]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
var _: UnboundElementType = C.x;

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
  // CHECK:STDERR:        ╭─┤ fail_todo_prelude_without_destroy_blanket_impl.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   NoDestroy as SubobjectDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: `inst7600007C` declares a custom implementation for
  // CHECK:STDERR:        ·      ┃        `Core.Destroy`, but doesn't define `Core.Destroy.Op`
  // CHECK:STDERR:        ·      ┃        [MissingImplForCoreDestroyOp]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  NoDestroy as SubobjectDestroy;
}
