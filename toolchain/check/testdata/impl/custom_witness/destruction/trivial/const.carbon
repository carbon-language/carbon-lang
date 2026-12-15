// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/destroy.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/impl/custom_witness/destruction/trivial/const.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/impl/custom_witness/destruction/trivial/const.carbon

// --- types.carbon
library "[[@TEST_NAME]]";

class HasNonTrivialDestruction {
  impl as Core.DestroyImpl {
    fn Op(unused self) {}
  }
}

// --- trivial_const_empty_struct.carbon
library "[[@TEST_NAME]]";

alias Struct = const {};
fn Make() -> Struct;

fn Test() {
  //@dump-sem-ir-begin
  Struct as Core.SubobjectDestroy;
  //@dump-sem-ir-end

  Struct as Core.Destroy;
  Struct as Core.TrivialDestroy;

  //@dump-sem-ir-begin
  var unused x: Struct = Make();
  //@dump-sem-ir-end
}

// --- trivial_const_nonempty_struct.carbon
library "[[@TEST_NAME]]";

class HasTrivialDestruction {}
alias Struct = const {.x: HasTrivialDestruction};
fn Make() -> Struct;

fn Test() {
  //@dump-sem-ir-begin
  Struct as Core.SubobjectDestroy;
  //@dump-sem-ir-end

  Struct as Core.Destroy;
  Struct as Core.TrivialDestroy;

  //@dump-sem-ir-begin
  var unused x: Struct = Make();
  //@dump-sem-ir-end
}

// --- fail_nontrivial_const_struct.carbon
library "[[@TEST_NAME]]";

import library "types";

// TODO: `const {.x: HasNonTrivialDestruction}` not supported yet.
alias Struct = const {.x: HasNonTrivialDestruction};

fn Test() {
  // CHECK:STDERR:        ╭─┤ fail_nontrivial_const_struct.carbon:[[@LINE+16]]:3
  // CHECK:STDERR: ->     │   Struct as Core.TrivialDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: type `const {.x: HasNonTrivialDestruction}` does not support
  // CHECK:STDERR:        ·      ┃        qualified expressions
  // CHECK:STDERR:        ·      ┃        [QualifiedExprUnsupported]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  // CHECK:STDERR:        ╭─┤ fail_nontrivial_const_struct.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   Struct as Core.TrivialDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `Struct` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.TrivialDestroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Struct as Core.TrivialDestroy;
}

// --- trivial_const_tuple.carbon
library "[[@TEST_NAME]]";

class HasTrivialDestruction {}

alias Tuple = const (HasTrivialDestruction,);
fn Make() -> Tuple;

fn Test() {
  //@dump-sem-ir-begin
  Tuple as Core.SubobjectDestroy;
  //@dump-sem-ir-end

  Tuple as Core.Destroy;
  Tuple as Core.TrivialDestroy;

  //@dump-sem-ir-begin
  var unused x: Tuple = Make();
  //@dump-sem-ir-end
}

// --- fail_nontrivial_const_tuple.carbon
library "[[@TEST_NAME]]";

import library "types";

alias Tuple = const (HasNonTrivialDestruction,);

fn Test() {
  // CHECK:STDERR:        ╭─┤ fail_nontrivial_const_tuple.carbon:[[@LINE+16]]:3
  // CHECK:STDERR: ->     │   Tuple as Core.TrivialDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: type `const (HasNonTrivialDestruction,)` does not support tuple
  // CHECK:STDERR:        ·      ┃        indexing; only tuples can be indexed that way
  // CHECK:STDERR:        ·      ┃        [TupleIndexOnANonTupleType]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  // CHECK:STDERR:        ╭─┤ fail_nontrivial_const_tuple.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   Tuple as Core.TrivialDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `Tuple` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.TrivialDestroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Tuple as Core.TrivialDestroy;
}

// --- trivial_tuple_with_const_element.carbon
library "[[@TEST_NAME]]";

class HasTrivialDestruction {}

alias Tuple = (const HasTrivialDestruction,);
fn Make() -> Tuple;

fn Test() {
  //@dump-sem-ir-begin
  Tuple as Core.SubobjectDestroy;
  //@dump-sem-ir-end

  Tuple as Core.Destroy;
  Tuple as Core.TrivialDestroy;

  //@dump-sem-ir-begin
  var unused x: Tuple = Make();
  //@dump-sem-ir-end
}

// --- fail_nontrivial_tuple_with_const_element.carbon
library "[[@TEST_NAME]]";

import library "types";

alias Tuple = (const HasNonTrivialDestruction,);

fn Test() {
  // CHECK:STDERR:        ╭─┤ fail_nontrivial_tuple_with_const_element.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   Tuple as Core.TrivialDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `(const HasNonTrivialDestruction,)` into type
  // CHECK:STDERR:        ·      ┃        implementing `Core.TrivialDestroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Tuple as Core.TrivialDestroy;
}

// --- fail_nontrivial_const_adapter.carbon
library "[[@TEST_NAME]]";

import library "types";

class Adapter {
  adapt HasNonTrivialDestruction;
}

alias Const = const Adapter;

fn Test() {
  // CHECK:STDERR:        ╭─┤ fail_nontrivial_const_adapter.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   Const as Core.TrivialDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `Const` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.TrivialDestroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Const as Core.TrivialDestroy;
}

// --- trivial_const_class.carbon
library "[[@TEST_NAME]]";

class HasTrivialDestruction {}

alias Class = const HasTrivialDestruction;
fn MakeClass() -> Class;

fn Test() {
  //@dump-sem-ir-begin
  Class as Core.SubobjectDestroy;
  //@dump-sem-ir-end

  Class as Core.Destroy;
  Class as Core.TrivialDestroy;

  //@dump-sem-ir-begin
  MakeClass();
  //@dump-sem-ir-end
}

// --- fail_nontrivial_const_class.carbon
library "[[@TEST_NAME]]";

class HasNonTrivialDestruction {
  impl as Core.DestroyImpl {
    fn Op(unused self) {}
  }
}

alias Const = const HasNonTrivialDestruction;
fn MakeConst() -> Const;

fn Test() {
  // CHECK:STDERR:        ╭─┤ fail_nontrivial_const_class.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   Const as Core.TrivialDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `Const` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.TrivialDestroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Const as Core.TrivialDestroy;
}

// --- trivial_const_class_with_field.carbon
library "[[@TEST_NAME]]";

class HasTrivialDestruction {
  class C {}

  var c: C;
}

alias Class = const HasTrivialDestruction;
fn MakeClass() -> Class;

fn Test() {
  //@dump-sem-ir-begin
  Class as Core.SubobjectDestroy;
  //@dump-sem-ir-end

  Class as Core.Destroy;
  Class as Core.TrivialDestroy;

  //@dump-sem-ir-begin
  MakeClass();
  //@dump-sem-ir-end
}

// --- fail_nontrivial_const_class_with_field.carbon
library "[[@TEST_NAME]]";

import library "types";

class C {
  var x: HasNonTrivialDestruction;

  impl as Core.DestroyImpl {
    fn Op(unused ref self) {}
  }
}

alias Class = const C;

fn Test() {
  // CHECK:STDERR:        ╭─┤ fail_nontrivial_const_class_with_field.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   Class as Core.TrivialDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `Class` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.TrivialDestroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Class as Core.TrivialDestroy;
}

// --- trivial_const_generic.carbon
library "[[@TEST_NAME]]";

class HasTrivialDestruction {}
alias Class = const HasTrivialDestruction;

interface Make {
  fn Op() -> Self;
}

impl HasTrivialDestruction as Make {
  fn Op() -> Self {
    returned var result: Self = {};
    return var;
  }
}

impl const HasTrivialDestruction as Make {
  fn Op() -> Self {
    returned var result: Self = {};
    return var;
  }
}

fn DestroyGeneric(generic T: Core.TrivialDestroy & Make) {
  //@dump-sem-ir-begin
  var _: T = T.(Make.Op)();
  //@dump-sem-ir-end
}

fn Test() {
  //@dump-sem-ir-begin
  Class as Core.SubobjectDestroy;
  //@dump-sem-ir-end

  Class as Core.Destroy;
  Class as Core.TrivialDestroy;
  DestroyGeneric(Class);
}

// --- fail_nontrivial_const_generic.carbon
library "[[@TEST_NAME]]";

import library "types";

alias Class = const HasNonTrivialDestruction;
fn MakeClass() -> Class*;

fn DestroyGeneric[T: Core.TrivialDestroy](ref x: T) {
  // CHECK:STDERR:        ╭─┤ fail_nontrivial_const_generic.carbon:[[@LINE+7]]:3
  // CHECK:STDERR: ->     │   Core.SelfDestruct(ref x);
  // CHECK:STDERR:        ·   ━━━━━━━━┳━━━━━━━━
  // CHECK:STDERR:        ·           ┗━━┫ error: member name `SelfDestruct` not found in `Core`
  // CHECK:STDERR:        ·              ┃        [MemberNameNotFoundInInstScope]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Core.SelfDestruct(ref x);
}

fn Test(p: Class*) {
  // CHECK:STDERR:        ╭─┤ fail_nontrivial_const_generic.carbon:[[@LINE+13]]:3
  // CHECK:STDERR:        │ fn DestroyGeneric[T: Core.TrivialDestroy](ref x: T) {
  // CHECK:STDERR:        ·    ───────┬──────
  // CHECK:STDERR:        ·           ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·              │ [DeductionGenericHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   DestroyGeneric(ref *p);
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `const HasNonTrivialDestruction` into type
  // CHECK:STDERR:        ·      ┃        implementing `Core.TrivialDestroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  DestroyGeneric(ref *p);
}

// --- trivial_const_partial.carbon
library "[[@TEST_NAME]]";

base class Base {}
alias Const = const (partial Base);
fn MakeConst() -> Const;

fn Test() {
  //@dump-sem-ir-begin
  Const as Core.SubobjectDestroy;
  //@dump-sem-ir-end

  Const as Core.Destroy;
  Const as Core.TrivialDestroy;

  //@dump-sem-ir-begin
  MakeConst();
  //@dump-sem-ir-end
}

// --- fail_nontrivial_const_partial.carbon
library "[[@TEST_NAME]]";

import library "types";

base class Base {
  var x: HasNonTrivialDestruction;
}

alias Const = const (partial Base);

fn Test() {
  // CHECK:STDERR:        ╭─┤ fail_nontrivial_const_partial.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   Const as Core.TrivialDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `Const` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.TrivialDestroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Const as Core.TrivialDestroy;
}

// --- trivial_const_dynamic_class.carbon
library "[[@TEST_NAME]]";

base class TrivialDynamic {
  virtual fn F(self);
}

alias Class = const TrivialDynamic;

fn Test() {
  Class as Core.TrivialDestroy;
}

// --- fail_nontrivial_const_dynamic_class.carbon
library "[[@TEST_NAME]]";

base class NonTrivialDynamic {
  virtual fn F(self);

  impl as Core.DestroyImpl {
    fn Op(unused self) {}
  }
}

alias Class = const NonTrivialDynamic;

fn Test() {
  // CHECK:STDERR:        ╭─┤ fail_nontrivial_const_dynamic_class.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   Class as Core.TrivialDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `Class` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.TrivialDestroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Class as Core.TrivialDestroy;
}

// --- fail_todo_trivial_const_abstract_class.carbon
library "[[@TEST_NAME]]";

// TODO: Support destroying classes that derive from abstract types.

abstract class TrivialAbstract {}

alias Const = const TrivialAbstract;
fn Make() -> Const;

fn Test() {
  //@dump-sem-ir-begin
  // CHECK:STDERR:        ╭─┤ fail_todo_trivial_const_abstract_class.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   Const as Core.SubobjectDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `Const` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.SubobjectDestroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Const as Core.SubobjectDestroy;
  //@dump-sem-ir-end

  // CHECK:STDERR:        ╭─┤ fail_todo_trivial_const_abstract_class.carbon:[[@LINE+7]]:3
  // CHECK:STDERR: ->     │   Const as Core.Destroy;
  // CHECK:STDERR:        ·   ━┳━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·    ┗━━┫ error: cannot convert type `Const` into type implementing `Core.Destroy`
  // CHECK:STDERR:        ·       ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Const as Core.Destroy;
  // CHECK:STDERR:        ╭─┤ fail_todo_trivial_const_abstract_class.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   Const as Core.TrivialDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `Const` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.TrivialDestroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Const as Core.TrivialDestroy;

  //@dump-sem-ir-begin
  // CHECK:STDERR:        ╭─┤ fail_todo_trivial_const_abstract_class.carbon:[[@LINE+30]]:17
  // CHECK:STDERR:        │ abstract class TrivialAbstract {}
  // CHECK:STDERR:        · ────────────────┬───────────────
  // CHECK:STDERR:        ·                 ╰──┤ uses class that was declared abstract here
  // CHECK:STDERR:        ·                    │ [ClassAbstractHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   var unused x: Const = Make();
  // CHECK:STDERR:        ·                 ┳━━━━
  // CHECK:STDERR:        ·                 ┗━━┫ error: binding pattern has abstract type
  // CHECK:STDERR:        ·                    ┃        `const TrivialAbstract` in `var` pattern
  // CHECK:STDERR:        ·                    ┃        [AbstractTypeInVarPattern]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  // CHECK:STDERR:        ╭─┤ fail_todo_trivial_const_abstract_class.carbon:[[@LINE+17]]:25
  // CHECK:STDERR:        │ abstract class TrivialAbstract {}
  // CHECK:STDERR:        · ────────────────┬───────────────
  // CHECK:STDERR:        ·                 ╰──┤ uses class that was declared abstract here
  // CHECK:STDERR:        ·                    │ [ClassAbstractHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        │ fn Make() -> Const;
  // CHECK:STDERR:        ·           ────┬───
  // CHECK:STDERR:        ·               ╰──┤ return type declared here [IncompleteReturnTypeHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   var unused x: Const = Make();
  // CHECK:STDERR:        ·                         ┳━━━━━
  // CHECK:STDERR:        ·                         ┗━━┫ error: function returns abstract type
  // CHECK:STDERR:        ·                            ┃        `const TrivialAbstract`
  // CHECK:STDERR:        ·                            ┃        [AbstractTypeInFunctionReturnType]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  var unused x: Const = Make();
  //@dump-sem-ir-end
}

// --- fail_nontrivial_const_abstract_class.carbon
library "[[@TEST_NAME]]";

abstract class NonTrivialAbstract {
  impl as Core.DestroyImpl {
    fn Op(unused self) {}
  }
}

alias Const = const NonTrivialAbstract;

fn Test() {
  // CHECK:STDERR:        ╭─┤ fail_nontrivial_const_abstract_class.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   Const as Core.TrivialDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `Const` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.TrivialDestroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Const as Core.TrivialDestroy;
}

// --- fail_nontrivial_const_class_derived_from_nontrivial_abstract.carbon
library "[[@TEST_NAME]]";

abstract class NonTrivialAbstract {
  impl as Core.DestroyImpl {
    fn Op(unused self) {}
  }
}

class Derived {
  extend base: NonTrivialAbstract;
}

alias Class = const Derived;

fn Test() {
  // CHECK:STDERR:        ╭─┤ fail_nontrivial_const_class_derived_from_nontrivial_abstract.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   Class as Core.TrivialDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `Class` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.TrivialDestroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Class as Core.TrivialDestroy;
}

// CHECK:STDOUT: --- trivial_const_empty_struct.carbon = $trivial_const_empty_struct
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %const.c48: type = const_type %empty_struct_type [concrete]
// CHECK:STDOUT:   %pattern_type.aee: type = pattern_type %const.c48 [concrete]
// CHECK:STDOUT:   %Make.type: type = fn_type @Make [concrete]
// CHECK:STDOUT:   %Make: %Make.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %DestroyImpl.type: type = facet_type <@DestroyImpl> [concrete]
// CHECK:STDOUT:   %TrivialDestroy.type: type = facet_type <@TrivialDestroy> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %TrivialDestroyImpl.type: type = facet_type <@TrivialDestroyImpl> [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.2: type = fn_type @SubobjectDestroy.WithSelf.Op.loc8_10.2 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.2: %SubobjectDestroy.WithSelf.Op.type.6870fd.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.2: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.2), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.5d4: %SubobjectDestroy.type = facet_value %const.c48, (%custom_witness.b80ef6.2) [concrete]
// CHECK:STDOUT:   %x.patt: %pattern_type.aee = ref_binding_pattern x [concrete]
// CHECK:STDOUT:   %x.var_patt: %pattern_type.aee = var_pattern %x.patt [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .SubobjectDestroy = %Core.SubobjectDestroy
// CHECK:STDOUT:     .DestroyImpl = %Core.DestroyImpl
// CHECK:STDOUT:     .Destroy = %Core.Destroy
// CHECK:STDOUT:     .TrivialDestroy = %Core.TrivialDestroy
// CHECK:STDOUT:     .TrivialDestroyImpl = %Core.TrivialDestroyImpl
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.SubobjectDestroy: type = import_ref Core//prelude/parts/destroy, SubobjectDestroy, loaded [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %Core.DestroyImpl: type = import_ref Core//prelude/parts/destroy, DestroyImpl, loaded [concrete = constants.%DestroyImpl.type]
// CHECK:STDOUT:   %Core.Destroy: type = import_ref Core//prelude/parts/destroy, Destroy, loaded [concrete = constants.%Destroy.type]
// CHECK:STDOUT:   %Core.TrivialDestroy: type = import_ref Core//prelude/parts/destroy, TrivialDestroy, loaded [concrete = constants.%TrivialDestroy.type]
// CHECK:STDOUT:   %Core.TrivialDestroyImpl: type = import_ref Core//prelude/parts/destroy, TrivialDestroyImpl, loaded [concrete = constants.%TrivialDestroyImpl.type]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @Test() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Struct.ref.loc8: type = name_ref Struct, file.%Struct [concrete = constants.%const.c48]
// CHECK:STDOUT:   %Core.ref.loc8: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:   %SubobjectDestroy.ref: type = name_ref SubobjectDestroy, imports.%Core.SubobjectDestroy [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %SubobjectDestroy.facet: %SubobjectDestroy.type = facet_value %Struct.ref.loc8, (constants.%custom_witness.b80ef6.2) [concrete = constants.%SubobjectDestroy.facet.5d4]
// CHECK:STDOUT:   %.loc8: %SubobjectDestroy.type = converted %Struct.ref.loc8, %SubobjectDestroy.facet [concrete = constants.%SubobjectDestroy.facet.5d4]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %x.var: ref %const.c48 = var_storage %x.var_patt
// CHECK:STDOUT:   %Make.ref: %Make.type = name_ref Make, file.%Make.decl [concrete = constants.%Make]
// CHECK:STDOUT:   %Make.call: init %const.c48 = call %Make.ref()
// CHECK:STDOUT:   assign %x.var, %Make.call
// CHECK:STDOUT:   %Struct.ref.loc15: type = name_ref Struct, file.%Struct [concrete = constants.%const.c48]
// CHECK:STDOUT:   %x: ref %const.c48 = wrapper_binding x, %x.var
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %x.patt: %pattern_type.aee = ref_binding_pattern x [concrete = constants.%x.patt]
// CHECK:STDOUT:     %x.var_patt: %pattern_type.aee = var_pattern %x.patt [concrete = constants.%x.var_patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc8_10.1(%self.param: ref %empty_struct_type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc8_10.2(%self.param: ref %const.c48) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: --- trivial_const_nonempty_struct.carbon = $trivial_const_nonempty_struct
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %HasTrivialDestruction: type = class_type @HasTrivialDestruction [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %struct_type.x.f48: type = struct_type {.x: %HasTrivialDestruction} [concrete]
// CHECK:STDOUT:   %const.6d8: type = const_type %struct_type.x.f48 [concrete]
// CHECK:STDOUT:   %pattern_type.049: type = pattern_type %const.6d8 [concrete]
// CHECK:STDOUT:   %Make.type: type = fn_type @Make [concrete]
// CHECK:STDOUT:   %Make: %Make.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %DestroyImpl.type: type = facet_type <@DestroyImpl> [concrete]
// CHECK:STDOUT:   %TrivialDestroy.type: type = facet_type <@TrivialDestroy> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %TrivialDestroyImpl.type: type = facet_type <@TrivialDestroyImpl> [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.4: type = fn_type @SubobjectDestroy.WithSelf.Op.loc9_10.4 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.4: %SubobjectDestroy.WithSelf.Op.type.6870fd.4 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.4: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.4), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.b23: %SubobjectDestroy.type = facet_value %const.6d8, (%custom_witness.b80ef6.4) [concrete]
// CHECK:STDOUT:   %x.patt: %pattern_type.049 = ref_binding_pattern x [concrete]
// CHECK:STDOUT:   %x.var_patt: %pattern_type.049 = var_pattern %x.patt [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .SubobjectDestroy = %Core.SubobjectDestroy
// CHECK:STDOUT:     .DestroyImpl = %Core.DestroyImpl
// CHECK:STDOUT:     .Destroy = %Core.Destroy
// CHECK:STDOUT:     .TrivialDestroy = %Core.TrivialDestroy
// CHECK:STDOUT:     .TrivialDestroyImpl = %Core.TrivialDestroyImpl
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.SubobjectDestroy: type = import_ref Core//prelude/parts/destroy, SubobjectDestroy, loaded [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %Core.DestroyImpl: type = import_ref Core//prelude/parts/destroy, DestroyImpl, loaded [concrete = constants.%DestroyImpl.type]
// CHECK:STDOUT:   %Core.Destroy: type = import_ref Core//prelude/parts/destroy, Destroy, loaded [concrete = constants.%Destroy.type]
// CHECK:STDOUT:   %Core.TrivialDestroy: type = import_ref Core//prelude/parts/destroy, TrivialDestroy, loaded [concrete = constants.%TrivialDestroy.type]
// CHECK:STDOUT:   %Core.TrivialDestroyImpl: type = import_ref Core//prelude/parts/destroy, TrivialDestroyImpl, loaded [concrete = constants.%TrivialDestroyImpl.type]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @Test() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Struct.ref.loc9: type = name_ref Struct, file.%Struct [concrete = constants.%const.6d8]
// CHECK:STDOUT:   %Core.ref.loc9: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:   %SubobjectDestroy.ref: type = name_ref SubobjectDestroy, imports.%Core.SubobjectDestroy [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %SubobjectDestroy.facet: %SubobjectDestroy.type = facet_value %Struct.ref.loc9, (constants.%custom_witness.b80ef6.4) [concrete = constants.%SubobjectDestroy.facet.b23]
// CHECK:STDOUT:   %.loc9: %SubobjectDestroy.type = converted %Struct.ref.loc9, %SubobjectDestroy.facet [concrete = constants.%SubobjectDestroy.facet.b23]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %x.var: ref %const.6d8 = var_storage %x.var_patt
// CHECK:STDOUT:   %Make.ref: %Make.type = name_ref Make, file.%Make.decl [concrete = constants.%Make]
// CHECK:STDOUT:   %Make.call: init %const.6d8 = call %Make.ref()
// CHECK:STDOUT:   assign %x.var, %Make.call
// CHECK:STDOUT:   %Struct.ref.loc16: type = name_ref Struct, file.%Struct [concrete = constants.%const.6d8]
// CHECK:STDOUT:   %x: ref %const.6d8 = wrapper_binding x, %x.var
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %x.patt: %pattern_type.049 = ref_binding_pattern x [concrete = constants.%x.patt]
// CHECK:STDOUT:     %x.var_patt: %pattern_type.049 = var_pattern %x.patt [concrete = constants.%x.var_patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc9_10.1(%self.param: ref %empty_struct_type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc9_10.2(%self.param: ref %HasTrivialDestruction) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc9_10.3(%self.param: ref %struct_type.x.f48) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc9_10.4(%self.param: ref %const.6d8) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: --- trivial_const_tuple.carbon = $trivial_const_tuple
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %HasTrivialDestruction: type = class_type @HasTrivialDestruction [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %tuple.type.28e: type = tuple_type (%HasTrivialDestruction) [concrete]
// CHECK:STDOUT:   %const.c3e: type = const_type %tuple.type.28e [concrete]
// CHECK:STDOUT:   %pattern_type.465: type = pattern_type %const.c3e [concrete]
// CHECK:STDOUT:   %Make.type: type = fn_type @Make [concrete]
// CHECK:STDOUT:   %Make: %Make.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %DestroyImpl.type: type = facet_type <@DestroyImpl> [concrete]
// CHECK:STDOUT:   %TrivialDestroy.type: type = facet_type <@TrivialDestroy> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %TrivialDestroyImpl.type: type = facet_type <@TrivialDestroyImpl> [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.4: type = fn_type @SubobjectDestroy.WithSelf.Op.loc10_9.4 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.4: %SubobjectDestroy.WithSelf.Op.type.6870fd.4 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.4: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.4), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.516: %SubobjectDestroy.type = facet_value %const.c3e, (%custom_witness.b80ef6.4) [concrete]
// CHECK:STDOUT:   %x.patt: %pattern_type.465 = ref_binding_pattern x [concrete]
// CHECK:STDOUT:   %x.var_patt: %pattern_type.465 = var_pattern %x.patt [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .SubobjectDestroy = %Core.SubobjectDestroy
// CHECK:STDOUT:     .DestroyImpl = %Core.DestroyImpl
// CHECK:STDOUT:     .Destroy = %Core.Destroy
// CHECK:STDOUT:     .TrivialDestroy = %Core.TrivialDestroy
// CHECK:STDOUT:     .TrivialDestroyImpl = %Core.TrivialDestroyImpl
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.SubobjectDestroy: type = import_ref Core//prelude/parts/destroy, SubobjectDestroy, loaded [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %Core.DestroyImpl: type = import_ref Core//prelude/parts/destroy, DestroyImpl, loaded [concrete = constants.%DestroyImpl.type]
// CHECK:STDOUT:   %Core.Destroy: type = import_ref Core//prelude/parts/destroy, Destroy, loaded [concrete = constants.%Destroy.type]
// CHECK:STDOUT:   %Core.TrivialDestroy: type = import_ref Core//prelude/parts/destroy, TrivialDestroy, loaded [concrete = constants.%TrivialDestroy.type]
// CHECK:STDOUT:   %Core.TrivialDestroyImpl: type = import_ref Core//prelude/parts/destroy, TrivialDestroyImpl, loaded [concrete = constants.%TrivialDestroyImpl.type]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @Test() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Tuple.ref.loc10: type = name_ref Tuple, file.%Tuple [concrete = constants.%const.c3e]
// CHECK:STDOUT:   %Core.ref.loc10: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:   %SubobjectDestroy.ref: type = name_ref SubobjectDestroy, imports.%Core.SubobjectDestroy [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %SubobjectDestroy.facet: %SubobjectDestroy.type = facet_value %Tuple.ref.loc10, (constants.%custom_witness.b80ef6.4) [concrete = constants.%SubobjectDestroy.facet.516]
// CHECK:STDOUT:   %.loc10: %SubobjectDestroy.type = converted %Tuple.ref.loc10, %SubobjectDestroy.facet [concrete = constants.%SubobjectDestroy.facet.516]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %x.var: ref %const.c3e = var_storage %x.var_patt
// CHECK:STDOUT:   %Make.ref: %Make.type = name_ref Make, file.%Make.decl [concrete = constants.%Make]
// CHECK:STDOUT:   %Make.call: init %const.c3e = call %Make.ref()
// CHECK:STDOUT:   assign %x.var, %Make.call
// CHECK:STDOUT:   %Tuple.ref.loc17: type = name_ref Tuple, file.%Tuple [concrete = constants.%const.c3e]
// CHECK:STDOUT:   %x: ref %const.c3e = wrapper_binding x, %x.var
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %x.patt: %pattern_type.465 = ref_binding_pattern x [concrete = constants.%x.patt]
// CHECK:STDOUT:     %x.var_patt: %pattern_type.465 = var_pattern %x.patt [concrete = constants.%x.var_patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc10_9.1(%self.param: ref %empty_struct_type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc10_9.2(%self.param: ref %HasTrivialDestruction) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc10_9.3(%self.param: ref %tuple.type.28e) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc10_9.4(%self.param: ref %const.c3e) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: --- trivial_tuple_with_const_element.carbon = $trivial_tuple_with_const_element
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %HasTrivialDestruction: type = class_type @HasTrivialDestruction [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %const.d0c: type = const_type %HasTrivialDestruction [concrete]
// CHECK:STDOUT:   %tuple.type.ad0: type = tuple_type (type) [concrete]
// CHECK:STDOUT:   %tuple: %tuple.type.ad0 = tuple_value (%const.d0c) [concrete]
// CHECK:STDOUT:   %tuple.type.b44: type = tuple_type (%const.d0c) [concrete]
// CHECK:STDOUT:   %pattern_type.14a: type = pattern_type %tuple.type.b44 [concrete]
// CHECK:STDOUT:   %Make.type: type = fn_type @Make [concrete]
// CHECK:STDOUT:   %Make: %Make.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %DestroyImpl.type: type = facet_type <@DestroyImpl> [concrete]
// CHECK:STDOUT:   %TrivialDestroy.type: type = facet_type <@TrivialDestroy> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %TrivialDestroyImpl.type: type = facet_type <@TrivialDestroyImpl> [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.4: type = fn_type @SubobjectDestroy.WithSelf.Op.loc10_9.4 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.4: %SubobjectDestroy.WithSelf.Op.type.6870fd.4 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.4: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.4), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.472: %SubobjectDestroy.type = facet_value %tuple.type.b44, (%custom_witness.b80ef6.4) [concrete]
// CHECK:STDOUT:   %x.patt: %pattern_type.14a = ref_binding_pattern x [concrete]
// CHECK:STDOUT:   %x.var_patt: %pattern_type.14a = var_pattern %x.patt [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .SubobjectDestroy = %Core.SubobjectDestroy
// CHECK:STDOUT:     .DestroyImpl = %Core.DestroyImpl
// CHECK:STDOUT:     .Destroy = %Core.Destroy
// CHECK:STDOUT:     .TrivialDestroy = %Core.TrivialDestroy
// CHECK:STDOUT:     .TrivialDestroyImpl = %Core.TrivialDestroyImpl
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.SubobjectDestroy: type = import_ref Core//prelude/parts/destroy, SubobjectDestroy, loaded [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %Core.DestroyImpl: type = import_ref Core//prelude/parts/destroy, DestroyImpl, loaded [concrete = constants.%DestroyImpl.type]
// CHECK:STDOUT:   %Core.Destroy: type = import_ref Core//prelude/parts/destroy, Destroy, loaded [concrete = constants.%Destroy.type]
// CHECK:STDOUT:   %Core.TrivialDestroy: type = import_ref Core//prelude/parts/destroy, TrivialDestroy, loaded [concrete = constants.%TrivialDestroy.type]
// CHECK:STDOUT:   %Core.TrivialDestroyImpl: type = import_ref Core//prelude/parts/destroy, TrivialDestroyImpl, loaded [concrete = constants.%TrivialDestroyImpl.type]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @Test() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Tuple.ref.loc10: %tuple.type.ad0 = name_ref Tuple, file.%Tuple [concrete = constants.%tuple]
// CHECK:STDOUT:   %Core.ref.loc10: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:   %SubobjectDestroy.ref: type = name_ref SubobjectDestroy, imports.%Core.SubobjectDestroy [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %SubobjectDestroy.facet: %SubobjectDestroy.type = facet_value constants.%tuple.type.b44, (constants.%custom_witness.b80ef6.4) [concrete = constants.%SubobjectDestroy.facet.472]
// CHECK:STDOUT:   %.loc10: %SubobjectDestroy.type = converted %Tuple.ref.loc10, %SubobjectDestroy.facet [concrete = constants.%SubobjectDestroy.facet.472]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %x.var: ref %tuple.type.b44 = var_storage %x.var_patt
// CHECK:STDOUT:   %Make.ref: %Make.type = name_ref Make, file.%Make.decl [concrete = constants.%Make]
// CHECK:STDOUT:   %Make.call: init %tuple.type.b44 = call %Make.ref()
// CHECK:STDOUT:   assign %x.var, %Make.call
// CHECK:STDOUT:   %.loc17_17.1: type = splice_block %.loc17_17.2 [concrete = constants.%tuple.type.b44] {
// CHECK:STDOUT:     %Tuple.ref.loc17: %tuple.type.ad0 = name_ref Tuple, file.%Tuple [concrete = constants.%tuple]
// CHECK:STDOUT:     %.loc17_17.2: type = converted %Tuple.ref.loc17, constants.%tuple.type.b44 [concrete = constants.%tuple.type.b44]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %x: ref %tuple.type.b44 = wrapper_binding x, %x.var
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %x.patt: %pattern_type.14a = ref_binding_pattern x [concrete = constants.%x.patt]
// CHECK:STDOUT:     %x.var_patt: %pattern_type.14a = var_pattern %x.patt [concrete = constants.%x.var_patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc10_9.1(%self.param: ref %empty_struct_type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc10_9.2(%self.param: ref %HasTrivialDestruction) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc10_9.3(%self.param: ref %const.d0c) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc10_9.4(%self.param: ref %tuple.type.b44) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: --- trivial_const_class.carbon = $trivial_const_class
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %HasTrivialDestruction: type = class_type @HasTrivialDestruction [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %const.d0c: type = const_type %HasTrivialDestruction [concrete]
// CHECK:STDOUT:   %MakeClass.type: type = fn_type @MakeClass [concrete]
// CHECK:STDOUT:   %MakeClass: %MakeClass.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %DestroyImpl.type: type = facet_type <@DestroyImpl> [concrete]
// CHECK:STDOUT:   %TrivialDestroy.type: type = facet_type <@TrivialDestroy> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %TrivialDestroyImpl.type: type = facet_type <@TrivialDestroyImpl> [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.3: type = fn_type @SubobjectDestroy.WithSelf.Op.loc10_9.3 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.3: %SubobjectDestroy.WithSelf.Op.type.6870fd.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.3: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.3), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.f0c: %SubobjectDestroy.type = facet_value %const.d0c, (%custom_witness.b80ef6.3) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .SubobjectDestroy = %Core.SubobjectDestroy
// CHECK:STDOUT:     .DestroyImpl = %Core.DestroyImpl
// CHECK:STDOUT:     .Destroy = %Core.Destroy
// CHECK:STDOUT:     .TrivialDestroy = %Core.TrivialDestroy
// CHECK:STDOUT:     .TrivialDestroyImpl = %Core.TrivialDestroyImpl
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.SubobjectDestroy: type = import_ref Core//prelude/parts/destroy, SubobjectDestroy, loaded [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %Core.DestroyImpl: type = import_ref Core//prelude/parts/destroy, DestroyImpl, loaded [concrete = constants.%DestroyImpl.type]
// CHECK:STDOUT:   %Core.Destroy: type = import_ref Core//prelude/parts/destroy, Destroy, loaded [concrete = constants.%Destroy.type]
// CHECK:STDOUT:   %Core.TrivialDestroy: type = import_ref Core//prelude/parts/destroy, TrivialDestroy, loaded [concrete = constants.%TrivialDestroy.type]
// CHECK:STDOUT:   %Core.TrivialDestroyImpl: type = import_ref Core//prelude/parts/destroy, TrivialDestroyImpl, loaded [concrete = constants.%TrivialDestroyImpl.type]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @Test() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Class.ref.loc10: type = name_ref Class, file.%Class [concrete = constants.%const.d0c]
// CHECK:STDOUT:   %Core.ref.loc10: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:   %SubobjectDestroy.ref: type = name_ref SubobjectDestroy, imports.%Core.SubobjectDestroy [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %SubobjectDestroy.facet: %SubobjectDestroy.type = facet_value %Class.ref.loc10, (constants.%custom_witness.b80ef6.3) [concrete = constants.%SubobjectDestroy.facet.f0c]
// CHECK:STDOUT:   %.loc10: %SubobjectDestroy.type = converted %Class.ref.loc10, %SubobjectDestroy.facet [concrete = constants.%SubobjectDestroy.facet.f0c]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %MakeClass.ref: %MakeClass.type = name_ref MakeClass, file.%MakeClass.decl [concrete = constants.%MakeClass]
// CHECK:STDOUT:   %.loc17_13.1: ref %const.d0c = temporary_storage
// CHECK:STDOUT:   %MakeClass.call: init %const.d0c to %.loc17_13.1 = call %MakeClass.ref()
// CHECK:STDOUT:   %.loc17_13.2: ref %const.d0c = temporary %.loc17_13.1, %MakeClass.call
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc10_9.1(%self.param: ref %empty_struct_type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc10_9.2(%self.param: ref %HasTrivialDestruction) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc10_9.3(%self.param: ref %const.d0c) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: --- trivial_const_class_with_field.carbon = $trivial_const_class_with_field
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %HasTrivialDestruction: type = class_type @HasTrivialDestruction [concrete]
// CHECK:STDOUT:   %C: type = class_type @C [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %struct_type.c.ac5: type = struct_type {.c: %C} [concrete]
// CHECK:STDOUT:   %const.d0c: type = const_type %HasTrivialDestruction [concrete]
// CHECK:STDOUT:   %MakeClass.type: type = fn_type @MakeClass [concrete]
// CHECK:STDOUT:   %MakeClass: %MakeClass.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %DestroyImpl.type: type = facet_type <@DestroyImpl> [concrete]
// CHECK:STDOUT:   %TrivialDestroy.type: type = facet_type <@TrivialDestroy> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %TrivialDestroyImpl.type: type = facet_type <@TrivialDestroyImpl> [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.5: type = fn_type @SubobjectDestroy.WithSelf.Op.loc14_9.5 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.5: %SubobjectDestroy.WithSelf.Op.type.6870fd.5 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.5: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.5), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.f0c: %SubobjectDestroy.type = facet_value %const.d0c, (%custom_witness.b80ef6.5) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .SubobjectDestroy = %Core.SubobjectDestroy
// CHECK:STDOUT:     .DestroyImpl = %Core.DestroyImpl
// CHECK:STDOUT:     .Destroy = %Core.Destroy
// CHECK:STDOUT:     .TrivialDestroy = %Core.TrivialDestroy
// CHECK:STDOUT:     .TrivialDestroyImpl = %Core.TrivialDestroyImpl
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.SubobjectDestroy: type = import_ref Core//prelude/parts/destroy, SubobjectDestroy, loaded [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %Core.DestroyImpl: type = import_ref Core//prelude/parts/destroy, DestroyImpl, loaded [concrete = constants.%DestroyImpl.type]
// CHECK:STDOUT:   %Core.Destroy: type = import_ref Core//prelude/parts/destroy, Destroy, loaded [concrete = constants.%Destroy.type]
// CHECK:STDOUT:   %Core.TrivialDestroy: type = import_ref Core//prelude/parts/destroy, TrivialDestroy, loaded [concrete = constants.%TrivialDestroy.type]
// CHECK:STDOUT:   %Core.TrivialDestroyImpl: type = import_ref Core//prelude/parts/destroy, TrivialDestroyImpl, loaded [concrete = constants.%TrivialDestroyImpl.type]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @Test() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Class.ref.loc14: type = name_ref Class, file.%Class [concrete = constants.%const.d0c]
// CHECK:STDOUT:   %Core.ref.loc14: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:   %SubobjectDestroy.ref: type = name_ref SubobjectDestroy, imports.%Core.SubobjectDestroy [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %SubobjectDestroy.facet: %SubobjectDestroy.type = facet_value %Class.ref.loc14, (constants.%custom_witness.b80ef6.5) [concrete = constants.%SubobjectDestroy.facet.f0c]
// CHECK:STDOUT:   %.loc14: %SubobjectDestroy.type = converted %Class.ref.loc14, %SubobjectDestroy.facet [concrete = constants.%SubobjectDestroy.facet.f0c]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %MakeClass.ref: %MakeClass.type = name_ref MakeClass, file.%MakeClass.decl [concrete = constants.%MakeClass]
// CHECK:STDOUT:   %.loc21_13.1: ref %const.d0c = temporary_storage
// CHECK:STDOUT:   %MakeClass.call: init %const.d0c to %.loc21_13.1 = call %MakeClass.ref()
// CHECK:STDOUT:   %.loc21_13.2: ref %const.d0c = temporary %.loc21_13.1, %MakeClass.call
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc14_9.1(%self.param: ref %empty_struct_type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc14_9.2(%self.param: ref %C) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc14_9.3(%self.param: ref %struct_type.c.ac5) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc14_9.4(%self.param: ref %HasTrivialDestruction) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc14_9.5(%self.param: ref %const.d0c) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: --- trivial_const_generic.carbon = $trivial_const_generic
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %HasTrivialDestruction: type = class_type @HasTrivialDestruction [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %complete_type: <witness> = complete_type_witness %empty_struct_type [concrete]
// CHECK:STDOUT:   %const.d0c: type = const_type %HasTrivialDestruction [concrete]
// CHECK:STDOUT:   %Make.type: type = facet_type <@Make> [concrete]
// CHECK:STDOUT:   %Make.assoc_type: type = assoc_entity_type @Make [concrete]
// CHECK:STDOUT:   %assoc0.3bd: %Make.assoc_type = assoc_entity element0, @Make.WithSelf.%Make.WithSelf.Op.decl [concrete]
// CHECK:STDOUT:   %Make.impl_witness.3de: <witness> = impl_witness @const.as.Make.impl.%Make.impl_witness_table [concrete]
// CHECK:STDOUT:   %pattern_type.872: type = pattern_type %const.d0c [concrete]
// CHECK:STDOUT:   %const.as.Make.impl.Op.type: type = fn_type @const.as.Make.impl.Op [concrete]
// CHECK:STDOUT:   %const.as.Make.impl.Op: %const.as.Make.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %Make.facet.de6: %Make.type = facet_value %const.d0c, (%Make.impl_witness.3de) [concrete]
// CHECK:STDOUT:   %Make.WithSelf.Op.type.d81: type = fn_type @Make.WithSelf.Op, @Make.WithSelf(%Make.facet.de6) [concrete]
// CHECK:STDOUT:   %TrivialDestroy.type: type = facet_type <@TrivialDestroy> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %DestroyImpl.type: type = facet_type <@DestroyImpl> [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %TrivialDestroyImpl.type: type = facet_type <@TrivialDestroyImpl> [concrete]
// CHECK:STDOUT:   %BitAndWith.type.a06: type = generic_interface_type @BitAndWith [concrete]
// CHECK:STDOUT:   %BitAndWith.generic: %BitAndWith.type.a06 = struct_value () [concrete]
// CHECK:STDOUT:   %facet_type.399: type = facet_type <@Make & @TrivialDestroy> [concrete]
// CHECK:STDOUT:   %pattern_type.736: type = pattern_type %facet_type.399 [concrete]
// CHECK:STDOUT:   %T.patt.49e: %pattern_type.736 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.230: %facet_type.399 = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.264: type = facet_access_type %T.230 [symbolic]
// CHECK:STDOUT:   %require_complete.c00: <witness> = require_complete_type %T.as_type.264 [symbolic]
// CHECK:STDOUT:   %pattern_type.efb: type = pattern_type %T.as_type.264 [symbolic]
// CHECK:STDOUT:   %_.patt.04f: %pattern_type.efb = ref_binding_pattern _ [symbolic]
// CHECK:STDOUT:   %_.var_patt.d8a: %pattern_type.efb = var_pattern %_.patt.04f [symbolic]
// CHECK:STDOUT:   %Make.lookup_impl_witness: <witness> = lookup_impl_witness %T.230, @Make [symbolic]
// CHECK:STDOUT:   %Make.facet.9af: %Make.type = facet_value %T.as_type.264, (%Make.lookup_impl_witness) [symbolic]
// CHECK:STDOUT:   %Make.WithSelf.Op.type.177: type = fn_type @Make.WithSelf.Op, @Make.WithSelf(%Make.facet.9af) [symbolic]
// CHECK:STDOUT:   %.612: type = fn_type_with_self_type %Make.WithSelf.Op.type.177, %Make.facet.9af [symbolic]
// CHECK:STDOUT:   %impl.elem0.fbd: %.612 = impl_witness_access %Make.lookup_impl_witness, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.c0b: <specific function> = specific_impl_function %impl.elem0.fbd, @Make.WithSelf.Op(%Make.facet.9af) [symbolic]
// CHECK:STDOUT:   %T.d40: %TrivialDestroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %const.as.DestroyImpl.impl.Op.type.101: type = fn_type @const.as.DestroyImpl.impl.Op.1, @const.as.DestroyImpl.impl.783(%T.d40) [symbolic]
// CHECK:STDOUT:   %const.as.DestroyImpl.impl.Op.628: %const.as.DestroyImpl.impl.Op.type.101 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.c7a: %SubobjectDestroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.type.37b: type = fn_type @T.as_type.as.DestroyImpl.impl.Op, @T.as_type.as.DestroyImpl.impl(%T.c7a) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.ccd: %T.as_type.as.DestroyImpl.impl.Op.type.37b = struct_value () [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.2: type = fn_type @SubobjectDestroy.WithSelf.Op.loc32_9.2 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.2: %SubobjectDestroy.WithSelf.Op.type.6870fd.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.2: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.2), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.70e: %SubobjectDestroy.type = facet_value %HasTrivialDestruction, (%custom_witness.b80ef6.2) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.e48: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.70e) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.3: type = fn_type @SubobjectDestroy.WithSelf.Op.loc32_9.3 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.3: %SubobjectDestroy.WithSelf.Op.type.6870fd.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.3: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.3), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.f0c: %SubobjectDestroy.type = facet_value %const.d0c, (%custom_witness.b80ef6.3) [concrete]
// CHECK:STDOUT:   %custom_witness.447: <witness> = custom_witness (), @TrivialDestroyImpl [concrete]
// CHECK:STDOUT:   %TrivialDestroy.facet.5fd: %TrivialDestroy.type = facet_value %HasTrivialDestruction, (%DestroyImpl.impl_witness.e48, %custom_witness.b80ef6.2, %custom_witness.447) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.5c2: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.2e5, @const.as.DestroyImpl.impl.783(%TrivialDestroy.facet.5fd) [concrete]
// CHECK:STDOUT:   %facet_value: %facet_type.399 = facet_value %const.d0c, (%Make.impl_witness.3de, %DestroyImpl.impl_witness.5c2, %custom_witness.b80ef6.3, %custom_witness.447) [concrete]
// CHECK:STDOUT:   %_.patt.020: %pattern_type.872 = ref_binding_pattern _ [concrete]
// CHECK:STDOUT:   %_.var_patt.11c: %pattern_type.872 = var_pattern %_.patt.020 [concrete]
// CHECK:STDOUT:   %.25d: type = fn_type_with_self_type %Make.WithSelf.Op.type.d81, %Make.facet.de6 [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .TrivialDestroy = %Core.TrivialDestroy
// CHECK:STDOUT:     .BitAndWith = %Core.BitAndWith
// CHECK:STDOUT:     .TrivialDestroyImpl = %Core.TrivialDestroyImpl
// CHECK:STDOUT:     .SubobjectDestroy = %Core.SubobjectDestroy
// CHECK:STDOUT:     .DestroyImpl = %Core.DestroyImpl
// CHECK:STDOUT:     .Destroy = %Core.Destroy
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.TrivialDestroy: type = import_ref Core//prelude/parts/destroy, TrivialDestroy, loaded [concrete = constants.%TrivialDestroy.type]
// CHECK:STDOUT:   %Core.BitAndWith: %BitAndWith.type.a06 = import_ref Core//prelude/parts/as, BitAndWith, loaded [concrete = constants.%BitAndWith.generic]
// CHECK:STDOUT:   %Core.TrivialDestroyImpl: type = import_ref Core//prelude/parts/destroy, TrivialDestroyImpl, loaded [concrete = constants.%TrivialDestroyImpl.type]
// CHECK:STDOUT:   %Core.SubobjectDestroy: type = import_ref Core//prelude/parts/destroy, SubobjectDestroy, loaded [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %Core.DestroyImpl: type = import_ref Core//prelude/parts/destroy, DestroyImpl, loaded [concrete = constants.%DestroyImpl.type]
// CHECK:STDOUT:   %Core.import_ref.2a0: @const.as.DestroyImpl.impl.783.%const.as.DestroyImpl.impl.Op.type (%const.as.DestroyImpl.impl.Op.type.101) = import_ref Core//prelude/parts/destroy, loc{{\d+_\d+}}, loaded [symbolic = @const.as.DestroyImpl.impl.783.%const.as.DestroyImpl.impl.Op (constants.%const.as.DestroyImpl.impl.Op.628)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.2e5 = impl_witness_table (%Core.import_ref.2a0), @const.as.DestroyImpl.impl.783 [concrete]
// CHECK:STDOUT:   %Core.import_ref.d14: @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op.type (%T.as_type.as.DestroyImpl.impl.Op.type.37b) = import_ref Core//prelude/parts/destroy, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op (constants.%T.as_type.as.DestroyImpl.impl.Op.ccd)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.a29 = impl_witness_table (%Core.import_ref.d14), @T.as_type.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Core.Destroy: type = import_ref Core//prelude/parts/destroy, Destroy, loaded [concrete = constants.%Destroy.type]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @DestroyGeneric(%T.loc24_28.2: %facet_type.399) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T.as_type.loc26_10.2: type = facet_access_type %T.loc24_28.1 [symbolic = %T.as_type.loc26_10.2 (constants.%T.as_type.264)]
// CHECK:STDOUT:   %require_complete: <witness> = require_complete_type %T.as_type.loc26_10.2 [symbolic = %require_complete (constants.%require_complete.c00)]
// CHECK:STDOUT:   %pattern_type: type = pattern_type %T.as_type.loc26_10.2 [symbolic = %pattern_type (constants.%pattern_type.efb)]
// CHECK:STDOUT:   %_.patt.loc26_8.2: @DestroyGeneric.%pattern_type (%pattern_type.efb) = ref_binding_pattern _ [symbolic = %_.patt.loc26_8.2 (constants.%_.patt.04f)]
// CHECK:STDOUT:   %_.var_patt.loc26_3.2: @DestroyGeneric.%pattern_type (%pattern_type.efb) = var_pattern %_.patt.loc26_8.2 [symbolic = %_.var_patt.loc26_3.2 (constants.%_.var_patt.d8a)]
// CHECK:STDOUT:   %Make.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc24_28.1, @Make [symbolic = %Make.lookup_impl_witness (constants.%Make.lookup_impl_witness)]
// CHECK:STDOUT:   %Make.facet.loc26_15.2: %Make.type = facet_value %T.as_type.loc26_10.2, (%Make.lookup_impl_witness) [symbolic = %Make.facet.loc26_15.2 (constants.%Make.facet.9af)]
// CHECK:STDOUT:   %Make.WithSelf.Op.type: type = fn_type @Make.WithSelf.Op, @Make.WithSelf(%Make.facet.loc26_15.2) [symbolic = %Make.WithSelf.Op.type (constants.%Make.WithSelf.Op.type.177)]
// CHECK:STDOUT:   %.loc26_15.2: type = fn_type_with_self_type %Make.WithSelf.Op.type, %Make.facet.loc26_15.2 [symbolic = %.loc26_15.2 (constants.%.612)]
// CHECK:STDOUT:   %impl.elem0.loc26_15.2: @DestroyGeneric.%.loc26_15.2 (%.612) = impl_witness_access %Make.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc26_15.2 (constants.%impl.elem0.fbd)]
// CHECK:STDOUT:   %specific_impl_fn.loc26_15.2: <specific function> = specific_impl_function %impl.elem0.loc26_15.2, @Make.WithSelf.Op(%Make.facet.loc26_15.2) [symbolic = %specific_impl_fn.loc26_15.2 (constants.%specific_impl_fn.c0b)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn() {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %_.var: ref @DestroyGeneric.%T.as_type.loc26_10.2 (%T.as_type.264) = var_storage %_.var_patt.loc26_3.1
// CHECK:STDOUT:     %T.ref.loc26_14: %facet_type.399 = name_ref T, %T.loc24_28.2 [symbolic = %T.loc24_28.1 (constants.%T.230)]
// CHECK:STDOUT:     %Make.ref.loc26: type = name_ref Make, file.%Make.decl [concrete = constants.%Make.type]
// CHECK:STDOUT:     %Op.ref: %Make.assoc_type = name_ref Op, @Make.WithSelf.%assoc0 [concrete = constants.%assoc0.3bd]
// CHECK:STDOUT:     %T.as_type.loc26_15: type = facet_access_type %T.ref.loc26_14 [symbolic = %T.as_type.loc26_10.2 (constants.%T.as_type.264)]
// CHECK:STDOUT:     %Make.facet.loc26_15.1: %Make.type = facet_value %T.as_type.loc26_15, (constants.%Make.lookup_impl_witness) [symbolic = %Make.facet.loc26_15.2 (constants.%Make.facet.9af)]
// CHECK:STDOUT:     %.loc26_15.1: %Make.type = converted %T.ref.loc26_14, %Make.facet.loc26_15.1 [symbolic = %Make.facet.loc26_15.2 (constants.%Make.facet.9af)]
// CHECK:STDOUT:     %impl.elem0.loc26_15.1: @DestroyGeneric.%.loc26_15.2 (%.612) = impl_witness_access constants.%Make.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc26_15.2 (constants.%impl.elem0.fbd)]
// CHECK:STDOUT:     %specific_impl_fn.loc26_15.1: <specific function> = specific_impl_function %impl.elem0.loc26_15.1, @Make.WithSelf.Op(constants.%Make.facet.9af) [symbolic = %specific_impl_fn.loc26_15.2 (constants.%specific_impl_fn.c0b)]
// CHECK:STDOUT:     %.loc26_3: ref @DestroyGeneric.%T.as_type.loc26_10.2 (%T.as_type.264) = splice_block %_.var {}
// CHECK:STDOUT:     %Make.WithSelf.Op.call: init @DestroyGeneric.%T.as_type.loc26_10.2 (%T.as_type.264) to %.loc26_3 = call %specific_impl_fn.loc26_15.1()
// CHECK:STDOUT:     assign %_.var, %Make.WithSelf.Op.call
// CHECK:STDOUT:     %.loc26_10.1: type = splice_block %.loc26_10.2 [symbolic = %T.as_type.loc26_10.2 (constants.%T.as_type.264)] {
// CHECK:STDOUT:       %T.ref.loc26_10: %facet_type.399 = name_ref T, %T.loc24_28.2 [symbolic = %T.loc24_28.1 (constants.%T.230)]
// CHECK:STDOUT:       %T.as_type.loc26_10.1: type = facet_access_type %T.ref.loc26_10 [symbolic = %T.as_type.loc26_10.2 (constants.%T.as_type.264)]
// CHECK:STDOUT:       %.loc26_10.2: type = converted %T.ref.loc26_10, %T.as_type.loc26_10.1 [symbolic = %T.as_type.loc26_10.2 (constants.%T.as_type.264)]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %_: ref @DestroyGeneric.%T.as_type.loc26_10.2 (%T.as_type.264) = wrapper_binding _, %_.var
// CHECK:STDOUT:     name_binding_decl {
// CHECK:STDOUT:       %_.patt.loc26_8.1: @DestroyGeneric.%pattern_type (%pattern_type.efb) = ref_binding_pattern _ [symbolic = %_.patt.loc26_8.2 (constants.%_.patt.04f)]
// CHECK:STDOUT:       %_.var_patt.loc26_3.1: @DestroyGeneric.%pattern_type (%pattern_type.efb) = var_pattern %_.patt.loc26_8.1 [symbolic = %_.var_patt.loc26_3.2 (constants.%_.var_patt.d8a)]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @Test() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Class.ref.loc32: type = name_ref Class, file.%Class [concrete = constants.%const.d0c]
// CHECK:STDOUT:   %Core.ref.loc32: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:   %SubobjectDestroy.ref: type = name_ref SubobjectDestroy, imports.%Core.SubobjectDestroy [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %SubobjectDestroy.facet: %SubobjectDestroy.type = facet_value %Class.ref.loc32, (constants.%custom_witness.b80ef6.3) [concrete = constants.%SubobjectDestroy.facet.f0c]
// CHECK:STDOUT:   %.loc32: %SubobjectDestroy.type = converted %Class.ref.loc32, %SubobjectDestroy.facet [concrete = constants.%SubobjectDestroy.facet.f0c]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc32_9.1(%self.param: ref %empty_struct_type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc32_9.2(%self.param: ref %HasTrivialDestruction) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc32_9.3(%self.param: ref %const.d0c) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: specific @DestroyGeneric(constants.%T.230) {
// CHECK:STDOUT:   %T.patt.loc24_28.2 => constants.%T.patt.49e
// CHECK:STDOUT:   %T.loc24_28.1 => constants.%T.230
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @DestroyGeneric(constants.%facet_value) {
// CHECK:STDOUT:   %T.patt.loc24_28.2 => constants.%T.patt.49e
// CHECK:STDOUT:   %T.loc24_28.1 => constants.%facet_value
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T.as_type.loc26_10.2 => constants.%const.d0c
// CHECK:STDOUT:   %require_complete => constants.%complete_type
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.872
// CHECK:STDOUT:   %_.patt.loc26_8.2 => constants.%_.patt.020
// CHECK:STDOUT:   %_.var_patt.loc26_3.2 => constants.%_.var_patt.11c
// CHECK:STDOUT:   %Make.lookup_impl_witness => constants.%Make.impl_witness.3de
// CHECK:STDOUT:   %Make.facet.loc26_15.2 => constants.%Make.facet.de6
// CHECK:STDOUT:   %Make.WithSelf.Op.type => constants.%Make.WithSelf.Op.type.d81
// CHECK:STDOUT:   %.loc26_15.2 => constants.%.25d
// CHECK:STDOUT:   %impl.elem0.loc26_15.2 => constants.%const.as.Make.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc26_15.2 => constants.%const.as.Make.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- trivial_const_partial.carbon = $trivial_const_partial
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %Base: type = class_type @Base [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %.edf: type = partial_type %Base [concrete]
// CHECK:STDOUT:   %const.6cc: type = const_type %.edf [concrete]
// CHECK:STDOUT:   %MakeConst.type: type = fn_type @MakeConst [concrete]
// CHECK:STDOUT:   %MakeConst: %MakeConst.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %DestroyImpl.type: type = facet_type <@DestroyImpl> [concrete]
// CHECK:STDOUT:   %TrivialDestroy.type: type = facet_type <@TrivialDestroy> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %TrivialDestroyImpl.type: type = facet_type <@TrivialDestroyImpl> [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.3: type = fn_type @SubobjectDestroy.WithSelf.Op.loc9_9.3 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.3: %SubobjectDestroy.WithSelf.Op.type.6870fd.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.3: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.3), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.e2e: %SubobjectDestroy.type = facet_value %const.6cc, (%custom_witness.b80ef6.3) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .SubobjectDestroy = %Core.SubobjectDestroy
// CHECK:STDOUT:     .DestroyImpl = %Core.DestroyImpl
// CHECK:STDOUT:     .Destroy = %Core.Destroy
// CHECK:STDOUT:     .TrivialDestroy = %Core.TrivialDestroy
// CHECK:STDOUT:     .TrivialDestroyImpl = %Core.TrivialDestroyImpl
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.SubobjectDestroy: type = import_ref Core//prelude/parts/destroy, SubobjectDestroy, loaded [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %Core.DestroyImpl: type = import_ref Core//prelude/parts/destroy, DestroyImpl, loaded [concrete = constants.%DestroyImpl.type]
// CHECK:STDOUT:   %Core.Destroy: type = import_ref Core//prelude/parts/destroy, Destroy, loaded [concrete = constants.%Destroy.type]
// CHECK:STDOUT:   %Core.TrivialDestroy: type = import_ref Core//prelude/parts/destroy, TrivialDestroy, loaded [concrete = constants.%TrivialDestroy.type]
// CHECK:STDOUT:   %Core.TrivialDestroyImpl: type = import_ref Core//prelude/parts/destroy, TrivialDestroyImpl, loaded [concrete = constants.%TrivialDestroyImpl.type]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @Test() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Const.ref.loc9: type = name_ref Const, file.%Const [concrete = constants.%const.6cc]
// CHECK:STDOUT:   %Core.ref.loc9: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:   %SubobjectDestroy.ref: type = name_ref SubobjectDestroy, imports.%Core.SubobjectDestroy [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %SubobjectDestroy.facet: %SubobjectDestroy.type = facet_value %Const.ref.loc9, (constants.%custom_witness.b80ef6.3) [concrete = constants.%SubobjectDestroy.facet.e2e]
// CHECK:STDOUT:   %.loc9: %SubobjectDestroy.type = converted %Const.ref.loc9, %SubobjectDestroy.facet [concrete = constants.%SubobjectDestroy.facet.e2e]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %MakeConst.ref: %MakeConst.type = name_ref MakeConst, file.%MakeConst.decl [concrete = constants.%MakeConst]
// CHECK:STDOUT:   %.loc16_13.1: ref %const.6cc = temporary_storage
// CHECK:STDOUT:   %MakeConst.call: init %const.6cc to %.loc16_13.1 = call %MakeConst.ref()
// CHECK:STDOUT:   %.loc16_13.2: ref %const.6cc = temporary %.loc16_13.1, %MakeConst.call
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc9_9.1(%self.param: ref %empty_struct_type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc9_9.2(%self.param: ref %.edf) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc9_9.3(%self.param: ref %const.6cc) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: --- fail_todo_trivial_const_abstract_class.carbon = $fail_todo_trivial_const_abstract_class
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %TrivialAbstract: type = class_type @TrivialAbstract [concrete]
// CHECK:STDOUT:   %const: type = const_type %TrivialAbstract [concrete]
// CHECK:STDOUT:   %Make.type: type = fn_type @Make [concrete]
// CHECK:STDOUT:   %Make: %Make.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %DestroyImpl.type: type = facet_type <@DestroyImpl> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %TrivialDestroy.type: type = facet_type <@TrivialDestroy> [concrete]
// CHECK:STDOUT:   %TrivialDestroyImpl.type: type = facet_type <@TrivialDestroyImpl> [concrete]
// CHECK:STDOUT:   %StaticDestroy.type: type = fn_type @StaticDestroy [concrete]
// CHECK:STDOUT:   %StaticDestroy: %StaticDestroy.type = struct_value () [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .SubobjectDestroy = %Core.SubobjectDestroy
// CHECK:STDOUT:     .DestroyImpl = %Core.DestroyImpl
// CHECK:STDOUT:     .Destroy = %Core.Destroy
// CHECK:STDOUT:     .TrivialDestroy = %Core.TrivialDestroy
// CHECK:STDOUT:     .TrivialDestroyImpl = %Core.TrivialDestroyImpl
// CHECK:STDOUT:     .StaticDestroy = %Core.StaticDestroy
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.SubobjectDestroy: type = import_ref Core//prelude/parts/destroy, SubobjectDestroy, loaded [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %Core.DestroyImpl: type = import_ref Core//prelude/parts/destroy, DestroyImpl, loaded [concrete = constants.%DestroyImpl.type]
// CHECK:STDOUT:   %Core.Destroy: type = import_ref Core//prelude/parts/destroy, Destroy, loaded [concrete = constants.%Destroy.type]
// CHECK:STDOUT:   %Core.TrivialDestroy: type = import_ref Core//prelude/parts/destroy, TrivialDestroy, loaded [concrete = constants.%TrivialDestroy.type]
// CHECK:STDOUT:   %Core.TrivialDestroyImpl: type = import_ref Core//prelude/parts/destroy, TrivialDestroyImpl, loaded [concrete = constants.%TrivialDestroyImpl.type]
// CHECK:STDOUT:   %Core.StaticDestroy: %StaticDestroy.type = import_ref Core//prelude/parts/destroy, StaticDestroy, loaded [concrete = constants.%StaticDestroy]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @Test() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Const.ref.loc20: type = name_ref Const, file.%Const [concrete = constants.%const]
// CHECK:STDOUT:   %Core.ref.loc20: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:   %SubobjectDestroy.ref: type = name_ref SubobjectDestroy, imports.%Core.SubobjectDestroy [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %x.var: ref <error> = var_storage %x.var_patt [concrete = <error>]
// CHECK:STDOUT:   %Make.ref: %Make.type = name_ref Make, file.%Make.decl [concrete = constants.%Make]
// CHECK:STDOUT:   %Make.call: init <error> = call %Make.ref()
// CHECK:STDOUT:   assign %x.var, <error>
// CHECK:STDOUT:   %Const.ref.loc72: type = name_ref Const, file.%Const [concrete = constants.%const]
// CHECK:STDOUT:   %x: <error> = wrapper_binding x, <error> [concrete = <error>]
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %x.patt: <error> = ref_binding_pattern x [concrete = <error>]
// CHECK:STDOUT:     %x.var_patt: <error> = var_pattern %x.patt [concrete = <error>]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
