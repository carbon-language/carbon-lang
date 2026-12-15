// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/destroy.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/impl/custom_witness/destruction/nontrivial/const.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/impl/custom_witness/destruction/nontrivial/const.carbon

// --- types.carbon
library "[[@TEST_NAME]]";

// `HasNonTrivialDestruction.(SubobjectDestroy.Op)` is a no-op because it
// doesn't have any fields that require it to be non-trivial.
// Similarly for other types like this.
class HasNonTrivialDestruction {
  impl as Core.DestroyImpl {
    fn Op(unused self) {}
  }
}

// --- fail_todo_nontrivial_const_struct.carbon
library "[[@TEST_NAME]]";

import library "types";

// TODO: `const {.x: HasNonTrivialDestruction}` not supported yet.
alias Struct = const {.x: HasNonTrivialDestruction};
fn MakeStruct() -> Struct;

fn Test() {
  //@dump-sem-ir-begin
  // CHECK:STDERR:        ╭─┤ fail_todo_nontrivial_const_struct.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   Struct as Core.SubobjectDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: type `const {.x: HasNonTrivialDestruction}` does not support
  // CHECK:STDERR:        ·      ┃        qualified expressions
  // CHECK:STDERR:        ·      ┃        [QualifiedExprUnsupported]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Struct as Core.SubobjectDestroy;
  //@dump-sem-ir-end

  Struct as Core.Destroy;

  //@dump-sem-ir-begin
  MakeStruct();
  //@dump-sem-ir-end
}

// --- fail_todo_nontrivial_const_tuple.carbon
library "[[@TEST_NAME]]";

// TODO: const tuples are apparently not correctly indexed in
// `MakeSubobjectDestroyOpBody`.

import library "types";

alias Tuple = const (HasNonTrivialDestruction,);
fn Make() -> Tuple;

fn Test() {
  //@dump-sem-ir-begin
  // CHECK:STDERR:        ╭─┤ fail_todo_nontrivial_const_tuple.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   Tuple as Core.SubobjectDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: type `const (HasNonTrivialDestruction,)` does not support tuple
  // CHECK:STDERR:        ·      ┃        indexing; only tuples can be indexed that way
  // CHECK:STDERR:        ·      ┃        [TupleIndexOnANonTupleType]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Tuple as Core.SubobjectDestroy;
  //@dump-sem-ir-end

  Tuple as Core.Destroy;

  //@dump-sem-ir-begin
  var unused x: Tuple = Make();
  //@dump-sem-ir-end
}

// --- nontrivial_tuple_with_const_element.carbon
library "[[@TEST_NAME]]";

import library "types";

alias Tuple = (const HasNonTrivialDestruction,);
fn Make() -> Tuple;

fn Test() {
  //@dump-sem-ir-begin
  Tuple as Core.SubobjectDestroy;
  //@dump-sem-ir-end

  Tuple as Core.Destroy;

  //@dump-sem-ir-begin
  var unused x: Tuple = Make();
  //@dump-sem-ir-end
}

// --- nontrivial_const_adapter.carbon
library "[[@TEST_NAME]]";

import library "types";

class Adapter {
  adapt HasNonTrivialDestruction;
}

alias Const = const Adapter;
fn MakeConst() -> Const;

fn Test() {
  //@dump-sem-ir-begin
  Const as Core.SubobjectDestroy;
  //@dump-sem-ir-end

  Const as Core.Destroy;

  //@dump-sem-ir-begin
  MakeConst();
  //@dump-sem-ir-end
}

// --- nontrivial_const_class.carbon
library "[[@TEST_NAME]]";

import library "types";

alias Class = const HasNonTrivialDestruction;
fn MakeClass() -> Class;

fn Test() {
  //@dump-sem-ir-begin
  Class as Core.SubobjectDestroy;
  //@dump-sem-ir-end

  Class as Core.Destroy;

  //@dump-sem-ir-begin
  MakeClass();
  //@dump-sem-ir-end
}

// --- nontrivial_const_class_with_field.carbon
library "[[@TEST_NAME]]";

import library "types";

class C {
  var x: HasNonTrivialDestruction;

  impl as Core.DestroyImpl {
    fn Op(unused ref self) {}
  }
}

alias Class = const C;
fn MakeClass() -> Class;

fn Test() {
  //@dump-sem-ir-begin
  Class as Core.SubobjectDestroy;
  //@dump-sem-ir-end

  Class as Core.Destroy;

  //@dump-sem-ir-begin
  MakeClass();
  //@dump-sem-ir-end
}

// --- nontrivial_const_generic.carbon
library "[[@TEST_NAME]]";

import library "types";

alias Class = const HasNonTrivialDestruction;
fn MakeClass() -> Class*;

fn DestroyGeneric[T: Core.Destroy](ref x: T) {
  // Explicitly call `Core.StaticDestroy` so destruction happens inside the
  // generic body through the `T: Core.Destroy` witness rather than at the
  // concrete call site (as happens for a `var` parameter).
  //@dump-sem-ir-begin
  Core.StaticDestroy(ref x);
  //@dump-sem-ir-end
}

fn Test(p: Class*) {
  //@dump-sem-ir-begin
  Class as Core.SubobjectDestroy;
  //@dump-sem-ir-end

  Class as Core.Destroy;
  DestroyGeneric(ref *p);
}

// --- nontrivial_const_partial.carbon
library "[[@TEST_NAME]]";

import library "types";

base class Base {
  var x: HasNonTrivialDestruction;
}

alias Const = const (partial Base);
fn MakeConst() -> Const;

fn Test() {
  //@dump-sem-ir-begin
  Const as Core.SubobjectDestroy;
  //@dump-sem-ir-end

  Const as Core.Destroy;

  //@dump-sem-ir-begin
  MakeConst();
  //@dump-sem-ir-end
}

// --- nontrivial_const_dynamic_class.carbon
library "[[@TEST_NAME]]";

base class NonTrivialDynamicClass {
  virtual fn F(self);

  impl as Core.DestroyImpl {
    fn Op(unused self) {}
  }
}

alias Class = const NonTrivialDynamicClass;
fn MakeClass() -> Class;

fn Test() {
  //@dump-sem-ir-begin
  Class as Core.SubobjectDestroy;
  //@dump-sem-ir-end

  Class as Core.Destroy;

  //@dump-sem-ir-begin
  MakeClass();
  //@dump-sem-ir-end
}

// --- fail_todo_nontrivial_const_abstract_class.carbon
library "[[@TEST_NAME]]";

// TODO: Support destroying classes that derive from abstract types.

abstract class NonTrivialAbstract {
  impl as Core.DestroyImpl {
    fn Op(unused self) {}
  }
}

alias Const = const NonTrivialAbstract;
fn Make() -> Const;

fn Test() {
  //@dump-sem-ir-begin
  // CHECK:STDERR:        ╭─┤ fail_todo_nontrivial_const_abstract_class.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   Const as Core.SubobjectDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `Const` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.SubobjectDestroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Const as Core.SubobjectDestroy;
  //@dump-sem-ir-end

  // CHECK:STDERR:        ╭─┤ fail_todo_nontrivial_const_abstract_class.carbon:[[@LINE+7]]:3
  // CHECK:STDERR: ->     │   Const as Core.Destroy;
  // CHECK:STDERR:        ·   ━┳━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·    ┗━━┫ error: cannot convert type `Const` into type implementing `Core.Destroy`
  // CHECK:STDERR:        ·       ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Const as Core.Destroy;

  //@dump-sem-ir-begin
  // CHECK:STDERR:        ╭─┤ fail_todo_nontrivial_const_abstract_class.carbon:[[@LINE+30]]:17
  // CHECK:STDERR:        │ abstract class NonTrivialAbstract {
  // CHECK:STDERR:        · ─────────────────┬─────────────────
  // CHECK:STDERR:        ·                  ╰──┤ uses class that was declared abstract here
  // CHECK:STDERR:        ·                     │ [ClassAbstractHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   var unused x: Const = Make();
  // CHECK:STDERR:        ·                 ┳━━━━
  // CHECK:STDERR:        ·                 ┗━━┫ error: binding pattern has abstract type
  // CHECK:STDERR:        ·                    ┃        `const NonTrivialAbstract` in `var` pattern
  // CHECK:STDERR:        ·                    ┃        [AbstractTypeInVarPattern]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  // CHECK:STDERR:        ╭─┤ fail_todo_nontrivial_const_abstract_class.carbon:[[@LINE+17]]:25
  // CHECK:STDERR:        │ abstract class NonTrivialAbstract {
  // CHECK:STDERR:        · ─────────────────┬─────────────────
  // CHECK:STDERR:        ·                  ╰──┤ uses class that was declared abstract here
  // CHECK:STDERR:        ·                     │ [ClassAbstractHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        │ fn Make() -> Const;
  // CHECK:STDERR:        ·           ────┬───
  // CHECK:STDERR:        ·               ╰──┤ return type declared here [IncompleteReturnTypeHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   var unused x: Const = Make();
  // CHECK:STDERR:        ·                         ┳━━━━━
  // CHECK:STDERR:        ·                         ┗━━┫ error: function returns abstract type
  // CHECK:STDERR:        ·                            ┃        `const NonTrivialAbstract`
  // CHECK:STDERR:        ·                            ┃        [AbstractTypeInFunctionReturnType]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  var unused x: Const = Make();
  //@dump-sem-ir-end
}

// --- fail_todo_nontrivial_const_class_derived_from_nontrivial_abstract.carbon
library "[[@TEST_NAME]]";

// TODO: Support destroying classes that derive from abstract types.

abstract class NonTrivialAbstract {
  impl as Core.DestroyImpl {
    fn Op(unused self) {}
  }
}

class Derived {
  extend base: NonTrivialAbstract;
}

alias Class = const Derived;
fn MakeClass() -> Class;

fn Test() {
  //@dump-sem-ir-begin
  // CHECK:STDERR:        ╭─┤ fail_todo_nontrivial_const_class_derived_from_nontrivial_abstract.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   Class as Core.SubobjectDestroy;
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `Class` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.SubobjectDestroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Class as Core.SubobjectDestroy;
  //@dump-sem-ir-end

  // CHECK:STDERR:        ╭─┤ fail_todo_nontrivial_const_class_derived_from_nontrivial_abstract.carbon:[[@LINE+7]]:3
  // CHECK:STDERR: ->     │   Class as Core.Destroy;
  // CHECK:STDERR:        ·   ━┳━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·    ┗━━┫ error: cannot convert type `Class` into type implementing `Core.Destroy`
  // CHECK:STDERR:        ·       ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Class as Core.Destroy;

  //@dump-sem-ir-begin
  // CHECK:STDERR:        ╭─┤ fail_todo_nontrivial_const_class_derived_from_nontrivial_abstract.carbon:[[@LINE+14]]:3
  // CHECK:STDERR: ->     │   MakeClass();
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `const Derived` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.Destroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        ├─┤ min_prelude/parts/destroy.carbon
  // CHECK:STDERR:        │ fn StaticDestroy[T: Destroy](ref t: T) {
  // CHECK:STDERR:        ·    ──────┬──────
  // CHECK:STDERR:        ·          ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·             │ [DeductionGenericHere]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  MakeClass();
  //@dump-sem-ir-end
}

// CHECK:STDOUT: --- fail_todo_nontrivial_const_struct.carbon = $fail_todo_nontrivial_const_struct
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction: type = class_type @HasNonTrivialDestruction [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %struct_type.x.11f: type = struct_type {.x: %HasNonTrivialDestruction} [concrete]
// CHECK:STDOUT:   %const.937: type = const_type %struct_type.x.11f [concrete]
// CHECK:STDOUT:   %MakeStruct.type: type = fn_type @MakeStruct [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %MakeStruct: %MakeStruct.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %DestroyImpl.type: type = facet_type <@DestroyImpl> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %TrivialDestroyImpl.type: type = facet_type <@TrivialDestroyImpl> [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.2: type = fn_type @SubobjectDestroy.WithSelf.Op.loc19_10.2 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.2: %SubobjectDestroy.WithSelf.Op.type.6870fd.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.2: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.2), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.8d4: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.107 [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type: type = fn_type @HasNonTrivialDestruction.as.DestroyImpl.impl.Op [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction.as.DestroyImpl.impl.Op: %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %StaticDestroy.type: type = fn_type @StaticDestroy [concrete]
// CHECK:STDOUT:   %StaticDestroy: %StaticDestroy.type = struct_value () [concrete]
// CHECK:STDOUT:   %Destroy.facet.39f: %Destroy.type = facet_value %HasNonTrivialDestruction, (%custom_witness.b80ef6.2, %DestroyImpl.impl_witness.8d4) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.4: type = fn_type @SubobjectDestroy.WithSelf.Op.loc19_10.4 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.4: %SubobjectDestroy.WithSelf.Op.type.6870fd.4 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.4: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.4), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.f04: %SubobjectDestroy.type = facet_value %const.937, (%custom_witness.b80ef6.4) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .SubobjectDestroy = %Core.SubobjectDestroy
// CHECK:STDOUT:     .DestroyImpl = %Core.DestroyImpl
// CHECK:STDOUT:     .TrivialDestroyImpl = %Core.TrivialDestroyImpl
// CHECK:STDOUT:     .StaticDestroy = %Core.StaticDestroy
// CHECK:STDOUT:     .Destroy = %Core.Destroy
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.SubobjectDestroy: type = import_ref Core//prelude/parts/destroy, SubobjectDestroy, loaded [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %Core.DestroyImpl: type = import_ref Core//prelude/parts/destroy, DestroyImpl, loaded [concrete = constants.%DestroyImpl.type]
// CHECK:STDOUT:   %Main.import_ref.546: %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type = import_ref Main//types, loc8_24, loaded [concrete = constants.%HasNonTrivialDestruction.as.DestroyImpl.impl.Op]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.107 = impl_witness_table (%Main.import_ref.546), @HasNonTrivialDestruction.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Core.TrivialDestroyImpl: type = import_ref Core//prelude/parts/destroy, TrivialDestroyImpl, loaded [concrete = constants.%TrivialDestroyImpl.type]
// CHECK:STDOUT:   %Core.StaticDestroy: %StaticDestroy.type = import_ref Core//prelude/parts/destroy, StaticDestroy, loaded [concrete = constants.%StaticDestroy]
// CHECK:STDOUT:   %Core.Destroy: type = import_ref Core//prelude/parts/destroy, Destroy, loaded [concrete = constants.%Destroy.type]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @Test() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Struct.ref.loc19: type = name_ref Struct, file.%Struct [concrete = constants.%const.937]
// CHECK:STDOUT:   %Core.ref.loc19: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:   %SubobjectDestroy.ref: type = name_ref SubobjectDestroy, imports.%Core.SubobjectDestroy [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %SubobjectDestroy.facet: %SubobjectDestroy.type = facet_value %Struct.ref.loc19, (constants.%custom_witness.b80ef6.4) [concrete = constants.%SubobjectDestroy.facet.f04]
// CHECK:STDOUT:   %.loc19: %SubobjectDestroy.type = converted %Struct.ref.loc19, %SubobjectDestroy.facet [concrete = constants.%SubobjectDestroy.facet.f04]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %MakeStruct.ref: %MakeStruct.type = name_ref MakeStruct, file.%MakeStruct.decl [concrete = constants.%MakeStruct]
// CHECK:STDOUT:   %MakeStruct.call: init %const.937 = call %MakeStruct.ref()
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc19_10.1(%self.param: ref %empty_struct_type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc19_10.2(%self.param: ref %HasNonTrivialDestruction) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc19_10.3(%self.param: ref %struct_type.x.11f) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %.loc19_10.1: ref %HasNonTrivialDestruction = struct_access %self.param, element0
// CHECK:STDOUT:   %Destroy.facet.loc19_10.1: %Destroy.type = facet_value constants.%HasNonTrivialDestruction, (constants.%custom_witness.b80ef6.2, constants.%DestroyImpl.impl_witness.8d4) [concrete = constants.%Destroy.facet.39f]
// CHECK:STDOUT:   %.loc19_10.2: %Destroy.type = converted constants.%HasNonTrivialDestruction, %Destroy.facet.loc19_10.1 [concrete = constants.%Destroy.facet.39f]
// CHECK:STDOUT:   %Destroy.facet.loc19_10.2: %Destroy.type = facet_value constants.%HasNonTrivialDestruction, (constants.%custom_witness.b80ef6.2, constants.%DestroyImpl.impl_witness.8d4) [concrete = constants.%Destroy.facet.39f]
// CHECK:STDOUT:   %.loc19_10.3: %Destroy.type = converted constants.%HasNonTrivialDestruction, %Destroy.facet.loc19_10.2 [concrete = constants.%Destroy.facet.39f]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%.loc19_10.1)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc19_10.4(%self.param: ref %const.937) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- fail_todo_nontrivial_const_tuple.carbon = $fail_todo_nontrivial_const_tuple
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction: type = class_type @HasNonTrivialDestruction [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %tuple.type.050: type = tuple_type (%HasNonTrivialDestruction) [concrete]
// CHECK:STDOUT:   %const.05f: type = const_type %tuple.type.050 [concrete]
// CHECK:STDOUT:   %pattern_type.bf2: type = pattern_type %const.05f [concrete]
// CHECK:STDOUT:   %Make.type: type = fn_type @Make [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %Make: %Make.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %DestroyImpl.type: type = facet_type <@DestroyImpl> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %TrivialDestroyImpl.type: type = facet_type <@TrivialDestroyImpl> [concrete]
// CHECK:STDOUT:   %T.d3e: %Destroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %const.as.DestroyImpl.impl.Op.type.e42: type = fn_type @const.as.DestroyImpl.impl.Op.2, @const.as.DestroyImpl.impl.285(%T.d3e) [symbolic]
// CHECK:STDOUT:   %const.as.DestroyImpl.impl.Op.878: %const.as.DestroyImpl.impl.Op.type.e42 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.c7a: %SubobjectDestroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.type.37b: type = fn_type @T.as_type.as.DestroyImpl.impl.Op, @T.as_type.as.DestroyImpl.impl(%T.c7a) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.ccd: %T.as_type.as.DestroyImpl.impl.Op.type.37b = struct_value () [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.2: type = fn_type @SubobjectDestroy.WithSelf.Op.loc21_9.2 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.2: %SubobjectDestroy.WithSelf.Op.type.6870fd.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.2: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.2), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.8d4: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.107 [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type: type = fn_type @HasNonTrivialDestruction.as.DestroyImpl.impl.Op [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction.as.DestroyImpl.impl.Op: %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.3: type = fn_type @SubobjectDestroy.WithSelf.Op.loc21_9.3 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.3: %SubobjectDestroy.WithSelf.Op.type.6870fd.3 = struct_value () [concrete]
// CHECK:STDOUT:   %int_0: Core.IntLiteral = int_value 0 [concrete]
// CHECK:STDOUT:   %StaticDestroy.type: type = fn_type @StaticDestroy [concrete]
// CHECK:STDOUT:   %StaticDestroy: %StaticDestroy.type = struct_value () [concrete]
// CHECK:STDOUT:   %Destroy.facet.39f: %Destroy.type = facet_value %HasNonTrivialDestruction, (%custom_witness.b80ef6.2, %DestroyImpl.impl_witness.8d4) [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.3: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.3), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.803: %SubobjectDestroy.type = facet_value %tuple.type.050, (%custom_witness.b80ef6.3) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.4: type = fn_type @SubobjectDestroy.WithSelf.Op.loc21_9.4 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.4: %SubobjectDestroy.WithSelf.Op.type.6870fd.4 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.4: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.4), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.a23: %SubobjectDestroy.type = facet_value %const.05f, (%custom_witness.b80ef6.4) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.2cb: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.803) [concrete]
// CHECK:STDOUT:   %Destroy.facet.81e: %Destroy.type = facet_value %tuple.type.050, (%custom_witness.b80ef6.3, %DestroyImpl.impl_witness.2cb) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.d24: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.524, @const.as.DestroyImpl.impl.285(%Destroy.facet.81e) [concrete]
// CHECK:STDOUT:   %Destroy.facet.1d3: %Destroy.type = facet_value %const.05f, (%custom_witness.b80ef6.4, %DestroyImpl.impl_witness.d24) [concrete]
// CHECK:STDOUT:   %x.patt: %pattern_type.bf2 = ref_binding_pattern x [concrete]
// CHECK:STDOUT:   %x.var_patt: %pattern_type.bf2 = var_pattern %x.patt [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .SubobjectDestroy = %Core.SubobjectDestroy
// CHECK:STDOUT:     .DestroyImpl = %Core.DestroyImpl
// CHECK:STDOUT:     .TrivialDestroyImpl = %Core.TrivialDestroyImpl
// CHECK:STDOUT:     .StaticDestroy = %Core.StaticDestroy
// CHECK:STDOUT:     .Destroy = %Core.Destroy
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.SubobjectDestroy: type = import_ref Core//prelude/parts/destroy, SubobjectDestroy, loaded [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %Core.DestroyImpl: type = import_ref Core//prelude/parts/destroy, DestroyImpl, loaded [concrete = constants.%DestroyImpl.type]
// CHECK:STDOUT:   %Core.import_ref.55b: @const.as.DestroyImpl.impl.285.%const.as.DestroyImpl.impl.Op.type (%const.as.DestroyImpl.impl.Op.type.e42) = import_ref Core//prelude/parts/destroy, loc{{\d+_\d+}}, loaded [symbolic = @const.as.DestroyImpl.impl.285.%const.as.DestroyImpl.impl.Op (constants.%const.as.DestroyImpl.impl.Op.878)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.524 = impl_witness_table (%Core.import_ref.55b), @const.as.DestroyImpl.impl.285 [concrete]
// CHECK:STDOUT:   %Core.import_ref.d14: @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op.type (%T.as_type.as.DestroyImpl.impl.Op.type.37b) = import_ref Core//prelude/parts/destroy, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op (constants.%T.as_type.as.DestroyImpl.impl.Op.ccd)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.a29 = impl_witness_table (%Core.import_ref.d14), @T.as_type.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Main.import_ref.546: %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type = import_ref Main//types, loc8_24, loaded [concrete = constants.%HasNonTrivialDestruction.as.DestroyImpl.impl.Op]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.107 = impl_witness_table (%Main.import_ref.546), @HasNonTrivialDestruction.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Core.TrivialDestroyImpl: type = import_ref Core//prelude/parts/destroy, TrivialDestroyImpl, loaded [concrete = constants.%TrivialDestroyImpl.type]
// CHECK:STDOUT:   %Core.StaticDestroy: %StaticDestroy.type = import_ref Core//prelude/parts/destroy, StaticDestroy, loaded [concrete = constants.%StaticDestroy]
// CHECK:STDOUT:   %Core.Destroy: type = import_ref Core//prelude/parts/destroy, Destroy, loaded [concrete = constants.%Destroy.type]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @Test() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Tuple.ref.loc21: type = name_ref Tuple, file.%Tuple [concrete = constants.%const.05f]
// CHECK:STDOUT:   %Core.ref.loc21: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:   %SubobjectDestroy.ref: type = name_ref SubobjectDestroy, imports.%Core.SubobjectDestroy [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %SubobjectDestroy.facet: %SubobjectDestroy.type = facet_value %Tuple.ref.loc21, (constants.%custom_witness.b80ef6.4) [concrete = constants.%SubobjectDestroy.facet.a23]
// CHECK:STDOUT:   %.loc21: %SubobjectDestroy.type = converted %Tuple.ref.loc21, %SubobjectDestroy.facet [concrete = constants.%SubobjectDestroy.facet.a23]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %x.var: ref %const.05f = var_storage %x.var_patt
// CHECK:STDOUT:   %Make.ref: %Make.type = name_ref Make, file.%Make.decl [concrete = constants.%Make]
// CHECK:STDOUT:   %Make.call: init %const.05f = call %Make.ref()
// CHECK:STDOUT:   assign %x.var, %Make.call
// CHECK:STDOUT:   %Tuple.ref.loc27: type = name_ref Tuple, file.%Tuple [concrete = constants.%const.05f]
// CHECK:STDOUT:   %x: ref %const.05f = wrapper_binding x, %x.var
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %x.patt: %pattern_type.bf2 = ref_binding_pattern x [concrete = constants.%x.patt]
// CHECK:STDOUT:     %x.var_patt: %pattern_type.bf2 = var_pattern %x.patt [concrete = constants.%x.var_patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Destroy.facet.loc27_3.1: %Destroy.type = facet_value constants.%const.05f, (constants.%custom_witness.b80ef6.4, constants.%DestroyImpl.impl_witness.d24) [concrete = constants.%Destroy.facet.1d3]
// CHECK:STDOUT:   %.loc27_3.1: %Destroy.type = converted constants.%const.05f, %Destroy.facet.loc27_3.1 [concrete = constants.%Destroy.facet.1d3]
// CHECK:STDOUT:   %Destroy.facet.loc27_3.2: %Destroy.type = facet_value constants.%const.05f, (constants.%custom_witness.b80ef6.4, constants.%DestroyImpl.impl_witness.d24) [concrete = constants.%Destroy.facet.1d3]
// CHECK:STDOUT:   %.loc27_3.2: %Destroy.type = converted constants.%const.05f, %Destroy.facet.loc27_3.2 [concrete = constants.%Destroy.facet.1d3]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%x.var)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc21_9.1(%self.param: ref %empty_struct_type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc21_9.2(%self.param: ref %HasNonTrivialDestruction) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc21_9.3(%self.param: ref %tuple.type.050) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %int_0: Core.IntLiteral = int_value 0 [concrete = constants.%int_0]
// CHECK:STDOUT:   %tuple.elem0: ref %HasNonTrivialDestruction = tuple_access %self.param, element0
// CHECK:STDOUT:   %Destroy.facet.loc21_9.1: %Destroy.type = facet_value constants.%HasNonTrivialDestruction, (constants.%custom_witness.b80ef6.2, constants.%DestroyImpl.impl_witness.8d4) [concrete = constants.%Destroy.facet.39f]
// CHECK:STDOUT:   %.loc21_9.1: %Destroy.type = converted constants.%HasNonTrivialDestruction, %Destroy.facet.loc21_9.1 [concrete = constants.%Destroy.facet.39f]
// CHECK:STDOUT:   %Destroy.facet.loc21_9.2: %Destroy.type = facet_value constants.%HasNonTrivialDestruction, (constants.%custom_witness.b80ef6.2, constants.%DestroyImpl.impl_witness.8d4) [concrete = constants.%Destroy.facet.39f]
// CHECK:STDOUT:   %.loc21_9.2: %Destroy.type = converted constants.%HasNonTrivialDestruction, %Destroy.facet.loc21_9.2 [concrete = constants.%Destroy.facet.39f]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%tuple.elem0)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc21_9.4(%self.param: ref %const.05f) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %int_0: Core.IntLiteral = int_value 0 [concrete = constants.%int_0]
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- nontrivial_tuple_with_const_element.carbon = $nontrivial_tuple_with_const_element
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction: type = class_type @HasNonTrivialDestruction [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %const.85d: type = const_type %HasNonTrivialDestruction [concrete]
// CHECK:STDOUT:   %tuple.type.ad0: type = tuple_type (type) [concrete]
// CHECK:STDOUT:   %tuple: %tuple.type.ad0 = tuple_value (%const.85d) [concrete]
// CHECK:STDOUT:   %tuple.type.ae8: type = tuple_type (%const.85d) [concrete]
// CHECK:STDOUT:   %pattern_type.28a: type = pattern_type %tuple.type.ae8 [concrete]
// CHECK:STDOUT:   %Make.type: type = fn_type @Make [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %Make: %Make.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %DestroyImpl.type: type = facet_type <@DestroyImpl> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %TrivialDestroyImpl.type: type = facet_type <@TrivialDestroyImpl> [concrete]
// CHECK:STDOUT:   %T.d3e: %Destroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %const.as.DestroyImpl.impl.Op.type.e42: type = fn_type @const.as.DestroyImpl.impl.Op.2, @const.as.DestroyImpl.impl.285(%T.d3e) [symbolic]
// CHECK:STDOUT:   %const.as.DestroyImpl.impl.Op.878: %const.as.DestroyImpl.impl.Op.type.e42 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.c7a: %SubobjectDestroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.type.37b: type = fn_type @T.as_type.as.DestroyImpl.impl.Op, @T.as_type.as.DestroyImpl.impl(%T.c7a) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.ccd: %T.as_type.as.DestroyImpl.impl.Op.type.37b = struct_value () [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.2: type = fn_type @SubobjectDestroy.WithSelf.Op.loc10_9.2 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.2: %SubobjectDestroy.WithSelf.Op.type.6870fd.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.2: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.2), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.8d4: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.107 [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type: type = fn_type @HasNonTrivialDestruction.as.DestroyImpl.impl.Op [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction.as.DestroyImpl.impl.Op: %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.3: type = fn_type @SubobjectDestroy.WithSelf.Op.loc10_9.3 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.3: %SubobjectDestroy.WithSelf.Op.type.6870fd.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.3: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.3), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.4: type = fn_type @SubobjectDestroy.WithSelf.Op.loc10_9.4 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.4: %SubobjectDestroy.WithSelf.Op.type.6870fd.4 = struct_value () [concrete]
// CHECK:STDOUT:   %int_0: Core.IntLiteral = int_value 0 [concrete]
// CHECK:STDOUT:   %StaticDestroy.type: type = fn_type @StaticDestroy [concrete]
// CHECK:STDOUT:   %StaticDestroy: %StaticDestroy.type = struct_value () [concrete]
// CHECK:STDOUT:   %Destroy.facet.39f: %Destroy.type = facet_value %HasNonTrivialDestruction, (%custom_witness.b80ef6.2, %DestroyImpl.impl_witness.8d4) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.584: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.524, @const.as.DestroyImpl.impl.285(%Destroy.facet.39f) [concrete]
// CHECK:STDOUT:   %Destroy.facet.2ce: %Destroy.type = facet_value %const.85d, (%custom_witness.b80ef6.3, %DestroyImpl.impl_witness.584) [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.4: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.4), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.d26: %SubobjectDestroy.type = facet_value %tuple.type.ae8, (%custom_witness.b80ef6.4) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.ea0: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.d26) [concrete]
// CHECK:STDOUT:   %Destroy.facet.456: %Destroy.type = facet_value %tuple.type.ae8, (%custom_witness.b80ef6.4, %DestroyImpl.impl_witness.ea0) [concrete]
// CHECK:STDOUT:   %x.patt: %pattern_type.28a = ref_binding_pattern x [concrete]
// CHECK:STDOUT:   %x.var_patt: %pattern_type.28a = var_pattern %x.patt [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .SubobjectDestroy = %Core.SubobjectDestroy
// CHECK:STDOUT:     .DestroyImpl = %Core.DestroyImpl
// CHECK:STDOUT:     .TrivialDestroyImpl = %Core.TrivialDestroyImpl
// CHECK:STDOUT:     .StaticDestroy = %Core.StaticDestroy
// CHECK:STDOUT:     .Destroy = %Core.Destroy
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.SubobjectDestroy: type = import_ref Core//prelude/parts/destroy, SubobjectDestroy, loaded [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %Core.DestroyImpl: type = import_ref Core//prelude/parts/destroy, DestroyImpl, loaded [concrete = constants.%DestroyImpl.type]
// CHECK:STDOUT:   %Core.import_ref.55b: @const.as.DestroyImpl.impl.285.%const.as.DestroyImpl.impl.Op.type (%const.as.DestroyImpl.impl.Op.type.e42) = import_ref Core//prelude/parts/destroy, loc{{\d+_\d+}}, loaded [symbolic = @const.as.DestroyImpl.impl.285.%const.as.DestroyImpl.impl.Op (constants.%const.as.DestroyImpl.impl.Op.878)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.524 = impl_witness_table (%Core.import_ref.55b), @const.as.DestroyImpl.impl.285 [concrete]
// CHECK:STDOUT:   %Core.import_ref.d14: @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op.type (%T.as_type.as.DestroyImpl.impl.Op.type.37b) = import_ref Core//prelude/parts/destroy, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op (constants.%T.as_type.as.DestroyImpl.impl.Op.ccd)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.a29 = impl_witness_table (%Core.import_ref.d14), @T.as_type.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Main.import_ref.546: %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type = import_ref Main//types, loc8_24, loaded [concrete = constants.%HasNonTrivialDestruction.as.DestroyImpl.impl.Op]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.107 = impl_witness_table (%Main.import_ref.546), @HasNonTrivialDestruction.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Core.TrivialDestroyImpl: type = import_ref Core//prelude/parts/destroy, TrivialDestroyImpl, loaded [concrete = constants.%TrivialDestroyImpl.type]
// CHECK:STDOUT:   %Core.StaticDestroy: %StaticDestroy.type = import_ref Core//prelude/parts/destroy, StaticDestroy, loaded [concrete = constants.%StaticDestroy]
// CHECK:STDOUT:   %Core.Destroy: type = import_ref Core//prelude/parts/destroy, Destroy, loaded [concrete = constants.%Destroy.type]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @Test() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Tuple.ref.loc10: %tuple.type.ad0 = name_ref Tuple, file.%Tuple [concrete = constants.%tuple]
// CHECK:STDOUT:   %Core.ref.loc10: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:   %SubobjectDestroy.ref: type = name_ref SubobjectDestroy, imports.%Core.SubobjectDestroy [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %SubobjectDestroy.facet: %SubobjectDestroy.type = facet_value constants.%tuple.type.ae8, (constants.%custom_witness.b80ef6.4) [concrete = constants.%SubobjectDestroy.facet.d26]
// CHECK:STDOUT:   %.loc10: %SubobjectDestroy.type = converted %Tuple.ref.loc10, %SubobjectDestroy.facet [concrete = constants.%SubobjectDestroy.facet.d26]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %x.var: ref %tuple.type.ae8 = var_storage %x.var_patt
// CHECK:STDOUT:   %Make.ref: %Make.type = name_ref Make, file.%Make.decl [concrete = constants.%Make]
// CHECK:STDOUT:   %Make.call: init %tuple.type.ae8 = call %Make.ref()
// CHECK:STDOUT:   assign %x.var, %Make.call
// CHECK:STDOUT:   %.loc16_17.1: type = splice_block %.loc16_17.2 [concrete = constants.%tuple.type.ae8] {
// CHECK:STDOUT:     %Tuple.ref.loc16: %tuple.type.ad0 = name_ref Tuple, file.%Tuple [concrete = constants.%tuple]
// CHECK:STDOUT:     %.loc16_17.2: type = converted %Tuple.ref.loc16, constants.%tuple.type.ae8 [concrete = constants.%tuple.type.ae8]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %x: ref %tuple.type.ae8 = wrapper_binding x, %x.var
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %x.patt: %pattern_type.28a = ref_binding_pattern x [concrete = constants.%x.patt]
// CHECK:STDOUT:     %x.var_patt: %pattern_type.28a = var_pattern %x.patt [concrete = constants.%x.var_patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Destroy.facet.loc16_3.1: %Destroy.type = facet_value constants.%tuple.type.ae8, (constants.%custom_witness.b80ef6.4, constants.%DestroyImpl.impl_witness.ea0) [concrete = constants.%Destroy.facet.456]
// CHECK:STDOUT:   %.loc16_3.1: %Destroy.type = converted constants.%tuple.type.ae8, %Destroy.facet.loc16_3.1 [concrete = constants.%Destroy.facet.456]
// CHECK:STDOUT:   %Destroy.facet.loc16_3.2: %Destroy.type = facet_value constants.%tuple.type.ae8, (constants.%custom_witness.b80ef6.4, constants.%DestroyImpl.impl_witness.ea0) [concrete = constants.%Destroy.facet.456]
// CHECK:STDOUT:   %.loc16_3.2: %Destroy.type = converted constants.%tuple.type.ae8, %Destroy.facet.loc16_3.2 [concrete = constants.%Destroy.facet.456]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%x.var)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc10_9.1(%self.param: ref %empty_struct_type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc10_9.2(%self.param: ref %HasNonTrivialDestruction) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc10_9.3(%self.param: ref %const.85d) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc10_9.4(%self.param: ref %tuple.type.ae8) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %int_0: Core.IntLiteral = int_value 0 [concrete = constants.%int_0]
// CHECK:STDOUT:   %tuple.elem0: ref %const.85d = tuple_access %self.param, element0
// CHECK:STDOUT:   %Destroy.facet.loc10_9.1: %Destroy.type = facet_value constants.%const.85d, (constants.%custom_witness.b80ef6.3, constants.%DestroyImpl.impl_witness.584) [concrete = constants.%Destroy.facet.2ce]
// CHECK:STDOUT:   %.loc10_9.1: %Destroy.type = converted constants.%const.85d, %Destroy.facet.loc10_9.1 [concrete = constants.%Destroy.facet.2ce]
// CHECK:STDOUT:   %Destroy.facet.loc10_9.2: %Destroy.type = facet_value constants.%const.85d, (constants.%custom_witness.b80ef6.3, constants.%DestroyImpl.impl_witness.584) [concrete = constants.%Destroy.facet.2ce]
// CHECK:STDOUT:   %.loc10_9.2: %Destroy.type = converted constants.%const.85d, %Destroy.facet.loc10_9.2 [concrete = constants.%Destroy.facet.2ce]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%tuple.elem0)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- nontrivial_const_adapter.carbon = $nontrivial_const_adapter
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %Adapter: type = class_type @Adapter [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction: type = class_type @HasNonTrivialDestruction [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %const.b42: type = const_type %Adapter [concrete]
// CHECK:STDOUT:   %MakeConst.type: type = fn_type @MakeConst [concrete]
// CHECK:STDOUT:   %MakeConst: %MakeConst.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %DestroyImpl.type: type = facet_type <@DestroyImpl> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %TrivialDestroyImpl.type: type = facet_type <@TrivialDestroyImpl> [concrete]
// CHECK:STDOUT:   %T.d3e: %Destroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %const.as.DestroyImpl.impl.Op.type.e42: type = fn_type @const.as.DestroyImpl.impl.Op.2, @const.as.DestroyImpl.impl.285(%T.d3e) [symbolic]
// CHECK:STDOUT:   %const.as.DestroyImpl.impl.Op.878: %const.as.DestroyImpl.impl.Op.type.e42 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.c7a: %SubobjectDestroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.type.37b: type = fn_type @T.as_type.as.DestroyImpl.impl.Op, @T.as_type.as.DestroyImpl.impl(%T.c7a) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.ccd: %T.as_type.as.DestroyImpl.impl.Op.type.37b = struct_value () [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.3: type = fn_type @SubobjectDestroy.WithSelf.Op.loc14_9.3 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.3: %SubobjectDestroy.WithSelf.Op.type.6870fd.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.3: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.3), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.576: %SubobjectDestroy.type = facet_value %Adapter, (%custom_witness.b80ef6.3) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.4: type = fn_type @SubobjectDestroy.WithSelf.Op.loc14_9.4 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.4: %SubobjectDestroy.WithSelf.Op.type.6870fd.4 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.4: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.4), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.538: %SubobjectDestroy.type = facet_value %const.b42, (%custom_witness.b80ef6.4) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.7a3: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.576) [concrete]
// CHECK:STDOUT:   %Destroy.facet.217: %Destroy.type = facet_value %Adapter, (%custom_witness.b80ef6.3, %DestroyImpl.impl_witness.7a3) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.8bd: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.524, @const.as.DestroyImpl.impl.285(%Destroy.facet.217) [concrete]
// CHECK:STDOUT:   %Destroy.facet.16a: %Destroy.type = facet_value %const.b42, (%custom_witness.b80ef6.4, %DestroyImpl.impl_witness.8bd) [concrete]
// CHECK:STDOUT:   %StaticDestroy.type: type = fn_type @StaticDestroy [concrete]
// CHECK:STDOUT:   %StaticDestroy: %StaticDestroy.type = struct_value () [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .SubobjectDestroy = %Core.SubobjectDestroy
// CHECK:STDOUT:     .DestroyImpl = %Core.DestroyImpl
// CHECK:STDOUT:     .Destroy = %Core.Destroy
// CHECK:STDOUT:     .TrivialDestroyImpl = %Core.TrivialDestroyImpl
// CHECK:STDOUT:     .StaticDestroy = %Core.StaticDestroy
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.SubobjectDestroy: type = import_ref Core//prelude/parts/destroy, SubobjectDestroy, loaded [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %Core.DestroyImpl: type = import_ref Core//prelude/parts/destroy, DestroyImpl, loaded [concrete = constants.%DestroyImpl.type]
// CHECK:STDOUT:   %Core.import_ref.55b: @const.as.DestroyImpl.impl.285.%const.as.DestroyImpl.impl.Op.type (%const.as.DestroyImpl.impl.Op.type.e42) = import_ref Core//prelude/parts/destroy, loc{{\d+_\d+}}, loaded [symbolic = @const.as.DestroyImpl.impl.285.%const.as.DestroyImpl.impl.Op (constants.%const.as.DestroyImpl.impl.Op.878)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.524 = impl_witness_table (%Core.import_ref.55b), @const.as.DestroyImpl.impl.285 [concrete]
// CHECK:STDOUT:   %Core.import_ref.d14: @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op.type (%T.as_type.as.DestroyImpl.impl.Op.type.37b) = import_ref Core//prelude/parts/destroy, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op (constants.%T.as_type.as.DestroyImpl.impl.Op.ccd)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.a29 = impl_witness_table (%Core.import_ref.d14), @T.as_type.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Core.Destroy: type = import_ref Core//prelude/parts/destroy, Destroy, loaded [concrete = constants.%Destroy.type]
// CHECK:STDOUT:   %Core.TrivialDestroyImpl: type = import_ref Core//prelude/parts/destroy, TrivialDestroyImpl, loaded [concrete = constants.%TrivialDestroyImpl.type]
// CHECK:STDOUT:   %Core.StaticDestroy: %StaticDestroy.type = import_ref Core//prelude/parts/destroy, StaticDestroy, loaded [concrete = constants.%StaticDestroy]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @Test() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Const.ref.loc14: type = name_ref Const, file.%Const [concrete = constants.%const.b42]
// CHECK:STDOUT:   %Core.ref.loc14: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:   %SubobjectDestroy.ref: type = name_ref SubobjectDestroy, imports.%Core.SubobjectDestroy [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %SubobjectDestroy.facet: %SubobjectDestroy.type = facet_value %Const.ref.loc14, (constants.%custom_witness.b80ef6.4) [concrete = constants.%SubobjectDestroy.facet.538]
// CHECK:STDOUT:   %.loc14: %SubobjectDestroy.type = converted %Const.ref.loc14, %SubobjectDestroy.facet [concrete = constants.%SubobjectDestroy.facet.538]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %MakeConst.ref: %MakeConst.type = name_ref MakeConst, file.%MakeConst.decl [concrete = constants.%MakeConst]
// CHECK:STDOUT:   %.loc20_13.1: ref %const.b42 = temporary_storage
// CHECK:STDOUT:   %MakeConst.call: init %const.b42 to %.loc20_13.1 = call %MakeConst.ref()
// CHECK:STDOUT:   %.loc20_13.2: ref %const.b42 = temporary %.loc20_13.1, %MakeConst.call
// CHECK:STDOUT:   %Destroy.facet.loc20_13.1: %Destroy.type = facet_value constants.%const.b42, (constants.%custom_witness.b80ef6.4, constants.%DestroyImpl.impl_witness.8bd) [concrete = constants.%Destroy.facet.16a]
// CHECK:STDOUT:   %.loc20_13.3: %Destroy.type = converted constants.%const.b42, %Destroy.facet.loc20_13.1 [concrete = constants.%Destroy.facet.16a]
// CHECK:STDOUT:   %Destroy.facet.loc20_13.2: %Destroy.type = facet_value constants.%const.b42, (constants.%custom_witness.b80ef6.4, constants.%DestroyImpl.impl_witness.8bd) [concrete = constants.%Destroy.facet.16a]
// CHECK:STDOUT:   %.loc20_13.4: %Destroy.type = converted constants.%const.b42, %Destroy.facet.loc20_13.2 [concrete = constants.%Destroy.facet.16a]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%.loc20_13.2)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc14_9.1(%self.param: ref %empty_struct_type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc14_9.2(%self.param: ref %HasNonTrivialDestruction) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc14_9.3(%self.param: ref %Adapter) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc14_9.4(%self.param: ref %const.b42) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- nontrivial_const_class.carbon = $nontrivial_const_class
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction: type = class_type @HasNonTrivialDestruction [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %const.85d: type = const_type %HasNonTrivialDestruction [concrete]
// CHECK:STDOUT:   %MakeClass.type: type = fn_type @MakeClass [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %MakeClass: %MakeClass.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %DestroyImpl.type: type = facet_type <@DestroyImpl> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %TrivialDestroyImpl.type: type = facet_type <@TrivialDestroyImpl> [concrete]
// CHECK:STDOUT:   %T.d3e: %Destroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %const.as.DestroyImpl.impl.Op.type.e42: type = fn_type @const.as.DestroyImpl.impl.Op.2, @const.as.DestroyImpl.impl.285(%T.d3e) [symbolic]
// CHECK:STDOUT:   %const.as.DestroyImpl.impl.Op.878: %const.as.DestroyImpl.impl.Op.type.e42 = struct_value () [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.2: type = fn_type @SubobjectDestroy.WithSelf.Op.loc10_9.2 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.2: %SubobjectDestroy.WithSelf.Op.type.6870fd.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.2: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.2), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.8d4: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.107 [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type: type = fn_type @HasNonTrivialDestruction.as.DestroyImpl.impl.Op [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction.as.DestroyImpl.impl.Op: %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.3: type = fn_type @SubobjectDestroy.WithSelf.Op.loc10_9.3 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.3: %SubobjectDestroy.WithSelf.Op.type.6870fd.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.3: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.3), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.2d3: %SubobjectDestroy.type = facet_value %const.85d, (%custom_witness.b80ef6.3) [concrete]
// CHECK:STDOUT:   %Destroy.facet.39f: %Destroy.type = facet_value %HasNonTrivialDestruction, (%custom_witness.b80ef6.2, %DestroyImpl.impl_witness.8d4) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.584: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.524, @const.as.DestroyImpl.impl.285(%Destroy.facet.39f) [concrete]
// CHECK:STDOUT:   %Destroy.facet.2ce: %Destroy.type = facet_value %const.85d, (%custom_witness.b80ef6.3, %DestroyImpl.impl_witness.584) [concrete]
// CHECK:STDOUT:   %StaticDestroy.type: type = fn_type @StaticDestroy [concrete]
// CHECK:STDOUT:   %StaticDestroy: %StaticDestroy.type = struct_value () [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .SubobjectDestroy = %Core.SubobjectDestroy
// CHECK:STDOUT:     .DestroyImpl = %Core.DestroyImpl
// CHECK:STDOUT:     .Destroy = %Core.Destroy
// CHECK:STDOUT:     .TrivialDestroyImpl = %Core.TrivialDestroyImpl
// CHECK:STDOUT:     .StaticDestroy = %Core.StaticDestroy
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.SubobjectDestroy: type = import_ref Core//prelude/parts/destroy, SubobjectDestroy, loaded [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %Core.DestroyImpl: type = import_ref Core//prelude/parts/destroy, DestroyImpl, loaded [concrete = constants.%DestroyImpl.type]
// CHECK:STDOUT:   %Core.import_ref.55b: @const.as.DestroyImpl.impl.285.%const.as.DestroyImpl.impl.Op.type (%const.as.DestroyImpl.impl.Op.type.e42) = import_ref Core//prelude/parts/destroy, loc{{\d+_\d+}}, loaded [symbolic = @const.as.DestroyImpl.impl.285.%const.as.DestroyImpl.impl.Op (constants.%const.as.DestroyImpl.impl.Op.878)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.524 = impl_witness_table (%Core.import_ref.55b), @const.as.DestroyImpl.impl.285 [concrete]
// CHECK:STDOUT:   %Main.import_ref.546: %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type = import_ref Main//types, loc8_24, loaded [concrete = constants.%HasNonTrivialDestruction.as.DestroyImpl.impl.Op]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.107 = impl_witness_table (%Main.import_ref.546), @HasNonTrivialDestruction.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Core.Destroy: type = import_ref Core//prelude/parts/destroy, Destroy, loaded [concrete = constants.%Destroy.type]
// CHECK:STDOUT:   %Core.TrivialDestroyImpl: type = import_ref Core//prelude/parts/destroy, TrivialDestroyImpl, loaded [concrete = constants.%TrivialDestroyImpl.type]
// CHECK:STDOUT:   %Core.StaticDestroy: %StaticDestroy.type = import_ref Core//prelude/parts/destroy, StaticDestroy, loaded [concrete = constants.%StaticDestroy]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @Test() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Class.ref.loc10: type = name_ref Class, file.%Class [concrete = constants.%const.85d]
// CHECK:STDOUT:   %Core.ref.loc10: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:   %SubobjectDestroy.ref: type = name_ref SubobjectDestroy, imports.%Core.SubobjectDestroy [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %SubobjectDestroy.facet: %SubobjectDestroy.type = facet_value %Class.ref.loc10, (constants.%custom_witness.b80ef6.3) [concrete = constants.%SubobjectDestroy.facet.2d3]
// CHECK:STDOUT:   %.loc10: %SubobjectDestroy.type = converted %Class.ref.loc10, %SubobjectDestroy.facet [concrete = constants.%SubobjectDestroy.facet.2d3]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %MakeClass.ref: %MakeClass.type = name_ref MakeClass, file.%MakeClass.decl [concrete = constants.%MakeClass]
// CHECK:STDOUT:   %.loc16_13.1: ref %const.85d = temporary_storage
// CHECK:STDOUT:   %MakeClass.call: init %const.85d to %.loc16_13.1 = call %MakeClass.ref()
// CHECK:STDOUT:   %.loc16_13.2: ref %const.85d = temporary %.loc16_13.1, %MakeClass.call
// CHECK:STDOUT:   %Destroy.facet.loc16_13.1: %Destroy.type = facet_value constants.%const.85d, (constants.%custom_witness.b80ef6.3, constants.%DestroyImpl.impl_witness.584) [concrete = constants.%Destroy.facet.2ce]
// CHECK:STDOUT:   %.loc16_13.3: %Destroy.type = converted constants.%const.85d, %Destroy.facet.loc16_13.1 [concrete = constants.%Destroy.facet.2ce]
// CHECK:STDOUT:   %Destroy.facet.loc16_13.2: %Destroy.type = facet_value constants.%const.85d, (constants.%custom_witness.b80ef6.3, constants.%DestroyImpl.impl_witness.584) [concrete = constants.%Destroy.facet.2ce]
// CHECK:STDOUT:   %.loc16_13.4: %Destroy.type = converted constants.%const.85d, %Destroy.facet.loc16_13.2 [concrete = constants.%Destroy.facet.2ce]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%.loc16_13.2)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc10_9.1(%self.param: ref %empty_struct_type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc10_9.2(%self.param: ref %HasNonTrivialDestruction) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc10_9.3(%self.param: ref %const.85d) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- nontrivial_const_class_with_field.carbon = $nontrivial_const_class_with_field
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %C: type = class_type @C [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction: type = class_type @HasNonTrivialDestruction [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %C.elem: type = unbound_element_type %C, %HasNonTrivialDestruction [concrete]
// CHECK:STDOUT:   %DestroyImpl.type: type = facet_type <@DestroyImpl> [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.505: <witness> = impl_witness @C.as.DestroyImpl.impl.%DestroyImpl.impl_witness_table [concrete]
// CHECK:STDOUT:   %struct_type.x.11f: type = struct_type {.x: %HasNonTrivialDestruction} [concrete]
// CHECK:STDOUT:   %const.13f: type = const_type %C [concrete]
// CHECK:STDOUT:   %MakeClass.type: type = fn_type @MakeClass [concrete]
// CHECK:STDOUT:   %MakeClass: %MakeClass.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %TrivialDestroyImpl.type: type = facet_type <@TrivialDestroyImpl> [concrete]
// CHECK:STDOUT:   %T.d3e: %Destroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %const.as.DestroyImpl.impl.Op.type.e42: type = fn_type @const.as.DestroyImpl.impl.Op.2, @const.as.DestroyImpl.impl.285(%T.d3e) [symbolic]
// CHECK:STDOUT:   %const.as.DestroyImpl.impl.Op.878: %const.as.DestroyImpl.impl.Op.type.e42 = struct_value () [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.2: type = fn_type @SubobjectDestroy.WithSelf.Op.loc18_9.2 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.2: %SubobjectDestroy.WithSelf.Op.type.6870fd.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.2: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.2), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.8d4: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.107 [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type: type = fn_type @HasNonTrivialDestruction.as.DestroyImpl.impl.Op [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction.as.DestroyImpl.impl.Op: %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %StaticDestroy.type: type = fn_type @StaticDestroy [concrete]
// CHECK:STDOUT:   %StaticDestroy: %StaticDestroy.type = struct_value () [concrete]
// CHECK:STDOUT:   %Destroy.facet.a96: %Destroy.type = facet_value %HasNonTrivialDestruction, (%DestroyImpl.impl_witness.8d4, %custom_witness.b80ef6.2) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.4: type = fn_type @SubobjectDestroy.WithSelf.Op.loc18_9.4 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.4: %SubobjectDestroy.WithSelf.Op.type.6870fd.4 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.4: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.4), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.5: type = fn_type @SubobjectDestroy.WithSelf.Op.loc18_9.5 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.5: %SubobjectDestroy.WithSelf.Op.type.6870fd.5 = struct_value () [concrete]
// CHECK:STDOUT:   %const.85d: type = const_type %HasNonTrivialDestruction [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.6: type = fn_type @SubobjectDestroy.WithSelf.Op.loc18_9.6 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.6: %SubobjectDestroy.WithSelf.Op.type.6870fd.6 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.5: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.6), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.0d4: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.524, @const.as.DestroyImpl.impl.285(%Destroy.facet.a96) [concrete]
// CHECK:STDOUT:   %Destroy.facet.4ad: %Destroy.type = facet_value %const.85d, (%DestroyImpl.impl_witness.0d4, %custom_witness.b80ef6.5) [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.6: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.5), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.5a5: %SubobjectDestroy.type = facet_value %const.13f, (%custom_witness.b80ef6.6) [concrete]
// CHECK:STDOUT:   %Destroy.facet.9e5: %Destroy.type = facet_value %C, (%DestroyImpl.impl_witness.505, %custom_witness.b80ef6.4) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.5d5: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.524, @const.as.DestroyImpl.impl.285(%Destroy.facet.9e5) [concrete]
// CHECK:STDOUT:   %Destroy.facet.546: %Destroy.type = facet_value %const.13f, (%DestroyImpl.impl_witness.5d5, %custom_witness.b80ef6.6) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .DestroyImpl = %Core.DestroyImpl
// CHECK:STDOUT:     .SubobjectDestroy = %Core.SubobjectDestroy
// CHECK:STDOUT:     .TrivialDestroyImpl = %Core.TrivialDestroyImpl
// CHECK:STDOUT:     .StaticDestroy = %Core.StaticDestroy
// CHECK:STDOUT:     .Destroy = %Core.Destroy
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.DestroyImpl: type = import_ref Core//prelude/parts/destroy, DestroyImpl, loaded [concrete = constants.%DestroyImpl.type]
// CHECK:STDOUT:   %Core.SubobjectDestroy: type = import_ref Core//prelude/parts/destroy, SubobjectDestroy, loaded [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %Core.import_ref.55b: @const.as.DestroyImpl.impl.285.%const.as.DestroyImpl.impl.Op.type (%const.as.DestroyImpl.impl.Op.type.e42) = import_ref Core//prelude/parts/destroy, loc{{\d+_\d+}}, loaded [symbolic = @const.as.DestroyImpl.impl.285.%const.as.DestroyImpl.impl.Op (constants.%const.as.DestroyImpl.impl.Op.878)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.524 = impl_witness_table (%Core.import_ref.55b), @const.as.DestroyImpl.impl.285 [concrete]
// CHECK:STDOUT:   %Main.import_ref.546: %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type = import_ref Main//types, loc8_24, loaded [concrete = constants.%HasNonTrivialDestruction.as.DestroyImpl.impl.Op]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.107 = impl_witness_table (%Main.import_ref.546), @HasNonTrivialDestruction.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Core.TrivialDestroyImpl: type = import_ref Core//prelude/parts/destroy, TrivialDestroyImpl, loaded [concrete = constants.%TrivialDestroyImpl.type]
// CHECK:STDOUT:   %Core.StaticDestroy: %StaticDestroy.type = import_ref Core//prelude/parts/destroy, StaticDestroy, loaded [concrete = constants.%StaticDestroy]
// CHECK:STDOUT:   %Core.Destroy: type = import_ref Core//prelude/parts/destroy, Destroy, loaded [concrete = constants.%Destroy.type]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @Test() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Class.ref.loc18: type = name_ref Class, file.%Class [concrete = constants.%const.13f]
// CHECK:STDOUT:   %Core.ref.loc18: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:   %SubobjectDestroy.ref: type = name_ref SubobjectDestroy, imports.%Core.SubobjectDestroy [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %SubobjectDestroy.facet: %SubobjectDestroy.type = facet_value %Class.ref.loc18, (constants.%custom_witness.b80ef6.6) [concrete = constants.%SubobjectDestroy.facet.5a5]
// CHECK:STDOUT:   %.loc18: %SubobjectDestroy.type = converted %Class.ref.loc18, %SubobjectDestroy.facet [concrete = constants.%SubobjectDestroy.facet.5a5]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %MakeClass.ref: %MakeClass.type = name_ref MakeClass, file.%MakeClass.decl [concrete = constants.%MakeClass]
// CHECK:STDOUT:   %.loc24_13.1: ref %const.13f = temporary_storage
// CHECK:STDOUT:   %MakeClass.call: init %const.13f to %.loc24_13.1 = call %MakeClass.ref()
// CHECK:STDOUT:   %.loc24_13.2: ref %const.13f = temporary %.loc24_13.1, %MakeClass.call
// CHECK:STDOUT:   %Destroy.facet.loc24_13.1: %Destroy.type = facet_value constants.%const.13f, (constants.%DestroyImpl.impl_witness.5d5, constants.%custom_witness.b80ef6.6) [concrete = constants.%Destroy.facet.546]
// CHECK:STDOUT:   %.loc24_13.3: %Destroy.type = converted constants.%const.13f, %Destroy.facet.loc24_13.1 [concrete = constants.%Destroy.facet.546]
// CHECK:STDOUT:   %Destroy.facet.loc24_13.2: %Destroy.type = facet_value constants.%const.13f, (constants.%DestroyImpl.impl_witness.5d5, constants.%custom_witness.b80ef6.6) [concrete = constants.%Destroy.facet.546]
// CHECK:STDOUT:   %.loc24_13.4: %Destroy.type = converted constants.%const.13f, %Destroy.facet.loc24_13.2 [concrete = constants.%Destroy.facet.546]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%.loc24_13.2)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc18_9.1(%self.param: ref %empty_struct_type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc18_9.2(%self.param: ref %HasNonTrivialDestruction) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc18_9.3(%self.param: ref %struct_type.x.11f) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %.loc18_9.1: ref %HasNonTrivialDestruction = struct_access %self.param, element0
// CHECK:STDOUT:   %Destroy.facet.loc18_9.1: %Destroy.type = facet_value constants.%HasNonTrivialDestruction, (constants.%DestroyImpl.impl_witness.8d4, constants.%custom_witness.b80ef6.2) [concrete = constants.%Destroy.facet.a96]
// CHECK:STDOUT:   %.loc18_9.2: %Destroy.type = converted constants.%HasNonTrivialDestruction, %Destroy.facet.loc18_9.1 [concrete = constants.%Destroy.facet.a96]
// CHECK:STDOUT:   %Destroy.facet.loc18_9.2: %Destroy.type = facet_value constants.%HasNonTrivialDestruction, (constants.%DestroyImpl.impl_witness.8d4, constants.%custom_witness.b80ef6.2) [concrete = constants.%Destroy.facet.a96]
// CHECK:STDOUT:   %.loc18_9.3: %Destroy.type = converted constants.%HasNonTrivialDestruction, %Destroy.facet.loc18_9.2 [concrete = constants.%Destroy.facet.a96]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%.loc18_9.1)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc18_9.4(%self.param: ref %C) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %x.ref: %C.elem = name_ref x, @C.%field_decl [concrete = @C.%field_decl]
// CHECK:STDOUT:   %.loc18_9.1: ref %HasNonTrivialDestruction = class_element_access %self.param, element0
// CHECK:STDOUT:   %Destroy.facet.loc18_9.1: %Destroy.type = facet_value constants.%HasNonTrivialDestruction, (constants.%DestroyImpl.impl_witness.8d4, constants.%custom_witness.b80ef6.2) [concrete = constants.%Destroy.facet.a96]
// CHECK:STDOUT:   %.loc18_9.2: %Destroy.type = converted constants.%HasNonTrivialDestruction, %Destroy.facet.loc18_9.1 [concrete = constants.%Destroy.facet.a96]
// CHECK:STDOUT:   %Destroy.facet.loc18_9.2: %Destroy.type = facet_value constants.%HasNonTrivialDestruction, (constants.%DestroyImpl.impl_witness.8d4, constants.%custom_witness.b80ef6.2) [concrete = constants.%Destroy.facet.a96]
// CHECK:STDOUT:   %.loc18_9.3: %Destroy.type = converted constants.%HasNonTrivialDestruction, %Destroy.facet.loc18_9.2 [concrete = constants.%Destroy.facet.a96]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%.loc18_9.1)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc18_9.5(%self.param: ref %const.13f) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %x.ref: %C.elem = name_ref x, @C.%field_decl [concrete = @C.%field_decl]
// CHECK:STDOUT:   %.loc18_9.1: ref %const.85d = class_element_access %self.param, element0
// CHECK:STDOUT:   %Destroy.facet.loc18_9.1: %Destroy.type = facet_value constants.%const.85d, (constants.%DestroyImpl.impl_witness.0d4, constants.%custom_witness.b80ef6.5) [concrete = constants.%Destroy.facet.4ad]
// CHECK:STDOUT:   %.loc18_9.2: %Destroy.type = converted constants.%const.85d, %Destroy.facet.loc18_9.1 [concrete = constants.%Destroy.facet.4ad]
// CHECK:STDOUT:   %Destroy.facet.loc18_9.2: %Destroy.type = facet_value constants.%const.85d, (constants.%DestroyImpl.impl_witness.0d4, constants.%custom_witness.b80ef6.5) [concrete = constants.%Destroy.facet.4ad]
// CHECK:STDOUT:   %.loc18_9.3: %Destroy.type = converted constants.%const.85d, %Destroy.facet.loc18_9.2 [concrete = constants.%Destroy.facet.4ad]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%.loc18_9.1)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc18_9.6(%self.param: ref %const.85d) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- nontrivial_const_generic.carbon = $nontrivial_const_generic
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction: type = class_type @HasNonTrivialDestruction [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %complete_type.357: <witness> = complete_type_witness %empty_struct_type [concrete]
// CHECK:STDOUT:   %const.85d: type = const_type %HasNonTrivialDestruction [concrete]
// CHECK:STDOUT:   %ptr.6b3: type = ptr_type %const.85d [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %DestroyImpl.type: type = facet_type <@DestroyImpl> [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %pattern_type.96a: type = pattern_type %Destroy.type [concrete]
// CHECK:STDOUT:   %T.patt.b6e: %pattern_type.96a = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.d3e: %Destroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.541: type = facet_access_type %T.d3e [symbolic]
// CHECK:STDOUT:   %pattern_type.56e: type = pattern_type %T.as_type.541 [symbolic]
// CHECK:STDOUT:   %x.param_patt.6c7: %pattern_type.56e = ref_param_pattern [symbolic]
// CHECK:STDOUT:   %x.patt.f9f: %pattern_type.56e = wrapper_binding_pattern x, %x.param_patt.6c7 [symbolic]
// CHECK:STDOUT:   %StaticDestroy.type: type = fn_type @StaticDestroy [concrete]
// CHECK:STDOUT:   %StaticDestroy: %StaticDestroy.type = struct_value () [concrete]
// CHECK:STDOUT:   %StaticDestroy.specific_fn.2e0: <specific function> = specific_function %StaticDestroy, @StaticDestroy(%T.d3e) [symbolic]
// CHECK:STDOUT:   %const.as.DestroyImpl.impl.Op.type.e42: type = fn_type @const.as.DestroyImpl.impl.Op.2, @const.as.DestroyImpl.impl.285(%T.d3e) [symbolic]
// CHECK:STDOUT:   %const.as.DestroyImpl.impl.Op.878: %const.as.DestroyImpl.impl.Op.type.e42 = struct_value () [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.2: type = fn_type @SubobjectDestroy.WithSelf.Op.loc19_9.2 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.2: %SubobjectDestroy.WithSelf.Op.type.6870fd.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.2: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.2), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.8d4: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.107 [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type: type = fn_type @HasNonTrivialDestruction.as.DestroyImpl.impl.Op [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction.as.DestroyImpl.impl.Op: %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %pattern_type.18d: type = pattern_type %const.85d [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.3: type = fn_type @SubobjectDestroy.WithSelf.Op.loc19_9.3 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.3: %SubobjectDestroy.WithSelf.Op.type.6870fd.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.3: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.3), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.2d3: %SubobjectDestroy.type = facet_value %const.85d, (%custom_witness.b80ef6.3) [concrete]
// CHECK:STDOUT:   %Destroy.facet.a96: %Destroy.type = facet_value %HasNonTrivialDestruction, (%DestroyImpl.impl_witness.8d4, %custom_witness.b80ef6.2) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.0d4: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.524, @const.as.DestroyImpl.impl.285(%Destroy.facet.a96) [concrete]
// CHECK:STDOUT:   %Destroy.facet.4ad: %Destroy.type = facet_value %const.85d, (%DestroyImpl.impl_witness.0d4, %custom_witness.b80ef6.3) [concrete]
// CHECK:STDOUT:   %x.param_patt.c9c: %pattern_type.18d = ref_param_pattern [concrete]
// CHECK:STDOUT:   %x.patt.fcb: %pattern_type.18d = wrapper_binding_pattern x, %x.param_patt.c9c [concrete]
// CHECK:STDOUT:   %StaticDestroy.specific_fn.b69: <specific function> = specific_function %StaticDestroy, @StaticDestroy(%Destroy.facet.4ad) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .Destroy = %Core.Destroy
// CHECK:STDOUT:     .StaticDestroy = %Core.StaticDestroy
// CHECK:STDOUT:     .SubobjectDestroy = %Core.SubobjectDestroy
// CHECK:STDOUT:     .DestroyImpl = %Core.DestroyImpl
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.Destroy: type = import_ref Core//prelude/parts/destroy, Destroy, loaded [concrete = constants.%Destroy.type]
// CHECK:STDOUT:   %Core.StaticDestroy: %StaticDestroy.type = import_ref Core//prelude/parts/destroy, StaticDestroy, loaded [concrete = constants.%StaticDestroy]
// CHECK:STDOUT:   %Core.SubobjectDestroy: type = import_ref Core//prelude/parts/destroy, SubobjectDestroy, loaded [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %Core.DestroyImpl: type = import_ref Core//prelude/parts/destroy, DestroyImpl, loaded [concrete = constants.%DestroyImpl.type]
// CHECK:STDOUT:   %Core.import_ref.55b: @const.as.DestroyImpl.impl.285.%const.as.DestroyImpl.impl.Op.type (%const.as.DestroyImpl.impl.Op.type.e42) = import_ref Core//prelude/parts/destroy, loc{{\d+_\d+}}, loaded [symbolic = @const.as.DestroyImpl.impl.285.%const.as.DestroyImpl.impl.Op (constants.%const.as.DestroyImpl.impl.Op.878)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.524 = impl_witness_table (%Core.import_ref.55b), @const.as.DestroyImpl.impl.285 [concrete]
// CHECK:STDOUT:   %Main.import_ref.546: %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type = import_ref Main//types, loc8_24, loaded [concrete = constants.%HasNonTrivialDestruction.as.DestroyImpl.impl.Op]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.107 = impl_witness_table (%Main.import_ref.546), @HasNonTrivialDestruction.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @DestroyGeneric(%T.loc8_20.2: %Destroy.type) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.specific_fn.loc13_7.2: <specific function> = specific_function constants.%StaticDestroy, @StaticDestroy(%T.loc8_20.1) [symbolic = %StaticDestroy.specific_fn.loc13_7.2 (constants.%StaticDestroy.specific_fn.2e0)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%x.param: ref @DestroyGeneric.%T.as_type.loc8_43.1 (%T.as_type.541)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %Core.ref.loc13: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:     %StaticDestroy.ref: %StaticDestroy.type = name_ref StaticDestroy, imports.%Core.StaticDestroy [concrete = constants.%StaticDestroy]
// CHECK:STDOUT:     %x.ref: ref @DestroyGeneric.%T.as_type.loc8_43.1 (%T.as_type.541) = name_ref x, %x
// CHECK:STDOUT:     %.loc13_22: @DestroyGeneric.%T.as_type.loc8_43.1 (%T.as_type.541) = ref_tag %x.ref
// CHECK:STDOUT:     %.loc13_27.1: %Destroy.type = converted constants.%T.as_type.541, constants.%T.d3e [symbolic = %T.loc8_20.1 (constants.%T.d3e)]
// CHECK:STDOUT:     %.loc13_27.2: %Destroy.type = converted constants.%T.as_type.541, constants.%T.d3e [symbolic = %T.loc8_20.1 (constants.%T.d3e)]
// CHECK:STDOUT:     %StaticDestroy.specific_fn.loc13_7.1: <specific function> = specific_function %StaticDestroy.ref, @StaticDestroy(constants.%T.d3e) [symbolic = %StaticDestroy.specific_fn.loc13_7.2 (constants.%StaticDestroy.specific_fn.2e0)]
// CHECK:STDOUT:     %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn.loc13_7.1(%x.ref)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @Test(%p.param: %ptr.6b3) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Class.ref.loc19: type = name_ref Class, file.%Class [concrete = constants.%const.85d]
// CHECK:STDOUT:   %Core.ref.loc19: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:   %SubobjectDestroy.ref: type = name_ref SubobjectDestroy, imports.%Core.SubobjectDestroy [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %SubobjectDestroy.facet: %SubobjectDestroy.type = facet_value %Class.ref.loc19, (constants.%custom_witness.b80ef6.3) [concrete = constants.%SubobjectDestroy.facet.2d3]
// CHECK:STDOUT:   %.loc19: %SubobjectDestroy.type = converted %Class.ref.loc19, %SubobjectDestroy.facet [concrete = constants.%SubobjectDestroy.facet.2d3]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc19_9.1(%self.param: ref %empty_struct_type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc19_9.2(%self.param: ref %HasNonTrivialDestruction) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc19_9.3(%self.param: ref %const.85d) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @DestroyGeneric(constants.%T.d3e) {
// CHECK:STDOUT:   %T.patt.loc8_20.2 => constants.%T.patt.b6e
// CHECK:STDOUT:   %T.loc8_20.1 => constants.%T.d3e
// CHECK:STDOUT:   %T.as_type.loc8_43.1 => constants.%T.as_type.541
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.56e
// CHECK:STDOUT:   %x.param_patt.loc8_41.2 => constants.%x.param_patt.6c7
// CHECK:STDOUT:   %x.patt.loc8_41.2 => constants.%x.patt.f9f
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @DestroyGeneric(constants.%Destroy.facet.4ad) {
// CHECK:STDOUT:   %T.patt.loc8_20.2 => constants.%T.patt.b6e
// CHECK:STDOUT:   %T.loc8_20.1 => constants.%Destroy.facet.4ad
// CHECK:STDOUT:   %T.as_type.loc8_43.1 => constants.%const.85d
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.18d
// CHECK:STDOUT:   %x.param_patt.loc8_41.2 => constants.%x.param_patt.c9c
// CHECK:STDOUT:   %x.patt.loc8_41.2 => constants.%x.patt.fcb
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete => constants.%complete_type.357
// CHECK:STDOUT:   %StaticDestroy.specific_fn.loc13_7.2 => constants.%StaticDestroy.specific_fn.b69
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- nontrivial_const_partial.carbon = $nontrivial_const_partial
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %Base: type = class_type @Base [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction: type = class_type @HasNonTrivialDestruction [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %Base.elem: type = unbound_element_type %Base, %HasNonTrivialDestruction [concrete]
// CHECK:STDOUT:   %struct_type.x.11f: type = struct_type {.x: %HasNonTrivialDestruction} [concrete]
// CHECK:STDOUT:   %.edf: type = partial_type %Base [concrete]
// CHECK:STDOUT:   %const.6cc: type = const_type %.edf [concrete]
// CHECK:STDOUT:   %MakeConst.type: type = fn_type @MakeConst [concrete]
// CHECK:STDOUT:   %MakeConst: %MakeConst.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %DestroyImpl.type: type = facet_type <@DestroyImpl> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %TrivialDestroyImpl.type: type = facet_type <@TrivialDestroyImpl> [concrete]
// CHECK:STDOUT:   %T.d3e: %Destroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %const.as.DestroyImpl.impl.Op.type.e42: type = fn_type @const.as.DestroyImpl.impl.Op.2, @const.as.DestroyImpl.impl.285(%T.d3e) [symbolic]
// CHECK:STDOUT:   %const.as.DestroyImpl.impl.Op.878: %const.as.DestroyImpl.impl.Op.type.e42 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.c7a: %SubobjectDestroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.type.37b: type = fn_type @T.as_type.as.DestroyImpl.impl.Op, @T.as_type.as.DestroyImpl.impl(%T.c7a) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.ccd: %T.as_type.as.DestroyImpl.impl.Op.type.37b = struct_value () [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.2: type = fn_type @SubobjectDestroy.WithSelf.Op.loc14_9.2 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.2: %SubobjectDestroy.WithSelf.Op.type.6870fd.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.2: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.2), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.8d4: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.107 [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type: type = fn_type @HasNonTrivialDestruction.as.DestroyImpl.impl.Op [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction.as.DestroyImpl.impl.Op: %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %StaticDestroy.type: type = fn_type @StaticDestroy [concrete]
// CHECK:STDOUT:   %StaticDestroy: %StaticDestroy.type = struct_value () [concrete]
// CHECK:STDOUT:   %Destroy.facet.39f: %Destroy.type = facet_value %HasNonTrivialDestruction, (%custom_witness.b80ef6.2, %DestroyImpl.impl_witness.8d4) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.4: type = fn_type @SubobjectDestroy.WithSelf.Op.loc14_9.4 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.4: %SubobjectDestroy.WithSelf.Op.type.6870fd.4 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.4: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.4), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.961: %SubobjectDestroy.type = facet_value %.edf, (%custom_witness.b80ef6.4) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.5: type = fn_type @SubobjectDestroy.WithSelf.Op.loc14_9.5 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.5: %SubobjectDestroy.WithSelf.Op.type.6870fd.5 = struct_value () [concrete]
// CHECK:STDOUT:   %const.82d: type = const_type %Base [concrete]
// CHECK:STDOUT:   %.67d: type = partial_type %const.82d [concrete]
// CHECK:STDOUT:   %const.85d: type = const_type %HasNonTrivialDestruction [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.6: type = fn_type @SubobjectDestroy.WithSelf.Op.loc14_9.6 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.6: %SubobjectDestroy.WithSelf.Op.type.6870fd.6 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.5: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.6), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.584: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.524, @const.as.DestroyImpl.impl.285(%Destroy.facet.39f) [concrete]
// CHECK:STDOUT:   %Destroy.facet.2ce: %Destroy.type = facet_value %const.85d, (%custom_witness.b80ef6.5, %DestroyImpl.impl_witness.584) [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.6: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.5), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.e2e: %SubobjectDestroy.type = facet_value %const.6cc, (%custom_witness.b80ef6.6) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.4c0: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.961) [concrete]
// CHECK:STDOUT:   %Destroy.facet.271: %Destroy.type = facet_value %.edf, (%custom_witness.b80ef6.4, %DestroyImpl.impl_witness.4c0) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.454: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.524, @const.as.DestroyImpl.impl.285(%Destroy.facet.271) [concrete]
// CHECK:STDOUT:   %Destroy.facet.b49: %Destroy.type = facet_value %const.6cc, (%custom_witness.b80ef6.6, %DestroyImpl.impl_witness.454) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .SubobjectDestroy = %Core.SubobjectDestroy
// CHECK:STDOUT:     .DestroyImpl = %Core.DestroyImpl
// CHECK:STDOUT:     .TrivialDestroyImpl = %Core.TrivialDestroyImpl
// CHECK:STDOUT:     .StaticDestroy = %Core.StaticDestroy
// CHECK:STDOUT:     .Destroy = %Core.Destroy
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.SubobjectDestroy: type = import_ref Core//prelude/parts/destroy, SubobjectDestroy, loaded [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %Core.DestroyImpl: type = import_ref Core//prelude/parts/destroy, DestroyImpl, loaded [concrete = constants.%DestroyImpl.type]
// CHECK:STDOUT:   %Core.import_ref.55b: @const.as.DestroyImpl.impl.285.%const.as.DestroyImpl.impl.Op.type (%const.as.DestroyImpl.impl.Op.type.e42) = import_ref Core//prelude/parts/destroy, loc{{\d+_\d+}}, loaded [symbolic = @const.as.DestroyImpl.impl.285.%const.as.DestroyImpl.impl.Op (constants.%const.as.DestroyImpl.impl.Op.878)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.524 = impl_witness_table (%Core.import_ref.55b), @const.as.DestroyImpl.impl.285 [concrete]
// CHECK:STDOUT:   %Core.import_ref.d14: @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op.type (%T.as_type.as.DestroyImpl.impl.Op.type.37b) = import_ref Core//prelude/parts/destroy, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op (constants.%T.as_type.as.DestroyImpl.impl.Op.ccd)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.a29 = impl_witness_table (%Core.import_ref.d14), @T.as_type.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Main.import_ref.546: %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type = import_ref Main//types, loc8_24, loaded [concrete = constants.%HasNonTrivialDestruction.as.DestroyImpl.impl.Op]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.107 = impl_witness_table (%Main.import_ref.546), @HasNonTrivialDestruction.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Core.TrivialDestroyImpl: type = import_ref Core//prelude/parts/destroy, TrivialDestroyImpl, loaded [concrete = constants.%TrivialDestroyImpl.type]
// CHECK:STDOUT:   %Core.StaticDestroy: %StaticDestroy.type = import_ref Core//prelude/parts/destroy, StaticDestroy, loaded [concrete = constants.%StaticDestroy]
// CHECK:STDOUT:   %Core.Destroy: type = import_ref Core//prelude/parts/destroy, Destroy, loaded [concrete = constants.%Destroy.type]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @Test() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Const.ref.loc14: type = name_ref Const, file.%Const [concrete = constants.%const.6cc]
// CHECK:STDOUT:   %Core.ref.loc14: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:   %SubobjectDestroy.ref: type = name_ref SubobjectDestroy, imports.%Core.SubobjectDestroy [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %SubobjectDestroy.facet: %SubobjectDestroy.type = facet_value %Const.ref.loc14, (constants.%custom_witness.b80ef6.6) [concrete = constants.%SubobjectDestroy.facet.e2e]
// CHECK:STDOUT:   %.loc14: %SubobjectDestroy.type = converted %Const.ref.loc14, %SubobjectDestroy.facet [concrete = constants.%SubobjectDestroy.facet.e2e]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %MakeConst.ref: %MakeConst.type = name_ref MakeConst, file.%MakeConst.decl [concrete = constants.%MakeConst]
// CHECK:STDOUT:   %.loc20_13.1: ref %const.6cc = temporary_storage
// CHECK:STDOUT:   %MakeConst.call: init %const.6cc to %.loc20_13.1 = call %MakeConst.ref()
// CHECK:STDOUT:   %.loc20_13.2: ref %const.6cc = temporary %.loc20_13.1, %MakeConst.call
// CHECK:STDOUT:   %Destroy.facet.loc20_13.1: %Destroy.type = facet_value constants.%const.6cc, (constants.%custom_witness.b80ef6.6, constants.%DestroyImpl.impl_witness.454) [concrete = constants.%Destroy.facet.b49]
// CHECK:STDOUT:   %.loc20_13.3: %Destroy.type = converted constants.%const.6cc, %Destroy.facet.loc20_13.1 [concrete = constants.%Destroy.facet.b49]
// CHECK:STDOUT:   %Destroy.facet.loc20_13.2: %Destroy.type = facet_value constants.%const.6cc, (constants.%custom_witness.b80ef6.6, constants.%DestroyImpl.impl_witness.454) [concrete = constants.%Destroy.facet.b49]
// CHECK:STDOUT:   %.loc20_13.4: %Destroy.type = converted constants.%const.6cc, %Destroy.facet.loc20_13.2 [concrete = constants.%Destroy.facet.b49]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%.loc20_13.2)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc14_9.1(%self.param: ref %empty_struct_type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc14_9.2(%self.param: ref %HasNonTrivialDestruction) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc14_9.3(%self.param: ref %struct_type.x.11f) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %.loc14_9.1: ref %HasNonTrivialDestruction = struct_access %self.param, element0
// CHECK:STDOUT:   %Destroy.facet.loc14_9.1: %Destroy.type = facet_value constants.%HasNonTrivialDestruction, (constants.%custom_witness.b80ef6.2, constants.%DestroyImpl.impl_witness.8d4) [concrete = constants.%Destroy.facet.39f]
// CHECK:STDOUT:   %.loc14_9.2: %Destroy.type = converted constants.%HasNonTrivialDestruction, %Destroy.facet.loc14_9.1 [concrete = constants.%Destroy.facet.39f]
// CHECK:STDOUT:   %Destroy.facet.loc14_9.2: %Destroy.type = facet_value constants.%HasNonTrivialDestruction, (constants.%custom_witness.b80ef6.2, constants.%DestroyImpl.impl_witness.8d4) [concrete = constants.%Destroy.facet.39f]
// CHECK:STDOUT:   %.loc14_9.3: %Destroy.type = converted constants.%HasNonTrivialDestruction, %Destroy.facet.loc14_9.2 [concrete = constants.%Destroy.facet.39f]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%.loc14_9.1)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc14_9.4(%self.param: ref %.edf) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %x.ref: %Base.elem = name_ref x, @Base.%field_decl [concrete = @Base.%field_decl]
// CHECK:STDOUT:   %.loc14_9.1: ref %HasNonTrivialDestruction = class_element_access %self.param, element0
// CHECK:STDOUT:   %Destroy.facet.loc14_9.1: %Destroy.type = facet_value constants.%HasNonTrivialDestruction, (constants.%custom_witness.b80ef6.2, constants.%DestroyImpl.impl_witness.8d4) [concrete = constants.%Destroy.facet.39f]
// CHECK:STDOUT:   %.loc14_9.2: %Destroy.type = converted constants.%HasNonTrivialDestruction, %Destroy.facet.loc14_9.1 [concrete = constants.%Destroy.facet.39f]
// CHECK:STDOUT:   %Destroy.facet.loc14_9.2: %Destroy.type = facet_value constants.%HasNonTrivialDestruction, (constants.%custom_witness.b80ef6.2, constants.%DestroyImpl.impl_witness.8d4) [concrete = constants.%Destroy.facet.39f]
// CHECK:STDOUT:   %.loc14_9.3: %Destroy.type = converted constants.%HasNonTrivialDestruction, %Destroy.facet.loc14_9.2 [concrete = constants.%Destroy.facet.39f]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%.loc14_9.1)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc14_9.5(%self.param: ref %const.6cc) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %x.ref: %Base.elem = name_ref x, @Base.%field_decl [concrete = @Base.%field_decl]
// CHECK:STDOUT:   %.loc14_9.1: ref %.67d = as_compatible %self.param
// CHECK:STDOUT:   %.loc14_9.2: ref %.67d = converted %self.param, %.loc14_9.1
// CHECK:STDOUT:   %.loc14_9.3: ref %const.85d = class_element_access %.loc14_9.2, element0
// CHECK:STDOUT:   %Destroy.facet.loc14_9.1: %Destroy.type = facet_value constants.%const.85d, (constants.%custom_witness.b80ef6.5, constants.%DestroyImpl.impl_witness.584) [concrete = constants.%Destroy.facet.2ce]
// CHECK:STDOUT:   %.loc14_9.4: %Destroy.type = converted constants.%const.85d, %Destroy.facet.loc14_9.1 [concrete = constants.%Destroy.facet.2ce]
// CHECK:STDOUT:   %Destroy.facet.loc14_9.2: %Destroy.type = facet_value constants.%const.85d, (constants.%custom_witness.b80ef6.5, constants.%DestroyImpl.impl_witness.584) [concrete = constants.%Destroy.facet.2ce]
// CHECK:STDOUT:   %.loc14_9.5: %Destroy.type = converted constants.%const.85d, %Destroy.facet.loc14_9.2 [concrete = constants.%Destroy.facet.2ce]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%.loc14_9.3)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc14_9.6(%self.param: ref %const.85d) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- nontrivial_const_dynamic_class.carbon = $nontrivial_const_dynamic_class
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %NonTrivialDynamicClass: type = class_type @NonTrivialDynamicClass [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %DestroyImpl.type: type = facet_type <@DestroyImpl> [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.97f: <witness> = impl_witness @NonTrivialDynamicClass.as.DestroyImpl.impl.%DestroyImpl.impl_witness_table [concrete]
// CHECK:STDOUT:   %ptr.454: type = ptr_type <vtable> [concrete]
// CHECK:STDOUT:   %struct_type.vptr: type = struct_type {.<vptr>: %ptr.454} [concrete]
// CHECK:STDOUT:   %const.a62: type = const_type %NonTrivialDynamicClass [concrete]
// CHECK:STDOUT:   %MakeClass.type: type = fn_type @MakeClass [concrete]
// CHECK:STDOUT:   %MakeClass: %MakeClass.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %TrivialDestroyImpl.type: type = facet_type <@TrivialDestroyImpl> [concrete]
// CHECK:STDOUT:   %T.d3e: %Destroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %const.as.DestroyImpl.impl.Op.type.e42: type = fn_type @const.as.DestroyImpl.impl.Op.2, @const.as.DestroyImpl.impl.285(%T.d3e) [symbolic]
// CHECK:STDOUT:   %const.as.DestroyImpl.impl.Op.878: %const.as.DestroyImpl.impl.Op.type.e42 = struct_value () [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.3: type = fn_type @SubobjectDestroy.WithSelf.Op.loc16_9.3 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.3: %SubobjectDestroy.WithSelf.Op.type.6870fd.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.3: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.3), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.4: type = fn_type @SubobjectDestroy.WithSelf.Op.loc16_9.4 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.4: %SubobjectDestroy.WithSelf.Op.type.6870fd.4 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.4: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.4), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.fc9: %SubobjectDestroy.type = facet_value %const.a62, (%custom_witness.b80ef6.4) [concrete]
// CHECK:STDOUT:   %Destroy.facet.3be: %Destroy.type = facet_value %NonTrivialDynamicClass, (%DestroyImpl.impl_witness.97f, %custom_witness.b80ef6.3) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.fe5: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.524, @const.as.DestroyImpl.impl.285(%Destroy.facet.3be) [concrete]
// CHECK:STDOUT:   %Destroy.facet.68c: %Destroy.type = facet_value %const.a62, (%DestroyImpl.impl_witness.fe5, %custom_witness.b80ef6.4) [concrete]
// CHECK:STDOUT:   %StaticDestroy.type: type = fn_type @StaticDestroy [concrete]
// CHECK:STDOUT:   %StaticDestroy: %StaticDestroy.type = struct_value () [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .DestroyImpl = %Core.DestroyImpl
// CHECK:STDOUT:     .SubobjectDestroy = %Core.SubobjectDestroy
// CHECK:STDOUT:     .Destroy = %Core.Destroy
// CHECK:STDOUT:     .TrivialDestroyImpl = %Core.TrivialDestroyImpl
// CHECK:STDOUT:     .StaticDestroy = %Core.StaticDestroy
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.DestroyImpl: type = import_ref Core//prelude/parts/destroy, DestroyImpl, loaded [concrete = constants.%DestroyImpl.type]
// CHECK:STDOUT:   %Core.SubobjectDestroy: type = import_ref Core//prelude/parts/destroy, SubobjectDestroy, loaded [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %Core.import_ref.55b: @const.as.DestroyImpl.impl.285.%const.as.DestroyImpl.impl.Op.type (%const.as.DestroyImpl.impl.Op.type.e42) = import_ref Core//prelude/parts/destroy, loc{{\d+_\d+}}, loaded [symbolic = @const.as.DestroyImpl.impl.285.%const.as.DestroyImpl.impl.Op (constants.%const.as.DestroyImpl.impl.Op.878)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.524 = impl_witness_table (%Core.import_ref.55b), @const.as.DestroyImpl.impl.285 [concrete]
// CHECK:STDOUT:   %Core.Destroy: type = import_ref Core//prelude/parts/destroy, Destroy, loaded [concrete = constants.%Destroy.type]
// CHECK:STDOUT:   %Core.TrivialDestroyImpl: type = import_ref Core//prelude/parts/destroy, TrivialDestroyImpl, loaded [concrete = constants.%TrivialDestroyImpl.type]
// CHECK:STDOUT:   %Core.StaticDestroy: %StaticDestroy.type = import_ref Core//prelude/parts/destroy, StaticDestroy, loaded [concrete = constants.%StaticDestroy]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: vtable @NonTrivialDynamicClass.vtable {
// CHECK:STDOUT:   @NonTrivialDynamicClass.%NonTrivialDynamicClass.F.decl
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @Test() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Class.ref.loc16: type = name_ref Class, file.%Class [concrete = constants.%const.a62]
// CHECK:STDOUT:   %Core.ref.loc16: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:   %SubobjectDestroy.ref: type = name_ref SubobjectDestroy, imports.%Core.SubobjectDestroy [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %SubobjectDestroy.facet: %SubobjectDestroy.type = facet_value %Class.ref.loc16, (constants.%custom_witness.b80ef6.4) [concrete = constants.%SubobjectDestroy.facet.fc9]
// CHECK:STDOUT:   %.loc16: %SubobjectDestroy.type = converted %Class.ref.loc16, %SubobjectDestroy.facet [concrete = constants.%SubobjectDestroy.facet.fc9]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %MakeClass.ref: %MakeClass.type = name_ref MakeClass, file.%MakeClass.decl [concrete = constants.%MakeClass]
// CHECK:STDOUT:   %.loc22_13.1: ref %const.a62 = temporary_storage
// CHECK:STDOUT:   %MakeClass.call: init %const.a62 to %.loc22_13.1 = call %MakeClass.ref()
// CHECK:STDOUT:   %.loc22_13.2: ref %const.a62 = temporary %.loc22_13.1, %MakeClass.call
// CHECK:STDOUT:   %Destroy.facet.loc22_13.1: %Destroy.type = facet_value constants.%const.a62, (constants.%DestroyImpl.impl_witness.fe5, constants.%custom_witness.b80ef6.4) [concrete = constants.%Destroy.facet.68c]
// CHECK:STDOUT:   %.loc22_13.3: %Destroy.type = converted constants.%const.a62, %Destroy.facet.loc22_13.1 [concrete = constants.%Destroy.facet.68c]
// CHECK:STDOUT:   %Destroy.facet.loc22_13.2: %Destroy.type = facet_value constants.%const.a62, (constants.%DestroyImpl.impl_witness.fe5, constants.%custom_witness.b80ef6.4) [concrete = constants.%Destroy.facet.68c]
// CHECK:STDOUT:   %.loc22_13.4: %Destroy.type = converted constants.%const.a62, %Destroy.facet.loc22_13.2 [concrete = constants.%Destroy.facet.68c]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%.loc22_13.2)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc16_9.1(%self.param: ref %ptr.454) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc16_9.2(%self.param: ref %struct_type.vptr) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc16_9.3(%self.param: ref %NonTrivialDynamicClass) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc16_9.4(%self.param: ref %const.a62) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- fail_todo_nontrivial_const_abstract_class.carbon = $fail_todo_nontrivial_const_abstract_class
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %NonTrivialAbstract: type = class_type @NonTrivialAbstract [concrete]
// CHECK:STDOUT:   %DestroyImpl.type: type = facet_type <@DestroyImpl> [concrete]
// CHECK:STDOUT:   %const.e27: type = const_type %NonTrivialAbstract [concrete]
// CHECK:STDOUT:   %Make.type: type = fn_type @Make [concrete]
// CHECK:STDOUT:   %Make: %Make.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %TrivialDestroyImpl.type: type = facet_type <@TrivialDestroyImpl> [concrete]
// CHECK:STDOUT:   %StaticDestroy.type: type = fn_type @StaticDestroy [concrete]
// CHECK:STDOUT:   %StaticDestroy: %StaticDestroy.type = struct_value () [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .DestroyImpl = %Core.DestroyImpl
// CHECK:STDOUT:     .SubobjectDestroy = %Core.SubobjectDestroy
// CHECK:STDOUT:     .Destroy = %Core.Destroy
// CHECK:STDOUT:     .TrivialDestroyImpl = %Core.TrivialDestroyImpl
// CHECK:STDOUT:     .StaticDestroy = %Core.StaticDestroy
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.DestroyImpl: type = import_ref Core//prelude/parts/destroy, DestroyImpl, loaded [concrete = constants.%DestroyImpl.type]
// CHECK:STDOUT:   %Core.SubobjectDestroy: type = import_ref Core//prelude/parts/destroy, SubobjectDestroy, loaded [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %Core.Destroy: type = import_ref Core//prelude/parts/destroy, Destroy, loaded [concrete = constants.%Destroy.type]
// CHECK:STDOUT:   %Core.TrivialDestroyImpl: type = import_ref Core//prelude/parts/destroy, TrivialDestroyImpl, loaded [concrete = constants.%TrivialDestroyImpl.type]
// CHECK:STDOUT:   %Core.StaticDestroy: %StaticDestroy.type = import_ref Core//prelude/parts/destroy, StaticDestroy, loaded [concrete = constants.%StaticDestroy]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @Test() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Const.ref.loc24: type = name_ref Const, file.%Const [concrete = constants.%const.e27]
// CHECK:STDOUT:   %Core.ref.loc24: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:   %SubobjectDestroy.ref: type = name_ref SubobjectDestroy, imports.%Core.SubobjectDestroy [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %x.var: ref <error> = var_storage %x.var_patt [concrete = <error>]
// CHECK:STDOUT:   %Make.ref: %Make.type = name_ref Make, file.%Make.decl [concrete = constants.%Make]
// CHECK:STDOUT:   %Make.call: init <error> = call %Make.ref()
// CHECK:STDOUT:   assign %x.var, <error>
// CHECK:STDOUT:   %Const.ref.loc67: type = name_ref Const, file.%Const [concrete = constants.%const.e27]
// CHECK:STDOUT:   %x: <error> = wrapper_binding x, <error> [concrete = <error>]
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %x.patt: <error> = ref_binding_pattern x [concrete = <error>]
// CHECK:STDOUT:     %x.var_patt: <error> = var_pattern %x.patt [concrete = <error>]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- fail_todo_nontrivial_const_class_derived_from_nontrivial_abstract.carbon = $fail_todo_nontrivial_const_class_derived_from_nontrivial_abstract
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %DestroyImpl.type: type = facet_type <@DestroyImpl> [concrete]
// CHECK:STDOUT:   %Derived: type = class_type @Derived [concrete]
// CHECK:STDOUT:   %const.bdc: type = const_type %Derived [concrete]
// CHECK:STDOUT:   %MakeClass.type: type = fn_type @MakeClass [concrete]
// CHECK:STDOUT:   %MakeClass: %MakeClass.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %TrivialDestroyImpl.type: type = facet_type <@TrivialDestroyImpl> [concrete]
// CHECK:STDOUT:   %StaticDestroy.type: type = fn_type @StaticDestroy [concrete]
// CHECK:STDOUT:   %StaticDestroy: %StaticDestroy.type = struct_value () [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .DestroyImpl = %Core.DestroyImpl
// CHECK:STDOUT:     .SubobjectDestroy = %Core.SubobjectDestroy
// CHECK:STDOUT:     .Destroy = %Core.Destroy
// CHECK:STDOUT:     .TrivialDestroyImpl = %Core.TrivialDestroyImpl
// CHECK:STDOUT:     .StaticDestroy = %Core.StaticDestroy
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.DestroyImpl: type = import_ref Core//prelude/parts/destroy, DestroyImpl, loaded [concrete = constants.%DestroyImpl.type]
// CHECK:STDOUT:   %Core.SubobjectDestroy: type = import_ref Core//prelude/parts/destroy, SubobjectDestroy, loaded [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %Core.Destroy: type = import_ref Core//prelude/parts/destroy, Destroy, loaded [concrete = constants.%Destroy.type]
// CHECK:STDOUT:   %Core.TrivialDestroyImpl: type = import_ref Core//prelude/parts/destroy, TrivialDestroyImpl, loaded [concrete = constants.%TrivialDestroyImpl.type]
// CHECK:STDOUT:   %Core.StaticDestroy: %StaticDestroy.type = import_ref Core//prelude/parts/destroy, StaticDestroy, loaded [concrete = constants.%StaticDestroy]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @Test() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Class.ref.loc28: type = name_ref Class, file.%Class [concrete = constants.%const.bdc]
// CHECK:STDOUT:   %Core.ref.loc28: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:   %SubobjectDestroy.ref: type = name_ref SubobjectDestroy, imports.%Core.SubobjectDestroy [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %MakeClass.ref: %MakeClass.type = name_ref MakeClass, file.%MakeClass.decl [concrete = constants.%MakeClass]
// CHECK:STDOUT:   %.loc55_13.1: ref %const.bdc = temporary_storage
// CHECK:STDOUT:   %MakeClass.call: init %const.bdc to %.loc55_13.1 = call %MakeClass.ref()
// CHECK:STDOUT:   %.loc55_13.2: ref %const.bdc = temporary %.loc55_13.1, %MakeClass.call
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
