// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/array.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/impl/custom_witness/destruction/nontrivial/arrays.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/impl/custom_witness/destruction/nontrivial/arrays.carbon

// TODO: builtin array type destruction should be trivial, and defer to
// `Core.Array as Core.Destroy`.

// --- types.carbon
library "[[@TEST_NAME]]";

// `HasNonTrivialDestruction.(SubobjectDestroy.Op)` is a no-op because it
// doesn't have any fields that require it to be non-trivial.
class HasNonTrivialDestruction {
  impl as Core.DestroyImpl {
    fn Op(unused self) {}
  }
}

// --- nontrivial_one_element.carbon
library "[[@TEST_NAME]]";

import library "types";

alias Array = array(HasNonTrivialDestruction, 1);
fn MakeArray() -> Array;

fn Test() {
  //@dump-sem-ir-begin
  Array as Core.SubobjectDestroy;
  //@dump-sem-ir-end

  Array as Core.Destroy;

  //@dump-sem-ir-begin
  MakeArray();
  //@dump-sem-ir-end
}

// --- nontrivial_multiple_elements.carbon
library "[[@TEST_NAME]]";

import library "types";

alias Array = array(HasNonTrivialDestruction, 2);
fn MakeArray() -> Array;

fn Test() {
  //@dump-sem-ir-begin
  Array as Core.SubobjectDestroy;
  //@dump-sem-ir-end

  Array as Core.Destroy;

  //@dump-sem-ir-begin
  MakeArray();
  //@dump-sem-ir-end
}

// --- nontrivial_array_of_array_one_element_both.carbon
library "[[@TEST_NAME]]";

import library "types";

alias Array = array(array(HasNonTrivialDestruction, 1), 1);
fn MakeArray() -> Array;

fn Test() {
  //@dump-sem-ir-begin
  Array as Core.SubobjectDestroy;
  //@dump-sem-ir-end

  Array as Core.Destroy;

  //@dump-sem-ir-begin
  MakeArray();
  //@dump-sem-ir-end
}

// --- nontrivial_array_of_array_one_element_inner.carbon
library "[[@TEST_NAME]]";

import library "types";

alias Array = array(array(HasNonTrivialDestruction, 1), 4);
fn MakeArray() -> Array;

fn Test() {
  //@dump-sem-ir-begin
  Array as Core.SubobjectDestroy;
  //@dump-sem-ir-end

  Array as Core.Destroy;

  //@dump-sem-ir-begin
  MakeArray();
  //@dump-sem-ir-end
}

// --- nontrivial_array_of_array_one_element_outer.carbon
library "[[@TEST_NAME]]";

import library "types";

alias Array = array(array(HasNonTrivialDestruction, 4), 1);
fn MakeArray() -> Array;

fn Test() {
  //@dump-sem-ir-begin
  Array as Core.SubobjectDestroy;
  //@dump-sem-ir-end

  Array as Core.Destroy;

  //@dump-sem-ir-begin
  MakeArray();
  //@dump-sem-ir-end
}

// --- nontrivial_array_of_array_multiple_elements_both.carbon
library "[[@TEST_NAME]]";

import library "types";

alias Array = array(array(HasNonTrivialDestruction, 4), 43);
fn MakeArray() -> Array;

fn Test() {
  //@dump-sem-ir-begin
  Array as Core.SubobjectDestroy;
  //@dump-sem-ir-end

  Array as Core.Destroy;

  //@dump-sem-ir-begin
  MakeArray();
  //@dump-sem-ir-end
}

// --- nontrivial_array_adapter_one_element.carbon
library "[[@TEST_NAME]]";

// Not in `adapters.carbon`, since that file uses a smaller `min_prelude` than arrays.

import library "types";

class Adapter {
  adapt array(HasNonTrivialDestruction, 1);
}

fn MakeAdapter() -> Adapter;

fn Test() {
  //@dump-sem-ir-begin
  Adapter as Core.SubobjectDestroy;
  //@dump-sem-ir-end

  Adapter as Core.Destroy;

  //@dump-sem-ir-begin
  MakeAdapter();
  //@dump-sem-ir-end
}

// --- nontrivial_array_adapter_multiple_elements.carbon
library "[[@TEST_NAME]]";

// Not in `adapters.carbon`, since that file uses a smaller `min_prelude` than arrays.

import library "types";

class Adapter {
  adapt array(HasNonTrivialDestruction, 3);
}

fn MakeAdapter() -> Adapter;

fn Test() {
  //@dump-sem-ir-begin
  Adapter as Core.SubobjectDestroy;
  //@dump-sem-ir-end

  Adapter as Core.Destroy;

  //@dump-sem-ir-begin
  MakeAdapter();
  //@dump-sem-ir-end
}

// --- nontrivial_const_array_one_element.carbon
library "[[@TEST_NAME]]";

// Not in `const.carbon`, since that file uses a smaller `min_prelude` than arrays.

import library "types";

alias Array = const array(HasNonTrivialDestruction, 1);
fn MakeArray() -> Array;

fn Test() {
  //@dump-sem-ir-begin
  Array as Core.SubobjectDestroy;
  //@dump-sem-ir-end

  Array as Core.Destroy;

  //@dump-sem-ir-begin
  MakeArray();
  //@dump-sem-ir-end
}

// --- nontrivial_const_array_multiple_elements.carbon
library "[[@TEST_NAME]]";

// Not in `consnt.carbon`, since that file uses a smaller `min_prelude` than arrays.

import library "types";

alias Array = const array(HasNonTrivialDestruction, 4);
fn MakeArray() -> Array;

fn Test() {
  //@dump-sem-ir-begin
  Array as Core.SubobjectDestroy;
  //@dump-sem-ir-end

  Array as Core.Destroy;

  //@dump-sem-ir-begin
  MakeArray();
  //@dump-sem-ir-end
}

// --- nontrivial_array_of_const_one_element.carbon
library "[[@TEST_NAME]]";

// Not in `const.carbon`, since that file uses a smaller `min_prelude` than arrays.

import library "types";

alias Array = array(const HasNonTrivialDestruction, 1);
fn MakeArray() -> Array;

fn Test() {
  //@dump-sem-ir-begin
  Array as Core.SubobjectDestroy;
  //@dump-sem-ir-end

  Array as Core.Destroy;

  //@dump-sem-ir-begin
  MakeArray();
  //@dump-sem-ir-end
}

// --- nontrivial_array_of_const_multiple_elements.carbon
library "[[@TEST_NAME]]";

// Not in `const.carbon`, since that file uses a smaller `min_prelude` than arrays.

import library "types";

alias Array = array(const HasNonTrivialDestruction, 6);
fn MakeArray() -> Array;

fn Test() {
  //@dump-sem-ir-begin
  Array as Core.SubobjectDestroy;
  //@dump-sem-ir-end

  Array as Core.Destroy;

  //@dump-sem-ir-begin
  MakeArray();
  //@dump-sem-ir-end
}

// CHECK:STDOUT: --- nontrivial_one_element.carbon = $nontrivial_one_element
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction: type = class_type @HasNonTrivialDestruction [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %int_1.5b8: Core.IntLiteral = int_value 1 [concrete]
// CHECK:STDOUT:   %Array.type: type = parameterized_class_name_type @Array [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %Array.generic: %Array.type = struct_value () [concrete]
// CHECK:STDOUT:   %N.d23: Core.IntLiteral = symbolic_binding N, 1 [symbolic]
// CHECK:STDOUT:   %Array.1a9: type = class_type @Array, @Array(%HasNonTrivialDestruction, %int_1.5b8) [concrete]
// CHECK:STDOUT:   %MakeArray.type: type = fn_type @MakeArray [concrete]
// CHECK:STDOUT:   %MakeArray: %MakeArray.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %DestroyImpl.type: type = facet_type <@DestroyImpl> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %TrivialDestroyImpl.type: type = facet_type <@TrivialDestroyImpl> [concrete]
// CHECK:STDOUT:   %T.d3e: %Destroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.2: type = fn_type @SubobjectDestroy.WithSelf.Op.loc10_9.2 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.2: %SubobjectDestroy.WithSelf.Op.type.6870fd.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.2: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.2), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.8d4: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.107 [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type: type = fn_type @HasNonTrivialDestruction.as.DestroyImpl.impl.Op [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction.as.DestroyImpl.impl.Op: %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.3: type = fn_type @SubobjectDestroy.WithSelf.Op.loc10_9.3 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.3: %SubobjectDestroy.WithSelf.Op.type.6870fd.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.3: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.3), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.a97: %SubobjectDestroy.type = facet_value %Array.1a9, (%custom_witness.b80ef6.3) [concrete]
// CHECK:STDOUT:   %Array.as.DestroyImpl.impl.Op.type.730: type = fn_type @Array.as.DestroyImpl.impl.Op.3, @Array.as.DestroyImpl.impl.2ba(%T.d3e, %N.d23) [symbolic]
// CHECK:STDOUT:   %Array.as.DestroyImpl.impl.Op.6ed: %Array.as.DestroyImpl.impl.Op.type.730 = struct_value () [symbolic]
// CHECK:STDOUT:   %StaticDestroy.type: type = fn_type @StaticDestroy [concrete]
// CHECK:STDOUT:   %StaticDestroy: %StaticDestroy.type = struct_value () [concrete]
// CHECK:STDOUT:   %Destroy.facet.39f: %Destroy.type = facet_value %HasNonTrivialDestruction, (%custom_witness.b80ef6.2, %DestroyImpl.impl_witness.8d4) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.57c: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.2ca, @Array.as.DestroyImpl.impl.2ba(%Destroy.facet.39f, %int_1.5b8) [concrete]
// CHECK:STDOUT:   %Destroy.facet.df0: %Destroy.type = facet_value %Array.1a9, (%custom_witness.b80ef6.3, %DestroyImpl.impl_witness.57c) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .Array = %Core.Array
// CHECK:STDOUT:     .SubobjectDestroy = %Core.SubobjectDestroy
// CHECK:STDOUT:     .DestroyImpl = %Core.DestroyImpl
// CHECK:STDOUT:     .Destroy = %Core.Destroy
// CHECK:STDOUT:     .TrivialDestroyImpl = %Core.TrivialDestroyImpl
// CHECK:STDOUT:     .StaticDestroy = %Core.StaticDestroy
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.Array: %Array.type = import_ref Core//prelude/parts/array, Array, loaded [concrete = constants.%Array.generic]
// CHECK:STDOUT:   %Core.SubobjectDestroy: type = import_ref Core//prelude/parts/destroy, SubobjectDestroy, loaded [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %Core.DestroyImpl: type = import_ref Core//prelude/parts/destroy, DestroyImpl, loaded [concrete = constants.%DestroyImpl.type]
// CHECK:STDOUT:   %Main.import_ref.546: %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type = import_ref Main//types, loc7_24, loaded [concrete = constants.%HasNonTrivialDestruction.as.DestroyImpl.impl.Op]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.107 = impl_witness_table (%Main.import_ref.546), @HasNonTrivialDestruction.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Core.Destroy: type = import_ref Core//prelude/parts/destroy, Destroy, loaded [concrete = constants.%Destroy.type]
// CHECK:STDOUT:   %Core.import_ref.5a3: @Array.as.DestroyImpl.impl.2ba.%Array.as.DestroyImpl.impl.Op.type (%Array.as.DestroyImpl.impl.Op.type.730) = import_ref Core//prelude/parts/array, loc{{\d+_\d+}}, loaded [symbolic = @Array.as.DestroyImpl.impl.2ba.%Array.as.DestroyImpl.impl.Op (constants.%Array.as.DestroyImpl.impl.Op.6ed)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.2ca = impl_witness_table (%Core.import_ref.5a3), @Array.as.DestroyImpl.impl.2ba [concrete]
// CHECK:STDOUT:   %Core.TrivialDestroyImpl: type = import_ref Core//prelude/parts/destroy, TrivialDestroyImpl, loaded [concrete = constants.%TrivialDestroyImpl.type]
// CHECK:STDOUT:   %Core.StaticDestroy: %StaticDestroy.type = import_ref Core//prelude/parts/destroy, StaticDestroy, loaded [concrete = constants.%StaticDestroy]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @Test() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Array.ref.loc10: type = name_ref Array, file.%Array.loc5_7 [concrete = constants.%Array.1a9]
// CHECK:STDOUT:   %Core.ref.loc10: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:   %SubobjectDestroy.ref: type = name_ref SubobjectDestroy, imports.%Core.SubobjectDestroy [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %SubobjectDestroy.facet: %SubobjectDestroy.type = facet_value %Array.ref.loc10, (constants.%custom_witness.b80ef6.3) [concrete = constants.%SubobjectDestroy.facet.a97]
// CHECK:STDOUT:   %.loc10: %SubobjectDestroy.type = converted %Array.ref.loc10, %SubobjectDestroy.facet [concrete = constants.%SubobjectDestroy.facet.a97]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %MakeArray.ref: %MakeArray.type = name_ref MakeArray, file.%MakeArray.decl [concrete = constants.%MakeArray]
// CHECK:STDOUT:   %.loc16_13.1: ref %Array.1a9 = temporary_storage
// CHECK:STDOUT:   %MakeArray.call: init %Array.1a9 to %.loc16_13.1 = call %MakeArray.ref()
// CHECK:STDOUT:   %.loc16_13.2: ref %Array.1a9 = temporary %.loc16_13.1, %MakeArray.call
// CHECK:STDOUT:   %Destroy.facet.loc16_13.1: %Destroy.type = facet_value constants.%Array.1a9, (constants.%custom_witness.b80ef6.3, constants.%DestroyImpl.impl_witness.57c) [concrete = constants.%Destroy.facet.df0]
// CHECK:STDOUT:   %.loc16_13.3: %Destroy.type = converted constants.%Array.1a9, %Destroy.facet.loc16_13.1 [concrete = constants.%Destroy.facet.df0]
// CHECK:STDOUT:   %Destroy.facet.loc16_13.2: %Destroy.type = facet_value constants.%Array.1a9, (constants.%custom_witness.b80ef6.3, constants.%DestroyImpl.impl_witness.57c) [concrete = constants.%Destroy.facet.df0]
// CHECK:STDOUT:   %.loc16_13.4: %Destroy.type = converted constants.%Array.1a9, %Destroy.facet.loc16_13.2 [concrete = constants.%Destroy.facet.df0]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%.loc16_13.2)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc10_9.1(%self.param: ref %empty_struct_type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc10_9.2(%self.param: ref %HasNonTrivialDestruction) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc10_9.3(%self.param: ref %Array.1a9) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- nontrivial_multiple_elements.carbon = $nontrivial_multiple_elements
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction: type = class_type @HasNonTrivialDestruction [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %int_2.ecc: Core.IntLiteral = int_value 2 [concrete]
// CHECK:STDOUT:   %Array.type: type = parameterized_class_name_type @Array [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %Array.generic: %Array.type = struct_value () [concrete]
// CHECK:STDOUT:   %N.d23: Core.IntLiteral = symbolic_binding N, 1 [symbolic]
// CHECK:STDOUT:   %Array.0e1: type = class_type @Array, @Array(%HasNonTrivialDestruction, %int_2.ecc) [concrete]
// CHECK:STDOUT:   %MakeArray.type: type = fn_type @MakeArray [concrete]
// CHECK:STDOUT:   %MakeArray: %MakeArray.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %DestroyImpl.type: type = facet_type <@DestroyImpl> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %TrivialDestroyImpl.type: type = facet_type <@TrivialDestroyImpl> [concrete]
// CHECK:STDOUT:   %T.d3e: %Destroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.2: type = fn_type @SubobjectDestroy.WithSelf.Op.loc10_9.2 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.2: %SubobjectDestroy.WithSelf.Op.type.6870fd.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.2: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.2), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.8d4: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.107 [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type: type = fn_type @HasNonTrivialDestruction.as.DestroyImpl.impl.Op [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction.as.DestroyImpl.impl.Op: %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.3: type = fn_type @SubobjectDestroy.WithSelf.Op.loc10_9.3 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.3: %SubobjectDestroy.WithSelf.Op.type.6870fd.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.3: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.3), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.681: %SubobjectDestroy.type = facet_value %Array.0e1, (%custom_witness.b80ef6.3) [concrete]
// CHECK:STDOUT:   %Array.as.DestroyImpl.impl.Op.type.730: type = fn_type @Array.as.DestroyImpl.impl.Op.3, @Array.as.DestroyImpl.impl.2ba(%T.d3e, %N.d23) [symbolic]
// CHECK:STDOUT:   %Array.as.DestroyImpl.impl.Op.6ed: %Array.as.DestroyImpl.impl.Op.type.730 = struct_value () [symbolic]
// CHECK:STDOUT:   %StaticDestroy.type: type = fn_type @StaticDestroy [concrete]
// CHECK:STDOUT:   %StaticDestroy: %StaticDestroy.type = struct_value () [concrete]
// CHECK:STDOUT:   %Destroy.facet.39f: %Destroy.type = facet_value %HasNonTrivialDestruction, (%custom_witness.b80ef6.2, %DestroyImpl.impl_witness.8d4) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.ee1: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.2ca, @Array.as.DestroyImpl.impl.2ba(%Destroy.facet.39f, %int_2.ecc) [concrete]
// CHECK:STDOUT:   %Destroy.facet.926: %Destroy.type = facet_value %Array.0e1, (%custom_witness.b80ef6.3, %DestroyImpl.impl_witness.ee1) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .Array = %Core.Array
// CHECK:STDOUT:     .SubobjectDestroy = %Core.SubobjectDestroy
// CHECK:STDOUT:     .DestroyImpl = %Core.DestroyImpl
// CHECK:STDOUT:     .Destroy = %Core.Destroy
// CHECK:STDOUT:     .TrivialDestroyImpl = %Core.TrivialDestroyImpl
// CHECK:STDOUT:     .StaticDestroy = %Core.StaticDestroy
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.Array: %Array.type = import_ref Core//prelude/parts/array, Array, loaded [concrete = constants.%Array.generic]
// CHECK:STDOUT:   %Core.SubobjectDestroy: type = import_ref Core//prelude/parts/destroy, SubobjectDestroy, loaded [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %Core.DestroyImpl: type = import_ref Core//prelude/parts/destroy, DestroyImpl, loaded [concrete = constants.%DestroyImpl.type]
// CHECK:STDOUT:   %Main.import_ref.546: %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type = import_ref Main//types, loc7_24, loaded [concrete = constants.%HasNonTrivialDestruction.as.DestroyImpl.impl.Op]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.107 = impl_witness_table (%Main.import_ref.546), @HasNonTrivialDestruction.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Core.Destroy: type = import_ref Core//prelude/parts/destroy, Destroy, loaded [concrete = constants.%Destroy.type]
// CHECK:STDOUT:   %Core.import_ref.5a3: @Array.as.DestroyImpl.impl.2ba.%Array.as.DestroyImpl.impl.Op.type (%Array.as.DestroyImpl.impl.Op.type.730) = import_ref Core//prelude/parts/array, loc{{\d+_\d+}}, loaded [symbolic = @Array.as.DestroyImpl.impl.2ba.%Array.as.DestroyImpl.impl.Op (constants.%Array.as.DestroyImpl.impl.Op.6ed)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.2ca = impl_witness_table (%Core.import_ref.5a3), @Array.as.DestroyImpl.impl.2ba [concrete]
// CHECK:STDOUT:   %Core.TrivialDestroyImpl: type = import_ref Core//prelude/parts/destroy, TrivialDestroyImpl, loaded [concrete = constants.%TrivialDestroyImpl.type]
// CHECK:STDOUT:   %Core.StaticDestroy: %StaticDestroy.type = import_ref Core//prelude/parts/destroy, StaticDestroy, loaded [concrete = constants.%StaticDestroy]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @Test() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Array.ref.loc10: type = name_ref Array, file.%Array.loc5_7 [concrete = constants.%Array.0e1]
// CHECK:STDOUT:   %Core.ref.loc10: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:   %SubobjectDestroy.ref: type = name_ref SubobjectDestroy, imports.%Core.SubobjectDestroy [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %SubobjectDestroy.facet: %SubobjectDestroy.type = facet_value %Array.ref.loc10, (constants.%custom_witness.b80ef6.3) [concrete = constants.%SubobjectDestroy.facet.681]
// CHECK:STDOUT:   %.loc10: %SubobjectDestroy.type = converted %Array.ref.loc10, %SubobjectDestroy.facet [concrete = constants.%SubobjectDestroy.facet.681]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %MakeArray.ref: %MakeArray.type = name_ref MakeArray, file.%MakeArray.decl [concrete = constants.%MakeArray]
// CHECK:STDOUT:   %.loc16_13.1: ref %Array.0e1 = temporary_storage
// CHECK:STDOUT:   %MakeArray.call: init %Array.0e1 to %.loc16_13.1 = call %MakeArray.ref()
// CHECK:STDOUT:   %.loc16_13.2: ref %Array.0e1 = temporary %.loc16_13.1, %MakeArray.call
// CHECK:STDOUT:   %Destroy.facet.loc16_13.1: %Destroy.type = facet_value constants.%Array.0e1, (constants.%custom_witness.b80ef6.3, constants.%DestroyImpl.impl_witness.ee1) [concrete = constants.%Destroy.facet.926]
// CHECK:STDOUT:   %.loc16_13.3: %Destroy.type = converted constants.%Array.0e1, %Destroy.facet.loc16_13.1 [concrete = constants.%Destroy.facet.926]
// CHECK:STDOUT:   %Destroy.facet.loc16_13.2: %Destroy.type = facet_value constants.%Array.0e1, (constants.%custom_witness.b80ef6.3, constants.%DestroyImpl.impl_witness.ee1) [concrete = constants.%Destroy.facet.926]
// CHECK:STDOUT:   %.loc16_13.4: %Destroy.type = converted constants.%Array.0e1, %Destroy.facet.loc16_13.2 [concrete = constants.%Destroy.facet.926]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%.loc16_13.2)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc10_9.1(%self.param: ref %empty_struct_type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc10_9.2(%self.param: ref %HasNonTrivialDestruction) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc10_9.3(%self.param: ref %Array.0e1) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- nontrivial_array_of_array_one_element_both.carbon = $nontrivial_array_of_array_one_element_both
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction: type = class_type @HasNonTrivialDestruction [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %int_1.5b8: Core.IntLiteral = int_value 1 [concrete]
// CHECK:STDOUT:   %Array.type: type = parameterized_class_name_type @Array [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %Array.generic: %Array.type = struct_value () [concrete]
// CHECK:STDOUT:   %N.d23: Core.IntLiteral = symbolic_binding N, 1 [symbolic]
// CHECK:STDOUT:   %Array.1a9: type = class_type @Array, @Array(%HasNonTrivialDestruction, %int_1.5b8) [concrete]
// CHECK:STDOUT:   %Array.882: type = class_type @Array, @Array(%Array.1a9, %int_1.5b8) [concrete]
// CHECK:STDOUT:   %MakeArray.type: type = fn_type @MakeArray [concrete]
// CHECK:STDOUT:   %MakeArray: %MakeArray.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %DestroyImpl.type: type = facet_type <@DestroyImpl> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %TrivialDestroyImpl.type: type = facet_type <@TrivialDestroyImpl> [concrete]
// CHECK:STDOUT:   %T.d3e: %Destroy.type = symbolic_binding T, 0 [symbolic]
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
// CHECK:STDOUT:   %custom_witness.b80ef6.4: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.4), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.ebd: %SubobjectDestroy.type = facet_value %Array.882, (%custom_witness.b80ef6.4) [concrete]
// CHECK:STDOUT:   %Array.as.DestroyImpl.impl.Op.type.730: type = fn_type @Array.as.DestroyImpl.impl.Op.3, @Array.as.DestroyImpl.impl.2ba(%T.d3e, %N.d23) [symbolic]
// CHECK:STDOUT:   %Array.as.DestroyImpl.impl.Op.6ed: %Array.as.DestroyImpl.impl.Op.type.730 = struct_value () [symbolic]
// CHECK:STDOUT:   %StaticDestroy.type: type = fn_type @StaticDestroy [concrete]
// CHECK:STDOUT:   %StaticDestroy: %StaticDestroy.type = struct_value () [concrete]
// CHECK:STDOUT:   %Destroy.facet.39f: %Destroy.type = facet_value %HasNonTrivialDestruction, (%custom_witness.b80ef6.2, %DestroyImpl.impl_witness.8d4) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.57c: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.2ca, @Array.as.DestroyImpl.impl.2ba(%Destroy.facet.39f, %int_1.5b8) [concrete]
// CHECK:STDOUT:   %Destroy.facet.df0: %Destroy.type = facet_value %Array.1a9, (%custom_witness.b80ef6.3, %DestroyImpl.impl_witness.57c) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.8e5: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.2ca, @Array.as.DestroyImpl.impl.2ba(%Destroy.facet.df0, %int_1.5b8) [concrete]
// CHECK:STDOUT:   %Destroy.facet.f11: %Destroy.type = facet_value %Array.882, (%custom_witness.b80ef6.4, %DestroyImpl.impl_witness.8e5) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .Array = %Core.Array
// CHECK:STDOUT:     .SubobjectDestroy = %Core.SubobjectDestroy
// CHECK:STDOUT:     .DestroyImpl = %Core.DestroyImpl
// CHECK:STDOUT:     .Destroy = %Core.Destroy
// CHECK:STDOUT:     .TrivialDestroyImpl = %Core.TrivialDestroyImpl
// CHECK:STDOUT:     .StaticDestroy = %Core.StaticDestroy
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.Array: %Array.type = import_ref Core//prelude/parts/array, Array, loaded [concrete = constants.%Array.generic]
// CHECK:STDOUT:   %Core.SubobjectDestroy: type = import_ref Core//prelude/parts/destroy, SubobjectDestroy, loaded [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %Core.DestroyImpl: type = import_ref Core//prelude/parts/destroy, DestroyImpl, loaded [concrete = constants.%DestroyImpl.type]
// CHECK:STDOUT:   %Main.import_ref.546: %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type = import_ref Main//types, loc7_24, loaded [concrete = constants.%HasNonTrivialDestruction.as.DestroyImpl.impl.Op]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.107 = impl_witness_table (%Main.import_ref.546), @HasNonTrivialDestruction.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Core.Destroy: type = import_ref Core//prelude/parts/destroy, Destroy, loaded [concrete = constants.%Destroy.type]
// CHECK:STDOUT:   %Core.import_ref.5a3: @Array.as.DestroyImpl.impl.2ba.%Array.as.DestroyImpl.impl.Op.type (%Array.as.DestroyImpl.impl.Op.type.730) = import_ref Core//prelude/parts/array, loc{{\d+_\d+}}, loaded [symbolic = @Array.as.DestroyImpl.impl.2ba.%Array.as.DestroyImpl.impl.Op (constants.%Array.as.DestroyImpl.impl.Op.6ed)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.2ca = impl_witness_table (%Core.import_ref.5a3), @Array.as.DestroyImpl.impl.2ba [concrete]
// CHECK:STDOUT:   %Core.TrivialDestroyImpl: type = import_ref Core//prelude/parts/destroy, TrivialDestroyImpl, loaded [concrete = constants.%TrivialDestroyImpl.type]
// CHECK:STDOUT:   %Core.StaticDestroy: %StaticDestroy.type = import_ref Core//prelude/parts/destroy, StaticDestroy, loaded [concrete = constants.%StaticDestroy]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @Test() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Array.ref.loc10: type = name_ref Array, file.%Array.loc5_7 [concrete = constants.%Array.882]
// CHECK:STDOUT:   %Core.ref.loc10: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:   %SubobjectDestroy.ref: type = name_ref SubobjectDestroy, imports.%Core.SubobjectDestroy [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %SubobjectDestroy.facet: %SubobjectDestroy.type = facet_value %Array.ref.loc10, (constants.%custom_witness.b80ef6.4) [concrete = constants.%SubobjectDestroy.facet.ebd]
// CHECK:STDOUT:   %.loc10: %SubobjectDestroy.type = converted %Array.ref.loc10, %SubobjectDestroy.facet [concrete = constants.%SubobjectDestroy.facet.ebd]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %MakeArray.ref: %MakeArray.type = name_ref MakeArray, file.%MakeArray.decl [concrete = constants.%MakeArray]
// CHECK:STDOUT:   %.loc16_13.1: ref %Array.882 = temporary_storage
// CHECK:STDOUT:   %MakeArray.call: init %Array.882 to %.loc16_13.1 = call %MakeArray.ref()
// CHECK:STDOUT:   %.loc16_13.2: ref %Array.882 = temporary %.loc16_13.1, %MakeArray.call
// CHECK:STDOUT:   %Destroy.facet.loc16_13.1: %Destroy.type = facet_value constants.%Array.882, (constants.%custom_witness.b80ef6.4, constants.%DestroyImpl.impl_witness.8e5) [concrete = constants.%Destroy.facet.f11]
// CHECK:STDOUT:   %.loc16_13.3: %Destroy.type = converted constants.%Array.882, %Destroy.facet.loc16_13.1 [concrete = constants.%Destroy.facet.f11]
// CHECK:STDOUT:   %Destroy.facet.loc16_13.2: %Destroy.type = facet_value constants.%Array.882, (constants.%custom_witness.b80ef6.4, constants.%DestroyImpl.impl_witness.8e5) [concrete = constants.%Destroy.facet.f11]
// CHECK:STDOUT:   %.loc16_13.4: %Destroy.type = converted constants.%Array.882, %Destroy.facet.loc16_13.2 [concrete = constants.%Destroy.facet.f11]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%.loc16_13.2)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc10_9.1(%self.param: ref %empty_struct_type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc10_9.2(%self.param: ref %HasNonTrivialDestruction) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc10_9.3(%self.param: ref %Array.1a9) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc10_9.4(%self.param: ref %Array.882) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- nontrivial_array_of_array_one_element_inner.carbon = $nontrivial_array_of_array_one_element_inner
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction: type = class_type @HasNonTrivialDestruction [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %int_1.5b8: Core.IntLiteral = int_value 1 [concrete]
// CHECK:STDOUT:   %Array.type: type = parameterized_class_name_type @Array [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %Array.generic: %Array.type = struct_value () [concrete]
// CHECK:STDOUT:   %N.d23: Core.IntLiteral = symbolic_binding N, 1 [symbolic]
// CHECK:STDOUT:   %Array.1a9: type = class_type @Array, @Array(%HasNonTrivialDestruction, %int_1.5b8) [concrete]
// CHECK:STDOUT:   %int_4.0c1: Core.IntLiteral = int_value 4 [concrete]
// CHECK:STDOUT:   %Array.129: type = class_type @Array, @Array(%Array.1a9, %int_4.0c1) [concrete]
// CHECK:STDOUT:   %MakeArray.type: type = fn_type @MakeArray [concrete]
// CHECK:STDOUT:   %MakeArray: %MakeArray.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %DestroyImpl.type: type = facet_type <@DestroyImpl> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %TrivialDestroyImpl.type: type = facet_type <@TrivialDestroyImpl> [concrete]
// CHECK:STDOUT:   %T.d3e: %Destroy.type = symbolic_binding T, 0 [symbolic]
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
// CHECK:STDOUT:   %custom_witness.b80ef6.4: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.4), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.8b8: %SubobjectDestroy.type = facet_value %Array.129, (%custom_witness.b80ef6.4) [concrete]
// CHECK:STDOUT:   %Array.as.DestroyImpl.impl.Op.type.730: type = fn_type @Array.as.DestroyImpl.impl.Op.3, @Array.as.DestroyImpl.impl.2ba(%T.d3e, %N.d23) [symbolic]
// CHECK:STDOUT:   %Array.as.DestroyImpl.impl.Op.6ed: %Array.as.DestroyImpl.impl.Op.type.730 = struct_value () [symbolic]
// CHECK:STDOUT:   %StaticDestroy.type: type = fn_type @StaticDestroy [concrete]
// CHECK:STDOUT:   %StaticDestroy: %StaticDestroy.type = struct_value () [concrete]
// CHECK:STDOUT:   %Destroy.facet.39f: %Destroy.type = facet_value %HasNonTrivialDestruction, (%custom_witness.b80ef6.2, %DestroyImpl.impl_witness.8d4) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.57c: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.2ca, @Array.as.DestroyImpl.impl.2ba(%Destroy.facet.39f, %int_1.5b8) [concrete]
// CHECK:STDOUT:   %Destroy.facet.df0: %Destroy.type = facet_value %Array.1a9, (%custom_witness.b80ef6.3, %DestroyImpl.impl_witness.57c) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.d4a: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.2ca, @Array.as.DestroyImpl.impl.2ba(%Destroy.facet.df0, %int_4.0c1) [concrete]
// CHECK:STDOUT:   %Destroy.facet.c99: %Destroy.type = facet_value %Array.129, (%custom_witness.b80ef6.4, %DestroyImpl.impl_witness.d4a) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .Array = %Core.Array
// CHECK:STDOUT:     .SubobjectDestroy = %Core.SubobjectDestroy
// CHECK:STDOUT:     .DestroyImpl = %Core.DestroyImpl
// CHECK:STDOUT:     .Destroy = %Core.Destroy
// CHECK:STDOUT:     .TrivialDestroyImpl = %Core.TrivialDestroyImpl
// CHECK:STDOUT:     .StaticDestroy = %Core.StaticDestroy
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.Array: %Array.type = import_ref Core//prelude/parts/array, Array, loaded [concrete = constants.%Array.generic]
// CHECK:STDOUT:   %Core.SubobjectDestroy: type = import_ref Core//prelude/parts/destroy, SubobjectDestroy, loaded [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %Core.DestroyImpl: type = import_ref Core//prelude/parts/destroy, DestroyImpl, loaded [concrete = constants.%DestroyImpl.type]
// CHECK:STDOUT:   %Main.import_ref.546: %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type = import_ref Main//types, loc7_24, loaded [concrete = constants.%HasNonTrivialDestruction.as.DestroyImpl.impl.Op]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.107 = impl_witness_table (%Main.import_ref.546), @HasNonTrivialDestruction.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Core.Destroy: type = import_ref Core//prelude/parts/destroy, Destroy, loaded [concrete = constants.%Destroy.type]
// CHECK:STDOUT:   %Core.import_ref.5a3: @Array.as.DestroyImpl.impl.2ba.%Array.as.DestroyImpl.impl.Op.type (%Array.as.DestroyImpl.impl.Op.type.730) = import_ref Core//prelude/parts/array, loc{{\d+_\d+}}, loaded [symbolic = @Array.as.DestroyImpl.impl.2ba.%Array.as.DestroyImpl.impl.Op (constants.%Array.as.DestroyImpl.impl.Op.6ed)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.2ca = impl_witness_table (%Core.import_ref.5a3), @Array.as.DestroyImpl.impl.2ba [concrete]
// CHECK:STDOUT:   %Core.TrivialDestroyImpl: type = import_ref Core//prelude/parts/destroy, TrivialDestroyImpl, loaded [concrete = constants.%TrivialDestroyImpl.type]
// CHECK:STDOUT:   %Core.StaticDestroy: %StaticDestroy.type = import_ref Core//prelude/parts/destroy, StaticDestroy, loaded [concrete = constants.%StaticDestroy]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @Test() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Array.ref.loc10: type = name_ref Array, file.%Array.loc5_7 [concrete = constants.%Array.129]
// CHECK:STDOUT:   %Core.ref.loc10: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:   %SubobjectDestroy.ref: type = name_ref SubobjectDestroy, imports.%Core.SubobjectDestroy [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %SubobjectDestroy.facet: %SubobjectDestroy.type = facet_value %Array.ref.loc10, (constants.%custom_witness.b80ef6.4) [concrete = constants.%SubobjectDestroy.facet.8b8]
// CHECK:STDOUT:   %.loc10: %SubobjectDestroy.type = converted %Array.ref.loc10, %SubobjectDestroy.facet [concrete = constants.%SubobjectDestroy.facet.8b8]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %MakeArray.ref: %MakeArray.type = name_ref MakeArray, file.%MakeArray.decl [concrete = constants.%MakeArray]
// CHECK:STDOUT:   %.loc16_13.1: ref %Array.129 = temporary_storage
// CHECK:STDOUT:   %MakeArray.call: init %Array.129 to %.loc16_13.1 = call %MakeArray.ref()
// CHECK:STDOUT:   %.loc16_13.2: ref %Array.129 = temporary %.loc16_13.1, %MakeArray.call
// CHECK:STDOUT:   %Destroy.facet.loc16_13.1: %Destroy.type = facet_value constants.%Array.129, (constants.%custom_witness.b80ef6.4, constants.%DestroyImpl.impl_witness.d4a) [concrete = constants.%Destroy.facet.c99]
// CHECK:STDOUT:   %.loc16_13.3: %Destroy.type = converted constants.%Array.129, %Destroy.facet.loc16_13.1 [concrete = constants.%Destroy.facet.c99]
// CHECK:STDOUT:   %Destroy.facet.loc16_13.2: %Destroy.type = facet_value constants.%Array.129, (constants.%custom_witness.b80ef6.4, constants.%DestroyImpl.impl_witness.d4a) [concrete = constants.%Destroy.facet.c99]
// CHECK:STDOUT:   %.loc16_13.4: %Destroy.type = converted constants.%Array.129, %Destroy.facet.loc16_13.2 [concrete = constants.%Destroy.facet.c99]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%.loc16_13.2)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc10_9.1(%self.param: ref %empty_struct_type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc10_9.2(%self.param: ref %HasNonTrivialDestruction) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc10_9.3(%self.param: ref %Array.1a9) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc10_9.4(%self.param: ref %Array.129) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- nontrivial_array_of_array_one_element_outer.carbon = $nontrivial_array_of_array_one_element_outer
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction: type = class_type @HasNonTrivialDestruction [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %int_4.0c1: Core.IntLiteral = int_value 4 [concrete]
// CHECK:STDOUT:   %Array.type: type = parameterized_class_name_type @Array [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %Array.generic: %Array.type = struct_value () [concrete]
// CHECK:STDOUT:   %N.d23: Core.IntLiteral = symbolic_binding N, 1 [symbolic]
// CHECK:STDOUT:   %Array.11f: type = class_type @Array, @Array(%HasNonTrivialDestruction, %int_4.0c1) [concrete]
// CHECK:STDOUT:   %int_1.5b8: Core.IntLiteral = int_value 1 [concrete]
// CHECK:STDOUT:   %Array.a89: type = class_type @Array, @Array(%Array.11f, %int_1.5b8) [concrete]
// CHECK:STDOUT:   %MakeArray.type: type = fn_type @MakeArray [concrete]
// CHECK:STDOUT:   %MakeArray: %MakeArray.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %DestroyImpl.type: type = facet_type <@DestroyImpl> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %TrivialDestroyImpl.type: type = facet_type <@TrivialDestroyImpl> [concrete]
// CHECK:STDOUT:   %T.d3e: %Destroy.type = symbolic_binding T, 0 [symbolic]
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
// CHECK:STDOUT:   %custom_witness.b80ef6.4: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.4), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.d58: %SubobjectDestroy.type = facet_value %Array.a89, (%custom_witness.b80ef6.4) [concrete]
// CHECK:STDOUT:   %Array.as.DestroyImpl.impl.Op.type.730: type = fn_type @Array.as.DestroyImpl.impl.Op.3, @Array.as.DestroyImpl.impl.2ba(%T.d3e, %N.d23) [symbolic]
// CHECK:STDOUT:   %Array.as.DestroyImpl.impl.Op.6ed: %Array.as.DestroyImpl.impl.Op.type.730 = struct_value () [symbolic]
// CHECK:STDOUT:   %StaticDestroy.type: type = fn_type @StaticDestroy [concrete]
// CHECK:STDOUT:   %StaticDestroy: %StaticDestroy.type = struct_value () [concrete]
// CHECK:STDOUT:   %Destroy.facet.39f: %Destroy.type = facet_value %HasNonTrivialDestruction, (%custom_witness.b80ef6.2, %DestroyImpl.impl_witness.8d4) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.b6f: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.2ca, @Array.as.DestroyImpl.impl.2ba(%Destroy.facet.39f, %int_4.0c1) [concrete]
// CHECK:STDOUT:   %Destroy.facet.a79: %Destroy.type = facet_value %Array.11f, (%custom_witness.b80ef6.3, %DestroyImpl.impl_witness.b6f) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.78c: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.2ca, @Array.as.DestroyImpl.impl.2ba(%Destroy.facet.a79, %int_1.5b8) [concrete]
// CHECK:STDOUT:   %Destroy.facet.dd8: %Destroy.type = facet_value %Array.a89, (%custom_witness.b80ef6.4, %DestroyImpl.impl_witness.78c) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .Array = %Core.Array
// CHECK:STDOUT:     .SubobjectDestroy = %Core.SubobjectDestroy
// CHECK:STDOUT:     .DestroyImpl = %Core.DestroyImpl
// CHECK:STDOUT:     .Destroy = %Core.Destroy
// CHECK:STDOUT:     .TrivialDestroyImpl = %Core.TrivialDestroyImpl
// CHECK:STDOUT:     .StaticDestroy = %Core.StaticDestroy
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.Array: %Array.type = import_ref Core//prelude/parts/array, Array, loaded [concrete = constants.%Array.generic]
// CHECK:STDOUT:   %Core.SubobjectDestroy: type = import_ref Core//prelude/parts/destroy, SubobjectDestroy, loaded [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %Core.DestroyImpl: type = import_ref Core//prelude/parts/destroy, DestroyImpl, loaded [concrete = constants.%DestroyImpl.type]
// CHECK:STDOUT:   %Main.import_ref.546: %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type = import_ref Main//types, loc7_24, loaded [concrete = constants.%HasNonTrivialDestruction.as.DestroyImpl.impl.Op]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.107 = impl_witness_table (%Main.import_ref.546), @HasNonTrivialDestruction.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Core.Destroy: type = import_ref Core//prelude/parts/destroy, Destroy, loaded [concrete = constants.%Destroy.type]
// CHECK:STDOUT:   %Core.import_ref.5a3: @Array.as.DestroyImpl.impl.2ba.%Array.as.DestroyImpl.impl.Op.type (%Array.as.DestroyImpl.impl.Op.type.730) = import_ref Core//prelude/parts/array, loc{{\d+_\d+}}, loaded [symbolic = @Array.as.DestroyImpl.impl.2ba.%Array.as.DestroyImpl.impl.Op (constants.%Array.as.DestroyImpl.impl.Op.6ed)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.2ca = impl_witness_table (%Core.import_ref.5a3), @Array.as.DestroyImpl.impl.2ba [concrete]
// CHECK:STDOUT:   %Core.TrivialDestroyImpl: type = import_ref Core//prelude/parts/destroy, TrivialDestroyImpl, loaded [concrete = constants.%TrivialDestroyImpl.type]
// CHECK:STDOUT:   %Core.StaticDestroy: %StaticDestroy.type = import_ref Core//prelude/parts/destroy, StaticDestroy, loaded [concrete = constants.%StaticDestroy]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @Test() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Array.ref.loc10: type = name_ref Array, file.%Array.loc5_7 [concrete = constants.%Array.a89]
// CHECK:STDOUT:   %Core.ref.loc10: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:   %SubobjectDestroy.ref: type = name_ref SubobjectDestroy, imports.%Core.SubobjectDestroy [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %SubobjectDestroy.facet: %SubobjectDestroy.type = facet_value %Array.ref.loc10, (constants.%custom_witness.b80ef6.4) [concrete = constants.%SubobjectDestroy.facet.d58]
// CHECK:STDOUT:   %.loc10: %SubobjectDestroy.type = converted %Array.ref.loc10, %SubobjectDestroy.facet [concrete = constants.%SubobjectDestroy.facet.d58]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %MakeArray.ref: %MakeArray.type = name_ref MakeArray, file.%MakeArray.decl [concrete = constants.%MakeArray]
// CHECK:STDOUT:   %.loc16_13.1: ref %Array.a89 = temporary_storage
// CHECK:STDOUT:   %MakeArray.call: init %Array.a89 to %.loc16_13.1 = call %MakeArray.ref()
// CHECK:STDOUT:   %.loc16_13.2: ref %Array.a89 = temporary %.loc16_13.1, %MakeArray.call
// CHECK:STDOUT:   %Destroy.facet.loc16_13.1: %Destroy.type = facet_value constants.%Array.a89, (constants.%custom_witness.b80ef6.4, constants.%DestroyImpl.impl_witness.78c) [concrete = constants.%Destroy.facet.dd8]
// CHECK:STDOUT:   %.loc16_13.3: %Destroy.type = converted constants.%Array.a89, %Destroy.facet.loc16_13.1 [concrete = constants.%Destroy.facet.dd8]
// CHECK:STDOUT:   %Destroy.facet.loc16_13.2: %Destroy.type = facet_value constants.%Array.a89, (constants.%custom_witness.b80ef6.4, constants.%DestroyImpl.impl_witness.78c) [concrete = constants.%Destroy.facet.dd8]
// CHECK:STDOUT:   %.loc16_13.4: %Destroy.type = converted constants.%Array.a89, %Destroy.facet.loc16_13.2 [concrete = constants.%Destroy.facet.dd8]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%.loc16_13.2)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc10_9.1(%self.param: ref %empty_struct_type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc10_9.2(%self.param: ref %HasNonTrivialDestruction) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc10_9.3(%self.param: ref %Array.11f) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc10_9.4(%self.param: ref %Array.a89) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- nontrivial_array_of_array_multiple_elements_both.carbon = $nontrivial_array_of_array_multiple_elements_both
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction: type = class_type @HasNonTrivialDestruction [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %int_4.0c1: Core.IntLiteral = int_value 4 [concrete]
// CHECK:STDOUT:   %Array.type: type = parameterized_class_name_type @Array [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %Array.generic: %Array.type = struct_value () [concrete]
// CHECK:STDOUT:   %N.d23: Core.IntLiteral = symbolic_binding N, 1 [symbolic]
// CHECK:STDOUT:   %Array.11f: type = class_type @Array, @Array(%HasNonTrivialDestruction, %int_4.0c1) [concrete]
// CHECK:STDOUT:   %int_43.1d4: Core.IntLiteral = int_value 43 [concrete]
// CHECK:STDOUT:   %Array.330: type = class_type @Array, @Array(%Array.11f, %int_43.1d4) [concrete]
// CHECK:STDOUT:   %MakeArray.type: type = fn_type @MakeArray [concrete]
// CHECK:STDOUT:   %MakeArray: %MakeArray.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %DestroyImpl.type: type = facet_type <@DestroyImpl> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %TrivialDestroyImpl.type: type = facet_type <@TrivialDestroyImpl> [concrete]
// CHECK:STDOUT:   %T.d3e: %Destroy.type = symbolic_binding T, 0 [symbolic]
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
// CHECK:STDOUT:   %custom_witness.b80ef6.4: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.4), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.66f: %SubobjectDestroy.type = facet_value %Array.330, (%custom_witness.b80ef6.4) [concrete]
// CHECK:STDOUT:   %Array.as.DestroyImpl.impl.Op.type.730: type = fn_type @Array.as.DestroyImpl.impl.Op.3, @Array.as.DestroyImpl.impl.2ba(%T.d3e, %N.d23) [symbolic]
// CHECK:STDOUT:   %Array.as.DestroyImpl.impl.Op.6ed: %Array.as.DestroyImpl.impl.Op.type.730 = struct_value () [symbolic]
// CHECK:STDOUT:   %StaticDestroy.type: type = fn_type @StaticDestroy [concrete]
// CHECK:STDOUT:   %StaticDestroy: %StaticDestroy.type = struct_value () [concrete]
// CHECK:STDOUT:   %Destroy.facet.39f: %Destroy.type = facet_value %HasNonTrivialDestruction, (%custom_witness.b80ef6.2, %DestroyImpl.impl_witness.8d4) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.b6f: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.2ca, @Array.as.DestroyImpl.impl.2ba(%Destroy.facet.39f, %int_4.0c1) [concrete]
// CHECK:STDOUT:   %Destroy.facet.a79: %Destroy.type = facet_value %Array.11f, (%custom_witness.b80ef6.3, %DestroyImpl.impl_witness.b6f) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.a70: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.2ca, @Array.as.DestroyImpl.impl.2ba(%Destroy.facet.a79, %int_43.1d4) [concrete]
// CHECK:STDOUT:   %Destroy.facet.0ff: %Destroy.type = facet_value %Array.330, (%custom_witness.b80ef6.4, %DestroyImpl.impl_witness.a70) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .Array = %Core.Array
// CHECK:STDOUT:     .SubobjectDestroy = %Core.SubobjectDestroy
// CHECK:STDOUT:     .DestroyImpl = %Core.DestroyImpl
// CHECK:STDOUT:     .Destroy = %Core.Destroy
// CHECK:STDOUT:     .TrivialDestroyImpl = %Core.TrivialDestroyImpl
// CHECK:STDOUT:     .StaticDestroy = %Core.StaticDestroy
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.Array: %Array.type = import_ref Core//prelude/parts/array, Array, loaded [concrete = constants.%Array.generic]
// CHECK:STDOUT:   %Core.SubobjectDestroy: type = import_ref Core//prelude/parts/destroy, SubobjectDestroy, loaded [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %Core.DestroyImpl: type = import_ref Core//prelude/parts/destroy, DestroyImpl, loaded [concrete = constants.%DestroyImpl.type]
// CHECK:STDOUT:   %Main.import_ref.546: %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type = import_ref Main//types, loc7_24, loaded [concrete = constants.%HasNonTrivialDestruction.as.DestroyImpl.impl.Op]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.107 = impl_witness_table (%Main.import_ref.546), @HasNonTrivialDestruction.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Core.Destroy: type = import_ref Core//prelude/parts/destroy, Destroy, loaded [concrete = constants.%Destroy.type]
// CHECK:STDOUT:   %Core.import_ref.5a3: @Array.as.DestroyImpl.impl.2ba.%Array.as.DestroyImpl.impl.Op.type (%Array.as.DestroyImpl.impl.Op.type.730) = import_ref Core//prelude/parts/array, loc{{\d+_\d+}}, loaded [symbolic = @Array.as.DestroyImpl.impl.2ba.%Array.as.DestroyImpl.impl.Op (constants.%Array.as.DestroyImpl.impl.Op.6ed)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.2ca = impl_witness_table (%Core.import_ref.5a3), @Array.as.DestroyImpl.impl.2ba [concrete]
// CHECK:STDOUT:   %Core.TrivialDestroyImpl: type = import_ref Core//prelude/parts/destroy, TrivialDestroyImpl, loaded [concrete = constants.%TrivialDestroyImpl.type]
// CHECK:STDOUT:   %Core.StaticDestroy: %StaticDestroy.type = import_ref Core//prelude/parts/destroy, StaticDestroy, loaded [concrete = constants.%StaticDestroy]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @Test() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Array.ref.loc10: type = name_ref Array, file.%Array.loc5_7 [concrete = constants.%Array.330]
// CHECK:STDOUT:   %Core.ref.loc10: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:   %SubobjectDestroy.ref: type = name_ref SubobjectDestroy, imports.%Core.SubobjectDestroy [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %SubobjectDestroy.facet: %SubobjectDestroy.type = facet_value %Array.ref.loc10, (constants.%custom_witness.b80ef6.4) [concrete = constants.%SubobjectDestroy.facet.66f]
// CHECK:STDOUT:   %.loc10: %SubobjectDestroy.type = converted %Array.ref.loc10, %SubobjectDestroy.facet [concrete = constants.%SubobjectDestroy.facet.66f]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %MakeArray.ref: %MakeArray.type = name_ref MakeArray, file.%MakeArray.decl [concrete = constants.%MakeArray]
// CHECK:STDOUT:   %.loc16_13.1: ref %Array.330 = temporary_storage
// CHECK:STDOUT:   %MakeArray.call: init %Array.330 to %.loc16_13.1 = call %MakeArray.ref()
// CHECK:STDOUT:   %.loc16_13.2: ref %Array.330 = temporary %.loc16_13.1, %MakeArray.call
// CHECK:STDOUT:   %Destroy.facet.loc16_13.1: %Destroy.type = facet_value constants.%Array.330, (constants.%custom_witness.b80ef6.4, constants.%DestroyImpl.impl_witness.a70) [concrete = constants.%Destroy.facet.0ff]
// CHECK:STDOUT:   %.loc16_13.3: %Destroy.type = converted constants.%Array.330, %Destroy.facet.loc16_13.1 [concrete = constants.%Destroy.facet.0ff]
// CHECK:STDOUT:   %Destroy.facet.loc16_13.2: %Destroy.type = facet_value constants.%Array.330, (constants.%custom_witness.b80ef6.4, constants.%DestroyImpl.impl_witness.a70) [concrete = constants.%Destroy.facet.0ff]
// CHECK:STDOUT:   %.loc16_13.4: %Destroy.type = converted constants.%Array.330, %Destroy.facet.loc16_13.2 [concrete = constants.%Destroy.facet.0ff]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%.loc16_13.2)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc10_9.1(%self.param: ref %empty_struct_type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc10_9.2(%self.param: ref %HasNonTrivialDestruction) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc10_9.3(%self.param: ref %Array.11f) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc10_9.4(%self.param: ref %Array.330) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- nontrivial_array_adapter_one_element.carbon = $nontrivial_array_adapter_one_element
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %Adapter: type = class_type @Adapter [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction: type = class_type @HasNonTrivialDestruction [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %int_1: Core.IntLiteral = int_value 1 [concrete]
// CHECK:STDOUT:   %Array.type: type = parameterized_class_name_type @Array [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %Array.generic: %Array.type = struct_value () [concrete]
// CHECK:STDOUT:   %Array.1a9: type = class_type @Array, @Array(%HasNonTrivialDestruction, %int_1) [concrete]
// CHECK:STDOUT:   %MakeAdapter.type: type = fn_type @MakeAdapter [concrete]
// CHECK:STDOUT:   %MakeAdapter: %MakeAdapter.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %DestroyImpl.type: type = facet_type <@DestroyImpl> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %TrivialDestroyImpl.type: type = facet_type <@TrivialDestroyImpl> [concrete]
// CHECK:STDOUT:   %T.c7a: %SubobjectDestroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.type.37b: type = fn_type @T.as_type.as.DestroyImpl.impl.Op, @T.as_type.as.DestroyImpl.impl(%T.c7a) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.ccd: %T.as_type.as.DestroyImpl.impl.Op.type.37b = struct_value () [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.4: type = fn_type @SubobjectDestroy.WithSelf.Op.loc15_11.4 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.4: %SubobjectDestroy.WithSelf.Op.type.6870fd.4 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.4: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.4), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.576: %SubobjectDestroy.type = facet_value %Adapter, (%custom_witness.b80ef6.4) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.7a3: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.576) [concrete]
// CHECK:STDOUT:   %Destroy.facet: %Destroy.type = facet_value %Adapter, (%custom_witness.b80ef6.4, %DestroyImpl.impl_witness.7a3) [concrete]
// CHECK:STDOUT:   %StaticDestroy.type: type = fn_type @StaticDestroy [concrete]
// CHECK:STDOUT:   %StaticDestroy: %StaticDestroy.type = struct_value () [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .Array = %Core.Array
// CHECK:STDOUT:     .SubobjectDestroy = %Core.SubobjectDestroy
// CHECK:STDOUT:     .DestroyImpl = %Core.DestroyImpl
// CHECK:STDOUT:     .Destroy = %Core.Destroy
// CHECK:STDOUT:     .TrivialDestroyImpl = %Core.TrivialDestroyImpl
// CHECK:STDOUT:     .StaticDestroy = %Core.StaticDestroy
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.Array: %Array.type = import_ref Core//prelude/parts/array, Array, loaded [concrete = constants.%Array.generic]
// CHECK:STDOUT:   %Core.SubobjectDestroy: type = import_ref Core//prelude/parts/destroy, SubobjectDestroy, loaded [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %Core.DestroyImpl: type = import_ref Core//prelude/parts/destroy, DestroyImpl, loaded [concrete = constants.%DestroyImpl.type]
// CHECK:STDOUT:   %Core.import_ref.d14: @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op.type (%T.as_type.as.DestroyImpl.impl.Op.type.37b) = import_ref Core//prelude/parts/destroy, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op (constants.%T.as_type.as.DestroyImpl.impl.Op.ccd)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.a29 = impl_witness_table (%Core.import_ref.d14), @T.as_type.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Core.Destroy: type = import_ref Core//prelude/parts/destroy, Destroy, loaded [concrete = constants.%Destroy.type]
// CHECK:STDOUT:   %Core.TrivialDestroyImpl: type = import_ref Core//prelude/parts/destroy, TrivialDestroyImpl, loaded [concrete = constants.%TrivialDestroyImpl.type]
// CHECK:STDOUT:   %Core.StaticDestroy: %StaticDestroy.type = import_ref Core//prelude/parts/destroy, StaticDestroy, loaded [concrete = constants.%StaticDestroy]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @Test() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Adapter.ref.loc15: type = name_ref Adapter, file.%Adapter.decl [concrete = constants.%Adapter]
// CHECK:STDOUT:   %Core.ref.loc15: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:   %SubobjectDestroy.ref: type = name_ref SubobjectDestroy, imports.%Core.SubobjectDestroy [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %SubobjectDestroy.facet: %SubobjectDestroy.type = facet_value %Adapter.ref.loc15, (constants.%custom_witness.b80ef6.4) [concrete = constants.%SubobjectDestroy.facet.576]
// CHECK:STDOUT:   %.loc15: %SubobjectDestroy.type = converted %Adapter.ref.loc15, %SubobjectDestroy.facet [concrete = constants.%SubobjectDestroy.facet.576]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %MakeAdapter.ref: %MakeAdapter.type = name_ref MakeAdapter, file.%MakeAdapter.decl [concrete = constants.%MakeAdapter]
// CHECK:STDOUT:   %.loc21_15.1: ref %Adapter = temporary_storage
// CHECK:STDOUT:   %MakeAdapter.call: init %Adapter to %.loc21_15.1 = call %MakeAdapter.ref()
// CHECK:STDOUT:   %.loc21_15.2: ref %Adapter = temporary %.loc21_15.1, %MakeAdapter.call
// CHECK:STDOUT:   %Destroy.facet.loc21_15.1: %Destroy.type = facet_value constants.%Adapter, (constants.%custom_witness.b80ef6.4, constants.%DestroyImpl.impl_witness.7a3) [concrete = constants.%Destroy.facet]
// CHECK:STDOUT:   %.loc21_15.3: %Destroy.type = converted constants.%Adapter, %Destroy.facet.loc21_15.1 [concrete = constants.%Destroy.facet]
// CHECK:STDOUT:   %Destroy.facet.loc21_15.2: %Destroy.type = facet_value constants.%Adapter, (constants.%custom_witness.b80ef6.4, constants.%DestroyImpl.impl_witness.7a3) [concrete = constants.%Destroy.facet]
// CHECK:STDOUT:   %.loc21_15.4: %Destroy.type = converted constants.%Adapter, %Destroy.facet.loc21_15.2 [concrete = constants.%Destroy.facet]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%.loc21_15.2)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc15_11.1(%self.param: ref %empty_struct_type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc15_11.2(%self.param: ref %HasNonTrivialDestruction) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc15_11.3(%self.param: ref %Array.1a9) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc15_11.4(%self.param: ref %Adapter) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- nontrivial_array_adapter_multiple_elements.carbon = $nontrivial_array_adapter_multiple_elements
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %Adapter: type = class_type @Adapter [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction: type = class_type @HasNonTrivialDestruction [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %int_3: Core.IntLiteral = int_value 3 [concrete]
// CHECK:STDOUT:   %Array.type: type = parameterized_class_name_type @Array [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %Array.generic: %Array.type = struct_value () [concrete]
// CHECK:STDOUT:   %Array.c18: type = class_type @Array, @Array(%HasNonTrivialDestruction, %int_3) [concrete]
// CHECK:STDOUT:   %MakeAdapter.type: type = fn_type @MakeAdapter [concrete]
// CHECK:STDOUT:   %MakeAdapter: %MakeAdapter.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %DestroyImpl.type: type = facet_type <@DestroyImpl> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %TrivialDestroyImpl.type: type = facet_type <@TrivialDestroyImpl> [concrete]
// CHECK:STDOUT:   %T.c7a: %SubobjectDestroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.type.37b: type = fn_type @T.as_type.as.DestroyImpl.impl.Op, @T.as_type.as.DestroyImpl.impl(%T.c7a) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.ccd: %T.as_type.as.DestroyImpl.impl.Op.type.37b = struct_value () [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.4: type = fn_type @SubobjectDestroy.WithSelf.Op.loc15_11.4 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.4: %SubobjectDestroy.WithSelf.Op.type.6870fd.4 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.4: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.4), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.576: %SubobjectDestroy.type = facet_value %Adapter, (%custom_witness.b80ef6.4) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.7a3: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.576) [concrete]
// CHECK:STDOUT:   %Destroy.facet: %Destroy.type = facet_value %Adapter, (%custom_witness.b80ef6.4, %DestroyImpl.impl_witness.7a3) [concrete]
// CHECK:STDOUT:   %StaticDestroy.type: type = fn_type @StaticDestroy [concrete]
// CHECK:STDOUT:   %StaticDestroy: %StaticDestroy.type = struct_value () [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .Array = %Core.Array
// CHECK:STDOUT:     .SubobjectDestroy = %Core.SubobjectDestroy
// CHECK:STDOUT:     .DestroyImpl = %Core.DestroyImpl
// CHECK:STDOUT:     .Destroy = %Core.Destroy
// CHECK:STDOUT:     .TrivialDestroyImpl = %Core.TrivialDestroyImpl
// CHECK:STDOUT:     .StaticDestroy = %Core.StaticDestroy
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.Array: %Array.type = import_ref Core//prelude/parts/array, Array, loaded [concrete = constants.%Array.generic]
// CHECK:STDOUT:   %Core.SubobjectDestroy: type = import_ref Core//prelude/parts/destroy, SubobjectDestroy, loaded [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %Core.DestroyImpl: type = import_ref Core//prelude/parts/destroy, DestroyImpl, loaded [concrete = constants.%DestroyImpl.type]
// CHECK:STDOUT:   %Core.import_ref.d14: @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op.type (%T.as_type.as.DestroyImpl.impl.Op.type.37b) = import_ref Core//prelude/parts/destroy, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op (constants.%T.as_type.as.DestroyImpl.impl.Op.ccd)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.a29 = impl_witness_table (%Core.import_ref.d14), @T.as_type.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Core.Destroy: type = import_ref Core//prelude/parts/destroy, Destroy, loaded [concrete = constants.%Destroy.type]
// CHECK:STDOUT:   %Core.TrivialDestroyImpl: type = import_ref Core//prelude/parts/destroy, TrivialDestroyImpl, loaded [concrete = constants.%TrivialDestroyImpl.type]
// CHECK:STDOUT:   %Core.StaticDestroy: %StaticDestroy.type = import_ref Core//prelude/parts/destroy, StaticDestroy, loaded [concrete = constants.%StaticDestroy]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @Test() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Adapter.ref.loc15: type = name_ref Adapter, file.%Adapter.decl [concrete = constants.%Adapter]
// CHECK:STDOUT:   %Core.ref.loc15: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:   %SubobjectDestroy.ref: type = name_ref SubobjectDestroy, imports.%Core.SubobjectDestroy [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %SubobjectDestroy.facet: %SubobjectDestroy.type = facet_value %Adapter.ref.loc15, (constants.%custom_witness.b80ef6.4) [concrete = constants.%SubobjectDestroy.facet.576]
// CHECK:STDOUT:   %.loc15: %SubobjectDestroy.type = converted %Adapter.ref.loc15, %SubobjectDestroy.facet [concrete = constants.%SubobjectDestroy.facet.576]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %MakeAdapter.ref: %MakeAdapter.type = name_ref MakeAdapter, file.%MakeAdapter.decl [concrete = constants.%MakeAdapter]
// CHECK:STDOUT:   %.loc21_15.1: ref %Adapter = temporary_storage
// CHECK:STDOUT:   %MakeAdapter.call: init %Adapter to %.loc21_15.1 = call %MakeAdapter.ref()
// CHECK:STDOUT:   %.loc21_15.2: ref %Adapter = temporary %.loc21_15.1, %MakeAdapter.call
// CHECK:STDOUT:   %Destroy.facet.loc21_15.1: %Destroy.type = facet_value constants.%Adapter, (constants.%custom_witness.b80ef6.4, constants.%DestroyImpl.impl_witness.7a3) [concrete = constants.%Destroy.facet]
// CHECK:STDOUT:   %.loc21_15.3: %Destroy.type = converted constants.%Adapter, %Destroy.facet.loc21_15.1 [concrete = constants.%Destroy.facet]
// CHECK:STDOUT:   %Destroy.facet.loc21_15.2: %Destroy.type = facet_value constants.%Adapter, (constants.%custom_witness.b80ef6.4, constants.%DestroyImpl.impl_witness.7a3) [concrete = constants.%Destroy.facet]
// CHECK:STDOUT:   %.loc21_15.4: %Destroy.type = converted constants.%Adapter, %Destroy.facet.loc21_15.2 [concrete = constants.%Destroy.facet]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%.loc21_15.2)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc15_11.1(%self.param: ref %empty_struct_type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc15_11.2(%self.param: ref %HasNonTrivialDestruction) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc15_11.3(%self.param: ref %Array.c18) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc15_11.4(%self.param: ref %Adapter) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- nontrivial_const_array_one_element.carbon = $nontrivial_const_array_one_element
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction: type = class_type @HasNonTrivialDestruction [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %int_1.5b8: Core.IntLiteral = int_value 1 [concrete]
// CHECK:STDOUT:   %Array.type: type = parameterized_class_name_type @Array [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %Array.generic: %Array.type = struct_value () [concrete]
// CHECK:STDOUT:   %N.d23: Core.IntLiteral = symbolic_binding N, 1 [symbolic]
// CHECK:STDOUT:   %Array.1a9: type = class_type @Array, @Array(%HasNonTrivialDestruction, %int_1.5b8) [concrete]
// CHECK:STDOUT:   %const.8aa: type = const_type %Array.1a9 [concrete]
// CHECK:STDOUT:   %MakeArray.type: type = fn_type @MakeArray [concrete]
// CHECK:STDOUT:   %MakeArray: %MakeArray.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %DestroyImpl.type: type = facet_type <@DestroyImpl> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %TrivialDestroyImpl.type: type = facet_type <@TrivialDestroyImpl> [concrete]
// CHECK:STDOUT:   %T.d3e: %Destroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %const.as.DestroyImpl.impl.Op.type.e42: type = fn_type @const.as.DestroyImpl.impl.Op.2, @const.as.DestroyImpl.impl.285(%T.d3e) [symbolic]
// CHECK:STDOUT:   %const.as.DestroyImpl.impl.Op.878: %const.as.DestroyImpl.impl.Op.type.e42 = struct_value () [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.2: type = fn_type @SubobjectDestroy.WithSelf.Op.loc12_9.2 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.2: %SubobjectDestroy.WithSelf.Op.type.6870fd.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.2: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.2), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.8d4: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.107 [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type: type = fn_type @HasNonTrivialDestruction.as.DestroyImpl.impl.Op [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction.as.DestroyImpl.impl.Op: %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.3: type = fn_type @SubobjectDestroy.WithSelf.Op.loc12_9.3 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.3: %SubobjectDestroy.WithSelf.Op.type.6870fd.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.3: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.3), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.4: type = fn_type @SubobjectDestroy.WithSelf.Op.loc12_9.4 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.4: %SubobjectDestroy.WithSelf.Op.type.6870fd.4 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.4: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.4), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.d73: %SubobjectDestroy.type = facet_value %const.8aa, (%custom_witness.b80ef6.4) [concrete]
// CHECK:STDOUT:   %Array.as.DestroyImpl.impl.Op.type.730: type = fn_type @Array.as.DestroyImpl.impl.Op.3, @Array.as.DestroyImpl.impl.2ba(%T.d3e, %N.d23) [symbolic]
// CHECK:STDOUT:   %Array.as.DestroyImpl.impl.Op.6ed: %Array.as.DestroyImpl.impl.Op.type.730 = struct_value () [symbolic]
// CHECK:STDOUT:   %StaticDestroy.type: type = fn_type @StaticDestroy [concrete]
// CHECK:STDOUT:   %StaticDestroy: %StaticDestroy.type = struct_value () [concrete]
// CHECK:STDOUT:   %Destroy.facet.39f: %Destroy.type = facet_value %HasNonTrivialDestruction, (%custom_witness.b80ef6.2, %DestroyImpl.impl_witness.8d4) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.57c: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.2ca, @Array.as.DestroyImpl.impl.2ba(%Destroy.facet.39f, %int_1.5b8) [concrete]
// CHECK:STDOUT:   %Destroy.facet.df0: %Destroy.type = facet_value %Array.1a9, (%custom_witness.b80ef6.3, %DestroyImpl.impl_witness.57c) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.4d8: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.524, @const.as.DestroyImpl.impl.285(%Destroy.facet.df0) [concrete]
// CHECK:STDOUT:   %Destroy.facet.56b: %Destroy.type = facet_value %const.8aa, (%custom_witness.b80ef6.4, %DestroyImpl.impl_witness.4d8) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .Array = %Core.Array
// CHECK:STDOUT:     .SubobjectDestroy = %Core.SubobjectDestroy
// CHECK:STDOUT:     .DestroyImpl = %Core.DestroyImpl
// CHECK:STDOUT:     .Destroy = %Core.Destroy
// CHECK:STDOUT:     .TrivialDestroyImpl = %Core.TrivialDestroyImpl
// CHECK:STDOUT:     .StaticDestroy = %Core.StaticDestroy
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.Array: %Array.type = import_ref Core//prelude/parts/array, Array, loaded [concrete = constants.%Array.generic]
// CHECK:STDOUT:   %Core.SubobjectDestroy: type = import_ref Core//prelude/parts/destroy, SubobjectDestroy, loaded [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %Core.DestroyImpl: type = import_ref Core//prelude/parts/destroy, DestroyImpl, loaded [concrete = constants.%DestroyImpl.type]
// CHECK:STDOUT:   %Core.import_ref.55b8: @const.as.DestroyImpl.impl.285.%const.as.DestroyImpl.impl.Op.type (%const.as.DestroyImpl.impl.Op.type.e42) = import_ref Core//prelude/parts/destroy, loc{{\d+_\d+}}, loaded [symbolic = @const.as.DestroyImpl.impl.285.%const.as.DestroyImpl.impl.Op (constants.%const.as.DestroyImpl.impl.Op.878)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.524 = impl_witness_table (%Core.import_ref.55b8), @const.as.DestroyImpl.impl.285 [concrete]
// CHECK:STDOUT:   %Main.import_ref.546: %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type = import_ref Main//types, loc7_24, loaded [concrete = constants.%HasNonTrivialDestruction.as.DestroyImpl.impl.Op]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.107 = impl_witness_table (%Main.import_ref.546), @HasNonTrivialDestruction.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Core.Destroy: type = import_ref Core//prelude/parts/destroy, Destroy, loaded [concrete = constants.%Destroy.type]
// CHECK:STDOUT:   %Core.import_ref.5a3: @Array.as.DestroyImpl.impl.2ba.%Array.as.DestroyImpl.impl.Op.type (%Array.as.DestroyImpl.impl.Op.type.730) = import_ref Core//prelude/parts/array, loc{{\d+_\d+}}, loaded [symbolic = @Array.as.DestroyImpl.impl.2ba.%Array.as.DestroyImpl.impl.Op (constants.%Array.as.DestroyImpl.impl.Op.6ed)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.2ca = impl_witness_table (%Core.import_ref.5a3), @Array.as.DestroyImpl.impl.2ba [concrete]
// CHECK:STDOUT:   %Core.TrivialDestroyImpl: type = import_ref Core//prelude/parts/destroy, TrivialDestroyImpl, loaded [concrete = constants.%TrivialDestroyImpl.type]
// CHECK:STDOUT:   %Core.StaticDestroy: %StaticDestroy.type = import_ref Core//prelude/parts/destroy, StaticDestroy, loaded [concrete = constants.%StaticDestroy]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @Test() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Array.ref.loc12: type = name_ref Array, file.%Array.loc7_7 [concrete = constants.%const.8aa]
// CHECK:STDOUT:   %Core.ref.loc12: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:   %SubobjectDestroy.ref: type = name_ref SubobjectDestroy, imports.%Core.SubobjectDestroy [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %SubobjectDestroy.facet: %SubobjectDestroy.type = facet_value %Array.ref.loc12, (constants.%custom_witness.b80ef6.4) [concrete = constants.%SubobjectDestroy.facet.d73]
// CHECK:STDOUT:   %.loc12: %SubobjectDestroy.type = converted %Array.ref.loc12, %SubobjectDestroy.facet [concrete = constants.%SubobjectDestroy.facet.d73]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %MakeArray.ref: %MakeArray.type = name_ref MakeArray, file.%MakeArray.decl [concrete = constants.%MakeArray]
// CHECK:STDOUT:   %.loc18_13.1: ref %const.8aa = temporary_storage
// CHECK:STDOUT:   %MakeArray.call: init %const.8aa to %.loc18_13.1 = call %MakeArray.ref()
// CHECK:STDOUT:   %.loc18_13.2: ref %const.8aa = temporary %.loc18_13.1, %MakeArray.call
// CHECK:STDOUT:   %Destroy.facet.loc18_13.1: %Destroy.type = facet_value constants.%const.8aa, (constants.%custom_witness.b80ef6.4, constants.%DestroyImpl.impl_witness.4d8) [concrete = constants.%Destroy.facet.56b]
// CHECK:STDOUT:   %.loc18_13.3: %Destroy.type = converted constants.%const.8aa, %Destroy.facet.loc18_13.1 [concrete = constants.%Destroy.facet.56b]
// CHECK:STDOUT:   %Destroy.facet.loc18_13.2: %Destroy.type = facet_value constants.%const.8aa, (constants.%custom_witness.b80ef6.4, constants.%DestroyImpl.impl_witness.4d8) [concrete = constants.%Destroy.facet.56b]
// CHECK:STDOUT:   %.loc18_13.4: %Destroy.type = converted constants.%const.8aa, %Destroy.facet.loc18_13.2 [concrete = constants.%Destroy.facet.56b]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%.loc18_13.2)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc12_9.1(%self.param: ref %empty_struct_type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc12_9.2(%self.param: ref %HasNonTrivialDestruction) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc12_9.3(%self.param: ref %Array.1a9) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc12_9.4(%self.param: ref %const.8aa) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- nontrivial_const_array_multiple_elements.carbon = $nontrivial_const_array_multiple_elements
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction: type = class_type @HasNonTrivialDestruction [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %int_4.0c1: Core.IntLiteral = int_value 4 [concrete]
// CHECK:STDOUT:   %Array.type: type = parameterized_class_name_type @Array [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %Array.generic: %Array.type = struct_value () [concrete]
// CHECK:STDOUT:   %N.d23: Core.IntLiteral = symbolic_binding N, 1 [symbolic]
// CHECK:STDOUT:   %Array.11f: type = class_type @Array, @Array(%HasNonTrivialDestruction, %int_4.0c1) [concrete]
// CHECK:STDOUT:   %const.c0c: type = const_type %Array.11f [concrete]
// CHECK:STDOUT:   %MakeArray.type: type = fn_type @MakeArray [concrete]
// CHECK:STDOUT:   %MakeArray: %MakeArray.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %DestroyImpl.type: type = facet_type <@DestroyImpl> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %TrivialDestroyImpl.type: type = facet_type <@TrivialDestroyImpl> [concrete]
// CHECK:STDOUT:   %T.d3e: %Destroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %const.as.DestroyImpl.impl.Op.type.e42: type = fn_type @const.as.DestroyImpl.impl.Op.2, @const.as.DestroyImpl.impl.285(%T.d3e) [symbolic]
// CHECK:STDOUT:   %const.as.DestroyImpl.impl.Op.878: %const.as.DestroyImpl.impl.Op.type.e42 = struct_value () [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.2: type = fn_type @SubobjectDestroy.WithSelf.Op.loc12_9.2 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.2: %SubobjectDestroy.WithSelf.Op.type.6870fd.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.2: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.2), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.8d4: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.107 [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type: type = fn_type @HasNonTrivialDestruction.as.DestroyImpl.impl.Op [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction.as.DestroyImpl.impl.Op: %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.3: type = fn_type @SubobjectDestroy.WithSelf.Op.loc12_9.3 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.3: %SubobjectDestroy.WithSelf.Op.type.6870fd.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.3: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.3), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.4: type = fn_type @SubobjectDestroy.WithSelf.Op.loc12_9.4 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.4: %SubobjectDestroy.WithSelf.Op.type.6870fd.4 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.4: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.4), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.5bc: %SubobjectDestroy.type = facet_value %const.c0c, (%custom_witness.b80ef6.4) [concrete]
// CHECK:STDOUT:   %Array.as.DestroyImpl.impl.Op.type.730: type = fn_type @Array.as.DestroyImpl.impl.Op.3, @Array.as.DestroyImpl.impl.2ba(%T.d3e, %N.d23) [symbolic]
// CHECK:STDOUT:   %Array.as.DestroyImpl.impl.Op.6ed: %Array.as.DestroyImpl.impl.Op.type.730 = struct_value () [symbolic]
// CHECK:STDOUT:   %StaticDestroy.type: type = fn_type @StaticDestroy [concrete]
// CHECK:STDOUT:   %StaticDestroy: %StaticDestroy.type = struct_value () [concrete]
// CHECK:STDOUT:   %Destroy.facet.39f: %Destroy.type = facet_value %HasNonTrivialDestruction, (%custom_witness.b80ef6.2, %DestroyImpl.impl_witness.8d4) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.b6f: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.2ca, @Array.as.DestroyImpl.impl.2ba(%Destroy.facet.39f, %int_4.0c1) [concrete]
// CHECK:STDOUT:   %Destroy.facet.a79: %Destroy.type = facet_value %Array.11f, (%custom_witness.b80ef6.3, %DestroyImpl.impl_witness.b6f) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.0f6: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.524, @const.as.DestroyImpl.impl.285(%Destroy.facet.a79) [concrete]
// CHECK:STDOUT:   %Destroy.facet.29e: %Destroy.type = facet_value %const.c0c, (%custom_witness.b80ef6.4, %DestroyImpl.impl_witness.0f6) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .Array = %Core.Array
// CHECK:STDOUT:     .SubobjectDestroy = %Core.SubobjectDestroy
// CHECK:STDOUT:     .DestroyImpl = %Core.DestroyImpl
// CHECK:STDOUT:     .Destroy = %Core.Destroy
// CHECK:STDOUT:     .TrivialDestroyImpl = %Core.TrivialDestroyImpl
// CHECK:STDOUT:     .StaticDestroy = %Core.StaticDestroy
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.Array: %Array.type = import_ref Core//prelude/parts/array, Array, loaded [concrete = constants.%Array.generic]
// CHECK:STDOUT:   %Core.SubobjectDestroy: type = import_ref Core//prelude/parts/destroy, SubobjectDestroy, loaded [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %Core.DestroyImpl: type = import_ref Core//prelude/parts/destroy, DestroyImpl, loaded [concrete = constants.%DestroyImpl.type]
// CHECK:STDOUT:   %Core.import_ref.55b8: @const.as.DestroyImpl.impl.285.%const.as.DestroyImpl.impl.Op.type (%const.as.DestroyImpl.impl.Op.type.e42) = import_ref Core//prelude/parts/destroy, loc{{\d+_\d+}}, loaded [symbolic = @const.as.DestroyImpl.impl.285.%const.as.DestroyImpl.impl.Op (constants.%const.as.DestroyImpl.impl.Op.878)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.524 = impl_witness_table (%Core.import_ref.55b8), @const.as.DestroyImpl.impl.285 [concrete]
// CHECK:STDOUT:   %Main.import_ref.546: %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type = import_ref Main//types, loc7_24, loaded [concrete = constants.%HasNonTrivialDestruction.as.DestroyImpl.impl.Op]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.107 = impl_witness_table (%Main.import_ref.546), @HasNonTrivialDestruction.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Core.Destroy: type = import_ref Core//prelude/parts/destroy, Destroy, loaded [concrete = constants.%Destroy.type]
// CHECK:STDOUT:   %Core.import_ref.5a3: @Array.as.DestroyImpl.impl.2ba.%Array.as.DestroyImpl.impl.Op.type (%Array.as.DestroyImpl.impl.Op.type.730) = import_ref Core//prelude/parts/array, loc{{\d+_\d+}}, loaded [symbolic = @Array.as.DestroyImpl.impl.2ba.%Array.as.DestroyImpl.impl.Op (constants.%Array.as.DestroyImpl.impl.Op.6ed)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.2ca = impl_witness_table (%Core.import_ref.5a3), @Array.as.DestroyImpl.impl.2ba [concrete]
// CHECK:STDOUT:   %Core.TrivialDestroyImpl: type = import_ref Core//prelude/parts/destroy, TrivialDestroyImpl, loaded [concrete = constants.%TrivialDestroyImpl.type]
// CHECK:STDOUT:   %Core.StaticDestroy: %StaticDestroy.type = import_ref Core//prelude/parts/destroy, StaticDestroy, loaded [concrete = constants.%StaticDestroy]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @Test() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Array.ref.loc12: type = name_ref Array, file.%Array.loc7_7 [concrete = constants.%const.c0c]
// CHECK:STDOUT:   %Core.ref.loc12: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:   %SubobjectDestroy.ref: type = name_ref SubobjectDestroy, imports.%Core.SubobjectDestroy [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %SubobjectDestroy.facet: %SubobjectDestroy.type = facet_value %Array.ref.loc12, (constants.%custom_witness.b80ef6.4) [concrete = constants.%SubobjectDestroy.facet.5bc]
// CHECK:STDOUT:   %.loc12: %SubobjectDestroy.type = converted %Array.ref.loc12, %SubobjectDestroy.facet [concrete = constants.%SubobjectDestroy.facet.5bc]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %MakeArray.ref: %MakeArray.type = name_ref MakeArray, file.%MakeArray.decl [concrete = constants.%MakeArray]
// CHECK:STDOUT:   %.loc18_13.1: ref %const.c0c = temporary_storage
// CHECK:STDOUT:   %MakeArray.call: init %const.c0c to %.loc18_13.1 = call %MakeArray.ref()
// CHECK:STDOUT:   %.loc18_13.2: ref %const.c0c = temporary %.loc18_13.1, %MakeArray.call
// CHECK:STDOUT:   %Destroy.facet.loc18_13.1: %Destroy.type = facet_value constants.%const.c0c, (constants.%custom_witness.b80ef6.4, constants.%DestroyImpl.impl_witness.0f6) [concrete = constants.%Destroy.facet.29e]
// CHECK:STDOUT:   %.loc18_13.3: %Destroy.type = converted constants.%const.c0c, %Destroy.facet.loc18_13.1 [concrete = constants.%Destroy.facet.29e]
// CHECK:STDOUT:   %Destroy.facet.loc18_13.2: %Destroy.type = facet_value constants.%const.c0c, (constants.%custom_witness.b80ef6.4, constants.%DestroyImpl.impl_witness.0f6) [concrete = constants.%Destroy.facet.29e]
// CHECK:STDOUT:   %.loc18_13.4: %Destroy.type = converted constants.%const.c0c, %Destroy.facet.loc18_13.2 [concrete = constants.%Destroy.facet.29e]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%.loc18_13.2)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc12_9.1(%self.param: ref %empty_struct_type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc12_9.2(%self.param: ref %HasNonTrivialDestruction) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc12_9.3(%self.param: ref %Array.11f) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc12_9.4(%self.param: ref %const.c0c) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- nontrivial_array_of_const_one_element.carbon = $nontrivial_array_of_const_one_element
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction: type = class_type @HasNonTrivialDestruction [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %const.85d: type = const_type %HasNonTrivialDestruction [concrete]
// CHECK:STDOUT:   %int_1.5b8: Core.IntLiteral = int_value 1 [concrete]
// CHECK:STDOUT:   %Array.type: type = parameterized_class_name_type @Array [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %Array.generic: %Array.type = struct_value () [concrete]
// CHECK:STDOUT:   %N.d23: Core.IntLiteral = symbolic_binding N, 1 [symbolic]
// CHECK:STDOUT:   %Array.728: type = class_type @Array, @Array(%const.85d, %int_1.5b8) [concrete]
// CHECK:STDOUT:   %MakeArray.type: type = fn_type @MakeArray [concrete]
// CHECK:STDOUT:   %MakeArray: %MakeArray.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %DestroyImpl.type: type = facet_type <@DestroyImpl> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %TrivialDestroyImpl.type: type = facet_type <@TrivialDestroyImpl> [concrete]
// CHECK:STDOUT:   %T.d3e: %Destroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %const.as.DestroyImpl.impl.Op.type.e42: type = fn_type @const.as.DestroyImpl.impl.Op.2, @const.as.DestroyImpl.impl.285(%T.d3e) [symbolic]
// CHECK:STDOUT:   %const.as.DestroyImpl.impl.Op.878: %const.as.DestroyImpl.impl.Op.type.e42 = struct_value () [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.2: type = fn_type @SubobjectDestroy.WithSelf.Op.loc12_9.2 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.2: %SubobjectDestroy.WithSelf.Op.type.6870fd.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.2: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.2), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.8d4: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.107 [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type: type = fn_type @HasNonTrivialDestruction.as.DestroyImpl.impl.Op [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction.as.DestroyImpl.impl.Op: %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.3: type = fn_type @SubobjectDestroy.WithSelf.Op.loc12_9.3 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.3: %SubobjectDestroy.WithSelf.Op.type.6870fd.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.3: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.3), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.4: type = fn_type @SubobjectDestroy.WithSelf.Op.loc12_9.4 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.4: %SubobjectDestroy.WithSelf.Op.type.6870fd.4 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.4: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.4), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.203: %SubobjectDestroy.type = facet_value %Array.728, (%custom_witness.b80ef6.4) [concrete]
// CHECK:STDOUT:   %Array.as.DestroyImpl.impl.Op.type.730: type = fn_type @Array.as.DestroyImpl.impl.Op.3, @Array.as.DestroyImpl.impl.2ba(%T.d3e, %N.d23) [symbolic]
// CHECK:STDOUT:   %Array.as.DestroyImpl.impl.Op.6ed: %Array.as.DestroyImpl.impl.Op.type.730 = struct_value () [symbolic]
// CHECK:STDOUT:   %StaticDestroy.type: type = fn_type @StaticDestroy [concrete]
// CHECK:STDOUT:   %StaticDestroy: %StaticDestroy.type = struct_value () [concrete]
// CHECK:STDOUT:   %Destroy.facet.39f: %Destroy.type = facet_value %HasNonTrivialDestruction, (%custom_witness.b80ef6.2, %DestroyImpl.impl_witness.8d4) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.584: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.524, @const.as.DestroyImpl.impl.285(%Destroy.facet.39f) [concrete]
// CHECK:STDOUT:   %Destroy.facet.2ce: %Destroy.type = facet_value %const.85d, (%custom_witness.b80ef6.3, %DestroyImpl.impl_witness.584) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.dda: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.2ca, @Array.as.DestroyImpl.impl.2ba(%Destroy.facet.2ce, %int_1.5b8) [concrete]
// CHECK:STDOUT:   %Destroy.facet.e04: %Destroy.type = facet_value %Array.728, (%custom_witness.b80ef6.4, %DestroyImpl.impl_witness.dda) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .Array = %Core.Array
// CHECK:STDOUT:     .SubobjectDestroy = %Core.SubobjectDestroy
// CHECK:STDOUT:     .DestroyImpl = %Core.DestroyImpl
// CHECK:STDOUT:     .Destroy = %Core.Destroy
// CHECK:STDOUT:     .TrivialDestroyImpl = %Core.TrivialDestroyImpl
// CHECK:STDOUT:     .StaticDestroy = %Core.StaticDestroy
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.Array: %Array.type = import_ref Core//prelude/parts/array, Array, loaded [concrete = constants.%Array.generic]
// CHECK:STDOUT:   %Core.SubobjectDestroy: type = import_ref Core//prelude/parts/destroy, SubobjectDestroy, loaded [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %Core.DestroyImpl: type = import_ref Core//prelude/parts/destroy, DestroyImpl, loaded [concrete = constants.%DestroyImpl.type]
// CHECK:STDOUT:   %Core.import_ref.55b8: @const.as.DestroyImpl.impl.285.%const.as.DestroyImpl.impl.Op.type (%const.as.DestroyImpl.impl.Op.type.e42) = import_ref Core//prelude/parts/destroy, loc{{\d+_\d+}}, loaded [symbolic = @const.as.DestroyImpl.impl.285.%const.as.DestroyImpl.impl.Op (constants.%const.as.DestroyImpl.impl.Op.878)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.524 = impl_witness_table (%Core.import_ref.55b8), @const.as.DestroyImpl.impl.285 [concrete]
// CHECK:STDOUT:   %Main.import_ref.546: %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type = import_ref Main//types, loc7_24, loaded [concrete = constants.%HasNonTrivialDestruction.as.DestroyImpl.impl.Op]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.107 = impl_witness_table (%Main.import_ref.546), @HasNonTrivialDestruction.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Core.Destroy: type = import_ref Core//prelude/parts/destroy, Destroy, loaded [concrete = constants.%Destroy.type]
// CHECK:STDOUT:   %Core.import_ref.5a3: @Array.as.DestroyImpl.impl.2ba.%Array.as.DestroyImpl.impl.Op.type (%Array.as.DestroyImpl.impl.Op.type.730) = import_ref Core//prelude/parts/array, loc{{\d+_\d+}}, loaded [symbolic = @Array.as.DestroyImpl.impl.2ba.%Array.as.DestroyImpl.impl.Op (constants.%Array.as.DestroyImpl.impl.Op.6ed)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.2ca = impl_witness_table (%Core.import_ref.5a3), @Array.as.DestroyImpl.impl.2ba [concrete]
// CHECK:STDOUT:   %Core.TrivialDestroyImpl: type = import_ref Core//prelude/parts/destroy, TrivialDestroyImpl, loaded [concrete = constants.%TrivialDestroyImpl.type]
// CHECK:STDOUT:   %Core.StaticDestroy: %StaticDestroy.type = import_ref Core//prelude/parts/destroy, StaticDestroy, loaded [concrete = constants.%StaticDestroy]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @Test() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Array.ref.loc12: type = name_ref Array, file.%Array.loc7_7 [concrete = constants.%Array.728]
// CHECK:STDOUT:   %Core.ref.loc12: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:   %SubobjectDestroy.ref: type = name_ref SubobjectDestroy, imports.%Core.SubobjectDestroy [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %SubobjectDestroy.facet: %SubobjectDestroy.type = facet_value %Array.ref.loc12, (constants.%custom_witness.b80ef6.4) [concrete = constants.%SubobjectDestroy.facet.203]
// CHECK:STDOUT:   %.loc12: %SubobjectDestroy.type = converted %Array.ref.loc12, %SubobjectDestroy.facet [concrete = constants.%SubobjectDestroy.facet.203]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %MakeArray.ref: %MakeArray.type = name_ref MakeArray, file.%MakeArray.decl [concrete = constants.%MakeArray]
// CHECK:STDOUT:   %.loc18_13.1: ref %Array.728 = temporary_storage
// CHECK:STDOUT:   %MakeArray.call: init %Array.728 to %.loc18_13.1 = call %MakeArray.ref()
// CHECK:STDOUT:   %.loc18_13.2: ref %Array.728 = temporary %.loc18_13.1, %MakeArray.call
// CHECK:STDOUT:   %Destroy.facet.loc18_13.1: %Destroy.type = facet_value constants.%Array.728, (constants.%custom_witness.b80ef6.4, constants.%DestroyImpl.impl_witness.dda) [concrete = constants.%Destroy.facet.e04]
// CHECK:STDOUT:   %.loc18_13.3: %Destroy.type = converted constants.%Array.728, %Destroy.facet.loc18_13.1 [concrete = constants.%Destroy.facet.e04]
// CHECK:STDOUT:   %Destroy.facet.loc18_13.2: %Destroy.type = facet_value constants.%Array.728, (constants.%custom_witness.b80ef6.4, constants.%DestroyImpl.impl_witness.dda) [concrete = constants.%Destroy.facet.e04]
// CHECK:STDOUT:   %.loc18_13.4: %Destroy.type = converted constants.%Array.728, %Destroy.facet.loc18_13.2 [concrete = constants.%Destroy.facet.e04]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%.loc18_13.2)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc12_9.1(%self.param: ref %empty_struct_type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc12_9.2(%self.param: ref %HasNonTrivialDestruction) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc12_9.3(%self.param: ref %const.85d) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc12_9.4(%self.param: ref %Array.728) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- nontrivial_array_of_const_multiple_elements.carbon = $nontrivial_array_of_const_multiple_elements
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction: type = class_type @HasNonTrivialDestruction [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %const.85d: type = const_type %HasNonTrivialDestruction [concrete]
// CHECK:STDOUT:   %int_6.462: Core.IntLiteral = int_value 6 [concrete]
// CHECK:STDOUT:   %Array.type: type = parameterized_class_name_type @Array [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %Array.generic: %Array.type = struct_value () [concrete]
// CHECK:STDOUT:   %N.d23: Core.IntLiteral = symbolic_binding N, 1 [symbolic]
// CHECK:STDOUT:   %Array.97c: type = class_type @Array, @Array(%const.85d, %int_6.462) [concrete]
// CHECK:STDOUT:   %MakeArray.type: type = fn_type @MakeArray [concrete]
// CHECK:STDOUT:   %MakeArray: %MakeArray.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %DestroyImpl.type: type = facet_type <@DestroyImpl> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %TrivialDestroyImpl.type: type = facet_type <@TrivialDestroyImpl> [concrete]
// CHECK:STDOUT:   %T.d3e: %Destroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %const.as.DestroyImpl.impl.Op.type.e42: type = fn_type @const.as.DestroyImpl.impl.Op.2, @const.as.DestroyImpl.impl.285(%T.d3e) [symbolic]
// CHECK:STDOUT:   %const.as.DestroyImpl.impl.Op.878: %const.as.DestroyImpl.impl.Op.type.e42 = struct_value () [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.2: type = fn_type @SubobjectDestroy.WithSelf.Op.loc12_9.2 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.2: %SubobjectDestroy.WithSelf.Op.type.6870fd.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.2: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.2), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.8d4: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.107 [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type: type = fn_type @HasNonTrivialDestruction.as.DestroyImpl.impl.Op [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction.as.DestroyImpl.impl.Op: %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.3: type = fn_type @SubobjectDestroy.WithSelf.Op.loc12_9.3 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.3: %SubobjectDestroy.WithSelf.Op.type.6870fd.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.3: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.3), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.4: type = fn_type @SubobjectDestroy.WithSelf.Op.loc12_9.4 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.4: %SubobjectDestroy.WithSelf.Op.type.6870fd.4 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.4: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.4), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.628: %SubobjectDestroy.type = facet_value %Array.97c, (%custom_witness.b80ef6.4) [concrete]
// CHECK:STDOUT:   %Array.as.DestroyImpl.impl.Op.type.730: type = fn_type @Array.as.DestroyImpl.impl.Op.3, @Array.as.DestroyImpl.impl.2ba(%T.d3e, %N.d23) [symbolic]
// CHECK:STDOUT:   %Array.as.DestroyImpl.impl.Op.6ed: %Array.as.DestroyImpl.impl.Op.type.730 = struct_value () [symbolic]
// CHECK:STDOUT:   %StaticDestroy.type: type = fn_type @StaticDestroy [concrete]
// CHECK:STDOUT:   %StaticDestroy: %StaticDestroy.type = struct_value () [concrete]
// CHECK:STDOUT:   %Destroy.facet.39f: %Destroy.type = facet_value %HasNonTrivialDestruction, (%custom_witness.b80ef6.2, %DestroyImpl.impl_witness.8d4) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.584: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.524, @const.as.DestroyImpl.impl.285(%Destroy.facet.39f) [concrete]
// CHECK:STDOUT:   %Destroy.facet.2ce: %Destroy.type = facet_value %const.85d, (%custom_witness.b80ef6.3, %DestroyImpl.impl_witness.584) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.8ce: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.2ca, @Array.as.DestroyImpl.impl.2ba(%Destroy.facet.2ce, %int_6.462) [concrete]
// CHECK:STDOUT:   %Destroy.facet.780: %Destroy.type = facet_value %Array.97c, (%custom_witness.b80ef6.4, %DestroyImpl.impl_witness.8ce) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .Array = %Core.Array
// CHECK:STDOUT:     .SubobjectDestroy = %Core.SubobjectDestroy
// CHECK:STDOUT:     .DestroyImpl = %Core.DestroyImpl
// CHECK:STDOUT:     .Destroy = %Core.Destroy
// CHECK:STDOUT:     .TrivialDestroyImpl = %Core.TrivialDestroyImpl
// CHECK:STDOUT:     .StaticDestroy = %Core.StaticDestroy
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.Array: %Array.type = import_ref Core//prelude/parts/array, Array, loaded [concrete = constants.%Array.generic]
// CHECK:STDOUT:   %Core.SubobjectDestroy: type = import_ref Core//prelude/parts/destroy, SubobjectDestroy, loaded [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %Core.DestroyImpl: type = import_ref Core//prelude/parts/destroy, DestroyImpl, loaded [concrete = constants.%DestroyImpl.type]
// CHECK:STDOUT:   %Core.import_ref.55b8: @const.as.DestroyImpl.impl.285.%const.as.DestroyImpl.impl.Op.type (%const.as.DestroyImpl.impl.Op.type.e42) = import_ref Core//prelude/parts/destroy, loc{{\d+_\d+}}, loaded [symbolic = @const.as.DestroyImpl.impl.285.%const.as.DestroyImpl.impl.Op (constants.%const.as.DestroyImpl.impl.Op.878)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.524 = impl_witness_table (%Core.import_ref.55b8), @const.as.DestroyImpl.impl.285 [concrete]
// CHECK:STDOUT:   %Main.import_ref.546: %HasNonTrivialDestruction.as.DestroyImpl.impl.Op.type = import_ref Main//types, loc7_24, loaded [concrete = constants.%HasNonTrivialDestruction.as.DestroyImpl.impl.Op]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.107 = impl_witness_table (%Main.import_ref.546), @HasNonTrivialDestruction.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Core.Destroy: type = import_ref Core//prelude/parts/destroy, Destroy, loaded [concrete = constants.%Destroy.type]
// CHECK:STDOUT:   %Core.import_ref.5a3: @Array.as.DestroyImpl.impl.2ba.%Array.as.DestroyImpl.impl.Op.type (%Array.as.DestroyImpl.impl.Op.type.730) = import_ref Core//prelude/parts/array, loc{{\d+_\d+}}, loaded [symbolic = @Array.as.DestroyImpl.impl.2ba.%Array.as.DestroyImpl.impl.Op (constants.%Array.as.DestroyImpl.impl.Op.6ed)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.2ca = impl_witness_table (%Core.import_ref.5a3), @Array.as.DestroyImpl.impl.2ba [concrete]
// CHECK:STDOUT:   %Core.TrivialDestroyImpl: type = import_ref Core//prelude/parts/destroy, TrivialDestroyImpl, loaded [concrete = constants.%TrivialDestroyImpl.type]
// CHECK:STDOUT:   %Core.StaticDestroy: %StaticDestroy.type = import_ref Core//prelude/parts/destroy, StaticDestroy, loaded [concrete = constants.%StaticDestroy]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @Test() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Array.ref.loc12: type = name_ref Array, file.%Array.loc7_7 [concrete = constants.%Array.97c]
// CHECK:STDOUT:   %Core.ref.loc12: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:   %SubobjectDestroy.ref: type = name_ref SubobjectDestroy, imports.%Core.SubobjectDestroy [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %SubobjectDestroy.facet: %SubobjectDestroy.type = facet_value %Array.ref.loc12, (constants.%custom_witness.b80ef6.4) [concrete = constants.%SubobjectDestroy.facet.628]
// CHECK:STDOUT:   %.loc12: %SubobjectDestroy.type = converted %Array.ref.loc12, %SubobjectDestroy.facet [concrete = constants.%SubobjectDestroy.facet.628]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %MakeArray.ref: %MakeArray.type = name_ref MakeArray, file.%MakeArray.decl [concrete = constants.%MakeArray]
// CHECK:STDOUT:   %.loc18_13.1: ref %Array.97c = temporary_storage
// CHECK:STDOUT:   %MakeArray.call: init %Array.97c to %.loc18_13.1 = call %MakeArray.ref()
// CHECK:STDOUT:   %.loc18_13.2: ref %Array.97c = temporary %.loc18_13.1, %MakeArray.call
// CHECK:STDOUT:   %Destroy.facet.loc18_13.1: %Destroy.type = facet_value constants.%Array.97c, (constants.%custom_witness.b80ef6.4, constants.%DestroyImpl.impl_witness.8ce) [concrete = constants.%Destroy.facet.780]
// CHECK:STDOUT:   %.loc18_13.3: %Destroy.type = converted constants.%Array.97c, %Destroy.facet.loc18_13.1 [concrete = constants.%Destroy.facet.780]
// CHECK:STDOUT:   %Destroy.facet.loc18_13.2: %Destroy.type = facet_value constants.%Array.97c, (constants.%custom_witness.b80ef6.4, constants.%DestroyImpl.impl_witness.8ce) [concrete = constants.%Destroy.facet.780]
// CHECK:STDOUT:   %.loc18_13.4: %Destroy.type = converted constants.%Array.97c, %Destroy.facet.loc18_13.2 [concrete = constants.%Destroy.facet.780]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%.loc18_13.2)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc12_9.1(%self.param: ref %empty_struct_type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc12_9.2(%self.param: ref %HasNonTrivialDestruction) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc12_9.3(%self.param: ref %const.85d) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc12_9.4(%self.param: ref %Array.97c) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
