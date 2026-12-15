// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/destroy.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/impl/custom_witness/destruction/nontrivial/tuples.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/impl/custom_witness/destruction/nontrivial/tuples.carbon

// --- nontrivial_all_nontrivial_elements.carbon
library "[[@TEST_NAME]]";

// `HasNonTrivialDestruction.(SubobjectDestroy.Op)` is a no-op because it
// doesn't have any fields that require it to be non-trivial.
class HasNonTrivialDestruction {
  impl as Core.DestroyImpl {
    fn Op(unused self) {}
  }
}

class AlsoHasNonTrivialDestruction {
  impl as Core.DestroyImpl {
    fn Op(unused ref self) {}
  }
}

alias Tuple = (HasNonTrivialDestruction, AlsoHasNonTrivialDestruction, AlsoHasNonTrivialDestruction, HasNonTrivialDestruction);
fn MakeTuple() -> Tuple;

fn Test() {
  //@dump-sem-ir-begin
  Tuple as Core.SubobjectDestroy;
  //@dump-sem-ir-end

  Tuple as Core.Destroy;

  //@dump-sem-ir-begin
  MakeTuple();
  //@dump-sem-ir-end
}

// --- nontrivial_one_trivial_element.carbon
library "[[@TEST_NAME]]";

class HasNonTrivialDestruction {
  impl as Core.DestroyImpl {
    fn Op(unused self) {}
  }
}

class AlsoHasNonTrivialDestruction {
  impl as Core.DestroyImpl {
    fn Op(unused ref self) {}
  }
}

class HasTrivialDestruction {}

alias Tuple = (HasNonTrivialDestruction, HasTrivialDestruction, AlsoHasNonTrivialDestruction, HasNonTrivialDestruction);
fn MakeTuple() -> Tuple;

fn Test() {
  //@dump-sem-ir-begin
  Tuple as Core.SubobjectDestroy;
  //@dump-sem-ir-end

  Tuple as Core.Destroy;

  //@dump-sem-ir-begin
  MakeTuple();
  //@dump-sem-ir-end
}

// --- nontrivial_nested.carbon
library "[[@TEST_NAME]]";

class HasNonTrivialDestruction {
  impl as Core.DestroyImpl {
    fn Op(unused self) {}
  }
}

class AlsoHasNonTrivialDestruction {
  impl as Core.DestroyImpl {
    fn Op(unused ref self) {}
  }
}

class HasTrivialDestruction {}

alias Tuple = ((HasNonTrivialDestruction, HasTrivialDestruction), AlsoHasNonTrivialDestruction);
fn MakeTuple() -> Tuple;

fn Test() {
  //@dump-sem-ir-begin
  Tuple as Core.SubobjectDestroy;
  //@dump-sem-ir-end

  Tuple as Core.Destroy;

  //@dump-sem-ir-begin
  MakeTuple();
  //@dump-sem-ir-end
}

// CHECK:STDOUT: --- nontrivial_all_nontrivial_elements.carbon = $nontrivial_all_nontrivial_elements
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction: type = class_type @HasNonTrivialDestruction [concrete]
// CHECK:STDOUT:   %DestroyImpl.type: type = facet_type <@DestroyImpl> [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.9ad: <witness> = impl_witness @HasNonTrivialDestruction.as.DestroyImpl.impl.%DestroyImpl.impl_witness_table [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %AlsoHasNonTrivialDestruction: type = class_type @AlsoHasNonTrivialDestruction [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.823: <witness> = impl_witness @AlsoHasNonTrivialDestruction.as.DestroyImpl.impl.%DestroyImpl.impl_witness_table [concrete]
// CHECK:STDOUT:   %tuple.type.c31: type = tuple_type (type, type, type, type) [concrete]
// CHECK:STDOUT:   %tuple: %tuple.type.c31 = tuple_value (%HasNonTrivialDestruction, %AlsoHasNonTrivialDestruction, %AlsoHasNonTrivialDestruction, %HasNonTrivialDestruction) [concrete]
// CHECK:STDOUT:   %tuple.type.66d: type = tuple_type (%HasNonTrivialDestruction, %AlsoHasNonTrivialDestruction, %AlsoHasNonTrivialDestruction, %HasNonTrivialDestruction) [concrete]
// CHECK:STDOUT:   %MakeTuple.type: type = fn_type @MakeTuple [concrete]
// CHECK:STDOUT:   %MakeTuple: %MakeTuple.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %TrivialDestroyImpl.type: type = facet_type <@TrivialDestroyImpl> [concrete]
// CHECK:STDOUT:   %T.c7a: %SubobjectDestroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.type.37b: type = fn_type @T.as_type.as.DestroyImpl.impl.Op, @T.as_type.as.DestroyImpl.impl(%T.c7a) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.ccd: %T.as_type.as.DestroyImpl.impl.Op.type.37b = struct_value () [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.2: type = fn_type @SubobjectDestroy.WithSelf.Op.loc22_9.2 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.2: %SubobjectDestroy.WithSelf.Op.type.6870fd.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.2: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.2), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.3: type = fn_type @SubobjectDestroy.WithSelf.Op.loc22_9.3 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.3: %SubobjectDestroy.WithSelf.Op.type.6870fd.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.3: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.3), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.4: type = fn_type @SubobjectDestroy.WithSelf.Op.loc22_9.4 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.4: %SubobjectDestroy.WithSelf.Op.type.6870fd.4 = struct_value () [concrete]
// CHECK:STDOUT:   %int_3: Core.IntLiteral = int_value 3 [concrete]
// CHECK:STDOUT:   %StaticDestroy.type: type = fn_type @StaticDestroy [concrete]
// CHECK:STDOUT:   %StaticDestroy: %StaticDestroy.type = struct_value () [concrete]
// CHECK:STDOUT:   %Destroy.facet.366: %Destroy.type = facet_value %HasNonTrivialDestruction, (%DestroyImpl.impl_witness.9ad, %custom_witness.b80ef6.2) [concrete]
// CHECK:STDOUT:   %int_2: Core.IntLiteral = int_value 2 [concrete]
// CHECK:STDOUT:   %Destroy.facet.63e: %Destroy.type = facet_value %AlsoHasNonTrivialDestruction, (%DestroyImpl.impl_witness.823, %custom_witness.b80ef6.3) [concrete]
// CHECK:STDOUT:   %int_1: Core.IntLiteral = int_value 1 [concrete]
// CHECK:STDOUT:   %int_0: Core.IntLiteral = int_value 0 [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.4: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.4), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.ce0: %SubobjectDestroy.type = facet_value %tuple.type.66d, (%custom_witness.b80ef6.4) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.d0a: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.ce0) [concrete]
// CHECK:STDOUT:   %Destroy.facet.205: %Destroy.type = facet_value %tuple.type.66d, (%DestroyImpl.impl_witness.d0a, %custom_witness.b80ef6.4) [concrete]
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
// CHECK:STDOUT:   %Core.import_ref.d14: @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op.type (%T.as_type.as.DestroyImpl.impl.Op.type.37b) = import_ref Core//prelude/parts/destroy, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op (constants.%T.as_type.as.DestroyImpl.impl.Op.ccd)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.a29 = impl_witness_table (%Core.import_ref.d14), @T.as_type.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Core.TrivialDestroyImpl: type = import_ref Core//prelude/parts/destroy, TrivialDestroyImpl, loaded [concrete = constants.%TrivialDestroyImpl.type]
// CHECK:STDOUT:   %Core.StaticDestroy: %StaticDestroy.type = import_ref Core//prelude/parts/destroy, StaticDestroy, loaded [concrete = constants.%StaticDestroy]
// CHECK:STDOUT:   %Core.Destroy: type = import_ref Core//prelude/parts/destroy, Destroy, loaded [concrete = constants.%Destroy.type]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @Test() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Tuple.ref.loc22: %tuple.type.c31 = name_ref Tuple, file.%Tuple [concrete = constants.%tuple]
// CHECK:STDOUT:   %Core.ref.loc22: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:   %SubobjectDestroy.ref: type = name_ref SubobjectDestroy, imports.%Core.SubobjectDestroy [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %SubobjectDestroy.facet: %SubobjectDestroy.type = facet_value constants.%tuple.type.66d, (constants.%custom_witness.b80ef6.4) [concrete = constants.%SubobjectDestroy.facet.ce0]
// CHECK:STDOUT:   %.loc22: %SubobjectDestroy.type = converted %Tuple.ref.loc22, %SubobjectDestroy.facet [concrete = constants.%SubobjectDestroy.facet.ce0]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %MakeTuple.ref: %MakeTuple.type = name_ref MakeTuple, file.%MakeTuple.decl [concrete = constants.%MakeTuple]
// CHECK:STDOUT:   %.loc28_13.1: ref %tuple.type.66d = temporary_storage
// CHECK:STDOUT:   %MakeTuple.call: init %tuple.type.66d to %.loc28_13.1 = call %MakeTuple.ref()
// CHECK:STDOUT:   %.loc28_13.2: ref %tuple.type.66d = temporary %.loc28_13.1, %MakeTuple.call
// CHECK:STDOUT:   %Destroy.facet.loc28_13.1: %Destroy.type = facet_value constants.%tuple.type.66d, (constants.%DestroyImpl.impl_witness.d0a, constants.%custom_witness.b80ef6.4) [concrete = constants.%Destroy.facet.205]
// CHECK:STDOUT:   %.loc28_13.3: %Destroy.type = converted constants.%tuple.type.66d, %Destroy.facet.loc28_13.1 [concrete = constants.%Destroy.facet.205]
// CHECK:STDOUT:   %Destroy.facet.loc28_13.2: %Destroy.type = facet_value constants.%tuple.type.66d, (constants.%DestroyImpl.impl_witness.d0a, constants.%custom_witness.b80ef6.4) [concrete = constants.%Destroy.facet.205]
// CHECK:STDOUT:   %.loc28_13.4: %Destroy.type = converted constants.%tuple.type.66d, %Destroy.facet.loc28_13.2 [concrete = constants.%Destroy.facet.205]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%.loc28_13.2)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc22_9.1(%self.param: ref %empty_struct_type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc22_9.2(%self.param: ref %HasNonTrivialDestruction) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc22_9.3(%self.param: ref %AlsoHasNonTrivialDestruction) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc22_9.4(%self.param: ref %tuple.type.66d) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %int_3: Core.IntLiteral = int_value 3 [concrete = constants.%int_3]
// CHECK:STDOUT:   %tuple.elem3: ref %HasNonTrivialDestruction = tuple_access %self.param, element3
// CHECK:STDOUT:   %Destroy.facet.loc22_9.1: %Destroy.type = facet_value constants.%HasNonTrivialDestruction, (constants.%DestroyImpl.impl_witness.9ad, constants.%custom_witness.b80ef6.2) [concrete = constants.%Destroy.facet.366]
// CHECK:STDOUT:   %.loc22_9.1: %Destroy.type = converted constants.%HasNonTrivialDestruction, %Destroy.facet.loc22_9.1 [concrete = constants.%Destroy.facet.366]
// CHECK:STDOUT:   %Destroy.facet.loc22_9.2: %Destroy.type = facet_value constants.%HasNonTrivialDestruction, (constants.%DestroyImpl.impl_witness.9ad, constants.%custom_witness.b80ef6.2) [concrete = constants.%Destroy.facet.366]
// CHECK:STDOUT:   %.loc22_9.2: %Destroy.type = converted constants.%HasNonTrivialDestruction, %Destroy.facet.loc22_9.2 [concrete = constants.%Destroy.facet.366]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call.loc22_9.1: init %empty_tuple.type = call %StaticDestroy.specific_fn.1(%tuple.elem3)
// CHECK:STDOUT:   %int_2: Core.IntLiteral = int_value 2 [concrete = constants.%int_2]
// CHECK:STDOUT:   %tuple.elem2: ref %AlsoHasNonTrivialDestruction = tuple_access %self.param, element2
// CHECK:STDOUT:   %Destroy.facet.loc22_9.3: %Destroy.type = facet_value constants.%AlsoHasNonTrivialDestruction, (constants.%DestroyImpl.impl_witness.823, constants.%custom_witness.b80ef6.3) [concrete = constants.%Destroy.facet.63e]
// CHECK:STDOUT:   %.loc22_9.3: %Destroy.type = converted constants.%AlsoHasNonTrivialDestruction, %Destroy.facet.loc22_9.3 [concrete = constants.%Destroy.facet.63e]
// CHECK:STDOUT:   %Destroy.facet.loc22_9.4: %Destroy.type = facet_value constants.%AlsoHasNonTrivialDestruction, (constants.%DestroyImpl.impl_witness.823, constants.%custom_witness.b80ef6.3) [concrete = constants.%Destroy.facet.63e]
// CHECK:STDOUT:   %.loc22_9.4: %Destroy.type = converted constants.%AlsoHasNonTrivialDestruction, %Destroy.facet.loc22_9.4 [concrete = constants.%Destroy.facet.63e]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call.loc22_9.2: init %empty_tuple.type = call %StaticDestroy.specific_fn.2(%tuple.elem2)
// CHECK:STDOUT:   %int_1: Core.IntLiteral = int_value 1 [concrete = constants.%int_1]
// CHECK:STDOUT:   %tuple.elem1: ref %AlsoHasNonTrivialDestruction = tuple_access %self.param, element1
// CHECK:STDOUT:   %Destroy.facet.loc22_9.5: %Destroy.type = facet_value constants.%AlsoHasNonTrivialDestruction, (constants.%DestroyImpl.impl_witness.823, constants.%custom_witness.b80ef6.3) [concrete = constants.%Destroy.facet.63e]
// CHECK:STDOUT:   %.loc22_9.5: %Destroy.type = converted constants.%AlsoHasNonTrivialDestruction, %Destroy.facet.loc22_9.5 [concrete = constants.%Destroy.facet.63e]
// CHECK:STDOUT:   %Destroy.facet.loc22_9.6: %Destroy.type = facet_value constants.%AlsoHasNonTrivialDestruction, (constants.%DestroyImpl.impl_witness.823, constants.%custom_witness.b80ef6.3) [concrete = constants.%Destroy.facet.63e]
// CHECK:STDOUT:   %.loc22_9.6: %Destroy.type = converted constants.%AlsoHasNonTrivialDestruction, %Destroy.facet.loc22_9.6 [concrete = constants.%Destroy.facet.63e]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call.loc22_9.3: init %empty_tuple.type = call %StaticDestroy.specific_fn.3(%tuple.elem1)
// CHECK:STDOUT:   %int_0: Core.IntLiteral = int_value 0 [concrete = constants.%int_0]
// CHECK:STDOUT:   %tuple.elem0: ref %HasNonTrivialDestruction = tuple_access %self.param, element0
// CHECK:STDOUT:   %Destroy.facet.loc22_9.7: %Destroy.type = facet_value constants.%HasNonTrivialDestruction, (constants.%DestroyImpl.impl_witness.9ad, constants.%custom_witness.b80ef6.2) [concrete = constants.%Destroy.facet.366]
// CHECK:STDOUT:   %.loc22_9.7: %Destroy.type = converted constants.%HasNonTrivialDestruction, %Destroy.facet.loc22_9.7 [concrete = constants.%Destroy.facet.366]
// CHECK:STDOUT:   %Destroy.facet.loc22_9.8: %Destroy.type = facet_value constants.%HasNonTrivialDestruction, (constants.%DestroyImpl.impl_witness.9ad, constants.%custom_witness.b80ef6.2) [concrete = constants.%Destroy.facet.366]
// CHECK:STDOUT:   %.loc22_9.8: %Destroy.type = converted constants.%HasNonTrivialDestruction, %Destroy.facet.loc22_9.8 [concrete = constants.%Destroy.facet.366]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call.loc22_9.4: init %empty_tuple.type = call %StaticDestroy.specific_fn.4(%tuple.elem0)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- nontrivial_one_trivial_element.carbon = $nontrivial_one_trivial_element
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction: type = class_type @HasNonTrivialDestruction [concrete]
// CHECK:STDOUT:   %DestroyImpl.type: type = facet_type <@DestroyImpl> [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.9ad: <witness> = impl_witness @HasNonTrivialDestruction.as.DestroyImpl.impl.%DestroyImpl.impl_witness_table [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %AlsoHasNonTrivialDestruction: type = class_type @AlsoHasNonTrivialDestruction [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.823: <witness> = impl_witness @AlsoHasNonTrivialDestruction.as.DestroyImpl.impl.%DestroyImpl.impl_witness_table [concrete]
// CHECK:STDOUT:   %HasTrivialDestruction: type = class_type @HasTrivialDestruction [concrete]
// CHECK:STDOUT:   %tuple.type.c31: type = tuple_type (type, type, type, type) [concrete]
// CHECK:STDOUT:   %tuple: %tuple.type.c31 = tuple_value (%HasNonTrivialDestruction, %HasTrivialDestruction, %AlsoHasNonTrivialDestruction, %HasNonTrivialDestruction) [concrete]
// CHECK:STDOUT:   %tuple.type.f92: type = tuple_type (%HasNonTrivialDestruction, %HasTrivialDestruction, %AlsoHasNonTrivialDestruction, %HasNonTrivialDestruction) [concrete]
// CHECK:STDOUT:   %MakeTuple.type: type = fn_type @MakeTuple [concrete]
// CHECK:STDOUT:   %MakeTuple: %MakeTuple.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %TrivialDestroyImpl.type: type = facet_type <@TrivialDestroyImpl> [concrete]
// CHECK:STDOUT:   %T.c7a: %SubobjectDestroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.type.37b: type = fn_type @T.as_type.as.DestroyImpl.impl.Op, @T.as_type.as.DestroyImpl.impl(%T.c7a) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.ccd: %T.as_type.as.DestroyImpl.impl.Op.type.37b = struct_value () [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.2: type = fn_type @SubobjectDestroy.WithSelf.Op.loc22_9.2 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.2: %SubobjectDestroy.WithSelf.Op.type.6870fd.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.2: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.2), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.4: type = fn_type @SubobjectDestroy.WithSelf.Op.loc22_9.4 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.4: %SubobjectDestroy.WithSelf.Op.type.6870fd.4 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.4: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.4), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.5: type = fn_type @SubobjectDestroy.WithSelf.Op.loc22_9.5 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.5: %SubobjectDestroy.WithSelf.Op.type.6870fd.5 = struct_value () [concrete]
// CHECK:STDOUT:   %int_3: Core.IntLiteral = int_value 3 [concrete]
// CHECK:STDOUT:   %StaticDestroy.type: type = fn_type @StaticDestroy [concrete]
// CHECK:STDOUT:   %StaticDestroy: %StaticDestroy.type = struct_value () [concrete]
// CHECK:STDOUT:   %Destroy.facet.366: %Destroy.type = facet_value %HasNonTrivialDestruction, (%DestroyImpl.impl_witness.9ad, %custom_witness.b80ef6.2) [concrete]
// CHECK:STDOUT:   %int_2: Core.IntLiteral = int_value 2 [concrete]
// CHECK:STDOUT:   %Destroy.facet.63e: %Destroy.type = facet_value %AlsoHasNonTrivialDestruction, (%DestroyImpl.impl_witness.823, %custom_witness.b80ef6.4) [concrete]
// CHECK:STDOUT:   %int_1: Core.IntLiteral = int_value 1 [concrete]
// CHECK:STDOUT:   %int_0: Core.IntLiteral = int_value 0 [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.5: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.5), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.3c2: %SubobjectDestroy.type = facet_value %tuple.type.f92, (%custom_witness.b80ef6.5) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.a77: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.3c2) [concrete]
// CHECK:STDOUT:   %Destroy.facet.710: %Destroy.type = facet_value %tuple.type.f92, (%DestroyImpl.impl_witness.a77, %custom_witness.b80ef6.5) [concrete]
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
// CHECK:STDOUT:   %Core.import_ref.d14: @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op.type (%T.as_type.as.DestroyImpl.impl.Op.type.37b) = import_ref Core//prelude/parts/destroy, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op (constants.%T.as_type.as.DestroyImpl.impl.Op.ccd)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.a29 = impl_witness_table (%Core.import_ref.d14), @T.as_type.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Core.TrivialDestroyImpl: type = import_ref Core//prelude/parts/destroy, TrivialDestroyImpl, loaded [concrete = constants.%TrivialDestroyImpl.type]
// CHECK:STDOUT:   %Core.StaticDestroy: %StaticDestroy.type = import_ref Core//prelude/parts/destroy, StaticDestroy, loaded [concrete = constants.%StaticDestroy]
// CHECK:STDOUT:   %Core.Destroy: type = import_ref Core//prelude/parts/destroy, Destroy, loaded [concrete = constants.%Destroy.type]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @Test() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Tuple.ref.loc22: %tuple.type.c31 = name_ref Tuple, file.%Tuple [concrete = constants.%tuple]
// CHECK:STDOUT:   %Core.ref.loc22: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:   %SubobjectDestroy.ref: type = name_ref SubobjectDestroy, imports.%Core.SubobjectDestroy [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %SubobjectDestroy.facet: %SubobjectDestroy.type = facet_value constants.%tuple.type.f92, (constants.%custom_witness.b80ef6.5) [concrete = constants.%SubobjectDestroy.facet.3c2]
// CHECK:STDOUT:   %.loc22: %SubobjectDestroy.type = converted %Tuple.ref.loc22, %SubobjectDestroy.facet [concrete = constants.%SubobjectDestroy.facet.3c2]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %MakeTuple.ref: %MakeTuple.type = name_ref MakeTuple, file.%MakeTuple.decl [concrete = constants.%MakeTuple]
// CHECK:STDOUT:   %.loc28_13.1: ref %tuple.type.f92 = temporary_storage
// CHECK:STDOUT:   %MakeTuple.call: init %tuple.type.f92 to %.loc28_13.1 = call %MakeTuple.ref()
// CHECK:STDOUT:   %.loc28_13.2: ref %tuple.type.f92 = temporary %.loc28_13.1, %MakeTuple.call
// CHECK:STDOUT:   %Destroy.facet.loc28_13.1: %Destroy.type = facet_value constants.%tuple.type.f92, (constants.%DestroyImpl.impl_witness.a77, constants.%custom_witness.b80ef6.5) [concrete = constants.%Destroy.facet.710]
// CHECK:STDOUT:   %.loc28_13.3: %Destroy.type = converted constants.%tuple.type.f92, %Destroy.facet.loc28_13.1 [concrete = constants.%Destroy.facet.710]
// CHECK:STDOUT:   %Destroy.facet.loc28_13.2: %Destroy.type = facet_value constants.%tuple.type.f92, (constants.%DestroyImpl.impl_witness.a77, constants.%custom_witness.b80ef6.5) [concrete = constants.%Destroy.facet.710]
// CHECK:STDOUT:   %.loc28_13.4: %Destroy.type = converted constants.%tuple.type.f92, %Destroy.facet.loc28_13.2 [concrete = constants.%Destroy.facet.710]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%.loc28_13.2)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc22_9.1(%self.param: ref %empty_struct_type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc22_9.2(%self.param: ref %HasNonTrivialDestruction) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc22_9.3(%self.param: ref %HasTrivialDestruction) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc22_9.4(%self.param: ref %AlsoHasNonTrivialDestruction) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc22_9.5(%self.param: ref %tuple.type.f92) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %int_3: Core.IntLiteral = int_value 3 [concrete = constants.%int_3]
// CHECK:STDOUT:   %tuple.elem3: ref %HasNonTrivialDestruction = tuple_access %self.param, element3
// CHECK:STDOUT:   %Destroy.facet.loc22_9.1: %Destroy.type = facet_value constants.%HasNonTrivialDestruction, (constants.%DestroyImpl.impl_witness.9ad, constants.%custom_witness.b80ef6.2) [concrete = constants.%Destroy.facet.366]
// CHECK:STDOUT:   %.loc22_9.1: %Destroy.type = converted constants.%HasNonTrivialDestruction, %Destroy.facet.loc22_9.1 [concrete = constants.%Destroy.facet.366]
// CHECK:STDOUT:   %Destroy.facet.loc22_9.2: %Destroy.type = facet_value constants.%HasNonTrivialDestruction, (constants.%DestroyImpl.impl_witness.9ad, constants.%custom_witness.b80ef6.2) [concrete = constants.%Destroy.facet.366]
// CHECK:STDOUT:   %.loc22_9.2: %Destroy.type = converted constants.%HasNonTrivialDestruction, %Destroy.facet.loc22_9.2 [concrete = constants.%Destroy.facet.366]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call.loc22_9.1: init %empty_tuple.type = call %StaticDestroy.specific_fn.1(%tuple.elem3)
// CHECK:STDOUT:   %int_2: Core.IntLiteral = int_value 2 [concrete = constants.%int_2]
// CHECK:STDOUT:   %tuple.elem2: ref %AlsoHasNonTrivialDestruction = tuple_access %self.param, element2
// CHECK:STDOUT:   %Destroy.facet.loc22_9.3: %Destroy.type = facet_value constants.%AlsoHasNonTrivialDestruction, (constants.%DestroyImpl.impl_witness.823, constants.%custom_witness.b80ef6.4) [concrete = constants.%Destroy.facet.63e]
// CHECK:STDOUT:   %.loc22_9.3: %Destroy.type = converted constants.%AlsoHasNonTrivialDestruction, %Destroy.facet.loc22_9.3 [concrete = constants.%Destroy.facet.63e]
// CHECK:STDOUT:   %Destroy.facet.loc22_9.4: %Destroy.type = facet_value constants.%AlsoHasNonTrivialDestruction, (constants.%DestroyImpl.impl_witness.823, constants.%custom_witness.b80ef6.4) [concrete = constants.%Destroy.facet.63e]
// CHECK:STDOUT:   %.loc22_9.4: %Destroy.type = converted constants.%AlsoHasNonTrivialDestruction, %Destroy.facet.loc22_9.4 [concrete = constants.%Destroy.facet.63e]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call.loc22_9.2: init %empty_tuple.type = call %StaticDestroy.specific_fn.2(%tuple.elem2)
// CHECK:STDOUT:   %int_1: Core.IntLiteral = int_value 1 [concrete = constants.%int_1]
// CHECK:STDOUT:   %tuple.elem1: ref %HasTrivialDestruction = tuple_access %self.param, element1
// CHECK:STDOUT:   %int_0: Core.IntLiteral = int_value 0 [concrete = constants.%int_0]
// CHECK:STDOUT:   %tuple.elem0: ref %HasNonTrivialDestruction = tuple_access %self.param, element0
// CHECK:STDOUT:   %Destroy.facet.loc22_9.5: %Destroy.type = facet_value constants.%HasNonTrivialDestruction, (constants.%DestroyImpl.impl_witness.9ad, constants.%custom_witness.b80ef6.2) [concrete = constants.%Destroy.facet.366]
// CHECK:STDOUT:   %.loc22_9.5: %Destroy.type = converted constants.%HasNonTrivialDestruction, %Destroy.facet.loc22_9.5 [concrete = constants.%Destroy.facet.366]
// CHECK:STDOUT:   %Destroy.facet.loc22_9.6: %Destroy.type = facet_value constants.%HasNonTrivialDestruction, (constants.%DestroyImpl.impl_witness.9ad, constants.%custom_witness.b80ef6.2) [concrete = constants.%Destroy.facet.366]
// CHECK:STDOUT:   %.loc22_9.6: %Destroy.type = converted constants.%HasNonTrivialDestruction, %Destroy.facet.loc22_9.6 [concrete = constants.%Destroy.facet.366]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call.loc22_9.3: init %empty_tuple.type = call %StaticDestroy.specific_fn.3(%tuple.elem0)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- nontrivial_nested.carbon = $nontrivial_nested
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %HasNonTrivialDestruction: type = class_type @HasNonTrivialDestruction [concrete]
// CHECK:STDOUT:   %DestroyImpl.type: type = facet_type <@DestroyImpl> [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.9ad: <witness> = impl_witness @HasNonTrivialDestruction.as.DestroyImpl.impl.%DestroyImpl.impl_witness_table [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %AlsoHasNonTrivialDestruction: type = class_type @AlsoHasNonTrivialDestruction [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.823: <witness> = impl_witness @AlsoHasNonTrivialDestruction.as.DestroyImpl.impl.%DestroyImpl.impl_witness_table [concrete]
// CHECK:STDOUT:   %HasTrivialDestruction: type = class_type @HasTrivialDestruction [concrete]
// CHECK:STDOUT:   %tuple.type.315: type = tuple_type (type, type) [concrete]
// CHECK:STDOUT:   %tuple.e33: %tuple.type.315 = tuple_value (%HasNonTrivialDestruction, %HasTrivialDestruction) [concrete]
// CHECK:STDOUT:   %tuple.type.2bf: type = tuple_type (%tuple.type.315, type) [concrete]
// CHECK:STDOUT:   %tuple.1f1: %tuple.type.2bf = tuple_value (%tuple.e33, %AlsoHasNonTrivialDestruction) [concrete]
// CHECK:STDOUT:   %tuple.type.aad: type = tuple_type (%HasNonTrivialDestruction, %HasTrivialDestruction) [concrete]
// CHECK:STDOUT:   %tuple.type.1e2: type = tuple_type (%tuple.type.aad, %AlsoHasNonTrivialDestruction) [concrete]
// CHECK:STDOUT:   %MakeTuple.type: type = fn_type @MakeTuple [concrete]
// CHECK:STDOUT:   %MakeTuple: %MakeTuple.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %TrivialDestroyImpl.type: type = facet_type <@TrivialDestroyImpl> [concrete]
// CHECK:STDOUT:   %T.c7a: %SubobjectDestroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.type.37b: type = fn_type @T.as_type.as.DestroyImpl.impl.Op, @T.as_type.as.DestroyImpl.impl(%T.c7a) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.ccd: %T.as_type.as.DestroyImpl.impl.Op.type.37b = struct_value () [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.2: type = fn_type @SubobjectDestroy.WithSelf.Op.loc22_9.2 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.2: %SubobjectDestroy.WithSelf.Op.type.6870fd.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.2: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.2), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.4: type = fn_type @SubobjectDestroy.WithSelf.Op.loc22_9.4 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.4: %SubobjectDestroy.WithSelf.Op.type.6870fd.4 = struct_value () [concrete]
// CHECK:STDOUT:   %int_1: Core.IntLiteral = int_value 1 [concrete]
// CHECK:STDOUT:   %int_0: Core.IntLiteral = int_value 0 [concrete]
// CHECK:STDOUT:   %StaticDestroy.type: type = fn_type @StaticDestroy [concrete]
// CHECK:STDOUT:   %StaticDestroy: %StaticDestroy.type = struct_value () [concrete]
// CHECK:STDOUT:   %Destroy.facet.366: %Destroy.type = facet_value %HasNonTrivialDestruction, (%DestroyImpl.impl_witness.9ad, %custom_witness.b80ef6.2) [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.4: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.4), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.9bc: %SubobjectDestroy.type = facet_value %tuple.type.aad, (%custom_witness.b80ef6.4) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.5: type = fn_type @SubobjectDestroy.WithSelf.Op.loc22_9.5 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.5: %SubobjectDestroy.WithSelf.Op.type.6870fd.5 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.5: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.5), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.6: type = fn_type @SubobjectDestroy.WithSelf.Op.loc22_9.6 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.6: %SubobjectDestroy.WithSelf.Op.type.6870fd.6 = struct_value () [concrete]
// CHECK:STDOUT:   %Destroy.facet.63e: %Destroy.type = facet_value %AlsoHasNonTrivialDestruction, (%DestroyImpl.impl_witness.823, %custom_witness.b80ef6.5) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.0cf: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.9bc) [concrete]
// CHECK:STDOUT:   %Destroy.facet.c99: %Destroy.type = facet_value %tuple.type.aad, (%DestroyImpl.impl_witness.0cf, %custom_witness.b80ef6.4) [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.6: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.6), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.80f: %SubobjectDestroy.type = facet_value %tuple.type.1e2, (%custom_witness.b80ef6.6) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.54c: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.80f) [concrete]
// CHECK:STDOUT:   %Destroy.facet.0f5: %Destroy.type = facet_value %tuple.type.1e2, (%DestroyImpl.impl_witness.54c, %custom_witness.b80ef6.6) [concrete]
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
// CHECK:STDOUT:   %Core.import_ref.d14: @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op.type (%T.as_type.as.DestroyImpl.impl.Op.type.37b) = import_ref Core//prelude/parts/destroy, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op (constants.%T.as_type.as.DestroyImpl.impl.Op.ccd)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.a29 = impl_witness_table (%Core.import_ref.d14), @T.as_type.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Core.TrivialDestroyImpl: type = import_ref Core//prelude/parts/destroy, TrivialDestroyImpl, loaded [concrete = constants.%TrivialDestroyImpl.type]
// CHECK:STDOUT:   %Core.StaticDestroy: %StaticDestroy.type = import_ref Core//prelude/parts/destroy, StaticDestroy, loaded [concrete = constants.%StaticDestroy]
// CHECK:STDOUT:   %Core.Destroy: type = import_ref Core//prelude/parts/destroy, Destroy, loaded [concrete = constants.%Destroy.type]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @Test() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Tuple.ref.loc22: %tuple.type.2bf = name_ref Tuple, file.%Tuple [concrete = constants.%tuple.1f1]
// CHECK:STDOUT:   %Core.ref.loc22: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:   %SubobjectDestroy.ref: type = name_ref SubobjectDestroy, imports.%Core.SubobjectDestroy [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %.loc22_9.1: type = converted constants.%tuple.e33, constants.%tuple.type.aad [concrete = constants.%tuple.type.aad]
// CHECK:STDOUT:   %SubobjectDestroy.facet: %SubobjectDestroy.type = facet_value constants.%tuple.type.1e2, (constants.%custom_witness.b80ef6.6) [concrete = constants.%SubobjectDestroy.facet.80f]
// CHECK:STDOUT:   %.loc22_9.2: %SubobjectDestroy.type = converted %Tuple.ref.loc22, %SubobjectDestroy.facet [concrete = constants.%SubobjectDestroy.facet.80f]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %MakeTuple.ref: %MakeTuple.type = name_ref MakeTuple, file.%MakeTuple.decl [concrete = constants.%MakeTuple]
// CHECK:STDOUT:   %.loc28_13.1: ref %tuple.type.1e2 = temporary_storage
// CHECK:STDOUT:   %MakeTuple.call: init %tuple.type.1e2 to %.loc28_13.1 = call %MakeTuple.ref()
// CHECK:STDOUT:   %.loc28_13.2: ref %tuple.type.1e2 = temporary %.loc28_13.1, %MakeTuple.call
// CHECK:STDOUT:   %Destroy.facet.loc28_13.1: %Destroy.type = facet_value constants.%tuple.type.1e2, (constants.%DestroyImpl.impl_witness.54c, constants.%custom_witness.b80ef6.6) [concrete = constants.%Destroy.facet.0f5]
// CHECK:STDOUT:   %.loc28_13.3: %Destroy.type = converted constants.%tuple.type.1e2, %Destroy.facet.loc28_13.1 [concrete = constants.%Destroy.facet.0f5]
// CHECK:STDOUT:   %Destroy.facet.loc28_13.2: %Destroy.type = facet_value constants.%tuple.type.1e2, (constants.%DestroyImpl.impl_witness.54c, constants.%custom_witness.b80ef6.6) [concrete = constants.%Destroy.facet.0f5]
// CHECK:STDOUT:   %.loc28_13.4: %Destroy.type = converted constants.%tuple.type.1e2, %Destroy.facet.loc28_13.2 [concrete = constants.%Destroy.facet.0f5]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%.loc28_13.2)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc22_9.1(%self.param: ref %empty_struct_type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc22_9.2(%self.param: ref %HasNonTrivialDestruction) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc22_9.3(%self.param: ref %HasTrivialDestruction) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc22_9.4(%self.param: ref %tuple.type.aad) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %int_1: Core.IntLiteral = int_value 1 [concrete = constants.%int_1]
// CHECK:STDOUT:   %tuple.elem1: ref %HasTrivialDestruction = tuple_access %self.param, element1
// CHECK:STDOUT:   %int_0: Core.IntLiteral = int_value 0 [concrete = constants.%int_0]
// CHECK:STDOUT:   %tuple.elem0: ref %HasNonTrivialDestruction = tuple_access %self.param, element0
// CHECK:STDOUT:   %Destroy.facet.loc22_9.1: %Destroy.type = facet_value constants.%HasNonTrivialDestruction, (constants.%DestroyImpl.impl_witness.9ad, constants.%custom_witness.b80ef6.2) [concrete = constants.%Destroy.facet.366]
// CHECK:STDOUT:   %.loc22_9.1: %Destroy.type = converted constants.%HasNonTrivialDestruction, %Destroy.facet.loc22_9.1 [concrete = constants.%Destroy.facet.366]
// CHECK:STDOUT:   %Destroy.facet.loc22_9.2: %Destroy.type = facet_value constants.%HasNonTrivialDestruction, (constants.%DestroyImpl.impl_witness.9ad, constants.%custom_witness.b80ef6.2) [concrete = constants.%Destroy.facet.366]
// CHECK:STDOUT:   %.loc22_9.2: %Destroy.type = converted constants.%HasNonTrivialDestruction, %Destroy.facet.loc22_9.2 [concrete = constants.%Destroy.facet.366]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%tuple.elem0)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc22_9.5(%self.param: ref %AlsoHasNonTrivialDestruction) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc22_9.6(%self.param: ref %tuple.type.1e2) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %int_1: Core.IntLiteral = int_value 1 [concrete = constants.%int_1]
// CHECK:STDOUT:   %tuple.elem1: ref %AlsoHasNonTrivialDestruction = tuple_access %self.param, element1
// CHECK:STDOUT:   %Destroy.facet.loc22_9.1: %Destroy.type = facet_value constants.%AlsoHasNonTrivialDestruction, (constants.%DestroyImpl.impl_witness.823, constants.%custom_witness.b80ef6.5) [concrete = constants.%Destroy.facet.63e]
// CHECK:STDOUT:   %.loc22_9.1: %Destroy.type = converted constants.%AlsoHasNonTrivialDestruction, %Destroy.facet.loc22_9.1 [concrete = constants.%Destroy.facet.63e]
// CHECK:STDOUT:   %Destroy.facet.loc22_9.2: %Destroy.type = facet_value constants.%AlsoHasNonTrivialDestruction, (constants.%DestroyImpl.impl_witness.823, constants.%custom_witness.b80ef6.5) [concrete = constants.%Destroy.facet.63e]
// CHECK:STDOUT:   %.loc22_9.2: %Destroy.type = converted constants.%AlsoHasNonTrivialDestruction, %Destroy.facet.loc22_9.2 [concrete = constants.%Destroy.facet.63e]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call.loc22_9.1: init %empty_tuple.type = call %StaticDestroy.specific_fn.1(%tuple.elem1)
// CHECK:STDOUT:   %int_0: Core.IntLiteral = int_value 0 [concrete = constants.%int_0]
// CHECK:STDOUT:   %tuple.elem0: ref %tuple.type.aad = tuple_access %self.param, element0
// CHECK:STDOUT:   %Destroy.facet.loc22_9.3: %Destroy.type = facet_value constants.%tuple.type.aad, (constants.%DestroyImpl.impl_witness.0cf, constants.%custom_witness.b80ef6.4) [concrete = constants.%Destroy.facet.c99]
// CHECK:STDOUT:   %.loc22_9.3: %Destroy.type = converted constants.%tuple.type.aad, %Destroy.facet.loc22_9.3 [concrete = constants.%Destroy.facet.c99]
// CHECK:STDOUT:   %Destroy.facet.loc22_9.4: %Destroy.type = facet_value constants.%tuple.type.aad, (constants.%DestroyImpl.impl_witness.0cf, constants.%custom_witness.b80ef6.4) [concrete = constants.%Destroy.facet.c99]
// CHECK:STDOUT:   %.loc22_9.4: %Destroy.type = converted constants.%tuple.type.aad, %Destroy.facet.loc22_9.4 [concrete = constants.%Destroy.facet.c99]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call.loc22_9.2: init %empty_tuple.type = call %StaticDestroy.specific_fn.2(%tuple.elem0)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
