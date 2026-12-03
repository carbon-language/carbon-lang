// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/destroy.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/generic/template/dependent_param_type.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/generic/template/dependent_param_type.carbon

library "[[@TEST_NAME]]";

class Outer {
  class Type {}
}

class Wrap(T: type) {}

class Box(template T: type, N: T.Type) {}
class BoxCall(template T: type, N: Wrap(T)) {}

//@dump-sem-ir-begin
fn Trigger() {
  let unused b: type = Box(Outer, {});
  let unused bc: type = BoxCall(Outer, {});
}
//@dump-sem-ir-end

// CHECK:STDOUT: --- dependent_param_type.carbon = $dependent_param_type
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %Outer: type = class_type @Outer [concrete]
// CHECK:STDOUT:   %Type: type = class_type @Type [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %pattern_type.9a587c.1: type = pattern_type type [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %Box.type: type = parameterized_class_name_type @Box [concrete]
// CHECK:STDOUT:   %Box.generic: %Box.type = struct_value () [concrete]
// CHECK:STDOUT:   %BoxCall.type: type = parameterized_class_name_type @BoxCall [concrete]
// CHECK:STDOUT:   %BoxCall.generic: %BoxCall.type = struct_value () [concrete]
// CHECK:STDOUT:   %Trigger.type: type = fn_type @Trigger [concrete]
// CHECK:STDOUT:   %Trigger: %Trigger.type = struct_value () [concrete]
// CHECK:STDOUT:   %b.patt: %pattern_type.9a587c.1 = value_binding_pattern b [concrete]
// CHECK:STDOUT:   %empty_struct: %empty_struct_type = struct_value () [concrete]
// CHECK:STDOUT:   %Type.val: %Type = struct_value () [concrete]
// CHECK:STDOUT:   %.e75: ref %Type = temporary invalid, %Type.val [concrete]
// CHECK:STDOUT:   %Box.e56: type = class_type @Box, @Box(%Outer, %Type.val) [concrete]
// CHECK:STDOUT:   %bc.patt: %pattern_type.9a587c.1 = value_binding_pattern bc [concrete]
// CHECK:STDOUT:   %Wrap.6c699b.1: type = class_type @Wrap, @Wrap(%Outer) [concrete]
// CHECK:STDOUT:   %Wrap.val: %Wrap.6c699b.1 = struct_value () [concrete]
// CHECK:STDOUT:   %.991: ref %Wrap.6c699b.1 = temporary invalid, %Wrap.val [concrete]
// CHECK:STDOUT:   %BoxCall.45b: type = class_type @BoxCall, @BoxCall(%Outer, %Wrap.val) [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %T.09f: %SubobjectDestroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.type.dea: type = fn_type @T.as_type.as.DestroyImpl.impl.Op, @T.as_type.as.DestroyImpl.impl(%T.09f) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.6e5: %T.as_type.as.DestroyImpl.impl.Op.type.dea = struct_value () [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.2: type = fn_type @SubobjectDestroy.WithSelf.Op.loc27_42.2 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.2: %SubobjectDestroy.WithSelf.Op.type.6870fd.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.2: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.2), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.2da: %SubobjectDestroy.type = facet_value %Wrap.6c699b.1, (%custom_witness.b80ef6.2) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.a17: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.2da) [concrete]
// CHECK:STDOUT:   %Destroy.facet.4f4: %Destroy.type = facet_value %Wrap.6c699b.1, (%DestroyImpl.impl_witness.a17, %custom_witness.b80ef6.2) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.3: type = fn_type @SubobjectDestroy.WithSelf.Op.loc26 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.3: %SubobjectDestroy.WithSelf.Op.type.6870fd.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.3: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.3), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.670: %SubobjectDestroy.type = facet_value %Type, (%custom_witness.b80ef6.3) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.b82: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.670) [concrete]
// CHECK:STDOUT:   %Destroy.facet.24b: %Destroy.type = facet_value %Type, (%DestroyImpl.impl_witness.b82, %custom_witness.b80ef6.3) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core.import_ref.74d: @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op.type (%T.as_type.as.DestroyImpl.impl.Op.type.dea) = import_ref Core//prelude/parts/destroy, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op (constants.%T.as_type.as.DestroyImpl.impl.Op.6e5)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table = impl_witness_table (%Core.import_ref.74d), @T.as_type.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   %Trigger.decl: %Trigger.type = fn_decl @Trigger [concrete = constants.%Trigger] {} {}
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @Trigger() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Box.ref: %Box.type = name_ref Box, file.%Box.decl [concrete = constants.%Box.generic]
// CHECK:STDOUT:   %Outer.ref.loc26: type = name_ref Outer, file.%Outer.decl [concrete = constants.%Outer]
// CHECK:STDOUT:   %.loc26_36: %empty_struct_type = struct_literal () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc26_37.1: ref %Type = temporary_storage
// CHECK:STDOUT:   %.loc26_37.2: init %Type to %.loc26_37.1 = class_init () [concrete = constants.%Type.val]
// CHECK:STDOUT:   %.loc26_37.3: init %Type = converted constants.%empty_struct, %.loc26_37.2 [concrete = constants.%Type.val]
// CHECK:STDOUT:   %.loc26_37.4: ref %Type = temporary %.loc26_37.1, %.loc26_37.3 [concrete = constants.%.e75]
// CHECK:STDOUT:   %.loc26_37.5: %Type = acquire_value %.loc26_37.4 [concrete = constants.%Type.val]
// CHECK:STDOUT:   %Box: type = class_type @Box, @Box(constants.%Outer, constants.%Type.val) [concrete = constants.%Box.e56]
// CHECK:STDOUT:   %.loc26_17: type = type_literal type [concrete = type]
// CHECK:STDOUT:   %b: type = wrapper_binding b, %Box
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %b.patt: %pattern_type.9a587c.1 = value_binding_pattern b [concrete = constants.%b.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %BoxCall.ref: %BoxCall.type = name_ref BoxCall, file.%BoxCall.decl [concrete = constants.%BoxCall.generic]
// CHECK:STDOUT:   %Outer.ref.loc27: type = name_ref Outer, file.%Outer.decl [concrete = constants.%Outer]
// CHECK:STDOUT:   %.loc27_41: %empty_struct_type = struct_literal () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc27_42.1: ref %Wrap.6c699b.1 = temporary_storage
// CHECK:STDOUT:   %.loc27_42.2: init %Wrap.6c699b.1 to %.loc27_42.1 = class_init () [concrete = constants.%Wrap.val]
// CHECK:STDOUT:   %.loc27_42.3: init %Wrap.6c699b.1 = converted constants.%empty_struct, %.loc27_42.2 [concrete = constants.%Wrap.val]
// CHECK:STDOUT:   %.loc27_42.4: ref %Wrap.6c699b.1 = temporary %.loc27_42.1, %.loc27_42.3 [concrete = constants.%.991]
// CHECK:STDOUT:   %.loc27_42.5: %Wrap.6c699b.1 = acquire_value %.loc27_42.4 [concrete = constants.%Wrap.val]
// CHECK:STDOUT:   %BoxCall: type = class_type @BoxCall, @BoxCall(constants.%Outer, constants.%Wrap.val) [concrete = constants.%BoxCall.45b]
// CHECK:STDOUT:   %.loc27_18: type = type_literal type [concrete = type]
// CHECK:STDOUT:   %bc: type = wrapper_binding bc, %BoxCall
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %bc.patt: %pattern_type.9a587c.1 = value_binding_pattern bc [concrete = constants.%bc.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Destroy.facet.loc27_42.1: %Destroy.type = facet_value constants.%Wrap.6c699b.1, (constants.%DestroyImpl.impl_witness.a17, constants.%custom_witness.b80ef6.2) [concrete = constants.%Destroy.facet.4f4]
// CHECK:STDOUT:   %.loc27_42.6: %Destroy.type = converted constants.%Wrap.6c699b.1, %Destroy.facet.loc27_42.1 [concrete = constants.%Destroy.facet.4f4]
// CHECK:STDOUT:   %Destroy.facet.loc27_42.2: %Destroy.type = facet_value constants.%Wrap.6c699b.1, (constants.%DestroyImpl.impl_witness.a17, constants.%custom_witness.b80ef6.2) [concrete = constants.%Destroy.facet.4f4]
// CHECK:STDOUT:   %.loc27_42.7: %Destroy.type = converted constants.%Wrap.6c699b.1, %Destroy.facet.loc27_42.2 [concrete = constants.%Destroy.facet.4f4]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call.loc27: init %empty_tuple.type = call %SelfDestruct.specific_fn.1(%.loc27_42.4)
// CHECK:STDOUT:   %Destroy.facet.loc26_37.1: %Destroy.type = facet_value constants.%Type, (constants.%DestroyImpl.impl_witness.b82, constants.%custom_witness.b80ef6.3) [concrete = constants.%Destroy.facet.24b]
// CHECK:STDOUT:   %.loc26_37.6: %Destroy.type = converted constants.%Type, %Destroy.facet.loc26_37.1 [concrete = constants.%Destroy.facet.24b]
// CHECK:STDOUT:   %Destroy.facet.loc26_37.2: %Destroy.type = facet_value constants.%Type, (constants.%DestroyImpl.impl_witness.b82, constants.%custom_witness.b80ef6.3) [concrete = constants.%Destroy.facet.24b]
// CHECK:STDOUT:   %.loc26_37.7: %Destroy.type = converted constants.%Type, %Destroy.facet.loc26_37.2 [concrete = constants.%Destroy.facet.24b]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call.loc26: init %empty_tuple.type = call %SelfDestruct.specific_fn.2(%.loc26_37.4)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc27_42.1(%self.param: ref %empty_struct_type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc27_42.2(%self.param: ref %Wrap.6c699b.1) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc26(%self.param: ref %Type) = "no_op";
// CHECK:STDOUT:
