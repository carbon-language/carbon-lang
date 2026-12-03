// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/destroy.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/generic/template/dependent_param_type_convert.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/generic/template/dependent_param_type_convert.carbon

library "[[@TEST_NAME]]";

class Outer {}

class BoxAs(template T: type, N: Outer as T) {}

//@dump-sem-ir-begin
fn Trigger() {
  let unused b: type = BoxAs(type, {});
}
//@dump-sem-ir-end

// CHECK:STDOUT: --- dependent_param_type_convert.carbon = $dependent_param_type_convert
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %Outer: type = class_type @Outer [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %pattern_type.9a587c.1: type = pattern_type type [concrete]
// CHECK:STDOUT:   %BoxAs.type: type = parameterized_class_name_type @BoxAs [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %BoxAs.generic: %BoxAs.type = struct_value () [concrete]
// CHECK:STDOUT:   %Trigger.type: type = fn_type @Trigger [concrete]
// CHECK:STDOUT:   %Trigger: %Trigger.type = struct_value () [concrete]
// CHECK:STDOUT:   %b.patt: %pattern_type.9a587c.1 = value_binding_pattern b [concrete]
// CHECK:STDOUT:   %empty_struct: %empty_struct_type = struct_value () [concrete]
// CHECK:STDOUT:   %Outer.val: %Outer = struct_value () [concrete]
// CHECK:STDOUT:   %.b7f: ref %Outer = temporary invalid, %Outer.val [concrete]
// CHECK:STDOUT:   %BoxAs.5ae: type = class_type @BoxAs, @BoxAs(type, %Outer.val) [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %T.09f: %SubobjectDestroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.type.dea: type = fn_type @T.as_type.as.DestroyImpl.impl.Op, @T.as_type.as.DestroyImpl.impl(%T.09f) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.6e5: %T.as_type.as.DestroyImpl.impl.Op.type.dea = struct_value () [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.2: type = fn_type @SubobjectDestroy.WithSelf.Op.loc21_38.2 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.2: %SubobjectDestroy.WithSelf.Op.type.6870fd.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.2: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.2), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.5bd: %SubobjectDestroy.type = facet_value %Outer, (%custom_witness.b80ef6.2) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.e99: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.5bd) [concrete]
// CHECK:STDOUT:   %Destroy.facet: %Destroy.type = facet_value %Outer, (%DestroyImpl.impl_witness.e99, %custom_witness.b80ef6.2) [concrete]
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
// CHECK:STDOUT:   %BoxAs.ref: %BoxAs.type = name_ref BoxAs, file.%BoxAs.decl [concrete = constants.%BoxAs.generic]
// CHECK:STDOUT:   %.loc21_30: type = type_literal type [concrete = type]
// CHECK:STDOUT:   %.loc21_37: %empty_struct_type = struct_literal () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc21_38.1: ref %Outer = temporary_storage
// CHECK:STDOUT:   %.loc21_38.2: init %Outer to %.loc21_38.1 = class_init () [concrete = constants.%Outer.val]
// CHECK:STDOUT:   %.loc21_38.3: init %Outer = converted constants.%empty_struct, %.loc21_38.2 [concrete = constants.%Outer.val]
// CHECK:STDOUT:   %.loc21_38.4: ref %Outer = temporary %.loc21_38.1, %.loc21_38.3 [concrete = constants.%.b7f]
// CHECK:STDOUT:   %.loc21_38.5: %Outer = acquire_value %.loc21_38.4 [concrete = constants.%Outer.val]
// CHECK:STDOUT:   %BoxAs: type = class_type @BoxAs, @BoxAs(type, constants.%Outer.val) [concrete = constants.%BoxAs.5ae]
// CHECK:STDOUT:   %.loc21_17: type = type_literal type [concrete = type]
// CHECK:STDOUT:   %b: type = wrapper_binding b, %BoxAs
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %b.patt: %pattern_type.9a587c.1 = value_binding_pattern b [concrete = constants.%b.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Destroy.facet.loc21_38.1: %Destroy.type = facet_value constants.%Outer, (constants.%DestroyImpl.impl_witness.e99, constants.%custom_witness.b80ef6.2) [concrete = constants.%Destroy.facet]
// CHECK:STDOUT:   %.loc21_38.6: %Destroy.type = converted constants.%Outer, %Destroy.facet.loc21_38.1 [concrete = constants.%Destroy.facet]
// CHECK:STDOUT:   %Destroy.facet.loc21_38.2: %Destroy.type = facet_value constants.%Outer, (constants.%DestroyImpl.impl_witness.e99, constants.%custom_witness.b80ef6.2) [concrete = constants.%Destroy.facet]
// CHECK:STDOUT:   %.loc21_38.7: %Destroy.type = converted constants.%Outer, %Destroy.facet.loc21_38.2 [concrete = constants.%Destroy.facet]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call: init %empty_tuple.type = call %SelfDestruct.specific_fn(%.loc21_38.4)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc21_38.1(%self.param: ref %empty_struct_type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc21_38.2(%self.param: ref %Outer) = "no_op";
// CHECK:STDOUT:
