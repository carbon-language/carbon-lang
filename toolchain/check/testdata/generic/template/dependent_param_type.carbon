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
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %pattern_type.9a5: type = pattern_type type [concrete]
// CHECK:STDOUT:   %.5372ba.1: type = splice_inst @Box.%.loc21_33.4 [template]
// CHECK:STDOUT:   %Box.type: type = parameterized_class_name_type @Box [concrete]
// CHECK:STDOUT:   %Box.generic: %Box.type = struct_value () [concrete]
// CHECK:STDOUT:   %.5372ba.3: type = splice_inst @BoxCall.%.loc22_42.4 [template]
// CHECK:STDOUT:   %BoxCall.type: type = parameterized_class_name_type @BoxCall [concrete]
// CHECK:STDOUT:   %BoxCall.generic: %BoxCall.type = struct_value () [concrete]
// CHECK:STDOUT:   %Trigger.type: type = fn_type @Trigger [concrete]
// CHECK:STDOUT:   %Trigger: %Trigger.type = struct_value () [concrete]
// CHECK:STDOUT:   %b.patt: %pattern_type.9a5 = value_binding_pattern b [concrete]
// CHECK:STDOUT:   %empty_struct: %empty_struct_type = struct_value () [concrete]
// CHECK:STDOUT:   %.739478.1: %.5372ba.1 = splice_inst <unexpected>.inst{{[0-9A-F]+}}.loc26_37 [template]
// CHECK:STDOUT:   %Box.ffc: type = class_type @Box, @Box(%Outer, %.739478.1) [template]
// CHECK:STDOUT:   %bc.patt: %pattern_type.9a5 = value_binding_pattern bc [concrete]
// CHECK:STDOUT:   %.739478.2: %.5372ba.3 = splice_inst <unexpected>.inst{{[0-9A-F]+}}.loc27_42 [template]
// CHECK:STDOUT:   %BoxCall.190: type = class_type @BoxCall, @BoxCall(%Outer, %.739478.2) [template]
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
// CHECK:STDOUT:   %.loc26_37: %.5372ba.1 = splice_inst <unexpected>.inst{{[0-9A-F]+}}.loc26_37 [template = constants.%.739478.1]
// CHECK:STDOUT:   %Box: type = class_type @Box, @Box(constants.%Outer, constants.%.739478.1) [template = constants.%Box.ffc]
// CHECK:STDOUT:   %.loc26_17: type = type_literal type [concrete = type]
// CHECK:STDOUT:   %b: type = wrapper_binding b, %Box
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %b.patt: %pattern_type.9a5 = value_binding_pattern b [concrete = constants.%b.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %BoxCall.ref: %BoxCall.type = name_ref BoxCall, file.%BoxCall.decl [concrete = constants.%BoxCall.generic]
// CHECK:STDOUT:   %Outer.ref.loc27: type = name_ref Outer, file.%Outer.decl [concrete = constants.%Outer]
// CHECK:STDOUT:   %.loc27_41: %empty_struct_type = struct_literal () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc27_42: %.5372ba.3 = splice_inst <unexpected>.inst{{[0-9A-F]+}}.loc27_42 [template = constants.%.739478.2]
// CHECK:STDOUT:   %BoxCall: type = class_type @BoxCall, @BoxCall(constants.%Outer, constants.%.739478.2) [template = constants.%BoxCall.190]
// CHECK:STDOUT:   %.loc27_18: type = type_literal type [concrete = type]
// CHECK:STDOUT:   %bc: type = wrapper_binding bc, %BoxCall
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %bc.patt: %pattern_type.9a5 = value_binding_pattern bc [concrete = constants.%bc.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
