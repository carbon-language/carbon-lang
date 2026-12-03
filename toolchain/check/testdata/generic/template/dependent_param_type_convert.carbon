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
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %pattern_type.9a5: type = pattern_type type [concrete]
// CHECK:STDOUT:   %BoxAs.type: type = parameterized_class_name_type @BoxAs [concrete]
// CHECK:STDOUT:   %BoxAs.generic: %BoxAs.type = struct_value () [concrete]
// CHECK:STDOUT:   %Trigger.type: type = fn_type @Trigger [concrete]
// CHECK:STDOUT:   %Trigger: %Trigger.type = struct_value () [concrete]
// CHECK:STDOUT:   %b.patt: %pattern_type.9a5 = value_binding_pattern b [concrete]
// CHECK:STDOUT:   %empty_struct: %empty_struct_type = struct_value () [concrete]
// CHECK:STDOUT:   %.7a2: type = splice_inst @BoxAs.%.loc17_40.1 [template]
// CHECK:STDOUT:   %.c8c138.2: <instruction> = convert_to_value_action %.7a2, type [template]
// CHECK:STDOUT:   %.5372ba.3: type = splice_inst %.c8c138.2 [template]
// CHECK:STDOUT:   %.739: %.5372ba.3 = splice_inst <unexpected>.inst{{[0-9A-F]+}}.loc21_38 [template]
// CHECK:STDOUT:   %BoxAs.4c0: type = class_type @BoxAs, @BoxAs(type, %.739) [template]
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
// CHECK:STDOUT:   %.loc21_38: %.5372ba.3 = splice_inst <unexpected>.inst{{[0-9A-F]+}}.loc21_38 [template = constants.%.739]
// CHECK:STDOUT:   %BoxAs: type = class_type @BoxAs, @BoxAs(type, constants.%.739) [template = constants.%BoxAs.4c0]
// CHECK:STDOUT:   %.loc21_17: type = type_literal type [concrete = type]
// CHECK:STDOUT:   %b: type = wrapper_binding b, %BoxAs
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %b.patt: %pattern_type.9a5 = value_binding_pattern b [concrete = constants.%b.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
