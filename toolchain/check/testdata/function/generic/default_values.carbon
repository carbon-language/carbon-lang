// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/convert.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/function/generic/default_values.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/function/generic/default_values.carbon

// --- generic_fn_specific_param.carbon
library "[[@TEST_NAME]]";

interface Z {}

class D { adapt {}; }

class E { adapt {}; }
impl E as Z {}

class C(T: Z) {
  var d: D;
}

//@dump-sem-ir-begin
fn Make(generic T: Z, unused t: T, d: D = {} as D) -> C(T) {
  return {.d = d} as C(T);
}

fn G() {
  let _: C(E) = Make(E, {} as E);
}
//@dump-sem-ir-end


// CHECK:STDOUT: --- generic_fn_specific_param.carbon = $generic_fn_specific_param
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %Z.type: type = facet_type <@Z> [concrete]
// CHECK:STDOUT:   %D: type = class_type @D [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %empty_struct: %empty_struct_type = struct_value () [concrete]
// CHECK:STDOUT:   %complete_type.357: <witness> = complete_type_witness %empty_struct_type [concrete]
// CHECK:STDOUT:   %E: type = class_type @E [concrete]
// CHECK:STDOUT:   %Z.impl_witness: <witness> = impl_witness @E.as.Z.impl.%Z.impl_witness_table [concrete]
// CHECK:STDOUT:   %Z.facet: %Z.type = facet_value %E, (%Z.impl_witness) [concrete]
// CHECK:STDOUT:   %.Self.frozen: type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.a3a: type = pattern_type %Z.type [concrete]
// CHECK:STDOUT:   %T.patt.ca2: %pattern_type.a3a = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.777: %Z.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %C.type: type = parameterized_class_name_type @C [concrete]
// CHECK:STDOUT:   %C.generic: %C.type = struct_value () [concrete]
// CHECK:STDOUT:   %C.e79: type = class_type @C, @C(%T.777) [symbolic]
// CHECK:STDOUT:   %pattern_type.d8d: type = pattern_type %D [concrete]
// CHECK:STDOUT:   %struct_type.d.67c: type = struct_type {.d: %D} [concrete]
// CHECK:STDOUT:   %complete_type.e41: <witness> = complete_type_witness %struct_type.d.67c [concrete]
// CHECK:STDOUT:   %T.as_type.04c: type = facet_access_type %T.777 [symbolic]
// CHECK:STDOUT:   %pattern_type.217: type = pattern_type %T.as_type.04c [symbolic]
// CHECK:STDOUT:   %t.param_patt.805: %pattern_type.217 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %t.patt.129: %pattern_type.217 = wrapper_binding_pattern t, %t.param_patt.805 [symbolic]
// CHECK:STDOUT:   %d.param_patt: %pattern_type.d8d = value_param_pattern [concrete]
// CHECK:STDOUT:   %d.patt: %pattern_type.d8d = wrapper_binding_pattern d, %d.param_patt [concrete]
// CHECK:STDOUT:   %D.val: %D = struct_value () [concrete]
// CHECK:STDOUT:   %.ec6: %pattern_type.d8d = default_value_pattern %d.patt, %D.val [concrete]
// CHECK:STDOUT:   %.6fd: Core.Form = init_form %C.e79 [symbolic]
// CHECK:STDOUT:   %pattern_type.4bc: type = pattern_type %C.e79 [symbolic]
// CHECK:STDOUT:   %return.param_patt.aab: %pattern_type.4bc = out_param_pattern [symbolic]
// CHECK:STDOUT:   %return.patt.dc6: %pattern_type.4bc = return_slot_pattern %return.param_patt.aab, %C.e79 [symbolic]
// CHECK:STDOUT:   %Make.type: type = fn_type @Make [concrete]
// CHECK:STDOUT:   %Make: %Make.type = struct_value () [concrete]
// CHECK:STDOUT:   %require_complete.fed: <witness> = require_complete_type %T.as_type.04c [symbolic]
// CHECK:STDOUT:   %require_complete.0b0: <witness> = require_complete_type %C.e79 [symbolic]
// CHECK:STDOUT:   %C.val.28f: %C.e79 = struct_value (%D.val) [symbolic]
// CHECK:STDOUT:   %G.type: type = fn_type @G [concrete]
// CHECK:STDOUT:   %G: %G.type = struct_value () [concrete]
// CHECK:STDOUT:   %C.970: type = class_type @C, @C(%Z.facet) [concrete]
// CHECK:STDOUT:   %pattern_type.a44: type = pattern_type %C.970 [concrete]
// CHECK:STDOUT:   %_.patt: %pattern_type.a44 = value_binding_pattern _ [concrete]
// CHECK:STDOUT:   %E.val: %E = struct_value () [concrete]
// CHECK:STDOUT:   %pattern_type.849: type = pattern_type %E [concrete]
// CHECK:STDOUT:   %t.param_patt.307: %pattern_type.849 = value_param_pattern [concrete]
// CHECK:STDOUT:   %t.patt.404: %pattern_type.849 = wrapper_binding_pattern t, %t.param_patt.307 [concrete]
// CHECK:STDOUT:   %.e4d: Core.Form = init_form %C.970 [concrete]
// CHECK:STDOUT:   %return.param_patt.01a: %pattern_type.a44 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.416: %pattern_type.a44 = return_slot_pattern %return.param_patt.01a, %C.970 [concrete]
// CHECK:STDOUT:   %Make.specific_fn: <specific function> = specific_function %Make, @Make(%Z.facet) [concrete]
// CHECK:STDOUT:   %C.val.acc: %C.970 = struct_value (%D.val) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   %Make.decl: %Make.type = fn_decl @Make [concrete = constants.%Make] {
// CHECK:STDOUT:     %T.patt.loc15_18.1: %pattern_type.a3a = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc15_18.2 (constants.%T.patt.ca2)]
// CHECK:STDOUT:     %t.param_patt.loc15_31.1: @Make.%pattern_type.loc15_31 (%pattern_type.217) = value_param_pattern [symbolic = %t.param_patt.loc15_31.2 (constants.%t.param_patt.805)]
// CHECK:STDOUT:     %t.patt.loc15_31.1: @Make.%pattern_type.loc15_31 (%pattern_type.217) = wrapper_binding_pattern t, %t.param_patt.loc15_31.1 [symbolic = %t.patt.loc15_31.2 (constants.%t.patt.129)]
// CHECK:STDOUT:     %d.param_patt: %pattern_type.d8d = value_param_pattern [concrete = constants.%d.param_patt]
// CHECK:STDOUT:     %d.patt: %pattern_type.d8d = wrapper_binding_pattern d, %d.param_patt [concrete = constants.%d.patt]
// CHECK:STDOUT:     %.loc15_41: %pattern_type.d8d = default_value_pattern %d.patt, %.loc15_46.2 [concrete = constants.%.ec6]
// CHECK:STDOUT:     %return.param_patt.loc15_58.1: @Make.%pattern_type.loc15_58 (%pattern_type.4bc) = out_param_pattern [symbolic = %return.param_patt.loc15_58.2 (constants.%return.param_patt.aab)]
// CHECK:STDOUT:     %return.patt.loc15_52.1: @Make.%pattern_type.loc15_58 (%pattern_type.4bc) = return_slot_pattern %return.param_patt.loc15_58.1, %C.loc15_58.2 [symbolic = %return.patt.loc15_52.2 (constants.%return.patt.dc6)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %.loc15_44: %empty_struct_type = struct_literal () [concrete = constants.%empty_struct]
// CHECK:STDOUT:     %D.ref.loc15_49: type = name_ref D, file.%D.decl [concrete = constants.%D]
// CHECK:STDOUT:     %empty_struct: %empty_struct_type = struct_value () [concrete = constants.%empty_struct]
// CHECK:STDOUT:     %.loc15_46.1: %D = as_compatible %empty_struct [concrete = constants.%D.val]
// CHECK:STDOUT:     %.loc15_46.2: %D = converted %.loc15_44, %.loc15_46.1 [concrete = constants.%D.val]
// CHECK:STDOUT:     %C.ref.loc15: %C.type = name_ref C, file.%C.decl [concrete = constants.%C.generic]
// CHECK:STDOUT:     %T.ref.loc15_57: %Z.type = name_ref T, %T.loc15_18.2 [symbolic = %T.loc15_18.1 (constants.%T.777)]
// CHECK:STDOUT:     %C.loc15_58.2: type = class_type @C, @C(constants.%T.777) [symbolic = %C.loc15_58.1 (constants.%C.e79)]
// CHECK:STDOUT:     %.loc15_58.3: Core.Form = init_form %C.loc15_58.2 [symbolic = %.loc15_58.2 (constants.%.6fd)]
// CHECK:STDOUT:     %.loc15_20: type = splice_block %Z.ref [concrete = constants.%Z.type] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %Z.ref: type = name_ref Z, file.%Z.decl [concrete = constants.%Z.type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc15_18.2: %Z.type = symbolic_binding T, 0 [symbolic = %T.loc15_18.1 (constants.%T.777)]
// CHECK:STDOUT:     %t.param: @Make.%T.as_type.loc15_33.1 (%T.as_type.04c) = value_param call_param0
// CHECK:STDOUT:     %.loc15_33.1: type = splice_block %.loc15_33.2 [symbolic = %T.as_type.loc15_33.1 (constants.%T.as_type.04c)] {
// CHECK:STDOUT:       %T.ref.loc15_33: %Z.type = name_ref T, %T.loc15_18.2 [symbolic = %T.loc15_18.1 (constants.%T.777)]
// CHECK:STDOUT:       %T.as_type.loc15_33.2: type = facet_access_type %T.ref.loc15_33 [symbolic = %T.as_type.loc15_33.1 (constants.%T.as_type.04c)]
// CHECK:STDOUT:       %.loc15_33.2: type = converted %T.ref.loc15_33, %T.as_type.loc15_33.2 [symbolic = %T.as_type.loc15_33.1 (constants.%T.as_type.04c)]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %t: @Make.%T.as_type.loc15_33.1 (%T.as_type.04c) = wrapper_binding t, %t.param
// CHECK:STDOUT:     %d.param: %D = value_param call_param1
// CHECK:STDOUT:     %D.ref.loc15_39: type = name_ref D, file.%D.decl [concrete = constants.%D]
// CHECK:STDOUT:     %d: %D = wrapper_binding d, %d.param
// CHECK:STDOUT:     %return.param: ref @Make.%C.loc15_58.1 (%C.e79) = out_param call_param2
// CHECK:STDOUT:     %return: ref @Make.%C.loc15_58.1 (%C.e79) = return_slot %return.param
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %G.decl: %G.type = fn_decl @G [concrete = constants.%G] {} {}
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @Make(%T.loc15_18.2: %Z.type) {
// CHECK:STDOUT:   %T.patt.loc15_18.2: %pattern_type.a3a = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc15_18.2 (constants.%T.patt.ca2)]
// CHECK:STDOUT:   %T.loc15_18.1: %Z.type = symbolic_binding T, 0 [symbolic = %T.loc15_18.1 (constants.%T.777)]
// CHECK:STDOUT:   %T.as_type.loc15_33.1: type = facet_access_type %T.loc15_18.1 [symbolic = %T.as_type.loc15_33.1 (constants.%T.as_type.04c)]
// CHECK:STDOUT:   %pattern_type.loc15_31: type = pattern_type %T.as_type.loc15_33.1 [symbolic = %pattern_type.loc15_31 (constants.%pattern_type.217)]
// CHECK:STDOUT:   %t.param_patt.loc15_31.2: @Make.%pattern_type.loc15_31 (%pattern_type.217) = value_param_pattern [symbolic = %t.param_patt.loc15_31.2 (constants.%t.param_patt.805)]
// CHECK:STDOUT:   %t.patt.loc15_31.2: @Make.%pattern_type.loc15_31 (%pattern_type.217) = wrapper_binding_pattern t, %t.param_patt.loc15_31.2 [symbolic = %t.patt.loc15_31.2 (constants.%t.patt.129)]
// CHECK:STDOUT:   %C.loc15_58.1: type = class_type @C, @C(%T.loc15_18.1) [symbolic = %C.loc15_58.1 (constants.%C.e79)]
// CHECK:STDOUT:   %.loc15_58.2: Core.Form = init_form %C.loc15_58.1 [symbolic = %.loc15_58.2 (constants.%.6fd)]
// CHECK:STDOUT:   %pattern_type.loc15_58: type = pattern_type %C.loc15_58.1 [symbolic = %pattern_type.loc15_58 (constants.%pattern_type.4bc)]
// CHECK:STDOUT:   %return.param_patt.loc15_58.2: @Make.%pattern_type.loc15_58 (%pattern_type.4bc) = out_param_pattern [symbolic = %return.param_patt.loc15_58.2 (constants.%return.param_patt.aab)]
// CHECK:STDOUT:   %return.patt.loc15_52.2: @Make.%pattern_type.loc15_58 (%pattern_type.4bc) = return_slot_pattern %return.param_patt.loc15_58.2, %C.loc15_58.1 [symbolic = %return.patt.loc15_52.2 (constants.%return.patt.dc6)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc15_31: <witness> = require_complete_type %T.as_type.loc15_33.1 [symbolic = %require_complete.loc15_31 (constants.%require_complete.fed)]
// CHECK:STDOUT:   %require_complete.loc15_52: <witness> = require_complete_type %C.loc15_58.1 [symbolic = %require_complete.loc15_52 (constants.%require_complete.0b0)]
// CHECK:STDOUT:   %C.val: @Make.%C.loc15_58.1 (%C.e79) = struct_value (constants.%D.val) [symbolic = %C.val (constants.%C.val.28f)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%t.param: @Make.%T.as_type.loc15_33.1 (%T.as_type.04c), %d.param: %D) -> out %return.param: @Make.%C.loc15_58.1 (%C.e79) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %d.ref: %D = name_ref d, %d
// CHECK:STDOUT:     %.loc16_17.1: %struct_type.d.67c = struct_literal (%d.ref)
// CHECK:STDOUT:     %C.ref.loc16: %C.type = name_ref C, file.%C.decl [concrete = constants.%C.generic]
// CHECK:STDOUT:     %T.ref.loc16: %Z.type = name_ref T, %T.loc15_18.2 [symbolic = %T.loc15_18.1 (constants.%T.777)]
// CHECK:STDOUT:     %C.loc16: type = class_type @C, @C(constants.%T.777) [symbolic = %C.loc15_58.1 (constants.%C.e79)]
// CHECK:STDOUT:     %.loc16_17.2: %empty_struct_type = as_compatible %d.ref
// CHECK:STDOUT:     %.loc15_58.1: ref @Make.%C.loc15_58.1 (%C.e79) = splice_block %return.param {}
// CHECK:STDOUT:     %.loc16_17.3: ref %D = class_element_access %.loc15_58.1, element0
// CHECK:STDOUT:     %.loc16_17.4: ref %empty_struct_type = as_compatible %.loc16_17.3
// CHECK:STDOUT:     %.loc16_17.5: init %empty_struct_type to %.loc16_17.4 = struct_init () [concrete = constants.%empty_struct]
// CHECK:STDOUT:     %.loc16_17.6: init %D = as_compatible %.loc16_17.5 [concrete = constants.%D.val]
// CHECK:STDOUT:     %.loc16_17.7: init %D = converted %d.ref, %.loc16_17.6 [concrete = constants.%D.val]
// CHECK:STDOUT:     %.loc16_17.8: init %D to %.loc16_17.3 = in_place_init %.loc16_17.7 [concrete = constants.%D.val]
// CHECK:STDOUT:     %.loc16_17.9: init @Make.%C.loc15_58.1 (%C.e79) to %.loc15_58.1 = class_init (%.loc16_17.8) [symbolic = %C.val (constants.%C.val.28f)]
// CHECK:STDOUT:     %.loc16_19: init @Make.%C.loc15_58.1 (%C.e79) = converted %.loc16_17.1, %.loc16_17.9 [symbolic = %C.val (constants.%C.val.28f)]
// CHECK:STDOUT:     return %.loc16_19 to %return.param
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @G() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Make.ref: %Make.type = name_ref Make, file.%Make.decl [concrete = constants.%Make]
// CHECK:STDOUT:   %E.ref.loc20_22: type = name_ref E, file.%E.decl [concrete = constants.%E]
// CHECK:STDOUT:   %.loc20_26: %empty_struct_type = struct_literal () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %E.ref.loc20_31: type = name_ref E, file.%E.decl [concrete = constants.%E]
// CHECK:STDOUT:   %empty_struct: %empty_struct_type = struct_value () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc20_28.1: %E = as_compatible %empty_struct [concrete = constants.%E.val]
// CHECK:STDOUT:   %.loc20_28.2: %E = converted %.loc20_26, %.loc20_28.1 [concrete = constants.%E.val]
// CHECK:STDOUT:   %Z.facet.loc20_32.1: %Z.type = facet_value %E.ref.loc20_22, (constants.%Z.impl_witness) [concrete = constants.%Z.facet]
// CHECK:STDOUT:   %.loc20_32.1: %Z.type = converted %E.ref.loc20_22, %Z.facet.loc20_32.1 [concrete = constants.%Z.facet]
// CHECK:STDOUT:   %Z.facet.loc20_32.2: %Z.type = facet_value constants.%E, (constants.%Z.impl_witness) [concrete = constants.%Z.facet]
// CHECK:STDOUT:   %.loc20_32.2: %Z.type = converted constants.%E, %Z.facet.loc20_32.2 [concrete = constants.%Z.facet]
// CHECK:STDOUT:   %Z.facet.loc20_32.3: %Z.type = facet_value constants.%E, (constants.%Z.impl_witness) [concrete = constants.%Z.facet]
// CHECK:STDOUT:   %.loc20_32.3: %Z.type = converted constants.%E, %Z.facet.loc20_32.3 [concrete = constants.%Z.facet]
// CHECK:STDOUT:   %Make.specific_fn: <specific function> = specific_function %Make.ref, @Make(constants.%Z.facet) [concrete = constants.%Make.specific_fn]
// CHECK:STDOUT:   %.loc20_32.4: ref %C.970 = temporary_storage
// CHECK:STDOUT:   %Make.call: init %C.970 to %.loc20_32.4 = call %Make.specific_fn(%.loc20_28.2, @Make.%.loc15_46.2)
// CHECK:STDOUT:   %.loc20_32.5: ref %C.970 = temporary %.loc20_32.4, %Make.call
// CHECK:STDOUT:   %.loc20_32.6: %C.970 = acquire_value %.loc20_32.5
// CHECK:STDOUT:   %.loc20_13.1: type = splice_block %C [concrete = constants.%C.970] {
// CHECK:STDOUT:     %C.ref: %C.type = name_ref C, file.%C.decl [concrete = constants.%C.generic]
// CHECK:STDOUT:     %E.ref.loc20_12: type = name_ref E, file.%E.decl [concrete = constants.%E]
// CHECK:STDOUT:     %Z.facet.loc20_13: %Z.type = facet_value %E.ref.loc20_12, (constants.%Z.impl_witness) [concrete = constants.%Z.facet]
// CHECK:STDOUT:     %.loc20_13.2: %Z.type = converted %E.ref.loc20_12, %Z.facet.loc20_13 [concrete = constants.%Z.facet]
// CHECK:STDOUT:     %C: type = class_type @C, @C(constants.%Z.facet) [concrete = constants.%C.970]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %_: %C.970 = wrapper_binding _, %.loc20_32.6
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %_.patt: %pattern_type.a44 = value_binding_pattern _ [concrete = constants.%_.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc20_32.1(%self.param: ref %empty_struct_type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc20_32.2(%self.param: ref %D) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc20_32.3(%self.param: ref %struct_type.d.67c) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc20_32.4(%self.param: ref %C.970) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Make(constants.%T.777) {
// CHECK:STDOUT:   %T.patt.loc15_18.2 => constants.%T.patt.ca2
// CHECK:STDOUT:   %T.loc15_18.1 => constants.%T.777
// CHECK:STDOUT:   %T.as_type.loc15_33.1 => constants.%T.as_type.04c
// CHECK:STDOUT:   %pattern_type.loc15_31 => constants.%pattern_type.217
// CHECK:STDOUT:   %t.param_patt.loc15_31.2 => constants.%t.param_patt.805
// CHECK:STDOUT:   %t.patt.loc15_31.2 => constants.%t.patt.129
// CHECK:STDOUT:   %C.loc15_58.1 => constants.%C.e79
// CHECK:STDOUT:   %.loc15_58.2 => constants.%.6fd
// CHECK:STDOUT:   %pattern_type.loc15_58 => constants.%pattern_type.4bc
// CHECK:STDOUT:   %return.param_patt.loc15_58.2 => constants.%return.param_patt.aab
// CHECK:STDOUT:   %return.patt.loc15_52.2 => constants.%return.patt.dc6
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Make(constants.%Z.facet) {
// CHECK:STDOUT:   %T.patt.loc15_18.2 => constants.%T.patt.ca2
// CHECK:STDOUT:   %T.loc15_18.1 => constants.%Z.facet
// CHECK:STDOUT:   %T.as_type.loc15_33.1 => constants.%E
// CHECK:STDOUT:   %pattern_type.loc15_31 => constants.%pattern_type.849
// CHECK:STDOUT:   %t.param_patt.loc15_31.2 => constants.%t.param_patt.307
// CHECK:STDOUT:   %t.patt.loc15_31.2 => constants.%t.patt.404
// CHECK:STDOUT:   %C.loc15_58.1 => constants.%C.970
// CHECK:STDOUT:   %.loc15_58.2 => constants.%.e4d
// CHECK:STDOUT:   %pattern_type.loc15_58 => constants.%pattern_type.a44
// CHECK:STDOUT:   %return.param_patt.loc15_58.2 => constants.%return.param_patt.01a
// CHECK:STDOUT:   %return.patt.loc15_52.2 => constants.%return.patt.416
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc15_31 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc15_52 => constants.%complete_type.e41
// CHECK:STDOUT:   %C.val => constants.%C.val.acc
// CHECK:STDOUT: }
// CHECK:STDOUT:
