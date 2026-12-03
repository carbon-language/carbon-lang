// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/convert.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/generic/template/template_access_assoc_const.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/generic/template/template_access_assoc_const.carbon

library "[[@TEST_NAME]]";

//@dump-sem-ir-begin
interface I(template T: type, N: T.I1) {
    let I1: type;
}
//@dump-sem-ir-end

class C {
  alias I1 = type;
}
impl C as I(C, C) where .I1 = C {}

// CHECK:STDOUT: --- template_access_assoc_const.carbon = $template_access_assoc_const
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %.Self.frozen.e58: type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.9a5: type = pattern_type type [concrete]
// CHECK:STDOUT:   %T.patt: %pattern_type.9a5 = symbolic_binding_pattern T, 0, template [template]
// CHECK:STDOUT:   %T: type = symbolic_binding T, 0, template [template]
// CHECK:STDOUT:   %.c8bd56.1: type = type_of_inst @I.%.loc16_35.1 [template]
// CHECK:STDOUT:   %.af5dbc.1: %.c8bd56.1 = splice_inst @I.%.loc16_35.1 [template]
// CHECK:STDOUT:   %.5372ba.1: type = splice_inst @I.%.loc16_35.4 [template]
// CHECK:STDOUT:   %pattern_type.fcb8f3.1: type = pattern_type %.5372ba.1 [template]
// CHECK:STDOUT:   %N.patt.52ad3a.1: %pattern_type.fcb8f3.1 = symbolic_binding_pattern N, 1 [template]
// CHECK:STDOUT:   %N: %.5372ba.1 = symbolic_binding N, 1 [template]
// CHECK:STDOUT:   %.528: <instruction> = access_member_action %T, I1 [template]
// CHECK:STDOUT:   %.c8bd56.2: type = type_of_inst %.528 [template]
// CHECK:STDOUT:   %.af5dbc.2: %.c8bd56.2 = splice_inst %.528 [template]
// CHECK:STDOUT:   %.c8c: <instruction> = convert_to_value_action %.af5dbc.2, type [template]
// CHECK:STDOUT:   %.5372ba.2: type = splice_inst %.c8c [template]
// CHECK:STDOUT:   %pattern_type.fcb8f3.2: type = pattern_type %.5372ba.2 [template]
// CHECK:STDOUT:   %N.patt.52ad3a.2: %pattern_type.fcb8f3.2 = symbolic_binding_pattern N, 1 [template]
// CHECK:STDOUT:   %I.type.335: type = generic_interface_type @I [concrete]
// CHECK:STDOUT:   %I.generic: %I.type.335 = struct_value () [concrete]
// CHECK:STDOUT:   %I.type.87d: type = facet_type <@I, @I(%T, %N)> [template]
// CHECK:STDOUT:   %Self.7a3: %I.type.87d = symbolic_binding Self, 2 [template]
// CHECK:STDOUT:   %I.assoc_type.46e: type = assoc_entity_type @I, @I(%T, %N) [template]
// CHECK:STDOUT:   %assoc0.465: %I.assoc_type.46e = assoc_entity element0, @I.WithSelf.%I1 [template]
// CHECK:STDOUT:   %C: type = class_type @C [concrete]
// CHECK:STDOUT:   %inst.name_ref.426619.3: <instruction> = inst_value [concrete] {
// CHECK:STDOUT:     %I1.ref.a47d37.3: type = name_ref I1, @C.%I1 [concrete = type]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %inst.splice_block.426619.2: <instruction> = inst_value [concrete] {
// CHECK:STDOUT:     %.6e8acb.2: type = splice_block type [concrete = type] {}
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %N.patt.cb8: %pattern_type.9a5 = symbolic_binding_pattern N, 1 [symbolic]
// CHECK:STDOUT:   %I.type.51a: type = facet_type <@I, @I(%C, %C)> [concrete]
// CHECK:STDOUT:   %.Self.frozen.54d: %I.type.51a = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %Self.238: %I.type.51a = symbolic_binding Self, 2 [symbolic]
// CHECK:STDOUT:   %inst.name_ref.426619.4: <instruction> = inst_value [concrete] {
// CHECK:STDOUT:     %I1.ref.a47d37.4: type = name_ref I1, @C.%I1 [concrete = type]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %inst.splice_block.426619.3: <instruction> = inst_value [concrete] {
// CHECK:STDOUT:     %.6e8acb.3: type = splice_block type [concrete = type] {}
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %I.assoc_type.a2d: type = assoc_entity_type @I, @I(%C, %C) [concrete]
// CHECK:STDOUT:   %assoc0.5e0: %I.assoc_type.a2d = assoc_entity element0, @I.WithSelf.%I1 [concrete]
// CHECK:STDOUT:   %inst.name_ref.426619.5: <instruction> = inst_value [concrete] {
// CHECK:STDOUT:     %I1.ref.a47d37.5: type = name_ref I1, @C.%I1 [concrete = type]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %inst.splice_block.426619.4: <instruction> = inst_value [concrete] {
// CHECK:STDOUT:     %.6e8acb.4: type = splice_block type [concrete = type] {}
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %I.impl_witness: <witness> = impl_witness @C.as.I.impl.%I.impl_witness_table [concrete]
// CHECK:STDOUT:   %I.facet.b44: %I.type.51a = facet_value %C, (%I.impl_witness) [concrete]
// CHECK:STDOUT:   %inst.name_ref.426619.6: <instruction> = inst_value [concrete] {
// CHECK:STDOUT:     %I1.ref.a47d37.6: type = name_ref I1, @C.%I1 [concrete = type]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %inst.splice_block.426619.5: <instruction> = inst_value [concrete] {
// CHECK:STDOUT:     %.6e8acb.5: type = splice_block type [concrete = type] {}
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   %I.decl: %I.type.335 = interface_decl @I [concrete = constants.%I.generic] {
// CHECK:STDOUT:     %T.patt.loc16_23.1: %pattern_type.9a5 = symbolic_binding_pattern T, 0, template [template = %T.patt.loc16_23.2 (constants.%T.patt)]
// CHECK:STDOUT:     %N.patt.loc16_32.1: @I.%pattern_type (%pattern_type.fcb8f3.1) = symbolic_binding_pattern N, 1 [template = %N.patt.loc16_32.2 (constants.%N.patt.52ad3a.1)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %.loc16_25.1: type = splice_block %.loc16_25.2 [concrete = type] {
// CHECK:STDOUT:       %.Self.frozen.loc16_23: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.e58]
// CHECK:STDOUT:       %.loc16_25.2: type = type_literal type [concrete = type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc16_23.2: type = symbolic_binding T, 0, template [template = %T.loc16_23.1 (constants.%T)]
// CHECK:STDOUT:     %.loc16_35.6: type = splice_block %.loc16_35.9 [template = %.loc16_35.5 (constants.%.5372ba.1)] {
// CHECK:STDOUT:       %.Self.frozen.loc16_32: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.e58]
// CHECK:STDOUT:       %T.ref: type = name_ref T, %T.loc16_23.2 [template = %T.loc16_23.1 (constants.%T)]
// CHECK:STDOUT:       %.loc16_35.7: type = type_of_inst %.loc16_35.1 [template = %.loc16_35.2 (constants.%.c8bd56.1)]
// CHECK:STDOUT:       %.loc16_35.8: @I.%.loc16_35.2 (%.c8bd56.1) = splice_inst %.loc16_35.1 [template = %.loc16_35.3 (constants.%.af5dbc.1)]
// CHECK:STDOUT:       %.loc16_35.9: type = splice_inst %.loc16_35.4 [template = %.loc16_35.5 (constants.%.5372ba.1)]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %N.loc16_32.2: @I.%.loc16_35.5 (%.5372ba.1) = symbolic_binding N, 1 [template = %N.loc16_32.1 (constants.%N)]
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic interface @I(%T.loc16_23.2: type, %N.loc16_32.2: @I.%.loc16_35.5 (%.5372ba.1)) {
// CHECK:STDOUT:   %T.patt.loc16_23.2: %pattern_type.9a5 = symbolic_binding_pattern T, 0, template [template = %T.patt.loc16_23.2 (constants.%T.patt)]
// CHECK:STDOUT:   %T.loc16_23.1: type = symbolic_binding T, 0, template [template = %T.loc16_23.1 (constants.%T)]
// CHECK:STDOUT:   %.loc16_35.1: <instruction> = access_member_action %T.ref, I1 [template]
// CHECK:STDOUT:   %.loc16_35.2: type = type_of_inst %.loc16_35.1 [template = %.loc16_35.2 (constants.%.c8bd56.1)]
// CHECK:STDOUT:   %.loc16_35.3: @I.%.loc16_35.2 (%.c8bd56.1) = splice_inst %.loc16_35.1 [template = %.loc16_35.3 (constants.%.af5dbc.1)]
// CHECK:STDOUT:   %.loc16_35.4: <instruction> = convert_to_value_action %.loc16_35.8, type [template]
// CHECK:STDOUT:   %.loc16_35.5: type = splice_inst %.loc16_35.4 [template = %.loc16_35.5 (constants.%.5372ba.1)]
// CHECK:STDOUT:   %pattern_type: type = pattern_type %.loc16_35.5 [template = %pattern_type (constants.%pattern_type.fcb8f3.1)]
// CHECK:STDOUT:   %N.patt.loc16_32.2: @I.%pattern_type (%pattern_type.fcb8f3.1) = symbolic_binding_pattern N, 1 [template = %N.patt.loc16_32.2 (constants.%N.patt.52ad3a.1)]
// CHECK:STDOUT:   %N.loc16_32.1: @I.%.loc16_35.5 (%.5372ba.1) = symbolic_binding N, 1 [template = %N.loc16_32.1 (constants.%N)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %I.type: type = facet_type <@I, @I(%T.loc16_23.1, %N.loc16_32.1)> [template = %I.type (constants.%I.type.87d)]
// CHECK:STDOUT:   %Self.loc16_40.2: @I.%I.type (%I.type.87d) = symbolic_binding Self, 2 [template = %Self.loc16_40.2 (constants.%Self.7a3)]
// CHECK:STDOUT:
// CHECK:STDOUT:   interface {
// CHECK:STDOUT:     %Self.loc16_40.1: @I.%I.type (%I.type.87d) = symbolic_binding Self, 2 [template = %Self.loc16_40.2 (constants.%Self.7a3)]
// CHECK:STDOUT:     %I.WithSelf.decl = interface_with_self_decl @I [concrete]
// CHECK:STDOUT:
// CHECK:STDOUT:   !with Self:
// CHECK:STDOUT:     %I1: type = assoc_const_decl @I1 [concrete] {
// CHECK:STDOUT:       %assoc0: @I.WithSelf.%I.assoc_type (%I.assoc_type.46e) = assoc_entity element0, @I.WithSelf.%I1 [template = @I.WithSelf.%assoc0 (constants.%assoc0.465)]
// CHECK:STDOUT:     }
// CHECK:STDOUT:
// CHECK:STDOUT:   !members:
// CHECK:STDOUT:     .Self = %Self.loc16_40.1
// CHECK:STDOUT:     .I1 = @I1.%assoc0
// CHECK:STDOUT:     witness = (@I.WithSelf.%I1)
// CHECK:STDOUT:
// CHECK:STDOUT:   !requires:
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I(constants.%T, constants.%N) {
// CHECK:STDOUT:   %T.patt.loc16_23.2 => constants.%T.patt
// CHECK:STDOUT:   %T.loc16_23.1 => constants.%T
// CHECK:STDOUT:   %.loc16_35.1 => constants.%.528
// CHECK:STDOUT:   %.loc16_35.2 => constants.%.c8bd56.2
// CHECK:STDOUT:   %.loc16_35.3 => constants.%.af5dbc.2
// CHECK:STDOUT:   %.loc16_35.4 => constants.%.c8c
// CHECK:STDOUT:   %.loc16_35.5 => constants.%.5372ba.2
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.fcb8f3.2
// CHECK:STDOUT:   %N.patt.loc16_32.2 => constants.%N.patt.52ad3a.2
// CHECK:STDOUT:   %N.loc16_32.1 => constants.%N
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf(constants.%T, constants.%N, constants.%Self.7a3) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I(constants.%C, constants.%C) {
// CHECK:STDOUT:   %T.patt.loc16_23.2 => constants.%T.patt
// CHECK:STDOUT:   %T.loc16_23.1 => constants.%C
// CHECK:STDOUT:   %.loc16_35.1 => constants.%inst.name_ref.426619.3
// CHECK:STDOUT:   %.loc16_35.2 => type
// CHECK:STDOUT:   %.loc16_35.3 => type
// CHECK:STDOUT:   %.loc16_35.4 => constants.%inst.splice_block.426619.2
// CHECK:STDOUT:   %.loc16_35.5 => type
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.9a5
// CHECK:STDOUT:   %N.patt.loc16_32.2 => constants.%N.patt.cb8
// CHECK:STDOUT:   %N.loc16_32.1 => constants.%C
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %I.type => constants.%I.type.51a
// CHECK:STDOUT:   %Self.loc16_40.2 => constants.%Self.238
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf(constants.%C, constants.%C, constants.%Self.7a3) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T => constants.%C
// CHECK:STDOUT:   %.loc17_11.1 => constants.%inst.name_ref.426619.4
// CHECK:STDOUT:   %.loc17_11.2 => type
// CHECK:STDOUT:   %.loc17_11.3 => type
// CHECK:STDOUT:   %.loc17_11.4 => constants.%inst.splice_block.426619.3
// CHECK:STDOUT:   %.loc17_11.5 => type
// CHECK:STDOUT:   %N => constants.%C
// CHECK:STDOUT:   %I.assoc_type => constants.%I.assoc_type.a2d
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.5e0
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf(constants.%C, constants.%C, constants.%.Self.frozen.54d) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T => constants.%C
// CHECK:STDOUT:   %.loc17_11.1 => constants.%inst.name_ref.426619.5
// CHECK:STDOUT:   %.loc17_11.2 => type
// CHECK:STDOUT:   %.loc17_11.3 => type
// CHECK:STDOUT:   %.loc17_11.4 => constants.%inst.splice_block.426619.4
// CHECK:STDOUT:   %.loc17_11.5 => type
// CHECK:STDOUT:   %N => constants.%C
// CHECK:STDOUT:   %I.assoc_type => constants.%I.assoc_type.a2d
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.5e0
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf(constants.%C, constants.%C, constants.%I.facet.b44) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T => constants.%C
// CHECK:STDOUT:   %.loc17_11.1 => constants.%inst.name_ref.426619.6
// CHECK:STDOUT:   %.loc17_11.2 => type
// CHECK:STDOUT:   %.loc17_11.3 => type
// CHECK:STDOUT:   %.loc17_11.4 => constants.%inst.splice_block.426619.5
// CHECK:STDOUT:   %.loc17_11.5 => type
// CHECK:STDOUT:   %N => constants.%C
// CHECK:STDOUT:   %I.assoc_type => constants.%I.assoc_type.a2d
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.5e0
// CHECK:STDOUT: }
// CHECK:STDOUT:
