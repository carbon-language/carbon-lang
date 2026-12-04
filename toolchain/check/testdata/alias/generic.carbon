// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/destroy.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/alias/generic.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/alias/generic.carbon

// --- alias_in_template.carbon
library "[[@TEST_NAME]]";

class C {};

class Inner(template U: type) {};

//@dump-sem-ir-begin
class Outer(template T: type) {
  alias I = Inner(T);
  var i: I;
}
//@dump-sem-ir-end

// Instantiate the template as a regression test for issue #8329
fn Trigger() {
  var unused b: Outer(C) = {.i = {} as Inner(C)};
}

// CHECK:STDOUT: --- alias_in_template.carbon = $alias_in_template
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %C: type = class_type @C [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %complete_type.357: <witness> = complete_type_witness %empty_struct_type [concrete]
// CHECK:STDOUT:   %.Self.frozen: type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.e48: type = pattern_type type [concrete]
// CHECK:STDOUT:   %Inner.type: type = parameterized_class_name_type @Inner [concrete]
// CHECK:STDOUT:   %Inner.generic: %Inner.type = struct_value () [concrete]
// CHECK:STDOUT:   %T.patt.a4c: %pattern_type.e48 = symbolic_binding_pattern T, 0, template [template]
// CHECK:STDOUT:   %T.67d: type = symbolic_binding T, 0, template [template]
// CHECK:STDOUT:   %Outer.type: type = parameterized_class_name_type @Outer [concrete]
// CHECK:STDOUT:   %Outer.generic: %Outer.type = struct_value () [concrete]
// CHECK:STDOUT:   %Outer.651: type = class_type @Outer, @Outer(%T.67d) [template]
// CHECK:STDOUT:   %.2bd: type = type_of_inst @Outer.%.loc9_20.1 [template]
// CHECK:STDOUT:   %.60b: %.2bd = splice_inst @Outer.%.loc9_20.1 [template]
// CHECK:STDOUT:   %require_complete.ef3: <witness> = require_complete_type %.2bd [template]
// CHECK:STDOUT:   %.ebb: %.2bd = splice_inst @Outer.%.loc9_20.4 [template]
// CHECK:STDOUT:   %.942: type = splice_inst @Outer.%.loc10_10.3 [template]
// CHECK:STDOUT:   %require_complete.a9b: <witness> = require_complete_type %.942 [template]
// CHECK:STDOUT:   %Outer.elem.a4e: type = unbound_element_type %Outer.651, %.942 [template]
// CHECK:STDOUT:   %struct_type.i.f6f: type = struct_type {.i: %.942} [template]
// CHECK:STDOUT:   %complete_type.ba15: <witness> = complete_type_witness %struct_type.i.f6f [template]
// CHECK:STDOUT:   %Outer.1b5: type = class_type @Outer, @Outer(%C) [concrete]
// CHECK:STDOUT:   %Inner.fac93f.1: type = class_type @Inner, @Inner(%C) [concrete]
// CHECK:STDOUT:   %inst.class_type: <instruction> = inst_value [concrete] {
// CHECK:STDOUT:     %Inner.fac93f.2: type = class_type @Inner, @Inner(%C) [concrete = %Inner.fac93f.1]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %complete_type.ba1f: <witness> = complete_type_witness type [concrete]
// CHECK:STDOUT:   %inst.splice_block.426619.1: <instruction> = inst_value [concrete] {
// CHECK:STDOUT:     %.7f76f0.1: type = splice_block %Inner.fac93f.1 [concrete = %Inner.fac93f.1] {}
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %inst.splice_block.426619.2: <instruction> = inst_value [concrete] {
// CHECK:STDOUT:     %.7f76f0.2: type = splice_block %Inner.fac93f.1 [concrete = %Inner.fac93f.1] {}
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Outer.elem.563: type = unbound_element_type %Outer.1b5, %Inner.fac93f.1 [concrete]
// CHECK:STDOUT:   %struct_type.i.a72: type = struct_type {.i: %Inner.fac93f.1} [concrete]
// CHECK:STDOUT:   %complete_type.4a8: <witness> = complete_type_witness %struct_type.i.a72 [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   %Outer.decl: %Outer.type = class_decl @Outer [concrete = constants.%Outer.generic] {
// CHECK:STDOUT:     %T.patt.loc8_23.1: %pattern_type.e48 = symbolic_binding_pattern T, 0, template [template = %T.patt.loc8_23.2 (constants.%T.patt.a4c)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %.loc8_25.1: type = splice_block %.loc8_25.2 [concrete = type] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %.loc8_25.2: type = type_literal type [concrete = type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc8_23.2: type = symbolic_binding T, 0, template [template = %T.loc8_23.1 (constants.%T.67d)]
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic alias @I(@Outer.%T.loc8_23.2: type) {
// CHECK:STDOUT:   alias = %.loc9_20.3 in {
// CHECK:STDOUT:     %Inner.ref: %Inner.type = name_ref Inner, file.%Inner.decl [concrete = constants.%Inner.generic]
// CHECK:STDOUT:     %T.ref: type = name_ref T, @Outer.%T.loc8_23.2 [template = @Outer.%T.loc8_23.1 (constants.%T.67d)]
// CHECK:STDOUT:     %.loc9_20.1: type = type_of_inst @Outer.%.loc9_20.1 [template = @Outer.%.loc9_20.2 (constants.%.2bd)]
// CHECK:STDOUT:     %.loc9_20.2: @Outer.%.loc9_20.2 (%.2bd) = splice_inst @Outer.%.loc9_20.1 [template = @Outer.%.loc9_20.3 (constants.%.60b)]
// CHECK:STDOUT:     %.loc9_20.3: @Outer.%.loc9_20.2 (%.2bd) = splice_inst @Outer.%.loc9_20.4 [template = @Outer.%.loc9_20.5 (constants.%.ebb)]
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic class @Outer(%T.loc8_23.2: type) {
// CHECK:STDOUT:   %T.patt.loc8_23.2: %pattern_type.e48 = symbolic_binding_pattern T, 0, template [template = %T.patt.loc8_23.2 (constants.%T.patt.a4c)]
// CHECK:STDOUT:   %T.loc8_23.1: type = symbolic_binding T, 0, template [template = %T.loc8_23.1 (constants.%T.67d)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %.loc9_20.1: <instruction> = call_action (@I.%Inner.ref, @I.%T.ref), false [template]
// CHECK:STDOUT:   %.loc9_20.2: type = type_of_inst %.loc9_20.1 [template = %.loc9_20.2 (constants.%.2bd)]
// CHECK:STDOUT:   %.loc9_20.3: @Outer.%.loc9_20.2 (%.2bd) = splice_inst %.loc9_20.1 [template = %.loc9_20.3 (constants.%.60b)]
// CHECK:STDOUT:   %require_complete.loc9: <witness> = require_complete_type %.loc9_20.2 [template = %require_complete.loc9 (constants.%require_complete.ef3)]
// CHECK:STDOUT:   %.loc9_20.4: <instruction> = convert_to_category_action @I.%.loc9_20.2, value_or_ref [template]
// CHECK:STDOUT:   %.loc9_20.5: @Outer.%.loc9_20.2 (%.2bd) = splice_inst %.loc9_20.4 [template = %.loc9_20.5 (constants.%.ebb)]
// CHECK:STDOUT:   %.loc10_10.3: <instruction> = convert_to_value_action %I.ref, type [template]
// CHECK:STDOUT:   %.loc10_10.4: type = splice_inst %.loc10_10.3 [template = %.loc10_10.4 (constants.%.942)]
// CHECK:STDOUT:   %require_complete.loc10: <witness> = require_complete_type %.loc10_10.4 [template = %require_complete.loc10 (constants.%require_complete.a9b)]
// CHECK:STDOUT:   %Outer: type = class_type @Outer, @Outer(%T.loc8_23.1) [template = %Outer (constants.%Outer.651)]
// CHECK:STDOUT:   %Outer.elem: type = unbound_element_type %Outer, %.loc10_10.4 [template = %Outer.elem (constants.%Outer.elem.a4e)]
// CHECK:STDOUT:   %struct_type.i: type = struct_type {.i: @Outer.%.loc10_10.4 (%.942)} [template = %struct_type.i (constants.%struct_type.i.f6f)]
// CHECK:STDOUT:   %complete_type.loc11_1.2: <witness> = complete_type_witness %struct_type.i [template = %complete_type.loc11_1.2 (constants.%complete_type.ba15)]
// CHECK:STDOUT:
// CHECK:STDOUT:   class {
// CHECK:STDOUT:     %I.decl: @Outer.%.loc9_20.2 (%.2bd) = alias_decl @I [template = %.loc9_20.5 (constants.%.ebb)]
// CHECK:STDOUT:     %field_decl: @Outer.%Outer.elem (%Outer.elem.a4e) = field_decl i, element0, %.loc10_10.2 [concrete] in {
// CHECK:STDOUT:       %.loc10_10.1: @Outer.%.loc9_20.2 (%.2bd) = specific_constant %I.decl, @Outer(constants.%T.67d) [template = %.loc9_20.5 (constants.%.ebb)]
// CHECK:STDOUT:       %I.ref: @Outer.%.loc9_20.2 (%.2bd) = name_ref I, %.loc10_10.1 [template = %.loc9_20.5 (constants.%.ebb)]
// CHECK:STDOUT:       %.loc10_10.2: type = splice_inst %.loc10_10.3 [template = %.loc10_10.4 (constants.%.942)]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %complete_type.loc11_1.1: <witness> = complete_type_witness constants.%struct_type.i.f6f [template = %complete_type.loc11_1.2 (constants.%complete_type.ba15)]
// CHECK:STDOUT:     complete_type_witness = %complete_type.loc11_1.1
// CHECK:STDOUT:
// CHECK:STDOUT:   !members:
// CHECK:STDOUT:     .Self = constants.%Outer.651
// CHECK:STDOUT:     .Inner = <poisoned>
// CHECK:STDOUT:     .T = <poisoned>
// CHECK:STDOUT:     .I = %I.decl
// CHECK:STDOUT:     .i = %field_decl
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Outer(constants.%T.67d) {
// CHECK:STDOUT:   %T.patt.loc8_23.2 => constants.%T.patt.a4c
// CHECK:STDOUT:   %T.loc8_23.1 => constants.%T.67d
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I(constants.%T.67d) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Outer(constants.%C) {
// CHECK:STDOUT:   %T.patt.loc8_23.2 => constants.%T.patt.a4c
// CHECK:STDOUT:   %T.loc8_23.1 => constants.%C
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %.loc9_20.1 => constants.%inst.class_type
// CHECK:STDOUT:   %.loc9_20.2 => type
// CHECK:STDOUT:   %.loc9_20.3 => constants.%Inner.fac93f.1
// CHECK:STDOUT:   %require_complete.loc9 => constants.%complete_type.ba1f
// CHECK:STDOUT:   %.loc9_20.4 => constants.%inst.splice_block.426619.1
// CHECK:STDOUT:   %.loc9_20.5 => constants.%Inner.fac93f.1
// CHECK:STDOUT:   %.loc10_10.3 => constants.%inst.splice_block.426619.2
// CHECK:STDOUT:   %.loc10_10.4 => constants.%Inner.fac93f.1
// CHECK:STDOUT:   %require_complete.loc10 => constants.%complete_type.357
// CHECK:STDOUT:   %Outer => constants.%Outer.1b5
// CHECK:STDOUT:   %Outer.elem => constants.%Outer.elem.563
// CHECK:STDOUT:   %struct_type.i => constants.%struct_type.i.a72
// CHECK:STDOUT:   %complete_type.loc11_1.2 => constants.%complete_type.4a8
// CHECK:STDOUT: }
// CHECK:STDOUT:
