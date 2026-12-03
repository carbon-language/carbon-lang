// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/convert.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/generic/template/member_out_of_line.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/generic/template/member_out_of_line.carbon

// --- fail_todo_basic.carbon

library "[[@TEST_NAME]]";

//@dump-sem-ir-begin
class Class(template T: type) {
  fn F(n: T) -> T;
  fn G(self) -> T;
  var n: T;
}

// CHECK:STDERR:        ╭─┤ fail_todo_basic.carbon:[[@LINE+14]]:30
// CHECK:STDERR:        │   fn F(n: T) -> T;
// CHECK:STDERR:        ·        ──┬─
// CHECK:STDERR:        ·          ╰──┤ previous declaration's corresponding parameter here
// CHECK:STDERR:        ·             │ [RedeclParamPrevious]
// CHECK:STDERR:        ┆
// CHECK:STDERR: ->     │ fn Class(template T: type).F(n: T.U) -> T.U {
// CHECK:STDERR:        ·                              ┳━━━━━
// CHECK:STDERR:        ·                              ┗━━┫ error: type `<pattern for T.U>` of parameter 1
// CHECK:STDERR:        ·                                 ┃        in redeclaration differs from previous
// CHECK:STDERR:        ·                                 ┃        parameter type `<pattern for T>`
// CHECK:STDERR:        ·                                 ┃        [RedeclParamDiffersType]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn Class(template T: type).F(n: T.U) -> T.U {
  return n;
}

// CHECK:STDERR:        ╭─┤ fail_todo_basic.carbon:[[@LINE+12]]:1
// CHECK:STDERR:        │   fn G(self) -> T;
// CHECK:STDERR:        ·   ────────┬───────
// CHECK:STDERR:        ·           ╰──┤ previously declared with return type `T`
// CHECK:STDERR:        ·              │ [FunctionRedeclReturnTypePrevious]
// CHECK:STDERR:        ┆
// CHECK:STDERR: ->     │ fn Class(template T: type).G(self) -> T.U {
// CHECK:STDERR:        · ━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·          ┗━━┫ error: function redeclaration differs because return type is `T.U`
// CHECK:STDERR:        ·             ┃        [FunctionRedeclReturnTypeDiffers]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn Class(template T: type).G(self) -> T.U {
  return self.n;
}
//@dump-sem-ir-end

// CHECK:STDOUT: --- fail_todo_basic.carbon = $fail_todo_basic
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %.Self.frozen: type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.e48: type = pattern_type type [concrete]
// CHECK:STDOUT:   %T.patt: %pattern_type.e48 = symbolic_binding_pattern T, 0, template [template]
// CHECK:STDOUT:   %T: type = symbolic_binding T, 0, template [template]
// CHECK:STDOUT:   %Class.type: type = parameterized_class_name_type @Class [concrete]
// CHECK:STDOUT:   %Class.generic: %Class.type = struct_value () [concrete]
// CHECK:STDOUT:   %Class: type = class_type @Class, @Class(%T) [template]
// CHECK:STDOUT:   %pattern_type.51d: type = pattern_type %T [template]
// CHECK:STDOUT:   %n.param_patt.fb2: %pattern_type.51d = value_param_pattern [template]
// CHECK:STDOUT:   %n.patt.955: %pattern_type.51d = wrapper_binding_pattern n, %n.param_patt.fb2 [template]
// CHECK:STDOUT:   %.184: Core.Form = init_form %T [template]
// CHECK:STDOUT:   %return.param_patt.41d: %pattern_type.51d = out_param_pattern [template]
// CHECK:STDOUT:   %return.patt.b39: %pattern_type.51d = return_slot_pattern %return.param_patt.41d, %T [template]
// CHECK:STDOUT:   %Class.F.type.30a249.1: type = fn_type @Class.F.loc6, @Class(%T) [template]
// CHECK:STDOUT:   %Class.F.4883b3.1: %Class.F.type.30a249.1 = struct_value () [template]
// CHECK:STDOUT:   %pattern_type.28f: type = pattern_type %Class [template]
// CHECK:STDOUT:   %self.param_patt: %pattern_type.28f = value_param_pattern [template]
// CHECK:STDOUT:   %self.patt: %pattern_type.28f = wrapper_binding_pattern self, %self.param_patt [template]
// CHECK:STDOUT:   %Class.G.type.f7c942.1: type = fn_type @Class.G.loc7, @Class(%T) [template]
// CHECK:STDOUT:   %Class.G.05f5b3.1: %Class.G.type.f7c942.1 = struct_value () [template]
// CHECK:STDOUT:   %require_complete.944: <witness> = require_complete_type %T [template]
// CHECK:STDOUT:   %Class.elem: type = unbound_element_type %Class, %T [template]
// CHECK:STDOUT:   %struct_type.n: type = struct_type {.n: %T} [template]
// CHECK:STDOUT:   %complete_type: <witness> = complete_type_witness %struct_type.n [template]
// CHECK:STDOUT:   %.eff391.1: type = type_of_inst @Class.F.loc25.%.loc25_34.1 [template]
// CHECK:STDOUT:   %.b66113.1: %.eff391.1 = splice_inst @Class.F.loc25.%.loc25_34.1 [template]
// CHECK:STDOUT:   %.942bfe.1: type = splice_inst @Class.F.loc25.%.loc25_34.4 [template]
// CHECK:STDOUT:   %pattern_type.23a627.1: type = pattern_type %.942bfe.1 [template]
// CHECK:STDOUT:   %n.param_patt.b93aa9.1: %pattern_type.23a627.1 = value_param_pattern [template]
// CHECK:STDOUT:   %n.patt.1a5c4f.1: %pattern_type.23a627.1 = wrapper_binding_pattern n, %n.param_patt.b93aa9.1 [template]
// CHECK:STDOUT:   %.eff391.2: type = type_of_inst @Class.F.loc25.%.loc25_42.1 [template]
// CHECK:STDOUT:   %.b66113.2: %.eff391.2 = splice_inst @Class.F.loc25.%.loc25_42.1 [template]
// CHECK:STDOUT:   %.942bfe.2: type = splice_inst @Class.F.loc25.%.loc25_42.4 [template]
// CHECK:STDOUT:   %.937168.1: Core.Form = init_form %.942bfe.2 [template]
// CHECK:STDOUT:   %pattern_type.23a627.2: type = pattern_type %.942bfe.2 [template]
// CHECK:STDOUT:   %return.param_patt.4b4594.1: %pattern_type.23a627.2 = out_param_pattern [template]
// CHECK:STDOUT:   %return.patt.f148c7.1: %pattern_type.23a627.2 = return_slot_pattern %return.param_patt.4b4594.1, %.942bfe.2 [template]
// CHECK:STDOUT:   %.9af: <instruction> = access_member_action %T, U [template]
// CHECK:STDOUT:   %.eff391.3: type = type_of_inst %.9af [template]
// CHECK:STDOUT:   %.b66113.3: %.eff391.3 = splice_inst %.9af [template]
// CHECK:STDOUT:   %.80d: <instruction> = convert_to_value_action %.b66113.3, type [template]
// CHECK:STDOUT:   %.942bfe.3: type = splice_inst %.80d [template]
// CHECK:STDOUT:   %pattern_type.23a627.3: type = pattern_type %.942bfe.3 [template]
// CHECK:STDOUT:   %n.param_patt.b93aa9.2: %pattern_type.23a627.3 = value_param_pattern [template]
// CHECK:STDOUT:   %n.patt.1a5c4f.2: %pattern_type.23a627.3 = wrapper_binding_pattern n, %n.param_patt.b93aa9.2 [template]
// CHECK:STDOUT:   %.937168.2: Core.Form = init_form %.942bfe.3 [template]
// CHECK:STDOUT:   %return.param_patt.4b4594.2: %pattern_type.23a627.3 = out_param_pattern [template]
// CHECK:STDOUT:   %return.patt.f148c7.2: %pattern_type.23a627.3 = return_slot_pattern %return.param_patt.4b4594.2, %.942bfe.3 [template]
// CHECK:STDOUT:   %Class.F.type.30a249.2: type = fn_type @Class.F.loc25, @Class(%T) [template]
// CHECK:STDOUT:   %Class.F.4883b3.2: %Class.F.type.30a249.2 = struct_value () [template]
// CHECK:STDOUT:   %require_complete.a9be6c.1: <witness> = require_complete_type %.942bfe.1 [template]
// CHECK:STDOUT:   %require_complete.a9be6c.2: <witness> = require_complete_type %.942bfe.2 [template]
// CHECK:STDOUT:   %tuple.type: type = tuple_type (<instruction>) [concrete]
// CHECK:STDOUT:   %.f9c957.1: %.942bfe.2 = splice_inst @Class.F.loc25.%tuple.elem0 [template]
// CHECK:STDOUT:   %.eff391.4: type = type_of_inst @Class.G.loc41.%.loc41_40.1 [template]
// CHECK:STDOUT:   %.b66113.4: %.eff391.4 = splice_inst @Class.G.loc41.%.loc41_40.1 [template]
// CHECK:STDOUT:   %.942bfe.4: type = splice_inst @Class.G.loc41.%.loc41_40.4 [template]
// CHECK:STDOUT:   %.937168.3: Core.Form = init_form %.942bfe.4 [template]
// CHECK:STDOUT:   %pattern_type.23a627.4: type = pattern_type %.942bfe.4 [template]
// CHECK:STDOUT:   %return.param_patt.4b4594.3: %pattern_type.23a627.4 = out_param_pattern [template]
// CHECK:STDOUT:   %return.patt.f148c7.3: %pattern_type.23a627.4 = return_slot_pattern %return.param_patt.4b4594.3, %.942bfe.4 [template]
// CHECK:STDOUT:   %Class.G.type.f7c942.2: type = fn_type @Class.G.loc41, @Class(%T) [template]
// CHECK:STDOUT:   %Class.G.05f5b3.2: %Class.G.type.f7c942.2 = struct_value () [template]
// CHECK:STDOUT:   %require_complete.ac0: <witness> = require_complete_type %Class [template]
// CHECK:STDOUT:   %require_complete.a9be6c.3: <witness> = require_complete_type %.942bfe.4 [template]
// CHECK:STDOUT:   %.237: type = type_of_inst @Class.G.loc41.%.loc42_14.3 [template]
// CHECK:STDOUT:   %.f96: %.237 = splice_inst @Class.G.loc41.%.loc42_14.3 [template]
// CHECK:STDOUT:   %.f9c957.2: %.942bfe.4 = splice_inst @Class.G.loc41.%tuple.elem0 [template]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   %Class.decl: %Class.type = class_decl @Class [concrete = constants.%Class.generic] {
// CHECK:STDOUT:     %T.patt.loc5_23.1: %pattern_type.e48 = symbolic_binding_pattern T, 0, template [template = %T.patt.loc5_23.2 (constants.%T.patt)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %.loc5_25.1: type = splice_block %.loc5_25.2 [concrete = type] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %.loc5_25.2: type = type_literal type [concrete = type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc5_23.2: type = symbolic_binding T, 0, template [template = %T.loc5_23.1 (constants.%T)]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Class.F.decl: %Class.F.type.30a249.2 = fn_decl @Class.F.loc25 [template = constants.%Class.F.4883b3.2] {
// CHECK:STDOUT:     %n.param_patt.loc25_31.1: @Class.F.loc25.%pattern_type.loc25_31 (%pattern_type.23a627.1) = value_param_pattern [template = %n.param_patt.loc25_31.2 (constants.%n.param_patt.b93aa9.1)]
// CHECK:STDOUT:     %n.patt.loc25_31.1: @Class.F.loc25.%pattern_type.loc25_31 (%pattern_type.23a627.1) = wrapper_binding_pattern n, %n.param_patt.loc25_31.1 [template = %n.patt.loc25_31.2 (constants.%n.patt.1a5c4f.1)]
// CHECK:STDOUT:     %return.param_patt.loc25_42.1: @Class.F.loc25.%pattern_type.loc25_42 (%pattern_type.23a627.2) = out_param_pattern [template = %return.param_patt.loc25_42.2 (constants.%return.param_patt.4b4594.1)]
// CHECK:STDOUT:     %return.patt.loc25_38.1: @Class.F.loc25.%pattern_type.loc25_42 (%pattern_type.23a627.2) = return_slot_pattern %return.param_patt.loc25_42.1, %.loc25_42.9 [template = %return.patt.loc25_38.2 (constants.%return.patt.f148c7.1)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %.loc25_22.1: type = splice_block %.loc25_22.2 [concrete = type] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %.loc25_22.2: type = type_literal type [concrete = type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc25_20: type = symbolic_binding T, 0, template [template = @Class.%T.loc5_23.1 (constants.%T)]
// CHECK:STDOUT:     %.loc25_41: type = specific_constant %T.loc25_20, @Class(constants.%T) [template = %T.loc25_33 (constants.%T)]
// CHECK:STDOUT:     %T.ref.loc25_41: type = name_ref T, %.loc25_41 [template = %T.loc25_33 (constants.%T)]
// CHECK:STDOUT:     %.loc25_42.7: type = type_of_inst %.loc25_42.1 [template = %.loc25_42.2 (constants.%.eff391.2)]
// CHECK:STDOUT:     %.loc25_42.8: @Class.F.loc25.%.loc25_42.2 (%.eff391.2) = splice_inst %.loc25_42.1 [template = %.loc25_42.3 (constants.%.b66113.2)]
// CHECK:STDOUT:     %.loc25_42.9: type = splice_inst %.loc25_42.4 [template = %.loc25_42.5 (constants.%.942bfe.2)]
// CHECK:STDOUT:     %.loc25_42.10: Core.Form = init_form %.loc25_42.9 [template = %.loc25_42.6 (constants.%.937168.1)]
// CHECK:STDOUT:     %n.param: @Class.F.loc25.%.loc25_34.5 (%.942bfe.1) = value_param call_param0
// CHECK:STDOUT:     %.loc25_34.6: type = splice_block %.loc25_34.9 [template = %.loc25_34.5 (constants.%.942bfe.1)] {
// CHECK:STDOUT:       %.loc25_33: type = specific_constant %T.loc25_20, @Class(constants.%T) [template = %T.loc25_33 (constants.%T)]
// CHECK:STDOUT:       %T.ref.loc25_33: type = name_ref T, %.loc25_33 [template = %T.loc25_33 (constants.%T)]
// CHECK:STDOUT:       %.loc25_34.7: type = type_of_inst %.loc25_34.1 [template = %.loc25_34.2 (constants.%.eff391.1)]
// CHECK:STDOUT:       %.loc25_34.8: @Class.F.loc25.%.loc25_34.2 (%.eff391.1) = splice_inst %.loc25_34.1 [template = %.loc25_34.3 (constants.%.b66113.1)]
// CHECK:STDOUT:       %.loc25_34.9: type = splice_inst %.loc25_34.4 [template = %.loc25_34.5 (constants.%.942bfe.1)]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %n: @Class.F.loc25.%.loc25_34.5 (%.942bfe.1) = wrapper_binding n, %n.param
// CHECK:STDOUT:     %return.param: ref @Class.F.loc25.%.loc25_42.5 (%.942bfe.2) = out_param call_param1
// CHECK:STDOUT:     %return: ref @Class.F.loc25.%.loc25_42.5 (%.942bfe.2) = return_slot %return.param
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Class.G.decl: %Class.G.type.f7c942.2 = fn_decl @Class.G.loc41 [template = constants.%Class.G.05f5b3.2] {
// CHECK:STDOUT:     %self.param_patt.loc41_30.1: @Class.G.loc41.%pattern_type.loc41_30 (%pattern_type.28f) = value_param_pattern [template = %self.param_patt.loc41_30.2 (constants.%self.param_patt)]
// CHECK:STDOUT:     %self.patt.loc41_30.1: @Class.G.loc41.%pattern_type.loc41_30 (%pattern_type.28f) = wrapper_binding_pattern self, %self.param_patt.loc41_30.1 [template = %self.patt.loc41_30.2 (constants.%self.patt)]
// CHECK:STDOUT:     %return.param_patt.loc41_40.1: @Class.G.loc41.%pattern_type.loc41_40 (%pattern_type.23a627.4) = out_param_pattern [template = %return.param_patt.loc41_40.2 (constants.%return.param_patt.4b4594.3)]
// CHECK:STDOUT:     %return.patt.loc41_36.1: @Class.G.loc41.%pattern_type.loc41_40 (%pattern_type.23a627.4) = return_slot_pattern %return.param_patt.loc41_40.1, %.loc41_40.9 [template = %return.patt.loc41_36.2 (constants.%return.patt.f148c7.3)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %.loc41_22.1: type = splice_block %.loc41_22.2 [concrete = type] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %.loc41_22.2: type = type_literal type [concrete = type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc41_20: type = symbolic_binding T, 0, template [template = @Class.%T.loc5_23.1 (constants.%T)]
// CHECK:STDOUT:     %.loc41_39: type = specific_constant %T.loc41_20, @Class(constants.%T) [template = %T.loc41_30 (constants.%T)]
// CHECK:STDOUT:     %T.ref: type = name_ref T, %.loc41_39 [template = %T.loc41_30 (constants.%T)]
// CHECK:STDOUT:     %.loc41_40.7: type = type_of_inst %.loc41_40.1 [template = %.loc41_40.2 (constants.%.eff391.4)]
// CHECK:STDOUT:     %.loc41_40.8: @Class.G.loc41.%.loc41_40.2 (%.eff391.4) = splice_inst %.loc41_40.1 [template = %.loc41_40.3 (constants.%.b66113.4)]
// CHECK:STDOUT:     %.loc41_40.9: type = splice_inst %.loc41_40.4 [template = %.loc41_40.5 (constants.%.942bfe.4)]
// CHECK:STDOUT:     %.loc41_40.10: Core.Form = init_form %.loc41_40.9 [template = %.loc41_40.6 (constants.%.937168.3)]
// CHECK:STDOUT:     %self.param: @Class.G.loc41.%Class (%Class) = value_param call_param0
// CHECK:STDOUT:     %.loc41_30.1: type = splice_block %Self.ref [template = %Class (constants.%Class)] {
// CHECK:STDOUT:       %.loc41_30.2: type = specific_constant constants.%Class, @Class(constants.%T) [template = %Class (constants.%Class)]
// CHECK:STDOUT:       %Self.ref: type = name_ref Self, %.loc41_30.2 [template = %Class (constants.%Class)]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %self: @Class.G.loc41.%Class (%Class) = wrapper_binding self, %self.param
// CHECK:STDOUT:     %return.param: ref @Class.G.loc41.%.loc41_40.5 (%.942bfe.4) = out_param call_param1
// CHECK:STDOUT:     %return: ref @Class.G.loc41.%.loc41_40.5 (%.942bfe.4) = return_slot %return.param
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic class @Class(%T.loc5_23.2: type) {
// CHECK:STDOUT:   %T.patt.loc5_23.2: %pattern_type.e48 = symbolic_binding_pattern T, 0, template [template = %T.patt.loc5_23.2 (constants.%T.patt)]
// CHECK:STDOUT:   %T.loc5_23.1: type = symbolic_binding T, 0, template [template = %T.loc5_23.1 (constants.%T)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Class.F.type: type = fn_type @Class.F.loc6, @Class(%T.loc5_23.1) [template = %Class.F.type (constants.%Class.F.type.30a249.1)]
// CHECK:STDOUT:   %Class.F: @Class.%Class.F.type (%Class.F.type.30a249.1) = struct_value () [template = %Class.F (constants.%Class.F.4883b3.1)]
// CHECK:STDOUT:   %Class.G.type: type = fn_type @Class.G.loc7, @Class(%T.loc5_23.1) [template = %Class.G.type (constants.%Class.G.type.f7c942.1)]
// CHECK:STDOUT:   %Class.G: @Class.%Class.G.type (%Class.G.type.f7c942.1) = struct_value () [template = %Class.G (constants.%Class.G.05f5b3.1)]
// CHECK:STDOUT:   %require_complete: <witness> = require_complete_type %T.loc5_23.1 [template = %require_complete (constants.%require_complete.944)]
// CHECK:STDOUT:   %Class: type = class_type @Class, @Class(%T.loc5_23.1) [template = %Class (constants.%Class)]
// CHECK:STDOUT:   %Class.elem: type = unbound_element_type %Class, %T.loc5_23.1 [template = %Class.elem (constants.%Class.elem)]
// CHECK:STDOUT:   %struct_type.n: type = struct_type {.n: @Class.%T.loc5_23.1 (%T)} [template = %struct_type.n (constants.%struct_type.n)]
// CHECK:STDOUT:   %complete_type.loc9_1.2: <witness> = complete_type_witness %struct_type.n [template = %complete_type.loc9_1.2 (constants.%complete_type)]
// CHECK:STDOUT:
// CHECK:STDOUT:   class {
// CHECK:STDOUT:     %Class.F.decl: @Class.%Class.F.type (%Class.F.type.30a249.1) = fn_decl @Class.F.loc6 [template = @Class.%Class.F (constants.%Class.F.4883b3.1)] {
// CHECK:STDOUT:       %n.param_patt.loc6_9.1: @Class.F.loc6.%pattern_type (%pattern_type.51d) = value_param_pattern [template = %n.param_patt.loc6_9.2 (constants.%n.param_patt.fb2)]
// CHECK:STDOUT:       %n.patt.loc6_9.1: @Class.F.loc6.%pattern_type (%pattern_type.51d) = wrapper_binding_pattern n, %n.param_patt.loc6_9.1 [template = %n.patt.loc6_9.2 (constants.%n.patt.955)]
// CHECK:STDOUT:       %return.param_patt.loc6_17.1: @Class.F.loc6.%pattern_type (%pattern_type.51d) = out_param_pattern [template = %return.param_patt.loc6_17.2 (constants.%return.param_patt.41d)]
// CHECK:STDOUT:       %return.patt.loc6_14.1: @Class.F.loc6.%pattern_type (%pattern_type.51d) = return_slot_pattern %return.param_patt.loc6_17.1, %T.ref.loc6_17 [template = %return.patt.loc6_14.2 (constants.%return.patt.b39)]
// CHECK:STDOUT:     } {
// CHECK:STDOUT:       %.loc6_17.2: type = specific_constant @Class.%T.loc5_23.2, @Class(constants.%T) [template = %T (constants.%T)]
// CHECK:STDOUT:       %T.ref.loc6_17: type = name_ref T, %.loc6_17.2 [template = %T (constants.%T)]
// CHECK:STDOUT:       %.loc6_17.3: Core.Form = init_form %T.ref.loc6_17 [template = %.loc6_17.1 (constants.%.184)]
// CHECK:STDOUT:       %n.param: @Class.F.loc6.%T (%T) = value_param call_param0
// CHECK:STDOUT:       %.loc6_11.1: type = splice_block %T.ref.loc6_11 [template = %T (constants.%T)] {
// CHECK:STDOUT:         %.loc6_11.2: type = specific_constant @Class.%T.loc5_23.2, @Class(constants.%T) [template = %T (constants.%T)]
// CHECK:STDOUT:         %T.ref.loc6_11: type = name_ref T, %.loc6_11.2 [template = %T (constants.%T)]
// CHECK:STDOUT:       }
// CHECK:STDOUT:       %n: @Class.F.loc6.%T (%T) = wrapper_binding n, %n.param
// CHECK:STDOUT:       %return.param: ref @Class.F.loc6.%T (%T) = out_param call_param1
// CHECK:STDOUT:       %return: ref @Class.F.loc6.%T (%T) = return_slot %return.param
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %Class.G.decl: @Class.%Class.G.type (%Class.G.type.f7c942.1) = fn_decl @Class.G.loc7 [template = @Class.%Class.G (constants.%Class.G.05f5b3.1)] {
// CHECK:STDOUT:       %self.param_patt.loc7_8.1: @Class.G.loc7.%pattern_type.loc7_8 (%pattern_type.28f) = value_param_pattern [template = %self.param_patt.loc7_8.2 (constants.%self.param_patt)]
// CHECK:STDOUT:       %self.patt.loc7_8.1: @Class.G.loc7.%pattern_type.loc7_8 (%pattern_type.28f) = wrapper_binding_pattern self, %self.param_patt.loc7_8.1 [template = %self.patt.loc7_8.2 (constants.%self.patt)]
// CHECK:STDOUT:       %return.param_patt.loc7_17.1: @Class.G.loc7.%pattern_type.loc7_17 (%pattern_type.51d) = out_param_pattern [template = %return.param_patt.loc7_17.2 (constants.%return.param_patt.41d)]
// CHECK:STDOUT:       %return.patt.loc7_14.1: @Class.G.loc7.%pattern_type.loc7_17 (%pattern_type.51d) = return_slot_pattern %return.param_patt.loc7_17.1, %T.ref [template = %return.patt.loc7_14.2 (constants.%return.patt.b39)]
// CHECK:STDOUT:     } {
// CHECK:STDOUT:       %.loc7_17.2: type = specific_constant @Class.%T.loc5_23.2, @Class(constants.%T) [template = %T (constants.%T)]
// CHECK:STDOUT:       %T.ref: type = name_ref T, %.loc7_17.2 [template = %T (constants.%T)]
// CHECK:STDOUT:       %.loc7_17.3: Core.Form = init_form %T.ref [template = %.loc7_17.1 (constants.%.184)]
// CHECK:STDOUT:       %self.param: @Class.G.loc7.%Class (%Class) = value_param call_param0
// CHECK:STDOUT:       %.loc7_8.1: type = splice_block %Self.ref [template = %Class (constants.%Class)] {
// CHECK:STDOUT:         %.loc7_8.2: type = specific_constant constants.%Class, @Class(constants.%T) [template = %Class (constants.%Class)]
// CHECK:STDOUT:         %Self.ref: type = name_ref Self, %.loc7_8.2 [template = %Class (constants.%Class)]
// CHECK:STDOUT:       }
// CHECK:STDOUT:       %self: @Class.G.loc7.%Class (%Class) = wrapper_binding self, %self.param
// CHECK:STDOUT:       %return.param: ref @Class.G.loc7.%T (%T) = out_param call_param1
// CHECK:STDOUT:       %return: ref @Class.G.loc7.%T (%T) = return_slot %return.param
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %field_decl: @Class.%Class.elem (%Class.elem) = field_decl n, element0, %T.ref in [concrete] {
// CHECK:STDOUT:       %T.ref: type = name_ref T, %T.loc5_23.2 [template = %T.loc5_23.1 (constants.%T)]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %complete_type.loc9_1.1: <witness> = complete_type_witness constants.%struct_type.n [template = %complete_type.loc9_1.2 (constants.%complete_type)]
// CHECK:STDOUT:     complete_type_witness = %complete_type.loc9_1.1
// CHECK:STDOUT:
// CHECK:STDOUT:   !members:
// CHECK:STDOUT:     .Self = constants.%Class
// CHECK:STDOUT:     .T = <poisoned>
// CHECK:STDOUT:     .F = %Class.F.decl
// CHECK:STDOUT:     .G = %Class.G.decl
// CHECK:STDOUT:     .n = %field_decl
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @Class.F.loc6(@Class.%T.loc5_23.2: type) {
// CHECK:STDOUT:   %T: type = symbolic_binding T, 0, template [template = %T (constants.%T)]
// CHECK:STDOUT:   %pattern_type: type = pattern_type %T [template = %pattern_type (constants.%pattern_type.51d)]
// CHECK:STDOUT:   %n.param_patt.loc6_9.2: @Class.F.loc6.%pattern_type (%pattern_type.51d) = value_param_pattern [template = %n.param_patt.loc6_9.2 (constants.%n.param_patt.fb2)]
// CHECK:STDOUT:   %n.patt.loc6_9.2: @Class.F.loc6.%pattern_type (%pattern_type.51d) = wrapper_binding_pattern n, %n.param_patt.loc6_9.2 [template = %n.patt.loc6_9.2 (constants.%n.patt.955)]
// CHECK:STDOUT:   %.loc6_17.1: Core.Form = init_form %T [template = %.loc6_17.1 (constants.%.184)]
// CHECK:STDOUT:   %return.param_patt.loc6_17.2: @Class.F.loc6.%pattern_type (%pattern_type.51d) = out_param_pattern [template = %return.param_patt.loc6_17.2 (constants.%return.param_patt.41d)]
// CHECK:STDOUT:   %return.patt.loc6_14.2: @Class.F.loc6.%pattern_type (%pattern_type.51d) = return_slot_pattern %return.param_patt.loc6_17.2, %T [template = %return.patt.loc6_14.2 (constants.%return.patt.b39)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%n.param: @Class.F.loc6.%T (%T)) -> out %return.param: @Class.F.loc6.%T (%T);
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @Class.G.loc7(@Class.%T.loc5_23.2: type) {
// CHECK:STDOUT:   %T: type = symbolic_binding T, 0, template [template = %T (constants.%T)]
// CHECK:STDOUT:   %Class: type = class_type @Class, @Class(%T) [template = %Class (constants.%Class)]
// CHECK:STDOUT:   %pattern_type.loc7_8: type = pattern_type %Class [template = %pattern_type.loc7_8 (constants.%pattern_type.28f)]
// CHECK:STDOUT:   %self.param_patt.loc7_8.2: @Class.G.loc7.%pattern_type.loc7_8 (%pattern_type.28f) = value_param_pattern [template = %self.param_patt.loc7_8.2 (constants.%self.param_patt)]
// CHECK:STDOUT:   %self.patt.loc7_8.2: @Class.G.loc7.%pattern_type.loc7_8 (%pattern_type.28f) = wrapper_binding_pattern self, %self.param_patt.loc7_8.2 [template = %self.patt.loc7_8.2 (constants.%self.patt)]
// CHECK:STDOUT:   %.loc7_17.1: Core.Form = init_form %T [template = %.loc7_17.1 (constants.%.184)]
// CHECK:STDOUT:   %pattern_type.loc7_17: type = pattern_type %T [template = %pattern_type.loc7_17 (constants.%pattern_type.51d)]
// CHECK:STDOUT:   %return.param_patt.loc7_17.2: @Class.G.loc7.%pattern_type.loc7_17 (%pattern_type.51d) = out_param_pattern [template = %return.param_patt.loc7_17.2 (constants.%return.param_patt.41d)]
// CHECK:STDOUT:   %return.patt.loc7_14.2: @Class.G.loc7.%pattern_type.loc7_17 (%pattern_type.51d) = return_slot_pattern %return.param_patt.loc7_17.2, %T [template = %return.patt.loc7_14.2 (constants.%return.patt.b39)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%self.param: @Class.G.loc7.%Class (%Class)) -> out %return.param: @Class.G.loc7.%T (%T);
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @Class.F.loc25(%T.loc25_20: type) {
// CHECK:STDOUT:   %T.loc25_33: type = symbolic_binding T, 0, template [template = %T.loc25_33 (constants.%T)]
// CHECK:STDOUT:   %.loc25_34.1: <instruction> = access_member_action %T.ref.loc25_33, U [template]
// CHECK:STDOUT:   %.loc25_34.2: type = type_of_inst %.loc25_34.1 [template = %.loc25_34.2 (constants.%.eff391.1)]
// CHECK:STDOUT:   %.loc25_34.3: @Class.F.loc25.%.loc25_34.2 (%.eff391.1) = splice_inst %.loc25_34.1 [template = %.loc25_34.3 (constants.%.b66113.1)]
// CHECK:STDOUT:   %.loc25_34.4: <instruction> = convert_to_value_action %.loc25_34.8, type [template]
// CHECK:STDOUT:   %.loc25_34.5: type = splice_inst %.loc25_34.4 [template = %.loc25_34.5 (constants.%.942bfe.1)]
// CHECK:STDOUT:   %pattern_type.loc25_31: type = pattern_type %.loc25_34.5 [template = %pattern_type.loc25_31 (constants.%pattern_type.23a627.1)]
// CHECK:STDOUT:   %n.param_patt.loc25_31.2: @Class.F.loc25.%pattern_type.loc25_31 (%pattern_type.23a627.1) = value_param_pattern [template = %n.param_patt.loc25_31.2 (constants.%n.param_patt.b93aa9.1)]
// CHECK:STDOUT:   %n.patt.loc25_31.2: @Class.F.loc25.%pattern_type.loc25_31 (%pattern_type.23a627.1) = wrapper_binding_pattern n, %n.param_patt.loc25_31.2 [template = %n.patt.loc25_31.2 (constants.%n.patt.1a5c4f.1)]
// CHECK:STDOUT:   %.loc25_42.1: <instruction> = access_member_action %T.ref.loc25_41, U [template]
// CHECK:STDOUT:   %.loc25_42.2: type = type_of_inst %.loc25_42.1 [template = %.loc25_42.2 (constants.%.eff391.2)]
// CHECK:STDOUT:   %.loc25_42.3: @Class.F.loc25.%.loc25_42.2 (%.eff391.2) = splice_inst %.loc25_42.1 [template = %.loc25_42.3 (constants.%.b66113.2)]
// CHECK:STDOUT:   %.loc25_42.4: <instruction> = convert_to_value_action %.loc25_42.8, type [template]
// CHECK:STDOUT:   %.loc25_42.5: type = splice_inst %.loc25_42.4 [template = %.loc25_42.5 (constants.%.942bfe.2)]
// CHECK:STDOUT:   %.loc25_42.6: Core.Form = init_form %.loc25_42.5 [template = %.loc25_42.6 (constants.%.937168.1)]
// CHECK:STDOUT:   %pattern_type.loc25_42: type = pattern_type %.loc25_42.5 [template = %pattern_type.loc25_42 (constants.%pattern_type.23a627.2)]
// CHECK:STDOUT:   %return.param_patt.loc25_42.2: @Class.F.loc25.%pattern_type.loc25_42 (%pattern_type.23a627.2) = out_param_pattern [template = %return.param_patt.loc25_42.2 (constants.%return.param_patt.4b4594.1)]
// CHECK:STDOUT:   %return.patt.loc25_38.2: @Class.F.loc25.%pattern_type.loc25_42 (%pattern_type.23a627.2) = return_slot_pattern %return.param_patt.loc25_42.2, %.loc25_42.5 [template = %return.patt.loc25_38.2 (constants.%return.patt.f148c7.1)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc25_31: <witness> = require_complete_type %.loc25_34.5 [template = %require_complete.loc25_31 (constants.%require_complete.a9be6c.1)]
// CHECK:STDOUT:   %require_complete.loc25_38: <witness> = require_complete_type %.loc25_42.5 [template = %require_complete.loc25_38 (constants.%require_complete.a9be6c.2)]
// CHECK:STDOUT:   %.loc26_11.2: %tuple.type = initialize_action %n.ref, %.loc25_42.5, %return.param, none, false [template]
// CHECK:STDOUT:   %tuple.elem0: <instruction> = tuple_access %.loc26_11.2, element0 [template]
// CHECK:STDOUT:   %.loc26_11.3: @Class.F.loc25.%.loc25_42.5 (%.942bfe.2) = splice_inst %tuple.elem0 [template = %.loc26_11.3 (constants.%.f9c957.1)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%n.param: @Class.F.loc25.%.loc25_34.5 (%.942bfe.1)) -> out %return.param: @Class.F.loc25.%.loc25_42.5 (%.942bfe.2) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %n.ref: @Class.F.loc25.%.loc25_34.5 (%.942bfe.1) = name_ref n, %n
// CHECK:STDOUT:     %.loc26_11.1: @Class.F.loc25.%.loc25_42.5 (%.942bfe.2) = splice_inst %tuple.elem0 [template = %.loc26_11.3 (constants.%.f9c957.1)]
// CHECK:STDOUT:     return %.loc26_11.1 to %return.param
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @Class.G.loc41(%T.loc41_20: type) {
// CHECK:STDOUT:   %T.loc41_30: type = symbolic_binding T, 0, template [template = %T.loc41_30 (constants.%T)]
// CHECK:STDOUT:   %Class: type = class_type @Class, @Class(%T.loc41_30) [template = %Class (constants.%Class)]
// CHECK:STDOUT:   %pattern_type.loc41_30: type = pattern_type %Class [template = %pattern_type.loc41_30 (constants.%pattern_type.28f)]
// CHECK:STDOUT:   %self.param_patt.loc41_30.2: @Class.G.loc41.%pattern_type.loc41_30 (%pattern_type.28f) = value_param_pattern [template = %self.param_patt.loc41_30.2 (constants.%self.param_patt)]
// CHECK:STDOUT:   %self.patt.loc41_30.2: @Class.G.loc41.%pattern_type.loc41_30 (%pattern_type.28f) = wrapper_binding_pattern self, %self.param_patt.loc41_30.2 [template = %self.patt.loc41_30.2 (constants.%self.patt)]
// CHECK:STDOUT:   %.loc41_40.1: <instruction> = access_member_action %T.ref, U [template]
// CHECK:STDOUT:   %.loc41_40.2: type = type_of_inst %.loc41_40.1 [template = %.loc41_40.2 (constants.%.eff391.4)]
// CHECK:STDOUT:   %.loc41_40.3: @Class.G.loc41.%.loc41_40.2 (%.eff391.4) = splice_inst %.loc41_40.1 [template = %.loc41_40.3 (constants.%.b66113.4)]
// CHECK:STDOUT:   %.loc41_40.4: <instruction> = convert_to_value_action %.loc41_40.8, type [template]
// CHECK:STDOUT:   %.loc41_40.5: type = splice_inst %.loc41_40.4 [template = %.loc41_40.5 (constants.%.942bfe.4)]
// CHECK:STDOUT:   %.loc41_40.6: Core.Form = init_form %.loc41_40.5 [template = %.loc41_40.6 (constants.%.937168.3)]
// CHECK:STDOUT:   %pattern_type.loc41_40: type = pattern_type %.loc41_40.5 [template = %pattern_type.loc41_40 (constants.%pattern_type.23a627.4)]
// CHECK:STDOUT:   %return.param_patt.loc41_40.2: @Class.G.loc41.%pattern_type.loc41_40 (%pattern_type.23a627.4) = out_param_pattern [template = %return.param_patt.loc41_40.2 (constants.%return.param_patt.4b4594.3)]
// CHECK:STDOUT:   %return.patt.loc41_36.2: @Class.G.loc41.%pattern_type.loc41_40 (%pattern_type.23a627.4) = return_slot_pattern %return.param_patt.loc41_40.2, %.loc41_40.5 [template = %return.patt.loc41_36.2 (constants.%return.patt.f148c7.3)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc41_30: <witness> = require_complete_type %Class [template = %require_complete.loc41_30 (constants.%require_complete.ac0)]
// CHECK:STDOUT:   %require_complete.loc41_36: <witness> = require_complete_type %.loc41_40.5 [template = %require_complete.loc41_36 (constants.%require_complete.a9be6c.3)]
// CHECK:STDOUT:   %.loc42_14.3: <instruction> = access_member_action %self.ref, n [template]
// CHECK:STDOUT:   %.loc42_14.4: type = type_of_inst %.loc42_14.3 [template = %.loc42_14.4 (constants.%.237)]
// CHECK:STDOUT:   %.loc42_14.5: @Class.G.loc41.%.loc42_14.4 (%.237) = splice_inst %.loc42_14.3 [template = %.loc42_14.5 (constants.%.f96)]
// CHECK:STDOUT:   %.loc42_16.2: %tuple.type = initialize_action %.loc42_14.2, %.loc41_40.5, %return.param, none, false [template]
// CHECK:STDOUT:   %tuple.elem0: <instruction> = tuple_access %.loc42_16.2, element0 [template]
// CHECK:STDOUT:   %.loc42_16.3: @Class.G.loc41.%.loc41_40.5 (%.942bfe.4) = splice_inst %tuple.elem0 [template = %.loc42_16.3 (constants.%.f9c957.2)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%self.param: @Class.G.loc41.%Class (%Class)) -> out %return.param: @Class.G.loc41.%.loc41_40.5 (%.942bfe.4) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %self.ref: @Class.G.loc41.%Class (%Class) = name_ref self, %self
// CHECK:STDOUT:     %.loc42_14.1: type = type_of_inst %.loc42_14.3 [template = %.loc42_14.4 (constants.%.237)]
// CHECK:STDOUT:     %.loc42_14.2: @Class.G.loc41.%.loc42_14.4 (%.237) = splice_inst %.loc42_14.3 [template = %.loc42_14.5 (constants.%.f96)]
// CHECK:STDOUT:     %.loc42_16.1: @Class.G.loc41.%.loc41_40.5 (%.942bfe.4) = splice_inst %tuple.elem0 [template = %.loc42_16.3 (constants.%.f9c957.2)]
// CHECK:STDOUT:     return %.loc42_16.1 to %return.param
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Class(constants.%T) {
// CHECK:STDOUT:   %T.patt.loc5_23.2 => constants.%T.patt
// CHECK:STDOUT:   %T.loc5_23.1 => constants.%T
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Class.F.type => constants.%Class.F.type.30a249.1
// CHECK:STDOUT:   %Class.F => constants.%Class.F.4883b3.1
// CHECK:STDOUT:   %Class.G.type => constants.%Class.G.type.f7c942.1
// CHECK:STDOUT:   %Class.G => constants.%Class.G.05f5b3.1
// CHECK:STDOUT:   %require_complete => constants.%require_complete.944
// CHECK:STDOUT:   %Class => constants.%Class
// CHECK:STDOUT:   %Class.elem => constants.%Class.elem
// CHECK:STDOUT:   %struct_type.n => constants.%struct_type.n
// CHECK:STDOUT:   %complete_type.loc9_1.2 => constants.%complete_type
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Class.F.loc6(constants.%T) {
// CHECK:STDOUT:   %T => constants.%T
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.51d
// CHECK:STDOUT:   %n.param_patt.loc6_9.2 => constants.%n.param_patt.fb2
// CHECK:STDOUT:   %n.patt.loc6_9.2 => constants.%n.patt.955
// CHECK:STDOUT:   %.loc6_17.1 => constants.%.184
// CHECK:STDOUT:   %return.param_patt.loc6_17.2 => constants.%return.param_patt.41d
// CHECK:STDOUT:   %return.patt.loc6_14.2 => constants.%return.patt.b39
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Class.G.loc7(constants.%T) {
// CHECK:STDOUT:   %T => constants.%T
// CHECK:STDOUT:   %Class => constants.%Class
// CHECK:STDOUT:   %pattern_type.loc7_8 => constants.%pattern_type.28f
// CHECK:STDOUT:   %self.param_patt.loc7_8.2 => constants.%self.param_patt
// CHECK:STDOUT:   %self.patt.loc7_8.2 => constants.%self.patt
// CHECK:STDOUT:   %.loc7_17.1 => constants.%.184
// CHECK:STDOUT:   %pattern_type.loc7_17 => constants.%pattern_type.51d
// CHECK:STDOUT:   %return.param_patt.loc7_17.2 => constants.%return.param_patt.41d
// CHECK:STDOUT:   %return.patt.loc7_14.2 => constants.%return.patt.b39
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Class.F.loc25(constants.%T) {
// CHECK:STDOUT:   %T.loc25_33 => constants.%T
// CHECK:STDOUT:   %.loc25_34.1 => constants.%.9af
// CHECK:STDOUT:   %.loc25_34.2 => constants.%.eff391.3
// CHECK:STDOUT:   %.loc25_34.3 => constants.%.b66113.3
// CHECK:STDOUT:   %.loc25_34.4 => constants.%.80d
// CHECK:STDOUT:   %.loc25_34.5 => constants.%.942bfe.3
// CHECK:STDOUT:   %pattern_type.loc25_31 => constants.%pattern_type.23a627.3
// CHECK:STDOUT:   %n.param_patt.loc25_31.2 => constants.%n.param_patt.b93aa9.2
// CHECK:STDOUT:   %n.patt.loc25_31.2 => constants.%n.patt.1a5c4f.2
// CHECK:STDOUT:   %.loc25_42.1 => constants.%.9af
// CHECK:STDOUT:   %.loc25_42.2 => constants.%.eff391.3
// CHECK:STDOUT:   %.loc25_42.3 => constants.%.b66113.3
// CHECK:STDOUT:   %.loc25_42.4 => constants.%.80d
// CHECK:STDOUT:   %.loc25_42.5 => constants.%.942bfe.3
// CHECK:STDOUT:   %.loc25_42.6 => constants.%.937168.2
// CHECK:STDOUT:   %pattern_type.loc25_42 => constants.%pattern_type.23a627.3
// CHECK:STDOUT:   %return.param_patt.loc25_42.2 => constants.%return.param_patt.4b4594.2
// CHECK:STDOUT:   %return.patt.loc25_38.2 => constants.%return.patt.f148c7.2
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Class.G.loc41(constants.%T) {
// CHECK:STDOUT:   %T.loc41_30 => constants.%T
// CHECK:STDOUT:   %Class => constants.%Class
// CHECK:STDOUT:   %pattern_type.loc41_30 => constants.%pattern_type.28f
// CHECK:STDOUT:   %self.param_patt.loc41_30.2 => constants.%self.param_patt
// CHECK:STDOUT:   %self.patt.loc41_30.2 => constants.%self.patt
// CHECK:STDOUT:   %.loc41_40.1 => constants.%.9af
// CHECK:STDOUT:   %.loc41_40.2 => constants.%.eff391.3
// CHECK:STDOUT:   %.loc41_40.3 => constants.%.b66113.3
// CHECK:STDOUT:   %.loc41_40.4 => constants.%.80d
// CHECK:STDOUT:   %.loc41_40.5 => constants.%.942bfe.3
// CHECK:STDOUT:   %.loc41_40.6 => constants.%.937168.2
// CHECK:STDOUT:   %pattern_type.loc41_40 => constants.%pattern_type.23a627.3
// CHECK:STDOUT:   %return.param_patt.loc41_40.2 => constants.%return.param_patt.4b4594.2
// CHECK:STDOUT:   %return.patt.loc41_36.2 => constants.%return.patt.f148c7.2
// CHECK:STDOUT: }
// CHECK:STDOUT:
