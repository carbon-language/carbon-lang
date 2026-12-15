// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/primitives.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/where_expr/dot_self_index.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/where_expr/dot_self_index.carbon

interface Empty(W: type) {
  let A: type;
}

// T has index 0
// .Self has index invalid, not 1
// V has index 1, does not match .Self
//@dump-sem-ir-begin
fn H(generic T: type, unused U: Empty(T) where .A = T*, unused generic V: type) {}
//@dump-sem-ir-end

fn G(U: Empty(i32) where .A = i32*) {
  H(i32, U, bool);
}

// CHECK:STDOUT: --- dot_self_index.carbon = $dot_self_index
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %.Self.frozen.e58: type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.e48: type = pattern_type type [concrete]
// CHECK:STDOUT:   %Empty.type.c52: type = generic_interface_type @Empty [concrete]
// CHECK:STDOUT:   %Empty.generic: %Empty.type.c52 = struct_value () [concrete]
// CHECK:STDOUT:   %T.patt: %pattern_type.e48 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T: type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %Empty.type.4d9c9b.2: type = facet_type <@Empty, @Empty(%T)> [symbolic]
// CHECK:STDOUT:   %.Self.frozen.b51: %Empty.type.4d9c9b.2 = symbolic_binding .Self [symbolic]
// CHECK:STDOUT:   %Empty.assoc_type.52a113.2: type = assoc_entity_type @Empty, @Empty(%T) [symbolic]
// CHECK:STDOUT:   %assoc0.280be6.2: %Empty.assoc_type.52a113.2 = assoc_entity element0, @Empty.WithSelf.%A [symbolic]
// CHECK:STDOUT:   %.Self.frozen.as_type.da5: type = facet_access_type %.Self.frozen.b51 [symbolic]
// CHECK:STDOUT:   %rewrite.payload.734: <rewrite_target_payload> = rewrite_target_payload %.Self.frozen.b51, @Empty, @Empty(%T) [symbolic]
// CHECK:STDOUT:   %rewrite.elem0.143: type = rewrite_target %rewrite.payload.734, element0 [symbolic]
// CHECK:STDOUT:   %ptr.e8f: type = ptr_type %T [symbolic]
// CHECK:STDOUT:   %.Self.b8f: %Empty.type.4d9c9b.2 = symbolic_binding .Self [symbolic]
// CHECK:STDOUT:   %rewrite.payload.da7: <rewrite_target_payload> = rewrite_target_payload %.Self.b8f, @Empty, @Empty(%T) [symbolic]
// CHECK:STDOUT:   %rewrite.elem0.ae5: type = rewrite_target %rewrite.payload.da7, element0 [symbolic]
// CHECK:STDOUT:   %Empty_where.type.01e: type = facet_type <@Empty, @Empty(%T) where %rewrite.elem0.ae5 = %ptr.e8f> [symbolic]
// CHECK:STDOUT:   %pattern_type.f3d: type = pattern_type %Empty_where.type.01e [symbolic]
// CHECK:STDOUT:   %U.param_patt.ebf: %pattern_type.f3d = value_param_pattern [symbolic]
// CHECK:STDOUT:   %U.patt.d08: %pattern_type.f3d = wrapper_binding_pattern U, %U.param_patt.ebf [symbolic]
// CHECK:STDOUT:   %V.patt: %pattern_type.e48 = symbolic_binding_pattern V, 1 [symbolic]
// CHECK:STDOUT:   %V: type = symbolic_binding V, 1 [symbolic]
// CHECK:STDOUT:   %H.type: type = fn_type @H [concrete]
// CHECK:STDOUT:   %H: %H.type = struct_value () [concrete]
// CHECK:STDOUT:   %require_complete.871: <witness> = require_complete_type %Empty_where.type.01e [symbolic]
// CHECK:STDOUT:   %int_32: Core.IntLiteral = int_value 32 [concrete]
// CHECK:STDOUT:   %i32: type = class_type @Int, @Int(%int_32) [concrete]
// CHECK:STDOUT:   %Empty.type.b34: type = facet_type <@Empty, @Empty(%i32)> [concrete]
// CHECK:STDOUT:   %.Self.frozen.d3a: %Empty.type.b34 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %ptr.a17: type = ptr_type %i32 [concrete]
// CHECK:STDOUT:   %.Self.1d1: %Empty.type.b34 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.payload.fb0: <rewrite_target_payload> = rewrite_target_payload %.Self.1d1, @Empty, @Empty(%i32) [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.5c8: type = rewrite_target %rewrite.payload.fb0, element0 [symbolic_self]
// CHECK:STDOUT:   %Empty_where.type.eba: type = facet_type <@Empty, @Empty(%i32) where %rewrite.elem0.5c8 = %ptr.a17> [concrete]
// CHECK:STDOUT:   %pattern_type.190: type = pattern_type %Empty_where.type.eba [concrete]
// CHECK:STDOUT:   %U.param_patt.cc8: %pattern_type.190 = value_param_pattern [concrete]
// CHECK:STDOUT:   %U.patt.b559cd.2: %pattern_type.190 = wrapper_binding_pattern U, %U.param_patt.cc8 [concrete]
// CHECK:STDOUT:   %complete_type.475: <witness> = complete_type_witness %Empty_where.type.eba [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   %H.decl: %H.type = fn_decl @H [concrete = constants.%H] {
// CHECK:STDOUT:     %T.patt.loc21_15.1: %pattern_type.e48 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc21_15.2 (constants.%T.patt)]
// CHECK:STDOUT:     %U.param_patt.loc21_31.1: @H.%pattern_type (%pattern_type.f3d) = value_param_pattern [symbolic = %U.param_patt.loc21_31.2 (constants.%U.param_patt.ebf)]
// CHECK:STDOUT:     %U.patt.loc21_31.1: @H.%pattern_type (%pattern_type.f3d) = wrapper_binding_pattern U, %U.param_patt.loc21_31.1 [symbolic = %U.patt.loc21_31.2 (constants.%U.patt.d08)]
// CHECK:STDOUT:     %V.patt.loc21_73.1: %pattern_type.e48 = symbolic_binding_pattern V, 1 [symbolic = %V.patt.loc21_73.2 (constants.%V.patt)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %.loc21_17.1: type = splice_block %.loc21_17.2 [concrete = type] {
// CHECK:STDOUT:       %.Self.frozen.loc21_15: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.e58]
// CHECK:STDOUT:       %.loc21_17.2: type = type_literal type [concrete = type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc21_15.2: type = symbolic_binding T, 0 [symbolic = %T.loc21_15.1 (constants.%T)]
// CHECK:STDOUT:     %U.param: @H.%Empty_where.type (%Empty_where.type.01e) = value_param call_param0
// CHECK:STDOUT:     %.loc21_42.1: type = splice_block %.loc21_42.2 [symbolic = %Empty_where.type (constants.%Empty_where.type.01e)] {
// CHECK:STDOUT:       %Empty.ref: %Empty.type.c52 = name_ref Empty, file.%Empty.decl [concrete = constants.%Empty.generic]
// CHECK:STDOUT:       %T.ref.loc21_39: type = name_ref T, %T.loc21_15.2 [symbolic = %T.loc21_15.1 (constants.%T)]
// CHECK:STDOUT:       %Empty.type.loc21_40.2: type = facet_type <@Empty, @Empty(constants.%T)> [symbolic = %Empty.type.loc21_40.1 (constants.%Empty.type.4d9c9b.2)]
// CHECK:STDOUT:       %.Self.frozen.loc21_42.2: @H.%Empty.type.loc21_40.1 (%Empty.type.4d9c9b.2) = symbolic_binding .Self [symbolic = %.Self.frozen.loc21_42.1 (constants.%.Self.frozen.b51)]
// CHECK:STDOUT:       %base_facet_type = requirement_base_facet_type %Empty.type.loc21_40.2 [concrete]
// CHECK:STDOUT:       %.Self.ref: %Empty.type.4d9c9b.2 = name_ref .Self, %.Self.frozen.loc21_42.2 [symbolic = constants.%.Self.frozen.b51]
// CHECK:STDOUT:       %.Self.as_type: type = facet_access_type %.Self.ref [symbolic = constants.%.Self.frozen.as_type.da5]
// CHECK:STDOUT:       %.loc21_48.1: type = converted %.Self.ref, %.Self.as_type [symbolic = constants.%.Self.frozen.as_type.da5]
// CHECK:STDOUT:       %.loc21_48.2: %Empty.assoc_type.52a113.2 = specific_constant @A.%assoc0, @Empty.WithSelf(constants.%T, constants.%.Self.frozen.b51) [symbolic = constants.%assoc0.280be6.2]
// CHECK:STDOUT:       %A.ref: %Empty.assoc_type.52a113.2 = name_ref A, %.loc21_48.2 [symbolic = constants.%assoc0.280be6.2]
// CHECK:STDOUT:       %rewrite.payload.loc21_48.1: <rewrite_target_payload> = rewrite_target_payload constants.%.Self.frozen.b51, @Empty, @Empty(constants.%T) [symbolic = constants.%rewrite.payload.734]
// CHECK:STDOUT:       %rewrite.elem0.loc21_48.1: type = rewrite_target %rewrite.payload.loc21_48.1, element0 [symbolic = constants.%rewrite.elem0.143]
// CHECK:STDOUT:       %T.ref.loc21_53: type = name_ref T, %T.loc21_15.2 [symbolic = constants.%T]
// CHECK:STDOUT:       %ptr.loc21_54: type = ptr_type %T.ref.loc21_53 [symbolic = constants.%ptr.e8f]
// CHECK:STDOUT:       %rewrite.loc21_51.1 = requirement_rewrite %rewrite.elem0.loc21_48.1, %ptr.loc21_54 [concrete]
// CHECK:STDOUT:       %rewrite.payload.loc21_48.2: <rewrite_target_payload> = rewrite_target_payload constants.%.Self.b8f, @Empty, @Empty(constants.%T) [symbolic = constants.%rewrite.payload.da7]
// CHECK:STDOUT:       %rewrite.elem0.loc21_48.2: type = rewrite_target %rewrite.payload.loc21_48.2, element0 [symbolic = constants.%rewrite.elem0.ae5]
// CHECK:STDOUT:       %rewrite.loc21_51.2 = requirement_rewrite %rewrite.elem0.loc21_48.2, %ptr.loc21_54 [concrete]
// CHECK:STDOUT:       %.loc21_42.2: type = where_expr [symbolic = %Empty_where.type (constants.%Empty_where.type.01e)] {
// CHECK:STDOUT:         %base_facet_type = requirement_base_facet_type %Empty.type.loc21_40.2 [concrete]
// CHECK:STDOUT:         %rewrite.loc21_51.2 = requirement_rewrite %rewrite.elem0.loc21_48.2, %ptr.loc21_54 [concrete]
// CHECK:STDOUT:       }
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %U: @H.%Empty_where.type (%Empty_where.type.01e) = wrapper_binding U, %U.param
// CHECK:STDOUT:     %.loc21_75.1: type = splice_block %.loc21_75.2 [concrete = type] {
// CHECK:STDOUT:       %.Self.frozen.loc21_73: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.e58]
// CHECK:STDOUT:       %.loc21_75.2: type = type_literal type [concrete = type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %V.loc21_73.2: type = symbolic_binding V, 1 [symbolic = %V.loc21_73.1 (constants.%V)]
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @H(%T.loc21_15.2: type, %V.loc21_73.2: type) {
// CHECK:STDOUT:   %T.patt.loc21_15.2: %pattern_type.e48 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc21_15.2 (constants.%T.patt)]
// CHECK:STDOUT:   %T.loc21_15.1: type = symbolic_binding T, 0 [symbolic = %T.loc21_15.1 (constants.%T)]
// CHECK:STDOUT:   %Empty.type.loc21_40.1: type = facet_type <@Empty, @Empty(%T.loc21_15.1)> [symbolic = %Empty.type.loc21_40.1 (constants.%Empty.type.4d9c9b.2)]
// CHECK:STDOUT:   %.Self.frozen.loc21_42.1: @H.%Empty.type.loc21_40.1 (%Empty.type.4d9c9b.2) = symbolic_binding .Self [symbolic = %.Self.frozen.loc21_42.1 (constants.%.Self.frozen.b51)]
// CHECK:STDOUT:   %.Self: @H.%Empty.type.loc21_40.1 (%Empty.type.4d9c9b.2) = symbolic_binding .Self [symbolic = %.Self (constants.%.Self.b8f)]
// CHECK:STDOUT:   %rewrite.payload.loc21_42: <rewrite_target_payload> = rewrite_target_payload %.Self, @Empty, @Empty(%T.loc21_15.1) [symbolic = %rewrite.payload.loc21_42 (constants.%rewrite.payload.da7)]
// CHECK:STDOUT:   %rewrite.elem0.loc21_42: type = rewrite_target %rewrite.payload.loc21_42, element0 [symbolic = %rewrite.elem0.loc21_42 (constants.%rewrite.elem0.ae5)]
// CHECK:STDOUT:   %ptr.loc21_42: type = ptr_type %T.loc21_15.1 [symbolic = %ptr.loc21_42 (constants.%ptr.e8f)]
// CHECK:STDOUT:   %Empty_where.type: type = facet_type <@Empty, @Empty(%T.loc21_15.1) where %rewrite.elem0.loc21_42 = %ptr.loc21_42> [symbolic = %Empty_where.type (constants.%Empty_where.type.01e)]
// CHECK:STDOUT:   %pattern_type: type = pattern_type %Empty_where.type [symbolic = %pattern_type (constants.%pattern_type.f3d)]
// CHECK:STDOUT:   %U.param_patt.loc21_31.2: @H.%pattern_type (%pattern_type.f3d) = value_param_pattern [symbolic = %U.param_patt.loc21_31.2 (constants.%U.param_patt.ebf)]
// CHECK:STDOUT:   %U.patt.loc21_31.2: @H.%pattern_type (%pattern_type.f3d) = wrapper_binding_pattern U, %U.param_patt.loc21_31.2 [symbolic = %U.patt.loc21_31.2 (constants.%U.patt.d08)]
// CHECK:STDOUT:   %V.patt.loc21_73.2: %pattern_type.e48 = symbolic_binding_pattern V, 1 [symbolic = %V.patt.loc21_73.2 (constants.%V.patt)]
// CHECK:STDOUT:   %V.loc21_73.1: type = symbolic_binding V, 1 [symbolic = %V.loc21_73.1 (constants.%V)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete: <witness> = require_complete_type %Empty_where.type [symbolic = %require_complete (constants.%require_complete.871)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%U.param: @H.%Empty_where.type (%Empty_where.type.01e)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     return
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @H(constants.%T, constants.%V) {
// CHECK:STDOUT:   %T.patt.loc21_15.2 => constants.%T.patt
// CHECK:STDOUT:   %T.loc21_15.1 => constants.%T
// CHECK:STDOUT:   %Empty.type.loc21_40.1 => constants.%Empty.type.4d9c9b.2
// CHECK:STDOUT:   %.Self.frozen.loc21_42.1 => constants.%.Self.frozen.b51
// CHECK:STDOUT:   %.Self => constants.%.Self.b8f
// CHECK:STDOUT:   %rewrite.payload.loc21_42 => constants.%rewrite.payload.da7
// CHECK:STDOUT:   %rewrite.elem0.loc21_42 => constants.%rewrite.elem0.ae5
// CHECK:STDOUT:   %ptr.loc21_42 => constants.%ptr.e8f
// CHECK:STDOUT:   %Empty_where.type => constants.%Empty_where.type.01e
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.f3d
// CHECK:STDOUT:   %U.param_patt.loc21_31.2 => constants.%U.param_patt.ebf
// CHECK:STDOUT:   %U.patt.loc21_31.2 => constants.%U.patt.d08
// CHECK:STDOUT:   %V.patt.loc21_73.2 => constants.%V.patt
// CHECK:STDOUT:   %V.loc21_73.1 => constants.%V
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @H(constants.%i32, bool) {
// CHECK:STDOUT:   %T.patt.loc21_15.2 => constants.%T.patt
// CHECK:STDOUT:   %T.loc21_15.1 => constants.%i32
// CHECK:STDOUT:   %Empty.type.loc21_40.1 => constants.%Empty.type.b34
// CHECK:STDOUT:   %.Self.frozen.loc21_42.1 => constants.%.Self.frozen.d3a
// CHECK:STDOUT:   %.Self => constants.%.Self.1d1
// CHECK:STDOUT:   %rewrite.payload.loc21_42 => constants.%rewrite.payload.fb0
// CHECK:STDOUT:   %rewrite.elem0.loc21_42 => constants.%rewrite.elem0.5c8
// CHECK:STDOUT:   %ptr.loc21_42 => constants.%ptr.a17
// CHECK:STDOUT:   %Empty_where.type => constants.%Empty_where.type.eba
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.190
// CHECK:STDOUT:   %U.param_patt.loc21_31.2 => constants.%U.param_patt.cc8
// CHECK:STDOUT:   %U.patt.loc21_31.2 => constants.%U.patt.b559cd.2
// CHECK:STDOUT:   %V.patt.loc21_73.2 => constants.%V.patt
// CHECK:STDOUT:   %V.loc21_73.1 => bool
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete => constants.%complete_type.475
// CHECK:STDOUT: }
// CHECK:STDOUT:
