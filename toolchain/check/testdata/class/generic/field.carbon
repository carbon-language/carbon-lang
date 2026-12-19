// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/int.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/class/generic/field.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/class/generic/field.carbon

// --- field.carbon

library "[[@TEST_NAME]]";

//@dump-sem-ir-begin
class Class(T: type) {
  var x: T;
}

fn F(c: Class(i32)) -> i32 {
  return c.x;
}

fn G(generic T: Core.Copy, c: Class(T)) -> T {
  return c.x;
}

fn H(generic U: Core.Copy, c: Class(U)) -> U {
  return c.x;
}
//@dump-sem-ir-end


// CHECK:STDOUT: --- field.carbon = $field
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %.Self.frozen: type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.900: type = pattern_type type [concrete]
// CHECK:STDOUT:   %T.patt.081: %pattern_type.900 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.67d: type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %Class.type: type = parameterized_class_name_type @Class [concrete]
// CHECK:STDOUT:   %Class.generic: %Class.type = struct_value () [concrete]
// CHECK:STDOUT:   %Class.d96: type = class_type @Class, @Class(%T.67d) [symbolic]
// CHECK:STDOUT:   %require_complete.944: <witness> = require_complete_type %T.67d [symbolic]
// CHECK:STDOUT:   %Class.elem.ea7: type = unbound_element_type %Class.d96, %T.67d [symbolic]
// CHECK:STDOUT:   %struct_type.x.0c5: type = struct_type {.x: %T.67d} [symbolic]
// CHECK:STDOUT:   %complete_type.735: <witness> = complete_type_witness %struct_type.x.0c5 [symbolic]
// CHECK:STDOUT:   %int_32: Core.IntLiteral = int_value 32 [concrete]
// CHECK:STDOUT:   %Int.type: type = parameterized_class_name_type @Int [concrete]
// CHECK:STDOUT:   %Int.generic: %Int.type = struct_value () [concrete]
// CHECK:STDOUT:   %N: Core.IntLiteral = symbolic_binding N, 0 [symbolic]
// CHECK:STDOUT:   %i32: type = class_type @Int, @Int(%int_32) [concrete]
// CHECK:STDOUT:   %Class.864: type = class_type @Class, @Class(%i32) [concrete]
// CHECK:STDOUT:   %pattern_type.aaa: type = pattern_type %Class.864 [concrete]
// CHECK:STDOUT:   %c.param_patt.fb4: %pattern_type.aaa = value_param_pattern [concrete]
// CHECK:STDOUT:   %c.patt.e82: %pattern_type.aaa = wrapper_binding_pattern c, %c.param_patt.fb4 [concrete]
// CHECK:STDOUT:   %.0b3: Core.Form = init_form %i32 [concrete]
// CHECK:STDOUT:   %pattern_type.d94: type = pattern_type %i32 [concrete]
// CHECK:STDOUT:   %return.param_patt.299: %pattern_type.d94 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.6fa: %pattern_type.d94 = return_slot_pattern %return.param_patt.299, %i32 [concrete]
// CHECK:STDOUT:   %F.type: type = fn_type @F [concrete]
// CHECK:STDOUT:   %F: %F.type = struct_value () [concrete]
// CHECK:STDOUT:   %i32.builtin: type = int_type signed, %int_32 [concrete]
// CHECK:STDOUT:   %complete_type.f8a: <witness> = complete_type_witness %i32.builtin [concrete]
// CHECK:STDOUT:   %Class.elem.5db: type = unbound_element_type %Class.864, %i32 [concrete]
// CHECK:STDOUT:   %struct_type.x.991: type = struct_type {.x: %i32} [concrete]
// CHECK:STDOUT:   %complete_type.c49: <witness> = complete_type_witness %struct_type.x.991 [concrete]
// CHECK:STDOUT:   %Copy.type: type = facet_type <@Copy> [concrete]
// CHECK:STDOUT:   %Int.as.Copy.impl.Op.type.0b6: type = fn_type @Int.as.Copy.impl.Op, @Int.as.Copy.impl(%N) [symbolic]
// CHECK:STDOUT:   %Int.as.Copy.impl.Op.6c9: %Int.as.Copy.impl.Op.type.0b6 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.19b: %Copy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type: type = facet_access_type %T.19b [symbolic]
// CHECK:STDOUT:   %pattern_type.e86: type = pattern_type %Copy.type [concrete]
// CHECK:STDOUT:   %T.patt.104: %pattern_type.e86 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %Copy.lookup_impl_witness.ea2551.1: <witness> = lookup_impl_witness %T.19b, @Copy [symbolic]
// CHECK:STDOUT:   %Copy.WithSelf.Op.type.134a52.2: type = fn_type @Copy.WithSelf.Op, @Copy.WithSelf(%T.19b) [symbolic]
// CHECK:STDOUT:   %.c30d18.1: type = fn_type_with_self_type %Copy.WithSelf.Op.type.134a52.2, %T.19b [symbolic]
// CHECK:STDOUT:   %impl.elem0.0d18fe.1: %.c30d18.1 = impl_witness_access %Copy.lookup_impl_witness.ea2551.1, element0 [symbolic]
// CHECK:STDOUT:   %pattern_type.178455.2: type = pattern_type %T.as_type [symbolic]
// CHECK:STDOUT:   %.9e09e2.2: Core.Form = init_form %T.as_type [symbolic]
// CHECK:STDOUT:   %return.param_patt.ebedb1.2: %pattern_type.178455.2 = out_param_pattern [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.8acc5a.1: <specific function> = specific_impl_function %impl.elem0.0d18fe.1, @Copy.WithSelf.Op(%T.19b) [symbolic]
// CHECK:STDOUT:   %require_complete.51989d.1: <witness> = require_complete_type %T.as_type [symbolic]
// CHECK:STDOUT:   %Copy.impl_witness.f47e: <witness> = impl_witness imports.%Copy.impl_witness_table.15c, @Int.as.Copy.impl(%int_32) [concrete]
// CHECK:STDOUT:   %Copy.facet: %Copy.type = facet_value %i32, (%Copy.impl_witness.f47e) [concrete]
// CHECK:STDOUT:   %Copy.WithSelf.Op.type.5a0: type = fn_type @Copy.WithSelf.Op, @Copy.WithSelf(%Copy.facet) [concrete]
// CHECK:STDOUT:   %.5f9: type = fn_type_with_self_type %Copy.WithSelf.Op.type.5a0, %Copy.facet [concrete]
// CHECK:STDOUT:   %Int.as.Copy.impl.Op.type.070: type = fn_type @Int.as.Copy.impl.Op, @Int.as.Copy.impl(%int_32) [concrete]
// CHECK:STDOUT:   %Int.as.Copy.impl.Op.d56: %Int.as.Copy.impl.Op.type.070 = struct_value () [concrete]
// CHECK:STDOUT:   %Int.as.Copy.impl.Op.specific_fn: <specific function> = specific_function %Int.as.Copy.impl.Op.d56, @Int.as.Copy.impl.Op(%int_32) [concrete]
// CHECK:STDOUT:   %Class.396f1d.1: type = class_type @Class, @Class(%T.as_type) [symbolic]
// CHECK:STDOUT:   %pattern_type.a7d015.1: type = pattern_type %Class.396f1d.1 [symbolic]
// CHECK:STDOUT:   %c.param_patt.68c091.1: %pattern_type.a7d015.1 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %c.patt.1912e5.1: %pattern_type.a7d015.1 = wrapper_binding_pattern c, %c.param_patt.68c091.1 [symbolic]
// CHECK:STDOUT:   %return.patt.925720.1: %pattern_type.178455.2 = return_slot_pattern %return.param_patt.ebedb1.2, %T.as_type [symbolic]
// CHECK:STDOUT:   %G.type: type = fn_type @G [concrete]
// CHECK:STDOUT:   %G: %G.type = struct_value () [concrete]
// CHECK:STDOUT:   %Class.elem.4e71ee.1: type = unbound_element_type %Class.396f1d.1, %T.as_type [symbolic]
// CHECK:STDOUT:   %struct_type.x.d72302.1: type = struct_type {.x: %T.as_type} [symbolic]
// CHECK:STDOUT:   %complete_type.95e95e.1: <witness> = complete_type_witness %struct_type.x.d72302.1 [symbolic]
// CHECK:STDOUT:   %require_complete.257e94.1: <witness> = require_complete_type %Class.396f1d.1 [symbolic]
// CHECK:STDOUT:   %U.patt.104: %pattern_type.e86 = symbolic_binding_pattern U, 0 [symbolic]
// CHECK:STDOUT:   %U.19b: %Copy.type = symbolic_binding U, 0 [symbolic]
// CHECK:STDOUT:   %U.as_type.5ce: type = facet_access_type %U.19b [symbolic]
// CHECK:STDOUT:   %Class.396f1d.2: type = class_type @Class, @Class(%U.as_type.5ce) [symbolic]
// CHECK:STDOUT:   %pattern_type.a7d015.2: type = pattern_type %Class.396f1d.2 [symbolic]
// CHECK:STDOUT:   %c.param_patt.68c091.2: %pattern_type.a7d015.2 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %c.patt.1912e5.2: %pattern_type.a7d015.2 = wrapper_binding_pattern c, %c.param_patt.68c091.2 [symbolic]
// CHECK:STDOUT:   %.9e09e2.3: Core.Form = init_form %U.as_type.5ce [symbolic]
// CHECK:STDOUT:   %pattern_type.178455.3: type = pattern_type %U.as_type.5ce [symbolic]
// CHECK:STDOUT:   %return.param_patt.ebedb1.3: %pattern_type.178455.3 = out_param_pattern [symbolic]
// CHECK:STDOUT:   %return.patt.925720.2: %pattern_type.178455.3 = return_slot_pattern %return.param_patt.ebedb1.3, %U.as_type.5ce [symbolic]
// CHECK:STDOUT:   %H.type: type = fn_type @H [concrete]
// CHECK:STDOUT:   %H: %H.type = struct_value () [concrete]
// CHECK:STDOUT:   %require_complete.51989d.2: <witness> = require_complete_type %U.as_type.5ce [symbolic]
// CHECK:STDOUT:   %Class.elem.4e71ee.2: type = unbound_element_type %Class.396f1d.2, %U.as_type.5ce [symbolic]
// CHECK:STDOUT:   %struct_type.x.d72302.2: type = struct_type {.x: %U.as_type.5ce} [symbolic]
// CHECK:STDOUT:   %complete_type.95e95e.2: <witness> = complete_type_witness %struct_type.x.d72302.2 [symbolic]
// CHECK:STDOUT:   %require_complete.257e94.2: <witness> = require_complete_type %Class.396f1d.2 [symbolic]
// CHECK:STDOUT:   %Copy.lookup_impl_witness.ea2551.2: <witness> = lookup_impl_witness %U.19b, @Copy [symbolic]
// CHECK:STDOUT:   %Copy.WithSelf.Op.type.134a52.3: type = fn_type @Copy.WithSelf.Op, @Copy.WithSelf(%U.19b) [symbolic]
// CHECK:STDOUT:   %.c30d18.2: type = fn_type_with_self_type %Copy.WithSelf.Op.type.134a52.3, %U.19b [symbolic]
// CHECK:STDOUT:   %impl.elem0.0d18fe.2: %.c30d18.2 = impl_witness_access %Copy.lookup_impl_witness.ea2551.2, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.8acc5a.2: <specific function> = specific_impl_function %impl.elem0.0d18fe.2, @Copy.WithSelf.Op(%U.19b) [symbolic]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .Int = %Core.Int
// CHECK:STDOUT:     .Copy = %Core.Copy
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.Int: %Int.type = import_ref Core//prelude/parts/int, Int, loaded [concrete = constants.%Int.generic]
// CHECK:STDOUT:   %Core.Copy: type = import_ref Core//prelude/parts/copy, Copy, loaded [concrete = constants.%Copy.type]
// CHECK:STDOUT:   %Core.import_ref.349: @Int.as.Copy.impl.%Int.as.Copy.impl.Op.type (%Int.as.Copy.impl.Op.type.0b6) = import_ref Core//prelude/parts/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.Copy.impl.%Int.as.Copy.impl.Op (constants.%Int.as.Copy.impl.Op.6c9)]
// CHECK:STDOUT:   %Copy.impl_witness_table.15c = impl_witness_table (%Core.import_ref.349), @Int.as.Copy.impl [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   %Class.decl: %Class.type = class_decl @Class [concrete = constants.%Class.generic] {
// CHECK:STDOUT:     %T.patt.loc5_14.1: %pattern_type.900 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc5_14.2 (constants.%T.patt.081)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %.loc5_16.1: type = splice_block %.loc5_16.2 [concrete = type] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %.loc5_16.2: type = type_literal type [concrete = type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc5_14.2: type = symbolic_binding T, 0 [symbolic = %T.loc5_14.1 (constants.%T.67d)]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %F.decl: %F.type = fn_decl @F [concrete = constants.%F] {
// CHECK:STDOUT:     %c.param_patt: %pattern_type.aaa = value_param_pattern [concrete = constants.%c.param_patt.fb4]
// CHECK:STDOUT:     %c.patt: %pattern_type.aaa = wrapper_binding_pattern c, %c.param_patt [concrete = constants.%c.patt.e82]
// CHECK:STDOUT:     %return.param_patt: %pattern_type.d94 = out_param_pattern [concrete = constants.%return.param_patt.299]
// CHECK:STDOUT:     %return.patt: %pattern_type.d94 = return_slot_pattern %return.param_patt, %i32.loc9_24 [concrete = constants.%return.patt.6fa]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %i32.loc9_24: type = type_literal constants.%i32 [concrete = constants.%i32]
// CHECK:STDOUT:     %.loc9_24: Core.Form = init_form %i32.loc9_24 [concrete = constants.%.0b3]
// CHECK:STDOUT:     %c.param: %Class.864 = value_param call_param0
// CHECK:STDOUT:     %.loc9_18: type = splice_block %Class [concrete = constants.%Class.864] {
// CHECK:STDOUT:       %Class.ref: %Class.type = name_ref Class, file.%Class.decl [concrete = constants.%Class.generic]
// CHECK:STDOUT:       %i32.loc9_15: type = type_literal constants.%i32 [concrete = constants.%i32]
// CHECK:STDOUT:       %Class: type = class_type @Class, @Class(constants.%i32) [concrete = constants.%Class.864]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %c: %Class.864 = wrapper_binding c, %c.param
// CHECK:STDOUT:     %return.param: ref %i32 = out_param call_param1
// CHECK:STDOUT:     %return: ref %i32 = return_slot %return.param
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %G.decl: %G.type = fn_decl @G [concrete = constants.%G] {
// CHECK:STDOUT:     %T.patt.loc13_15.1: %pattern_type.e86 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc13_15.2 (constants.%T.patt.104)]
// CHECK:STDOUT:     %c.param_patt.loc13_29.1: @G.%pattern_type.loc13_29 (%pattern_type.a7d015.1) = value_param_pattern [symbolic = %c.param_patt.loc13_29.2 (constants.%c.param_patt.68c091.1)]
// CHECK:STDOUT:     %c.patt.loc13_29.1: @G.%pattern_type.loc13_29 (%pattern_type.a7d015.1) = wrapper_binding_pattern c, %c.param_patt.loc13_29.1 [symbolic = %c.patt.loc13_29.2 (constants.%c.patt.1912e5.1)]
// CHECK:STDOUT:     %return.param_patt.loc13_44.1: @G.%pattern_type.loc13_44 (%pattern_type.178455.2) = out_param_pattern [symbolic = %return.param_patt.loc13_44.2 (constants.%return.param_patt.ebedb1.2)]
// CHECK:STDOUT:     %return.patt.loc13_41.1: @G.%pattern_type.loc13_44 (%pattern_type.178455.2) = return_slot_pattern %return.param_patt.loc13_44.1, %.loc13_44.3 [symbolic = %return.patt.loc13_41.2 (constants.%return.patt.925720.1)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %T.ref.loc13_44: %Copy.type = name_ref T, %T.loc13_15.2 [symbolic = %T.loc13_15.1 (constants.%T.19b)]
// CHECK:STDOUT:     %T.as_type.loc13_44: type = facet_access_type %T.ref.loc13_44 [symbolic = %T.as_type.loc13_38.1 (constants.%T.as_type)]
// CHECK:STDOUT:     %.loc13_44.3: type = converted %T.ref.loc13_44, %T.as_type.loc13_44 [symbolic = %T.as_type.loc13_38.1 (constants.%T.as_type)]
// CHECK:STDOUT:     %.loc13_44.4: Core.Form = init_form %.loc13_44.3 [symbolic = %.loc13_44.2 (constants.%.9e09e2.2)]
// CHECK:STDOUT:     %.loc13_21: type = splice_block %Copy.ref [concrete = constants.%Copy.type] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %Core.ref: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:       %Copy.ref: type = name_ref Copy, imports.%Core.Copy [concrete = constants.%Copy.type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc13_15.2: %Copy.type = symbolic_binding T, 0 [symbolic = %T.loc13_15.1 (constants.%T.19b)]
// CHECK:STDOUT:     %c.param: @G.%Class.loc13_38.1 (%Class.396f1d.1) = value_param call_param0
// CHECK:STDOUT:     %.loc13_38.1: type = splice_block %Class.loc13_38.2 [symbolic = %Class.loc13_38.1 (constants.%Class.396f1d.1)] {
// CHECK:STDOUT:       %Class.ref: %Class.type = name_ref Class, file.%Class.decl [concrete = constants.%Class.generic]
// CHECK:STDOUT:       %T.ref.loc13_37: %Copy.type = name_ref T, %T.loc13_15.2 [symbolic = %T.loc13_15.1 (constants.%T.19b)]
// CHECK:STDOUT:       %T.as_type.loc13_38.2: type = facet_access_type %T.ref.loc13_37 [symbolic = %T.as_type.loc13_38.1 (constants.%T.as_type)]
// CHECK:STDOUT:       %.loc13_38.2: type = converted %T.ref.loc13_37, %T.as_type.loc13_38.2 [symbolic = %T.as_type.loc13_38.1 (constants.%T.as_type)]
// CHECK:STDOUT:       %Class.loc13_38.2: type = class_type @Class, @Class(constants.%T.as_type) [symbolic = %Class.loc13_38.1 (constants.%Class.396f1d.1)]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %c: @G.%Class.loc13_38.1 (%Class.396f1d.1) = wrapper_binding c, %c.param
// CHECK:STDOUT:     %return.param: ref @G.%T.as_type.loc13_38.1 (%T.as_type) = out_param call_param1
// CHECK:STDOUT:     %return: ref @G.%T.as_type.loc13_38.1 (%T.as_type) = return_slot %return.param
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %H.decl: %H.type = fn_decl @H [concrete = constants.%H] {
// CHECK:STDOUT:     %U.patt.loc17_15.1: %pattern_type.e86 = symbolic_binding_pattern U, 0 [symbolic = %U.patt.loc17_15.2 (constants.%U.patt.104)]
// CHECK:STDOUT:     %c.param_patt.loc17_29.1: @H.%pattern_type.loc17_29 (%pattern_type.a7d015.2) = value_param_pattern [symbolic = %c.param_patt.loc17_29.2 (constants.%c.param_patt.68c091.2)]
// CHECK:STDOUT:     %c.patt.loc17_29.1: @H.%pattern_type.loc17_29 (%pattern_type.a7d015.2) = wrapper_binding_pattern c, %c.param_patt.loc17_29.1 [symbolic = %c.patt.loc17_29.2 (constants.%c.patt.1912e5.2)]
// CHECK:STDOUT:     %return.param_patt.loc17_44.1: @H.%pattern_type.loc17_44 (%pattern_type.178455.3) = out_param_pattern [symbolic = %return.param_patt.loc17_44.2 (constants.%return.param_patt.ebedb1.3)]
// CHECK:STDOUT:     %return.patt.loc17_41.1: @H.%pattern_type.loc17_44 (%pattern_type.178455.3) = return_slot_pattern %return.param_patt.loc17_44.1, %.loc17_44.3 [symbolic = %return.patt.loc17_41.2 (constants.%return.patt.925720.2)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %U.ref.loc17_44: %Copy.type = name_ref U, %U.loc17_15.2 [symbolic = %U.loc17_15.1 (constants.%U.19b)]
// CHECK:STDOUT:     %U.as_type.loc17_44: type = facet_access_type %U.ref.loc17_44 [symbolic = %U.as_type.loc17_38.1 (constants.%U.as_type.5ce)]
// CHECK:STDOUT:     %.loc17_44.3: type = converted %U.ref.loc17_44, %U.as_type.loc17_44 [symbolic = %U.as_type.loc17_38.1 (constants.%U.as_type.5ce)]
// CHECK:STDOUT:     %.loc17_44.4: Core.Form = init_form %.loc17_44.3 [symbolic = %.loc17_44.2 (constants.%.9e09e2.3)]
// CHECK:STDOUT:     %.loc17_21: type = splice_block %Copy.ref [concrete = constants.%Copy.type] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %Core.ref: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:       %Copy.ref: type = name_ref Copy, imports.%Core.Copy [concrete = constants.%Copy.type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %U.loc17_15.2: %Copy.type = symbolic_binding U, 0 [symbolic = %U.loc17_15.1 (constants.%U.19b)]
// CHECK:STDOUT:     %c.param: @H.%Class.loc17_38.1 (%Class.396f1d.2) = value_param call_param0
// CHECK:STDOUT:     %.loc17_38.1: type = splice_block %Class.loc17_38.2 [symbolic = %Class.loc17_38.1 (constants.%Class.396f1d.2)] {
// CHECK:STDOUT:       %Class.ref: %Class.type = name_ref Class, file.%Class.decl [concrete = constants.%Class.generic]
// CHECK:STDOUT:       %U.ref.loc17_37: %Copy.type = name_ref U, %U.loc17_15.2 [symbolic = %U.loc17_15.1 (constants.%U.19b)]
// CHECK:STDOUT:       %U.as_type.loc17_38.2: type = facet_access_type %U.ref.loc17_37 [symbolic = %U.as_type.loc17_38.1 (constants.%U.as_type.5ce)]
// CHECK:STDOUT:       %.loc17_38.2: type = converted %U.ref.loc17_37, %U.as_type.loc17_38.2 [symbolic = %U.as_type.loc17_38.1 (constants.%U.as_type.5ce)]
// CHECK:STDOUT:       %Class.loc17_38.2: type = class_type @Class, @Class(constants.%U.as_type.5ce) [symbolic = %Class.loc17_38.1 (constants.%Class.396f1d.2)]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %c: @H.%Class.loc17_38.1 (%Class.396f1d.2) = wrapper_binding c, %c.param
// CHECK:STDOUT:     %return.param: ref @H.%U.as_type.loc17_38.1 (%U.as_type.5ce) = out_param call_param1
// CHECK:STDOUT:     %return: ref @H.%U.as_type.loc17_38.1 (%U.as_type.5ce) = return_slot %return.param
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic class @Class(%T.loc5_14.2: type) {
// CHECK:STDOUT:   %T.patt.loc5_14.2: %pattern_type.900 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc5_14.2 (constants.%T.patt.081)]
// CHECK:STDOUT:   %T.loc5_14.1: type = symbolic_binding T, 0 [symbolic = %T.loc5_14.1 (constants.%T.67d)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete: <witness> = require_complete_type %T.loc5_14.1 [symbolic = %require_complete (constants.%require_complete.944)]
// CHECK:STDOUT:   %Class: type = class_type @Class, @Class(%T.loc5_14.1) [symbolic = %Class (constants.%Class.d96)]
// CHECK:STDOUT:   %Class.elem: type = unbound_element_type %Class, %T.loc5_14.1 [symbolic = %Class.elem (constants.%Class.elem.ea7)]
// CHECK:STDOUT:   %struct_type.x: type = struct_type {.x: @Class.%T.loc5_14.1 (%T.67d)} [symbolic = %struct_type.x (constants.%struct_type.x.0c5)]
// CHECK:STDOUT:   %complete_type.loc7_1.2: <witness> = complete_type_witness %struct_type.x [symbolic = %complete_type.loc7_1.2 (constants.%complete_type.735)]
// CHECK:STDOUT:
// CHECK:STDOUT:   class {
// CHECK:STDOUT:     %field_decl: @Class.%Class.elem (%Class.elem.ea7) = field_decl x, element0, %T.ref [concrete] in {
// CHECK:STDOUT:       %T.ref: type = name_ref T, %T.loc5_14.2 [symbolic = %T.loc5_14.1 (constants.%T.67d)]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %complete_type.loc7_1.1: <witness> = complete_type_witness constants.%struct_type.x.0c5 [symbolic = %complete_type.loc7_1.2 (constants.%complete_type.735)]
// CHECK:STDOUT:     complete_type_witness = %complete_type.loc7_1.1
// CHECK:STDOUT:
// CHECK:STDOUT:   !members:
// CHECK:STDOUT:     .Self = constants.%Class.d96
// CHECK:STDOUT:     .T = <poisoned>
// CHECK:STDOUT:     .x = %field_decl
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @F(%c.param: %Class.864) -> out %return.param: %i32 {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %c.ref: %Class.864 = name_ref c, %c
// CHECK:STDOUT:   %x.ref: %Class.elem.5db = name_ref x, @Class.%field_decl [concrete = @Class.%field_decl]
// CHECK:STDOUT:   %.loc10_11.1: ref %i32 = class_element_access %c.ref, element0
// CHECK:STDOUT:   %.loc10_11.2: %i32 = acquire_value %.loc10_11.1
// CHECK:STDOUT:   %impl.elem0: %.5f9 = impl_witness_access constants.%Copy.impl_witness.f47e, element0 [concrete = constants.%Int.as.Copy.impl.Op.d56]
// CHECK:STDOUT:   %bound_method.loc10_11.1: <bound method> = bound_method %.loc10_11.2, %impl.elem0
// CHECK:STDOUT:   %specific_fn: <specific function> = specific_function %impl.elem0, @Int.as.Copy.impl.Op(constants.%int_32) [concrete = constants.%Int.as.Copy.impl.Op.specific_fn]
// CHECK:STDOUT:   %bound_method.loc10_11.2: <bound method> = bound_method %.loc10_11.2, %specific_fn
// CHECK:STDOUT:   %Int.as.Copy.impl.Op.call: init %i32 = call %bound_method.loc10_11.2(%.loc10_11.2)
// CHECK:STDOUT:   return %Int.as.Copy.impl.Op.call
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @G(%T.loc13_15.2: %Copy.type) {
// CHECK:STDOUT:   %T.patt.loc13_15.2: %pattern_type.e86 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc13_15.2 (constants.%T.patt.104)]
// CHECK:STDOUT:   %T.loc13_15.1: %Copy.type = symbolic_binding T, 0 [symbolic = %T.loc13_15.1 (constants.%T.19b)]
// CHECK:STDOUT:   %T.as_type.loc13_38.1: type = facet_access_type %T.loc13_15.1 [symbolic = %T.as_type.loc13_38.1 (constants.%T.as_type)]
// CHECK:STDOUT:   %Class.loc13_38.1: type = class_type @Class, @Class(%T.as_type.loc13_38.1) [symbolic = %Class.loc13_38.1 (constants.%Class.396f1d.1)]
// CHECK:STDOUT:   %pattern_type.loc13_29: type = pattern_type %Class.loc13_38.1 [symbolic = %pattern_type.loc13_29 (constants.%pattern_type.a7d015.1)]
// CHECK:STDOUT:   %c.param_patt.loc13_29.2: @G.%pattern_type.loc13_29 (%pattern_type.a7d015.1) = value_param_pattern [symbolic = %c.param_patt.loc13_29.2 (constants.%c.param_patt.68c091.1)]
// CHECK:STDOUT:   %c.patt.loc13_29.2: @G.%pattern_type.loc13_29 (%pattern_type.a7d015.1) = wrapper_binding_pattern c, %c.param_patt.loc13_29.2 [symbolic = %c.patt.loc13_29.2 (constants.%c.patt.1912e5.1)]
// CHECK:STDOUT:   %.loc13_44.2: Core.Form = init_form %T.as_type.loc13_38.1 [symbolic = %.loc13_44.2 (constants.%.9e09e2.2)]
// CHECK:STDOUT:   %pattern_type.loc13_44: type = pattern_type %T.as_type.loc13_38.1 [symbolic = %pattern_type.loc13_44 (constants.%pattern_type.178455.2)]
// CHECK:STDOUT:   %return.param_patt.loc13_44.2: @G.%pattern_type.loc13_44 (%pattern_type.178455.2) = out_param_pattern [symbolic = %return.param_patt.loc13_44.2 (constants.%return.param_patt.ebedb1.2)]
// CHECK:STDOUT:   %return.patt.loc13_41.2: @G.%pattern_type.loc13_44 (%pattern_type.178455.2) = return_slot_pattern %return.param_patt.loc13_44.2, %T.as_type.loc13_38.1 [symbolic = %return.patt.loc13_41.2 (constants.%return.patt.925720.1)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc13: <witness> = require_complete_type %Class.loc13_38.1 [symbolic = %require_complete.loc13 (constants.%require_complete.257e94.1)]
// CHECK:STDOUT:   %Class.elem: type = unbound_element_type %Class.loc13_38.1, %T.as_type.loc13_38.1 [symbolic = %Class.elem (constants.%Class.elem.4e71ee.1)]
// CHECK:STDOUT:   %require_complete.loc14: <witness> = require_complete_type %T.as_type.loc13_38.1 [symbolic = %require_complete.loc14 (constants.%require_complete.51989d.1)]
// CHECK:STDOUT:   %Copy.WithSelf.Op.type: type = fn_type @Copy.WithSelf.Op, @Copy.WithSelf(%T.loc13_15.1) [symbolic = %Copy.WithSelf.Op.type (constants.%Copy.WithSelf.Op.type.134a52.2)]
// CHECK:STDOUT:   %.loc14_11.5: type = fn_type_with_self_type %Copy.WithSelf.Op.type, %T.loc13_15.1 [symbolic = %.loc14_11.5 (constants.%.c30d18.1)]
// CHECK:STDOUT:   %Copy.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc13_15.1, @Copy [symbolic = %Copy.lookup_impl_witness (constants.%Copy.lookup_impl_witness.ea2551.1)]
// CHECK:STDOUT:   %impl.elem0.loc14_11.2: @G.%.loc14_11.5 (%.c30d18.1) = impl_witness_access %Copy.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc14_11.2 (constants.%impl.elem0.0d18fe.1)]
// CHECK:STDOUT:   %specific_impl_fn.loc14_11.2: <specific function> = specific_impl_function %impl.elem0.loc14_11.2, @Copy.WithSelf.Op(%T.loc13_15.1) [symbolic = %specific_impl_fn.loc14_11.2 (constants.%specific_impl_fn.8acc5a.1)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%c.param: @G.%Class.loc13_38.1 (%Class.396f1d.1)) -> out %return.param: @G.%T.as_type.loc13_38.1 (%T.as_type) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %c.ref: @G.%Class.loc13_38.1 (%Class.396f1d.1) = name_ref c, %c
// CHECK:STDOUT:     %x.ref: @G.%Class.elem (%Class.elem.4e71ee.1) = name_ref x, @Class.%field_decl [concrete = @Class.%field_decl]
// CHECK:STDOUT:     %.loc14_11.1: ref @G.%T.as_type.loc13_38.1 (%T.as_type) = class_element_access %c.ref, element0
// CHECK:STDOUT:     %.loc14_11.2: @G.%T.as_type.loc13_38.1 (%T.as_type) = acquire_value %.loc14_11.1
// CHECK:STDOUT:     %impl.elem0.loc14_11.1: @G.%.loc14_11.5 (%.c30d18.1) = impl_witness_access constants.%Copy.lookup_impl_witness.ea2551.1, element0 [symbolic = %impl.elem0.loc14_11.2 (constants.%impl.elem0.0d18fe.1)]
// CHECK:STDOUT:     %bound_method.loc14_11.1: <bound method> = bound_method %.loc14_11.2, %impl.elem0.loc14_11.1
// CHECK:STDOUT:     %.loc14_11.3: %Copy.type = converted constants.%T.as_type, constants.%T.19b [symbolic = %T.loc13_15.1 (constants.%T.19b)]
// CHECK:STDOUT:     %.loc14_11.4: %Copy.type = converted constants.%T.as_type, constants.%T.19b [symbolic = %T.loc13_15.1 (constants.%T.19b)]
// CHECK:STDOUT:     %specific_impl_fn.loc14_11.1: <specific function> = specific_impl_function %impl.elem0.loc14_11.1, @Copy.WithSelf.Op(constants.%T.19b) [symbolic = %specific_impl_fn.loc14_11.2 (constants.%specific_impl_fn.8acc5a.1)]
// CHECK:STDOUT:     %bound_method.loc14_11.2: <bound method> = bound_method %.loc14_11.2, %specific_impl_fn.loc14_11.1
// CHECK:STDOUT:     %.loc13_44.1: ref @G.%T.as_type.loc13_38.1 (%T.as_type) = splice_block %return.param {}
// CHECK:STDOUT:     %Copy.WithSelf.Op.call: init @G.%T.as_type.loc13_38.1 (%T.as_type) to %.loc13_44.1 = call %bound_method.loc14_11.2(%.loc14_11.2)
// CHECK:STDOUT:     return %Copy.WithSelf.Op.call to %return.param
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @H(%U.loc17_15.2: %Copy.type) {
// CHECK:STDOUT:   %U.patt.loc17_15.2: %pattern_type.e86 = symbolic_binding_pattern U, 0 [symbolic = %U.patt.loc17_15.2 (constants.%U.patt.104)]
// CHECK:STDOUT:   %U.loc17_15.1: %Copy.type = symbolic_binding U, 0 [symbolic = %U.loc17_15.1 (constants.%U.19b)]
// CHECK:STDOUT:   %U.as_type.loc17_38.1: type = facet_access_type %U.loc17_15.1 [symbolic = %U.as_type.loc17_38.1 (constants.%U.as_type.5ce)]
// CHECK:STDOUT:   %Class.loc17_38.1: type = class_type @Class, @Class(%U.as_type.loc17_38.1) [symbolic = %Class.loc17_38.1 (constants.%Class.396f1d.2)]
// CHECK:STDOUT:   %pattern_type.loc17_29: type = pattern_type %Class.loc17_38.1 [symbolic = %pattern_type.loc17_29 (constants.%pattern_type.a7d015.2)]
// CHECK:STDOUT:   %c.param_patt.loc17_29.2: @H.%pattern_type.loc17_29 (%pattern_type.a7d015.2) = value_param_pattern [symbolic = %c.param_patt.loc17_29.2 (constants.%c.param_patt.68c091.2)]
// CHECK:STDOUT:   %c.patt.loc17_29.2: @H.%pattern_type.loc17_29 (%pattern_type.a7d015.2) = wrapper_binding_pattern c, %c.param_patt.loc17_29.2 [symbolic = %c.patt.loc17_29.2 (constants.%c.patt.1912e5.2)]
// CHECK:STDOUT:   %.loc17_44.2: Core.Form = init_form %U.as_type.loc17_38.1 [symbolic = %.loc17_44.2 (constants.%.9e09e2.3)]
// CHECK:STDOUT:   %pattern_type.loc17_44: type = pattern_type %U.as_type.loc17_38.1 [symbolic = %pattern_type.loc17_44 (constants.%pattern_type.178455.3)]
// CHECK:STDOUT:   %return.param_patt.loc17_44.2: @H.%pattern_type.loc17_44 (%pattern_type.178455.3) = out_param_pattern [symbolic = %return.param_patt.loc17_44.2 (constants.%return.param_patt.ebedb1.3)]
// CHECK:STDOUT:   %return.patt.loc17_41.2: @H.%pattern_type.loc17_44 (%pattern_type.178455.3) = return_slot_pattern %return.param_patt.loc17_44.2, %U.as_type.loc17_38.1 [symbolic = %return.patt.loc17_41.2 (constants.%return.patt.925720.2)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc17: <witness> = require_complete_type %Class.loc17_38.1 [symbolic = %require_complete.loc17 (constants.%require_complete.257e94.2)]
// CHECK:STDOUT:   %Class.elem: type = unbound_element_type %Class.loc17_38.1, %U.as_type.loc17_38.1 [symbolic = %Class.elem (constants.%Class.elem.4e71ee.2)]
// CHECK:STDOUT:   %require_complete.loc18: <witness> = require_complete_type %U.as_type.loc17_38.1 [symbolic = %require_complete.loc18 (constants.%require_complete.51989d.2)]
// CHECK:STDOUT:   %Copy.WithSelf.Op.type: type = fn_type @Copy.WithSelf.Op, @Copy.WithSelf(%U.loc17_15.1) [symbolic = %Copy.WithSelf.Op.type (constants.%Copy.WithSelf.Op.type.134a52.3)]
// CHECK:STDOUT:   %.loc18_11.5: type = fn_type_with_self_type %Copy.WithSelf.Op.type, %U.loc17_15.1 [symbolic = %.loc18_11.5 (constants.%.c30d18.2)]
// CHECK:STDOUT:   %Copy.lookup_impl_witness: <witness> = lookup_impl_witness %U.loc17_15.1, @Copy [symbolic = %Copy.lookup_impl_witness (constants.%Copy.lookup_impl_witness.ea2551.2)]
// CHECK:STDOUT:   %impl.elem0.loc18_11.2: @H.%.loc18_11.5 (%.c30d18.2) = impl_witness_access %Copy.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc18_11.2 (constants.%impl.elem0.0d18fe.2)]
// CHECK:STDOUT:   %specific_impl_fn.loc18_11.2: <specific function> = specific_impl_function %impl.elem0.loc18_11.2, @Copy.WithSelf.Op(%U.loc17_15.1) [symbolic = %specific_impl_fn.loc18_11.2 (constants.%specific_impl_fn.8acc5a.2)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%c.param: @H.%Class.loc17_38.1 (%Class.396f1d.2)) -> out %return.param: @H.%U.as_type.loc17_38.1 (%U.as_type.5ce) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %c.ref: @H.%Class.loc17_38.1 (%Class.396f1d.2) = name_ref c, %c
// CHECK:STDOUT:     %x.ref: @H.%Class.elem (%Class.elem.4e71ee.2) = name_ref x, @Class.%field_decl [concrete = @Class.%field_decl]
// CHECK:STDOUT:     %.loc18_11.1: ref @H.%U.as_type.loc17_38.1 (%U.as_type.5ce) = class_element_access %c.ref, element0
// CHECK:STDOUT:     %.loc18_11.2: @H.%U.as_type.loc17_38.1 (%U.as_type.5ce) = acquire_value %.loc18_11.1
// CHECK:STDOUT:     %impl.elem0.loc18_11.1: @H.%.loc18_11.5 (%.c30d18.2) = impl_witness_access constants.%Copy.lookup_impl_witness.ea2551.2, element0 [symbolic = %impl.elem0.loc18_11.2 (constants.%impl.elem0.0d18fe.2)]
// CHECK:STDOUT:     %bound_method.loc18_11.1: <bound method> = bound_method %.loc18_11.2, %impl.elem0.loc18_11.1
// CHECK:STDOUT:     %.loc18_11.3: %Copy.type = converted constants.%U.as_type.5ce, constants.%U.19b [symbolic = %U.loc17_15.1 (constants.%U.19b)]
// CHECK:STDOUT:     %.loc18_11.4: %Copy.type = converted constants.%U.as_type.5ce, constants.%U.19b [symbolic = %U.loc17_15.1 (constants.%U.19b)]
// CHECK:STDOUT:     %specific_impl_fn.loc18_11.1: <specific function> = specific_impl_function %impl.elem0.loc18_11.1, @Copy.WithSelf.Op(constants.%U.19b) [symbolic = %specific_impl_fn.loc18_11.2 (constants.%specific_impl_fn.8acc5a.2)]
// CHECK:STDOUT:     %bound_method.loc18_11.2: <bound method> = bound_method %.loc18_11.2, %specific_impl_fn.loc18_11.1
// CHECK:STDOUT:     %.loc17_44.1: ref @H.%U.as_type.loc17_38.1 (%U.as_type.5ce) = splice_block %return.param {}
// CHECK:STDOUT:     %Copy.WithSelf.Op.call: init @H.%U.as_type.loc17_38.1 (%U.as_type.5ce) to %.loc17_44.1 = call %bound_method.loc18_11.2(%.loc18_11.2)
// CHECK:STDOUT:     return %Copy.WithSelf.Op.call to %return.param
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Class(constants.%T.67d) {
// CHECK:STDOUT:   %T.patt.loc5_14.2 => constants.%T.patt.081
// CHECK:STDOUT:   %T.loc5_14.1 => constants.%T.67d
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Class(constants.%i32) {
// CHECK:STDOUT:   %T.patt.loc5_14.2 => constants.%T.patt.081
// CHECK:STDOUT:   %T.loc5_14.1 => constants.%i32
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete => constants.%complete_type.f8a
// CHECK:STDOUT:   %Class => constants.%Class.864
// CHECK:STDOUT:   %Class.elem => constants.%Class.elem.5db
// CHECK:STDOUT:   %struct_type.x => constants.%struct_type.x.991
// CHECK:STDOUT:   %complete_type.loc7_1.2 => constants.%complete_type.c49
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Class(constants.%T.as_type) {
// CHECK:STDOUT:   %T.patt.loc5_14.2 => constants.%T.patt.081
// CHECK:STDOUT:   %T.loc5_14.1 => constants.%T.as_type
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete => constants.%require_complete.51989d.1
// CHECK:STDOUT:   %Class => constants.%Class.396f1d.1
// CHECK:STDOUT:   %Class.elem => constants.%Class.elem.4e71ee.1
// CHECK:STDOUT:   %struct_type.x => constants.%struct_type.x.d72302.1
// CHECK:STDOUT:   %complete_type.loc7_1.2 => constants.%complete_type.95e95e.1
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @G(constants.%T.19b) {
// CHECK:STDOUT:   %T.patt.loc13_15.2 => constants.%T.patt.104
// CHECK:STDOUT:   %T.loc13_15.1 => constants.%T.19b
// CHECK:STDOUT:   %T.as_type.loc13_38.1 => constants.%T.as_type
// CHECK:STDOUT:   %Class.loc13_38.1 => constants.%Class.396f1d.1
// CHECK:STDOUT:   %pattern_type.loc13_29 => constants.%pattern_type.a7d015.1
// CHECK:STDOUT:   %c.param_patt.loc13_29.2 => constants.%c.param_patt.68c091.1
// CHECK:STDOUT:   %c.patt.loc13_29.2 => constants.%c.patt.1912e5.1
// CHECK:STDOUT:   %.loc13_44.2 => constants.%.9e09e2.2
// CHECK:STDOUT:   %pattern_type.loc13_44 => constants.%pattern_type.178455.2
// CHECK:STDOUT:   %return.param_patt.loc13_44.2 => constants.%return.param_patt.ebedb1.2
// CHECK:STDOUT:   %return.patt.loc13_41.2 => constants.%return.patt.925720.1
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Class(constants.%U.as_type.5ce) {
// CHECK:STDOUT:   %T.patt.loc5_14.2 => constants.%T.patt.081
// CHECK:STDOUT:   %T.loc5_14.1 => constants.%U.as_type.5ce
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete => constants.%require_complete.51989d.2
// CHECK:STDOUT:   %Class => constants.%Class.396f1d.2
// CHECK:STDOUT:   %Class.elem => constants.%Class.elem.4e71ee.2
// CHECK:STDOUT:   %struct_type.x => constants.%struct_type.x.d72302.2
// CHECK:STDOUT:   %complete_type.loc7_1.2 => constants.%complete_type.95e95e.2
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @H(constants.%U.19b) {
// CHECK:STDOUT:   %U.patt.loc17_15.2 => constants.%U.patt.104
// CHECK:STDOUT:   %U.loc17_15.1 => constants.%U.19b
// CHECK:STDOUT:   %U.as_type.loc17_38.1 => constants.%U.as_type.5ce
// CHECK:STDOUT:   %Class.loc17_38.1 => constants.%Class.396f1d.2
// CHECK:STDOUT:   %pattern_type.loc17_29 => constants.%pattern_type.a7d015.2
// CHECK:STDOUT:   %c.param_patt.loc17_29.2 => constants.%c.param_patt.68c091.2
// CHECK:STDOUT:   %c.patt.loc17_29.2 => constants.%c.patt.1912e5.2
// CHECK:STDOUT:   %.loc17_44.2 => constants.%.9e09e2.3
// CHECK:STDOUT:   %pattern_type.loc17_44 => constants.%pattern_type.178455.3
// CHECK:STDOUT:   %return.param_patt.loc17_44.2 => constants.%return.param_patt.ebedb1.3
// CHECK:STDOUT:   %return.patt.loc17_41.2 => constants.%return.patt.925720.2
// CHECK:STDOUT: }
// CHECK:STDOUT:
