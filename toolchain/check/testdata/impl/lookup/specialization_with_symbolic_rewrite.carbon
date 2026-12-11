// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/convert.carbon
// TODO: Add ranges and switch to "--dump-sem-ir-ranges=only".
// EXTRA-ARGS: --dump-sem-ir-ranges=if-present
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/impl/lookup/specialization_with_symbolic_rewrite.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/impl/lookup/specialization_with_symbolic_rewrite.carbon

// --- final_specialized_symbolic_rewrite.carbon
library "[[@TEST_NAME]]";

interface Z(T: type) {
  let X: type;
}

class C {}

impl forall [T: type, S: type] T as Z(S) where .X = () {}

final impl forall [T: type] T as Z(C) where .X = T {}

fn F(generic T: Z(C), t: T) {
  // This should typecheck, the `final impl` should give the same `T`.
  let unused a: T.X = t;
}

// --- fail_nonfinal_specialized_symbolic_rewrite.carbon
library "[[@TEST_NAME]]";

interface Z(T: type) {
  let X: type;
}
interface Y {}

class C {}

impl forall [T: type, S: type] T as Z(S) where .X = () {}

impl forall [T: type] T as Z(C) where .X = T {}

fn F(generic T: Z(C), t: T) {
  // CHECK:STDERR:        ╭─┤ fail_nonfinal_specialized_symbolic_rewrite.carbon:[[@LINE+8]]:23
  // CHECK:STDERR: ->     │   let unused a: T.X = t;
  // CHECK:STDERR:        ·                       ┳
  // CHECK:STDERR:        ·                       ┗━━┫ error: cannot implicitly convert expression of type
  // CHECK:STDERR:        ·                          ┃        `T` to `T.(Z(C).X)`
  // CHECK:STDERR:        ·                          ┃        [ConversionFailure]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  let unused a: T.X = t;
}

// --- final_impl_rewrite_of_symbolic_through_impl_lookup.carbon
library "[[@TEST_NAME]]";

interface Ptr {
  let Type: type;
}

final impl forall [U: type] U as Ptr where .Type = U* {}

fn F[T: type](var t: T) -> T.(Ptr.Type) {
  return &t;
}

// --- final_impl_rewrite_of_symbolic_through_facet_access_type.carbon
library "[[@TEST_NAME]]";

interface Ptr {
  let Type: type;
}

final impl forall [U: type] U as Ptr where .Type = U* {}

fn F[T: Ptr](var t: T) -> T.Type {
  return &t;
}

// --- final_impl_rewrite_of_symbolic_through_facet_value.carbon
library "[[@TEST_NAME]]";

interface Ptr {
  let Type: type;
}

final impl forall [U: type] U as Ptr where .Type = U* {}

fn F[T: Ptr](var t: T) -> T.(Ptr.Type) {
  return &t;
}


// CHECK:STDOUT: --- final_specialized_symbolic_rewrite.carbon = $final_specialized_symbolic_rewrite
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %.Self.frozen.e58: type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.e48: type = pattern_type type [concrete]
// CHECK:STDOUT:   %T.patt.a4c: %pattern_type.e48 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.67d: type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %Z.type.c39: type = generic_interface_type @Z [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %Z.generic: %Z.type.c39 = struct_value () [concrete]
// CHECK:STDOUT:   %Z.type.b9b: type = facet_type <@Z, @Z(%T.67d)> [symbolic]
// CHECK:STDOUT:   %Self.af3: %Z.type.b9b = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %Z.assoc_type.795: type = assoc_entity_type @Z, @Z(%T.67d) [symbolic]
// CHECK:STDOUT:   %assoc0.bc3: %Z.assoc_type.795 = assoc_entity element0, @Z.WithSelf.%X [symbolic]
// CHECK:STDOUT:   %C: type = class_type @C [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %complete_type: <witness> = complete_type_witness %empty_struct_type [concrete]
// CHECK:STDOUT:   %S.patt: %pattern_type.e48 = symbolic_binding_pattern S, 1 [symbolic]
// CHECK:STDOUT:   %S: type = symbolic_binding S, 1 [symbolic]
// CHECK:STDOUT:   %Z.type.b98: type = facet_type <@Z, @Z(%S)> [symbolic]
// CHECK:STDOUT:   %.Self.frozen.976: %Z.type.b98 = symbolic_binding .Self [symbolic]
// CHECK:STDOUT:   %Self.2d1: %Z.type.b98 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %Z.assoc_type.f08: type = assoc_entity_type @Z, @Z(%S) [symbolic]
// CHECK:STDOUT:   %assoc0.f21: %Z.assoc_type.f08 = assoc_entity element0, @Z.WithSelf.%X [symbolic]
// CHECK:STDOUT:   %require_complete.200: <witness> = require_complete_type %Z.type.b98 [symbolic]
// CHECK:STDOUT:   %.Self.frozen.as_type.e3a: type = facet_access_type %.Self.frozen.976 [symbolic]
// CHECK:STDOUT:   %rewrite.payload.4d4: <rewrite_target_payload> = rewrite_target_payload %.Self.frozen.976, @Z, @Z(%S) [symbolic]
// CHECK:STDOUT:   %rewrite.elem0.65c: type = rewrite_target %rewrite.payload.4d4, element0 [symbolic]
// CHECK:STDOUT:   %empty_tuple: %empty_tuple.type = tuple_value () [concrete]
// CHECK:STDOUT:   %.Self.3fb: %Z.type.b98 = symbolic_binding .Self [symbolic]
// CHECK:STDOUT:   %rewrite.payload.ae9: <rewrite_target_payload> = rewrite_target_payload %.Self.3fb, @Z, @Z(%S) [symbolic]
// CHECK:STDOUT:   %rewrite.elem0.a48: type = rewrite_target %rewrite.payload.ae9, element0 [symbolic]
// CHECK:STDOUT:   %Z_where.type.4ab: type = facet_type <@Z, @Z(%S) where %rewrite.elem0.a48 = %empty_tuple.type> [symbolic]
// CHECK:STDOUT:   %.a4f: <witness> = impl_self_witness %T.67d, @Z, @Z(%S) [symbolic]
// CHECK:STDOUT:   %Z.impl_witness.3de: <witness> = impl_witness @T.as.Z.impl.eb9.%Z.impl_witness_table, @T.as.Z.impl.eb9(%T.67d, %S) [symbolic]
// CHECK:STDOUT:   %Z.facet.935: %Z.type.b98 = facet_value %T.67d, (%Z.impl_witness.3de) [symbolic]
// CHECK:STDOUT:   %Z.type.55c: type = facet_type <@Z, @Z(%C)> [concrete]
// CHECK:STDOUT:   %.Self.frozen.ca2: %Z.type.55c = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %Self.5bf: %Z.type.55c = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %Z.assoc_type.714: type = assoc_entity_type @Z, @Z(%C) [concrete]
// CHECK:STDOUT:   %assoc0.fd2: %Z.assoc_type.714 = assoc_entity element0, @Z.WithSelf.%X [concrete]
// CHECK:STDOUT:   %.Self.frozen.as_type.182: type = facet_access_type %.Self.frozen.ca2 [symbolic_self]
// CHECK:STDOUT:   %rewrite.payload.707: <rewrite_target_payload> = rewrite_target_payload %.Self.frozen.ca2, @Z, @Z(%C) [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.616: type = rewrite_target %rewrite.payload.707, element0 [symbolic_self]
// CHECK:STDOUT:   %.Self.85c: %Z.type.55c = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.payload.df6: <rewrite_target_payload> = rewrite_target_payload %.Self.85c, @Z, @Z(%C) [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.00c: type = rewrite_target %rewrite.payload.df6, element0 [symbolic_self]
// CHECK:STDOUT:   %Z_where.type.93c: type = facet_type <@Z, @Z(%C) where %rewrite.elem0.00c = %T.67d> [symbolic]
// CHECK:STDOUT:   %.797: <witness> = impl_self_witness %T.67d, @Z, @Z(%C) [symbolic]
// CHECK:STDOUT:   %Z.impl_witness.06a: <witness> = impl_witness @T.as.Z.impl.bb6.%Z.impl_witness_table, @T.as.Z.impl.bb6(%T.67d) [symbolic]
// CHECK:STDOUT:   %Z.facet.77c: %Z.type.55c = facet_value %T.67d, (%Z.impl_witness.06a) [symbolic]
// CHECK:STDOUT:   %pattern_type.0c3: type = pattern_type %Z.type.55c [concrete]
// CHECK:STDOUT:   %T.patt.3ce: %pattern_type.0c3 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.4c7: %Z.type.55c = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type: type = facet_access_type %T.4c7 [symbolic]
// CHECK:STDOUT:   %pattern_type.780: type = pattern_type %T.as_type [symbolic]
// CHECK:STDOUT:   %t.param_patt: %pattern_type.780 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %t.patt: %pattern_type.780 = wrapper_binding_pattern t, %t.param_patt [symbolic]
// CHECK:STDOUT:   %F.type: type = fn_type @F [concrete]
// CHECK:STDOUT:   %F: %F.type = struct_value () [concrete]
// CHECK:STDOUT:   %require_complete.810: <witness> = require_complete_type %T.as_type [symbolic]
// CHECK:STDOUT:   %Z_where.type.8ca: type = facet_type <@Z, @Z(%C) where %rewrite.elem0.00c = %T.as_type> [symbolic]
// CHECK:STDOUT:   %.cf8: <witness> = impl_self_witness %T.4c7, @Z, @Z(%C) [symbolic]
// CHECK:STDOUT:   %Z.impl_witness.30c: <witness> = impl_witness @T.as.Z.impl.bb6.%Z.impl_witness_table, @T.as.Z.impl.bb6(%T.as_type) [symbolic]
// CHECK:STDOUT:   %a.patt: %pattern_type.780 = value_binding_pattern a [symbolic]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   package: <namespace> = namespace [concrete] {
// CHECK:STDOUT:     .Core = imports.%Core
// CHECK:STDOUT:     .Z = %Z.decl
// CHECK:STDOUT:     .C = %C.decl
// CHECK:STDOUT:     .F = %F.decl
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.import = import Core
// CHECK:STDOUT:   %Z.decl: %Z.type.c39 = interface_decl @Z [concrete = constants.%Z.generic] {
// CHECK:STDOUT:     %T.patt.loc3_14.1: %pattern_type.e48 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc3_14.2 (constants.%T.patt.a4c)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %.loc3_16.1: type = splice_block %.loc3_16.2 [concrete = type] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.e58]
// CHECK:STDOUT:       %.loc3_16.2: type = type_literal type [concrete = type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc3_14.2: type = symbolic_binding T, 0 [symbolic = %T.loc3_14.1 (constants.%T.67d)]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %C.decl: type = class_decl @C [concrete = constants.%C] {} {}
// CHECK:STDOUT:   impl_decl @T.as.Z.impl.eb9 [concrete] {
// CHECK:STDOUT:     %T.patt.loc9_15.1: %pattern_type.e48 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc9_15.2 (constants.%T.patt.a4c)]
// CHECK:STDOUT:     %S.patt.loc9_24.1: %pattern_type.e48 = symbolic_binding_pattern S, 1 [symbolic = %S.patt.loc9_24.2 (constants.%S.patt)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %T.ref: type = name_ref T, %T.loc9_15.1 [symbolic = %T.loc9_15.2 (constants.%T.67d)]
// CHECK:STDOUT:     %Z.ref: %Z.type.c39 = name_ref Z, file.%Z.decl [concrete = constants.%Z.generic]
// CHECK:STDOUT:     %S.ref: type = name_ref S, %S.loc9_24.1 [symbolic = %S.loc9_24.2 (constants.%S)]
// CHECK:STDOUT:     %Z.type.loc9_40.1: type = facet_type <@Z, @Z(constants.%S)> [symbolic = %Z.type.loc9_40.2 (constants.%Z.type.b98)]
// CHECK:STDOUT:     %.Self.frozen.loc9_42.1: @T.as.Z.impl.eb9.%Z.type.loc9_40.2 (%Z.type.b98) = symbolic_binding .Self [symbolic = %.Self.frozen.loc9_42.2 (constants.%.Self.frozen.976)]
// CHECK:STDOUT:     %base_facet_type = requirement_base_facet_type %Z.type.loc9_40.1 [concrete]
// CHECK:STDOUT:     %.Self.ref: %Z.type.b98 = name_ref .Self, %.Self.frozen.loc9_42.1 [symbolic = constants.%.Self.frozen.976]
// CHECK:STDOUT:     %.Self.as_type: type = facet_access_type %.Self.ref [symbolic = constants.%.Self.frozen.as_type.e3a]
// CHECK:STDOUT:     %.loc9_48.1: type = converted %.Self.ref, %.Self.as_type [symbolic = constants.%.Self.frozen.as_type.e3a]
// CHECK:STDOUT:     %.loc9_48.2: %Z.assoc_type.f08 = specific_constant @X.%assoc0, @Z.WithSelf(constants.%S, constants.%.Self.frozen.976) [symbolic = constants.%assoc0.f21]
// CHECK:STDOUT:     %X.ref: %Z.assoc_type.f08 = name_ref X, %.loc9_48.2 [symbolic = constants.%assoc0.f21]
// CHECK:STDOUT:     %rewrite.payload.loc9_48.1: <rewrite_target_payload> = rewrite_target_payload constants.%.Self.frozen.976, @Z, @Z(constants.%S) [symbolic = constants.%rewrite.payload.4d4]
// CHECK:STDOUT:     %rewrite.elem0.loc9_48.1: type = rewrite_target %rewrite.payload.loc9_48.1, element0 [symbolic = constants.%rewrite.elem0.65c]
// CHECK:STDOUT:     %.loc9_54.1: %empty_tuple.type = tuple_literal () [concrete = constants.%empty_tuple]
// CHECK:STDOUT:     %.loc9_54.2: type = converted %.loc9_54.1, constants.%empty_tuple.type [concrete = constants.%empty_tuple.type]
// CHECK:STDOUT:     %rewrite.loc9_51.1 = requirement_rewrite %rewrite.elem0.loc9_48.1, %.loc9_54.2 [concrete]
// CHECK:STDOUT:     %rewrite.payload.loc9_48.2: <rewrite_target_payload> = rewrite_target_payload constants.%.Self.3fb, @Z, @Z(constants.%S) [symbolic = constants.%rewrite.payload.ae9]
// CHECK:STDOUT:     %rewrite.elem0.loc9_48.2: type = rewrite_target %rewrite.payload.loc9_48.2, element0 [symbolic = constants.%rewrite.elem0.a48]
// CHECK:STDOUT:     %rewrite.loc9_51.2 = requirement_rewrite %rewrite.elem0.loc9_48.2, %.loc9_54.2 [concrete]
// CHECK:STDOUT:     %.loc9_42: type = where_expr [symbolic = %Z_where.type (constants.%Z_where.type.4ab)] {
// CHECK:STDOUT:       %base_facet_type = requirement_base_facet_type %Z.type.loc9_40.1 [concrete]
// CHECK:STDOUT:       %rewrite.loc9_51.2 = requirement_rewrite %rewrite.elem0.loc9_48.2, %.loc9_54.2 [concrete]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %.loc9_17.1: type = splice_block %.loc9_17.2 [concrete = type] {
// CHECK:STDOUT:       %.Self.frozen.loc9_15: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.e58]
// CHECK:STDOUT:       %.loc9_17.2: type = type_literal type [concrete = type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc9_15.1: type = symbolic_binding T, 0 [symbolic = %T.loc9_15.2 (constants.%T.67d)]
// CHECK:STDOUT:     %.loc9_26.1: type = splice_block %.loc9_26.2 [concrete = type] {
// CHECK:STDOUT:       %.Self.frozen.loc9_24: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.e58]
// CHECK:STDOUT:       %.loc9_26.2: type = type_literal type [concrete = type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %S.loc9_24.1: type = symbolic_binding S, 1 [symbolic = %S.loc9_24.2 (constants.%S)]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc9: <witness> = impl_self_witness @T.as.Z.impl.eb9.%T.ref, @Z, @Z(constants.%S) [symbolic = @T.as.Z.impl.eb9.%.loc9_56 (constants.%.a4f)]
// CHECK:STDOUT:   impl_decl @T.as.Z.impl.bb6 [concrete] {
// CHECK:STDOUT:     %T.patt.loc11_21.1: %pattern_type.e48 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc11_21.2 (constants.%T.patt.a4c)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %T.ref.loc11_29: type = name_ref T, %T.loc11_21.1 [symbolic = %T.loc11_21.2 (constants.%T.67d)]
// CHECK:STDOUT:     %Z.ref: %Z.type.c39 = name_ref Z, file.%Z.decl [concrete = constants.%Z.generic]
// CHECK:STDOUT:     %C.ref: type = name_ref C, file.%C.decl [concrete = constants.%C]
// CHECK:STDOUT:     %Z.type: type = facet_type <@Z, @Z(constants.%C)> [concrete = constants.%Z.type.55c]
// CHECK:STDOUT:     %.Self.frozen.loc11_39: %Z.type.55c = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.ca2]
// CHECK:STDOUT:     %base_facet_type = requirement_base_facet_type %Z.type [concrete]
// CHECK:STDOUT:     %.Self.ref: %Z.type.55c = name_ref .Self, %.Self.frozen.loc11_39 [symbolic_self = constants.%.Self.frozen.ca2]
// CHECK:STDOUT:     %.Self.as_type: type = facet_access_type %.Self.ref [symbolic_self = constants.%.Self.frozen.as_type.182]
// CHECK:STDOUT:     %.loc11_45.1: type = converted %.Self.ref, %.Self.as_type [symbolic_self = constants.%.Self.frozen.as_type.182]
// CHECK:STDOUT:     %.loc11_45.2: %Z.assoc_type.714 = specific_constant @X.%assoc0, @Z.WithSelf(constants.%C, constants.%.Self.frozen.ca2) [concrete = constants.%assoc0.fd2]
// CHECK:STDOUT:     %X.ref: %Z.assoc_type.714 = name_ref X, %.loc11_45.2 [concrete = constants.%assoc0.fd2]
// CHECK:STDOUT:     %rewrite.payload.loc11_45.1: <rewrite_target_payload> = rewrite_target_payload constants.%.Self.frozen.ca2, @Z, @Z(constants.%C) [symbolic_self = constants.%rewrite.payload.707]
// CHECK:STDOUT:     %rewrite.elem0.loc11_45.1: type = rewrite_target %rewrite.payload.loc11_45.1, element0 [symbolic_self = constants.%rewrite.elem0.616]
// CHECK:STDOUT:     %T.ref.loc11_50: type = name_ref T, %T.loc11_21.1 [symbolic = constants.%T.67d]
// CHECK:STDOUT:     %rewrite.loc11_48.1 = requirement_rewrite %rewrite.elem0.loc11_45.1, %T.ref.loc11_50 [concrete]
// CHECK:STDOUT:     %rewrite.payload.loc11_45.2: <rewrite_target_payload> = rewrite_target_payload constants.%.Self.85c, @Z, @Z(constants.%C) [symbolic_self = constants.%rewrite.payload.df6]
// CHECK:STDOUT:     %rewrite.elem0.loc11_45.2: type = rewrite_target %rewrite.payload.loc11_45.2, element0 [symbolic_self = constants.%rewrite.elem0.00c]
// CHECK:STDOUT:     %rewrite.loc11_48.2 = requirement_rewrite %rewrite.elem0.loc11_45.2, %T.ref.loc11_50 [concrete]
// CHECK:STDOUT:     %.loc11_39: type = where_expr [symbolic = %Z_where.type (constants.%Z_where.type.93c)] {
// CHECK:STDOUT:       %base_facet_type = requirement_base_facet_type %Z.type [concrete]
// CHECK:STDOUT:       %rewrite.loc11_48.2 = requirement_rewrite %rewrite.elem0.loc11_45.2, %T.ref.loc11_50 [concrete]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %.loc11_23.1: type = splice_block %.loc11_23.2 [concrete = type] {
// CHECK:STDOUT:       %.Self.frozen.loc11_21: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.e58]
// CHECK:STDOUT:       %.loc11_23.2: type = type_literal type [concrete = type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc11_21.1: type = symbolic_binding T, 0 [symbolic = %T.loc11_21.2 (constants.%T.67d)]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc11: <witness> = impl_self_witness @T.as.Z.impl.bb6.%T.ref.loc11_29, @Z, @Z(constants.%C) [symbolic = @T.as.Z.impl.bb6.%.loc11_52 (constants.%.797)]
// CHECK:STDOUT:   %F.decl: %F.type = fn_decl @F [concrete = constants.%F] {
// CHECK:STDOUT:     %T.patt.loc13_15.1: %pattern_type.0c3 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc13_15.2 (constants.%T.patt.3ce)]
// CHECK:STDOUT:     %t.param_patt.loc13_24.1: @F.%pattern_type (%pattern_type.780) = value_param_pattern [symbolic = %t.param_patt.loc13_24.2 (constants.%t.param_patt)]
// CHECK:STDOUT:     %t.patt.loc13_24.1: @F.%pattern_type (%pattern_type.780) = wrapper_binding_pattern t, %t.param_patt.loc13_24.1 [symbolic = %t.patt.loc13_24.2 (constants.%t.patt)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %.loc13_20: type = splice_block %Z.type [concrete = constants.%Z.type.55c] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.e58]
// CHECK:STDOUT:       %Z.ref: %Z.type.c39 = name_ref Z, file.%Z.decl [concrete = constants.%Z.generic]
// CHECK:STDOUT:       %C.ref: type = name_ref C, file.%C.decl [concrete = constants.%C]
// CHECK:STDOUT:       %Z.type: type = facet_type <@Z, @Z(constants.%C)> [concrete = constants.%Z.type.55c]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc13_15.2: %Z.type.55c = symbolic_binding T, 0 [symbolic = %T.loc13_15.1 (constants.%T.4c7)]
// CHECK:STDOUT:     %t.param: @F.%T.as_type.loc13_26.1 (%T.as_type) = value_param call_param0
// CHECK:STDOUT:     %.loc13_26.1: type = splice_block %.loc13_26.2 [symbolic = %T.as_type.loc13_26.1 (constants.%T.as_type)] {
// CHECK:STDOUT:       %T.ref.loc13: %Z.type.55c = name_ref T, %T.loc13_15.2 [symbolic = %T.loc13_15.1 (constants.%T.4c7)]
// CHECK:STDOUT:       %T.as_type.loc13_26.2: type = facet_access_type %T.ref.loc13 [symbolic = %T.as_type.loc13_26.1 (constants.%T.as_type)]
// CHECK:STDOUT:       %.loc13_26.2: type = converted %T.ref.loc13, %T.as_type.loc13_26.2 [symbolic = %T.as_type.loc13_26.1 (constants.%T.as_type)]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %t: @F.%T.as_type.loc13_26.1 (%T.as_type) = wrapper_binding t, %t.param
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic interface @Z(%T.loc3_14.2: type) {
// CHECK:STDOUT:   %T.patt.loc3_14.2: %pattern_type.e48 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc3_14.2 (constants.%T.patt.a4c)]
// CHECK:STDOUT:   %T.loc3_14.1: type = symbolic_binding T, 0 [symbolic = %T.loc3_14.1 (constants.%T.67d)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Z.type: type = facet_type <@Z, @Z(%T.loc3_14.1)> [symbolic = %Z.type (constants.%Z.type.b9b)]
// CHECK:STDOUT:   %Self.loc3_22.2: @Z.%Z.type (%Z.type.b9b) = symbolic_binding Self, 1 [symbolic = %Self.loc3_22.2 (constants.%Self.af3)]
// CHECK:STDOUT:
// CHECK:STDOUT:   interface {
// CHECK:STDOUT:     %Self.loc3_22.1: @Z.%Z.type (%Z.type.b9b) = symbolic_binding Self, 1 [symbolic = %Self.loc3_22.2 (constants.%Self.af3)]
// CHECK:STDOUT:     %Z.WithSelf.decl = interface_with_self_decl @Z [concrete]
// CHECK:STDOUT:
// CHECK:STDOUT:   !with Self:
// CHECK:STDOUT:     %X: type = assoc_const_decl @X [concrete] {
// CHECK:STDOUT:       %assoc0: @Z.WithSelf.%Z.assoc_type (%Z.assoc_type.795) = assoc_entity element0, @Z.WithSelf.%X [symbolic = @Z.WithSelf.%assoc0 (constants.%assoc0.bc3)]
// CHECK:STDOUT:     }
// CHECK:STDOUT:
// CHECK:STDOUT:   !members:
// CHECK:STDOUT:     .Self = %Self.loc3_22.1
// CHECK:STDOUT:     .X = @X.%assoc0
// CHECK:STDOUT:     witness = (@Z.WithSelf.%X)
// CHECK:STDOUT:
// CHECK:STDOUT:   !requires:
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic impl @T.as.Z.impl.eb9(%T.loc9_15.1: type, %S.loc9_24.1: type) {
// CHECK:STDOUT:   %T.patt.loc9_15.2: %pattern_type.e48 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc9_15.2 (constants.%T.patt.a4c)]
// CHECK:STDOUT:   %T.loc9_15.2: type = symbolic_binding T, 0 [symbolic = %T.loc9_15.2 (constants.%T.67d)]
// CHECK:STDOUT:   %S.patt.loc9_24.2: %pattern_type.e48 = symbolic_binding_pattern S, 1 [symbolic = %S.patt.loc9_24.2 (constants.%S.patt)]
// CHECK:STDOUT:   %S.loc9_24.2: type = symbolic_binding S, 1 [symbolic = %S.loc9_24.2 (constants.%S)]
// CHECK:STDOUT:   %Z.type.loc9_40.2: type = facet_type <@Z, @Z(%S.loc9_24.2)> [symbolic = %Z.type.loc9_40.2 (constants.%Z.type.b98)]
// CHECK:STDOUT:   %.Self.frozen.loc9_42.2: @T.as.Z.impl.eb9.%Z.type.loc9_40.2 (%Z.type.b98) = symbolic_binding .Self [symbolic = %.Self.frozen.loc9_42.2 (constants.%.Self.frozen.976)]
// CHECK:STDOUT:   %.Self: @T.as.Z.impl.eb9.%Z.type.loc9_40.2 (%Z.type.b98) = symbolic_binding .Self [symbolic = %.Self (constants.%.Self.3fb)]
// CHECK:STDOUT:   %rewrite.payload.loc9_42: <rewrite_target_payload> = rewrite_target_payload %.Self, @Z, @Z(%S.loc9_24.2) [symbolic = %rewrite.payload.loc9_42 (constants.%rewrite.payload.ae9)]
// CHECK:STDOUT:   %rewrite.elem0.loc9_42: type = rewrite_target %rewrite.payload.loc9_42, element0 [symbolic = %rewrite.elem0.loc9_42 (constants.%rewrite.elem0.a48)]
// CHECK:STDOUT:   %Z_where.type: type = facet_type <@Z, @Z(%S.loc9_24.2) where %rewrite.elem0.loc9_42 = constants.%empty_tuple.type> [symbolic = %Z_where.type (constants.%Z_where.type.4ab)]
// CHECK:STDOUT:   %.loc9_56: <witness> = impl_self_witness %T.loc9_15.2, @Z, @Z(%S.loc9_24.2) [symbolic = %.loc9_56 (constants.%.a4f)]
// CHECK:STDOUT:   %Z.impl_witness.loc9_56.2: <witness> = impl_witness %Z.impl_witness_table, @T.as.Z.impl.eb9(%T.loc9_15.2, %S.loc9_24.2) [symbolic = %Z.impl_witness.loc9_56.2 (constants.%Z.impl_witness.3de)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete: <witness> = require_complete_type %Z.type.loc9_40.2 [symbolic = %require_complete (constants.%require_complete.200)]
// CHECK:STDOUT:
// CHECK:STDOUT:   impl: %T.ref as %Z.type.loc9_40.1 {
// CHECK:STDOUT:     %Z.impl_witness_table = impl_witness_table (%impl_witness_assoc_constant), @T.as.Z.impl.eb9 [concrete]
// CHECK:STDOUT:     %Z.impl_witness.loc9_56.1: <witness> = impl_witness %Z.impl_witness_table, @T.as.Z.impl.eb9(constants.%T.67d, constants.%S) [symbolic = %Z.impl_witness.loc9_56.2 (constants.%Z.impl_witness.3de)]
// CHECK:STDOUT:     %impl_witness_assoc_constant: type = impl_witness_assoc_constant constants.%empty_tuple.type [concrete = constants.%empty_tuple.type]
// CHECK:STDOUT:
// CHECK:STDOUT:   !members:
// CHECK:STDOUT:     extend %Z.type.loc9_40.1
// CHECK:STDOUT:     witness = %Z.impl_witness.loc9_56.1
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic final impl @T.as.Z.impl.bb6(%T.loc11_21.1: type) {
// CHECK:STDOUT:   %T.patt.loc11_21.2: %pattern_type.e48 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc11_21.2 (constants.%T.patt.a4c)]
// CHECK:STDOUT:   %T.loc11_21.2: type = symbolic_binding T, 0 [symbolic = %T.loc11_21.2 (constants.%T.67d)]
// CHECK:STDOUT:   %Z_where.type: type = facet_type <@Z, @Z(constants.%C) where constants.%rewrite.elem0.00c = %T.loc11_21.2> [symbolic = %Z_where.type (constants.%Z_where.type.93c)]
// CHECK:STDOUT:   %.loc11_52: <witness> = impl_self_witness %T.loc11_21.2, @Z, @Z(constants.%C) [symbolic = %.loc11_52 (constants.%.797)]
// CHECK:STDOUT:   %Z.impl_witness.loc11_52.2: <witness> = impl_witness %Z.impl_witness_table, @T.as.Z.impl.bb6(%T.loc11_21.2) [symbolic = %Z.impl_witness.loc11_52.2 (constants.%Z.impl_witness.06a)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:
// CHECK:STDOUT:   final impl: %T.ref.loc11_29 as %Z.type {
// CHECK:STDOUT:     %Z.impl_witness_table = impl_witness_table (%impl_witness_assoc_constant), @T.as.Z.impl.bb6 [concrete]
// CHECK:STDOUT:     %Z.impl_witness.loc11_52.1: <witness> = impl_witness %Z.impl_witness_table, @T.as.Z.impl.bb6(constants.%T.67d) [symbolic = %Z.impl_witness.loc11_52.2 (constants.%Z.impl_witness.06a)]
// CHECK:STDOUT:     %impl_witness_assoc_constant: type = impl_witness_assoc_constant constants.%T.67d [symbolic = %T.loc11_21.2 (constants.%T.67d)]
// CHECK:STDOUT:
// CHECK:STDOUT:   !members:
// CHECK:STDOUT:     extend %Z.type
// CHECK:STDOUT:     witness = %Z.impl_witness.loc11_52.1
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: class @C {
// CHECK:STDOUT:   %complete_type: <witness> = complete_type_witness constants.%empty_struct_type [concrete = constants.%complete_type]
// CHECK:STDOUT:   complete_type_witness = %complete_type
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   .Self = constants.%C
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @F(%T.loc13_15.2: %Z.type.55c) {
// CHECK:STDOUT:   %T.patt.loc13_15.2: %pattern_type.0c3 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc13_15.2 (constants.%T.patt.3ce)]
// CHECK:STDOUT:   %T.loc13_15.1: %Z.type.55c = symbolic_binding T, 0 [symbolic = %T.loc13_15.1 (constants.%T.4c7)]
// CHECK:STDOUT:   %T.as_type.loc13_26.1: type = facet_access_type %T.loc13_15.1 [symbolic = %T.as_type.loc13_26.1 (constants.%T.as_type)]
// CHECK:STDOUT:   %pattern_type: type = pattern_type %T.as_type.loc13_26.1 [symbolic = %pattern_type (constants.%pattern_type.780)]
// CHECK:STDOUT:   %t.param_patt.loc13_24.2: @F.%pattern_type (%pattern_type.780) = value_param_pattern [symbolic = %t.param_patt.loc13_24.2 (constants.%t.param_patt)]
// CHECK:STDOUT:   %t.patt.loc13_24.2: @F.%pattern_type (%pattern_type.780) = wrapper_binding_pattern t, %t.param_patt.loc13_24.2 [symbolic = %t.patt.loc13_24.2 (constants.%t.patt)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete: <witness> = require_complete_type %T.as_type.loc13_26.1 [symbolic = %require_complete (constants.%require_complete.810)]
// CHECK:STDOUT:   %a.patt.loc15_15.2: @F.%pattern_type (%pattern_type.780) = value_binding_pattern a [symbolic = %a.patt.loc15_15.2 (constants.%a.patt)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%t.param: @F.%T.as_type.loc13_26.1 (%T.as_type)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %t.ref: @F.%T.as_type.loc13_26.1 (%T.as_type) = name_ref t, %t
// CHECK:STDOUT:     %.loc15_18.1: type = splice_block %impl.elem0 [symbolic = %T.as_type.loc13_26.1 (constants.%T.as_type)] {
// CHECK:STDOUT:       %T.ref.loc15: %Z.type.55c = name_ref T, %T.loc13_15.2 [symbolic = %T.loc13_15.1 (constants.%T.4c7)]
// CHECK:STDOUT:       %T.as_type.loc15: type = facet_access_type %T.ref.loc15 [symbolic = %T.as_type.loc13_26.1 (constants.%T.as_type)]
// CHECK:STDOUT:       %.loc15_18.2: type = converted %T.ref.loc15, %T.as_type.loc15 [symbolic = %T.as_type.loc13_26.1 (constants.%T.as_type)]
// CHECK:STDOUT:       %.loc15_18.3: %Z.assoc_type.714 = specific_constant @X.%assoc0, @Z.WithSelf(constants.%C, constants.%T.4c7) [concrete = constants.%assoc0.fd2]
// CHECK:STDOUT:       %X.ref: %Z.assoc_type.714 = name_ref X, %.loc15_18.3 [concrete = constants.%assoc0.fd2]
// CHECK:STDOUT:       %impl.elem0: type = impl_witness_access constants.%Z.impl_witness.30c, element0 [symbolic = %T.as_type.loc13_26.1 (constants.%T.as_type)]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %a: @F.%T.as_type.loc13_26.1 (%T.as_type) = wrapper_binding a, %t.ref
// CHECK:STDOUT:     name_binding_decl {
// CHECK:STDOUT:       %a.patt.loc15_15.1: @F.%pattern_type (%pattern_type.780) = value_binding_pattern a [symbolic = %a.patt.loc15_15.2 (constants.%a.patt)]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     return
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z(constants.%T.67d) {
// CHECK:STDOUT:   %T.patt.loc3_14.2 => constants.%T.patt.a4c
// CHECK:STDOUT:   %T.loc3_14.1 => constants.%T.67d
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z.WithSelf(constants.%T.67d, constants.%Self.af3) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z(constants.%S) {
// CHECK:STDOUT:   %T.patt.loc3_14.2 => constants.%T.patt.a4c
// CHECK:STDOUT:   %T.loc3_14.1 => constants.%S
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Z.type => constants.%Z.type.b98
// CHECK:STDOUT:   %Self.loc3_22.2 => constants.%Self.2d1
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z.WithSelf(constants.%S, constants.%Self.af3) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T => constants.%S
// CHECK:STDOUT:   %Z.assoc_type => constants.%Z.assoc_type.f08
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.f21
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z.WithSelf(constants.%S, constants.%.Self.frozen.976) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T => constants.%S
// CHECK:STDOUT:   %Z.assoc_type => constants.%Z.assoc_type.f08
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.f21
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @T.as.Z.impl.eb9(constants.%T.67d, constants.%S) {
// CHECK:STDOUT:   %T.patt.loc9_15.2 => constants.%T.patt.a4c
// CHECK:STDOUT:   %T.loc9_15.2 => constants.%T.67d
// CHECK:STDOUT:   %S.patt.loc9_24.2 => constants.%S.patt
// CHECK:STDOUT:   %S.loc9_24.2 => constants.%S
// CHECK:STDOUT:   %Z.type.loc9_40.2 => constants.%Z.type.b98
// CHECK:STDOUT:   %.Self.frozen.loc9_42.2 => constants.%.Self.frozen.976
// CHECK:STDOUT:   %.Self => constants.%.Self.3fb
// CHECK:STDOUT:   %rewrite.payload.loc9_42 => constants.%rewrite.payload.ae9
// CHECK:STDOUT:   %rewrite.elem0.loc9_42 => constants.%rewrite.elem0.a48
// CHECK:STDOUT:   %Z_where.type => constants.%Z_where.type.4ab
// CHECK:STDOUT:   %.loc9_56 => constants.%.a4f
// CHECK:STDOUT:   %Z.impl_witness.loc9_56.2 => constants.%Z.impl_witness.3de
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z.WithSelf(constants.%S, constants.%Z.facet.935) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T => constants.%S
// CHECK:STDOUT:   %Z.assoc_type => constants.%Z.assoc_type.f08
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.f21
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z(constants.%C) {
// CHECK:STDOUT:   %T.patt.loc3_14.2 => constants.%T.patt.a4c
// CHECK:STDOUT:   %T.loc3_14.1 => constants.%C
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Z.type => constants.%Z.type.55c
// CHECK:STDOUT:   %Self.loc3_22.2 => constants.%Self.5bf
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z.WithSelf(constants.%C, constants.%Self.af3) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T => constants.%C
// CHECK:STDOUT:   %Z.assoc_type => constants.%Z.assoc_type.714
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.fd2
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z.WithSelf(constants.%C, constants.%.Self.frozen.ca2) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T => constants.%C
// CHECK:STDOUT:   %Z.assoc_type => constants.%Z.assoc_type.714
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.fd2
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @T.as.Z.impl.bb6(constants.%T.67d) {
// CHECK:STDOUT:   %T.patt.loc11_21.2 => constants.%T.patt.a4c
// CHECK:STDOUT:   %T.loc11_21.2 => constants.%T.67d
// CHECK:STDOUT:   %Z_where.type => constants.%Z_where.type.93c
// CHECK:STDOUT:   %.loc11_52 => constants.%.797
// CHECK:STDOUT:   %Z.impl_witness.loc11_52.2 => constants.%Z.impl_witness.06a
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z.WithSelf(constants.%C, constants.%Z.facet.77c) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T => constants.%C
// CHECK:STDOUT:   %Z.assoc_type => constants.%Z.assoc_type.714
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.fd2
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @F(constants.%T.4c7) {
// CHECK:STDOUT:   %T.patt.loc13_15.2 => constants.%T.patt.3ce
// CHECK:STDOUT:   %T.loc13_15.1 => constants.%T.4c7
// CHECK:STDOUT:   %T.as_type.loc13_26.1 => constants.%T.as_type
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.780
// CHECK:STDOUT:   %t.param_patt.loc13_24.2 => constants.%t.param_patt
// CHECK:STDOUT:   %t.patt.loc13_24.2 => constants.%t.patt
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z.WithSelf(constants.%C, constants.%T.4c7) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T => constants.%C
// CHECK:STDOUT:   %Z.assoc_type => constants.%Z.assoc_type.714
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.fd2
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @T.as.Z.impl.bb6(constants.%T.as_type) {
// CHECK:STDOUT:   %T.patt.loc11_21.2 => constants.%T.patt.a4c
// CHECK:STDOUT:   %T.loc11_21.2 => constants.%T.as_type
// CHECK:STDOUT:   %Z_where.type => constants.%Z_where.type.8ca
// CHECK:STDOUT:   %.loc11_52 => constants.%.cf8
// CHECK:STDOUT:   %Z.impl_witness.loc11_52.2 => constants.%Z.impl_witness.30c
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- fail_nonfinal_specialized_symbolic_rewrite.carbon = $fail_nonfinal_specialized_symbolic_rewrite
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %.Self.frozen.e58: type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.e48: type = pattern_type type [concrete]
// CHECK:STDOUT:   %T.patt.a4c: %pattern_type.e48 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.67d: type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %Z.type.c39: type = generic_interface_type @Z [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %Z.generic: %Z.type.c39 = struct_value () [concrete]
// CHECK:STDOUT:   %Z.type.b9b: type = facet_type <@Z, @Z(%T.67d)> [symbolic]
// CHECK:STDOUT:   %Self.af3: %Z.type.b9b = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %Z.assoc_type.795: type = assoc_entity_type @Z, @Z(%T.67d) [symbolic]
// CHECK:STDOUT:   %assoc0.bc3: %Z.assoc_type.795 = assoc_entity element0, @Z.WithSelf.%X [symbolic]
// CHECK:STDOUT:   %Y.type: type = facet_type <@Y> [concrete]
// CHECK:STDOUT:   %Self.536: %Y.type = symbolic_binding Self, 0 [symbolic]
// CHECK:STDOUT:   %C: type = class_type @C [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %complete_type: <witness> = complete_type_witness %empty_struct_type [concrete]
// CHECK:STDOUT:   %S.patt: %pattern_type.e48 = symbolic_binding_pattern S, 1 [symbolic]
// CHECK:STDOUT:   %S: type = symbolic_binding S, 1 [symbolic]
// CHECK:STDOUT:   %Z.type.b98: type = facet_type <@Z, @Z(%S)> [symbolic]
// CHECK:STDOUT:   %.Self.frozen.976: %Z.type.b98 = symbolic_binding .Self [symbolic]
// CHECK:STDOUT:   %Self.2d1: %Z.type.b98 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %Z.assoc_type.f08: type = assoc_entity_type @Z, @Z(%S) [symbolic]
// CHECK:STDOUT:   %assoc0.f21: %Z.assoc_type.f08 = assoc_entity element0, @Z.WithSelf.%X [symbolic]
// CHECK:STDOUT:   %require_complete.200: <witness> = require_complete_type %Z.type.b98 [symbolic]
// CHECK:STDOUT:   %.Self.frozen.as_type.e3a: type = facet_access_type %.Self.frozen.976 [symbolic]
// CHECK:STDOUT:   %rewrite.payload.4d4: <rewrite_target_payload> = rewrite_target_payload %.Self.frozen.976, @Z, @Z(%S) [symbolic]
// CHECK:STDOUT:   %rewrite.elem0.65c: type = rewrite_target %rewrite.payload.4d4, element0 [symbolic]
// CHECK:STDOUT:   %empty_tuple: %empty_tuple.type = tuple_value () [concrete]
// CHECK:STDOUT:   %.Self.3fb: %Z.type.b98 = symbolic_binding .Self [symbolic]
// CHECK:STDOUT:   %rewrite.payload.ae9: <rewrite_target_payload> = rewrite_target_payload %.Self.3fb, @Z, @Z(%S) [symbolic]
// CHECK:STDOUT:   %rewrite.elem0.a48: type = rewrite_target %rewrite.payload.ae9, element0 [symbolic]
// CHECK:STDOUT:   %Z_where.type.4ab: type = facet_type <@Z, @Z(%S) where %rewrite.elem0.a48 = %empty_tuple.type> [symbolic]
// CHECK:STDOUT:   %.a4f: <witness> = impl_self_witness %T.67d, @Z, @Z(%S) [symbolic]
// CHECK:STDOUT:   %Z.impl_witness.3de: <witness> = impl_witness @T.as.Z.impl.eb9.%Z.impl_witness_table, @T.as.Z.impl.eb9(%T.67d, %S) [symbolic]
// CHECK:STDOUT:   %Z.facet.935: %Z.type.b98 = facet_value %T.67d, (%Z.impl_witness.3de) [symbolic]
// CHECK:STDOUT:   %Z.type.55c: type = facet_type <@Z, @Z(%C)> [concrete]
// CHECK:STDOUT:   %.Self.frozen.ca2: %Z.type.55c = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %Self.5bf: %Z.type.55c = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %Z.assoc_type.714: type = assoc_entity_type @Z, @Z(%C) [concrete]
// CHECK:STDOUT:   %assoc0.fd2: %Z.assoc_type.714 = assoc_entity element0, @Z.WithSelf.%X [concrete]
// CHECK:STDOUT:   %.Self.frozen.as_type.182: type = facet_access_type %.Self.frozen.ca2 [symbolic_self]
// CHECK:STDOUT:   %rewrite.payload.707: <rewrite_target_payload> = rewrite_target_payload %.Self.frozen.ca2, @Z, @Z(%C) [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.616: type = rewrite_target %rewrite.payload.707, element0 [symbolic_self]
// CHECK:STDOUT:   %.Self.85c: %Z.type.55c = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.payload.df6: <rewrite_target_payload> = rewrite_target_payload %.Self.85c, @Z, @Z(%C) [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.00c: type = rewrite_target %rewrite.payload.df6, element0 [symbolic_self]
// CHECK:STDOUT:   %Z_where.type.93c: type = facet_type <@Z, @Z(%C) where %rewrite.elem0.00c = %T.67d> [symbolic]
// CHECK:STDOUT:   %.797: <witness> = impl_self_witness %T.67d, @Z, @Z(%C) [symbolic]
// CHECK:STDOUT:   %Z.impl_witness.06a: <witness> = impl_witness @T.as.Z.impl.bb6.%Z.impl_witness_table, @T.as.Z.impl.bb6(%T.67d) [symbolic]
// CHECK:STDOUT:   %Z.facet.77c: %Z.type.55c = facet_value %T.67d, (%Z.impl_witness.06a) [symbolic]
// CHECK:STDOUT:   %pattern_type.0c3: type = pattern_type %Z.type.55c [concrete]
// CHECK:STDOUT:   %T.patt.3ce: %pattern_type.0c3 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.4c7: %Z.type.55c = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type: type = facet_access_type %T.4c7 [symbolic]
// CHECK:STDOUT:   %pattern_type.780: type = pattern_type %T.as_type [symbolic]
// CHECK:STDOUT:   %t.param_patt: %pattern_type.780 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %t.patt: %pattern_type.780 = wrapper_binding_pattern t, %t.param_patt [symbolic]
// CHECK:STDOUT:   %F.type: type = fn_type @F [concrete]
// CHECK:STDOUT:   %F: %F.type = struct_value () [concrete]
// CHECK:STDOUT:   %require_complete.810: <witness> = require_complete_type %T.as_type [symbolic]
// CHECK:STDOUT:   %Z.lookup_impl_witness: <witness> = lookup_impl_witness %T.4c7, @Z, @Z(%C) [symbolic]
// CHECK:STDOUT:   %impl.elem0: type = impl_witness_access %Z.lookup_impl_witness, element0 [symbolic]
// CHECK:STDOUT:   %require_complete.4ac: <witness> = require_complete_type %impl.elem0 [symbolic]
// CHECK:STDOUT:   %pattern_type.af1: type = pattern_type %impl.elem0 [symbolic]
// CHECK:STDOUT:   %a.patt: %pattern_type.af1 = value_binding_pattern a [symbolic]
// CHECK:STDOUT:   %ImplicitAs.type.0ff: type = generic_interface_type @ImplicitAs [concrete]
// CHECK:STDOUT:   %ImplicitAs.generic: %ImplicitAs.type.0ff = struct_value () [concrete]
// CHECK:STDOUT:   %Dest: type = symbolic_binding Dest, 0 [symbolic]
// CHECK:STDOUT:   %ImplicitAs.type.ac7: type = facet_type <@ImplicitAs, @ImplicitAs(%Dest)> [symbolic]
// CHECK:STDOUT:   %Self.ccc: %ImplicitAs.type.ac7 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %ImplicitAs.assoc_type.07d: type = assoc_entity_type @ImplicitAs, @ImplicitAs(%Dest) [symbolic]
// CHECK:STDOUT:   %ImplicitAs.WithSelf.Convert.type.5f5: type = fn_type @ImplicitAs.WithSelf.Convert, @ImplicitAs.WithSelf(%Dest, %Self.ccc) [symbolic]
// CHECK:STDOUT:   %ImplicitAs.WithSelf.Convert.62f: %ImplicitAs.WithSelf.Convert.type.5f5 = struct_value () [symbolic]
// CHECK:STDOUT:   %ImplicitAs.type.863: type = facet_type <@ImplicitAs, @ImplicitAs(%impl.elem0)> [symbolic]
// CHECK:STDOUT:   %ImplicitAs.assoc_type.58a: type = assoc_entity_type @ImplicitAs, @ImplicitAs(%impl.elem0) [symbolic]
// CHECK:STDOUT:   %assoc0.d21: %ImplicitAs.assoc_type.58a = assoc_entity element0, imports.%Core.import_ref.089 [symbolic]
// CHECK:STDOUT:   %require_complete.21b: <witness> = require_complete_type %ImplicitAs.type.863 [symbolic]
// CHECK:STDOUT:   %assoc0.516: %ImplicitAs.assoc_type.07d = assoc_entity element0, imports.%Core.import_ref.403 [symbolic]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .ImplicitAs = %Core.ImplicitAs
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.ImplicitAs: %ImplicitAs.type.0ff = import_ref Core//prelude/parts/as, ImplicitAs, loaded [concrete = constants.%ImplicitAs.generic]
// CHECK:STDOUT:   %Core.import_ref.3c3: @ImplicitAs.WithSelf.%ImplicitAs.assoc_type (%ImplicitAs.assoc_type.07d) = import_ref Core//prelude/parts/as, loc{{\d+_\d+}}, loaded [symbolic = @ImplicitAs.WithSelf.%assoc0 (constants.%assoc0.516)]
// CHECK:STDOUT:   %Core.import_ref.089: @ImplicitAs.WithSelf.%ImplicitAs.WithSelf.Convert.type (%ImplicitAs.WithSelf.Convert.type.5f5) = import_ref Core//prelude/parts/as, loc{{\d+_\d+}}, loaded [symbolic = @ImplicitAs.WithSelf.%ImplicitAs.WithSelf.Convert (constants.%ImplicitAs.WithSelf.Convert.62f)]
// CHECK:STDOUT:   %Core.import_ref.403 = import_ref Core//prelude/parts/as, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   package: <namespace> = namespace [concrete] {
// CHECK:STDOUT:     .Core = imports.%Core
// CHECK:STDOUT:     .Z = %Z.decl
// CHECK:STDOUT:     .Y = %Y.decl
// CHECK:STDOUT:     .C = %C.decl
// CHECK:STDOUT:     .F = %F.decl
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.import = import Core
// CHECK:STDOUT:   %Z.decl: %Z.type.c39 = interface_decl @Z [concrete = constants.%Z.generic] {
// CHECK:STDOUT:     %T.patt.loc3_14.1: %pattern_type.e48 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc3_14.2 (constants.%T.patt.a4c)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %.loc3_16.1: type = splice_block %.loc3_16.2 [concrete = type] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.e58]
// CHECK:STDOUT:       %.loc3_16.2: type = type_literal type [concrete = type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc3_14.2: type = symbolic_binding T, 0 [symbolic = %T.loc3_14.1 (constants.%T.67d)]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Y.decl: type = interface_decl @Y [concrete = constants.%Y.type] {} {}
// CHECK:STDOUT:   %C.decl: type = class_decl @C [concrete = constants.%C] {} {}
// CHECK:STDOUT:   impl_decl @T.as.Z.impl.eb9 [concrete] {
// CHECK:STDOUT:     %T.patt.loc10_15.1: %pattern_type.e48 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc10_15.2 (constants.%T.patt.a4c)]
// CHECK:STDOUT:     %S.patt.loc10_24.1: %pattern_type.e48 = symbolic_binding_pattern S, 1 [symbolic = %S.patt.loc10_24.2 (constants.%S.patt)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %T.ref: type = name_ref T, %T.loc10_15.1 [symbolic = %T.loc10_15.2 (constants.%T.67d)]
// CHECK:STDOUT:     %Z.ref: %Z.type.c39 = name_ref Z, file.%Z.decl [concrete = constants.%Z.generic]
// CHECK:STDOUT:     %S.ref: type = name_ref S, %S.loc10_24.1 [symbolic = %S.loc10_24.2 (constants.%S)]
// CHECK:STDOUT:     %Z.type.loc10_40.1: type = facet_type <@Z, @Z(constants.%S)> [symbolic = %Z.type.loc10_40.2 (constants.%Z.type.b98)]
// CHECK:STDOUT:     %.Self.frozen.loc10_42.1: @T.as.Z.impl.eb9.%Z.type.loc10_40.2 (%Z.type.b98) = symbolic_binding .Self [symbolic = %.Self.frozen.loc10_42.2 (constants.%.Self.frozen.976)]
// CHECK:STDOUT:     %base_facet_type = requirement_base_facet_type %Z.type.loc10_40.1 [concrete]
// CHECK:STDOUT:     %.Self.ref: %Z.type.b98 = name_ref .Self, %.Self.frozen.loc10_42.1 [symbolic = constants.%.Self.frozen.976]
// CHECK:STDOUT:     %.Self.as_type: type = facet_access_type %.Self.ref [symbolic = constants.%.Self.frozen.as_type.e3a]
// CHECK:STDOUT:     %.loc10_48.1: type = converted %.Self.ref, %.Self.as_type [symbolic = constants.%.Self.frozen.as_type.e3a]
// CHECK:STDOUT:     %.loc10_48.2: %Z.assoc_type.f08 = specific_constant @X.%assoc0, @Z.WithSelf(constants.%S, constants.%.Self.frozen.976) [symbolic = constants.%assoc0.f21]
// CHECK:STDOUT:     %X.ref: %Z.assoc_type.f08 = name_ref X, %.loc10_48.2 [symbolic = constants.%assoc0.f21]
// CHECK:STDOUT:     %rewrite.payload.loc10_48.1: <rewrite_target_payload> = rewrite_target_payload constants.%.Self.frozen.976, @Z, @Z(constants.%S) [symbolic = constants.%rewrite.payload.4d4]
// CHECK:STDOUT:     %rewrite.elem0.loc10_48.1: type = rewrite_target %rewrite.payload.loc10_48.1, element0 [symbolic = constants.%rewrite.elem0.65c]
// CHECK:STDOUT:     %.loc10_54.1: %empty_tuple.type = tuple_literal () [concrete = constants.%empty_tuple]
// CHECK:STDOUT:     %.loc10_54.2: type = converted %.loc10_54.1, constants.%empty_tuple.type [concrete = constants.%empty_tuple.type]
// CHECK:STDOUT:     %rewrite.loc10_51.1 = requirement_rewrite %rewrite.elem0.loc10_48.1, %.loc10_54.2 [concrete]
// CHECK:STDOUT:     %rewrite.payload.loc10_48.2: <rewrite_target_payload> = rewrite_target_payload constants.%.Self.3fb, @Z, @Z(constants.%S) [symbolic = constants.%rewrite.payload.ae9]
// CHECK:STDOUT:     %rewrite.elem0.loc10_48.2: type = rewrite_target %rewrite.payload.loc10_48.2, element0 [symbolic = constants.%rewrite.elem0.a48]
// CHECK:STDOUT:     %rewrite.loc10_51.2 = requirement_rewrite %rewrite.elem0.loc10_48.2, %.loc10_54.2 [concrete]
// CHECK:STDOUT:     %.loc10_42: type = where_expr [symbolic = %Z_where.type (constants.%Z_where.type.4ab)] {
// CHECK:STDOUT:       %base_facet_type = requirement_base_facet_type %Z.type.loc10_40.1 [concrete]
// CHECK:STDOUT:       %rewrite.loc10_51.2 = requirement_rewrite %rewrite.elem0.loc10_48.2, %.loc10_54.2 [concrete]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %.loc10_17.1: type = splice_block %.loc10_17.2 [concrete = type] {
// CHECK:STDOUT:       %.Self.frozen.loc10_15: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.e58]
// CHECK:STDOUT:       %.loc10_17.2: type = type_literal type [concrete = type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc10_15.1: type = symbolic_binding T, 0 [symbolic = %T.loc10_15.2 (constants.%T.67d)]
// CHECK:STDOUT:     %.loc10_26.1: type = splice_block %.loc10_26.2 [concrete = type] {
// CHECK:STDOUT:       %.Self.frozen.loc10_24: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.e58]
// CHECK:STDOUT:       %.loc10_26.2: type = type_literal type [concrete = type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %S.loc10_24.1: type = symbolic_binding S, 1 [symbolic = %S.loc10_24.2 (constants.%S)]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc10: <witness> = impl_self_witness @T.as.Z.impl.eb9.%T.ref, @Z, @Z(constants.%S) [symbolic = @T.as.Z.impl.eb9.%.loc10_56 (constants.%.a4f)]
// CHECK:STDOUT:   impl_decl @T.as.Z.impl.bb6 [concrete] {
// CHECK:STDOUT:     %T.patt.loc12_15.1: %pattern_type.e48 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc12_15.2 (constants.%T.patt.a4c)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %T.ref.loc12_23: type = name_ref T, %T.loc12_15.1 [symbolic = %T.loc12_15.2 (constants.%T.67d)]
// CHECK:STDOUT:     %Z.ref: %Z.type.c39 = name_ref Z, file.%Z.decl [concrete = constants.%Z.generic]
// CHECK:STDOUT:     %C.ref: type = name_ref C, file.%C.decl [concrete = constants.%C]
// CHECK:STDOUT:     %Z.type: type = facet_type <@Z, @Z(constants.%C)> [concrete = constants.%Z.type.55c]
// CHECK:STDOUT:     %.Self.frozen.loc12_33: %Z.type.55c = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.ca2]
// CHECK:STDOUT:     %base_facet_type = requirement_base_facet_type %Z.type [concrete]
// CHECK:STDOUT:     %.Self.ref: %Z.type.55c = name_ref .Self, %.Self.frozen.loc12_33 [symbolic_self = constants.%.Self.frozen.ca2]
// CHECK:STDOUT:     %.Self.as_type: type = facet_access_type %.Self.ref [symbolic_self = constants.%.Self.frozen.as_type.182]
// CHECK:STDOUT:     %.loc12_39.1: type = converted %.Self.ref, %.Self.as_type [symbolic_self = constants.%.Self.frozen.as_type.182]
// CHECK:STDOUT:     %.loc12_39.2: %Z.assoc_type.714 = specific_constant @X.%assoc0, @Z.WithSelf(constants.%C, constants.%.Self.frozen.ca2) [concrete = constants.%assoc0.fd2]
// CHECK:STDOUT:     %X.ref: %Z.assoc_type.714 = name_ref X, %.loc12_39.2 [concrete = constants.%assoc0.fd2]
// CHECK:STDOUT:     %rewrite.payload.loc12_39.1: <rewrite_target_payload> = rewrite_target_payload constants.%.Self.frozen.ca2, @Z, @Z(constants.%C) [symbolic_self = constants.%rewrite.payload.707]
// CHECK:STDOUT:     %rewrite.elem0.loc12_39.1: type = rewrite_target %rewrite.payload.loc12_39.1, element0 [symbolic_self = constants.%rewrite.elem0.616]
// CHECK:STDOUT:     %T.ref.loc12_44: type = name_ref T, %T.loc12_15.1 [symbolic = constants.%T.67d]
// CHECK:STDOUT:     %rewrite.loc12_42.1 = requirement_rewrite %rewrite.elem0.loc12_39.1, %T.ref.loc12_44 [concrete]
// CHECK:STDOUT:     %rewrite.payload.loc12_39.2: <rewrite_target_payload> = rewrite_target_payload constants.%.Self.85c, @Z, @Z(constants.%C) [symbolic_self = constants.%rewrite.payload.df6]
// CHECK:STDOUT:     %rewrite.elem0.loc12_39.2: type = rewrite_target %rewrite.payload.loc12_39.2, element0 [symbolic_self = constants.%rewrite.elem0.00c]
// CHECK:STDOUT:     %rewrite.loc12_42.2 = requirement_rewrite %rewrite.elem0.loc12_39.2, %T.ref.loc12_44 [concrete]
// CHECK:STDOUT:     %.loc12_33: type = where_expr [symbolic = %Z_where.type (constants.%Z_where.type.93c)] {
// CHECK:STDOUT:       %base_facet_type = requirement_base_facet_type %Z.type [concrete]
// CHECK:STDOUT:       %rewrite.loc12_42.2 = requirement_rewrite %rewrite.elem0.loc12_39.2, %T.ref.loc12_44 [concrete]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %.loc12_17.1: type = splice_block %.loc12_17.2 [concrete = type] {
// CHECK:STDOUT:       %.Self.frozen.loc12_15: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.e58]
// CHECK:STDOUT:       %.loc12_17.2: type = type_literal type [concrete = type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc12_15.1: type = symbolic_binding T, 0 [symbolic = %T.loc12_15.2 (constants.%T.67d)]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc12: <witness> = impl_self_witness @T.as.Z.impl.bb6.%T.ref.loc12_23, @Z, @Z(constants.%C) [symbolic = @T.as.Z.impl.bb6.%.loc12_46 (constants.%.797)]
// CHECK:STDOUT:   %F.decl: %F.type = fn_decl @F [concrete = constants.%F] {
// CHECK:STDOUT:     %T.patt.loc14_15.1: %pattern_type.0c3 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc14_15.2 (constants.%T.patt.3ce)]
// CHECK:STDOUT:     %t.param_patt.loc14_24.1: @F.%pattern_type.loc14 (%pattern_type.780) = value_param_pattern [symbolic = %t.param_patt.loc14_24.2 (constants.%t.param_patt)]
// CHECK:STDOUT:     %t.patt.loc14_24.1: @F.%pattern_type.loc14 (%pattern_type.780) = wrapper_binding_pattern t, %t.param_patt.loc14_24.1 [symbolic = %t.patt.loc14_24.2 (constants.%t.patt)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %.loc14_20: type = splice_block %Z.type [concrete = constants.%Z.type.55c] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.e58]
// CHECK:STDOUT:       %Z.ref: %Z.type.c39 = name_ref Z, file.%Z.decl [concrete = constants.%Z.generic]
// CHECK:STDOUT:       %C.ref: type = name_ref C, file.%C.decl [concrete = constants.%C]
// CHECK:STDOUT:       %Z.type: type = facet_type <@Z, @Z(constants.%C)> [concrete = constants.%Z.type.55c]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc14_15.2: %Z.type.55c = symbolic_binding T, 0 [symbolic = %T.loc14_15.1 (constants.%T.4c7)]
// CHECK:STDOUT:     %t.param: @F.%T.as_type.loc14_26.1 (%T.as_type) = value_param call_param0
// CHECK:STDOUT:     %.loc14_26.1: type = splice_block %.loc14_26.2 [symbolic = %T.as_type.loc14_26.1 (constants.%T.as_type)] {
// CHECK:STDOUT:       %T.ref.loc14: %Z.type.55c = name_ref T, %T.loc14_15.2 [symbolic = %T.loc14_15.1 (constants.%T.4c7)]
// CHECK:STDOUT:       %T.as_type.loc14_26.2: type = facet_access_type %T.ref.loc14 [symbolic = %T.as_type.loc14_26.1 (constants.%T.as_type)]
// CHECK:STDOUT:       %.loc14_26.2: type = converted %T.ref.loc14, %T.as_type.loc14_26.2 [symbolic = %T.as_type.loc14_26.1 (constants.%T.as_type)]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %t: @F.%T.as_type.loc14_26.1 (%T.as_type) = wrapper_binding t, %t.param
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic interface @Z(%T.loc3_14.2: type) {
// CHECK:STDOUT:   %T.patt.loc3_14.2: %pattern_type.e48 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc3_14.2 (constants.%T.patt.a4c)]
// CHECK:STDOUT:   %T.loc3_14.1: type = symbolic_binding T, 0 [symbolic = %T.loc3_14.1 (constants.%T.67d)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Z.type: type = facet_type <@Z, @Z(%T.loc3_14.1)> [symbolic = %Z.type (constants.%Z.type.b9b)]
// CHECK:STDOUT:   %Self.loc3_22.2: @Z.%Z.type (%Z.type.b9b) = symbolic_binding Self, 1 [symbolic = %Self.loc3_22.2 (constants.%Self.af3)]
// CHECK:STDOUT:
// CHECK:STDOUT:   interface {
// CHECK:STDOUT:     %Self.loc3_22.1: @Z.%Z.type (%Z.type.b9b) = symbolic_binding Self, 1 [symbolic = %Self.loc3_22.2 (constants.%Self.af3)]
// CHECK:STDOUT:     %Z.WithSelf.decl = interface_with_self_decl @Z [concrete]
// CHECK:STDOUT:
// CHECK:STDOUT:   !with Self:
// CHECK:STDOUT:     %X: type = assoc_const_decl @X [concrete] {
// CHECK:STDOUT:       %assoc0: @Z.WithSelf.%Z.assoc_type (%Z.assoc_type.795) = assoc_entity element0, @Z.WithSelf.%X [symbolic = @Z.WithSelf.%assoc0 (constants.%assoc0.bc3)]
// CHECK:STDOUT:     }
// CHECK:STDOUT:
// CHECK:STDOUT:   !members:
// CHECK:STDOUT:     .Self = %Self.loc3_22.1
// CHECK:STDOUT:     .X = @X.%assoc0
// CHECK:STDOUT:     witness = (@Z.WithSelf.%X)
// CHECK:STDOUT:
// CHECK:STDOUT:   !requires:
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: interface @Y {
// CHECK:STDOUT:   %Self: %Y.type = symbolic_binding Self, 0 [symbolic = constants.%Self.536]
// CHECK:STDOUT:   %Y.WithSelf.decl = interface_with_self_decl @Y [concrete]
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   .Self = %Self
// CHECK:STDOUT:   witness = ()
// CHECK:STDOUT:
// CHECK:STDOUT: !requires:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic impl @T.as.Z.impl.eb9(%T.loc10_15.1: type, %S.loc10_24.1: type) {
// CHECK:STDOUT:   %T.patt.loc10_15.2: %pattern_type.e48 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc10_15.2 (constants.%T.patt.a4c)]
// CHECK:STDOUT:   %T.loc10_15.2: type = symbolic_binding T, 0 [symbolic = %T.loc10_15.2 (constants.%T.67d)]
// CHECK:STDOUT:   %S.patt.loc10_24.2: %pattern_type.e48 = symbolic_binding_pattern S, 1 [symbolic = %S.patt.loc10_24.2 (constants.%S.patt)]
// CHECK:STDOUT:   %S.loc10_24.2: type = symbolic_binding S, 1 [symbolic = %S.loc10_24.2 (constants.%S)]
// CHECK:STDOUT:   %Z.type.loc10_40.2: type = facet_type <@Z, @Z(%S.loc10_24.2)> [symbolic = %Z.type.loc10_40.2 (constants.%Z.type.b98)]
// CHECK:STDOUT:   %.Self.frozen.loc10_42.2: @T.as.Z.impl.eb9.%Z.type.loc10_40.2 (%Z.type.b98) = symbolic_binding .Self [symbolic = %.Self.frozen.loc10_42.2 (constants.%.Self.frozen.976)]
// CHECK:STDOUT:   %.Self: @T.as.Z.impl.eb9.%Z.type.loc10_40.2 (%Z.type.b98) = symbolic_binding .Self [symbolic = %.Self (constants.%.Self.3fb)]
// CHECK:STDOUT:   %rewrite.payload.loc10_42: <rewrite_target_payload> = rewrite_target_payload %.Self, @Z, @Z(%S.loc10_24.2) [symbolic = %rewrite.payload.loc10_42 (constants.%rewrite.payload.ae9)]
// CHECK:STDOUT:   %rewrite.elem0.loc10_42: type = rewrite_target %rewrite.payload.loc10_42, element0 [symbolic = %rewrite.elem0.loc10_42 (constants.%rewrite.elem0.a48)]
// CHECK:STDOUT:   %Z_where.type: type = facet_type <@Z, @Z(%S.loc10_24.2) where %rewrite.elem0.loc10_42 = constants.%empty_tuple.type> [symbolic = %Z_where.type (constants.%Z_where.type.4ab)]
// CHECK:STDOUT:   %.loc10_56: <witness> = impl_self_witness %T.loc10_15.2, @Z, @Z(%S.loc10_24.2) [symbolic = %.loc10_56 (constants.%.a4f)]
// CHECK:STDOUT:   %Z.impl_witness.loc10_56.2: <witness> = impl_witness %Z.impl_witness_table, @T.as.Z.impl.eb9(%T.loc10_15.2, %S.loc10_24.2) [symbolic = %Z.impl_witness.loc10_56.2 (constants.%Z.impl_witness.3de)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete: <witness> = require_complete_type %Z.type.loc10_40.2 [symbolic = %require_complete (constants.%require_complete.200)]
// CHECK:STDOUT:
// CHECK:STDOUT:   impl: %T.ref as %Z.type.loc10_40.1 {
// CHECK:STDOUT:     %Z.impl_witness_table = impl_witness_table (%impl_witness_assoc_constant), @T.as.Z.impl.eb9 [concrete]
// CHECK:STDOUT:     %Z.impl_witness.loc10_56.1: <witness> = impl_witness %Z.impl_witness_table, @T.as.Z.impl.eb9(constants.%T.67d, constants.%S) [symbolic = %Z.impl_witness.loc10_56.2 (constants.%Z.impl_witness.3de)]
// CHECK:STDOUT:     %impl_witness_assoc_constant: type = impl_witness_assoc_constant constants.%empty_tuple.type [concrete = constants.%empty_tuple.type]
// CHECK:STDOUT:
// CHECK:STDOUT:   !members:
// CHECK:STDOUT:     extend %Z.type.loc10_40.1
// CHECK:STDOUT:     witness = %Z.impl_witness.loc10_56.1
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic impl @T.as.Z.impl.bb6(%T.loc12_15.1: type) {
// CHECK:STDOUT:   %T.patt.loc12_15.2: %pattern_type.e48 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc12_15.2 (constants.%T.patt.a4c)]
// CHECK:STDOUT:   %T.loc12_15.2: type = symbolic_binding T, 0 [symbolic = %T.loc12_15.2 (constants.%T.67d)]
// CHECK:STDOUT:   %Z_where.type: type = facet_type <@Z, @Z(constants.%C) where constants.%rewrite.elem0.00c = %T.loc12_15.2> [symbolic = %Z_where.type (constants.%Z_where.type.93c)]
// CHECK:STDOUT:   %.loc12_46: <witness> = impl_self_witness %T.loc12_15.2, @Z, @Z(constants.%C) [symbolic = %.loc12_46 (constants.%.797)]
// CHECK:STDOUT:   %Z.impl_witness.loc12_46.2: <witness> = impl_witness %Z.impl_witness_table, @T.as.Z.impl.bb6(%T.loc12_15.2) [symbolic = %Z.impl_witness.loc12_46.2 (constants.%Z.impl_witness.06a)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:
// CHECK:STDOUT:   impl: %T.ref.loc12_23 as %Z.type {
// CHECK:STDOUT:     %Z.impl_witness_table = impl_witness_table (%impl_witness_assoc_constant), @T.as.Z.impl.bb6 [concrete]
// CHECK:STDOUT:     %Z.impl_witness.loc12_46.1: <witness> = impl_witness %Z.impl_witness_table, @T.as.Z.impl.bb6(constants.%T.67d) [symbolic = %Z.impl_witness.loc12_46.2 (constants.%Z.impl_witness.06a)]
// CHECK:STDOUT:     %impl_witness_assoc_constant: type = impl_witness_assoc_constant constants.%T.67d [symbolic = %T.loc12_15.2 (constants.%T.67d)]
// CHECK:STDOUT:
// CHECK:STDOUT:   !members:
// CHECK:STDOUT:     extend %Z.type
// CHECK:STDOUT:     witness = %Z.impl_witness.loc12_46.1
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: class @C {
// CHECK:STDOUT:   %complete_type: <witness> = complete_type_witness constants.%empty_struct_type [concrete = constants.%complete_type]
// CHECK:STDOUT:   complete_type_witness = %complete_type
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   .Self = constants.%C
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @F(%T.loc14_15.2: %Z.type.55c) {
// CHECK:STDOUT:   %T.patt.loc14_15.2: %pattern_type.0c3 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc14_15.2 (constants.%T.patt.3ce)]
// CHECK:STDOUT:   %T.loc14_15.1: %Z.type.55c = symbolic_binding T, 0 [symbolic = %T.loc14_15.1 (constants.%T.4c7)]
// CHECK:STDOUT:   %T.as_type.loc14_26.1: type = facet_access_type %T.loc14_15.1 [symbolic = %T.as_type.loc14_26.1 (constants.%T.as_type)]
// CHECK:STDOUT:   %pattern_type.loc14: type = pattern_type %T.as_type.loc14_26.1 [symbolic = %pattern_type.loc14 (constants.%pattern_type.780)]
// CHECK:STDOUT:   %t.param_patt.loc14_24.2: @F.%pattern_type.loc14 (%pattern_type.780) = value_param_pattern [symbolic = %t.param_patt.loc14_24.2 (constants.%t.param_patt)]
// CHECK:STDOUT:   %t.patt.loc14_24.2: @F.%pattern_type.loc14 (%pattern_type.780) = wrapper_binding_pattern t, %t.param_patt.loc14_24.2 [symbolic = %t.patt.loc14_24.2 (constants.%t.patt)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc14: <witness> = require_complete_type %T.as_type.loc14_26.1 [symbolic = %require_complete.loc14 (constants.%require_complete.810)]
// CHECK:STDOUT:   %Z.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc14_15.1, @Z, @Z(constants.%C) [symbolic = %Z.lookup_impl_witness (constants.%Z.lookup_impl_witness)]
// CHECK:STDOUT:   %impl.elem0.loc23_18.2: type = impl_witness_access %Z.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc23_18.2 (constants.%impl.elem0)]
// CHECK:STDOUT:   %require_complete.loc23_18: <witness> = require_complete_type %impl.elem0.loc23_18.2 [symbolic = %require_complete.loc23_18 (constants.%require_complete.4ac)]
// CHECK:STDOUT:   %pattern_type.loc23: type = pattern_type %impl.elem0.loc23_18.2 [symbolic = %pattern_type.loc23 (constants.%pattern_type.af1)]
// CHECK:STDOUT:   %a.patt.loc23_15.2: @F.%pattern_type.loc23 (%pattern_type.af1) = value_binding_pattern a [symbolic = %a.patt.loc23_15.2 (constants.%a.patt)]
// CHECK:STDOUT:   %ImplicitAs.type.loc23_23.2: type = facet_type <@ImplicitAs, @ImplicitAs(%impl.elem0.loc23_18.2)> [symbolic = %ImplicitAs.type.loc23_23.2 (constants.%ImplicitAs.type.863)]
// CHECK:STDOUT:   %require_complete.loc23_23: <witness> = require_complete_type %ImplicitAs.type.loc23_23.2 [symbolic = %require_complete.loc23_23 (constants.%require_complete.21b)]
// CHECK:STDOUT:   %ImplicitAs.assoc_type: type = assoc_entity_type @ImplicitAs, @ImplicitAs(%impl.elem0.loc23_18.2) [symbolic = %ImplicitAs.assoc_type (constants.%ImplicitAs.assoc_type.58a)]
// CHECK:STDOUT:   %assoc0: @F.%ImplicitAs.assoc_type (%ImplicitAs.assoc_type.58a) = assoc_entity element0, imports.%Core.import_ref.089 [symbolic = %assoc0 (constants.%assoc0.d21)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%t.param: @F.%T.as_type.loc14_26.1 (%T.as_type)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %t.ref: @F.%T.as_type.loc14_26.1 (%T.as_type) = name_ref t, %t
// CHECK:STDOUT:     %ImplicitAs.type.loc23_23.1: type = facet_type <@ImplicitAs, @ImplicitAs(constants.%impl.elem0)> [symbolic = %ImplicitAs.type.loc23_23.2 (constants.%ImplicitAs.type.863)]
// CHECK:STDOUT:     %.loc23_23.1: @F.%ImplicitAs.assoc_type (%ImplicitAs.assoc_type.58a) = specific_constant imports.%Core.import_ref.3c3, @ImplicitAs.WithSelf(constants.%impl.elem0, constants.%Self.ccc) [symbolic = %assoc0 (constants.%assoc0.d21)]
// CHECK:STDOUT:     %Convert.ref: @F.%ImplicitAs.assoc_type (%ImplicitAs.assoc_type.58a) = name_ref Convert, %.loc23_23.1 [symbolic = %assoc0 (constants.%assoc0.d21)]
// CHECK:STDOUT:     %.loc23_23.2: @F.%impl.elem0.loc23_18.2 (%impl.elem0) = converted %t.ref, <error> [concrete = <error>]
// CHECK:STDOUT:     %.loc23_18.1: type = splice_block %impl.elem0.loc23_18.1 [symbolic = %impl.elem0.loc23_18.2 (constants.%impl.elem0)] {
// CHECK:STDOUT:       %T.ref.loc23: %Z.type.55c = name_ref T, %T.loc14_15.2 [symbolic = %T.loc14_15.1 (constants.%T.4c7)]
// CHECK:STDOUT:       %T.as_type.loc23: type = facet_access_type %T.ref.loc23 [symbolic = %T.as_type.loc14_26.1 (constants.%T.as_type)]
// CHECK:STDOUT:       %.loc23_18.2: type = converted %T.ref.loc23, %T.as_type.loc23 [symbolic = %T.as_type.loc14_26.1 (constants.%T.as_type)]
// CHECK:STDOUT:       %.loc23_18.3: %Z.assoc_type.714 = specific_constant @X.%assoc0, @Z.WithSelf(constants.%C, constants.%T.4c7) [concrete = constants.%assoc0.fd2]
// CHECK:STDOUT:       %X.ref: %Z.assoc_type.714 = name_ref X, %.loc23_18.3 [concrete = constants.%assoc0.fd2]
// CHECK:STDOUT:       %impl.elem0.loc23_18.1: type = impl_witness_access constants.%Z.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc23_18.2 (constants.%impl.elem0)]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %a: @F.%impl.elem0.loc23_18.2 (%impl.elem0) = wrapper_binding a, <error> [concrete = <error>]
// CHECK:STDOUT:     name_binding_decl {
// CHECK:STDOUT:       %a.patt.loc23_15.1: @F.%pattern_type.loc23 (%pattern_type.af1) = value_binding_pattern a [symbolic = %a.patt.loc23_15.2 (constants.%a.patt)]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     return
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z(constants.%T.67d) {
// CHECK:STDOUT:   %T.patt.loc3_14.2 => constants.%T.patt.a4c
// CHECK:STDOUT:   %T.loc3_14.1 => constants.%T.67d
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z.WithSelf(constants.%T.67d, constants.%Self.af3) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Y.WithSelf(constants.%Self.536) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z(constants.%S) {
// CHECK:STDOUT:   %T.patt.loc3_14.2 => constants.%T.patt.a4c
// CHECK:STDOUT:   %T.loc3_14.1 => constants.%S
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Z.type => constants.%Z.type.b98
// CHECK:STDOUT:   %Self.loc3_22.2 => constants.%Self.2d1
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z.WithSelf(constants.%S, constants.%Self.af3) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T => constants.%S
// CHECK:STDOUT:   %Z.assoc_type => constants.%Z.assoc_type.f08
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.f21
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z.WithSelf(constants.%S, constants.%.Self.frozen.976) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T => constants.%S
// CHECK:STDOUT:   %Z.assoc_type => constants.%Z.assoc_type.f08
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.f21
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @T.as.Z.impl.eb9(constants.%T.67d, constants.%S) {
// CHECK:STDOUT:   %T.patt.loc10_15.2 => constants.%T.patt.a4c
// CHECK:STDOUT:   %T.loc10_15.2 => constants.%T.67d
// CHECK:STDOUT:   %S.patt.loc10_24.2 => constants.%S.patt
// CHECK:STDOUT:   %S.loc10_24.2 => constants.%S
// CHECK:STDOUT:   %Z.type.loc10_40.2 => constants.%Z.type.b98
// CHECK:STDOUT:   %.Self.frozen.loc10_42.2 => constants.%.Self.frozen.976
// CHECK:STDOUT:   %.Self => constants.%.Self.3fb
// CHECK:STDOUT:   %rewrite.payload.loc10_42 => constants.%rewrite.payload.ae9
// CHECK:STDOUT:   %rewrite.elem0.loc10_42 => constants.%rewrite.elem0.a48
// CHECK:STDOUT:   %Z_where.type => constants.%Z_where.type.4ab
// CHECK:STDOUT:   %.loc10_56 => constants.%.a4f
// CHECK:STDOUT:   %Z.impl_witness.loc10_56.2 => constants.%Z.impl_witness.3de
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z.WithSelf(constants.%S, constants.%Z.facet.935) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T => constants.%S
// CHECK:STDOUT:   %Z.assoc_type => constants.%Z.assoc_type.f08
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.f21
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z(constants.%C) {
// CHECK:STDOUT:   %T.patt.loc3_14.2 => constants.%T.patt.a4c
// CHECK:STDOUT:   %T.loc3_14.1 => constants.%C
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Z.type => constants.%Z.type.55c
// CHECK:STDOUT:   %Self.loc3_22.2 => constants.%Self.5bf
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z.WithSelf(constants.%C, constants.%Self.af3) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T => constants.%C
// CHECK:STDOUT:   %Z.assoc_type => constants.%Z.assoc_type.714
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.fd2
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z.WithSelf(constants.%C, constants.%.Self.frozen.ca2) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T => constants.%C
// CHECK:STDOUT:   %Z.assoc_type => constants.%Z.assoc_type.714
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.fd2
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @T.as.Z.impl.bb6(constants.%T.67d) {
// CHECK:STDOUT:   %T.patt.loc12_15.2 => constants.%T.patt.a4c
// CHECK:STDOUT:   %T.loc12_15.2 => constants.%T.67d
// CHECK:STDOUT:   %Z_where.type => constants.%Z_where.type.93c
// CHECK:STDOUT:   %.loc12_46 => constants.%.797
// CHECK:STDOUT:   %Z.impl_witness.loc12_46.2 => constants.%Z.impl_witness.06a
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z.WithSelf(constants.%C, constants.%Z.facet.77c) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T => constants.%C
// CHECK:STDOUT:   %Z.assoc_type => constants.%Z.assoc_type.714
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.fd2
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @F(constants.%T.4c7) {
// CHECK:STDOUT:   %T.patt.loc14_15.2 => constants.%T.patt.3ce
// CHECK:STDOUT:   %T.loc14_15.1 => constants.%T.4c7
// CHECK:STDOUT:   %T.as_type.loc14_26.1 => constants.%T.as_type
// CHECK:STDOUT:   %pattern_type.loc14 => constants.%pattern_type.780
// CHECK:STDOUT:   %t.param_patt.loc14_24.2 => constants.%t.param_patt
// CHECK:STDOUT:   %t.patt.loc14_24.2 => constants.%t.patt
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z.WithSelf(constants.%C, constants.%T.4c7) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T => constants.%C
// CHECK:STDOUT:   %Z.assoc_type => constants.%Z.assoc_type.714
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.fd2
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- final_impl_rewrite_of_symbolic_through_impl_lookup.carbon = $final_impl_rewrite_of_symbolic_through_impl_lookup
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %Ptr.type: type = facet_type <@Ptr> [concrete]
// CHECK:STDOUT:   %Self.fde: %Ptr.type = symbolic_binding Self, 0 [symbolic]
// CHECK:STDOUT:   %Ptr.assoc_type: type = assoc_entity_type @Ptr [concrete]
// CHECK:STDOUT:   %assoc0.b1a: %Ptr.assoc_type = assoc_entity element0, @Ptr.WithSelf.%Type [concrete]
// CHECK:STDOUT:   %.Self.frozen.e58: type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.e48: type = pattern_type type [concrete]
// CHECK:STDOUT:   %U.patt.a4c: %pattern_type.e48 = symbolic_binding_pattern U, 0 [symbolic]
// CHECK:STDOUT:   %U.67d: type = symbolic_binding U, 0 [symbolic]
// CHECK:STDOUT:   %.Self.frozen.a7f: %Ptr.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %.Self.frozen.as_type: type = facet_access_type %.Self.frozen.a7f [symbolic_self]
// CHECK:STDOUT:   %rewrite.payload.863: <rewrite_target_payload> = rewrite_target_payload %.Self.frozen.a7f, @Ptr [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.534: type = rewrite_target %rewrite.payload.863, element0 [symbolic_self]
// CHECK:STDOUT:   %ptr.e8f8f9.1: type = ptr_type %U.67d [symbolic]
// CHECK:STDOUT:   %.Self: %Ptr.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.payload.952: <rewrite_target_payload> = rewrite_target_payload %.Self, @Ptr [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.4d6: type = rewrite_target %rewrite.payload.952, element0 [symbolic_self]
// CHECK:STDOUT:   %Ptr_where.type.4b42b8.1: type = facet_type <@Ptr where %rewrite.elem0.4d6 = %ptr.e8f8f9.1> [symbolic]
// CHECK:STDOUT:   %.f8fe26.1: <witness> = impl_self_witness %U.67d, @Ptr [symbolic]
// CHECK:STDOUT:   %Ptr.impl_witness.3b0c17.1: <witness> = impl_witness @U.as.Ptr.impl.%Ptr.impl_witness_table, @U.as.Ptr.impl(%U.67d) [symbolic]
// CHECK:STDOUT:   %Ptr.facet.69f99f.1: %Ptr.type = facet_value %U.67d, (%Ptr.impl_witness.3b0c17.1) [symbolic]
// CHECK:STDOUT:   %T.patt.a4c: %pattern_type.e48 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.67d: type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %pattern_type.51d: type = pattern_type %T.67d [symbolic]
// CHECK:STDOUT:   %t.patt: %pattern_type.51d = ref_binding_pattern t [symbolic]
// CHECK:STDOUT:   %t.param_patt: %pattern_type.51d = var_param_pattern %t.patt [symbolic]
// CHECK:STDOUT:   %ptr.e8f8f9.2: type = ptr_type %T.67d [symbolic]
// CHECK:STDOUT:   %Ptr_where.type.4b42b8.2: type = facet_type <@Ptr where %rewrite.elem0.4d6 = %ptr.e8f8f9.2> [symbolic]
// CHECK:STDOUT:   %.f8fe26.2: <witness> = impl_self_witness %T.67d, @Ptr [symbolic]
// CHECK:STDOUT:   %Ptr.impl_witness.3b0c17.2: <witness> = impl_witness @U.as.Ptr.impl.%Ptr.impl_witness_table, @U.as.Ptr.impl(%T.67d) [symbolic]
// CHECK:STDOUT:   %Ptr.facet.69f99f.2: %Ptr.type = facet_value %T.67d, (%Ptr.impl_witness.3b0c17.2) [symbolic]
// CHECK:STDOUT:   %.cb6: Core.Form = init_form %ptr.e8f8f9.2 [symbolic]
// CHECK:STDOUT:   %pattern_type.4f4: type = pattern_type %ptr.e8f8f9.2 [symbolic]
// CHECK:STDOUT:   %return.param_patt.27f: %pattern_type.4f4 = out_param_pattern [symbolic]
// CHECK:STDOUT:   %return.patt.d67: %pattern_type.4f4 = return_slot_pattern %return.param_patt.27f, %ptr.e8f8f9.2 [symbolic]
// CHECK:STDOUT:   %F.type: type = fn_type @F [concrete]
// CHECK:STDOUT:   %F: %F.type = struct_value () [concrete]
// CHECK:STDOUT:   %require_complete.944: <witness> = require_complete_type %T.67d [symbolic]
// CHECK:STDOUT:   %require_complete.ef1: <witness> = require_complete_type %ptr.e8f8f9.2 [symbolic]
// CHECK:STDOUT:   %Copy.type: type = facet_type <@Copy> [concrete]
// CHECK:STDOUT:   %Copy.lookup_impl_witness.1da: <witness> = lookup_impl_witness %ptr.e8f8f9.2, @Copy [symbolic]
// CHECK:STDOUT:   %Copy.facet: %Copy.type = facet_value %ptr.e8f8f9.2, (%Copy.lookup_impl_witness.1da) [symbolic]
// CHECK:STDOUT:   %Copy.WithSelf.Op.type.eff: type = fn_type @Copy.WithSelf.Op, @Copy.WithSelf(%Copy.facet) [symbolic]
// CHECK:STDOUT:   %.2bf: type = fn_type_with_self_type %Copy.WithSelf.Op.type.eff, %Copy.facet [symbolic]
// CHECK:STDOUT:   %impl.elem0.9ff: %.2bf = impl_witness_access %Copy.lookup_impl_witness.1da, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.dc8: <specific function> = specific_impl_function %impl.elem0.9ff, @Copy.WithSelf.Op(%Copy.facet) [symbolic]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .Copy = %Core.Copy
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.Copy: type = import_ref Core//prelude/parts/copy, Copy, loaded [concrete = constants.%Copy.type]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   package: <namespace> = namespace [concrete] {
// CHECK:STDOUT:     .Core = imports.%Core
// CHECK:STDOUT:     .Ptr = %Ptr.decl
// CHECK:STDOUT:     .F = %F.decl
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.import = import Core
// CHECK:STDOUT:   %Ptr.decl: type = interface_decl @Ptr [concrete = constants.%Ptr.type] {} {}
// CHECK:STDOUT:   impl_decl @U.as.Ptr.impl [concrete] {
// CHECK:STDOUT:     %U.patt.loc7_21.1: %pattern_type.e48 = symbolic_binding_pattern U, 0 [symbolic = %U.patt.loc7_21.2 (constants.%U.patt.a4c)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %U.ref.loc7_29: type = name_ref U, %U.loc7_21.1 [symbolic = %U.loc7_21.2 (constants.%U.67d)]
// CHECK:STDOUT:     %Ptr.ref: type = name_ref Ptr, file.%Ptr.decl [concrete = constants.%Ptr.type]
// CHECK:STDOUT:     %.Self.frozen.loc7_38: %Ptr.type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.a7f]
// CHECK:STDOUT:     %base_facet_type = requirement_base_facet_type %Ptr.ref [concrete]
// CHECK:STDOUT:     %.Self.ref: %Ptr.type = name_ref .Self, %.Self.frozen.loc7_38 [symbolic_self = constants.%.Self.frozen.a7f]
// CHECK:STDOUT:     %.Self.as_type: type = facet_access_type %.Self.ref [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:     %.loc7_44: type = converted %.Self.ref, %.Self.as_type [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:     %Type.ref: %Ptr.assoc_type = name_ref Type, @Type.%assoc0 [concrete = constants.%assoc0.b1a]
// CHECK:STDOUT:     %rewrite.payload.loc7_44.1: <rewrite_target_payload> = rewrite_target_payload constants.%.Self.frozen.a7f, @Ptr [symbolic_self = constants.%rewrite.payload.863]
// CHECK:STDOUT:     %rewrite.elem0.loc7_44.1: type = rewrite_target %rewrite.payload.loc7_44.1, element0 [symbolic_self = constants.%rewrite.elem0.534]
// CHECK:STDOUT:     %U.ref.loc7_52: type = name_ref U, %U.loc7_21.1 [symbolic = constants.%U.67d]
// CHECK:STDOUT:     %ptr.loc7_53: type = ptr_type %U.ref.loc7_52 [symbolic = constants.%ptr.e8f8f9.1]
// CHECK:STDOUT:     %rewrite.loc7_50.1 = requirement_rewrite %rewrite.elem0.loc7_44.1, %ptr.loc7_53 [concrete]
// CHECK:STDOUT:     %rewrite.payload.loc7_44.2: <rewrite_target_payload> = rewrite_target_payload constants.%.Self, @Ptr [symbolic_self = constants.%rewrite.payload.952]
// CHECK:STDOUT:     %rewrite.elem0.loc7_44.2: type = rewrite_target %rewrite.payload.loc7_44.2, element0 [symbolic_self = constants.%rewrite.elem0.4d6]
// CHECK:STDOUT:     %rewrite.loc7_50.2 = requirement_rewrite %rewrite.elem0.loc7_44.2, %ptr.loc7_53 [concrete]
// CHECK:STDOUT:     %.loc7_38: type = where_expr [symbolic = %Ptr_where.type (constants.%Ptr_where.type.4b42b8.1)] {
// CHECK:STDOUT:       %base_facet_type = requirement_base_facet_type %Ptr.ref [concrete]
// CHECK:STDOUT:       %rewrite.loc7_50.2 = requirement_rewrite %rewrite.elem0.loc7_44.2, %ptr.loc7_53 [concrete]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %.loc7_23.1: type = splice_block %.loc7_23.2 [concrete = type] {
// CHECK:STDOUT:       %.Self.frozen.loc7_21: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.e58]
// CHECK:STDOUT:       %.loc7_23.2: type = type_literal type [concrete = type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %U.loc7_21.1: type = symbolic_binding U, 0 [symbolic = %U.loc7_21.2 (constants.%U.67d)]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc7: <witness> = impl_self_witness @U.as.Ptr.impl.%U.ref.loc7_29, @Ptr [symbolic = @U.as.Ptr.impl.%.loc7_55 (constants.%.f8fe26.1)]
// CHECK:STDOUT:   %F.decl: %F.type = fn_decl @F [concrete = constants.%F] {
// CHECK:STDOUT:     %T.patt.loc9_7.1: %pattern_type.e48 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc9_7.2 (constants.%T.patt.a4c)]
// CHECK:STDOUT:     %t.patt.loc9_20.1: @F.%pattern_type.loc9_20 (%pattern_type.51d) = ref_binding_pattern t [symbolic = %t.patt.loc9_20.2 (constants.%t.patt)]
// CHECK:STDOUT:     %t.param_patt.loc9_15.1: @F.%pattern_type.loc9_20 (%pattern_type.51d) = var_param_pattern %t.patt.loc9_20.1 [symbolic = %t.param_patt.loc9_15.2 (constants.%t.param_patt)]
// CHECK:STDOUT:     %return.param_patt.loc9_29.1: @F.%pattern_type.loc9_29 (%pattern_type.4f4) = out_param_pattern [symbolic = %return.param_patt.loc9_29.2 (constants.%return.param_patt.27f)]
// CHECK:STDOUT:     %return.patt.loc9_25.1: @F.%pattern_type.loc9_29 (%pattern_type.4f4) = return_slot_pattern %return.param_patt.loc9_29.1, %impl.elem0.loc9 [symbolic = %return.patt.loc9_25.2 (constants.%return.patt.d67)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %T.ref.loc9_28: type = name_ref T, %T.loc9_7.2 [symbolic = %T.loc9_7.1 (constants.%T.67d)]
// CHECK:STDOUT:     %Ptr.ref: type = name_ref Ptr, file.%Ptr.decl [concrete = constants.%Ptr.type]
// CHECK:STDOUT:     %Type.ref: %Ptr.assoc_type = name_ref Type, @Type.%assoc0 [concrete = constants.%assoc0.b1a]
// CHECK:STDOUT:     %Ptr.facet.loc9_29.2: %Ptr.type = facet_value %T.ref.loc9_28, (constants.%Ptr.impl_witness.3b0c17.2) [symbolic = %Ptr.facet.loc9_29.1 (constants.%Ptr.facet.69f99f.2)]
// CHECK:STDOUT:     %.loc9_29.2: %Ptr.type = converted %T.ref.loc9_28, %Ptr.facet.loc9_29.2 [symbolic = %Ptr.facet.loc9_29.1 (constants.%Ptr.facet.69f99f.2)]
// CHECK:STDOUT:     %impl.elem0.loc9: type = impl_witness_access constants.%Ptr.impl_witness.3b0c17.2, element0 [symbolic = %ptr (constants.%ptr.e8f8f9.2)]
// CHECK:STDOUT:     %.loc9_29.3: Core.Form = init_form %impl.elem0.loc9 [symbolic = %.loc9_29.1 (constants.%.cb6)]
// CHECK:STDOUT:     %.loc9_9.1: type = splice_block %.loc9_9.2 [concrete = type] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.e58]
// CHECK:STDOUT:       %.loc9_9.2: type = type_literal type [concrete = type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc9_7.2: type = symbolic_binding T, 0 [symbolic = %T.loc9_7.1 (constants.%T.67d)]
// CHECK:STDOUT:     %t.param: ref @F.%T.loc9_7.1 (%T.67d) = ref_param call_param0
// CHECK:STDOUT:     %T.ref.loc9_22: type = name_ref T, %T.loc9_7.2 [symbolic = %T.loc9_7.1 (constants.%T.67d)]
// CHECK:STDOUT:     %t: ref @F.%T.loc9_7.1 (%T.67d) = wrapper_binding t, %t.param
// CHECK:STDOUT:     %return.param: ref @F.%ptr (%ptr.e8f8f9.2) = out_param call_param1
// CHECK:STDOUT:     %return: ref @F.%ptr (%ptr.e8f8f9.2) = return_slot %return.param
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: interface @Ptr {
// CHECK:STDOUT:   %Self: %Ptr.type = symbolic_binding Self, 0 [symbolic = constants.%Self.fde]
// CHECK:STDOUT:   %Ptr.WithSelf.decl = interface_with_self_decl @Ptr [concrete]
// CHECK:STDOUT:
// CHECK:STDOUT: !with Self:
// CHECK:STDOUT:   %Type: type = assoc_const_decl @Type [concrete] {
// CHECK:STDOUT:     %assoc0: %Ptr.assoc_type = assoc_entity element0, @Ptr.WithSelf.%Type [concrete = constants.%assoc0.b1a]
// CHECK:STDOUT:   }
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   .Self = %Self
// CHECK:STDOUT:   .Type = @Type.%assoc0
// CHECK:STDOUT:   witness = (@Ptr.WithSelf.%Type)
// CHECK:STDOUT:
// CHECK:STDOUT: !requires:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic final impl @U.as.Ptr.impl(%U.loc7_21.1: type) {
// CHECK:STDOUT:   %U.patt.loc7_21.2: %pattern_type.e48 = symbolic_binding_pattern U, 0 [symbolic = %U.patt.loc7_21.2 (constants.%U.patt.a4c)]
// CHECK:STDOUT:   %U.loc7_21.2: type = symbolic_binding U, 0 [symbolic = %U.loc7_21.2 (constants.%U.67d)]
// CHECK:STDOUT:   %ptr.loc7_38: type = ptr_type %U.loc7_21.2 [symbolic = %ptr.loc7_38 (constants.%ptr.e8f8f9.1)]
// CHECK:STDOUT:   %Ptr_where.type: type = facet_type <@Ptr where constants.%rewrite.elem0.4d6 = %ptr.loc7_38> [symbolic = %Ptr_where.type (constants.%Ptr_where.type.4b42b8.1)]
// CHECK:STDOUT:   %.loc7_55: <witness> = impl_self_witness %U.loc7_21.2, @Ptr [symbolic = %.loc7_55 (constants.%.f8fe26.1)]
// CHECK:STDOUT:   %Ptr.impl_witness.loc7_55.2: <witness> = impl_witness %Ptr.impl_witness_table, @U.as.Ptr.impl(%U.loc7_21.2) [symbolic = %Ptr.impl_witness.loc7_55.2 (constants.%Ptr.impl_witness.3b0c17.1)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:
// CHECK:STDOUT:   final impl: %U.ref.loc7_29 as %Ptr.ref {
// CHECK:STDOUT:     %Ptr.impl_witness_table = impl_witness_table (%impl_witness_assoc_constant), @U.as.Ptr.impl [concrete]
// CHECK:STDOUT:     %Ptr.impl_witness.loc7_55.1: <witness> = impl_witness %Ptr.impl_witness_table, @U.as.Ptr.impl(constants.%U.67d) [symbolic = %Ptr.impl_witness.loc7_55.2 (constants.%Ptr.impl_witness.3b0c17.1)]
// CHECK:STDOUT:     %impl_witness_assoc_constant: type = impl_witness_assoc_constant constants.%ptr.e8f8f9.1 [symbolic = %ptr.loc7_38 (constants.%ptr.e8f8f9.1)]
// CHECK:STDOUT:
// CHECK:STDOUT:   !members:
// CHECK:STDOUT:     extend %Ptr.ref
// CHECK:STDOUT:     witness = %Ptr.impl_witness.loc7_55.1
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @F(%T.loc9_7.2: type) {
// CHECK:STDOUT:   %T.patt.loc9_7.2: %pattern_type.e48 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc9_7.2 (constants.%T.patt.a4c)]
// CHECK:STDOUT:   %T.loc9_7.1: type = symbolic_binding T, 0 [symbolic = %T.loc9_7.1 (constants.%T.67d)]
// CHECK:STDOUT:   %pattern_type.loc9_20: type = pattern_type %T.loc9_7.1 [symbolic = %pattern_type.loc9_20 (constants.%pattern_type.51d)]
// CHECK:STDOUT:   %t.patt.loc9_20.2: @F.%pattern_type.loc9_20 (%pattern_type.51d) = ref_binding_pattern t [symbolic = %t.patt.loc9_20.2 (constants.%t.patt)]
// CHECK:STDOUT:   %t.param_patt.loc9_15.2: @F.%pattern_type.loc9_20 (%pattern_type.51d) = var_param_pattern %t.patt.loc9_20.2 [symbolic = %t.param_patt.loc9_15.2 (constants.%t.param_patt)]
// CHECK:STDOUT:   %Ptr.impl_witness: <witness> = impl_witness @U.as.Ptr.impl.%Ptr.impl_witness_table, @U.as.Ptr.impl(%T.loc9_7.1) [symbolic = %Ptr.impl_witness (constants.%Ptr.impl_witness.3b0c17.2)]
// CHECK:STDOUT:   %Ptr.facet.loc9_29.1: %Ptr.type = facet_value %T.loc9_7.1, (%Ptr.impl_witness) [symbolic = %Ptr.facet.loc9_29.1 (constants.%Ptr.facet.69f99f.2)]
// CHECK:STDOUT:   %ptr: type = ptr_type %T.loc9_7.1 [symbolic = %ptr (constants.%ptr.e8f8f9.2)]
// CHECK:STDOUT:   %.loc9_29.1: Core.Form = init_form %ptr [symbolic = %.loc9_29.1 (constants.%.cb6)]
// CHECK:STDOUT:   %pattern_type.loc9_29: type = pattern_type %ptr [symbolic = %pattern_type.loc9_29 (constants.%pattern_type.4f4)]
// CHECK:STDOUT:   %return.param_patt.loc9_29.2: @F.%pattern_type.loc9_29 (%pattern_type.4f4) = out_param_pattern [symbolic = %return.param_patt.loc9_29.2 (constants.%return.param_patt.27f)]
// CHECK:STDOUT:   %return.patt.loc9_25.2: @F.%pattern_type.loc9_29 (%pattern_type.4f4) = return_slot_pattern %return.param_patt.loc9_29.2, %ptr [symbolic = %return.patt.loc9_25.2 (constants.%return.patt.d67)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc9_15: <witness> = require_complete_type %T.loc9_7.1 [symbolic = %require_complete.loc9_15 (constants.%require_complete.944)]
// CHECK:STDOUT:   %require_complete.loc9_25: <witness> = require_complete_type %ptr [symbolic = %require_complete.loc9_25 (constants.%require_complete.ef1)]
// CHECK:STDOUT:   %Copy.lookup_impl_witness: <witness> = lookup_impl_witness %ptr, @Copy [symbolic = %Copy.lookup_impl_witness (constants.%Copy.lookup_impl_witness.1da)]
// CHECK:STDOUT:   %Copy.facet.loc10_10.3: %Copy.type = facet_value %ptr, (%Copy.lookup_impl_witness) [symbolic = %Copy.facet.loc10_10.3 (constants.%Copy.facet)]
// CHECK:STDOUT:   %Copy.WithSelf.Op.type: type = fn_type @Copy.WithSelf.Op, @Copy.WithSelf(%Copy.facet.loc10_10.3) [symbolic = %Copy.WithSelf.Op.type (constants.%Copy.WithSelf.Op.type.eff)]
// CHECK:STDOUT:   %.loc10_10.3: type = fn_type_with_self_type %Copy.WithSelf.Op.type, %Copy.facet.loc10_10.3 [symbolic = %.loc10_10.3 (constants.%.2bf)]
// CHECK:STDOUT:   %impl.elem0.loc10_10.2: @F.%.loc10_10.3 (%.2bf) = impl_witness_access %Copy.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc10_10.2 (constants.%impl.elem0.9ff)]
// CHECK:STDOUT:   %specific_impl_fn.loc10_10.2: <specific function> = specific_impl_function %impl.elem0.loc10_10.2, @Copy.WithSelf.Op(%Copy.facet.loc10_10.3) [symbolic = %specific_impl_fn.loc10_10.2 (constants.%specific_impl_fn.dc8)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%t.param: ref @F.%T.loc9_7.1 (%T.67d)) -> out %return.param: @F.%ptr (%ptr.e8f8f9.2) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %t.ref: ref @F.%T.loc9_7.1 (%T.67d) = name_ref t, %t
// CHECK:STDOUT:     %addr: @F.%ptr (%ptr.e8f8f9.2) = addr_of %t.ref
// CHECK:STDOUT:     %impl.elem0.loc10_10.1: @F.%.loc10_10.3 (%.2bf) = impl_witness_access constants.%Copy.lookup_impl_witness.1da, element0 [symbolic = %impl.elem0.loc10_10.2 (constants.%impl.elem0.9ff)]
// CHECK:STDOUT:     %bound_method.loc10_10.1: <bound method> = bound_method %addr, %impl.elem0.loc10_10.1
// CHECK:STDOUT:     %Copy.facet.loc10_10.1: %Copy.type = facet_value constants.%ptr.e8f8f9.2, (constants.%Copy.lookup_impl_witness.1da) [symbolic = %Copy.facet.loc10_10.3 (constants.%Copy.facet)]
// CHECK:STDOUT:     %.loc10_10.1: %Copy.type = converted constants.%ptr.e8f8f9.2, %Copy.facet.loc10_10.1 [symbolic = %Copy.facet.loc10_10.3 (constants.%Copy.facet)]
// CHECK:STDOUT:     %Copy.facet.loc10_10.2: %Copy.type = facet_value constants.%ptr.e8f8f9.2, (constants.%Copy.lookup_impl_witness.1da) [symbolic = %Copy.facet.loc10_10.3 (constants.%Copy.facet)]
// CHECK:STDOUT:     %.loc10_10.2: %Copy.type = converted constants.%ptr.e8f8f9.2, %Copy.facet.loc10_10.2 [symbolic = %Copy.facet.loc10_10.3 (constants.%Copy.facet)]
// CHECK:STDOUT:     %specific_impl_fn.loc10_10.1: <specific function> = specific_impl_function %impl.elem0.loc10_10.1, @Copy.WithSelf.Op(constants.%Copy.facet) [symbolic = %specific_impl_fn.loc10_10.2 (constants.%specific_impl_fn.dc8)]
// CHECK:STDOUT:     %bound_method.loc10_10.2: <bound method> = bound_method %addr, %specific_impl_fn.loc10_10.1
// CHECK:STDOUT:     %Copy.WithSelf.Op.call: init @F.%ptr (%ptr.e8f8f9.2) = call %bound_method.loc10_10.2(%addr)
// CHECK:STDOUT:     return %Copy.WithSelf.Op.call
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Ptr.WithSelf(constants.%Self.fde) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Ptr.WithSelf(constants.%.Self.frozen.a7f) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @U.as.Ptr.impl(constants.%U.67d) {
// CHECK:STDOUT:   %U.patt.loc7_21.2 => constants.%U.patt.a4c
// CHECK:STDOUT:   %U.loc7_21.2 => constants.%U.67d
// CHECK:STDOUT:   %ptr.loc7_38 => constants.%ptr.e8f8f9.1
// CHECK:STDOUT:   %Ptr_where.type => constants.%Ptr_where.type.4b42b8.1
// CHECK:STDOUT:   %.loc7_55 => constants.%.f8fe26.1
// CHECK:STDOUT:   %Ptr.impl_witness.loc7_55.2 => constants.%Ptr.impl_witness.3b0c17.1
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Ptr.WithSelf(constants.%Ptr.facet.69f99f.1) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @U.as.Ptr.impl(constants.%T.67d) {
// CHECK:STDOUT:   %U.patt.loc7_21.2 => constants.%U.patt.a4c
// CHECK:STDOUT:   %U.loc7_21.2 => constants.%T.67d
// CHECK:STDOUT:   %ptr.loc7_38 => constants.%ptr.e8f8f9.2
// CHECK:STDOUT:   %Ptr_where.type => constants.%Ptr_where.type.4b42b8.2
// CHECK:STDOUT:   %.loc7_55 => constants.%.f8fe26.2
// CHECK:STDOUT:   %Ptr.impl_witness.loc7_55.2 => constants.%Ptr.impl_witness.3b0c17.2
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Ptr.WithSelf(constants.%Ptr.facet.69f99f.2) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @F(constants.%T.67d) {
// CHECK:STDOUT:   %T.patt.loc9_7.2 => constants.%T.patt.a4c
// CHECK:STDOUT:   %T.loc9_7.1 => constants.%T.67d
// CHECK:STDOUT:   %pattern_type.loc9_20 => constants.%pattern_type.51d
// CHECK:STDOUT:   %t.patt.loc9_20.2 => constants.%t.patt
// CHECK:STDOUT:   %t.param_patt.loc9_15.2 => constants.%t.param_patt
// CHECK:STDOUT:   %Ptr.impl_witness => constants.%Ptr.impl_witness.3b0c17.2
// CHECK:STDOUT:   %Ptr.facet.loc9_29.1 => constants.%Ptr.facet.69f99f.2
// CHECK:STDOUT:   %ptr => constants.%ptr.e8f8f9.2
// CHECK:STDOUT:   %.loc9_29.1 => constants.%.cb6
// CHECK:STDOUT:   %pattern_type.loc9_29 => constants.%pattern_type.4f4
// CHECK:STDOUT:   %return.param_patt.loc9_29.2 => constants.%return.param_patt.27f
// CHECK:STDOUT:   %return.patt.loc9_25.2 => constants.%return.patt.d67
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- final_impl_rewrite_of_symbolic_through_facet_access_type.carbon = $final_impl_rewrite_of_symbolic_through_facet_access_type
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %Ptr.type: type = facet_type <@Ptr> [concrete]
// CHECK:STDOUT:   %Self.fde: %Ptr.type = symbolic_binding Self, 0 [symbolic]
// CHECK:STDOUT:   %Ptr.assoc_type: type = assoc_entity_type @Ptr [concrete]
// CHECK:STDOUT:   %assoc0.b1a: %Ptr.assoc_type = assoc_entity element0, @Ptr.WithSelf.%Type [concrete]
// CHECK:STDOUT:   %.Self.frozen.e58: type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.e48: type = pattern_type type [concrete]
// CHECK:STDOUT:   %U.patt.a4c: %pattern_type.e48 = symbolic_binding_pattern U, 0 [symbolic]
// CHECK:STDOUT:   %U.67d: type = symbolic_binding U, 0 [symbolic]
// CHECK:STDOUT:   %.Self.frozen.a7f: %Ptr.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %.Self.frozen.as_type: type = facet_access_type %.Self.frozen.a7f [symbolic_self]
// CHECK:STDOUT:   %rewrite.payload.863: <rewrite_target_payload> = rewrite_target_payload %.Self.frozen.a7f, @Ptr [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.534: type = rewrite_target %rewrite.payload.863, element0 [symbolic_self]
// CHECK:STDOUT:   %ptr.e8f8f9.1: type = ptr_type %U.67d [symbolic]
// CHECK:STDOUT:   %.Self: %Ptr.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.payload.952: <rewrite_target_payload> = rewrite_target_payload %.Self, @Ptr [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.4d6: type = rewrite_target %rewrite.payload.952, element0 [symbolic_self]
// CHECK:STDOUT:   %Ptr_where.type.4b4: type = facet_type <@Ptr where %rewrite.elem0.4d6 = %ptr.e8f8f9.1> [symbolic]
// CHECK:STDOUT:   %.f8f: <witness> = impl_self_witness %U.67d, @Ptr [symbolic]
// CHECK:STDOUT:   %Ptr.impl_witness.3b0: <witness> = impl_witness @U.as.Ptr.impl.%Ptr.impl_witness_table, @U.as.Ptr.impl(%U.67d) [symbolic]
// CHECK:STDOUT:   %Ptr.facet.69f: %Ptr.type = facet_value %U.67d, (%Ptr.impl_witness.3b0) [symbolic]
// CHECK:STDOUT:   %pattern_type.156: type = pattern_type %Ptr.type [concrete]
// CHECK:STDOUT:   %T.patt.5fe: %pattern_type.156 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.37d: %Ptr.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.8a4: type = facet_access_type %T.37d [symbolic]
// CHECK:STDOUT:   %pattern_type.e0f: type = pattern_type %T.as_type.8a4 [symbolic]
// CHECK:STDOUT:   %t.patt: %pattern_type.e0f = ref_binding_pattern t [symbolic]
// CHECK:STDOUT:   %t.param_patt: %pattern_type.e0f = var_param_pattern %t.patt [symbolic]
// CHECK:STDOUT:   %ptr.ded: type = ptr_type %T.as_type.8a4 [symbolic]
// CHECK:STDOUT:   %Ptr_where.type.d32: type = facet_type <@Ptr where %rewrite.elem0.4d6 = %ptr.ded> [symbolic]
// CHECK:STDOUT:   %.970: <witness> = impl_self_witness %T.37d, @Ptr [symbolic]
// CHECK:STDOUT:   %Ptr.impl_witness.de7: <witness> = impl_witness @U.as.Ptr.impl.%Ptr.impl_witness_table, @U.as.Ptr.impl(%T.as_type.8a4) [symbolic]
// CHECK:STDOUT:   %.5db: Core.Form = init_form %ptr.ded [symbolic]
// CHECK:STDOUT:   %pattern_type.f8e: type = pattern_type %ptr.ded [symbolic]
// CHECK:STDOUT:   %return.param_patt.944: %pattern_type.f8e = out_param_pattern [symbolic]
// CHECK:STDOUT:   %return.patt.654: %pattern_type.f8e = return_slot_pattern %return.param_patt.944, %ptr.ded [symbolic]
// CHECK:STDOUT:   %F.type: type = fn_type @F [concrete]
// CHECK:STDOUT:   %F: %F.type = struct_value () [concrete]
// CHECK:STDOUT:   %require_complete.4fc: <witness> = require_complete_type %T.as_type.8a4 [symbolic]
// CHECK:STDOUT:   %require_complete.e71: <witness> = require_complete_type %ptr.ded [symbolic]
// CHECK:STDOUT:   %Copy.type: type = facet_type <@Copy> [concrete]
// CHECK:STDOUT:   %Copy.lookup_impl_witness.d40: <witness> = lookup_impl_witness %ptr.ded, @Copy [symbolic]
// CHECK:STDOUT:   %Copy.facet: %Copy.type = facet_value %ptr.ded, (%Copy.lookup_impl_witness.d40) [symbolic]
// CHECK:STDOUT:   %Copy.WithSelf.Op.type.b6d: type = fn_type @Copy.WithSelf.Op, @Copy.WithSelf(%Copy.facet) [symbolic]
// CHECK:STDOUT:   %.e0c: type = fn_type_with_self_type %Copy.WithSelf.Op.type.b6d, %Copy.facet [symbolic]
// CHECK:STDOUT:   %impl.elem0.9e1: %.e0c = impl_witness_access %Copy.lookup_impl_witness.d40, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.98e: <specific function> = specific_impl_function %impl.elem0.9e1, @Copy.WithSelf.Op(%Copy.facet) [symbolic]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .Copy = %Core.Copy
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.Copy: type = import_ref Core//prelude/parts/copy, Copy, loaded [concrete = constants.%Copy.type]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   package: <namespace> = namespace [concrete] {
// CHECK:STDOUT:     .Core = imports.%Core
// CHECK:STDOUT:     .Ptr = %Ptr.decl
// CHECK:STDOUT:     .F = %F.decl
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.import = import Core
// CHECK:STDOUT:   %Ptr.decl: type = interface_decl @Ptr [concrete = constants.%Ptr.type] {} {}
// CHECK:STDOUT:   impl_decl @U.as.Ptr.impl [concrete] {
// CHECK:STDOUT:     %U.patt.loc7_21.1: %pattern_type.e48 = symbolic_binding_pattern U, 0 [symbolic = %U.patt.loc7_21.2 (constants.%U.patt.a4c)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %U.ref.loc7_29: type = name_ref U, %U.loc7_21.1 [symbolic = %U.loc7_21.2 (constants.%U.67d)]
// CHECK:STDOUT:     %Ptr.ref: type = name_ref Ptr, file.%Ptr.decl [concrete = constants.%Ptr.type]
// CHECK:STDOUT:     %.Self.frozen.loc7_38: %Ptr.type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.a7f]
// CHECK:STDOUT:     %base_facet_type = requirement_base_facet_type %Ptr.ref [concrete]
// CHECK:STDOUT:     %.Self.ref: %Ptr.type = name_ref .Self, %.Self.frozen.loc7_38 [symbolic_self = constants.%.Self.frozen.a7f]
// CHECK:STDOUT:     %.Self.as_type: type = facet_access_type %.Self.ref [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:     %.loc7_44: type = converted %.Self.ref, %.Self.as_type [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:     %Type.ref: %Ptr.assoc_type = name_ref Type, @Type.%assoc0 [concrete = constants.%assoc0.b1a]
// CHECK:STDOUT:     %rewrite.payload.loc7_44.1: <rewrite_target_payload> = rewrite_target_payload constants.%.Self.frozen.a7f, @Ptr [symbolic_self = constants.%rewrite.payload.863]
// CHECK:STDOUT:     %rewrite.elem0.loc7_44.1: type = rewrite_target %rewrite.payload.loc7_44.1, element0 [symbolic_self = constants.%rewrite.elem0.534]
// CHECK:STDOUT:     %U.ref.loc7_52: type = name_ref U, %U.loc7_21.1 [symbolic = constants.%U.67d]
// CHECK:STDOUT:     %ptr.loc7_53: type = ptr_type %U.ref.loc7_52 [symbolic = constants.%ptr.e8f8f9.1]
// CHECK:STDOUT:     %rewrite.loc7_50.1 = requirement_rewrite %rewrite.elem0.loc7_44.1, %ptr.loc7_53 [concrete]
// CHECK:STDOUT:     %rewrite.payload.loc7_44.2: <rewrite_target_payload> = rewrite_target_payload constants.%.Self, @Ptr [symbolic_self = constants.%rewrite.payload.952]
// CHECK:STDOUT:     %rewrite.elem0.loc7_44.2: type = rewrite_target %rewrite.payload.loc7_44.2, element0 [symbolic_self = constants.%rewrite.elem0.4d6]
// CHECK:STDOUT:     %rewrite.loc7_50.2 = requirement_rewrite %rewrite.elem0.loc7_44.2, %ptr.loc7_53 [concrete]
// CHECK:STDOUT:     %.loc7_38: type = where_expr [symbolic = %Ptr_where.type (constants.%Ptr_where.type.4b4)] {
// CHECK:STDOUT:       %base_facet_type = requirement_base_facet_type %Ptr.ref [concrete]
// CHECK:STDOUT:       %rewrite.loc7_50.2 = requirement_rewrite %rewrite.elem0.loc7_44.2, %ptr.loc7_53 [concrete]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %.loc7_23.1: type = splice_block %.loc7_23.2 [concrete = type] {
// CHECK:STDOUT:       %.Self.frozen.loc7_21: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.e58]
// CHECK:STDOUT:       %.loc7_23.2: type = type_literal type [concrete = type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %U.loc7_21.1: type = symbolic_binding U, 0 [symbolic = %U.loc7_21.2 (constants.%U.67d)]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc7: <witness> = impl_self_witness @U.as.Ptr.impl.%U.ref.loc7_29, @Ptr [symbolic = @U.as.Ptr.impl.%.loc7_55 (constants.%.f8f)]
// CHECK:STDOUT:   %F.decl: %F.type = fn_decl @F [concrete = constants.%F] {
// CHECK:STDOUT:     %T.patt.loc9_7.1: %pattern_type.156 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc9_7.2 (constants.%T.patt.5fe)]
// CHECK:STDOUT:     %t.patt.loc9_19.1: @F.%pattern_type.loc9_19 (%pattern_type.e0f) = ref_binding_pattern t [symbolic = %t.patt.loc9_19.2 (constants.%t.patt)]
// CHECK:STDOUT:     %t.param_patt.loc9_14.1: @F.%pattern_type.loc9_19 (%pattern_type.e0f) = var_param_pattern %t.patt.loc9_19.1 [symbolic = %t.param_patt.loc9_14.2 (constants.%t.param_patt)]
// CHECK:STDOUT:     %return.param_patt.loc9_28.1: @F.%pattern_type.loc9_28 (%pattern_type.f8e) = out_param_pattern [symbolic = %return.param_patt.loc9_28.2 (constants.%return.param_patt.944)]
// CHECK:STDOUT:     %return.patt.loc9_24.1: @F.%pattern_type.loc9_28 (%pattern_type.f8e) = return_slot_pattern %return.param_patt.loc9_28.1, %impl.elem0.loc9 [symbolic = %return.patt.loc9_24.2 (constants.%return.patt.654)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %T.ref.loc9_27: %Ptr.type = name_ref T, %T.loc9_7.2 [symbolic = %T.loc9_7.1 (constants.%T.37d)]
// CHECK:STDOUT:     %T.as_type.loc9_28: type = facet_access_type %T.ref.loc9_27 [symbolic = %T.as_type.loc9_21.1 (constants.%T.as_type.8a4)]
// CHECK:STDOUT:     %.loc9_28.2: type = converted %T.ref.loc9_27, %T.as_type.loc9_28 [symbolic = %T.as_type.loc9_21.1 (constants.%T.as_type.8a4)]
// CHECK:STDOUT:     %Type.ref: %Ptr.assoc_type = name_ref Type, @Type.%assoc0 [concrete = constants.%assoc0.b1a]
// CHECK:STDOUT:     %impl.elem0.loc9: type = impl_witness_access constants.%Ptr.impl_witness.de7, element0 [symbolic = %ptr (constants.%ptr.ded)]
// CHECK:STDOUT:     %.loc9_28.3: Core.Form = init_form %impl.elem0.loc9 [symbolic = %.loc9_28.1 (constants.%.5db)]
// CHECK:STDOUT:     %.loc9_9: type = splice_block %Ptr.ref [concrete = constants.%Ptr.type] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.e58]
// CHECK:STDOUT:       %Ptr.ref: type = name_ref Ptr, file.%Ptr.decl [concrete = constants.%Ptr.type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc9_7.2: %Ptr.type = symbolic_binding T, 0 [symbolic = %T.loc9_7.1 (constants.%T.37d)]
// CHECK:STDOUT:     %t.param: ref @F.%T.as_type.loc9_21.1 (%T.as_type.8a4) = ref_param call_param0
// CHECK:STDOUT:     %.loc9_21.1: type = splice_block %.loc9_21.2 [symbolic = %T.as_type.loc9_21.1 (constants.%T.as_type.8a4)] {
// CHECK:STDOUT:       %T.ref.loc9_21: %Ptr.type = name_ref T, %T.loc9_7.2 [symbolic = %T.loc9_7.1 (constants.%T.37d)]
// CHECK:STDOUT:       %T.as_type.loc9_21.2: type = facet_access_type %T.ref.loc9_21 [symbolic = %T.as_type.loc9_21.1 (constants.%T.as_type.8a4)]
// CHECK:STDOUT:       %.loc9_21.2: type = converted %T.ref.loc9_21, %T.as_type.loc9_21.2 [symbolic = %T.as_type.loc9_21.1 (constants.%T.as_type.8a4)]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %t: ref @F.%T.as_type.loc9_21.1 (%T.as_type.8a4) = wrapper_binding t, %t.param
// CHECK:STDOUT:     %return.param: ref @F.%ptr (%ptr.ded) = out_param call_param1
// CHECK:STDOUT:     %return: ref @F.%ptr (%ptr.ded) = return_slot %return.param
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: interface @Ptr {
// CHECK:STDOUT:   %Self: %Ptr.type = symbolic_binding Self, 0 [symbolic = constants.%Self.fde]
// CHECK:STDOUT:   %Ptr.WithSelf.decl = interface_with_self_decl @Ptr [concrete]
// CHECK:STDOUT:
// CHECK:STDOUT: !with Self:
// CHECK:STDOUT:   %Type: type = assoc_const_decl @Type [concrete] {
// CHECK:STDOUT:     %assoc0: %Ptr.assoc_type = assoc_entity element0, @Ptr.WithSelf.%Type [concrete = constants.%assoc0.b1a]
// CHECK:STDOUT:   }
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   .Self = %Self
// CHECK:STDOUT:   .Type = @Type.%assoc0
// CHECK:STDOUT:   witness = (@Ptr.WithSelf.%Type)
// CHECK:STDOUT:
// CHECK:STDOUT: !requires:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic final impl @U.as.Ptr.impl(%U.loc7_21.1: type) {
// CHECK:STDOUT:   %U.patt.loc7_21.2: %pattern_type.e48 = symbolic_binding_pattern U, 0 [symbolic = %U.patt.loc7_21.2 (constants.%U.patt.a4c)]
// CHECK:STDOUT:   %U.loc7_21.2: type = symbolic_binding U, 0 [symbolic = %U.loc7_21.2 (constants.%U.67d)]
// CHECK:STDOUT:   %ptr.loc7_38: type = ptr_type %U.loc7_21.2 [symbolic = %ptr.loc7_38 (constants.%ptr.e8f8f9.1)]
// CHECK:STDOUT:   %Ptr_where.type: type = facet_type <@Ptr where constants.%rewrite.elem0.4d6 = %ptr.loc7_38> [symbolic = %Ptr_where.type (constants.%Ptr_where.type.4b4)]
// CHECK:STDOUT:   %.loc7_55: <witness> = impl_self_witness %U.loc7_21.2, @Ptr [symbolic = %.loc7_55 (constants.%.f8f)]
// CHECK:STDOUT:   %Ptr.impl_witness.loc7_55.2: <witness> = impl_witness %Ptr.impl_witness_table, @U.as.Ptr.impl(%U.loc7_21.2) [symbolic = %Ptr.impl_witness.loc7_55.2 (constants.%Ptr.impl_witness.3b0)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:
// CHECK:STDOUT:   final impl: %U.ref.loc7_29 as %Ptr.ref {
// CHECK:STDOUT:     %Ptr.impl_witness_table = impl_witness_table (%impl_witness_assoc_constant), @U.as.Ptr.impl [concrete]
// CHECK:STDOUT:     %Ptr.impl_witness.loc7_55.1: <witness> = impl_witness %Ptr.impl_witness_table, @U.as.Ptr.impl(constants.%U.67d) [symbolic = %Ptr.impl_witness.loc7_55.2 (constants.%Ptr.impl_witness.3b0)]
// CHECK:STDOUT:     %impl_witness_assoc_constant: type = impl_witness_assoc_constant constants.%ptr.e8f8f9.1 [symbolic = %ptr.loc7_38 (constants.%ptr.e8f8f9.1)]
// CHECK:STDOUT:
// CHECK:STDOUT:   !members:
// CHECK:STDOUT:     extend %Ptr.ref
// CHECK:STDOUT:     witness = %Ptr.impl_witness.loc7_55.1
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @F(%T.loc9_7.2: %Ptr.type) {
// CHECK:STDOUT:   %T.patt.loc9_7.2: %pattern_type.156 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc9_7.2 (constants.%T.patt.5fe)]
// CHECK:STDOUT:   %T.loc9_7.1: %Ptr.type = symbolic_binding T, 0 [symbolic = %T.loc9_7.1 (constants.%T.37d)]
// CHECK:STDOUT:   %T.as_type.loc9_21.1: type = facet_access_type %T.loc9_7.1 [symbolic = %T.as_type.loc9_21.1 (constants.%T.as_type.8a4)]
// CHECK:STDOUT:   %pattern_type.loc9_19: type = pattern_type %T.as_type.loc9_21.1 [symbolic = %pattern_type.loc9_19 (constants.%pattern_type.e0f)]
// CHECK:STDOUT:   %t.patt.loc9_19.2: @F.%pattern_type.loc9_19 (%pattern_type.e0f) = ref_binding_pattern t [symbolic = %t.patt.loc9_19.2 (constants.%t.patt)]
// CHECK:STDOUT:   %t.param_patt.loc9_14.2: @F.%pattern_type.loc9_19 (%pattern_type.e0f) = var_param_pattern %t.patt.loc9_19.2 [symbolic = %t.param_patt.loc9_14.2 (constants.%t.param_patt)]
// CHECK:STDOUT:   %ptr: type = ptr_type %T.as_type.loc9_21.1 [symbolic = %ptr (constants.%ptr.ded)]
// CHECK:STDOUT:   %.loc9_28.1: Core.Form = init_form %ptr [symbolic = %.loc9_28.1 (constants.%.5db)]
// CHECK:STDOUT:   %pattern_type.loc9_28: type = pattern_type %ptr [symbolic = %pattern_type.loc9_28 (constants.%pattern_type.f8e)]
// CHECK:STDOUT:   %return.param_patt.loc9_28.2: @F.%pattern_type.loc9_28 (%pattern_type.f8e) = out_param_pattern [symbolic = %return.param_patt.loc9_28.2 (constants.%return.param_patt.944)]
// CHECK:STDOUT:   %return.patt.loc9_24.2: @F.%pattern_type.loc9_28 (%pattern_type.f8e) = return_slot_pattern %return.param_patt.loc9_28.2, %ptr [symbolic = %return.patt.loc9_24.2 (constants.%return.patt.654)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc9_14: <witness> = require_complete_type %T.as_type.loc9_21.1 [symbolic = %require_complete.loc9_14 (constants.%require_complete.4fc)]
// CHECK:STDOUT:   %require_complete.loc9_24: <witness> = require_complete_type %ptr [symbolic = %require_complete.loc9_24 (constants.%require_complete.e71)]
// CHECK:STDOUT:   %Copy.lookup_impl_witness: <witness> = lookup_impl_witness %ptr, @Copy [symbolic = %Copy.lookup_impl_witness (constants.%Copy.lookup_impl_witness.d40)]
// CHECK:STDOUT:   %Copy.facet.loc10_10.3: %Copy.type = facet_value %ptr, (%Copy.lookup_impl_witness) [symbolic = %Copy.facet.loc10_10.3 (constants.%Copy.facet)]
// CHECK:STDOUT:   %Copy.WithSelf.Op.type: type = fn_type @Copy.WithSelf.Op, @Copy.WithSelf(%Copy.facet.loc10_10.3) [symbolic = %Copy.WithSelf.Op.type (constants.%Copy.WithSelf.Op.type.b6d)]
// CHECK:STDOUT:   %.loc10_10.3: type = fn_type_with_self_type %Copy.WithSelf.Op.type, %Copy.facet.loc10_10.3 [symbolic = %.loc10_10.3 (constants.%.e0c)]
// CHECK:STDOUT:   %impl.elem0.loc10_10.2: @F.%.loc10_10.3 (%.e0c) = impl_witness_access %Copy.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc10_10.2 (constants.%impl.elem0.9e1)]
// CHECK:STDOUT:   %specific_impl_fn.loc10_10.2: <specific function> = specific_impl_function %impl.elem0.loc10_10.2, @Copy.WithSelf.Op(%Copy.facet.loc10_10.3) [symbolic = %specific_impl_fn.loc10_10.2 (constants.%specific_impl_fn.98e)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%t.param: ref @F.%T.as_type.loc9_21.1 (%T.as_type.8a4)) -> out %return.param: @F.%ptr (%ptr.ded) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %t.ref: ref @F.%T.as_type.loc9_21.1 (%T.as_type.8a4) = name_ref t, %t
// CHECK:STDOUT:     %addr: @F.%ptr (%ptr.ded) = addr_of %t.ref
// CHECK:STDOUT:     %impl.elem0.loc10_10.1: @F.%.loc10_10.3 (%.e0c) = impl_witness_access constants.%Copy.lookup_impl_witness.d40, element0 [symbolic = %impl.elem0.loc10_10.2 (constants.%impl.elem0.9e1)]
// CHECK:STDOUT:     %bound_method.loc10_10.1: <bound method> = bound_method %addr, %impl.elem0.loc10_10.1
// CHECK:STDOUT:     %Copy.facet.loc10_10.1: %Copy.type = facet_value constants.%ptr.ded, (constants.%Copy.lookup_impl_witness.d40) [symbolic = %Copy.facet.loc10_10.3 (constants.%Copy.facet)]
// CHECK:STDOUT:     %.loc10_10.1: %Copy.type = converted constants.%ptr.ded, %Copy.facet.loc10_10.1 [symbolic = %Copy.facet.loc10_10.3 (constants.%Copy.facet)]
// CHECK:STDOUT:     %Copy.facet.loc10_10.2: %Copy.type = facet_value constants.%ptr.ded, (constants.%Copy.lookup_impl_witness.d40) [symbolic = %Copy.facet.loc10_10.3 (constants.%Copy.facet)]
// CHECK:STDOUT:     %.loc10_10.2: %Copy.type = converted constants.%ptr.ded, %Copy.facet.loc10_10.2 [symbolic = %Copy.facet.loc10_10.3 (constants.%Copy.facet)]
// CHECK:STDOUT:     %specific_impl_fn.loc10_10.1: <specific function> = specific_impl_function %impl.elem0.loc10_10.1, @Copy.WithSelf.Op(constants.%Copy.facet) [symbolic = %specific_impl_fn.loc10_10.2 (constants.%specific_impl_fn.98e)]
// CHECK:STDOUT:     %bound_method.loc10_10.2: <bound method> = bound_method %addr, %specific_impl_fn.loc10_10.1
// CHECK:STDOUT:     %Copy.WithSelf.Op.call: init @F.%ptr (%ptr.ded) = call %bound_method.loc10_10.2(%addr)
// CHECK:STDOUT:     return %Copy.WithSelf.Op.call
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Ptr.WithSelf(constants.%Self.fde) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Ptr.WithSelf(constants.%.Self.frozen.a7f) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @U.as.Ptr.impl(constants.%U.67d) {
// CHECK:STDOUT:   %U.patt.loc7_21.2 => constants.%U.patt.a4c
// CHECK:STDOUT:   %U.loc7_21.2 => constants.%U.67d
// CHECK:STDOUT:   %ptr.loc7_38 => constants.%ptr.e8f8f9.1
// CHECK:STDOUT:   %Ptr_where.type => constants.%Ptr_where.type.4b4
// CHECK:STDOUT:   %.loc7_55 => constants.%.f8f
// CHECK:STDOUT:   %Ptr.impl_witness.loc7_55.2 => constants.%Ptr.impl_witness.3b0
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Ptr.WithSelf(constants.%Ptr.facet.69f) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Ptr.WithSelf(constants.%T.37d) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @U.as.Ptr.impl(constants.%T.as_type.8a4) {
// CHECK:STDOUT:   %U.patt.loc7_21.2 => constants.%U.patt.a4c
// CHECK:STDOUT:   %U.loc7_21.2 => constants.%T.as_type.8a4
// CHECK:STDOUT:   %ptr.loc7_38 => constants.%ptr.ded
// CHECK:STDOUT:   %Ptr_where.type => constants.%Ptr_where.type.d32
// CHECK:STDOUT:   %.loc7_55 => constants.%.970
// CHECK:STDOUT:   %Ptr.impl_witness.loc7_55.2 => constants.%Ptr.impl_witness.de7
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @F(constants.%T.37d) {
// CHECK:STDOUT:   %T.patt.loc9_7.2 => constants.%T.patt.5fe
// CHECK:STDOUT:   %T.loc9_7.1 => constants.%T.37d
// CHECK:STDOUT:   %T.as_type.loc9_21.1 => constants.%T.as_type.8a4
// CHECK:STDOUT:   %pattern_type.loc9_19 => constants.%pattern_type.e0f
// CHECK:STDOUT:   %t.patt.loc9_19.2 => constants.%t.patt
// CHECK:STDOUT:   %t.param_patt.loc9_14.2 => constants.%t.param_patt
// CHECK:STDOUT:   %ptr => constants.%ptr.ded
// CHECK:STDOUT:   %.loc9_28.1 => constants.%.5db
// CHECK:STDOUT:   %pattern_type.loc9_28 => constants.%pattern_type.f8e
// CHECK:STDOUT:   %return.param_patt.loc9_28.2 => constants.%return.param_patt.944
// CHECK:STDOUT:   %return.patt.loc9_24.2 => constants.%return.patt.654
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- final_impl_rewrite_of_symbolic_through_facet_value.carbon = $final_impl_rewrite_of_symbolic_through_facet_value
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %Ptr.type: type = facet_type <@Ptr> [concrete]
// CHECK:STDOUT:   %Self.fde: %Ptr.type = symbolic_binding Self, 0 [symbolic]
// CHECK:STDOUT:   %Ptr.assoc_type: type = assoc_entity_type @Ptr [concrete]
// CHECK:STDOUT:   %assoc0.b1a: %Ptr.assoc_type = assoc_entity element0, @Ptr.WithSelf.%Type [concrete]
// CHECK:STDOUT:   %.Self.frozen.e58: type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.e48: type = pattern_type type [concrete]
// CHECK:STDOUT:   %U.patt.a4c: %pattern_type.e48 = symbolic_binding_pattern U, 0 [symbolic]
// CHECK:STDOUT:   %U.67d: type = symbolic_binding U, 0 [symbolic]
// CHECK:STDOUT:   %.Self.frozen.a7f: %Ptr.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %.Self.frozen.as_type: type = facet_access_type %.Self.frozen.a7f [symbolic_self]
// CHECK:STDOUT:   %rewrite.payload.863: <rewrite_target_payload> = rewrite_target_payload %.Self.frozen.a7f, @Ptr [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.534: type = rewrite_target %rewrite.payload.863, element0 [symbolic_self]
// CHECK:STDOUT:   %ptr.e8f8f9.1: type = ptr_type %U.67d [symbolic]
// CHECK:STDOUT:   %.Self: %Ptr.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.payload.952: <rewrite_target_payload> = rewrite_target_payload %.Self, @Ptr [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.4d6: type = rewrite_target %rewrite.payload.952, element0 [symbolic_self]
// CHECK:STDOUT:   %Ptr_where.type.4b4: type = facet_type <@Ptr where %rewrite.elem0.4d6 = %ptr.e8f8f9.1> [symbolic]
// CHECK:STDOUT:   %.f8f: <witness> = impl_self_witness %U.67d, @Ptr [symbolic]
// CHECK:STDOUT:   %Ptr.impl_witness.3b0: <witness> = impl_witness @U.as.Ptr.impl.%Ptr.impl_witness_table, @U.as.Ptr.impl(%U.67d) [symbolic]
// CHECK:STDOUT:   %Ptr.facet.69f: %Ptr.type = facet_value %U.67d, (%Ptr.impl_witness.3b0) [symbolic]
// CHECK:STDOUT:   %pattern_type.156: type = pattern_type %Ptr.type [concrete]
// CHECK:STDOUT:   %T.patt.5fe: %pattern_type.156 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.37d: %Ptr.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.8a4: type = facet_access_type %T.37d [symbolic]
// CHECK:STDOUT:   %pattern_type.e0f: type = pattern_type %T.as_type.8a4 [symbolic]
// CHECK:STDOUT:   %t.patt: %pattern_type.e0f = ref_binding_pattern t [symbolic]
// CHECK:STDOUT:   %t.param_patt: %pattern_type.e0f = var_param_pattern %t.patt [symbolic]
// CHECK:STDOUT:   %ptr.ded: type = ptr_type %T.as_type.8a4 [symbolic]
// CHECK:STDOUT:   %Ptr_where.type.d32: type = facet_type <@Ptr where %rewrite.elem0.4d6 = %ptr.ded> [symbolic]
// CHECK:STDOUT:   %.970: <witness> = impl_self_witness %T.37d, @Ptr [symbolic]
// CHECK:STDOUT:   %Ptr.impl_witness.de7: <witness> = impl_witness @U.as.Ptr.impl.%Ptr.impl_witness_table, @U.as.Ptr.impl(%T.as_type.8a4) [symbolic]
// CHECK:STDOUT:   %.5db: Core.Form = init_form %ptr.ded [symbolic]
// CHECK:STDOUT:   %pattern_type.f8e: type = pattern_type %ptr.ded [symbolic]
// CHECK:STDOUT:   %return.param_patt.944: %pattern_type.f8e = out_param_pattern [symbolic]
// CHECK:STDOUT:   %return.patt.654: %pattern_type.f8e = return_slot_pattern %return.param_patt.944, %ptr.ded [symbolic]
// CHECK:STDOUT:   %F.type: type = fn_type @F [concrete]
// CHECK:STDOUT:   %F: %F.type = struct_value () [concrete]
// CHECK:STDOUT:   %require_complete.4fc: <witness> = require_complete_type %T.as_type.8a4 [symbolic]
// CHECK:STDOUT:   %require_complete.e71: <witness> = require_complete_type %ptr.ded [symbolic]
// CHECK:STDOUT:   %Copy.type: type = facet_type <@Copy> [concrete]
// CHECK:STDOUT:   %Copy.lookup_impl_witness.d40: <witness> = lookup_impl_witness %ptr.ded, @Copy [symbolic]
// CHECK:STDOUT:   %Copy.facet: %Copy.type = facet_value %ptr.ded, (%Copy.lookup_impl_witness.d40) [symbolic]
// CHECK:STDOUT:   %Copy.WithSelf.Op.type.b6d: type = fn_type @Copy.WithSelf.Op, @Copy.WithSelf(%Copy.facet) [symbolic]
// CHECK:STDOUT:   %.e0c: type = fn_type_with_self_type %Copy.WithSelf.Op.type.b6d, %Copy.facet [symbolic]
// CHECK:STDOUT:   %impl.elem0.9e1: %.e0c = impl_witness_access %Copy.lookup_impl_witness.d40, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.98e: <specific function> = specific_impl_function %impl.elem0.9e1, @Copy.WithSelf.Op(%Copy.facet) [symbolic]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .Copy = %Core.Copy
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.Copy: type = import_ref Core//prelude/parts/copy, Copy, loaded [concrete = constants.%Copy.type]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   package: <namespace> = namespace [concrete] {
// CHECK:STDOUT:     .Core = imports.%Core
// CHECK:STDOUT:     .Ptr = %Ptr.decl
// CHECK:STDOUT:     .F = %F.decl
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.import = import Core
// CHECK:STDOUT:   %Ptr.decl: type = interface_decl @Ptr [concrete = constants.%Ptr.type] {} {}
// CHECK:STDOUT:   impl_decl @U.as.Ptr.impl [concrete] {
// CHECK:STDOUT:     %U.patt.loc7_21.1: %pattern_type.e48 = symbolic_binding_pattern U, 0 [symbolic = %U.patt.loc7_21.2 (constants.%U.patt.a4c)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %U.ref.loc7_29: type = name_ref U, %U.loc7_21.1 [symbolic = %U.loc7_21.2 (constants.%U.67d)]
// CHECK:STDOUT:     %Ptr.ref: type = name_ref Ptr, file.%Ptr.decl [concrete = constants.%Ptr.type]
// CHECK:STDOUT:     %.Self.frozen.loc7_38: %Ptr.type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.a7f]
// CHECK:STDOUT:     %base_facet_type = requirement_base_facet_type %Ptr.ref [concrete]
// CHECK:STDOUT:     %.Self.ref: %Ptr.type = name_ref .Self, %.Self.frozen.loc7_38 [symbolic_self = constants.%.Self.frozen.a7f]
// CHECK:STDOUT:     %.Self.as_type: type = facet_access_type %.Self.ref [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:     %.loc7_44: type = converted %.Self.ref, %.Self.as_type [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:     %Type.ref: %Ptr.assoc_type = name_ref Type, @Type.%assoc0 [concrete = constants.%assoc0.b1a]
// CHECK:STDOUT:     %rewrite.payload.loc7_44.1: <rewrite_target_payload> = rewrite_target_payload constants.%.Self.frozen.a7f, @Ptr [symbolic_self = constants.%rewrite.payload.863]
// CHECK:STDOUT:     %rewrite.elem0.loc7_44.1: type = rewrite_target %rewrite.payload.loc7_44.1, element0 [symbolic_self = constants.%rewrite.elem0.534]
// CHECK:STDOUT:     %U.ref.loc7_52: type = name_ref U, %U.loc7_21.1 [symbolic = constants.%U.67d]
// CHECK:STDOUT:     %ptr.loc7_53: type = ptr_type %U.ref.loc7_52 [symbolic = constants.%ptr.e8f8f9.1]
// CHECK:STDOUT:     %rewrite.loc7_50.1 = requirement_rewrite %rewrite.elem0.loc7_44.1, %ptr.loc7_53 [concrete]
// CHECK:STDOUT:     %rewrite.payload.loc7_44.2: <rewrite_target_payload> = rewrite_target_payload constants.%.Self, @Ptr [symbolic_self = constants.%rewrite.payload.952]
// CHECK:STDOUT:     %rewrite.elem0.loc7_44.2: type = rewrite_target %rewrite.payload.loc7_44.2, element0 [symbolic_self = constants.%rewrite.elem0.4d6]
// CHECK:STDOUT:     %rewrite.loc7_50.2 = requirement_rewrite %rewrite.elem0.loc7_44.2, %ptr.loc7_53 [concrete]
// CHECK:STDOUT:     %.loc7_38: type = where_expr [symbolic = %Ptr_where.type (constants.%Ptr_where.type.4b4)] {
// CHECK:STDOUT:       %base_facet_type = requirement_base_facet_type %Ptr.ref [concrete]
// CHECK:STDOUT:       %rewrite.loc7_50.2 = requirement_rewrite %rewrite.elem0.loc7_44.2, %ptr.loc7_53 [concrete]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %.loc7_23.1: type = splice_block %.loc7_23.2 [concrete = type] {
// CHECK:STDOUT:       %.Self.frozen.loc7_21: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.e58]
// CHECK:STDOUT:       %.loc7_23.2: type = type_literal type [concrete = type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %U.loc7_21.1: type = symbolic_binding U, 0 [symbolic = %U.loc7_21.2 (constants.%U.67d)]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc7: <witness> = impl_self_witness @U.as.Ptr.impl.%U.ref.loc7_29, @Ptr [symbolic = @U.as.Ptr.impl.%.loc7_55 (constants.%.f8f)]
// CHECK:STDOUT:   %F.decl: %F.type = fn_decl @F [concrete = constants.%F] {
// CHECK:STDOUT:     %T.patt.loc9_7.1: %pattern_type.156 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc9_7.2 (constants.%T.patt.5fe)]
// CHECK:STDOUT:     %t.patt.loc9_19.1: @F.%pattern_type.loc9_19 (%pattern_type.e0f) = ref_binding_pattern t [symbolic = %t.patt.loc9_19.2 (constants.%t.patt)]
// CHECK:STDOUT:     %t.param_patt.loc9_14.1: @F.%pattern_type.loc9_19 (%pattern_type.e0f) = var_param_pattern %t.patt.loc9_19.1 [symbolic = %t.param_patt.loc9_14.2 (constants.%t.param_patt)]
// CHECK:STDOUT:     %return.param_patt.loc9_28.1: @F.%pattern_type.loc9_28 (%pattern_type.f8e) = out_param_pattern [symbolic = %return.param_patt.loc9_28.2 (constants.%return.param_patt.944)]
// CHECK:STDOUT:     %return.patt.loc9_24.1: @F.%pattern_type.loc9_28 (%pattern_type.f8e) = return_slot_pattern %return.param_patt.loc9_28.1, %impl.elem0.loc9 [symbolic = %return.patt.loc9_24.2 (constants.%return.patt.654)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %T.ref.loc9_27: %Ptr.type = name_ref T, %T.loc9_7.2 [symbolic = %T.loc9_7.1 (constants.%T.37d)]
// CHECK:STDOUT:     %Ptr.ref.loc9_30: type = name_ref Ptr, file.%Ptr.decl [concrete = constants.%Ptr.type]
// CHECK:STDOUT:     %Type.ref: %Ptr.assoc_type = name_ref Type, @Type.%assoc0 [concrete = constants.%assoc0.b1a]
// CHECK:STDOUT:     %impl.elem0.loc9: type = impl_witness_access constants.%Ptr.impl_witness.de7, element0 [symbolic = %ptr (constants.%ptr.ded)]
// CHECK:STDOUT:     %.loc9_28.2: Core.Form = init_form %impl.elem0.loc9 [symbolic = %.loc9_28.1 (constants.%.5db)]
// CHECK:STDOUT:     %.loc9_9: type = splice_block %Ptr.ref.loc9_9 [concrete = constants.%Ptr.type] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.e58]
// CHECK:STDOUT:       %Ptr.ref.loc9_9: type = name_ref Ptr, file.%Ptr.decl [concrete = constants.%Ptr.type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc9_7.2: %Ptr.type = symbolic_binding T, 0 [symbolic = %T.loc9_7.1 (constants.%T.37d)]
// CHECK:STDOUT:     %t.param: ref @F.%T.as_type.loc9_21.1 (%T.as_type.8a4) = ref_param call_param0
// CHECK:STDOUT:     %.loc9_21.1: type = splice_block %.loc9_21.2 [symbolic = %T.as_type.loc9_21.1 (constants.%T.as_type.8a4)] {
// CHECK:STDOUT:       %T.ref.loc9_21: %Ptr.type = name_ref T, %T.loc9_7.2 [symbolic = %T.loc9_7.1 (constants.%T.37d)]
// CHECK:STDOUT:       %T.as_type.loc9_21.2: type = facet_access_type %T.ref.loc9_21 [symbolic = %T.as_type.loc9_21.1 (constants.%T.as_type.8a4)]
// CHECK:STDOUT:       %.loc9_21.2: type = converted %T.ref.loc9_21, %T.as_type.loc9_21.2 [symbolic = %T.as_type.loc9_21.1 (constants.%T.as_type.8a4)]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %t: ref @F.%T.as_type.loc9_21.1 (%T.as_type.8a4) = wrapper_binding t, %t.param
// CHECK:STDOUT:     %return.param: ref @F.%ptr (%ptr.ded) = out_param call_param1
// CHECK:STDOUT:     %return: ref @F.%ptr (%ptr.ded) = return_slot %return.param
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: interface @Ptr {
// CHECK:STDOUT:   %Self: %Ptr.type = symbolic_binding Self, 0 [symbolic = constants.%Self.fde]
// CHECK:STDOUT:   %Ptr.WithSelf.decl = interface_with_self_decl @Ptr [concrete]
// CHECK:STDOUT:
// CHECK:STDOUT: !with Self:
// CHECK:STDOUT:   %Type: type = assoc_const_decl @Type [concrete] {
// CHECK:STDOUT:     %assoc0: %Ptr.assoc_type = assoc_entity element0, @Ptr.WithSelf.%Type [concrete = constants.%assoc0.b1a]
// CHECK:STDOUT:   }
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   .Self = %Self
// CHECK:STDOUT:   .Type = @Type.%assoc0
// CHECK:STDOUT:   witness = (@Ptr.WithSelf.%Type)
// CHECK:STDOUT:
// CHECK:STDOUT: !requires:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic final impl @U.as.Ptr.impl(%U.loc7_21.1: type) {
// CHECK:STDOUT:   %U.patt.loc7_21.2: %pattern_type.e48 = symbolic_binding_pattern U, 0 [symbolic = %U.patt.loc7_21.2 (constants.%U.patt.a4c)]
// CHECK:STDOUT:   %U.loc7_21.2: type = symbolic_binding U, 0 [symbolic = %U.loc7_21.2 (constants.%U.67d)]
// CHECK:STDOUT:   %ptr.loc7_38: type = ptr_type %U.loc7_21.2 [symbolic = %ptr.loc7_38 (constants.%ptr.e8f8f9.1)]
// CHECK:STDOUT:   %Ptr_where.type: type = facet_type <@Ptr where constants.%rewrite.elem0.4d6 = %ptr.loc7_38> [symbolic = %Ptr_where.type (constants.%Ptr_where.type.4b4)]
// CHECK:STDOUT:   %.loc7_55: <witness> = impl_self_witness %U.loc7_21.2, @Ptr [symbolic = %.loc7_55 (constants.%.f8f)]
// CHECK:STDOUT:   %Ptr.impl_witness.loc7_55.2: <witness> = impl_witness %Ptr.impl_witness_table, @U.as.Ptr.impl(%U.loc7_21.2) [symbolic = %Ptr.impl_witness.loc7_55.2 (constants.%Ptr.impl_witness.3b0)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:
// CHECK:STDOUT:   final impl: %U.ref.loc7_29 as %Ptr.ref {
// CHECK:STDOUT:     %Ptr.impl_witness_table = impl_witness_table (%impl_witness_assoc_constant), @U.as.Ptr.impl [concrete]
// CHECK:STDOUT:     %Ptr.impl_witness.loc7_55.1: <witness> = impl_witness %Ptr.impl_witness_table, @U.as.Ptr.impl(constants.%U.67d) [symbolic = %Ptr.impl_witness.loc7_55.2 (constants.%Ptr.impl_witness.3b0)]
// CHECK:STDOUT:     %impl_witness_assoc_constant: type = impl_witness_assoc_constant constants.%ptr.e8f8f9.1 [symbolic = %ptr.loc7_38 (constants.%ptr.e8f8f9.1)]
// CHECK:STDOUT:
// CHECK:STDOUT:   !members:
// CHECK:STDOUT:     extend %Ptr.ref
// CHECK:STDOUT:     witness = %Ptr.impl_witness.loc7_55.1
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @F(%T.loc9_7.2: %Ptr.type) {
// CHECK:STDOUT:   %T.patt.loc9_7.2: %pattern_type.156 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc9_7.2 (constants.%T.patt.5fe)]
// CHECK:STDOUT:   %T.loc9_7.1: %Ptr.type = symbolic_binding T, 0 [symbolic = %T.loc9_7.1 (constants.%T.37d)]
// CHECK:STDOUT:   %T.as_type.loc9_21.1: type = facet_access_type %T.loc9_7.1 [symbolic = %T.as_type.loc9_21.1 (constants.%T.as_type.8a4)]
// CHECK:STDOUT:   %pattern_type.loc9_19: type = pattern_type %T.as_type.loc9_21.1 [symbolic = %pattern_type.loc9_19 (constants.%pattern_type.e0f)]
// CHECK:STDOUT:   %t.patt.loc9_19.2: @F.%pattern_type.loc9_19 (%pattern_type.e0f) = ref_binding_pattern t [symbolic = %t.patt.loc9_19.2 (constants.%t.patt)]
// CHECK:STDOUT:   %t.param_patt.loc9_14.2: @F.%pattern_type.loc9_19 (%pattern_type.e0f) = var_param_pattern %t.patt.loc9_19.2 [symbolic = %t.param_patt.loc9_14.2 (constants.%t.param_patt)]
// CHECK:STDOUT:   %ptr: type = ptr_type %T.as_type.loc9_21.1 [symbolic = %ptr (constants.%ptr.ded)]
// CHECK:STDOUT:   %.loc9_28.1: Core.Form = init_form %ptr [symbolic = %.loc9_28.1 (constants.%.5db)]
// CHECK:STDOUT:   %pattern_type.loc9_28: type = pattern_type %ptr [symbolic = %pattern_type.loc9_28 (constants.%pattern_type.f8e)]
// CHECK:STDOUT:   %return.param_patt.loc9_28.2: @F.%pattern_type.loc9_28 (%pattern_type.f8e) = out_param_pattern [symbolic = %return.param_patt.loc9_28.2 (constants.%return.param_patt.944)]
// CHECK:STDOUT:   %return.patt.loc9_24.2: @F.%pattern_type.loc9_28 (%pattern_type.f8e) = return_slot_pattern %return.param_patt.loc9_28.2, %ptr [symbolic = %return.patt.loc9_24.2 (constants.%return.patt.654)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc9_14: <witness> = require_complete_type %T.as_type.loc9_21.1 [symbolic = %require_complete.loc9_14 (constants.%require_complete.4fc)]
// CHECK:STDOUT:   %require_complete.loc9_24: <witness> = require_complete_type %ptr [symbolic = %require_complete.loc9_24 (constants.%require_complete.e71)]
// CHECK:STDOUT:   %Copy.lookup_impl_witness: <witness> = lookup_impl_witness %ptr, @Copy [symbolic = %Copy.lookup_impl_witness (constants.%Copy.lookup_impl_witness.d40)]
// CHECK:STDOUT:   %Copy.facet.loc10_10.3: %Copy.type = facet_value %ptr, (%Copy.lookup_impl_witness) [symbolic = %Copy.facet.loc10_10.3 (constants.%Copy.facet)]
// CHECK:STDOUT:   %Copy.WithSelf.Op.type: type = fn_type @Copy.WithSelf.Op, @Copy.WithSelf(%Copy.facet.loc10_10.3) [symbolic = %Copy.WithSelf.Op.type (constants.%Copy.WithSelf.Op.type.b6d)]
// CHECK:STDOUT:   %.loc10_10.3: type = fn_type_with_self_type %Copy.WithSelf.Op.type, %Copy.facet.loc10_10.3 [symbolic = %.loc10_10.3 (constants.%.e0c)]
// CHECK:STDOUT:   %impl.elem0.loc10_10.2: @F.%.loc10_10.3 (%.e0c) = impl_witness_access %Copy.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc10_10.2 (constants.%impl.elem0.9e1)]
// CHECK:STDOUT:   %specific_impl_fn.loc10_10.2: <specific function> = specific_impl_function %impl.elem0.loc10_10.2, @Copy.WithSelf.Op(%Copy.facet.loc10_10.3) [symbolic = %specific_impl_fn.loc10_10.2 (constants.%specific_impl_fn.98e)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%t.param: ref @F.%T.as_type.loc9_21.1 (%T.as_type.8a4)) -> out %return.param: @F.%ptr (%ptr.ded) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %t.ref: ref @F.%T.as_type.loc9_21.1 (%T.as_type.8a4) = name_ref t, %t
// CHECK:STDOUT:     %addr: @F.%ptr (%ptr.ded) = addr_of %t.ref
// CHECK:STDOUT:     %impl.elem0.loc10_10.1: @F.%.loc10_10.3 (%.e0c) = impl_witness_access constants.%Copy.lookup_impl_witness.d40, element0 [symbolic = %impl.elem0.loc10_10.2 (constants.%impl.elem0.9e1)]
// CHECK:STDOUT:     %bound_method.loc10_10.1: <bound method> = bound_method %addr, %impl.elem0.loc10_10.1
// CHECK:STDOUT:     %Copy.facet.loc10_10.1: %Copy.type = facet_value constants.%ptr.ded, (constants.%Copy.lookup_impl_witness.d40) [symbolic = %Copy.facet.loc10_10.3 (constants.%Copy.facet)]
// CHECK:STDOUT:     %.loc10_10.1: %Copy.type = converted constants.%ptr.ded, %Copy.facet.loc10_10.1 [symbolic = %Copy.facet.loc10_10.3 (constants.%Copy.facet)]
// CHECK:STDOUT:     %Copy.facet.loc10_10.2: %Copy.type = facet_value constants.%ptr.ded, (constants.%Copy.lookup_impl_witness.d40) [symbolic = %Copy.facet.loc10_10.3 (constants.%Copy.facet)]
// CHECK:STDOUT:     %.loc10_10.2: %Copy.type = converted constants.%ptr.ded, %Copy.facet.loc10_10.2 [symbolic = %Copy.facet.loc10_10.3 (constants.%Copy.facet)]
// CHECK:STDOUT:     %specific_impl_fn.loc10_10.1: <specific function> = specific_impl_function %impl.elem0.loc10_10.1, @Copy.WithSelf.Op(constants.%Copy.facet) [symbolic = %specific_impl_fn.loc10_10.2 (constants.%specific_impl_fn.98e)]
// CHECK:STDOUT:     %bound_method.loc10_10.2: <bound method> = bound_method %addr, %specific_impl_fn.loc10_10.1
// CHECK:STDOUT:     %Copy.WithSelf.Op.call: init @F.%ptr (%ptr.ded) = call %bound_method.loc10_10.2(%addr)
// CHECK:STDOUT:     return %Copy.WithSelf.Op.call
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Ptr.WithSelf(constants.%Self.fde) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Ptr.WithSelf(constants.%.Self.frozen.a7f) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @U.as.Ptr.impl(constants.%U.67d) {
// CHECK:STDOUT:   %U.patt.loc7_21.2 => constants.%U.patt.a4c
// CHECK:STDOUT:   %U.loc7_21.2 => constants.%U.67d
// CHECK:STDOUT:   %ptr.loc7_38 => constants.%ptr.e8f8f9.1
// CHECK:STDOUT:   %Ptr_where.type => constants.%Ptr_where.type.4b4
// CHECK:STDOUT:   %.loc7_55 => constants.%.f8f
// CHECK:STDOUT:   %Ptr.impl_witness.loc7_55.2 => constants.%Ptr.impl_witness.3b0
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Ptr.WithSelf(constants.%Ptr.facet.69f) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @U.as.Ptr.impl(constants.%T.as_type.8a4) {
// CHECK:STDOUT:   %U.patt.loc7_21.2 => constants.%U.patt.a4c
// CHECK:STDOUT:   %U.loc7_21.2 => constants.%T.as_type.8a4
// CHECK:STDOUT:   %ptr.loc7_38 => constants.%ptr.ded
// CHECK:STDOUT:   %Ptr_where.type => constants.%Ptr_where.type.d32
// CHECK:STDOUT:   %.loc7_55 => constants.%.970
// CHECK:STDOUT:   %Ptr.impl_witness.loc7_55.2 => constants.%Ptr.impl_witness.de7
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Ptr.WithSelf(constants.%T.37d) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @F(constants.%T.37d) {
// CHECK:STDOUT:   %T.patt.loc9_7.2 => constants.%T.patt.5fe
// CHECK:STDOUT:   %T.loc9_7.1 => constants.%T.37d
// CHECK:STDOUT:   %T.as_type.loc9_21.1 => constants.%T.as_type.8a4
// CHECK:STDOUT:   %pattern_type.loc9_19 => constants.%pattern_type.e0f
// CHECK:STDOUT:   %t.patt.loc9_19.2 => constants.%t.patt
// CHECK:STDOUT:   %t.param_patt.loc9_14.2 => constants.%t.param_patt
// CHECK:STDOUT:   %ptr => constants.%ptr.ded
// CHECK:STDOUT:   %.loc9_28.1 => constants.%.5db
// CHECK:STDOUT:   %pattern_type.loc9_28 => constants.%pattern_type.f8e
// CHECK:STDOUT:   %return.param_patt.loc9_28.2 => constants.%return.param_patt.944
// CHECK:STDOUT:   %return.patt.loc9_24.2 => constants.%return.patt.654
// CHECK:STDOUT: }
// CHECK:STDOUT:
