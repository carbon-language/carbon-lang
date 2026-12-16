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
// CHECK:STDOUT:   %.Self.frozen: type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.900: type = pattern_type type [concrete]
// CHECK:STDOUT:   %T.patt.081: %pattern_type.900 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.67d: type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %Z.type.c39: type = generic_interface_type @Z [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %Z.generic: %Z.type.c39 = struct_value () [concrete]
// CHECK:STDOUT:   %Z.type.b04: type = facet_type <@Z, @Z(%T.67d)> [symbolic]
// CHECK:STDOUT:   %Self.595: %Z.type.b04 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %Z.assoc_type.795: type = assoc_entity_type @Z, @Z(%T.67d) [symbolic]
// CHECK:STDOUT:   %assoc0.bc3: %Z.assoc_type.795 = assoc_entity element0, @Z.WithSelf.%X [symbolic]
// CHECK:STDOUT:   %C: type = class_type @C [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %complete_type: <witness> = complete_type_witness %empty_struct_type [concrete]
// CHECK:STDOUT:   %S.patt: %pattern_type.900 = symbolic_binding_pattern S, 1 [symbolic]
// CHECK:STDOUT:   %S: type = symbolic_binding S, 1 [symbolic]
// CHECK:STDOUT:   %Z.type.830: type = facet_type <@Z, @Z(%S)> [symbolic]
// CHECK:STDOUT:   %.Self.frozen.impl_decl.d97: %Z.type.830 = symbolic_binding .Self [symbolic]
// CHECK:STDOUT:   %Self.8b4: %Z.type.830 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %Z.assoc_type.f08: type = assoc_entity_type @Z, @Z(%S) [symbolic]
// CHECK:STDOUT:   %assoc0.f21: %Z.assoc_type.f08 = assoc_entity element0, @Z.WithSelf.%X [symbolic]
// CHECK:STDOUT:   %require_complete.990: <witness> = require_complete_type %Z.type.830 [symbolic]
// CHECK:STDOUT:   %.Self.frozen.impl_decl.as_type.60d: type = facet_access_type %.Self.frozen.impl_decl.d97 [symbolic]
// CHECK:STDOUT:   %rewrite.elem0.472: type = rewrite_target %.Self.frozen.impl_decl.d97, @Z, @Z(%S), element0 [symbolic]
// CHECK:STDOUT:   %empty_tuple: %empty_tuple.type = tuple_value () [concrete]
// CHECK:STDOUT:   %.Self.e8b: %Z.type.830 = symbolic_binding .Self [symbolic]
// CHECK:STDOUT:   %rewrite.elem0.449: type = rewrite_target %.Self.e8b, @Z, @Z(%S), element0 [symbolic]
// CHECK:STDOUT:   %Z_where.type.1a4: type = facet_type <@Z, @Z(%S) where %rewrite.elem0.449 = %empty_tuple.type> [symbolic]
// CHECK:STDOUT:   %.a4f: <witness> = impl_self_witness %T.67d, @Z, @Z(%S) [symbolic]
// CHECK:STDOUT:   %Z.impl_witness.774: <witness> = impl_witness @T.as.Z.impl.d10.%Z.impl_witness_table, @T.as.Z.impl.d10(%T.67d, %S) [symbolic]
// CHECK:STDOUT:   %Z.facet.fcb: %Z.type.830 = facet_value %T.67d, (%Z.impl_witness.774) [symbolic]
// CHECK:STDOUT:   %Z.type.cfd: type = facet_type <@Z, @Z(%C)> [concrete]
// CHECK:STDOUT:   %.Self.frozen.impl_decl.9e6: %Z.type.cfd = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %Self.b40: %Z.type.cfd = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %Z.assoc_type.714: type = assoc_entity_type @Z, @Z(%C) [concrete]
// CHECK:STDOUT:   %assoc0.fd2: %Z.assoc_type.714 = assoc_entity element0, @Z.WithSelf.%X [concrete]
// CHECK:STDOUT:   %.Self.frozen.impl_decl.as_type.45e: type = facet_access_type %.Self.frozen.impl_decl.9e6 [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.f59: type = rewrite_target %.Self.frozen.impl_decl.9e6, @Z, @Z(%C), element0 [symbolic_self]
// CHECK:STDOUT:   %.Self.419: %Z.type.cfd = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.819: type = rewrite_target %.Self.419, @Z, @Z(%C), element0 [symbolic_self]
// CHECK:STDOUT:   %Z_where.type.3ca: type = facet_type <@Z, @Z(%C) where %rewrite.elem0.819 = %T.67d> [symbolic]
// CHECK:STDOUT:   %.797: <witness> = impl_self_witness %T.67d, @Z, @Z(%C) [symbolic]
// CHECK:STDOUT:   %Z.impl_witness.0d5: <witness> = impl_witness @T.as.Z.impl.484.%Z.impl_witness_table, @T.as.Z.impl.484(%T.67d) [symbolic]
// CHECK:STDOUT:   %Z.facet.b89: %Z.type.cfd = facet_value %T.67d, (%Z.impl_witness.0d5) [symbolic]
// CHECK:STDOUT:   %pattern_type.da4: type = pattern_type %Z.type.cfd [concrete]
// CHECK:STDOUT:   %T.patt.286: %pattern_type.da4 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.f74: %Z.type.cfd = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type: type = facet_access_type %T.f74 [symbolic]
// CHECK:STDOUT:   %pattern_type.801: type = pattern_type %T.as_type [symbolic]
// CHECK:STDOUT:   %t.param_patt: %pattern_type.801 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %t.patt: %pattern_type.801 = wrapper_binding_pattern t, %t.param_patt [symbolic]
// CHECK:STDOUT:   %F.type: type = fn_type @F [concrete]
// CHECK:STDOUT:   %F: %F.type = struct_value () [concrete]
// CHECK:STDOUT:   %require_complete.d18: <witness> = require_complete_type %T.as_type [symbolic]
// CHECK:STDOUT:   %Z_where.type.65c: type = facet_type <@Z, @Z(%C) where %rewrite.elem0.819 = %T.as_type> [symbolic]
// CHECK:STDOUT:   %.052: <witness> = impl_self_witness %T.f74, @Z, @Z(%C) [symbolic]
// CHECK:STDOUT:   %Z.impl_witness.76c: <witness> = impl_witness @T.as.Z.impl.484.%Z.impl_witness_table, @T.as.Z.impl.484(%T.as_type) [symbolic]
// CHECK:STDOUT:   %a.patt: %pattern_type.801 = value_binding_pattern a [symbolic]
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
// CHECK:STDOUT:     %T.patt.loc3_14.1: %pattern_type.900 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc3_14.2 (constants.%T.patt.081)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %.loc3_16.1: type = splice_block %.loc3_16.2 [concrete = type] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %.loc3_16.2: type = type_literal type [concrete = type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc3_14.2: type = symbolic_binding T, 0 [symbolic = %T.loc3_14.1 (constants.%T.67d)]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %C.decl: type = class_decl @C [concrete = constants.%C] {} {}
// CHECK:STDOUT:   impl_decl @T.as.Z.impl.d10 [concrete] {
// CHECK:STDOUT:     %T.patt.loc9_15.1: %pattern_type.900 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc9_15.2 (constants.%T.patt.081)]
// CHECK:STDOUT:     %S.patt.loc9_24.1: %pattern_type.900 = symbolic_binding_pattern S, 1 [symbolic = %S.patt.loc9_24.2 (constants.%S.patt)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %T.ref: type = name_ref T, %T.loc9_15.1 [symbolic = %T.loc9_15.2 (constants.%T.67d)]
// CHECK:STDOUT:     %Z.ref: %Z.type.c39 = name_ref Z, file.%Z.decl [concrete = constants.%Z.generic]
// CHECK:STDOUT:     %S.ref: type = name_ref S, %S.loc9_24.1 [symbolic = %S.loc9_24.2 (constants.%S)]
// CHECK:STDOUT:     %Z.type.loc9_40.1: type = facet_type <@Z, @Z(constants.%S)> [symbolic = %Z.type.loc9_40.2 (constants.%Z.type.830)]
// CHECK:STDOUT:     %.Self.frozen.impl_decl.loc9_42.1: @T.as.Z.impl.d10.%Z.type.loc9_40.2 (%Z.type.830) = symbolic_binding .Self [symbolic = %.Self.frozen.impl_decl.loc9_42.2 (constants.%.Self.frozen.impl_decl.d97)]
// CHECK:STDOUT:     %base_facet_type = requirement_base_facet_type %Z.type.loc9_40.1 [concrete]
// CHECK:STDOUT:     %.Self.ref: %Z.type.830 = name_ref .Self, %.Self.frozen.impl_decl.loc9_42.1 [symbolic = constants.%.Self.frozen.impl_decl.d97]
// CHECK:STDOUT:     %.Self.as_type: type = facet_access_type %.Self.ref [symbolic = constants.%.Self.frozen.impl_decl.as_type.60d]
// CHECK:STDOUT:     %.loc9_48.1: type = converted %.Self.ref, %.Self.as_type [symbolic = constants.%.Self.frozen.impl_decl.as_type.60d]
// CHECK:STDOUT:     %.loc9_48.2: %Z.assoc_type.f08 = specific_constant @X.%assoc0, @Z.WithSelf(constants.%S, constants.%.Self.frozen.impl_decl.d97) [symbolic = constants.%assoc0.f21]
// CHECK:STDOUT:     %X.ref: %Z.assoc_type.f08 = name_ref X, %.loc9_48.2 [symbolic = constants.%assoc0.f21]
// CHECK:STDOUT:     %rewrite.elem0.loc9_48.1: type = rewrite_target constants.%.Self.frozen.impl_decl.d97, @Z, @Z(constants.%S), element0 [symbolic = constants.%rewrite.elem0.472]
// CHECK:STDOUT:     %.loc9_54.1: %empty_tuple.type = tuple_literal () [concrete = constants.%empty_tuple]
// CHECK:STDOUT:     %.loc9_54.2: type = converted %.loc9_54.1, constants.%empty_tuple.type [concrete = constants.%empty_tuple.type]
// CHECK:STDOUT:     %rewrite.loc9_51.1 = requirement_rewrite %rewrite.elem0.loc9_48.1, %.loc9_54.2 [concrete]
// CHECK:STDOUT:     %rewrite.elem0.loc9_48.2: type = rewrite_target constants.%.Self.e8b, @Z, @Z(constants.%S), element0 [symbolic = constants.%rewrite.elem0.449]
// CHECK:STDOUT:     %rewrite.loc9_51.2 = requirement_rewrite %rewrite.elem0.loc9_48.2, %.loc9_54.2 [concrete]
// CHECK:STDOUT:     %.loc9_42: type = where_expr [symbolic = %Z_where.type (constants.%Z_where.type.1a4)] {
// CHECK:STDOUT:       %base_facet_type = requirement_base_facet_type %Z.type.loc9_40.1 [concrete]
// CHECK:STDOUT:       %rewrite.loc9_51.2 = requirement_rewrite %rewrite.elem0.loc9_48.2, %.loc9_54.2 [concrete]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %.loc9_17.1: type = splice_block %.loc9_17.2 [concrete = type] {
// CHECK:STDOUT:       %.Self.frozen.loc9_15: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %.loc9_17.2: type = type_literal type [concrete = type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc9_15.1: type = symbolic_binding T, 0 [symbolic = %T.loc9_15.2 (constants.%T.67d)]
// CHECK:STDOUT:     %.loc9_26.1: type = splice_block %.loc9_26.2 [concrete = type] {
// CHECK:STDOUT:       %.Self.frozen.loc9_24: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %.loc9_26.2: type = type_literal type [concrete = type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %S.loc9_24.1: type = symbolic_binding S, 1 [symbolic = %S.loc9_24.2 (constants.%S)]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc9: <witness> = impl_self_witness @T.as.Z.impl.d10.%T.ref, @Z, @Z(constants.%S) [symbolic = @T.as.Z.impl.d10.%.loc9_56 (constants.%.a4f)]
// CHECK:STDOUT:   impl_decl @T.as.Z.impl.484 [concrete] {
// CHECK:STDOUT:     %T.patt.loc11_21.1: %pattern_type.900 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc11_21.2 (constants.%T.patt.081)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %T.ref.loc11_29: type = name_ref T, %T.loc11_21.1 [symbolic = %T.loc11_21.2 (constants.%T.67d)]
// CHECK:STDOUT:     %Z.ref: %Z.type.c39 = name_ref Z, file.%Z.decl [concrete = constants.%Z.generic]
// CHECK:STDOUT:     %C.ref: type = name_ref C, file.%C.decl [concrete = constants.%C]
// CHECK:STDOUT:     %Z.type: type = facet_type <@Z, @Z(constants.%C)> [concrete = constants.%Z.type.cfd]
// CHECK:STDOUT:     %.Self.frozen.impl_decl: %Z.type.cfd = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.impl_decl.9e6]
// CHECK:STDOUT:     %base_facet_type = requirement_base_facet_type %Z.type [concrete]
// CHECK:STDOUT:     %.Self.ref: %Z.type.cfd = name_ref .Self, %.Self.frozen.impl_decl [symbolic_self = constants.%.Self.frozen.impl_decl.9e6]
// CHECK:STDOUT:     %.Self.as_type: type = facet_access_type %.Self.ref [symbolic_self = constants.%.Self.frozen.impl_decl.as_type.45e]
// CHECK:STDOUT:     %.loc11_45.1: type = converted %.Self.ref, %.Self.as_type [symbolic_self = constants.%.Self.frozen.impl_decl.as_type.45e]
// CHECK:STDOUT:     %.loc11_45.2: %Z.assoc_type.714 = specific_constant @X.%assoc0, @Z.WithSelf(constants.%C, constants.%.Self.frozen.impl_decl.9e6) [concrete = constants.%assoc0.fd2]
// CHECK:STDOUT:     %X.ref: %Z.assoc_type.714 = name_ref X, %.loc11_45.2 [concrete = constants.%assoc0.fd2]
// CHECK:STDOUT:     %rewrite.elem0.loc11_45.1: type = rewrite_target constants.%.Self.frozen.impl_decl.9e6, @Z, @Z(constants.%C), element0 [symbolic_self = constants.%rewrite.elem0.f59]
// CHECK:STDOUT:     %T.ref.loc11_50: type = name_ref T, %T.loc11_21.1 [symbolic = constants.%T.67d]
// CHECK:STDOUT:     %rewrite.loc11_48.1 = requirement_rewrite %rewrite.elem0.loc11_45.1, %T.ref.loc11_50 [concrete]
// CHECK:STDOUT:     %rewrite.elem0.loc11_45.2: type = rewrite_target constants.%.Self.419, @Z, @Z(constants.%C), element0 [symbolic_self = constants.%rewrite.elem0.819]
// CHECK:STDOUT:     %rewrite.loc11_48.2 = requirement_rewrite %rewrite.elem0.loc11_45.2, %T.ref.loc11_50 [concrete]
// CHECK:STDOUT:     %.loc11_39: type = where_expr [symbolic = %Z_where.type (constants.%Z_where.type.3ca)] {
// CHECK:STDOUT:       %base_facet_type = requirement_base_facet_type %Z.type [concrete]
// CHECK:STDOUT:       %rewrite.loc11_48.2 = requirement_rewrite %rewrite.elem0.loc11_45.2, %T.ref.loc11_50 [concrete]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %.loc11_23.1: type = splice_block %.loc11_23.2 [concrete = type] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %.loc11_23.2: type = type_literal type [concrete = type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc11_21.1: type = symbolic_binding T, 0 [symbolic = %T.loc11_21.2 (constants.%T.67d)]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc11: <witness> = impl_self_witness @T.as.Z.impl.484.%T.ref.loc11_29, @Z, @Z(constants.%C) [symbolic = @T.as.Z.impl.484.%.loc11_52 (constants.%.797)]
// CHECK:STDOUT:   %F.decl: %F.type = fn_decl @F [concrete = constants.%F] {
// CHECK:STDOUT:     %T.patt.loc13_15.1: %pattern_type.da4 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc13_15.2 (constants.%T.patt.286)]
// CHECK:STDOUT:     %t.param_patt.loc13_24.1: @F.%pattern_type (%pattern_type.801) = value_param_pattern [symbolic = %t.param_patt.loc13_24.2 (constants.%t.param_patt)]
// CHECK:STDOUT:     %t.patt.loc13_24.1: @F.%pattern_type (%pattern_type.801) = wrapper_binding_pattern t, %t.param_patt.loc13_24.1 [symbolic = %t.patt.loc13_24.2 (constants.%t.patt)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %.loc13_20: type = splice_block %Z.type [concrete = constants.%Z.type.cfd] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %Z.ref: %Z.type.c39 = name_ref Z, file.%Z.decl [concrete = constants.%Z.generic]
// CHECK:STDOUT:       %C.ref: type = name_ref C, file.%C.decl [concrete = constants.%C]
// CHECK:STDOUT:       %Z.type: type = facet_type <@Z, @Z(constants.%C)> [concrete = constants.%Z.type.cfd]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc13_15.2: %Z.type.cfd = symbolic_binding T, 0 [symbolic = %T.loc13_15.1 (constants.%T.f74)]
// CHECK:STDOUT:     %t.param: @F.%T.as_type.loc13_26.1 (%T.as_type) = value_param call_param0
// CHECK:STDOUT:     %.loc13_26.1: type = splice_block %.loc13_26.2 [symbolic = %T.as_type.loc13_26.1 (constants.%T.as_type)] {
// CHECK:STDOUT:       %T.ref.loc13: %Z.type.cfd = name_ref T, %T.loc13_15.2 [symbolic = %T.loc13_15.1 (constants.%T.f74)]
// CHECK:STDOUT:       %T.as_type.loc13_26.2: type = facet_access_type %T.ref.loc13 [symbolic = %T.as_type.loc13_26.1 (constants.%T.as_type)]
// CHECK:STDOUT:       %.loc13_26.2: type = converted %T.ref.loc13, %T.as_type.loc13_26.2 [symbolic = %T.as_type.loc13_26.1 (constants.%T.as_type)]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %t: @F.%T.as_type.loc13_26.1 (%T.as_type) = wrapper_binding t, %t.param
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic interface @Z(%T.loc3_14.2: type) {
// CHECK:STDOUT:   %T.patt.loc3_14.2: %pattern_type.900 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc3_14.2 (constants.%T.patt.081)]
// CHECK:STDOUT:   %T.loc3_14.1: type = symbolic_binding T, 0 [symbolic = %T.loc3_14.1 (constants.%T.67d)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Z.type: type = facet_type <@Z, @Z(%T.loc3_14.1)> [symbolic = %Z.type (constants.%Z.type.b04)]
// CHECK:STDOUT:   %Self.loc3_22.2: @Z.%Z.type (%Z.type.b04) = symbolic_binding Self, 1 [symbolic = %Self.loc3_22.2 (constants.%Self.595)]
// CHECK:STDOUT:
// CHECK:STDOUT:   interface {
// CHECK:STDOUT:     %Self.loc3_22.1: @Z.%Z.type (%Z.type.b04) = symbolic_binding Self, 1 [symbolic = %Self.loc3_22.2 (constants.%Self.595)]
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
// CHECK:STDOUT: generic impl @T.as.Z.impl.d10(%T.loc9_15.1: type, %S.loc9_24.1: type) {
// CHECK:STDOUT:   %T.patt.loc9_15.2: %pattern_type.900 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc9_15.2 (constants.%T.patt.081)]
// CHECK:STDOUT:   %T.loc9_15.2: type = symbolic_binding T, 0 [symbolic = %T.loc9_15.2 (constants.%T.67d)]
// CHECK:STDOUT:   %S.patt.loc9_24.2: %pattern_type.900 = symbolic_binding_pattern S, 1 [symbolic = %S.patt.loc9_24.2 (constants.%S.patt)]
// CHECK:STDOUT:   %S.loc9_24.2: type = symbolic_binding S, 1 [symbolic = %S.loc9_24.2 (constants.%S)]
// CHECK:STDOUT:   %Z.type.loc9_40.2: type = facet_type <@Z, @Z(%S.loc9_24.2)> [symbolic = %Z.type.loc9_40.2 (constants.%Z.type.830)]
// CHECK:STDOUT:   %.Self.frozen.impl_decl.loc9_42.2: @T.as.Z.impl.d10.%Z.type.loc9_40.2 (%Z.type.830) = symbolic_binding .Self [symbolic = %.Self.frozen.impl_decl.loc9_42.2 (constants.%.Self.frozen.impl_decl.d97)]
// CHECK:STDOUT:   %.Self: @T.as.Z.impl.d10.%Z.type.loc9_40.2 (%Z.type.830) = symbolic_binding .Self [symbolic = %.Self (constants.%.Self.e8b)]
// CHECK:STDOUT:   %rewrite.elem0.loc9_42: type = rewrite_target %.Self, @Z, @Z(%S.loc9_24.2), element0 [symbolic = %rewrite.elem0.loc9_42 (constants.%rewrite.elem0.449)]
// CHECK:STDOUT:   %Z_where.type: type = facet_type <@Z, @Z(%S.loc9_24.2) where %rewrite.elem0.loc9_42 = constants.%empty_tuple.type> [symbolic = %Z_where.type (constants.%Z_where.type.1a4)]
// CHECK:STDOUT:   %.loc9_56: <witness> = impl_self_witness %T.loc9_15.2, @Z, @Z(%S.loc9_24.2) [symbolic = %.loc9_56 (constants.%.a4f)]
// CHECK:STDOUT:   %Z.impl_witness.loc9_56.2: <witness> = impl_witness %Z.impl_witness_table, @T.as.Z.impl.d10(%T.loc9_15.2, %S.loc9_24.2) [symbolic = %Z.impl_witness.loc9_56.2 (constants.%Z.impl_witness.774)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete: <witness> = require_complete_type %Z.type.loc9_40.2 [symbolic = %require_complete (constants.%require_complete.990)]
// CHECK:STDOUT:
// CHECK:STDOUT:   impl: %T.ref as %Z.type.loc9_40.1 {
// CHECK:STDOUT:     %Z.impl_witness_table = impl_witness_table (%impl_witness_assoc_constant), @T.as.Z.impl.d10 [concrete]
// CHECK:STDOUT:     %Z.impl_witness.loc9_56.1: <witness> = impl_witness %Z.impl_witness_table, @T.as.Z.impl.d10(constants.%T.67d, constants.%S) [symbolic = %Z.impl_witness.loc9_56.2 (constants.%Z.impl_witness.774)]
// CHECK:STDOUT:     %impl_witness_assoc_constant: type = impl_witness_assoc_constant constants.%empty_tuple.type [concrete = constants.%empty_tuple.type]
// CHECK:STDOUT:
// CHECK:STDOUT:   !members:
// CHECK:STDOUT:     extend %Z.type.loc9_40.1
// CHECK:STDOUT:     witness = %Z.impl_witness.loc9_56.1
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic final impl @T.as.Z.impl.484(%T.loc11_21.1: type) {
// CHECK:STDOUT:   %T.patt.loc11_21.2: %pattern_type.900 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc11_21.2 (constants.%T.patt.081)]
// CHECK:STDOUT:   %T.loc11_21.2: type = symbolic_binding T, 0 [symbolic = %T.loc11_21.2 (constants.%T.67d)]
// CHECK:STDOUT:   %Z_where.type: type = facet_type <@Z, @Z(constants.%C) where constants.%rewrite.elem0.819 = %T.loc11_21.2> [symbolic = %Z_where.type (constants.%Z_where.type.3ca)]
// CHECK:STDOUT:   %.loc11_52: <witness> = impl_self_witness %T.loc11_21.2, @Z, @Z(constants.%C) [symbolic = %.loc11_52 (constants.%.797)]
// CHECK:STDOUT:   %Z.impl_witness.loc11_52.2: <witness> = impl_witness %Z.impl_witness_table, @T.as.Z.impl.484(%T.loc11_21.2) [symbolic = %Z.impl_witness.loc11_52.2 (constants.%Z.impl_witness.0d5)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:
// CHECK:STDOUT:   final impl: %T.ref.loc11_29 as %Z.type {
// CHECK:STDOUT:     %Z.impl_witness_table = impl_witness_table (%impl_witness_assoc_constant), @T.as.Z.impl.484 [concrete]
// CHECK:STDOUT:     %Z.impl_witness.loc11_52.1: <witness> = impl_witness %Z.impl_witness_table, @T.as.Z.impl.484(constants.%T.67d) [symbolic = %Z.impl_witness.loc11_52.2 (constants.%Z.impl_witness.0d5)]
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
// CHECK:STDOUT: generic fn @F(%T.loc13_15.2: %Z.type.cfd) {
// CHECK:STDOUT:   %T.patt.loc13_15.2: %pattern_type.da4 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc13_15.2 (constants.%T.patt.286)]
// CHECK:STDOUT:   %T.loc13_15.1: %Z.type.cfd = symbolic_binding T, 0 [symbolic = %T.loc13_15.1 (constants.%T.f74)]
// CHECK:STDOUT:   %T.as_type.loc13_26.1: type = facet_access_type %T.loc13_15.1 [symbolic = %T.as_type.loc13_26.1 (constants.%T.as_type)]
// CHECK:STDOUT:   %pattern_type: type = pattern_type %T.as_type.loc13_26.1 [symbolic = %pattern_type (constants.%pattern_type.801)]
// CHECK:STDOUT:   %t.param_patt.loc13_24.2: @F.%pattern_type (%pattern_type.801) = value_param_pattern [symbolic = %t.param_patt.loc13_24.2 (constants.%t.param_patt)]
// CHECK:STDOUT:   %t.patt.loc13_24.2: @F.%pattern_type (%pattern_type.801) = wrapper_binding_pattern t, %t.param_patt.loc13_24.2 [symbolic = %t.patt.loc13_24.2 (constants.%t.patt)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete: <witness> = require_complete_type %T.as_type.loc13_26.1 [symbolic = %require_complete (constants.%require_complete.d18)]
// CHECK:STDOUT:   %a.patt.loc15_15.2: @F.%pattern_type (%pattern_type.801) = value_binding_pattern a [symbolic = %a.patt.loc15_15.2 (constants.%a.patt)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%t.param: @F.%T.as_type.loc13_26.1 (%T.as_type)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %t.ref: @F.%T.as_type.loc13_26.1 (%T.as_type) = name_ref t, %t
// CHECK:STDOUT:     %.loc15_18.1: type = splice_block %impl.elem0 [symbolic = %T.as_type.loc13_26.1 (constants.%T.as_type)] {
// CHECK:STDOUT:       %T.ref.loc15: %Z.type.cfd = name_ref T, %T.loc13_15.2 [symbolic = %T.loc13_15.1 (constants.%T.f74)]
// CHECK:STDOUT:       %T.as_type.loc15: type = facet_access_type %T.ref.loc15 [symbolic = %T.as_type.loc13_26.1 (constants.%T.as_type)]
// CHECK:STDOUT:       %.loc15_18.2: type = converted %T.ref.loc15, %T.as_type.loc15 [symbolic = %T.as_type.loc13_26.1 (constants.%T.as_type)]
// CHECK:STDOUT:       %.loc15_18.3: %Z.assoc_type.714 = specific_constant @X.%assoc0, @Z.WithSelf(constants.%C, constants.%T.f74) [concrete = constants.%assoc0.fd2]
// CHECK:STDOUT:       %X.ref: %Z.assoc_type.714 = name_ref X, %.loc15_18.3 [concrete = constants.%assoc0.fd2]
// CHECK:STDOUT:       %impl.elem0: type = impl_witness_access constants.%Z.impl_witness.76c, element0 [symbolic = %T.as_type.loc13_26.1 (constants.%T.as_type)]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %a: @F.%T.as_type.loc13_26.1 (%T.as_type) = wrapper_binding a, %t.ref
// CHECK:STDOUT:     name_binding_decl {
// CHECK:STDOUT:       %a.patt.loc15_15.1: @F.%pattern_type (%pattern_type.801) = value_binding_pattern a [symbolic = %a.patt.loc15_15.2 (constants.%a.patt)]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     return
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z(constants.%T.67d) {
// CHECK:STDOUT:   %T.patt.loc3_14.2 => constants.%T.patt.081
// CHECK:STDOUT:   %T.loc3_14.1 => constants.%T.67d
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z.WithSelf(constants.%T.67d, constants.%Self.595) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z(constants.%S) {
// CHECK:STDOUT:   %T.patt.loc3_14.2 => constants.%T.patt.081
// CHECK:STDOUT:   %T.loc3_14.1 => constants.%S
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Z.type => constants.%Z.type.830
// CHECK:STDOUT:   %Self.loc3_22.2 => constants.%Self.8b4
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z.WithSelf(constants.%S, constants.%Self.595) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T => constants.%S
// CHECK:STDOUT:   %Z.assoc_type => constants.%Z.assoc_type.f08
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.f21
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z.WithSelf(constants.%S, constants.%.Self.frozen.impl_decl.d97) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T => constants.%S
// CHECK:STDOUT:   %Z.assoc_type => constants.%Z.assoc_type.f08
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.f21
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @T.as.Z.impl.d10(constants.%T.67d, constants.%S) {
// CHECK:STDOUT:   %T.patt.loc9_15.2 => constants.%T.patt.081
// CHECK:STDOUT:   %T.loc9_15.2 => constants.%T.67d
// CHECK:STDOUT:   %S.patt.loc9_24.2 => constants.%S.patt
// CHECK:STDOUT:   %S.loc9_24.2 => constants.%S
// CHECK:STDOUT:   %Z.type.loc9_40.2 => constants.%Z.type.830
// CHECK:STDOUT:   %.Self.frozen.impl_decl.loc9_42.2 => constants.%.Self.frozen.impl_decl.d97
// CHECK:STDOUT:   %.Self => constants.%.Self.e8b
// CHECK:STDOUT:   %rewrite.elem0.loc9_42 => constants.%rewrite.elem0.449
// CHECK:STDOUT:   %Z_where.type => constants.%Z_where.type.1a4
// CHECK:STDOUT:   %.loc9_56 => constants.%.a4f
// CHECK:STDOUT:   %Z.impl_witness.loc9_56.2 => constants.%Z.impl_witness.774
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z.WithSelf(constants.%S, constants.%Z.facet.fcb) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T => constants.%S
// CHECK:STDOUT:   %Z.assoc_type => constants.%Z.assoc_type.f08
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.f21
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z(constants.%C) {
// CHECK:STDOUT:   %T.patt.loc3_14.2 => constants.%T.patt.081
// CHECK:STDOUT:   %T.loc3_14.1 => constants.%C
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Z.type => constants.%Z.type.cfd
// CHECK:STDOUT:   %Self.loc3_22.2 => constants.%Self.b40
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z.WithSelf(constants.%C, constants.%Self.595) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T => constants.%C
// CHECK:STDOUT:   %Z.assoc_type => constants.%Z.assoc_type.714
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.fd2
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z.WithSelf(constants.%C, constants.%.Self.frozen.impl_decl.9e6) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T => constants.%C
// CHECK:STDOUT:   %Z.assoc_type => constants.%Z.assoc_type.714
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.fd2
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @T.as.Z.impl.484(constants.%T.67d) {
// CHECK:STDOUT:   %T.patt.loc11_21.2 => constants.%T.patt.081
// CHECK:STDOUT:   %T.loc11_21.2 => constants.%T.67d
// CHECK:STDOUT:   %Z_where.type => constants.%Z_where.type.3ca
// CHECK:STDOUT:   %.loc11_52 => constants.%.797
// CHECK:STDOUT:   %Z.impl_witness.loc11_52.2 => constants.%Z.impl_witness.0d5
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z.WithSelf(constants.%C, constants.%Z.facet.b89) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T => constants.%C
// CHECK:STDOUT:   %Z.assoc_type => constants.%Z.assoc_type.714
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.fd2
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @F(constants.%T.f74) {
// CHECK:STDOUT:   %T.patt.loc13_15.2 => constants.%T.patt.286
// CHECK:STDOUT:   %T.loc13_15.1 => constants.%T.f74
// CHECK:STDOUT:   %T.as_type.loc13_26.1 => constants.%T.as_type
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.801
// CHECK:STDOUT:   %t.param_patt.loc13_24.2 => constants.%t.param_patt
// CHECK:STDOUT:   %t.patt.loc13_24.2 => constants.%t.patt
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z.WithSelf(constants.%C, constants.%T.f74) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T => constants.%C
// CHECK:STDOUT:   %Z.assoc_type => constants.%Z.assoc_type.714
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.fd2
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @T.as.Z.impl.484(constants.%T.as_type) {
// CHECK:STDOUT:   %T.patt.loc11_21.2 => constants.%T.patt.081
// CHECK:STDOUT:   %T.loc11_21.2 => constants.%T.as_type
// CHECK:STDOUT:   %Z_where.type => constants.%Z_where.type.65c
// CHECK:STDOUT:   %.loc11_52 => constants.%.052
// CHECK:STDOUT:   %Z.impl_witness.loc11_52.2 => constants.%Z.impl_witness.76c
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- fail_nonfinal_specialized_symbolic_rewrite.carbon = $fail_nonfinal_specialized_symbolic_rewrite
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %.Self.frozen: type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.900: type = pattern_type type [concrete]
// CHECK:STDOUT:   %T.patt.081: %pattern_type.900 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.67d: type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %Z.type.c39: type = generic_interface_type @Z [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %Z.generic: %Z.type.c39 = struct_value () [concrete]
// CHECK:STDOUT:   %Z.type.b04: type = facet_type <@Z, @Z(%T.67d)> [symbolic]
// CHECK:STDOUT:   %Self.595: %Z.type.b04 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %Z.assoc_type.795: type = assoc_entity_type @Z, @Z(%T.67d) [symbolic]
// CHECK:STDOUT:   %assoc0.bc3: %Z.assoc_type.795 = assoc_entity element0, @Z.WithSelf.%X [symbolic]
// CHECK:STDOUT:   %Y.type: type = facet_type <@Y> [concrete]
// CHECK:STDOUT:   %Self.960: %Y.type = symbolic_binding Self, 0 [symbolic]
// CHECK:STDOUT:   %C: type = class_type @C [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %complete_type: <witness> = complete_type_witness %empty_struct_type [concrete]
// CHECK:STDOUT:   %S.patt: %pattern_type.900 = symbolic_binding_pattern S, 1 [symbolic]
// CHECK:STDOUT:   %S: type = symbolic_binding S, 1 [symbolic]
// CHECK:STDOUT:   %Z.type.830: type = facet_type <@Z, @Z(%S)> [symbolic]
// CHECK:STDOUT:   %.Self.frozen.impl_decl.d97: %Z.type.830 = symbolic_binding .Self [symbolic]
// CHECK:STDOUT:   %Self.8b4: %Z.type.830 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %Z.assoc_type.f08: type = assoc_entity_type @Z, @Z(%S) [symbolic]
// CHECK:STDOUT:   %assoc0.f21: %Z.assoc_type.f08 = assoc_entity element0, @Z.WithSelf.%X [symbolic]
// CHECK:STDOUT:   %require_complete.990: <witness> = require_complete_type %Z.type.830 [symbolic]
// CHECK:STDOUT:   %.Self.frozen.impl_decl.as_type.60d: type = facet_access_type %.Self.frozen.impl_decl.d97 [symbolic]
// CHECK:STDOUT:   %rewrite.elem0.472: type = rewrite_target %.Self.frozen.impl_decl.d97, @Z, @Z(%S), element0 [symbolic]
// CHECK:STDOUT:   %empty_tuple: %empty_tuple.type = tuple_value () [concrete]
// CHECK:STDOUT:   %.Self.e8b: %Z.type.830 = symbolic_binding .Self [symbolic]
// CHECK:STDOUT:   %rewrite.elem0.449: type = rewrite_target %.Self.e8b, @Z, @Z(%S), element0 [symbolic]
// CHECK:STDOUT:   %Z_where.type.1a4: type = facet_type <@Z, @Z(%S) where %rewrite.elem0.449 = %empty_tuple.type> [symbolic]
// CHECK:STDOUT:   %.a4f: <witness> = impl_self_witness %T.67d, @Z, @Z(%S) [symbolic]
// CHECK:STDOUT:   %Z.impl_witness.774: <witness> = impl_witness @T.as.Z.impl.d10.%Z.impl_witness_table, @T.as.Z.impl.d10(%T.67d, %S) [symbolic]
// CHECK:STDOUT:   %Z.facet.fcb: %Z.type.830 = facet_value %T.67d, (%Z.impl_witness.774) [symbolic]
// CHECK:STDOUT:   %Z.type.cfd: type = facet_type <@Z, @Z(%C)> [concrete]
// CHECK:STDOUT:   %.Self.frozen.impl_decl.9e6: %Z.type.cfd = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %Self.b40: %Z.type.cfd = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %Z.assoc_type.714: type = assoc_entity_type @Z, @Z(%C) [concrete]
// CHECK:STDOUT:   %assoc0.fd2: %Z.assoc_type.714 = assoc_entity element0, @Z.WithSelf.%X [concrete]
// CHECK:STDOUT:   %.Self.frozen.impl_decl.as_type.45e: type = facet_access_type %.Self.frozen.impl_decl.9e6 [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.f59: type = rewrite_target %.Self.frozen.impl_decl.9e6, @Z, @Z(%C), element0 [symbolic_self]
// CHECK:STDOUT:   %.Self.419: %Z.type.cfd = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.819: type = rewrite_target %.Self.419, @Z, @Z(%C), element0 [symbolic_self]
// CHECK:STDOUT:   %Z_where.type.3ca: type = facet_type <@Z, @Z(%C) where %rewrite.elem0.819 = %T.67d> [symbolic]
// CHECK:STDOUT:   %.797: <witness> = impl_self_witness %T.67d, @Z, @Z(%C) [symbolic]
// CHECK:STDOUT:   %Z.impl_witness.0d5: <witness> = impl_witness @T.as.Z.impl.484.%Z.impl_witness_table, @T.as.Z.impl.484(%T.67d) [symbolic]
// CHECK:STDOUT:   %Z.facet.b89: %Z.type.cfd = facet_value %T.67d, (%Z.impl_witness.0d5) [symbolic]
// CHECK:STDOUT:   %pattern_type.da4: type = pattern_type %Z.type.cfd [concrete]
// CHECK:STDOUT:   %T.patt.286: %pattern_type.da4 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.f74: %Z.type.cfd = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type: type = facet_access_type %T.f74 [symbolic]
// CHECK:STDOUT:   %pattern_type.801: type = pattern_type %T.as_type [symbolic]
// CHECK:STDOUT:   %t.param_patt: %pattern_type.801 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %t.patt: %pattern_type.801 = wrapper_binding_pattern t, %t.param_patt [symbolic]
// CHECK:STDOUT:   %F.type: type = fn_type @F [concrete]
// CHECK:STDOUT:   %F: %F.type = struct_value () [concrete]
// CHECK:STDOUT:   %require_complete.d18: <witness> = require_complete_type %T.as_type [symbolic]
// CHECK:STDOUT:   %Z.lookup_impl_witness: <witness> = lookup_impl_witness %T.f74, @Z, @Z(%C) [symbolic]
// CHECK:STDOUT:   %impl.elem0: type = impl_witness_access %Z.lookup_impl_witness, element0 [symbolic]
// CHECK:STDOUT:   %require_complete.f3f: <witness> = require_complete_type %impl.elem0 [symbolic]
// CHECK:STDOUT:   %pattern_type.bf5: type = pattern_type %impl.elem0 [symbolic]
// CHECK:STDOUT:   %a.patt: %pattern_type.bf5 = value_binding_pattern a [symbolic]
// CHECK:STDOUT:   %ImplicitAs.type.0ff: type = generic_interface_type @ImplicitAs [concrete]
// CHECK:STDOUT:   %ImplicitAs.generic: %ImplicitAs.type.0ff = struct_value () [concrete]
// CHECK:STDOUT:   %Dest: type = symbolic_binding Dest, 0 [symbolic]
// CHECK:STDOUT:   %ImplicitAs.type.42e: type = facet_type <@ImplicitAs, @ImplicitAs(%Dest)> [symbolic]
// CHECK:STDOUT:   %Self.83e: %ImplicitAs.type.42e = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %ImplicitAs.assoc_type.07d: type = assoc_entity_type @ImplicitAs, @ImplicitAs(%Dest) [symbolic]
// CHECK:STDOUT:   %assoc0.7a4: %ImplicitAs.assoc_type.07d = assoc_entity element0, imports.%Core.Convert [symbolic]
// CHECK:STDOUT:   %ImplicitAs.WithSelf.Convert.type.fdd: type = fn_type @ImplicitAs.WithSelf.Convert, @ImplicitAs.WithSelf(%Dest, %Self.83e) [symbolic]
// CHECK:STDOUT:   %ImplicitAs.WithSelf.Convert.199: %ImplicitAs.WithSelf.Convert.type.fdd = struct_value () [symbolic]
// CHECK:STDOUT:   %ImplicitAs.type.8bf: type = facet_type <@ImplicitAs, @ImplicitAs(%impl.elem0)> [symbolic]
// CHECK:STDOUT:   %ImplicitAs.assoc_type.c1f: type = assoc_entity_type @ImplicitAs, @ImplicitAs(%impl.elem0) [symbolic]
// CHECK:STDOUT:   %assoc0.a94: %ImplicitAs.assoc_type.c1f = assoc_entity element0, imports.%Core.Convert [symbolic]
// CHECK:STDOUT:   %require_complete.2f7: <witness> = require_complete_type %ImplicitAs.type.8bf [symbolic]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .ImplicitAs = %Core.ImplicitAs
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.ImplicitAs: %ImplicitAs.type.0ff = import_ref Core//prelude/parts/as, ImplicitAs, loaded [concrete = constants.%ImplicitAs.generic]
// CHECK:STDOUT:   %Core.import_ref.4c0: @ImplicitAs.WithSelf.%ImplicitAs.assoc_type (%ImplicitAs.assoc_type.07d) = import_ref Core//prelude/parts/as, loc{{\d+_\d+}}, loaded [symbolic = @ImplicitAs.WithSelf.%assoc0 (constants.%assoc0.7a4)]
// CHECK:STDOUT:   %Core.Convert: @ImplicitAs.WithSelf.%ImplicitAs.WithSelf.Convert.type (%ImplicitAs.WithSelf.Convert.type.fdd) = import_ref Core//prelude/parts/as, Convert, loaded [symbolic = @ImplicitAs.WithSelf.%ImplicitAs.WithSelf.Convert (constants.%ImplicitAs.WithSelf.Convert.199)]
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
// CHECK:STDOUT:     %T.patt.loc3_14.1: %pattern_type.900 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc3_14.2 (constants.%T.patt.081)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %.loc3_16.1: type = splice_block %.loc3_16.2 [concrete = type] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %.loc3_16.2: type = type_literal type [concrete = type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc3_14.2: type = symbolic_binding T, 0 [symbolic = %T.loc3_14.1 (constants.%T.67d)]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Y.decl: type = interface_decl @Y [concrete = constants.%Y.type] {} {}
// CHECK:STDOUT:   %C.decl: type = class_decl @C [concrete = constants.%C] {} {}
// CHECK:STDOUT:   impl_decl @T.as.Z.impl.d10 [concrete] {
// CHECK:STDOUT:     %T.patt.loc10_15.1: %pattern_type.900 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc10_15.2 (constants.%T.patt.081)]
// CHECK:STDOUT:     %S.patt.loc10_24.1: %pattern_type.900 = symbolic_binding_pattern S, 1 [symbolic = %S.patt.loc10_24.2 (constants.%S.patt)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %T.ref: type = name_ref T, %T.loc10_15.1 [symbolic = %T.loc10_15.2 (constants.%T.67d)]
// CHECK:STDOUT:     %Z.ref: %Z.type.c39 = name_ref Z, file.%Z.decl [concrete = constants.%Z.generic]
// CHECK:STDOUT:     %S.ref: type = name_ref S, %S.loc10_24.1 [symbolic = %S.loc10_24.2 (constants.%S)]
// CHECK:STDOUT:     %Z.type.loc10_40.1: type = facet_type <@Z, @Z(constants.%S)> [symbolic = %Z.type.loc10_40.2 (constants.%Z.type.830)]
// CHECK:STDOUT:     %.Self.frozen.impl_decl.loc10_42.1: @T.as.Z.impl.d10.%Z.type.loc10_40.2 (%Z.type.830) = symbolic_binding .Self [symbolic = %.Self.frozen.impl_decl.loc10_42.2 (constants.%.Self.frozen.impl_decl.d97)]
// CHECK:STDOUT:     %base_facet_type = requirement_base_facet_type %Z.type.loc10_40.1 [concrete]
// CHECK:STDOUT:     %.Self.ref: %Z.type.830 = name_ref .Self, %.Self.frozen.impl_decl.loc10_42.1 [symbolic = constants.%.Self.frozen.impl_decl.d97]
// CHECK:STDOUT:     %.Self.as_type: type = facet_access_type %.Self.ref [symbolic = constants.%.Self.frozen.impl_decl.as_type.60d]
// CHECK:STDOUT:     %.loc10_48.1: type = converted %.Self.ref, %.Self.as_type [symbolic = constants.%.Self.frozen.impl_decl.as_type.60d]
// CHECK:STDOUT:     %.loc10_48.2: %Z.assoc_type.f08 = specific_constant @X.%assoc0, @Z.WithSelf(constants.%S, constants.%.Self.frozen.impl_decl.d97) [symbolic = constants.%assoc0.f21]
// CHECK:STDOUT:     %X.ref: %Z.assoc_type.f08 = name_ref X, %.loc10_48.2 [symbolic = constants.%assoc0.f21]
// CHECK:STDOUT:     %rewrite.elem0.loc10_48.1: type = rewrite_target constants.%.Self.frozen.impl_decl.d97, @Z, @Z(constants.%S), element0 [symbolic = constants.%rewrite.elem0.472]
// CHECK:STDOUT:     %.loc10_54.1: %empty_tuple.type = tuple_literal () [concrete = constants.%empty_tuple]
// CHECK:STDOUT:     %.loc10_54.2: type = converted %.loc10_54.1, constants.%empty_tuple.type [concrete = constants.%empty_tuple.type]
// CHECK:STDOUT:     %rewrite.loc10_51.1 = requirement_rewrite %rewrite.elem0.loc10_48.1, %.loc10_54.2 [concrete]
// CHECK:STDOUT:     %rewrite.elem0.loc10_48.2: type = rewrite_target constants.%.Self.e8b, @Z, @Z(constants.%S), element0 [symbolic = constants.%rewrite.elem0.449]
// CHECK:STDOUT:     %rewrite.loc10_51.2 = requirement_rewrite %rewrite.elem0.loc10_48.2, %.loc10_54.2 [concrete]
// CHECK:STDOUT:     %.loc10_42: type = where_expr [symbolic = %Z_where.type (constants.%Z_where.type.1a4)] {
// CHECK:STDOUT:       %base_facet_type = requirement_base_facet_type %Z.type.loc10_40.1 [concrete]
// CHECK:STDOUT:       %rewrite.loc10_51.2 = requirement_rewrite %rewrite.elem0.loc10_48.2, %.loc10_54.2 [concrete]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %.loc10_17.1: type = splice_block %.loc10_17.2 [concrete = type] {
// CHECK:STDOUT:       %.Self.frozen.loc10_15: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %.loc10_17.2: type = type_literal type [concrete = type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc10_15.1: type = symbolic_binding T, 0 [symbolic = %T.loc10_15.2 (constants.%T.67d)]
// CHECK:STDOUT:     %.loc10_26.1: type = splice_block %.loc10_26.2 [concrete = type] {
// CHECK:STDOUT:       %.Self.frozen.loc10_24: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %.loc10_26.2: type = type_literal type [concrete = type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %S.loc10_24.1: type = symbolic_binding S, 1 [symbolic = %S.loc10_24.2 (constants.%S)]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc10: <witness> = impl_self_witness @T.as.Z.impl.d10.%T.ref, @Z, @Z(constants.%S) [symbolic = @T.as.Z.impl.d10.%.loc10_56 (constants.%.a4f)]
// CHECK:STDOUT:   impl_decl @T.as.Z.impl.484 [concrete] {
// CHECK:STDOUT:     %T.patt.loc12_15.1: %pattern_type.900 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc12_15.2 (constants.%T.patt.081)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %T.ref.loc12_23: type = name_ref T, %T.loc12_15.1 [symbolic = %T.loc12_15.2 (constants.%T.67d)]
// CHECK:STDOUT:     %Z.ref: %Z.type.c39 = name_ref Z, file.%Z.decl [concrete = constants.%Z.generic]
// CHECK:STDOUT:     %C.ref: type = name_ref C, file.%C.decl [concrete = constants.%C]
// CHECK:STDOUT:     %Z.type: type = facet_type <@Z, @Z(constants.%C)> [concrete = constants.%Z.type.cfd]
// CHECK:STDOUT:     %.Self.frozen.impl_decl: %Z.type.cfd = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.impl_decl.9e6]
// CHECK:STDOUT:     %base_facet_type = requirement_base_facet_type %Z.type [concrete]
// CHECK:STDOUT:     %.Self.ref: %Z.type.cfd = name_ref .Self, %.Self.frozen.impl_decl [symbolic_self = constants.%.Self.frozen.impl_decl.9e6]
// CHECK:STDOUT:     %.Self.as_type: type = facet_access_type %.Self.ref [symbolic_self = constants.%.Self.frozen.impl_decl.as_type.45e]
// CHECK:STDOUT:     %.loc12_39.1: type = converted %.Self.ref, %.Self.as_type [symbolic_self = constants.%.Self.frozen.impl_decl.as_type.45e]
// CHECK:STDOUT:     %.loc12_39.2: %Z.assoc_type.714 = specific_constant @X.%assoc0, @Z.WithSelf(constants.%C, constants.%.Self.frozen.impl_decl.9e6) [concrete = constants.%assoc0.fd2]
// CHECK:STDOUT:     %X.ref: %Z.assoc_type.714 = name_ref X, %.loc12_39.2 [concrete = constants.%assoc0.fd2]
// CHECK:STDOUT:     %rewrite.elem0.loc12_39.1: type = rewrite_target constants.%.Self.frozen.impl_decl.9e6, @Z, @Z(constants.%C), element0 [symbolic_self = constants.%rewrite.elem0.f59]
// CHECK:STDOUT:     %T.ref.loc12_44: type = name_ref T, %T.loc12_15.1 [symbolic = constants.%T.67d]
// CHECK:STDOUT:     %rewrite.loc12_42.1 = requirement_rewrite %rewrite.elem0.loc12_39.1, %T.ref.loc12_44 [concrete]
// CHECK:STDOUT:     %rewrite.elem0.loc12_39.2: type = rewrite_target constants.%.Self.419, @Z, @Z(constants.%C), element0 [symbolic_self = constants.%rewrite.elem0.819]
// CHECK:STDOUT:     %rewrite.loc12_42.2 = requirement_rewrite %rewrite.elem0.loc12_39.2, %T.ref.loc12_44 [concrete]
// CHECK:STDOUT:     %.loc12_33: type = where_expr [symbolic = %Z_where.type (constants.%Z_where.type.3ca)] {
// CHECK:STDOUT:       %base_facet_type = requirement_base_facet_type %Z.type [concrete]
// CHECK:STDOUT:       %rewrite.loc12_42.2 = requirement_rewrite %rewrite.elem0.loc12_39.2, %T.ref.loc12_44 [concrete]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %.loc12_17.1: type = splice_block %.loc12_17.2 [concrete = type] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %.loc12_17.2: type = type_literal type [concrete = type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc12_15.1: type = symbolic_binding T, 0 [symbolic = %T.loc12_15.2 (constants.%T.67d)]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc12: <witness> = impl_self_witness @T.as.Z.impl.484.%T.ref.loc12_23, @Z, @Z(constants.%C) [symbolic = @T.as.Z.impl.484.%.loc12_46 (constants.%.797)]
// CHECK:STDOUT:   %F.decl: %F.type = fn_decl @F [concrete = constants.%F] {
// CHECK:STDOUT:     %T.patt.loc14_15.1: %pattern_type.da4 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc14_15.2 (constants.%T.patt.286)]
// CHECK:STDOUT:     %t.param_patt.loc14_24.1: @F.%pattern_type.loc14 (%pattern_type.801) = value_param_pattern [symbolic = %t.param_patt.loc14_24.2 (constants.%t.param_patt)]
// CHECK:STDOUT:     %t.patt.loc14_24.1: @F.%pattern_type.loc14 (%pattern_type.801) = wrapper_binding_pattern t, %t.param_patt.loc14_24.1 [symbolic = %t.patt.loc14_24.2 (constants.%t.patt)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %.loc14_20: type = splice_block %Z.type [concrete = constants.%Z.type.cfd] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %Z.ref: %Z.type.c39 = name_ref Z, file.%Z.decl [concrete = constants.%Z.generic]
// CHECK:STDOUT:       %C.ref: type = name_ref C, file.%C.decl [concrete = constants.%C]
// CHECK:STDOUT:       %Z.type: type = facet_type <@Z, @Z(constants.%C)> [concrete = constants.%Z.type.cfd]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc14_15.2: %Z.type.cfd = symbolic_binding T, 0 [symbolic = %T.loc14_15.1 (constants.%T.f74)]
// CHECK:STDOUT:     %t.param: @F.%T.as_type.loc14_26.1 (%T.as_type) = value_param call_param0
// CHECK:STDOUT:     %.loc14_26.1: type = splice_block %.loc14_26.2 [symbolic = %T.as_type.loc14_26.1 (constants.%T.as_type)] {
// CHECK:STDOUT:       %T.ref.loc14: %Z.type.cfd = name_ref T, %T.loc14_15.2 [symbolic = %T.loc14_15.1 (constants.%T.f74)]
// CHECK:STDOUT:       %T.as_type.loc14_26.2: type = facet_access_type %T.ref.loc14 [symbolic = %T.as_type.loc14_26.1 (constants.%T.as_type)]
// CHECK:STDOUT:       %.loc14_26.2: type = converted %T.ref.loc14, %T.as_type.loc14_26.2 [symbolic = %T.as_type.loc14_26.1 (constants.%T.as_type)]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %t: @F.%T.as_type.loc14_26.1 (%T.as_type) = wrapper_binding t, %t.param
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic interface @Z(%T.loc3_14.2: type) {
// CHECK:STDOUT:   %T.patt.loc3_14.2: %pattern_type.900 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc3_14.2 (constants.%T.patt.081)]
// CHECK:STDOUT:   %T.loc3_14.1: type = symbolic_binding T, 0 [symbolic = %T.loc3_14.1 (constants.%T.67d)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Z.type: type = facet_type <@Z, @Z(%T.loc3_14.1)> [symbolic = %Z.type (constants.%Z.type.b04)]
// CHECK:STDOUT:   %Self.loc3_22.2: @Z.%Z.type (%Z.type.b04) = symbolic_binding Self, 1 [symbolic = %Self.loc3_22.2 (constants.%Self.595)]
// CHECK:STDOUT:
// CHECK:STDOUT:   interface {
// CHECK:STDOUT:     %Self.loc3_22.1: @Z.%Z.type (%Z.type.b04) = symbolic_binding Self, 1 [symbolic = %Self.loc3_22.2 (constants.%Self.595)]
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
// CHECK:STDOUT:   %Self: %Y.type = symbolic_binding Self, 0 [symbolic = constants.%Self.960]
// CHECK:STDOUT:   %Y.WithSelf.decl = interface_with_self_decl @Y [concrete]
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   .Self = %Self
// CHECK:STDOUT:   witness = ()
// CHECK:STDOUT:
// CHECK:STDOUT: !requires:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic impl @T.as.Z.impl.d10(%T.loc10_15.1: type, %S.loc10_24.1: type) {
// CHECK:STDOUT:   %T.patt.loc10_15.2: %pattern_type.900 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc10_15.2 (constants.%T.patt.081)]
// CHECK:STDOUT:   %T.loc10_15.2: type = symbolic_binding T, 0 [symbolic = %T.loc10_15.2 (constants.%T.67d)]
// CHECK:STDOUT:   %S.patt.loc10_24.2: %pattern_type.900 = symbolic_binding_pattern S, 1 [symbolic = %S.patt.loc10_24.2 (constants.%S.patt)]
// CHECK:STDOUT:   %S.loc10_24.2: type = symbolic_binding S, 1 [symbolic = %S.loc10_24.2 (constants.%S)]
// CHECK:STDOUT:   %Z.type.loc10_40.2: type = facet_type <@Z, @Z(%S.loc10_24.2)> [symbolic = %Z.type.loc10_40.2 (constants.%Z.type.830)]
// CHECK:STDOUT:   %.Self.frozen.impl_decl.loc10_42.2: @T.as.Z.impl.d10.%Z.type.loc10_40.2 (%Z.type.830) = symbolic_binding .Self [symbolic = %.Self.frozen.impl_decl.loc10_42.2 (constants.%.Self.frozen.impl_decl.d97)]
// CHECK:STDOUT:   %.Self: @T.as.Z.impl.d10.%Z.type.loc10_40.2 (%Z.type.830) = symbolic_binding .Self [symbolic = %.Self (constants.%.Self.e8b)]
// CHECK:STDOUT:   %rewrite.elem0.loc10_42: type = rewrite_target %.Self, @Z, @Z(%S.loc10_24.2), element0 [symbolic = %rewrite.elem0.loc10_42 (constants.%rewrite.elem0.449)]
// CHECK:STDOUT:   %Z_where.type: type = facet_type <@Z, @Z(%S.loc10_24.2) where %rewrite.elem0.loc10_42 = constants.%empty_tuple.type> [symbolic = %Z_where.type (constants.%Z_where.type.1a4)]
// CHECK:STDOUT:   %.loc10_56: <witness> = impl_self_witness %T.loc10_15.2, @Z, @Z(%S.loc10_24.2) [symbolic = %.loc10_56 (constants.%.a4f)]
// CHECK:STDOUT:   %Z.impl_witness.loc10_56.2: <witness> = impl_witness %Z.impl_witness_table, @T.as.Z.impl.d10(%T.loc10_15.2, %S.loc10_24.2) [symbolic = %Z.impl_witness.loc10_56.2 (constants.%Z.impl_witness.774)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete: <witness> = require_complete_type %Z.type.loc10_40.2 [symbolic = %require_complete (constants.%require_complete.990)]
// CHECK:STDOUT:
// CHECK:STDOUT:   impl: %T.ref as %Z.type.loc10_40.1 {
// CHECK:STDOUT:     %Z.impl_witness_table = impl_witness_table (%impl_witness_assoc_constant), @T.as.Z.impl.d10 [concrete]
// CHECK:STDOUT:     %Z.impl_witness.loc10_56.1: <witness> = impl_witness %Z.impl_witness_table, @T.as.Z.impl.d10(constants.%T.67d, constants.%S) [symbolic = %Z.impl_witness.loc10_56.2 (constants.%Z.impl_witness.774)]
// CHECK:STDOUT:     %impl_witness_assoc_constant: type = impl_witness_assoc_constant constants.%empty_tuple.type [concrete = constants.%empty_tuple.type]
// CHECK:STDOUT:
// CHECK:STDOUT:   !members:
// CHECK:STDOUT:     extend %Z.type.loc10_40.1
// CHECK:STDOUT:     witness = %Z.impl_witness.loc10_56.1
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic impl @T.as.Z.impl.484(%T.loc12_15.1: type) {
// CHECK:STDOUT:   %T.patt.loc12_15.2: %pattern_type.900 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc12_15.2 (constants.%T.patt.081)]
// CHECK:STDOUT:   %T.loc12_15.2: type = symbolic_binding T, 0 [symbolic = %T.loc12_15.2 (constants.%T.67d)]
// CHECK:STDOUT:   %Z_where.type: type = facet_type <@Z, @Z(constants.%C) where constants.%rewrite.elem0.819 = %T.loc12_15.2> [symbolic = %Z_where.type (constants.%Z_where.type.3ca)]
// CHECK:STDOUT:   %.loc12_46: <witness> = impl_self_witness %T.loc12_15.2, @Z, @Z(constants.%C) [symbolic = %.loc12_46 (constants.%.797)]
// CHECK:STDOUT:   %Z.impl_witness.loc12_46.2: <witness> = impl_witness %Z.impl_witness_table, @T.as.Z.impl.484(%T.loc12_15.2) [symbolic = %Z.impl_witness.loc12_46.2 (constants.%Z.impl_witness.0d5)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:
// CHECK:STDOUT:   impl: %T.ref.loc12_23 as %Z.type {
// CHECK:STDOUT:     %Z.impl_witness_table = impl_witness_table (%impl_witness_assoc_constant), @T.as.Z.impl.484 [concrete]
// CHECK:STDOUT:     %Z.impl_witness.loc12_46.1: <witness> = impl_witness %Z.impl_witness_table, @T.as.Z.impl.484(constants.%T.67d) [symbolic = %Z.impl_witness.loc12_46.2 (constants.%Z.impl_witness.0d5)]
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
// CHECK:STDOUT: generic fn @F(%T.loc14_15.2: %Z.type.cfd) {
// CHECK:STDOUT:   %T.patt.loc14_15.2: %pattern_type.da4 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc14_15.2 (constants.%T.patt.286)]
// CHECK:STDOUT:   %T.loc14_15.1: %Z.type.cfd = symbolic_binding T, 0 [symbolic = %T.loc14_15.1 (constants.%T.f74)]
// CHECK:STDOUT:   %T.as_type.loc14_26.1: type = facet_access_type %T.loc14_15.1 [symbolic = %T.as_type.loc14_26.1 (constants.%T.as_type)]
// CHECK:STDOUT:   %pattern_type.loc14: type = pattern_type %T.as_type.loc14_26.1 [symbolic = %pattern_type.loc14 (constants.%pattern_type.801)]
// CHECK:STDOUT:   %t.param_patt.loc14_24.2: @F.%pattern_type.loc14 (%pattern_type.801) = value_param_pattern [symbolic = %t.param_patt.loc14_24.2 (constants.%t.param_patt)]
// CHECK:STDOUT:   %t.patt.loc14_24.2: @F.%pattern_type.loc14 (%pattern_type.801) = wrapper_binding_pattern t, %t.param_patt.loc14_24.2 [symbolic = %t.patt.loc14_24.2 (constants.%t.patt)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc14: <witness> = require_complete_type %T.as_type.loc14_26.1 [symbolic = %require_complete.loc14 (constants.%require_complete.d18)]
// CHECK:STDOUT:   %Z.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc14_15.1, @Z, @Z(constants.%C) [symbolic = %Z.lookup_impl_witness (constants.%Z.lookup_impl_witness)]
// CHECK:STDOUT:   %impl.elem0.loc23_18.2: type = impl_witness_access %Z.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc23_18.2 (constants.%impl.elem0)]
// CHECK:STDOUT:   %require_complete.loc23_18: <witness> = require_complete_type %impl.elem0.loc23_18.2 [symbolic = %require_complete.loc23_18 (constants.%require_complete.f3f)]
// CHECK:STDOUT:   %pattern_type.loc23: type = pattern_type %impl.elem0.loc23_18.2 [symbolic = %pattern_type.loc23 (constants.%pattern_type.bf5)]
// CHECK:STDOUT:   %a.patt.loc23_15.2: @F.%pattern_type.loc23 (%pattern_type.bf5) = value_binding_pattern a [symbolic = %a.patt.loc23_15.2 (constants.%a.patt)]
// CHECK:STDOUT:   %ImplicitAs.type.loc23_23.2: type = facet_type <@ImplicitAs, @ImplicitAs(%impl.elem0.loc23_18.2)> [symbolic = %ImplicitAs.type.loc23_23.2 (constants.%ImplicitAs.type.8bf)]
// CHECK:STDOUT:   %require_complete.loc23_23: <witness> = require_complete_type %ImplicitAs.type.loc23_23.2 [symbolic = %require_complete.loc23_23 (constants.%require_complete.2f7)]
// CHECK:STDOUT:   %ImplicitAs.assoc_type: type = assoc_entity_type @ImplicitAs, @ImplicitAs(%impl.elem0.loc23_18.2) [symbolic = %ImplicitAs.assoc_type (constants.%ImplicitAs.assoc_type.c1f)]
// CHECK:STDOUT:   %assoc0: @F.%ImplicitAs.assoc_type (%ImplicitAs.assoc_type.c1f) = assoc_entity element0, imports.%Core.Convert [symbolic = %assoc0 (constants.%assoc0.a94)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%t.param: @F.%T.as_type.loc14_26.1 (%T.as_type)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %t.ref: @F.%T.as_type.loc14_26.1 (%T.as_type) = name_ref t, %t
// CHECK:STDOUT:     %ImplicitAs.type.loc23_23.1: type = facet_type <@ImplicitAs, @ImplicitAs(constants.%impl.elem0)> [symbolic = %ImplicitAs.type.loc23_23.2 (constants.%ImplicitAs.type.8bf)]
// CHECK:STDOUT:     %.loc23_23.1: @F.%ImplicitAs.assoc_type (%ImplicitAs.assoc_type.c1f) = specific_constant imports.%Core.import_ref.4c0, @ImplicitAs.WithSelf(constants.%impl.elem0, constants.%Self.83e) [symbolic = %assoc0 (constants.%assoc0.a94)]
// CHECK:STDOUT:     %Convert.ref: @F.%ImplicitAs.assoc_type (%ImplicitAs.assoc_type.c1f) = name_ref Convert, %.loc23_23.1 [symbolic = %assoc0 (constants.%assoc0.a94)]
// CHECK:STDOUT:     %.loc23_23.2: @F.%impl.elem0.loc23_18.2 (%impl.elem0) = converted %t.ref, <error> [concrete = <error>]
// CHECK:STDOUT:     %.loc23_18.1: type = splice_block %impl.elem0.loc23_18.1 [symbolic = %impl.elem0.loc23_18.2 (constants.%impl.elem0)] {
// CHECK:STDOUT:       %T.ref.loc23: %Z.type.cfd = name_ref T, %T.loc14_15.2 [symbolic = %T.loc14_15.1 (constants.%T.f74)]
// CHECK:STDOUT:       %T.as_type.loc23: type = facet_access_type %T.ref.loc23 [symbolic = %T.as_type.loc14_26.1 (constants.%T.as_type)]
// CHECK:STDOUT:       %.loc23_18.2: type = converted %T.ref.loc23, %T.as_type.loc23 [symbolic = %T.as_type.loc14_26.1 (constants.%T.as_type)]
// CHECK:STDOUT:       %.loc23_18.3: %Z.assoc_type.714 = specific_constant @X.%assoc0, @Z.WithSelf(constants.%C, constants.%T.f74) [concrete = constants.%assoc0.fd2]
// CHECK:STDOUT:       %X.ref: %Z.assoc_type.714 = name_ref X, %.loc23_18.3 [concrete = constants.%assoc0.fd2]
// CHECK:STDOUT:       %impl.elem0.loc23_18.1: type = impl_witness_access constants.%Z.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc23_18.2 (constants.%impl.elem0)]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %a: @F.%impl.elem0.loc23_18.2 (%impl.elem0) = wrapper_binding a, <error> [concrete = <error>]
// CHECK:STDOUT:     name_binding_decl {
// CHECK:STDOUT:       %a.patt.loc23_15.1: @F.%pattern_type.loc23 (%pattern_type.bf5) = value_binding_pattern a [symbolic = %a.patt.loc23_15.2 (constants.%a.patt)]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     return
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z(constants.%T.67d) {
// CHECK:STDOUT:   %T.patt.loc3_14.2 => constants.%T.patt.081
// CHECK:STDOUT:   %T.loc3_14.1 => constants.%T.67d
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z.WithSelf(constants.%T.67d, constants.%Self.595) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Y.WithSelf(constants.%Self.960) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z(constants.%S) {
// CHECK:STDOUT:   %T.patt.loc3_14.2 => constants.%T.patt.081
// CHECK:STDOUT:   %T.loc3_14.1 => constants.%S
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Z.type => constants.%Z.type.830
// CHECK:STDOUT:   %Self.loc3_22.2 => constants.%Self.8b4
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z.WithSelf(constants.%S, constants.%Self.595) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T => constants.%S
// CHECK:STDOUT:   %Z.assoc_type => constants.%Z.assoc_type.f08
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.f21
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z.WithSelf(constants.%S, constants.%.Self.frozen.impl_decl.d97) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T => constants.%S
// CHECK:STDOUT:   %Z.assoc_type => constants.%Z.assoc_type.f08
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.f21
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @T.as.Z.impl.d10(constants.%T.67d, constants.%S) {
// CHECK:STDOUT:   %T.patt.loc10_15.2 => constants.%T.patt.081
// CHECK:STDOUT:   %T.loc10_15.2 => constants.%T.67d
// CHECK:STDOUT:   %S.patt.loc10_24.2 => constants.%S.patt
// CHECK:STDOUT:   %S.loc10_24.2 => constants.%S
// CHECK:STDOUT:   %Z.type.loc10_40.2 => constants.%Z.type.830
// CHECK:STDOUT:   %.Self.frozen.impl_decl.loc10_42.2 => constants.%.Self.frozen.impl_decl.d97
// CHECK:STDOUT:   %.Self => constants.%.Self.e8b
// CHECK:STDOUT:   %rewrite.elem0.loc10_42 => constants.%rewrite.elem0.449
// CHECK:STDOUT:   %Z_where.type => constants.%Z_where.type.1a4
// CHECK:STDOUT:   %.loc10_56 => constants.%.a4f
// CHECK:STDOUT:   %Z.impl_witness.loc10_56.2 => constants.%Z.impl_witness.774
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z.WithSelf(constants.%S, constants.%Z.facet.fcb) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T => constants.%S
// CHECK:STDOUT:   %Z.assoc_type => constants.%Z.assoc_type.f08
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.f21
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z(constants.%C) {
// CHECK:STDOUT:   %T.patt.loc3_14.2 => constants.%T.patt.081
// CHECK:STDOUT:   %T.loc3_14.1 => constants.%C
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Z.type => constants.%Z.type.cfd
// CHECK:STDOUT:   %Self.loc3_22.2 => constants.%Self.b40
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z.WithSelf(constants.%C, constants.%Self.595) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T => constants.%C
// CHECK:STDOUT:   %Z.assoc_type => constants.%Z.assoc_type.714
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.fd2
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z.WithSelf(constants.%C, constants.%.Self.frozen.impl_decl.9e6) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T => constants.%C
// CHECK:STDOUT:   %Z.assoc_type => constants.%Z.assoc_type.714
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.fd2
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @T.as.Z.impl.484(constants.%T.67d) {
// CHECK:STDOUT:   %T.patt.loc12_15.2 => constants.%T.patt.081
// CHECK:STDOUT:   %T.loc12_15.2 => constants.%T.67d
// CHECK:STDOUT:   %Z_where.type => constants.%Z_where.type.3ca
// CHECK:STDOUT:   %.loc12_46 => constants.%.797
// CHECK:STDOUT:   %Z.impl_witness.loc12_46.2 => constants.%Z.impl_witness.0d5
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z.WithSelf(constants.%C, constants.%Z.facet.b89) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T => constants.%C
// CHECK:STDOUT:   %Z.assoc_type => constants.%Z.assoc_type.714
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.fd2
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @F(constants.%T.f74) {
// CHECK:STDOUT:   %T.patt.loc14_15.2 => constants.%T.patt.286
// CHECK:STDOUT:   %T.loc14_15.1 => constants.%T.f74
// CHECK:STDOUT:   %T.as_type.loc14_26.1 => constants.%T.as_type
// CHECK:STDOUT:   %pattern_type.loc14 => constants.%pattern_type.801
// CHECK:STDOUT:   %t.param_patt.loc14_24.2 => constants.%t.param_patt
// CHECK:STDOUT:   %t.patt.loc14_24.2 => constants.%t.patt
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z.WithSelf(constants.%C, constants.%T.f74) {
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
// CHECK:STDOUT:   %Self.ecf: %Ptr.type = symbolic_binding Self, 0 [symbolic]
// CHECK:STDOUT:   %Ptr.assoc_type: type = assoc_entity_type @Ptr [concrete]
// CHECK:STDOUT:   %assoc0.b1a: %Ptr.assoc_type = assoc_entity element0, @Ptr.WithSelf.%Type [concrete]
// CHECK:STDOUT:   %.Self.frozen: type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.900: type = pattern_type type [concrete]
// CHECK:STDOUT:   %U.patt.081: %pattern_type.900 = symbolic_binding_pattern U, 0 [symbolic]
// CHECK:STDOUT:   %U.67d: type = symbolic_binding U, 0 [symbolic]
// CHECK:STDOUT:   %.Self.frozen.impl_decl: %Ptr.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %.Self.frozen.impl_decl.as_type: type = facet_access_type %.Self.frozen.impl_decl [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.e77: type = rewrite_target %.Self.frozen.impl_decl, @Ptr, element0 [symbolic_self]
// CHECK:STDOUT:   %ptr.e8f8f9.1: type = ptr_type %U.67d [symbolic]
// CHECK:STDOUT:   %.Self: %Ptr.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.d72: type = rewrite_target %.Self, @Ptr, element0 [symbolic_self]
// CHECK:STDOUT:   %Ptr_where.type.aa12d1.1: type = facet_type <@Ptr where %rewrite.elem0.d72 = %ptr.e8f8f9.1> [symbolic]
// CHECK:STDOUT:   %.f8fe26.1: <witness> = impl_self_witness %U.67d, @Ptr [symbolic]
// CHECK:STDOUT:   %Ptr.impl_witness.bc74bd.1: <witness> = impl_witness @U.as.Ptr.impl.%Ptr.impl_witness_table, @U.as.Ptr.impl(%U.67d) [symbolic]
// CHECK:STDOUT:   %Ptr.facet.e7eae7.1: %Ptr.type = facet_value %U.67d, (%Ptr.impl_witness.bc74bd.1) [symbolic]
// CHECK:STDOUT:   %T.patt.081: %pattern_type.900 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.67d: type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %pattern_type.51d: type = pattern_type %T.67d [symbolic]
// CHECK:STDOUT:   %t.patt: %pattern_type.51d = ref_binding_pattern t [symbolic]
// CHECK:STDOUT:   %t.param_patt: %pattern_type.51d = var_param_pattern %t.patt [symbolic]
// CHECK:STDOUT:   %ptr.e8f8f9.2: type = ptr_type %T.67d [symbolic]
// CHECK:STDOUT:   %Ptr_where.type.aa12d1.2: type = facet_type <@Ptr where %rewrite.elem0.d72 = %ptr.e8f8f9.2> [symbolic]
// CHECK:STDOUT:   %.f8fe26.2: <witness> = impl_self_witness %T.67d, @Ptr [symbolic]
// CHECK:STDOUT:   %Ptr.impl_witness.bc74bd.2: <witness> = impl_witness @U.as.Ptr.impl.%Ptr.impl_witness_table, @U.as.Ptr.impl(%T.67d) [symbolic]
// CHECK:STDOUT:   %Ptr.facet.e7eae7.2: %Ptr.type = facet_value %T.67d, (%Ptr.impl_witness.bc74bd.2) [symbolic]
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
// CHECK:STDOUT:   %Copy.WithSelf.Op.type.372: type = fn_type @Copy.WithSelf.Op, @Copy.WithSelf(%Copy.facet) [symbolic]
// CHECK:STDOUT:   %.471: type = fn_type_with_self_type %Copy.WithSelf.Op.type.372, %Copy.facet [symbolic]
// CHECK:STDOUT:   %impl.elem0.b9f: %.471 = impl_witness_access %Copy.lookup_impl_witness.1da, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.bbc: <specific function> = specific_impl_function %impl.elem0.b9f, @Copy.WithSelf.Op(%Copy.facet) [symbolic]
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
// CHECK:STDOUT:     %U.patt.loc7_21.1: %pattern_type.900 = symbolic_binding_pattern U, 0 [symbolic = %U.patt.loc7_21.2 (constants.%U.patt.081)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %U.ref.loc7_29: type = name_ref U, %U.loc7_21.1 [symbolic = %U.loc7_21.2 (constants.%U.67d)]
// CHECK:STDOUT:     %Ptr.ref: type = name_ref Ptr, file.%Ptr.decl [concrete = constants.%Ptr.type]
// CHECK:STDOUT:     %.Self.frozen.impl_decl: %Ptr.type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.impl_decl]
// CHECK:STDOUT:     %base_facet_type = requirement_base_facet_type %Ptr.ref [concrete]
// CHECK:STDOUT:     %.Self.ref: %Ptr.type = name_ref .Self, %.Self.frozen.impl_decl [symbolic_self = constants.%.Self.frozen.impl_decl]
// CHECK:STDOUT:     %.Self.as_type: type = facet_access_type %.Self.ref [symbolic_self = constants.%.Self.frozen.impl_decl.as_type]
// CHECK:STDOUT:     %.loc7_44: type = converted %.Self.ref, %.Self.as_type [symbolic_self = constants.%.Self.frozen.impl_decl.as_type]
// CHECK:STDOUT:     %Type.ref: %Ptr.assoc_type = name_ref Type, @Type.%assoc0 [concrete = constants.%assoc0.b1a]
// CHECK:STDOUT:     %rewrite.elem0.loc7_44.1: type = rewrite_target constants.%.Self.frozen.impl_decl, @Ptr, element0 [symbolic_self = constants.%rewrite.elem0.e77]
// CHECK:STDOUT:     %U.ref.loc7_52: type = name_ref U, %U.loc7_21.1 [symbolic = constants.%U.67d]
// CHECK:STDOUT:     %ptr.loc7_53: type = ptr_type %U.ref.loc7_52 [symbolic = constants.%ptr.e8f8f9.1]
// CHECK:STDOUT:     %rewrite.loc7_50.1 = requirement_rewrite %rewrite.elem0.loc7_44.1, %ptr.loc7_53 [concrete]
// CHECK:STDOUT:     %rewrite.elem0.loc7_44.2: type = rewrite_target constants.%.Self, @Ptr, element0 [symbolic_self = constants.%rewrite.elem0.d72]
// CHECK:STDOUT:     %rewrite.loc7_50.2 = requirement_rewrite %rewrite.elem0.loc7_44.2, %ptr.loc7_53 [concrete]
// CHECK:STDOUT:     %.loc7_38: type = where_expr [symbolic = %Ptr_where.type (constants.%Ptr_where.type.aa12d1.1)] {
// CHECK:STDOUT:       %base_facet_type = requirement_base_facet_type %Ptr.ref [concrete]
// CHECK:STDOUT:       %rewrite.loc7_50.2 = requirement_rewrite %rewrite.elem0.loc7_44.2, %ptr.loc7_53 [concrete]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %.loc7_23.1: type = splice_block %.loc7_23.2 [concrete = type] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %.loc7_23.2: type = type_literal type [concrete = type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %U.loc7_21.1: type = symbolic_binding U, 0 [symbolic = %U.loc7_21.2 (constants.%U.67d)]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc7: <witness> = impl_self_witness @U.as.Ptr.impl.%U.ref.loc7_29, @Ptr [symbolic = @U.as.Ptr.impl.%.loc7_55 (constants.%.f8fe26.1)]
// CHECK:STDOUT:   %F.decl: %F.type = fn_decl @F [concrete = constants.%F] {
// CHECK:STDOUT:     %T.patt.loc9_7.1: %pattern_type.900 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc9_7.2 (constants.%T.patt.081)]
// CHECK:STDOUT:     %t.patt.loc9_20.1: @F.%pattern_type.loc9_20 (%pattern_type.51d) = ref_binding_pattern t [symbolic = %t.patt.loc9_20.2 (constants.%t.patt)]
// CHECK:STDOUT:     %t.param_patt.loc9_15.1: @F.%pattern_type.loc9_20 (%pattern_type.51d) = var_param_pattern %t.patt.loc9_20.1 [symbolic = %t.param_patt.loc9_15.2 (constants.%t.param_patt)]
// CHECK:STDOUT:     %return.param_patt.loc9_29.1: @F.%pattern_type.loc9_29 (%pattern_type.4f4) = out_param_pattern [symbolic = %return.param_patt.loc9_29.2 (constants.%return.param_patt.27f)]
// CHECK:STDOUT:     %return.patt.loc9_25.1: @F.%pattern_type.loc9_29 (%pattern_type.4f4) = return_slot_pattern %return.param_patt.loc9_29.1, %impl.elem0.loc9 [symbolic = %return.patt.loc9_25.2 (constants.%return.patt.d67)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %T.ref.loc9_28: type = name_ref T, %T.loc9_7.2 [symbolic = %T.loc9_7.1 (constants.%T.67d)]
// CHECK:STDOUT:     %Ptr.ref: type = name_ref Ptr, file.%Ptr.decl [concrete = constants.%Ptr.type]
// CHECK:STDOUT:     %Type.ref: %Ptr.assoc_type = name_ref Type, @Type.%assoc0 [concrete = constants.%assoc0.b1a]
// CHECK:STDOUT:     %Ptr.facet.loc9_29.2: %Ptr.type = facet_value %T.ref.loc9_28, (constants.%Ptr.impl_witness.bc74bd.2) [symbolic = %Ptr.facet.loc9_29.1 (constants.%Ptr.facet.e7eae7.2)]
// CHECK:STDOUT:     %.loc9_29.2: %Ptr.type = converted %T.ref.loc9_28, %Ptr.facet.loc9_29.2 [symbolic = %Ptr.facet.loc9_29.1 (constants.%Ptr.facet.e7eae7.2)]
// CHECK:STDOUT:     %impl.elem0.loc9: type = impl_witness_access constants.%Ptr.impl_witness.bc74bd.2, element0 [symbolic = %ptr (constants.%ptr.e8f8f9.2)]
// CHECK:STDOUT:     %.loc9_29.3: Core.Form = init_form %impl.elem0.loc9 [symbolic = %.loc9_29.1 (constants.%.cb6)]
// CHECK:STDOUT:     %.loc9_9.1: type = splice_block %.loc9_9.2 [concrete = type] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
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
// CHECK:STDOUT:   %Self: %Ptr.type = symbolic_binding Self, 0 [symbolic = constants.%Self.ecf]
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
// CHECK:STDOUT:   %U.patt.loc7_21.2: %pattern_type.900 = symbolic_binding_pattern U, 0 [symbolic = %U.patt.loc7_21.2 (constants.%U.patt.081)]
// CHECK:STDOUT:   %U.loc7_21.2: type = symbolic_binding U, 0 [symbolic = %U.loc7_21.2 (constants.%U.67d)]
// CHECK:STDOUT:   %ptr.loc7_38: type = ptr_type %U.loc7_21.2 [symbolic = %ptr.loc7_38 (constants.%ptr.e8f8f9.1)]
// CHECK:STDOUT:   %Ptr_where.type: type = facet_type <@Ptr where constants.%rewrite.elem0.d72 = %ptr.loc7_38> [symbolic = %Ptr_where.type (constants.%Ptr_where.type.aa12d1.1)]
// CHECK:STDOUT:   %.loc7_55: <witness> = impl_self_witness %U.loc7_21.2, @Ptr [symbolic = %.loc7_55 (constants.%.f8fe26.1)]
// CHECK:STDOUT:   %Ptr.impl_witness.loc7_55.2: <witness> = impl_witness %Ptr.impl_witness_table, @U.as.Ptr.impl(%U.loc7_21.2) [symbolic = %Ptr.impl_witness.loc7_55.2 (constants.%Ptr.impl_witness.bc74bd.1)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:
// CHECK:STDOUT:   final impl: %U.ref.loc7_29 as %Ptr.ref {
// CHECK:STDOUT:     %Ptr.impl_witness_table = impl_witness_table (%impl_witness_assoc_constant), @U.as.Ptr.impl [concrete]
// CHECK:STDOUT:     %Ptr.impl_witness.loc7_55.1: <witness> = impl_witness %Ptr.impl_witness_table, @U.as.Ptr.impl(constants.%U.67d) [symbolic = %Ptr.impl_witness.loc7_55.2 (constants.%Ptr.impl_witness.bc74bd.1)]
// CHECK:STDOUT:     %impl_witness_assoc_constant: type = impl_witness_assoc_constant constants.%ptr.e8f8f9.1 [symbolic = %ptr.loc7_38 (constants.%ptr.e8f8f9.1)]
// CHECK:STDOUT:
// CHECK:STDOUT:   !members:
// CHECK:STDOUT:     extend %Ptr.ref
// CHECK:STDOUT:     witness = %Ptr.impl_witness.loc7_55.1
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @F(%T.loc9_7.2: type) {
// CHECK:STDOUT:   %T.patt.loc9_7.2: %pattern_type.900 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc9_7.2 (constants.%T.patt.081)]
// CHECK:STDOUT:   %T.loc9_7.1: type = symbolic_binding T, 0 [symbolic = %T.loc9_7.1 (constants.%T.67d)]
// CHECK:STDOUT:   %pattern_type.loc9_20: type = pattern_type %T.loc9_7.1 [symbolic = %pattern_type.loc9_20 (constants.%pattern_type.51d)]
// CHECK:STDOUT:   %t.patt.loc9_20.2: @F.%pattern_type.loc9_20 (%pattern_type.51d) = ref_binding_pattern t [symbolic = %t.patt.loc9_20.2 (constants.%t.patt)]
// CHECK:STDOUT:   %t.param_patt.loc9_15.2: @F.%pattern_type.loc9_20 (%pattern_type.51d) = var_param_pattern %t.patt.loc9_20.2 [symbolic = %t.param_patt.loc9_15.2 (constants.%t.param_patt)]
// CHECK:STDOUT:   %Ptr.impl_witness: <witness> = impl_witness @U.as.Ptr.impl.%Ptr.impl_witness_table, @U.as.Ptr.impl(%T.loc9_7.1) [symbolic = %Ptr.impl_witness (constants.%Ptr.impl_witness.bc74bd.2)]
// CHECK:STDOUT:   %Ptr.facet.loc9_29.1: %Ptr.type = facet_value %T.loc9_7.1, (%Ptr.impl_witness) [symbolic = %Ptr.facet.loc9_29.1 (constants.%Ptr.facet.e7eae7.2)]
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
// CHECK:STDOUT:   %Copy.WithSelf.Op.type: type = fn_type @Copy.WithSelf.Op, @Copy.WithSelf(%Copy.facet.loc10_10.3) [symbolic = %Copy.WithSelf.Op.type (constants.%Copy.WithSelf.Op.type.372)]
// CHECK:STDOUT:   %.loc10_10.3: type = fn_type_with_self_type %Copy.WithSelf.Op.type, %Copy.facet.loc10_10.3 [symbolic = %.loc10_10.3 (constants.%.471)]
// CHECK:STDOUT:   %impl.elem0.loc10_10.2: @F.%.loc10_10.3 (%.471) = impl_witness_access %Copy.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc10_10.2 (constants.%impl.elem0.b9f)]
// CHECK:STDOUT:   %specific_impl_fn.loc10_10.2: <specific function> = specific_impl_function %impl.elem0.loc10_10.2, @Copy.WithSelf.Op(%Copy.facet.loc10_10.3) [symbolic = %specific_impl_fn.loc10_10.2 (constants.%specific_impl_fn.bbc)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%t.param: ref @F.%T.loc9_7.1 (%T.67d)) -> out %return.param: @F.%ptr (%ptr.e8f8f9.2) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %t.ref: ref @F.%T.loc9_7.1 (%T.67d) = name_ref t, %t
// CHECK:STDOUT:     %addr: @F.%ptr (%ptr.e8f8f9.2) = addr_of %t.ref
// CHECK:STDOUT:     %impl.elem0.loc10_10.1: @F.%.loc10_10.3 (%.471) = impl_witness_access constants.%Copy.lookup_impl_witness.1da, element0 [symbolic = %impl.elem0.loc10_10.2 (constants.%impl.elem0.b9f)]
// CHECK:STDOUT:     %bound_method.loc10_10.1: <bound method> = bound_method %addr, %impl.elem0.loc10_10.1
// CHECK:STDOUT:     %Copy.facet.loc10_10.1: %Copy.type = facet_value constants.%ptr.e8f8f9.2, (constants.%Copy.lookup_impl_witness.1da) [symbolic = %Copy.facet.loc10_10.3 (constants.%Copy.facet)]
// CHECK:STDOUT:     %.loc10_10.1: %Copy.type = converted constants.%ptr.e8f8f9.2, %Copy.facet.loc10_10.1 [symbolic = %Copy.facet.loc10_10.3 (constants.%Copy.facet)]
// CHECK:STDOUT:     %Copy.facet.loc10_10.2: %Copy.type = facet_value constants.%ptr.e8f8f9.2, (constants.%Copy.lookup_impl_witness.1da) [symbolic = %Copy.facet.loc10_10.3 (constants.%Copy.facet)]
// CHECK:STDOUT:     %.loc10_10.2: %Copy.type = converted constants.%ptr.e8f8f9.2, %Copy.facet.loc10_10.2 [symbolic = %Copy.facet.loc10_10.3 (constants.%Copy.facet)]
// CHECK:STDOUT:     %specific_impl_fn.loc10_10.1: <specific function> = specific_impl_function %impl.elem0.loc10_10.1, @Copy.WithSelf.Op(constants.%Copy.facet) [symbolic = %specific_impl_fn.loc10_10.2 (constants.%specific_impl_fn.bbc)]
// CHECK:STDOUT:     %bound_method.loc10_10.2: <bound method> = bound_method %addr, %specific_impl_fn.loc10_10.1
// CHECK:STDOUT:     %Copy.WithSelf.Op.call: init @F.%ptr (%ptr.e8f8f9.2) = call %bound_method.loc10_10.2(%addr)
// CHECK:STDOUT:     return %Copy.WithSelf.Op.call
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Ptr.WithSelf(constants.%Self.ecf) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Ptr.WithSelf(constants.%.Self.frozen.impl_decl) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @U.as.Ptr.impl(constants.%U.67d) {
// CHECK:STDOUT:   %U.patt.loc7_21.2 => constants.%U.patt.081
// CHECK:STDOUT:   %U.loc7_21.2 => constants.%U.67d
// CHECK:STDOUT:   %ptr.loc7_38 => constants.%ptr.e8f8f9.1
// CHECK:STDOUT:   %Ptr_where.type => constants.%Ptr_where.type.aa12d1.1
// CHECK:STDOUT:   %.loc7_55 => constants.%.f8fe26.1
// CHECK:STDOUT:   %Ptr.impl_witness.loc7_55.2 => constants.%Ptr.impl_witness.bc74bd.1
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Ptr.WithSelf(constants.%Ptr.facet.e7eae7.1) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @U.as.Ptr.impl(constants.%T.67d) {
// CHECK:STDOUT:   %U.patt.loc7_21.2 => constants.%U.patt.081
// CHECK:STDOUT:   %U.loc7_21.2 => constants.%T.67d
// CHECK:STDOUT:   %ptr.loc7_38 => constants.%ptr.e8f8f9.2
// CHECK:STDOUT:   %Ptr_where.type => constants.%Ptr_where.type.aa12d1.2
// CHECK:STDOUT:   %.loc7_55 => constants.%.f8fe26.2
// CHECK:STDOUT:   %Ptr.impl_witness.loc7_55.2 => constants.%Ptr.impl_witness.bc74bd.2
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Ptr.WithSelf(constants.%Ptr.facet.e7eae7.2) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @F(constants.%T.67d) {
// CHECK:STDOUT:   %T.patt.loc9_7.2 => constants.%T.patt.081
// CHECK:STDOUT:   %T.loc9_7.1 => constants.%T.67d
// CHECK:STDOUT:   %pattern_type.loc9_20 => constants.%pattern_type.51d
// CHECK:STDOUT:   %t.patt.loc9_20.2 => constants.%t.patt
// CHECK:STDOUT:   %t.param_patt.loc9_15.2 => constants.%t.param_patt
// CHECK:STDOUT:   %Ptr.impl_witness => constants.%Ptr.impl_witness.bc74bd.2
// CHECK:STDOUT:   %Ptr.facet.loc9_29.1 => constants.%Ptr.facet.e7eae7.2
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
// CHECK:STDOUT:   %Self.ecf: %Ptr.type = symbolic_binding Self, 0 [symbolic]
// CHECK:STDOUT:   %Ptr.assoc_type: type = assoc_entity_type @Ptr [concrete]
// CHECK:STDOUT:   %assoc0.b1a: %Ptr.assoc_type = assoc_entity element0, @Ptr.WithSelf.%Type [concrete]
// CHECK:STDOUT:   %.Self.frozen: type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.900: type = pattern_type type [concrete]
// CHECK:STDOUT:   %U.patt.081: %pattern_type.900 = symbolic_binding_pattern U, 0 [symbolic]
// CHECK:STDOUT:   %U.67d: type = symbolic_binding U, 0 [symbolic]
// CHECK:STDOUT:   %.Self.frozen.impl_decl: %Ptr.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %.Self.frozen.impl_decl.as_type: type = facet_access_type %.Self.frozen.impl_decl [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.e77: type = rewrite_target %.Self.frozen.impl_decl, @Ptr, element0 [symbolic_self]
// CHECK:STDOUT:   %ptr.e8f8f9.1: type = ptr_type %U.67d [symbolic]
// CHECK:STDOUT:   %.Self: %Ptr.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.d72: type = rewrite_target %.Self, @Ptr, element0 [symbolic_self]
// CHECK:STDOUT:   %Ptr_where.type.aa1: type = facet_type <@Ptr where %rewrite.elem0.d72 = %ptr.e8f8f9.1> [symbolic]
// CHECK:STDOUT:   %.f8f: <witness> = impl_self_witness %U.67d, @Ptr [symbolic]
// CHECK:STDOUT:   %Ptr.impl_witness.bc7: <witness> = impl_witness @U.as.Ptr.impl.%Ptr.impl_witness_table, @U.as.Ptr.impl(%U.67d) [symbolic]
// CHECK:STDOUT:   %Ptr.facet.e7e: %Ptr.type = facet_value %U.67d, (%Ptr.impl_witness.bc7) [symbolic]
// CHECK:STDOUT:   %pattern_type.67a: type = pattern_type %Ptr.type [concrete]
// CHECK:STDOUT:   %T.patt.936: %pattern_type.67a = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.351: %Ptr.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.823: type = facet_access_type %T.351 [symbolic]
// CHECK:STDOUT:   %pattern_type.b13: type = pattern_type %T.as_type.823 [symbolic]
// CHECK:STDOUT:   %t.patt: %pattern_type.b13 = ref_binding_pattern t [symbolic]
// CHECK:STDOUT:   %t.param_patt: %pattern_type.b13 = var_param_pattern %t.patt [symbolic]
// CHECK:STDOUT:   %ptr.90a: type = ptr_type %T.as_type.823 [symbolic]
// CHECK:STDOUT:   %Ptr_where.type.672: type = facet_type <@Ptr where %rewrite.elem0.d72 = %ptr.90a> [symbolic]
// CHECK:STDOUT:   %.84e: <witness> = impl_self_witness %T.351, @Ptr [symbolic]
// CHECK:STDOUT:   %Ptr.impl_witness.295: <witness> = impl_witness @U.as.Ptr.impl.%Ptr.impl_witness_table, @U.as.Ptr.impl(%T.as_type.823) [symbolic]
// CHECK:STDOUT:   %.676: Core.Form = init_form %ptr.90a [symbolic]
// CHECK:STDOUT:   %pattern_type.ef2: type = pattern_type %ptr.90a [symbolic]
// CHECK:STDOUT:   %return.param_patt.658: %pattern_type.ef2 = out_param_pattern [symbolic]
// CHECK:STDOUT:   %return.patt.8bc: %pattern_type.ef2 = return_slot_pattern %return.param_patt.658, %ptr.90a [symbolic]
// CHECK:STDOUT:   %F.type: type = fn_type @F [concrete]
// CHECK:STDOUT:   %F: %F.type = struct_value () [concrete]
// CHECK:STDOUT:   %require_complete.8bb: <witness> = require_complete_type %T.as_type.823 [symbolic]
// CHECK:STDOUT:   %require_complete.f63: <witness> = require_complete_type %ptr.90a [symbolic]
// CHECK:STDOUT:   %Copy.type: type = facet_type <@Copy> [concrete]
// CHECK:STDOUT:   %Copy.lookup_impl_witness.aa8: <witness> = lookup_impl_witness %ptr.90a, @Copy [symbolic]
// CHECK:STDOUT:   %Copy.facet: %Copy.type = facet_value %ptr.90a, (%Copy.lookup_impl_witness.aa8) [symbolic]
// CHECK:STDOUT:   %Copy.WithSelf.Op.type.47d: type = fn_type @Copy.WithSelf.Op, @Copy.WithSelf(%Copy.facet) [symbolic]
// CHECK:STDOUT:   %.cde: type = fn_type_with_self_type %Copy.WithSelf.Op.type.47d, %Copy.facet [symbolic]
// CHECK:STDOUT:   %impl.elem0.c92: %.cde = impl_witness_access %Copy.lookup_impl_witness.aa8, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.aff: <specific function> = specific_impl_function %impl.elem0.c92, @Copy.WithSelf.Op(%Copy.facet) [symbolic]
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
// CHECK:STDOUT:     %U.patt.loc7_21.1: %pattern_type.900 = symbolic_binding_pattern U, 0 [symbolic = %U.patt.loc7_21.2 (constants.%U.patt.081)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %U.ref.loc7_29: type = name_ref U, %U.loc7_21.1 [symbolic = %U.loc7_21.2 (constants.%U.67d)]
// CHECK:STDOUT:     %Ptr.ref: type = name_ref Ptr, file.%Ptr.decl [concrete = constants.%Ptr.type]
// CHECK:STDOUT:     %.Self.frozen.impl_decl: %Ptr.type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.impl_decl]
// CHECK:STDOUT:     %base_facet_type = requirement_base_facet_type %Ptr.ref [concrete]
// CHECK:STDOUT:     %.Self.ref: %Ptr.type = name_ref .Self, %.Self.frozen.impl_decl [symbolic_self = constants.%.Self.frozen.impl_decl]
// CHECK:STDOUT:     %.Self.as_type: type = facet_access_type %.Self.ref [symbolic_self = constants.%.Self.frozen.impl_decl.as_type]
// CHECK:STDOUT:     %.loc7_44: type = converted %.Self.ref, %.Self.as_type [symbolic_self = constants.%.Self.frozen.impl_decl.as_type]
// CHECK:STDOUT:     %Type.ref: %Ptr.assoc_type = name_ref Type, @Type.%assoc0 [concrete = constants.%assoc0.b1a]
// CHECK:STDOUT:     %rewrite.elem0.loc7_44.1: type = rewrite_target constants.%.Self.frozen.impl_decl, @Ptr, element0 [symbolic_self = constants.%rewrite.elem0.e77]
// CHECK:STDOUT:     %U.ref.loc7_52: type = name_ref U, %U.loc7_21.1 [symbolic = constants.%U.67d]
// CHECK:STDOUT:     %ptr.loc7_53: type = ptr_type %U.ref.loc7_52 [symbolic = constants.%ptr.e8f8f9.1]
// CHECK:STDOUT:     %rewrite.loc7_50.1 = requirement_rewrite %rewrite.elem0.loc7_44.1, %ptr.loc7_53 [concrete]
// CHECK:STDOUT:     %rewrite.elem0.loc7_44.2: type = rewrite_target constants.%.Self, @Ptr, element0 [symbolic_self = constants.%rewrite.elem0.d72]
// CHECK:STDOUT:     %rewrite.loc7_50.2 = requirement_rewrite %rewrite.elem0.loc7_44.2, %ptr.loc7_53 [concrete]
// CHECK:STDOUT:     %.loc7_38: type = where_expr [symbolic = %Ptr_where.type (constants.%Ptr_where.type.aa1)] {
// CHECK:STDOUT:       %base_facet_type = requirement_base_facet_type %Ptr.ref [concrete]
// CHECK:STDOUT:       %rewrite.loc7_50.2 = requirement_rewrite %rewrite.elem0.loc7_44.2, %ptr.loc7_53 [concrete]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %.loc7_23.1: type = splice_block %.loc7_23.2 [concrete = type] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %.loc7_23.2: type = type_literal type [concrete = type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %U.loc7_21.1: type = symbolic_binding U, 0 [symbolic = %U.loc7_21.2 (constants.%U.67d)]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc7: <witness> = impl_self_witness @U.as.Ptr.impl.%U.ref.loc7_29, @Ptr [symbolic = @U.as.Ptr.impl.%.loc7_55 (constants.%.f8f)]
// CHECK:STDOUT:   %F.decl: %F.type = fn_decl @F [concrete = constants.%F] {
// CHECK:STDOUT:     %T.patt.loc9_7.1: %pattern_type.67a = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc9_7.2 (constants.%T.patt.936)]
// CHECK:STDOUT:     %t.patt.loc9_19.1: @F.%pattern_type.loc9_19 (%pattern_type.b13) = ref_binding_pattern t [symbolic = %t.patt.loc9_19.2 (constants.%t.patt)]
// CHECK:STDOUT:     %t.param_patt.loc9_14.1: @F.%pattern_type.loc9_19 (%pattern_type.b13) = var_param_pattern %t.patt.loc9_19.1 [symbolic = %t.param_patt.loc9_14.2 (constants.%t.param_patt)]
// CHECK:STDOUT:     %return.param_patt.loc9_28.1: @F.%pattern_type.loc9_28 (%pattern_type.ef2) = out_param_pattern [symbolic = %return.param_patt.loc9_28.2 (constants.%return.param_patt.658)]
// CHECK:STDOUT:     %return.patt.loc9_24.1: @F.%pattern_type.loc9_28 (%pattern_type.ef2) = return_slot_pattern %return.param_patt.loc9_28.1, %impl.elem0.loc9 [symbolic = %return.patt.loc9_24.2 (constants.%return.patt.8bc)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %T.ref.loc9_27: %Ptr.type = name_ref T, %T.loc9_7.2 [symbolic = %T.loc9_7.1 (constants.%T.351)]
// CHECK:STDOUT:     %T.as_type.loc9_28: type = facet_access_type %T.ref.loc9_27 [symbolic = %T.as_type.loc9_21.1 (constants.%T.as_type.823)]
// CHECK:STDOUT:     %.loc9_28.2: type = converted %T.ref.loc9_27, %T.as_type.loc9_28 [symbolic = %T.as_type.loc9_21.1 (constants.%T.as_type.823)]
// CHECK:STDOUT:     %Type.ref: %Ptr.assoc_type = name_ref Type, @Type.%assoc0 [concrete = constants.%assoc0.b1a]
// CHECK:STDOUT:     %impl.elem0.loc9: type = impl_witness_access constants.%Ptr.impl_witness.295, element0 [symbolic = %ptr (constants.%ptr.90a)]
// CHECK:STDOUT:     %.loc9_28.3: Core.Form = init_form %impl.elem0.loc9 [symbolic = %.loc9_28.1 (constants.%.676)]
// CHECK:STDOUT:     %.loc9_9: type = splice_block %Ptr.ref [concrete = constants.%Ptr.type] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %Ptr.ref: type = name_ref Ptr, file.%Ptr.decl [concrete = constants.%Ptr.type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc9_7.2: %Ptr.type = symbolic_binding T, 0 [symbolic = %T.loc9_7.1 (constants.%T.351)]
// CHECK:STDOUT:     %t.param: ref @F.%T.as_type.loc9_21.1 (%T.as_type.823) = ref_param call_param0
// CHECK:STDOUT:     %.loc9_21.1: type = splice_block %.loc9_21.2 [symbolic = %T.as_type.loc9_21.1 (constants.%T.as_type.823)] {
// CHECK:STDOUT:       %T.ref.loc9_21: %Ptr.type = name_ref T, %T.loc9_7.2 [symbolic = %T.loc9_7.1 (constants.%T.351)]
// CHECK:STDOUT:       %T.as_type.loc9_21.2: type = facet_access_type %T.ref.loc9_21 [symbolic = %T.as_type.loc9_21.1 (constants.%T.as_type.823)]
// CHECK:STDOUT:       %.loc9_21.2: type = converted %T.ref.loc9_21, %T.as_type.loc9_21.2 [symbolic = %T.as_type.loc9_21.1 (constants.%T.as_type.823)]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %t: ref @F.%T.as_type.loc9_21.1 (%T.as_type.823) = wrapper_binding t, %t.param
// CHECK:STDOUT:     %return.param: ref @F.%ptr (%ptr.90a) = out_param call_param1
// CHECK:STDOUT:     %return: ref @F.%ptr (%ptr.90a) = return_slot %return.param
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: interface @Ptr {
// CHECK:STDOUT:   %Self: %Ptr.type = symbolic_binding Self, 0 [symbolic = constants.%Self.ecf]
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
// CHECK:STDOUT:   %U.patt.loc7_21.2: %pattern_type.900 = symbolic_binding_pattern U, 0 [symbolic = %U.patt.loc7_21.2 (constants.%U.patt.081)]
// CHECK:STDOUT:   %U.loc7_21.2: type = symbolic_binding U, 0 [symbolic = %U.loc7_21.2 (constants.%U.67d)]
// CHECK:STDOUT:   %ptr.loc7_38: type = ptr_type %U.loc7_21.2 [symbolic = %ptr.loc7_38 (constants.%ptr.e8f8f9.1)]
// CHECK:STDOUT:   %Ptr_where.type: type = facet_type <@Ptr where constants.%rewrite.elem0.d72 = %ptr.loc7_38> [symbolic = %Ptr_where.type (constants.%Ptr_where.type.aa1)]
// CHECK:STDOUT:   %.loc7_55: <witness> = impl_self_witness %U.loc7_21.2, @Ptr [symbolic = %.loc7_55 (constants.%.f8f)]
// CHECK:STDOUT:   %Ptr.impl_witness.loc7_55.2: <witness> = impl_witness %Ptr.impl_witness_table, @U.as.Ptr.impl(%U.loc7_21.2) [symbolic = %Ptr.impl_witness.loc7_55.2 (constants.%Ptr.impl_witness.bc7)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:
// CHECK:STDOUT:   final impl: %U.ref.loc7_29 as %Ptr.ref {
// CHECK:STDOUT:     %Ptr.impl_witness_table = impl_witness_table (%impl_witness_assoc_constant), @U.as.Ptr.impl [concrete]
// CHECK:STDOUT:     %Ptr.impl_witness.loc7_55.1: <witness> = impl_witness %Ptr.impl_witness_table, @U.as.Ptr.impl(constants.%U.67d) [symbolic = %Ptr.impl_witness.loc7_55.2 (constants.%Ptr.impl_witness.bc7)]
// CHECK:STDOUT:     %impl_witness_assoc_constant: type = impl_witness_assoc_constant constants.%ptr.e8f8f9.1 [symbolic = %ptr.loc7_38 (constants.%ptr.e8f8f9.1)]
// CHECK:STDOUT:
// CHECK:STDOUT:   !members:
// CHECK:STDOUT:     extend %Ptr.ref
// CHECK:STDOUT:     witness = %Ptr.impl_witness.loc7_55.1
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @F(%T.loc9_7.2: %Ptr.type) {
// CHECK:STDOUT:   %T.patt.loc9_7.2: %pattern_type.67a = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc9_7.2 (constants.%T.patt.936)]
// CHECK:STDOUT:   %T.loc9_7.1: %Ptr.type = symbolic_binding T, 0 [symbolic = %T.loc9_7.1 (constants.%T.351)]
// CHECK:STDOUT:   %T.as_type.loc9_21.1: type = facet_access_type %T.loc9_7.1 [symbolic = %T.as_type.loc9_21.1 (constants.%T.as_type.823)]
// CHECK:STDOUT:   %pattern_type.loc9_19: type = pattern_type %T.as_type.loc9_21.1 [symbolic = %pattern_type.loc9_19 (constants.%pattern_type.b13)]
// CHECK:STDOUT:   %t.patt.loc9_19.2: @F.%pattern_type.loc9_19 (%pattern_type.b13) = ref_binding_pattern t [symbolic = %t.patt.loc9_19.2 (constants.%t.patt)]
// CHECK:STDOUT:   %t.param_patt.loc9_14.2: @F.%pattern_type.loc9_19 (%pattern_type.b13) = var_param_pattern %t.patt.loc9_19.2 [symbolic = %t.param_patt.loc9_14.2 (constants.%t.param_patt)]
// CHECK:STDOUT:   %ptr: type = ptr_type %T.as_type.loc9_21.1 [symbolic = %ptr (constants.%ptr.90a)]
// CHECK:STDOUT:   %.loc9_28.1: Core.Form = init_form %ptr [symbolic = %.loc9_28.1 (constants.%.676)]
// CHECK:STDOUT:   %pattern_type.loc9_28: type = pattern_type %ptr [symbolic = %pattern_type.loc9_28 (constants.%pattern_type.ef2)]
// CHECK:STDOUT:   %return.param_patt.loc9_28.2: @F.%pattern_type.loc9_28 (%pattern_type.ef2) = out_param_pattern [symbolic = %return.param_patt.loc9_28.2 (constants.%return.param_patt.658)]
// CHECK:STDOUT:   %return.patt.loc9_24.2: @F.%pattern_type.loc9_28 (%pattern_type.ef2) = return_slot_pattern %return.param_patt.loc9_28.2, %ptr [symbolic = %return.patt.loc9_24.2 (constants.%return.patt.8bc)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc9_14: <witness> = require_complete_type %T.as_type.loc9_21.1 [symbolic = %require_complete.loc9_14 (constants.%require_complete.8bb)]
// CHECK:STDOUT:   %require_complete.loc9_24: <witness> = require_complete_type %ptr [symbolic = %require_complete.loc9_24 (constants.%require_complete.f63)]
// CHECK:STDOUT:   %Copy.lookup_impl_witness: <witness> = lookup_impl_witness %ptr, @Copy [symbolic = %Copy.lookup_impl_witness (constants.%Copy.lookup_impl_witness.aa8)]
// CHECK:STDOUT:   %Copy.facet.loc10_10.3: %Copy.type = facet_value %ptr, (%Copy.lookup_impl_witness) [symbolic = %Copy.facet.loc10_10.3 (constants.%Copy.facet)]
// CHECK:STDOUT:   %Copy.WithSelf.Op.type: type = fn_type @Copy.WithSelf.Op, @Copy.WithSelf(%Copy.facet.loc10_10.3) [symbolic = %Copy.WithSelf.Op.type (constants.%Copy.WithSelf.Op.type.47d)]
// CHECK:STDOUT:   %.loc10_10.3: type = fn_type_with_self_type %Copy.WithSelf.Op.type, %Copy.facet.loc10_10.3 [symbolic = %.loc10_10.3 (constants.%.cde)]
// CHECK:STDOUT:   %impl.elem0.loc10_10.2: @F.%.loc10_10.3 (%.cde) = impl_witness_access %Copy.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc10_10.2 (constants.%impl.elem0.c92)]
// CHECK:STDOUT:   %specific_impl_fn.loc10_10.2: <specific function> = specific_impl_function %impl.elem0.loc10_10.2, @Copy.WithSelf.Op(%Copy.facet.loc10_10.3) [symbolic = %specific_impl_fn.loc10_10.2 (constants.%specific_impl_fn.aff)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%t.param: ref @F.%T.as_type.loc9_21.1 (%T.as_type.823)) -> out %return.param: @F.%ptr (%ptr.90a) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %t.ref: ref @F.%T.as_type.loc9_21.1 (%T.as_type.823) = name_ref t, %t
// CHECK:STDOUT:     %addr: @F.%ptr (%ptr.90a) = addr_of %t.ref
// CHECK:STDOUT:     %impl.elem0.loc10_10.1: @F.%.loc10_10.3 (%.cde) = impl_witness_access constants.%Copy.lookup_impl_witness.aa8, element0 [symbolic = %impl.elem0.loc10_10.2 (constants.%impl.elem0.c92)]
// CHECK:STDOUT:     %bound_method.loc10_10.1: <bound method> = bound_method %addr, %impl.elem0.loc10_10.1
// CHECK:STDOUT:     %Copy.facet.loc10_10.1: %Copy.type = facet_value constants.%ptr.90a, (constants.%Copy.lookup_impl_witness.aa8) [symbolic = %Copy.facet.loc10_10.3 (constants.%Copy.facet)]
// CHECK:STDOUT:     %.loc10_10.1: %Copy.type = converted constants.%ptr.90a, %Copy.facet.loc10_10.1 [symbolic = %Copy.facet.loc10_10.3 (constants.%Copy.facet)]
// CHECK:STDOUT:     %Copy.facet.loc10_10.2: %Copy.type = facet_value constants.%ptr.90a, (constants.%Copy.lookup_impl_witness.aa8) [symbolic = %Copy.facet.loc10_10.3 (constants.%Copy.facet)]
// CHECK:STDOUT:     %.loc10_10.2: %Copy.type = converted constants.%ptr.90a, %Copy.facet.loc10_10.2 [symbolic = %Copy.facet.loc10_10.3 (constants.%Copy.facet)]
// CHECK:STDOUT:     %specific_impl_fn.loc10_10.1: <specific function> = specific_impl_function %impl.elem0.loc10_10.1, @Copy.WithSelf.Op(constants.%Copy.facet) [symbolic = %specific_impl_fn.loc10_10.2 (constants.%specific_impl_fn.aff)]
// CHECK:STDOUT:     %bound_method.loc10_10.2: <bound method> = bound_method %addr, %specific_impl_fn.loc10_10.1
// CHECK:STDOUT:     %Copy.WithSelf.Op.call: init @F.%ptr (%ptr.90a) = call %bound_method.loc10_10.2(%addr)
// CHECK:STDOUT:     return %Copy.WithSelf.Op.call
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Ptr.WithSelf(constants.%Self.ecf) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Ptr.WithSelf(constants.%.Self.frozen.impl_decl) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @U.as.Ptr.impl(constants.%U.67d) {
// CHECK:STDOUT:   %U.patt.loc7_21.2 => constants.%U.patt.081
// CHECK:STDOUT:   %U.loc7_21.2 => constants.%U.67d
// CHECK:STDOUT:   %ptr.loc7_38 => constants.%ptr.e8f8f9.1
// CHECK:STDOUT:   %Ptr_where.type => constants.%Ptr_where.type.aa1
// CHECK:STDOUT:   %.loc7_55 => constants.%.f8f
// CHECK:STDOUT:   %Ptr.impl_witness.loc7_55.2 => constants.%Ptr.impl_witness.bc7
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Ptr.WithSelf(constants.%Ptr.facet.e7e) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Ptr.WithSelf(constants.%T.351) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @U.as.Ptr.impl(constants.%T.as_type.823) {
// CHECK:STDOUT:   %U.patt.loc7_21.2 => constants.%U.patt.081
// CHECK:STDOUT:   %U.loc7_21.2 => constants.%T.as_type.823
// CHECK:STDOUT:   %ptr.loc7_38 => constants.%ptr.90a
// CHECK:STDOUT:   %Ptr_where.type => constants.%Ptr_where.type.672
// CHECK:STDOUT:   %.loc7_55 => constants.%.84e
// CHECK:STDOUT:   %Ptr.impl_witness.loc7_55.2 => constants.%Ptr.impl_witness.295
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @F(constants.%T.351) {
// CHECK:STDOUT:   %T.patt.loc9_7.2 => constants.%T.patt.936
// CHECK:STDOUT:   %T.loc9_7.1 => constants.%T.351
// CHECK:STDOUT:   %T.as_type.loc9_21.1 => constants.%T.as_type.823
// CHECK:STDOUT:   %pattern_type.loc9_19 => constants.%pattern_type.b13
// CHECK:STDOUT:   %t.patt.loc9_19.2 => constants.%t.patt
// CHECK:STDOUT:   %t.param_patt.loc9_14.2 => constants.%t.param_patt
// CHECK:STDOUT:   %ptr => constants.%ptr.90a
// CHECK:STDOUT:   %.loc9_28.1 => constants.%.676
// CHECK:STDOUT:   %pattern_type.loc9_28 => constants.%pattern_type.ef2
// CHECK:STDOUT:   %return.param_patt.loc9_28.2 => constants.%return.param_patt.658
// CHECK:STDOUT:   %return.patt.loc9_24.2 => constants.%return.patt.8bc
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- final_impl_rewrite_of_symbolic_through_facet_value.carbon = $final_impl_rewrite_of_symbolic_through_facet_value
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %Ptr.type: type = facet_type <@Ptr> [concrete]
// CHECK:STDOUT:   %Self.ecf: %Ptr.type = symbolic_binding Self, 0 [symbolic]
// CHECK:STDOUT:   %Ptr.assoc_type: type = assoc_entity_type @Ptr [concrete]
// CHECK:STDOUT:   %assoc0.b1a: %Ptr.assoc_type = assoc_entity element0, @Ptr.WithSelf.%Type [concrete]
// CHECK:STDOUT:   %.Self.frozen: type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.900: type = pattern_type type [concrete]
// CHECK:STDOUT:   %U.patt.081: %pattern_type.900 = symbolic_binding_pattern U, 0 [symbolic]
// CHECK:STDOUT:   %U.67d: type = symbolic_binding U, 0 [symbolic]
// CHECK:STDOUT:   %.Self.frozen.impl_decl: %Ptr.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %.Self.frozen.impl_decl.as_type: type = facet_access_type %.Self.frozen.impl_decl [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.e77: type = rewrite_target %.Self.frozen.impl_decl, @Ptr, element0 [symbolic_self]
// CHECK:STDOUT:   %ptr.e8f8f9.1: type = ptr_type %U.67d [symbolic]
// CHECK:STDOUT:   %.Self: %Ptr.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.d72: type = rewrite_target %.Self, @Ptr, element0 [symbolic_self]
// CHECK:STDOUT:   %Ptr_where.type.aa1: type = facet_type <@Ptr where %rewrite.elem0.d72 = %ptr.e8f8f9.1> [symbolic]
// CHECK:STDOUT:   %.f8f: <witness> = impl_self_witness %U.67d, @Ptr [symbolic]
// CHECK:STDOUT:   %Ptr.impl_witness.bc7: <witness> = impl_witness @U.as.Ptr.impl.%Ptr.impl_witness_table, @U.as.Ptr.impl(%U.67d) [symbolic]
// CHECK:STDOUT:   %Ptr.facet.e7e: %Ptr.type = facet_value %U.67d, (%Ptr.impl_witness.bc7) [symbolic]
// CHECK:STDOUT:   %pattern_type.67a: type = pattern_type %Ptr.type [concrete]
// CHECK:STDOUT:   %T.patt.936: %pattern_type.67a = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.351: %Ptr.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.823: type = facet_access_type %T.351 [symbolic]
// CHECK:STDOUT:   %pattern_type.b13: type = pattern_type %T.as_type.823 [symbolic]
// CHECK:STDOUT:   %t.patt: %pattern_type.b13 = ref_binding_pattern t [symbolic]
// CHECK:STDOUT:   %t.param_patt: %pattern_type.b13 = var_param_pattern %t.patt [symbolic]
// CHECK:STDOUT:   %ptr.90a: type = ptr_type %T.as_type.823 [symbolic]
// CHECK:STDOUT:   %Ptr_where.type.672: type = facet_type <@Ptr where %rewrite.elem0.d72 = %ptr.90a> [symbolic]
// CHECK:STDOUT:   %.84e: <witness> = impl_self_witness %T.351, @Ptr [symbolic]
// CHECK:STDOUT:   %Ptr.impl_witness.295: <witness> = impl_witness @U.as.Ptr.impl.%Ptr.impl_witness_table, @U.as.Ptr.impl(%T.as_type.823) [symbolic]
// CHECK:STDOUT:   %.676: Core.Form = init_form %ptr.90a [symbolic]
// CHECK:STDOUT:   %pattern_type.ef2: type = pattern_type %ptr.90a [symbolic]
// CHECK:STDOUT:   %return.param_patt.658: %pattern_type.ef2 = out_param_pattern [symbolic]
// CHECK:STDOUT:   %return.patt.8bc: %pattern_type.ef2 = return_slot_pattern %return.param_patt.658, %ptr.90a [symbolic]
// CHECK:STDOUT:   %F.type: type = fn_type @F [concrete]
// CHECK:STDOUT:   %F: %F.type = struct_value () [concrete]
// CHECK:STDOUT:   %require_complete.8bb: <witness> = require_complete_type %T.as_type.823 [symbolic]
// CHECK:STDOUT:   %require_complete.f63: <witness> = require_complete_type %ptr.90a [symbolic]
// CHECK:STDOUT:   %Copy.type: type = facet_type <@Copy> [concrete]
// CHECK:STDOUT:   %Copy.lookup_impl_witness.aa8: <witness> = lookup_impl_witness %ptr.90a, @Copy [symbolic]
// CHECK:STDOUT:   %Copy.facet: %Copy.type = facet_value %ptr.90a, (%Copy.lookup_impl_witness.aa8) [symbolic]
// CHECK:STDOUT:   %Copy.WithSelf.Op.type.47d: type = fn_type @Copy.WithSelf.Op, @Copy.WithSelf(%Copy.facet) [symbolic]
// CHECK:STDOUT:   %.cde: type = fn_type_with_self_type %Copy.WithSelf.Op.type.47d, %Copy.facet [symbolic]
// CHECK:STDOUT:   %impl.elem0.c92: %.cde = impl_witness_access %Copy.lookup_impl_witness.aa8, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.aff: <specific function> = specific_impl_function %impl.elem0.c92, @Copy.WithSelf.Op(%Copy.facet) [symbolic]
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
// CHECK:STDOUT:     %U.patt.loc7_21.1: %pattern_type.900 = symbolic_binding_pattern U, 0 [symbolic = %U.patt.loc7_21.2 (constants.%U.patt.081)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %U.ref.loc7_29: type = name_ref U, %U.loc7_21.1 [symbolic = %U.loc7_21.2 (constants.%U.67d)]
// CHECK:STDOUT:     %Ptr.ref: type = name_ref Ptr, file.%Ptr.decl [concrete = constants.%Ptr.type]
// CHECK:STDOUT:     %.Self.frozen.impl_decl: %Ptr.type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.impl_decl]
// CHECK:STDOUT:     %base_facet_type = requirement_base_facet_type %Ptr.ref [concrete]
// CHECK:STDOUT:     %.Self.ref: %Ptr.type = name_ref .Self, %.Self.frozen.impl_decl [symbolic_self = constants.%.Self.frozen.impl_decl]
// CHECK:STDOUT:     %.Self.as_type: type = facet_access_type %.Self.ref [symbolic_self = constants.%.Self.frozen.impl_decl.as_type]
// CHECK:STDOUT:     %.loc7_44: type = converted %.Self.ref, %.Self.as_type [symbolic_self = constants.%.Self.frozen.impl_decl.as_type]
// CHECK:STDOUT:     %Type.ref: %Ptr.assoc_type = name_ref Type, @Type.%assoc0 [concrete = constants.%assoc0.b1a]
// CHECK:STDOUT:     %rewrite.elem0.loc7_44.1: type = rewrite_target constants.%.Self.frozen.impl_decl, @Ptr, element0 [symbolic_self = constants.%rewrite.elem0.e77]
// CHECK:STDOUT:     %U.ref.loc7_52: type = name_ref U, %U.loc7_21.1 [symbolic = constants.%U.67d]
// CHECK:STDOUT:     %ptr.loc7_53: type = ptr_type %U.ref.loc7_52 [symbolic = constants.%ptr.e8f8f9.1]
// CHECK:STDOUT:     %rewrite.loc7_50.1 = requirement_rewrite %rewrite.elem0.loc7_44.1, %ptr.loc7_53 [concrete]
// CHECK:STDOUT:     %rewrite.elem0.loc7_44.2: type = rewrite_target constants.%.Self, @Ptr, element0 [symbolic_self = constants.%rewrite.elem0.d72]
// CHECK:STDOUT:     %rewrite.loc7_50.2 = requirement_rewrite %rewrite.elem0.loc7_44.2, %ptr.loc7_53 [concrete]
// CHECK:STDOUT:     %.loc7_38: type = where_expr [symbolic = %Ptr_where.type (constants.%Ptr_where.type.aa1)] {
// CHECK:STDOUT:       %base_facet_type = requirement_base_facet_type %Ptr.ref [concrete]
// CHECK:STDOUT:       %rewrite.loc7_50.2 = requirement_rewrite %rewrite.elem0.loc7_44.2, %ptr.loc7_53 [concrete]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %.loc7_23.1: type = splice_block %.loc7_23.2 [concrete = type] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %.loc7_23.2: type = type_literal type [concrete = type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %U.loc7_21.1: type = symbolic_binding U, 0 [symbolic = %U.loc7_21.2 (constants.%U.67d)]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc7: <witness> = impl_self_witness @U.as.Ptr.impl.%U.ref.loc7_29, @Ptr [symbolic = @U.as.Ptr.impl.%.loc7_55 (constants.%.f8f)]
// CHECK:STDOUT:   %F.decl: %F.type = fn_decl @F [concrete = constants.%F] {
// CHECK:STDOUT:     %T.patt.loc9_7.1: %pattern_type.67a = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc9_7.2 (constants.%T.patt.936)]
// CHECK:STDOUT:     %t.patt.loc9_19.1: @F.%pattern_type.loc9_19 (%pattern_type.b13) = ref_binding_pattern t [symbolic = %t.patt.loc9_19.2 (constants.%t.patt)]
// CHECK:STDOUT:     %t.param_patt.loc9_14.1: @F.%pattern_type.loc9_19 (%pattern_type.b13) = var_param_pattern %t.patt.loc9_19.1 [symbolic = %t.param_patt.loc9_14.2 (constants.%t.param_patt)]
// CHECK:STDOUT:     %return.param_patt.loc9_28.1: @F.%pattern_type.loc9_28 (%pattern_type.ef2) = out_param_pattern [symbolic = %return.param_patt.loc9_28.2 (constants.%return.param_patt.658)]
// CHECK:STDOUT:     %return.patt.loc9_24.1: @F.%pattern_type.loc9_28 (%pattern_type.ef2) = return_slot_pattern %return.param_patt.loc9_28.1, %impl.elem0.loc9 [symbolic = %return.patt.loc9_24.2 (constants.%return.patt.8bc)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %T.ref.loc9_27: %Ptr.type = name_ref T, %T.loc9_7.2 [symbolic = %T.loc9_7.1 (constants.%T.351)]
// CHECK:STDOUT:     %Ptr.ref.loc9_30: type = name_ref Ptr, file.%Ptr.decl [concrete = constants.%Ptr.type]
// CHECK:STDOUT:     %Type.ref: %Ptr.assoc_type = name_ref Type, @Type.%assoc0 [concrete = constants.%assoc0.b1a]
// CHECK:STDOUT:     %impl.elem0.loc9: type = impl_witness_access constants.%Ptr.impl_witness.295, element0 [symbolic = %ptr (constants.%ptr.90a)]
// CHECK:STDOUT:     %.loc9_28.2: Core.Form = init_form %impl.elem0.loc9 [symbolic = %.loc9_28.1 (constants.%.676)]
// CHECK:STDOUT:     %.loc9_9: type = splice_block %Ptr.ref.loc9_9 [concrete = constants.%Ptr.type] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %Ptr.ref.loc9_9: type = name_ref Ptr, file.%Ptr.decl [concrete = constants.%Ptr.type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc9_7.2: %Ptr.type = symbolic_binding T, 0 [symbolic = %T.loc9_7.1 (constants.%T.351)]
// CHECK:STDOUT:     %t.param: ref @F.%T.as_type.loc9_21.1 (%T.as_type.823) = ref_param call_param0
// CHECK:STDOUT:     %.loc9_21.1: type = splice_block %.loc9_21.2 [symbolic = %T.as_type.loc9_21.1 (constants.%T.as_type.823)] {
// CHECK:STDOUT:       %T.ref.loc9_21: %Ptr.type = name_ref T, %T.loc9_7.2 [symbolic = %T.loc9_7.1 (constants.%T.351)]
// CHECK:STDOUT:       %T.as_type.loc9_21.2: type = facet_access_type %T.ref.loc9_21 [symbolic = %T.as_type.loc9_21.1 (constants.%T.as_type.823)]
// CHECK:STDOUT:       %.loc9_21.2: type = converted %T.ref.loc9_21, %T.as_type.loc9_21.2 [symbolic = %T.as_type.loc9_21.1 (constants.%T.as_type.823)]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %t: ref @F.%T.as_type.loc9_21.1 (%T.as_type.823) = wrapper_binding t, %t.param
// CHECK:STDOUT:     %return.param: ref @F.%ptr (%ptr.90a) = out_param call_param1
// CHECK:STDOUT:     %return: ref @F.%ptr (%ptr.90a) = return_slot %return.param
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: interface @Ptr {
// CHECK:STDOUT:   %Self: %Ptr.type = symbolic_binding Self, 0 [symbolic = constants.%Self.ecf]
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
// CHECK:STDOUT:   %U.patt.loc7_21.2: %pattern_type.900 = symbolic_binding_pattern U, 0 [symbolic = %U.patt.loc7_21.2 (constants.%U.patt.081)]
// CHECK:STDOUT:   %U.loc7_21.2: type = symbolic_binding U, 0 [symbolic = %U.loc7_21.2 (constants.%U.67d)]
// CHECK:STDOUT:   %ptr.loc7_38: type = ptr_type %U.loc7_21.2 [symbolic = %ptr.loc7_38 (constants.%ptr.e8f8f9.1)]
// CHECK:STDOUT:   %Ptr_where.type: type = facet_type <@Ptr where constants.%rewrite.elem0.d72 = %ptr.loc7_38> [symbolic = %Ptr_where.type (constants.%Ptr_where.type.aa1)]
// CHECK:STDOUT:   %.loc7_55: <witness> = impl_self_witness %U.loc7_21.2, @Ptr [symbolic = %.loc7_55 (constants.%.f8f)]
// CHECK:STDOUT:   %Ptr.impl_witness.loc7_55.2: <witness> = impl_witness %Ptr.impl_witness_table, @U.as.Ptr.impl(%U.loc7_21.2) [symbolic = %Ptr.impl_witness.loc7_55.2 (constants.%Ptr.impl_witness.bc7)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:
// CHECK:STDOUT:   final impl: %U.ref.loc7_29 as %Ptr.ref {
// CHECK:STDOUT:     %Ptr.impl_witness_table = impl_witness_table (%impl_witness_assoc_constant), @U.as.Ptr.impl [concrete]
// CHECK:STDOUT:     %Ptr.impl_witness.loc7_55.1: <witness> = impl_witness %Ptr.impl_witness_table, @U.as.Ptr.impl(constants.%U.67d) [symbolic = %Ptr.impl_witness.loc7_55.2 (constants.%Ptr.impl_witness.bc7)]
// CHECK:STDOUT:     %impl_witness_assoc_constant: type = impl_witness_assoc_constant constants.%ptr.e8f8f9.1 [symbolic = %ptr.loc7_38 (constants.%ptr.e8f8f9.1)]
// CHECK:STDOUT:
// CHECK:STDOUT:   !members:
// CHECK:STDOUT:     extend %Ptr.ref
// CHECK:STDOUT:     witness = %Ptr.impl_witness.loc7_55.1
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @F(%T.loc9_7.2: %Ptr.type) {
// CHECK:STDOUT:   %T.patt.loc9_7.2: %pattern_type.67a = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc9_7.2 (constants.%T.patt.936)]
// CHECK:STDOUT:   %T.loc9_7.1: %Ptr.type = symbolic_binding T, 0 [symbolic = %T.loc9_7.1 (constants.%T.351)]
// CHECK:STDOUT:   %T.as_type.loc9_21.1: type = facet_access_type %T.loc9_7.1 [symbolic = %T.as_type.loc9_21.1 (constants.%T.as_type.823)]
// CHECK:STDOUT:   %pattern_type.loc9_19: type = pattern_type %T.as_type.loc9_21.1 [symbolic = %pattern_type.loc9_19 (constants.%pattern_type.b13)]
// CHECK:STDOUT:   %t.patt.loc9_19.2: @F.%pattern_type.loc9_19 (%pattern_type.b13) = ref_binding_pattern t [symbolic = %t.patt.loc9_19.2 (constants.%t.patt)]
// CHECK:STDOUT:   %t.param_patt.loc9_14.2: @F.%pattern_type.loc9_19 (%pattern_type.b13) = var_param_pattern %t.patt.loc9_19.2 [symbolic = %t.param_patt.loc9_14.2 (constants.%t.param_patt)]
// CHECK:STDOUT:   %ptr: type = ptr_type %T.as_type.loc9_21.1 [symbolic = %ptr (constants.%ptr.90a)]
// CHECK:STDOUT:   %.loc9_28.1: Core.Form = init_form %ptr [symbolic = %.loc9_28.1 (constants.%.676)]
// CHECK:STDOUT:   %pattern_type.loc9_28: type = pattern_type %ptr [symbolic = %pattern_type.loc9_28 (constants.%pattern_type.ef2)]
// CHECK:STDOUT:   %return.param_patt.loc9_28.2: @F.%pattern_type.loc9_28 (%pattern_type.ef2) = out_param_pattern [symbolic = %return.param_patt.loc9_28.2 (constants.%return.param_patt.658)]
// CHECK:STDOUT:   %return.patt.loc9_24.2: @F.%pattern_type.loc9_28 (%pattern_type.ef2) = return_slot_pattern %return.param_patt.loc9_28.2, %ptr [symbolic = %return.patt.loc9_24.2 (constants.%return.patt.8bc)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc9_14: <witness> = require_complete_type %T.as_type.loc9_21.1 [symbolic = %require_complete.loc9_14 (constants.%require_complete.8bb)]
// CHECK:STDOUT:   %require_complete.loc9_24: <witness> = require_complete_type %ptr [symbolic = %require_complete.loc9_24 (constants.%require_complete.f63)]
// CHECK:STDOUT:   %Copy.lookup_impl_witness: <witness> = lookup_impl_witness %ptr, @Copy [symbolic = %Copy.lookup_impl_witness (constants.%Copy.lookup_impl_witness.aa8)]
// CHECK:STDOUT:   %Copy.facet.loc10_10.3: %Copy.type = facet_value %ptr, (%Copy.lookup_impl_witness) [symbolic = %Copy.facet.loc10_10.3 (constants.%Copy.facet)]
// CHECK:STDOUT:   %Copy.WithSelf.Op.type: type = fn_type @Copy.WithSelf.Op, @Copy.WithSelf(%Copy.facet.loc10_10.3) [symbolic = %Copy.WithSelf.Op.type (constants.%Copy.WithSelf.Op.type.47d)]
// CHECK:STDOUT:   %.loc10_10.3: type = fn_type_with_self_type %Copy.WithSelf.Op.type, %Copy.facet.loc10_10.3 [symbolic = %.loc10_10.3 (constants.%.cde)]
// CHECK:STDOUT:   %impl.elem0.loc10_10.2: @F.%.loc10_10.3 (%.cde) = impl_witness_access %Copy.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc10_10.2 (constants.%impl.elem0.c92)]
// CHECK:STDOUT:   %specific_impl_fn.loc10_10.2: <specific function> = specific_impl_function %impl.elem0.loc10_10.2, @Copy.WithSelf.Op(%Copy.facet.loc10_10.3) [symbolic = %specific_impl_fn.loc10_10.2 (constants.%specific_impl_fn.aff)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%t.param: ref @F.%T.as_type.loc9_21.1 (%T.as_type.823)) -> out %return.param: @F.%ptr (%ptr.90a) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %t.ref: ref @F.%T.as_type.loc9_21.1 (%T.as_type.823) = name_ref t, %t
// CHECK:STDOUT:     %addr: @F.%ptr (%ptr.90a) = addr_of %t.ref
// CHECK:STDOUT:     %impl.elem0.loc10_10.1: @F.%.loc10_10.3 (%.cde) = impl_witness_access constants.%Copy.lookup_impl_witness.aa8, element0 [symbolic = %impl.elem0.loc10_10.2 (constants.%impl.elem0.c92)]
// CHECK:STDOUT:     %bound_method.loc10_10.1: <bound method> = bound_method %addr, %impl.elem0.loc10_10.1
// CHECK:STDOUT:     %Copy.facet.loc10_10.1: %Copy.type = facet_value constants.%ptr.90a, (constants.%Copy.lookup_impl_witness.aa8) [symbolic = %Copy.facet.loc10_10.3 (constants.%Copy.facet)]
// CHECK:STDOUT:     %.loc10_10.1: %Copy.type = converted constants.%ptr.90a, %Copy.facet.loc10_10.1 [symbolic = %Copy.facet.loc10_10.3 (constants.%Copy.facet)]
// CHECK:STDOUT:     %Copy.facet.loc10_10.2: %Copy.type = facet_value constants.%ptr.90a, (constants.%Copy.lookup_impl_witness.aa8) [symbolic = %Copy.facet.loc10_10.3 (constants.%Copy.facet)]
// CHECK:STDOUT:     %.loc10_10.2: %Copy.type = converted constants.%ptr.90a, %Copy.facet.loc10_10.2 [symbolic = %Copy.facet.loc10_10.3 (constants.%Copy.facet)]
// CHECK:STDOUT:     %specific_impl_fn.loc10_10.1: <specific function> = specific_impl_function %impl.elem0.loc10_10.1, @Copy.WithSelf.Op(constants.%Copy.facet) [symbolic = %specific_impl_fn.loc10_10.2 (constants.%specific_impl_fn.aff)]
// CHECK:STDOUT:     %bound_method.loc10_10.2: <bound method> = bound_method %addr, %specific_impl_fn.loc10_10.1
// CHECK:STDOUT:     %Copy.WithSelf.Op.call: init @F.%ptr (%ptr.90a) = call %bound_method.loc10_10.2(%addr)
// CHECK:STDOUT:     return %Copy.WithSelf.Op.call
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Ptr.WithSelf(constants.%Self.ecf) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Ptr.WithSelf(constants.%.Self.frozen.impl_decl) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @U.as.Ptr.impl(constants.%U.67d) {
// CHECK:STDOUT:   %U.patt.loc7_21.2 => constants.%U.patt.081
// CHECK:STDOUT:   %U.loc7_21.2 => constants.%U.67d
// CHECK:STDOUT:   %ptr.loc7_38 => constants.%ptr.e8f8f9.1
// CHECK:STDOUT:   %Ptr_where.type => constants.%Ptr_where.type.aa1
// CHECK:STDOUT:   %.loc7_55 => constants.%.f8f
// CHECK:STDOUT:   %Ptr.impl_witness.loc7_55.2 => constants.%Ptr.impl_witness.bc7
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Ptr.WithSelf(constants.%Ptr.facet.e7e) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @U.as.Ptr.impl(constants.%T.as_type.823) {
// CHECK:STDOUT:   %U.patt.loc7_21.2 => constants.%U.patt.081
// CHECK:STDOUT:   %U.loc7_21.2 => constants.%T.as_type.823
// CHECK:STDOUT:   %ptr.loc7_38 => constants.%ptr.90a
// CHECK:STDOUT:   %Ptr_where.type => constants.%Ptr_where.type.672
// CHECK:STDOUT:   %.loc7_55 => constants.%.84e
// CHECK:STDOUT:   %Ptr.impl_witness.loc7_55.2 => constants.%Ptr.impl_witness.295
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Ptr.WithSelf(constants.%T.351) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @F(constants.%T.351) {
// CHECK:STDOUT:   %T.patt.loc9_7.2 => constants.%T.patt.936
// CHECK:STDOUT:   %T.loc9_7.1 => constants.%T.351
// CHECK:STDOUT:   %T.as_type.loc9_21.1 => constants.%T.as_type.823
// CHECK:STDOUT:   %pattern_type.loc9_19 => constants.%pattern_type.b13
// CHECK:STDOUT:   %t.patt.loc9_19.2 => constants.%t.patt
// CHECK:STDOUT:   %t.param_patt.loc9_14.2 => constants.%t.param_patt
// CHECK:STDOUT:   %ptr => constants.%ptr.90a
// CHECK:STDOUT:   %.loc9_28.1 => constants.%.676
// CHECK:STDOUT:   %pattern_type.loc9_28 => constants.%pattern_type.ef2
// CHECK:STDOUT:   %return.param_patt.loc9_28.2 => constants.%return.param_patt.658
// CHECK:STDOUT:   %return.patt.loc9_24.2 => constants.%return.patt.8bc
// CHECK:STDOUT: }
// CHECK:STDOUT:
