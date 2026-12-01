// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/full.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/operators/overloaded/bit_or.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/operators/overloaded/bit_or.carbon

// This file was generated from binary_op.carbon.tmpl. Run make_tests.sh to regenerate.

package User;

class C {};

impl C as Core.BitOrWith(C) where .Result = C {
  fn Op(unused self: C, unused other: C) -> C {
    return {};
  }
}
impl C as Core.BitOrAssignWith(C) {
  fn Op(unused ref self: C, unused other: C) {}
}

fn TestOp(a: C, b: C) -> C {
  //@dump-sem-ir-begin
  return a | b;
  //@dump-sem-ir-end
}

fn TestAssign(a: C*, b: C) {
  //@dump-sem-ir-begin
  *a |= b;
  //@dump-sem-ir-end
}

class D {};

impl D as Core.BitOr {
  fn Op(unused self: D, unused other: D) -> D {
    return {};
  }
}
impl D as Core.BitOrAssign {
  fn Op(unused ref self: D, unused other: D) {}
}

fn TestNamedConstraintOp(a: D, b: D) -> D {
  //@dump-sem-ir-begin
  return a | b;
  //@dump-sem-ir-end
}

fn TestNamedConstraintAssign(a: D*, b: D) {
  //@dump-sem-ir-begin
  *a |= b;
  //@dump-sem-ir-end
}

fn TestGenericOp[T: Core.BitOr](a: T, b: T) -> T {
  //@dump-sem-ir-begin
  return a | b;
  //@dump-sem-ir-end
}

fn TestGenericAssign[T: Core.BitOrAssign](a: T*, b: T) {
  //@dump-sem-ir-begin
  *a |= b;
  //@dump-sem-ir-end
}

fn CallGeneric(c: C, cp: C*, d: D, dp: D*, i: i32, ip: i32*) {
  let _: C = TestGenericOp(c, c);
  TestGenericAssign(cp, c);
  let _: D = TestGenericOp(d, d);
  TestGenericAssign(dp, d);
  let _: i32 = TestGenericOp(i, i);
  TestGenericAssign(ip, i);
}

// CHECK:STDOUT: --- bit_or.carbon = $bit_or
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %C: type = class_type @C [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %complete_type.357: <witness> = complete_type_witness %empty_struct_type [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %Other: type = symbolic_binding Other, 0 [symbolic]
// CHECK:STDOUT:   %BitOrWith.type.1bd: type = facet_type <@BitOrWith, @BitOrWith(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.5f3: %BitOrWith.type.1bd = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %BitOrWith.assoc_type.ca1: type = assoc_entity_type @BitOrWith, @BitOrWith(%Other) [symbolic]
// CHECK:STDOUT:   %BitOrWith.WithSelf.Op.type.2a9: type = fn_type @BitOrWith.WithSelf.Op, @BitOrWith.WithSelf(%Other, %Self.5f3) [symbolic]
// CHECK:STDOUT:   %BitOrWith.WithSelf.Op.7bc: %BitOrWith.WithSelf.Op.type.2a9 = struct_value () [symbolic]
// CHECK:STDOUT:   %BitOrWith.type.395: type = facet_type <@BitOrWith, @BitOrWith(%C)> [concrete]
// CHECK:STDOUT:   %BitOrWith.assoc_type.a18: type = assoc_entity_type @BitOrWith, @BitOrWith(%C) [concrete]
// CHECK:STDOUT:   %assoc1.efe: %BitOrWith.assoc_type.a18 = assoc_entity element1, imports.%Core.import_ref.9ed [concrete]
// CHECK:STDOUT:   %BitOrWith.impl_witness.443: <witness> = impl_witness @C.as.BitOrWith.impl.%BitOrWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %pattern_type.4a7: type = pattern_type %C [concrete]
// CHECK:STDOUT:   %.79c: Core.Form = init_form %C [concrete]
// CHECK:STDOUT:   %return.param_patt.415: %pattern_type.4a7 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.340: %pattern_type.4a7 = return_slot_pattern %return.param_patt.415, %C [concrete]
// CHECK:STDOUT:   %C.as.BitOrWith.impl.Op.type: type = fn_type @C.as.BitOrWith.impl.Op [concrete]
// CHECK:STDOUT:   %C.as.BitOrWith.impl.Op: %C.as.BitOrWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %BitOrWith.facet.0d6: %BitOrWith.type.395 = facet_value %C, (%BitOrWith.impl_witness.443) [concrete]
// CHECK:STDOUT:   %BitOrWith.WithSelf.Op.type.ed3: type = fn_type @BitOrWith.WithSelf.Op, @BitOrWith.WithSelf(%C, %BitOrWith.facet.0d6) [concrete]
// CHECK:STDOUT:   %BitOrAssignWith.type.d2c: type = facet_type <@BitOrAssignWith, @BitOrAssignWith(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.ae2: %BitOrAssignWith.type.d2c = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %BitOrAssignWith.assoc_type.13c: type = assoc_entity_type @BitOrAssignWith, @BitOrAssignWith(%Other) [symbolic]
// CHECK:STDOUT:   %BitOrAssignWith.WithSelf.Op.type.2e1: type = fn_type @BitOrAssignWith.WithSelf.Op, @BitOrAssignWith.WithSelf(%Other, %Self.ae2) [symbolic]
// CHECK:STDOUT:   %BitOrAssignWith.WithSelf.Op.dd2: %BitOrAssignWith.WithSelf.Op.type.2e1 = struct_value () [symbolic]
// CHECK:STDOUT:   %BitOrAssignWith.type.fbb: type = facet_type <@BitOrAssignWith, @BitOrAssignWith(%C)> [concrete]
// CHECK:STDOUT:   %BitOrAssignWith.impl_witness.237: <witness> = impl_witness @C.as.BitOrAssignWith.impl.%BitOrAssignWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %BitOrAssignWith.assoc_type.57a: type = assoc_entity_type @BitOrAssignWith, @BitOrAssignWith(%C) [concrete]
// CHECK:STDOUT:   %assoc0.420: %BitOrAssignWith.assoc_type.57a = assoc_entity element0, imports.%Core.import_ref.43a [concrete]
// CHECK:STDOUT:   %C.as.BitOrAssignWith.impl.Op.type: type = fn_type @C.as.BitOrAssignWith.impl.Op [concrete]
// CHECK:STDOUT:   %C.as.BitOrAssignWith.impl.Op: %C.as.BitOrAssignWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %BitOrAssignWith.facet.a84: %BitOrAssignWith.type.fbb = facet_value %C, (%BitOrAssignWith.impl_witness.237) [concrete]
// CHECK:STDOUT:   %BitOrAssignWith.WithSelf.Op.type.45b: type = fn_type @BitOrAssignWith.WithSelf.Op, @BitOrAssignWith.WithSelf(%C, %BitOrAssignWith.facet.a84) [concrete]
// CHECK:STDOUT:   %a.param_patt.2a5: %pattern_type.4a7 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.a30: %pattern_type.4a7 = wrapper_binding_pattern a, %a.param_patt.2a5 [concrete]
// CHECK:STDOUT:   %b.param_patt.45f: %pattern_type.4a7 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.562: %pattern_type.4a7 = wrapper_binding_pattern b, %b.param_patt.45f [concrete]
// CHECK:STDOUT:   %assoc1.c52: %BitOrWith.assoc_type.ca1 = assoc_entity element1, imports.%Core.import_ref.2a8 [symbolic]
// CHECK:STDOUT:   %.7cc: type = fn_type_with_self_type %BitOrWith.WithSelf.Op.type.ed3, %BitOrWith.facet.0d6 [concrete]
// CHECK:STDOUT:   %ptr.00e: type = ptr_type %C [concrete]
// CHECK:STDOUT:   %pattern_type.842: type = pattern_type %ptr.00e [concrete]
// CHECK:STDOUT:   %a.param_patt.4fa: %pattern_type.842 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.eba: %pattern_type.842 = wrapper_binding_pattern a, %a.param_patt.4fa [concrete]
// CHECK:STDOUT:   %assoc0.5e8: %BitOrAssignWith.assoc_type.13c = assoc_entity element0, imports.%Core.import_ref.543 [symbolic]
// CHECK:STDOUT:   %.1b4: type = fn_type_with_self_type %BitOrAssignWith.WithSelf.Op.type.45b, %BitOrAssignWith.facet.a84 [concrete]
// CHECK:STDOUT:   %D: type = class_type @D [concrete]
// CHECK:STDOUT:   %BitOr.type: type = facet_type <@BitOr> [concrete]
// CHECK:STDOUT:   %BitOrWith.impl_witness.c1b: <witness> = impl_witness @D.as.BitOrWith.impl.%BitOrWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %pattern_type.331: type = pattern_type %D [concrete]
// CHECK:STDOUT:   %.84d: Core.Form = init_form %D [concrete]
// CHECK:STDOUT:   %return.param_patt.835: %pattern_type.331 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.5ef: %pattern_type.331 = return_slot_pattern %return.param_patt.835, %D [concrete]
// CHECK:STDOUT:   %D.as.BitOrWith.impl.Op.type: type = fn_type @D.as.BitOrWith.impl.Op [concrete]
// CHECK:STDOUT:   %D.as.BitOrWith.impl.Op: %D.as.BitOrWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %BitOrWith.type.167: type = facet_type <@BitOrWith, @BitOrWith(%D)> [concrete]
// CHECK:STDOUT:   %BitOrWith.facet.d78: %BitOrWith.type.167 = facet_value %D, (%BitOrWith.impl_witness.c1b) [concrete]
// CHECK:STDOUT:   %BitOrWith.assoc_type.35d: type = assoc_entity_type @BitOrWith, @BitOrWith(%D) [concrete]
// CHECK:STDOUT:   %BitOrWith.WithSelf.Op.type.f36: type = fn_type @BitOrWith.WithSelf.Op, @BitOrWith.WithSelf(%D, %BitOrWith.facet.d78) [concrete]
// CHECK:STDOUT:   %assoc1.339: %BitOrWith.assoc_type.35d = assoc_entity element1, imports.%Core.import_ref.9ed [concrete]
// CHECK:STDOUT:   %BitOrAssign.type: type = facet_type <@BitOrAssign> [concrete]
// CHECK:STDOUT:   %BitOrAssignWith.impl_witness.65b: <witness> = impl_witness @D.as.BitOrAssignWith.impl.%BitOrAssignWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %D.as.BitOrAssignWith.impl.Op.type: type = fn_type @D.as.BitOrAssignWith.impl.Op [concrete]
// CHECK:STDOUT:   %D.as.BitOrAssignWith.impl.Op: %D.as.BitOrAssignWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %BitOrAssignWith.type.062: type = facet_type <@BitOrAssignWith, @BitOrAssignWith(%D)> [concrete]
// CHECK:STDOUT:   %BitOrAssignWith.facet.1a3: %BitOrAssignWith.type.062 = facet_value %D, (%BitOrAssignWith.impl_witness.65b) [concrete]
// CHECK:STDOUT:   %BitOrAssignWith.WithSelf.Op.type.876: type = fn_type @BitOrAssignWith.WithSelf.Op, @BitOrAssignWith.WithSelf(%D, %BitOrAssignWith.facet.1a3) [concrete]
// CHECK:STDOUT:   %BitOrAssignWith.assoc_type.2dc: type = assoc_entity_type @BitOrAssignWith, @BitOrAssignWith(%D) [concrete]
// CHECK:STDOUT:   %assoc0.5c0: %BitOrAssignWith.assoc_type.2dc = assoc_entity element0, imports.%Core.import_ref.43a [concrete]
// CHECK:STDOUT:   %a.param_patt.d0e: %pattern_type.331 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.ec5: %pattern_type.331 = wrapper_binding_pattern a, %a.param_patt.d0e [concrete]
// CHECK:STDOUT:   %b.param_patt.110: %pattern_type.331 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.14c: %pattern_type.331 = wrapper_binding_pattern b, %b.param_patt.110 [concrete]
// CHECK:STDOUT:   %.11b: type = fn_type_with_self_type %BitOrWith.WithSelf.Op.type.f36, %BitOrWith.facet.d78 [concrete]
// CHECK:STDOUT:   %ptr.4a5: type = ptr_type %D [concrete]
// CHECK:STDOUT:   %pattern_type.ceb: type = pattern_type %ptr.4a5 [concrete]
// CHECK:STDOUT:   %a.param_patt.609: %pattern_type.ceb = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.fac: %pattern_type.ceb = wrapper_binding_pattern a, %a.param_patt.609 [concrete]
// CHECK:STDOUT:   %.21e: type = fn_type_with_self_type %BitOrAssignWith.WithSelf.Op.type.876, %BitOrAssignWith.facet.1a3 [concrete]
// CHECK:STDOUT:   %pattern_type.ac7: type = pattern_type %BitOr.type [concrete]
// CHECK:STDOUT:   %T.patt.e3d: %pattern_type.ac7 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.e22: %BitOr.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.558: type = facet_access_type %T.e22 [symbolic]
// CHECK:STDOUT:   %pattern_type.106: type = pattern_type %T.as_type.558 [symbolic]
// CHECK:STDOUT:   %a.param_patt.259: %pattern_type.106 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %a.patt.2e6: %pattern_type.106 = wrapper_binding_pattern a, %a.param_patt.259 [symbolic]
// CHECK:STDOUT:   %b.param_patt.d9e: %pattern_type.106 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %b.patt.ea8: %pattern_type.106 = wrapper_binding_pattern b, %b.param_patt.d9e [symbolic]
// CHECK:STDOUT:   %.d92: Core.Form = init_form %T.as_type.558 [symbolic]
// CHECK:STDOUT:   %return.param_patt.92b: %pattern_type.106 = out_param_pattern [symbolic]
// CHECK:STDOUT:   %return.patt.aa5: %pattern_type.106 = return_slot_pattern %return.param_patt.92b, %T.as_type.558 [symbolic]
// CHECK:STDOUT:   %BitOrWith.type.c79c3a.2: type = facet_type <@BitOrWith, @BitOrWith(%T.as_type.558)> [symbolic]
// CHECK:STDOUT:   %BitOrWith.assoc_type.0e2e51.2: type = assoc_entity_type @BitOrWith, @BitOrWith(%T.as_type.558) [symbolic]
// CHECK:STDOUT:   %assoc1.4bbafe.2: %BitOrWith.assoc_type.0e2e51.2 = assoc_entity element1, imports.%Core.import_ref.9ed [symbolic]
// CHECK:STDOUT:   %require_complete.288: <witness> = require_complete_type %BitOrWith.type.c79c3a.2 [symbolic]
// CHECK:STDOUT:   %BitOrWith.lookup_impl_witness.c94d11.2: <witness> = lookup_impl_witness %T.e22, @BitOrWith, @BitOrWith(%T.as_type.558) [symbolic]
// CHECK:STDOUT:   %BitOrWith.facet.064: %BitOrWith.type.c79c3a.2 = facet_value %T.as_type.558, (%BitOrWith.lookup_impl_witness.c94d11.2) [symbolic]
// CHECK:STDOUT:   %BitOrWith.WithSelf.Op.type.b07: type = fn_type @BitOrWith.WithSelf.Op, @BitOrWith.WithSelf(%T.as_type.558, %BitOrWith.facet.064) [symbolic]
// CHECK:STDOUT:   %.40c: type = fn_type_with_self_type %BitOrWith.WithSelf.Op.type.b07, %BitOrWith.facet.064 [symbolic]
// CHECK:STDOUT:   %impl.elem1.8a8: %.40c = impl_witness_access %BitOrWith.lookup_impl_witness.c94d11.2, element1 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.66a: <specific function> = specific_impl_function %impl.elem1.8a8, @BitOrWith.WithSelf.Op(%T.as_type.558, %BitOrWith.facet.064) [symbolic]
// CHECK:STDOUT:   %pattern_type.43f: type = pattern_type %BitOrAssign.type [concrete]
// CHECK:STDOUT:   %T.patt.10d: %pattern_type.43f = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.567: %BitOrAssign.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.f81: type = facet_access_type %T.567 [symbolic]
// CHECK:STDOUT:   %ptr.ac0: type = ptr_type %T.as_type.f81 [symbolic]
// CHECK:STDOUT:   %pattern_type.fe9: type = pattern_type %ptr.ac0 [symbolic]
// CHECK:STDOUT:   %a.param_patt.bde: %pattern_type.fe9 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %a.patt.f85: %pattern_type.fe9 = wrapper_binding_pattern a, %a.param_patt.bde [symbolic]
// CHECK:STDOUT:   %pattern_type.557: type = pattern_type %T.as_type.f81 [symbolic]
// CHECK:STDOUT:   %b.param_patt.61b: %pattern_type.557 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %b.patt.5de: %pattern_type.557 = wrapper_binding_pattern b, %b.param_patt.61b [symbolic]
// CHECK:STDOUT:   %BitOrAssignWith.type.688e6f.2: type = facet_type <@BitOrAssignWith, @BitOrAssignWith(%T.as_type.f81)> [symbolic]
// CHECK:STDOUT:   %BitOrAssignWith.assoc_type.8797a2.2: type = assoc_entity_type @BitOrAssignWith, @BitOrAssignWith(%T.as_type.f81) [symbolic]
// CHECK:STDOUT:   %assoc0.24da52.2: %BitOrAssignWith.assoc_type.8797a2.2 = assoc_entity element0, imports.%Core.import_ref.43a [symbolic]
// CHECK:STDOUT:   %require_complete.eddcfe.2: <witness> = require_complete_type %BitOrAssignWith.type.688e6f.2 [symbolic]
// CHECK:STDOUT:   %BitOrAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.567, @BitOrAssignWith, @BitOrAssignWith(%T.as_type.f81) [symbolic]
// CHECK:STDOUT:   %BitOrAssignWith.facet.686: %BitOrAssignWith.type.688e6f.2 = facet_value %T.as_type.f81, (%BitOrAssignWith.lookup_impl_witness) [symbolic]
// CHECK:STDOUT:   %BitOrAssignWith.WithSelf.Op.type.750: type = fn_type @BitOrAssignWith.WithSelf.Op, @BitOrAssignWith.WithSelf(%T.as_type.f81, %BitOrAssignWith.facet.686) [symbolic]
// CHECK:STDOUT:   %.ff6: type = fn_type_with_self_type %BitOrAssignWith.WithSelf.Op.type.750, %BitOrAssignWith.facet.686 [symbolic]
// CHECK:STDOUT:   %impl.elem0.4ec: %.ff6 = impl_witness_access %BitOrAssignWith.lookup_impl_witness, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.6b7: <specific function> = specific_impl_function %impl.elem0.4ec, @BitOrAssignWith.WithSelf.Op(%T.as_type.f81, %BitOrAssignWith.facet.686) [symbolic]
// CHECK:STDOUT:   %int_32: Core.IntLiteral = int_value 32 [concrete]
// CHECK:STDOUT:   %N: Core.IntLiteral = symbolic_binding N, 0 [symbolic]
// CHECK:STDOUT:   %Int.d4bbe0.1: type = class_type @Int, @Int(%N) [symbolic]
// CHECK:STDOUT:   %i32: type = class_type @Int, @Int(%int_32) [concrete]
// CHECK:STDOUT:   %pattern_type.d94: type = pattern_type %i32 [concrete]
// CHECK:STDOUT:   %ptr.a17: type = ptr_type %i32 [concrete]
// CHECK:STDOUT:   %pattern_type.7dc: type = pattern_type %ptr.a17 [concrete]
// CHECK:STDOUT:   %i32.builtin: type = int_type signed, %int_32 [concrete]
// CHECK:STDOUT:   %complete_type.f8a: <witness> = complete_type_witness %i32.builtin [concrete]
// CHECK:STDOUT:   %BitOr.facet.fca: %BitOr.type = facet_value %C, (%BitOrWith.impl_witness.443) [concrete]
// CHECK:STDOUT:   %BitOrAssign.facet.491: %BitOrAssign.type = facet_value %C, (%BitOrAssignWith.impl_witness.237) [concrete]
// CHECK:STDOUT:   %BitOr.facet.a89: %BitOr.type = facet_value %D, (%BitOrWith.impl_witness.c1b) [concrete]
// CHECK:STDOUT:   %BitOrAssign.facet.a76: %BitOrAssign.type = facet_value %D, (%BitOrAssignWith.impl_witness.65b) [concrete]
// CHECK:STDOUT:   %Int.as.BitOrWith.impl.Op.type.c5d: type = fn_type @Int.as.BitOrWith.impl.Op.1, @Int.as.BitOrWith.impl.121(%N) [symbolic]
// CHECK:STDOUT:   %Int.as.BitOrWith.impl.Op.220: %Int.as.BitOrWith.impl.Op.type.c5d = struct_value () [symbolic]
// CHECK:STDOUT:   %ImplicitAs.type.2af437.1: type = facet_type <@ImplicitAs, @ImplicitAs(%Int.d4bbe0.1)> [symbolic]
// CHECK:STDOUT:   %U.4e4: %ImplicitAs.type.2af437.1 = symbolic_binding U, 1 [symbolic]
// CHECK:STDOUT:   %BitOrWith.type.e54: type = facet_type <@BitOrWith, @BitOrWith(%i32)> [concrete]
// CHECK:STDOUT:   %BitOrWith.impl_witness.2c2: <witness> = impl_witness imports.%BitOrWith.impl_witness_table.111, @Int.as.BitOrWith.impl.121(%int_32) [concrete]
// CHECK:STDOUT:   %BitOrWith.assoc_type.e85: type = assoc_entity_type @BitOrWith, @BitOrWith(%i32) [concrete]
// CHECK:STDOUT:   %assoc1.2d8: %BitOrWith.assoc_type.e85 = assoc_entity element1, imports.%Core.import_ref.9ed [concrete]
// CHECK:STDOUT:   %complete_type.8aa: <witness> = complete_type_witness %BitOrWith.type.e54 [concrete]
// CHECK:STDOUT:   %Int.as.BitOrWith.impl.Op.type.7d5: type = fn_type @Int.as.BitOrWith.impl.Op.1, @Int.as.BitOrWith.impl.121(%int_32) [concrete]
// CHECK:STDOUT:   %Int.as.BitOrWith.impl.Op.a5d: %Int.as.BitOrWith.impl.Op.type.7d5 = struct_value () [concrete]
// CHECK:STDOUT:   %BitOr.facet.27e: %BitOr.type = facet_value %i32, (%BitOrWith.impl_witness.2c2) [concrete]
// CHECK:STDOUT:   %a.param_patt.076: %pattern_type.d94 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.96f: %pattern_type.d94 = wrapper_binding_pattern a, %a.param_patt.076 [concrete]
// CHECK:STDOUT:   %b.param_patt.1a2: %pattern_type.d94 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.3ca: %pattern_type.d94 = wrapper_binding_pattern b, %b.param_patt.1a2 [concrete]
// CHECK:STDOUT:   %.0b3: Core.Form = init_form %i32 [concrete]
// CHECK:STDOUT:   %return.param_patt.299: %pattern_type.d94 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.6fa: %pattern_type.d94 = return_slot_pattern %return.param_patt.299, %i32 [concrete]
// CHECK:STDOUT:   %Int.as.BitOrAssignWith.impl.Op.type.393658.1: type = fn_type @Int.as.BitOrAssignWith.impl.Op.1, @Int.as.BitOrAssignWith.impl(%N, %U.4e4) [symbolic]
// CHECK:STDOUT:   %Int.as.BitOrAssignWith.impl.Op.6c36e2.1: %Int.as.BitOrAssignWith.impl.Op.type.393658.1 = struct_value () [symbolic]
// CHECK:STDOUT:   %ImplicitAs.type.c90: type = facet_type <@ImplicitAs, @ImplicitAs(%i32)> [concrete]
// CHECK:STDOUT:   %To: Core.IntLiteral = symbolic_binding To, 0 [symbolic]
// CHECK:STDOUT:   %Int.d4bbe0.2: type = class_type @Int, @Int(%To) [symbolic]
// CHECK:STDOUT:   %facet_type.82c: type = facet_type <@IntFitsIn, @IntFitsIn(%Int.d4bbe0.2) & @AnyInt> [symbolic]
// CHECK:STDOUT:   %From.c99: %facet_type.82c = symbolic_binding From, 1 [symbolic]
// CHECK:STDOUT:   %From.as_type.as.ImplicitAs.impl.Convert.type.8cd: type = fn_type @From.as_type.as.ImplicitAs.impl.Convert, @From.as_type.as.ImplicitAs.impl(%To, %From.c99) [symbolic]
// CHECK:STDOUT:   %From.as_type.as.ImplicitAs.impl.Convert.cd7: %From.as_type.as.ImplicitAs.impl.Convert.type.8cd = struct_value () [symbolic]
// CHECK:STDOUT:   %Int.as.AnyInt.impl.AsInt.type.a87: type = fn_type @Int.as.AnyInt.impl.AsInt, @Int.as.AnyInt.impl(%N) [symbolic]
// CHECK:STDOUT:   %Int.as.AnyInt.impl.AsInt.d70: %Int.as.AnyInt.impl.AsInt.type.a87 = struct_value () [symbolic]
// CHECK:STDOUT:   %facet_type.a99: type = facet_type <@IntFitsIn, @IntFitsIn(%i32) & @AnyInt> [concrete]
// CHECK:STDOUT:   %custom_witness.633: <witness> = custom_witness (), @IntFitsIn, @IntFitsIn(%i32) [concrete]
// CHECK:STDOUT:   %AnyInt.impl_witness.fe8: <witness> = impl_witness imports.%AnyInt.impl_witness_table, @Int.as.AnyInt.impl(%int_32) [concrete]
// CHECK:STDOUT:   %facet_value: %facet_type.a99 = facet_value %i32, (%custom_witness.633, %AnyInt.impl_witness.fe8) [concrete]
// CHECK:STDOUT:   %ImplicitAs.impl_witness.fb5: <witness> = impl_witness imports.%ImplicitAs.impl_witness_table.21c, @From.as_type.as.ImplicitAs.impl(%int_32, %facet_value) [concrete]
// CHECK:STDOUT:   %ImplicitAs.facet: %ImplicitAs.type.c90 = facet_value %i32, (%ImplicitAs.impl_witness.fb5) [concrete]
// CHECK:STDOUT:   %BitOrAssignWith.type.031: type = facet_type <@BitOrAssignWith, @BitOrAssignWith(%i32)> [concrete]
// CHECK:STDOUT:   %BitOrAssignWith.impl_witness.f32: <witness> = impl_witness imports.%BitOrAssignWith.impl_witness_table, @Int.as.BitOrAssignWith.impl(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %BitOrAssign.facet.a23: %BitOrAssign.type = facet_value %i32, (%BitOrAssignWith.impl_witness.f32) [concrete]
// CHECK:STDOUT:   %a.param_patt.977: %pattern_type.7dc = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.b70: %pattern_type.7dc = wrapper_binding_pattern a, %a.param_patt.977 [concrete]
// CHECK:STDOUT:   %complete_type.0f5: <witness> = complete_type_witness %BitOrWith.type.395 [concrete]
// CHECK:STDOUT:   %complete_type.a56: <witness> = complete_type_witness %ptr.00e [concrete]
// CHECK:STDOUT:   %complete_type.a4c: <witness> = complete_type_witness %BitOrAssignWith.type.fbb [concrete]
// CHECK:STDOUT:   %complete_type.554: <witness> = complete_type_witness %BitOrWith.type.167 [concrete]
// CHECK:STDOUT:   %complete_type.320: <witness> = complete_type_witness %ptr.4a5 [concrete]
// CHECK:STDOUT:   %complete_type.ee2: <witness> = complete_type_witness %BitOrAssignWith.type.062 [concrete]
// CHECK:STDOUT:   %BitOrWith.facet.a47: %BitOrWith.type.e54 = facet_value %i32, (%BitOrWith.impl_witness.2c2) [concrete]
// CHECK:STDOUT:   %BitOrWith.WithSelf.Op.type.cb2: type = fn_type @BitOrWith.WithSelf.Op, @BitOrWith.WithSelf(%i32, %BitOrWith.facet.a47) [concrete]
// CHECK:STDOUT:   %.837: type = fn_type_with_self_type %BitOrWith.WithSelf.Op.type.cb2, %BitOrWith.facet.a47 [concrete]
// CHECK:STDOUT:   %Int.as.BitOrWith.impl.Op.specific_fn.d9a: <specific function> = specific_function %Int.as.BitOrWith.impl.Op.a5d, @Int.as.BitOrWith.impl.Op.1(%int_32) [concrete]
// CHECK:STDOUT:   %complete_type.1b1: <witness> = complete_type_witness %ptr.a17 [concrete]
// CHECK:STDOUT:   %BitOrAssignWith.assoc_type.f2c: type = assoc_entity_type @BitOrAssignWith, @BitOrAssignWith(%i32) [concrete]
// CHECK:STDOUT:   %assoc0.82b: %BitOrAssignWith.assoc_type.f2c = assoc_entity element0, imports.%Core.import_ref.43a [concrete]
// CHECK:STDOUT:   %complete_type.970: <witness> = complete_type_witness %BitOrAssignWith.type.031 [concrete]
// CHECK:STDOUT:   %BitOrAssignWith.facet.be8: %BitOrAssignWith.type.031 = facet_value %i32, (%BitOrAssignWith.impl_witness.f32) [concrete]
// CHECK:STDOUT:   %BitOrAssignWith.WithSelf.Op.type.8f1: type = fn_type @BitOrAssignWith.WithSelf.Op, @BitOrAssignWith.WithSelf(%i32, %BitOrAssignWith.facet.be8) [concrete]
// CHECK:STDOUT:   %.af2: type = fn_type_with_self_type %BitOrAssignWith.WithSelf.Op.type.8f1, %BitOrAssignWith.facet.be8 [concrete]
// CHECK:STDOUT:   %Int.as.BitOrAssignWith.impl.Op.type.afb57c.2: type = fn_type @Int.as.BitOrAssignWith.impl.Op.1, @Int.as.BitOrAssignWith.impl(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %Int.as.BitOrAssignWith.impl.Op.6052d5.2: %Int.as.BitOrAssignWith.impl.Op.type.afb57c.2 = struct_value () [concrete]
// CHECK:STDOUT:   %Int.as.BitOrAssignWith.impl.Op.specific_fn.cb3b0e.1: <specific function> = specific_function %Int.as.BitOrAssignWith.impl.Op.6052d5.2, @Int.as.BitOrAssignWith.impl.Op.1(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core.import_ref.16a: @BitOrWith.WithSelf.%BitOrWith.assoc_type (%BitOrWith.assoc_type.ca1) = import_ref Core//prelude/operators/bitwise, loc{{\d+_\d+}}, loaded [symbolic = @BitOrWith.WithSelf.%assoc1 (constants.%assoc1.c52)]
// CHECK:STDOUT:   %Core.import_ref.9ed: @BitOrWith.WithSelf.%BitOrWith.WithSelf.Op.type (%BitOrWith.WithSelf.Op.type.2a9) = import_ref Core//prelude/operators/bitwise, loc{{\d+_\d+}}, loaded [symbolic = @BitOrWith.WithSelf.%BitOrWith.WithSelf.Op (constants.%BitOrWith.WithSelf.Op.7bc)]
// CHECK:STDOUT:   %Core.import_ref.b28: @BitOrAssignWith.WithSelf.%BitOrAssignWith.assoc_type (%BitOrAssignWith.assoc_type.13c) = import_ref Core//prelude/operators/bitwise, loc{{\d+_\d+}}, loaded [symbolic = @BitOrAssignWith.WithSelf.%assoc0 (constants.%assoc0.5e8)]
// CHECK:STDOUT:   %Core.import_ref.43a: @BitOrAssignWith.WithSelf.%BitOrAssignWith.WithSelf.Op.type (%BitOrAssignWith.WithSelf.Op.type.2e1) = import_ref Core//prelude/operators/bitwise, loc{{\d+_\d+}}, loaded [symbolic = @BitOrAssignWith.WithSelf.%BitOrAssignWith.WithSelf.Op (constants.%BitOrAssignWith.WithSelf.Op.dd2)]
// CHECK:STDOUT:   %Core.import_ref.2a8 = import_ref Core//prelude/operators/bitwise, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %Core.import_ref.543 = import_ref Core//prelude/operators/bitwise, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %Core.import_ref.ebd: type = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.BitOrWith.impl.121.%Int (constants.%Int.d4bbe0.1)]
// CHECK:STDOUT:   %Core.import_ref.98f: @Int.as.BitOrWith.impl.121.%Int.as.BitOrWith.impl.Op.type (%Int.as.BitOrWith.impl.Op.type.c5d) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.BitOrWith.impl.121.%Int.as.BitOrWith.impl.Op (constants.%Int.as.BitOrWith.impl.Op.220)]
// CHECK:STDOUT:   %BitOrWith.impl_witness_table.111 = impl_witness_table (%Core.import_ref.ebd, %Core.import_ref.98f), @Int.as.BitOrWith.impl.121 [concrete]
// CHECK:STDOUT:   %Core.import_ref.ad2: @Int.as.BitOrAssignWith.impl.%Int.as.BitOrAssignWith.impl.Op.type.2 (%Int.as.BitOrAssignWith.impl.Op.type.393658.1) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.BitOrAssignWith.impl.%Int.as.BitOrAssignWith.impl.Op.2 (constants.%Int.as.BitOrAssignWith.impl.Op.6c36e2.1)]
// CHECK:STDOUT:   %BitOrAssignWith.impl_witness_table = impl_witness_table (%Core.import_ref.ad2), @Int.as.BitOrAssignWith.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.6bf: @From.as_type.as.ImplicitAs.impl.%From.as_type.as.ImplicitAs.impl.Convert.type (%From.as_type.as.ImplicitAs.impl.Convert.type.8cd) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @From.as_type.as.ImplicitAs.impl.%From.as_type.as.ImplicitAs.impl.Convert (constants.%From.as_type.as.ImplicitAs.impl.Convert.cd7)]
// CHECK:STDOUT:   %ImplicitAs.impl_witness_table.21c = impl_witness_table (%Core.import_ref.6bf), @From.as_type.as.ImplicitAs.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.47b: Core.IntLiteral = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.AnyInt.impl.%N (constants.%N)]
// CHECK:STDOUT:   %Core.import_ref.115: @Int.as.AnyInt.impl.%Int.as.AnyInt.impl.AsInt.type (%Int.as.AnyInt.impl.AsInt.type.a87) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.AnyInt.impl.%Int.as.AnyInt.impl.AsInt (constants.%Int.as.AnyInt.impl.AsInt.d70)]
// CHECK:STDOUT:   %AnyInt.impl_witness_table = impl_witness_table (%Core.import_ref.47b, %Core.import_ref.115), @Int.as.AnyInt.impl [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestOp(%a.param: %C, %b.param: %C) -> out %return.param: %C {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.ref: %C = name_ref a, %a
// CHECK:STDOUT:   %b.ref: %C = name_ref b, %b
// CHECK:STDOUT:   %impl.elem1: %.7cc = impl_witness_access constants.%BitOrWith.impl_witness.443, element1 [concrete = constants.%C.as.BitOrWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %a.ref, %impl.elem1
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %C.as.BitOrWith.impl.Op.call: init %C to %.loc28_26.1 = call %bound_method(%a.ref, %b.ref)
// CHECK:STDOUT:   return %C.as.BitOrWith.impl.Op.call to %return.param
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestAssign(%a.param: %ptr.00e, %b.param: %C) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.ref: %ptr.00e = name_ref a, %a
// CHECK:STDOUT:   %.loc36: ref %C = deref %a.ref
// CHECK:STDOUT:   %b.ref: %C = name_ref b, %b
// CHECK:STDOUT:   %impl.elem0: %.1b4 = impl_witness_access constants.%BitOrAssignWith.impl_witness.237, element0 [concrete = constants.%C.as.BitOrAssignWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %.loc36, %impl.elem0
// CHECK:STDOUT:   %C.as.BitOrAssignWith.impl.Op.call: init %empty_tuple.type = call %bound_method(%.loc36, %b.ref)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestNamedConstraintOp(%a.param: %D, %b.param: %D) -> out %return.param: %D {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.ref: %D = name_ref a, %a
// CHECK:STDOUT:   %b.ref: %D = name_ref b, %b
// CHECK:STDOUT:   %impl.elem1: %.11b = impl_witness_access constants.%BitOrWith.impl_witness.c1b, element1 [concrete = constants.%D.as.BitOrWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %a.ref, %impl.elem1
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %D.as.BitOrWith.impl.Op.call: init %D to %.loc51_41.1 = call %bound_method(%a.ref, %b.ref)
// CHECK:STDOUT:   return %D.as.BitOrWith.impl.Op.call to %return.param
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestNamedConstraintAssign(%a.param: %ptr.4a5, %b.param: %D) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.ref: %ptr.4a5 = name_ref a, %a
// CHECK:STDOUT:   %.loc59: ref %D = deref %a.ref
// CHECK:STDOUT:   %b.ref: %D = name_ref b, %b
// CHECK:STDOUT:   %impl.elem0: %.21e = impl_witness_access constants.%BitOrAssignWith.impl_witness.65b, element0 [concrete = constants.%D.as.BitOrAssignWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %.loc59, %impl.elem0
// CHECK:STDOUT:   %D.as.BitOrAssignWith.impl.Op.call: init %empty_tuple.type = call %bound_method(%.loc59, %b.ref)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestGenericOp(%T.loc63_19.2: %BitOr.type) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %BitOrWith.type.loc65_12.2: type = facet_type <@BitOrWith, @BitOrWith(%T.as_type.loc63_36.1)> [symbolic = %BitOrWith.type.loc65_12.2 (constants.%BitOrWith.type.c79c3a.2)]
// CHECK:STDOUT:   %require_complete.loc65: <witness> = require_complete_type %BitOrWith.type.loc65_12.2 [symbolic = %require_complete.loc65 (constants.%require_complete.288)]
// CHECK:STDOUT:   %BitOrWith.assoc_type: type = assoc_entity_type @BitOrWith, @BitOrWith(%T.as_type.loc63_36.1) [symbolic = %BitOrWith.assoc_type (constants.%BitOrWith.assoc_type.0e2e51.2)]
// CHECK:STDOUT:   %assoc1: @TestGenericOp.%BitOrWith.assoc_type (%BitOrWith.assoc_type.0e2e51.2) = assoc_entity element1, imports.%Core.import_ref.9ed [symbolic = %assoc1 (constants.%assoc1.4bbafe.2)]
// CHECK:STDOUT:   %BitOrWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc63_19.1, @BitOrWith, @BitOrWith(%T.as_type.loc63_36.1) [symbolic = %BitOrWith.lookup_impl_witness (constants.%BitOrWith.lookup_impl_witness.c94d11.2)]
// CHECK:STDOUT:   %BitOrWith.facet: @TestGenericOp.%BitOrWith.type.loc65_12.2 (%BitOrWith.type.c79c3a.2) = facet_value %T.as_type.loc63_36.1, (%BitOrWith.lookup_impl_witness) [symbolic = %BitOrWith.facet (constants.%BitOrWith.facet.064)]
// CHECK:STDOUT:   %BitOrWith.WithSelf.Op.type: type = fn_type @BitOrWith.WithSelf.Op, @BitOrWith.WithSelf(%T.as_type.loc63_36.1, %BitOrWith.facet) [symbolic = %BitOrWith.WithSelf.Op.type (constants.%BitOrWith.WithSelf.Op.type.b07)]
// CHECK:STDOUT:   %.loc65_12.2: type = fn_type_with_self_type %BitOrWith.WithSelf.Op.type, %BitOrWith.facet [symbolic = %.loc65_12.2 (constants.%.40c)]
// CHECK:STDOUT:   %impl.elem1.loc65_12.2: @TestGenericOp.%.loc65_12.2 (%.40c) = impl_witness_access %BitOrWith.lookup_impl_witness, element1 [symbolic = %impl.elem1.loc65_12.2 (constants.%impl.elem1.8a8)]
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2: <specific function> = specific_impl_function %impl.elem1.loc65_12.2, @BitOrWith.WithSelf.Op(%T.as_type.loc63_36.1, %BitOrWith.facet) [symbolic = %specific_impl_fn.loc65_12.2 (constants.%specific_impl_fn.66a)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%a.param: @TestGenericOp.%T.as_type.loc63_36.1 (%T.as_type.558), %b.param: @TestGenericOp.%T.as_type.loc63_36.1 (%T.as_type.558)) -> out %return.param: @TestGenericOp.%T.as_type.loc63_36.1 (%T.as_type.558) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %a.ref: @TestGenericOp.%T.as_type.loc63_36.1 (%T.as_type.558) = name_ref a, %a
// CHECK:STDOUT:     %b.ref: @TestGenericOp.%T.as_type.loc63_36.1 (%T.as_type.558) = name_ref b, %b
// CHECK:STDOUT:     %BitOrWith.type.loc65_12.1: type = facet_type <@BitOrWith, @BitOrWith(constants.%T.as_type.558)> [symbolic = %BitOrWith.type.loc65_12.2 (constants.%BitOrWith.type.c79c3a.2)]
// CHECK:STDOUT:     %.loc65_12.1: @TestGenericOp.%BitOrWith.assoc_type (%BitOrWith.assoc_type.0e2e51.2) = specific_constant imports.%Core.import_ref.16a, @BitOrWith.WithSelf(constants.%T.as_type.558, constants.%Self.5f3) [symbolic = %assoc1 (constants.%assoc1.4bbafe.2)]
// CHECK:STDOUT:     %Op.ref: @TestGenericOp.%BitOrWith.assoc_type (%BitOrWith.assoc_type.0e2e51.2) = name_ref Op, %.loc65_12.1 [symbolic = %assoc1 (constants.%assoc1.4bbafe.2)]
// CHECK:STDOUT:     %impl.elem1.loc65_12.1: @TestGenericOp.%.loc65_12.2 (%.40c) = impl_witness_access constants.%BitOrWith.lookup_impl_witness.c94d11.2, element1 [symbolic = %impl.elem1.loc65_12.2 (constants.%impl.elem1.8a8)]
// CHECK:STDOUT:     %bound_method.loc65_12.1: <bound method> = bound_method %a.ref, %impl.elem1.loc65_12.1
// CHECK:STDOUT:     %specific_impl_fn.loc65_12.1: <specific function> = specific_impl_function %impl.elem1.loc65_12.1, @BitOrWith.WithSelf.Op(constants.%T.as_type.558, constants.%BitOrWith.facet.064) [symbolic = %specific_impl_fn.loc65_12.2 (constants.%specific_impl_fn.66a)]
// CHECK:STDOUT:     %bound_method.loc65_12.2: <bound method> = bound_method %a.ref, %specific_impl_fn.loc65_12.1
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %BitOrWith.WithSelf.Op.call: init @TestGenericOp.%T.as_type.loc63_36.1 (%T.as_type.558) to %.loc63_48.1 = call %bound_method.loc65_12.2(%a.ref, %b.ref)
// CHECK:STDOUT:     return %BitOrWith.WithSelf.Op.call to %return.param
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestGenericAssign(%T.loc69_23.2: %BitOrAssign.type) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %BitOrAssignWith.type.loc71_6.2: type = facet_type <@BitOrAssignWith, @BitOrAssignWith(%T.as_type.loc69_47.1)> [symbolic = %BitOrAssignWith.type.loc71_6.2 (constants.%BitOrAssignWith.type.688e6f.2)]
// CHECK:STDOUT:   %require_complete.loc71: <witness> = require_complete_type %BitOrAssignWith.type.loc71_6.2 [symbolic = %require_complete.loc71 (constants.%require_complete.eddcfe.2)]
// CHECK:STDOUT:   %BitOrAssignWith.assoc_type: type = assoc_entity_type @BitOrAssignWith, @BitOrAssignWith(%T.as_type.loc69_47.1) [symbolic = %BitOrAssignWith.assoc_type (constants.%BitOrAssignWith.assoc_type.8797a2.2)]
// CHECK:STDOUT:   %assoc0: @TestGenericAssign.%BitOrAssignWith.assoc_type (%BitOrAssignWith.assoc_type.8797a2.2) = assoc_entity element0, imports.%Core.import_ref.43a [symbolic = %assoc0 (constants.%assoc0.24da52.2)]
// CHECK:STDOUT:   %BitOrAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc69_23.1, @BitOrAssignWith, @BitOrAssignWith(%T.as_type.loc69_47.1) [symbolic = %BitOrAssignWith.lookup_impl_witness (constants.%BitOrAssignWith.lookup_impl_witness)]
// CHECK:STDOUT:   %BitOrAssignWith.facet: @TestGenericAssign.%BitOrAssignWith.type.loc71_6.2 (%BitOrAssignWith.type.688e6f.2) = facet_value %T.as_type.loc69_47.1, (%BitOrAssignWith.lookup_impl_witness) [symbolic = %BitOrAssignWith.facet (constants.%BitOrAssignWith.facet.686)]
// CHECK:STDOUT:   %BitOrAssignWith.WithSelf.Op.type: type = fn_type @BitOrAssignWith.WithSelf.Op, @BitOrAssignWith.WithSelf(%T.as_type.loc69_47.1, %BitOrAssignWith.facet) [symbolic = %BitOrAssignWith.WithSelf.Op.type (constants.%BitOrAssignWith.WithSelf.Op.type.750)]
// CHECK:STDOUT:   %.loc71_6.2: type = fn_type_with_self_type %BitOrAssignWith.WithSelf.Op.type, %BitOrAssignWith.facet [symbolic = %.loc71_6.2 (constants.%.ff6)]
// CHECK:STDOUT:   %impl.elem0.loc71_6.2: @TestGenericAssign.%.loc71_6.2 (%.ff6) = impl_witness_access %BitOrAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc71_6.2 (constants.%impl.elem0.4ec)]
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2: <specific function> = specific_impl_function %impl.elem0.loc71_6.2, @BitOrAssignWith.WithSelf.Op(%T.as_type.loc69_47.1, %BitOrAssignWith.facet) [symbolic = %specific_impl_fn.loc71_6.2 (constants.%specific_impl_fn.6b7)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%a.param: @TestGenericAssign.%ptr.loc69_47.1 (%ptr.ac0), %b.param: @TestGenericAssign.%T.as_type.loc69_47.1 (%T.as_type.f81)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %a.ref: @TestGenericAssign.%ptr.loc69_47.1 (%ptr.ac0) = name_ref a, %a
// CHECK:STDOUT:     %.loc71_3: ref @TestGenericAssign.%T.as_type.loc69_47.1 (%T.as_type.f81) = deref %a.ref
// CHECK:STDOUT:     %b.ref: @TestGenericAssign.%T.as_type.loc69_47.1 (%T.as_type.f81) = name_ref b, %b
// CHECK:STDOUT:     %BitOrAssignWith.type.loc71_6.1: type = facet_type <@BitOrAssignWith, @BitOrAssignWith(constants.%T.as_type.f81)> [symbolic = %BitOrAssignWith.type.loc71_6.2 (constants.%BitOrAssignWith.type.688e6f.2)]
// CHECK:STDOUT:     %.loc71_6.1: @TestGenericAssign.%BitOrAssignWith.assoc_type (%BitOrAssignWith.assoc_type.8797a2.2) = specific_constant imports.%Core.import_ref.b28, @BitOrAssignWith.WithSelf(constants.%T.as_type.f81, constants.%Self.ae2) [symbolic = %assoc0 (constants.%assoc0.24da52.2)]
// CHECK:STDOUT:     %Op.ref: @TestGenericAssign.%BitOrAssignWith.assoc_type (%BitOrAssignWith.assoc_type.8797a2.2) = name_ref Op, %.loc71_6.1 [symbolic = %assoc0 (constants.%assoc0.24da52.2)]
// CHECK:STDOUT:     %impl.elem0.loc71_6.1: @TestGenericAssign.%.loc71_6.2 (%.ff6) = impl_witness_access constants.%BitOrAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc71_6.2 (constants.%impl.elem0.4ec)]
// CHECK:STDOUT:     %bound_method.loc71_6.1: <bound method> = bound_method %.loc71_3, %impl.elem0.loc71_6.1
// CHECK:STDOUT:     %specific_impl_fn.loc71_6.1: <specific function> = specific_impl_function %impl.elem0.loc71_6.1, @BitOrAssignWith.WithSelf.Op(constants.%T.as_type.f81, constants.%BitOrAssignWith.facet.686) [symbolic = %specific_impl_fn.loc71_6.2 (constants.%specific_impl_fn.6b7)]
// CHECK:STDOUT:     %bound_method.loc71_6.2: <bound method> = bound_method %.loc71_3, %specific_impl_fn.loc71_6.1
// CHECK:STDOUT:     %BitOrAssignWith.WithSelf.Op.call: init %empty_tuple.type = call %bound_method.loc71_6.2(%.loc71_3, %b.ref)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%T.e22) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.e3d
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%T.e22
// CHECK:STDOUT:   %T.as_type.loc63_36.1 => constants.%T.as_type.558
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.106
// CHECK:STDOUT:   %a.param_patt.loc63_34.2 => constants.%a.param_patt.259
// CHECK:STDOUT:   %a.patt.loc63_34.2 => constants.%a.patt.2e6
// CHECK:STDOUT:   %b.param_patt.loc63_40.2 => constants.%b.param_patt.d9e
// CHECK:STDOUT:   %b.patt.loc63_40.2 => constants.%b.patt.ea8
// CHECK:STDOUT:   %.loc63_48.2 => constants.%.d92
// CHECK:STDOUT:   %return.param_patt.loc63_48.2 => constants.%return.param_patt.92b
// CHECK:STDOUT:   %return.patt.loc63_45.2 => constants.%return.patt.aa5
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%T.567) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.10d
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%T.567
// CHECK:STDOUT:   %T.as_type.loc69_47.1 => constants.%T.as_type.f81
// CHECK:STDOUT:   %ptr.loc69_47.1 => constants.%ptr.ac0
// CHECK:STDOUT:   %pattern_type.loc69_44 => constants.%pattern_type.fe9
// CHECK:STDOUT:   %a.param_patt.loc69_44.2 => constants.%a.param_patt.bde
// CHECK:STDOUT:   %a.patt.loc69_44.2 => constants.%a.patt.f85
// CHECK:STDOUT:   %pattern_type.loc69_51 => constants.%pattern_type.557
// CHECK:STDOUT:   %b.param_patt.loc69_51.2 => constants.%b.param_patt.61b
// CHECK:STDOUT:   %b.patt.loc69_51.2 => constants.%b.patt.5de
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%BitOr.facet.fca) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.e3d
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%BitOr.facet.fca
// CHECK:STDOUT:   %T.as_type.loc63_36.1 => constants.%C
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.4a7
// CHECK:STDOUT:   %a.param_patt.loc63_34.2 => constants.%a.param_patt.2a5
// CHECK:STDOUT:   %a.patt.loc63_34.2 => constants.%a.patt.a30
// CHECK:STDOUT:   %b.param_patt.loc63_40.2 => constants.%b.param_patt.45f
// CHECK:STDOUT:   %b.patt.loc63_40.2 => constants.%b.patt.562
// CHECK:STDOUT:   %.loc63_48.2 => constants.%.79c
// CHECK:STDOUT:   %return.param_patt.loc63_48.2 => constants.%return.param_patt.415
// CHECK:STDOUT:   %return.patt.loc63_45.2 => constants.%return.patt.340
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc63 => constants.%complete_type.357
// CHECK:STDOUT:   %BitOrWith.type.loc65_12.2 => constants.%BitOrWith.type.395
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.0f5
// CHECK:STDOUT:   %BitOrWith.assoc_type => constants.%BitOrWith.assoc_type.a18
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.efe
// CHECK:STDOUT:   %BitOrWith.lookup_impl_witness => constants.%BitOrWith.impl_witness.443
// CHECK:STDOUT:   %BitOrWith.facet => constants.%BitOrWith.facet.0d6
// CHECK:STDOUT:   %BitOrWith.WithSelf.Op.type => constants.%BitOrWith.WithSelf.Op.type.ed3
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.7cc
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%C.as.BitOrWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%C.as.BitOrWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%BitOrAssign.facet.491) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.10d
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%BitOrAssign.facet.491
// CHECK:STDOUT:   %T.as_type.loc69_47.1 => constants.%C
// CHECK:STDOUT:   %ptr.loc69_47.1 => constants.%ptr.00e
// CHECK:STDOUT:   %pattern_type.loc69_44 => constants.%pattern_type.842
// CHECK:STDOUT:   %a.param_patt.loc69_44.2 => constants.%a.param_patt.4fa
// CHECK:STDOUT:   %a.patt.loc69_44.2 => constants.%a.patt.eba
// CHECK:STDOUT:   %pattern_type.loc69_51 => constants.%pattern_type.4a7
// CHECK:STDOUT:   %b.param_patt.loc69_51.2 => constants.%b.param_patt.45f
// CHECK:STDOUT:   %b.patt.loc69_51.2 => constants.%b.patt.562
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc69_44 => constants.%complete_type.a56
// CHECK:STDOUT:   %require_complete.loc69_51 => constants.%complete_type.357
// CHECK:STDOUT:   %BitOrAssignWith.type.loc71_6.2 => constants.%BitOrAssignWith.type.fbb
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.a4c
// CHECK:STDOUT:   %BitOrAssignWith.assoc_type => constants.%BitOrAssignWith.assoc_type.57a
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.420
// CHECK:STDOUT:   %BitOrAssignWith.lookup_impl_witness => constants.%BitOrAssignWith.impl_witness.237
// CHECK:STDOUT:   %BitOrAssignWith.facet => constants.%BitOrAssignWith.facet.a84
// CHECK:STDOUT:   %BitOrAssignWith.WithSelf.Op.type => constants.%BitOrAssignWith.WithSelf.Op.type.45b
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.1b4
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%C.as.BitOrAssignWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%C.as.BitOrAssignWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%BitOr.facet.a89) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.e3d
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%BitOr.facet.a89
// CHECK:STDOUT:   %T.as_type.loc63_36.1 => constants.%D
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.331
// CHECK:STDOUT:   %a.param_patt.loc63_34.2 => constants.%a.param_patt.d0e
// CHECK:STDOUT:   %a.patt.loc63_34.2 => constants.%a.patt.ec5
// CHECK:STDOUT:   %b.param_patt.loc63_40.2 => constants.%b.param_patt.110
// CHECK:STDOUT:   %b.patt.loc63_40.2 => constants.%b.patt.14c
// CHECK:STDOUT:   %.loc63_48.2 => constants.%.84d
// CHECK:STDOUT:   %return.param_patt.loc63_48.2 => constants.%return.param_patt.835
// CHECK:STDOUT:   %return.patt.loc63_45.2 => constants.%return.patt.5ef
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc63 => constants.%complete_type.357
// CHECK:STDOUT:   %BitOrWith.type.loc65_12.2 => constants.%BitOrWith.type.167
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.554
// CHECK:STDOUT:   %BitOrWith.assoc_type => constants.%BitOrWith.assoc_type.35d
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.339
// CHECK:STDOUT:   %BitOrWith.lookup_impl_witness => constants.%BitOrWith.impl_witness.c1b
// CHECK:STDOUT:   %BitOrWith.facet => constants.%BitOrWith.facet.d78
// CHECK:STDOUT:   %BitOrWith.WithSelf.Op.type => constants.%BitOrWith.WithSelf.Op.type.f36
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.11b
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%D.as.BitOrWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%D.as.BitOrWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%BitOrAssign.facet.a76) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.10d
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%BitOrAssign.facet.a76
// CHECK:STDOUT:   %T.as_type.loc69_47.1 => constants.%D
// CHECK:STDOUT:   %ptr.loc69_47.1 => constants.%ptr.4a5
// CHECK:STDOUT:   %pattern_type.loc69_44 => constants.%pattern_type.ceb
// CHECK:STDOUT:   %a.param_patt.loc69_44.2 => constants.%a.param_patt.609
// CHECK:STDOUT:   %a.patt.loc69_44.2 => constants.%a.patt.fac
// CHECK:STDOUT:   %pattern_type.loc69_51 => constants.%pattern_type.331
// CHECK:STDOUT:   %b.param_patt.loc69_51.2 => constants.%b.param_patt.110
// CHECK:STDOUT:   %b.patt.loc69_51.2 => constants.%b.patt.14c
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc69_44 => constants.%complete_type.320
// CHECK:STDOUT:   %require_complete.loc69_51 => constants.%complete_type.357
// CHECK:STDOUT:   %BitOrAssignWith.type.loc71_6.2 => constants.%BitOrAssignWith.type.062
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.ee2
// CHECK:STDOUT:   %BitOrAssignWith.assoc_type => constants.%BitOrAssignWith.assoc_type.2dc
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.5c0
// CHECK:STDOUT:   %BitOrAssignWith.lookup_impl_witness => constants.%BitOrAssignWith.impl_witness.65b
// CHECK:STDOUT:   %BitOrAssignWith.facet => constants.%BitOrAssignWith.facet.1a3
// CHECK:STDOUT:   %BitOrAssignWith.WithSelf.Op.type => constants.%BitOrAssignWith.WithSelf.Op.type.876
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.21e
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%D.as.BitOrAssignWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%D.as.BitOrAssignWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%BitOr.facet.27e) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.e3d
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%BitOr.facet.27e
// CHECK:STDOUT:   %T.as_type.loc63_36.1 => constants.%i32
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.d94
// CHECK:STDOUT:   %a.param_patt.loc63_34.2 => constants.%a.param_patt.076
// CHECK:STDOUT:   %a.patt.loc63_34.2 => constants.%a.patt.96f
// CHECK:STDOUT:   %b.param_patt.loc63_40.2 => constants.%b.param_patt.1a2
// CHECK:STDOUT:   %b.patt.loc63_40.2 => constants.%b.patt.3ca
// CHECK:STDOUT:   %.loc63_48.2 => constants.%.0b3
// CHECK:STDOUT:   %return.param_patt.loc63_48.2 => constants.%return.param_patt.299
// CHECK:STDOUT:   %return.patt.loc63_45.2 => constants.%return.patt.6fa
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc63 => constants.%complete_type.f8a
// CHECK:STDOUT:   %BitOrWith.type.loc65_12.2 => constants.%BitOrWith.type.e54
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.8aa
// CHECK:STDOUT:   %BitOrWith.assoc_type => constants.%BitOrWith.assoc_type.e85
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.2d8
// CHECK:STDOUT:   %BitOrWith.lookup_impl_witness => constants.%BitOrWith.impl_witness.2c2
// CHECK:STDOUT:   %BitOrWith.facet => constants.%BitOrWith.facet.a47
// CHECK:STDOUT:   %BitOrWith.WithSelf.Op.type => constants.%BitOrWith.WithSelf.Op.type.cb2
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.837
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%Int.as.BitOrWith.impl.Op.a5d
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%Int.as.BitOrWith.impl.Op.specific_fn.d9a
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%BitOrAssign.facet.a23) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.10d
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%BitOrAssign.facet.a23
// CHECK:STDOUT:   %T.as_type.loc69_47.1 => constants.%i32
// CHECK:STDOUT:   %ptr.loc69_47.1 => constants.%ptr.a17
// CHECK:STDOUT:   %pattern_type.loc69_44 => constants.%pattern_type.7dc
// CHECK:STDOUT:   %a.param_patt.loc69_44.2 => constants.%a.param_patt.977
// CHECK:STDOUT:   %a.patt.loc69_44.2 => constants.%a.patt.b70
// CHECK:STDOUT:   %pattern_type.loc69_51 => constants.%pattern_type.d94
// CHECK:STDOUT:   %b.param_patt.loc69_51.2 => constants.%b.param_patt.1a2
// CHECK:STDOUT:   %b.patt.loc69_51.2 => constants.%b.patt.3ca
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc69_44 => constants.%complete_type.1b1
// CHECK:STDOUT:   %require_complete.loc69_51 => constants.%complete_type.f8a
// CHECK:STDOUT:   %BitOrAssignWith.type.loc71_6.2 => constants.%BitOrAssignWith.type.031
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.970
// CHECK:STDOUT:   %BitOrAssignWith.assoc_type => constants.%BitOrAssignWith.assoc_type.f2c
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.82b
// CHECK:STDOUT:   %BitOrAssignWith.lookup_impl_witness => constants.%BitOrAssignWith.impl_witness.f32
// CHECK:STDOUT:   %BitOrAssignWith.facet => constants.%BitOrAssignWith.facet.be8
// CHECK:STDOUT:   %BitOrAssignWith.WithSelf.Op.type => constants.%BitOrAssignWith.WithSelf.Op.type.8f1
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.af2
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%Int.as.BitOrAssignWith.impl.Op.6052d5.2
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%Int.as.BitOrAssignWith.impl.Op.specific_fn.cb3b0e.1
// CHECK:STDOUT: }
// CHECK:STDOUT:
