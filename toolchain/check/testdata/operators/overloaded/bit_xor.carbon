// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/full.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/operators/overloaded/bit_xor.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/operators/overloaded/bit_xor.carbon

// This file was generated from binary_op.carbon.tmpl. Run make_tests.sh to regenerate.

package User;

class C {};

impl C as Core.BitXorWith(C) where .Result = C {
  fn Op(unused self: C, unused other: C) -> C {
    return {};
  }
}
impl C as Core.BitXorAssignWith(C) {
  fn Op(unused ref self: C, unused other: C) {}
}

fn TestOp(a: C, b: C) -> C {
  //@dump-sem-ir-begin
  return a ^ b;
  //@dump-sem-ir-end
}

fn TestAssign(a: C*, b: C) {
  //@dump-sem-ir-begin
  *a ^= b;
  //@dump-sem-ir-end
}

class D {};

impl D as Core.BitXor {
  fn Op(unused self: D, unused other: D) -> D {
    return {};
  }
}
impl D as Core.BitXorAssign {
  fn Op(unused ref self: D, unused other: D) {}
}

fn TestNamedConstraintOp(a: D, b: D) -> D {
  //@dump-sem-ir-begin
  return a ^ b;
  //@dump-sem-ir-end
}

fn TestNamedConstraintAssign(a: D*, b: D) {
  //@dump-sem-ir-begin
  *a ^= b;
  //@dump-sem-ir-end
}

fn TestGenericOp[T: Core.BitXor](a: T, b: T) -> T {
  //@dump-sem-ir-begin
  return a ^ b;
  //@dump-sem-ir-end
}

fn TestGenericAssign[T: Core.BitXorAssign](a: T*, b: T) {
  //@dump-sem-ir-begin
  *a ^= b;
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

// CHECK:STDOUT: --- bit_xor.carbon = $bit_xor
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %C: type = class_type @C [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %complete_type.357: <witness> = complete_type_witness %empty_struct_type [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %Other: type = symbolic_binding Other, 0 [symbolic]
// CHECK:STDOUT:   %BitXorWith.type.0cf: type = facet_type <@BitXorWith, @BitXorWith(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.57b: %BitXorWith.type.0cf = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %BitXorWith.assoc_type.b45: type = assoc_entity_type @BitXorWith, @BitXorWith(%Other) [symbolic]
// CHECK:STDOUT:   %assoc1.1fa: %BitXorWith.assoc_type.b45 = assoc_entity element1, imports.%Core.Op.a36 [symbolic]
// CHECK:STDOUT:   %BitXorWith.WithSelf.Op.type.c1c: type = fn_type @BitXorWith.WithSelf.Op, @BitXorWith.WithSelf(%Other, %Self.57b) [symbolic]
// CHECK:STDOUT:   %BitXorWith.WithSelf.Op.0e8: %BitXorWith.WithSelf.Op.type.c1c = struct_value () [symbolic]
// CHECK:STDOUT:   %BitXorWith.type.fdf: type = facet_type <@BitXorWith, @BitXorWith(%C)> [concrete]
// CHECK:STDOUT:   %BitXorWith.assoc_type.2ce: type = assoc_entity_type @BitXorWith, @BitXorWith(%C) [concrete]
// CHECK:STDOUT:   %assoc1.456: %BitXorWith.assoc_type.2ce = assoc_entity element1, imports.%Core.Op.a36 [concrete]
// CHECK:STDOUT:   %BitXorWith.impl_witness.9b3: <witness> = impl_witness @C.as.BitXorWith.impl.%BitXorWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %pattern_type.4a7: type = pattern_type %C [concrete]
// CHECK:STDOUT:   %.79c3: Core.Form = init_form %C [concrete]
// CHECK:STDOUT:   %return.param_patt.415: %pattern_type.4a7 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.340: %pattern_type.4a7 = return_slot_pattern %return.param_patt.415, %C [concrete]
// CHECK:STDOUT:   %C.as.BitXorWith.impl.Op.type: type = fn_type @C.as.BitXorWith.impl.Op [concrete]
// CHECK:STDOUT:   %C.as.BitXorWith.impl.Op: %C.as.BitXorWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %BitXorWith.facet.d4a: %BitXorWith.type.fdf = facet_value %C, (%BitXorWith.impl_witness.9b3) [concrete]
// CHECK:STDOUT:   %BitXorWith.WithSelf.Op.type.0e1: type = fn_type @BitXorWith.WithSelf.Op, @BitXorWith.WithSelf(%C, %BitXorWith.facet.d4a) [concrete]
// CHECK:STDOUT:   %BitXorAssignWith.type.476: type = facet_type <@BitXorAssignWith, @BitXorAssignWith(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.8d4: %BitXorAssignWith.type.476 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %BitXorAssignWith.assoc_type.832: type = assoc_entity_type @BitXorAssignWith, @BitXorAssignWith(%Other) [symbolic]
// CHECK:STDOUT:   %assoc0.0d0: %BitXorAssignWith.assoc_type.832 = assoc_entity element0, imports.%Core.Op.742 [symbolic]
// CHECK:STDOUT:   %BitXorAssignWith.WithSelf.Op.type.9b0: type = fn_type @BitXorAssignWith.WithSelf.Op, @BitXorAssignWith.WithSelf(%Other, %Self.8d4) [symbolic]
// CHECK:STDOUT:   %BitXorAssignWith.WithSelf.Op.179: %BitXorAssignWith.WithSelf.Op.type.9b0 = struct_value () [symbolic]
// CHECK:STDOUT:   %BitXorAssignWith.type.2b7: type = facet_type <@BitXorAssignWith, @BitXorAssignWith(%C)> [concrete]
// CHECK:STDOUT:   %BitXorAssignWith.impl_witness.02a: <witness> = impl_witness @C.as.BitXorAssignWith.impl.%BitXorAssignWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %BitXorAssignWith.assoc_type.ec9: type = assoc_entity_type @BitXorAssignWith, @BitXorAssignWith(%C) [concrete]
// CHECK:STDOUT:   %assoc0.233: %BitXorAssignWith.assoc_type.ec9 = assoc_entity element0, imports.%Core.Op.742 [concrete]
// CHECK:STDOUT:   %C.as.BitXorAssignWith.impl.Op.type: type = fn_type @C.as.BitXorAssignWith.impl.Op [concrete]
// CHECK:STDOUT:   %C.as.BitXorAssignWith.impl.Op: %C.as.BitXorAssignWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %BitXorAssignWith.facet.c34: %BitXorAssignWith.type.2b7 = facet_value %C, (%BitXorAssignWith.impl_witness.02a) [concrete]
// CHECK:STDOUT:   %BitXorAssignWith.WithSelf.Op.type.c3f: type = fn_type @BitXorAssignWith.WithSelf.Op, @BitXorAssignWith.WithSelf(%C, %BitXorAssignWith.facet.c34) [concrete]
// CHECK:STDOUT:   %a.param_patt.2a5: %pattern_type.4a7 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.a30: %pattern_type.4a7 = wrapper_binding_pattern a, %a.param_patt.2a5 [concrete]
// CHECK:STDOUT:   %b.param_patt.45f: %pattern_type.4a7 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.562: %pattern_type.4a7 = wrapper_binding_pattern b, %b.param_patt.45f [concrete]
// CHECK:STDOUT:   %.fbd: type = fn_type_with_self_type %BitXorWith.WithSelf.Op.type.0e1, %BitXorWith.facet.d4a [concrete]
// CHECK:STDOUT:   %ptr.00e: type = ptr_type %C [concrete]
// CHECK:STDOUT:   %pattern_type.842: type = pattern_type %ptr.00e [concrete]
// CHECK:STDOUT:   %a.param_patt.4fa: %pattern_type.842 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.eba: %pattern_type.842 = wrapper_binding_pattern a, %a.param_patt.4fa [concrete]
// CHECK:STDOUT:   %.1fc: type = fn_type_with_self_type %BitXorAssignWith.WithSelf.Op.type.c3f, %BitXorAssignWith.facet.c34 [concrete]
// CHECK:STDOUT:   %D: type = class_type @D [concrete]
// CHECK:STDOUT:   %BitXor.type: type = facet_type <@BitXor> [concrete]
// CHECK:STDOUT:   %BitXorWith.impl_witness.3e3: <witness> = impl_witness @D.as.BitXorWith.impl.%BitXorWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %pattern_type.331: type = pattern_type %D [concrete]
// CHECK:STDOUT:   %.84d: Core.Form = init_form %D [concrete]
// CHECK:STDOUT:   %return.param_patt.835: %pattern_type.331 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.5ef: %pattern_type.331 = return_slot_pattern %return.param_patt.835, %D [concrete]
// CHECK:STDOUT:   %D.as.BitXorWith.impl.Op.type: type = fn_type @D.as.BitXorWith.impl.Op [concrete]
// CHECK:STDOUT:   %D.as.BitXorWith.impl.Op: %D.as.BitXorWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %BitXorWith.type.d0a: type = facet_type <@BitXorWith, @BitXorWith(%D)> [concrete]
// CHECK:STDOUT:   %BitXorWith.facet.dcf: %BitXorWith.type.d0a = facet_value %D, (%BitXorWith.impl_witness.3e3) [concrete]
// CHECK:STDOUT:   %BitXorWith.assoc_type.a37: type = assoc_entity_type @BitXorWith, @BitXorWith(%D) [concrete]
// CHECK:STDOUT:   %BitXorWith.WithSelf.Op.type.3f2: type = fn_type @BitXorWith.WithSelf.Op, @BitXorWith.WithSelf(%D, %BitXorWith.facet.dcf) [concrete]
// CHECK:STDOUT:   %assoc1.bf4: %BitXorWith.assoc_type.a37 = assoc_entity element1, imports.%Core.Op.a36 [concrete]
// CHECK:STDOUT:   %BitXorAssign.type: type = facet_type <@BitXorAssign> [concrete]
// CHECK:STDOUT:   %BitXorAssignWith.impl_witness.96d: <witness> = impl_witness @D.as.BitXorAssignWith.impl.%BitXorAssignWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %D.as.BitXorAssignWith.impl.Op.type: type = fn_type @D.as.BitXorAssignWith.impl.Op [concrete]
// CHECK:STDOUT:   %D.as.BitXorAssignWith.impl.Op: %D.as.BitXorAssignWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %BitXorAssignWith.type.be7: type = facet_type <@BitXorAssignWith, @BitXorAssignWith(%D)> [concrete]
// CHECK:STDOUT:   %BitXorAssignWith.facet.808: %BitXorAssignWith.type.be7 = facet_value %D, (%BitXorAssignWith.impl_witness.96d) [concrete]
// CHECK:STDOUT:   %BitXorAssignWith.WithSelf.Op.type.ab6: type = fn_type @BitXorAssignWith.WithSelf.Op, @BitXorAssignWith.WithSelf(%D, %BitXorAssignWith.facet.808) [concrete]
// CHECK:STDOUT:   %BitXorAssignWith.assoc_type.545: type = assoc_entity_type @BitXorAssignWith, @BitXorAssignWith(%D) [concrete]
// CHECK:STDOUT:   %assoc0.a77: %BitXorAssignWith.assoc_type.545 = assoc_entity element0, imports.%Core.Op.742 [concrete]
// CHECK:STDOUT:   %a.param_patt.d0e: %pattern_type.331 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.ec5: %pattern_type.331 = wrapper_binding_pattern a, %a.param_patt.d0e [concrete]
// CHECK:STDOUT:   %b.param_patt.110: %pattern_type.331 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.14c: %pattern_type.331 = wrapper_binding_pattern b, %b.param_patt.110 [concrete]
// CHECK:STDOUT:   %.4f9: type = fn_type_with_self_type %BitXorWith.WithSelf.Op.type.3f2, %BitXorWith.facet.dcf [concrete]
// CHECK:STDOUT:   %ptr.4a5: type = ptr_type %D [concrete]
// CHECK:STDOUT:   %pattern_type.ceb: type = pattern_type %ptr.4a5 [concrete]
// CHECK:STDOUT:   %a.param_patt.609: %pattern_type.ceb = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.fac: %pattern_type.ceb = wrapper_binding_pattern a, %a.param_patt.609 [concrete]
// CHECK:STDOUT:   %.8d5: type = fn_type_with_self_type %BitXorAssignWith.WithSelf.Op.type.ab6, %BitXorAssignWith.facet.808 [concrete]
// CHECK:STDOUT:   %pattern_type.5b8: type = pattern_type %BitXor.type [concrete]
// CHECK:STDOUT:   %T.patt.a7e: %pattern_type.5b8 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.4f0: %BitXor.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.501: type = facet_access_type %T.4f0 [symbolic]
// CHECK:STDOUT:   %pattern_type.6ab: type = pattern_type %T.as_type.501 [symbolic]
// CHECK:STDOUT:   %a.param_patt.e8d: %pattern_type.6ab = value_param_pattern [symbolic]
// CHECK:STDOUT:   %a.patt.c6f: %pattern_type.6ab = wrapper_binding_pattern a, %a.param_patt.e8d [symbolic]
// CHECK:STDOUT:   %b.param_patt.7ec: %pattern_type.6ab = value_param_pattern [symbolic]
// CHECK:STDOUT:   %b.patt.996: %pattern_type.6ab = wrapper_binding_pattern b, %b.param_patt.7ec [symbolic]
// CHECK:STDOUT:   %.569: Core.Form = init_form %T.as_type.501 [symbolic]
// CHECK:STDOUT:   %return.param_patt.d37: %pattern_type.6ab = out_param_pattern [symbolic]
// CHECK:STDOUT:   %return.patt.26e: %pattern_type.6ab = return_slot_pattern %return.param_patt.d37, %T.as_type.501 [symbolic]
// CHECK:STDOUT:   %BitXorWith.type.454b24.2: type = facet_type <@BitXorWith, @BitXorWith(%T.as_type.501)> [symbolic]
// CHECK:STDOUT:   %BitXorWith.assoc_type.2b290a.2: type = assoc_entity_type @BitXorWith, @BitXorWith(%T.as_type.501) [symbolic]
// CHECK:STDOUT:   %assoc1.790c62.2: %BitXorWith.assoc_type.2b290a.2 = assoc_entity element1, imports.%Core.Op.a36 [symbolic]
// CHECK:STDOUT:   %require_complete.1f7: <witness> = require_complete_type %BitXorWith.type.454b24.2 [symbolic]
// CHECK:STDOUT:   %BitXorWith.lookup_impl_witness.99f: <witness> = lookup_impl_witness %T.4f0, @BitXorWith, @BitXorWith(%T.as_type.501) [symbolic]
// CHECK:STDOUT:   %BitXorWith.facet.538: %BitXorWith.type.454b24.2 = facet_value %T.as_type.501, (%BitXorWith.lookup_impl_witness.99f) [symbolic]
// CHECK:STDOUT:   %BitXorWith.WithSelf.Op.type.188: type = fn_type @BitXorWith.WithSelf.Op, @BitXorWith.WithSelf(%T.as_type.501, %BitXorWith.facet.538) [symbolic]
// CHECK:STDOUT:   %.b85: type = fn_type_with_self_type %BitXorWith.WithSelf.Op.type.188, %BitXorWith.facet.538 [symbolic]
// CHECK:STDOUT:   %impl.elem1.2b6: %.b85 = impl_witness_access %BitXorWith.lookup_impl_witness.99f, element1 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.e00: <specific function> = specific_impl_function %impl.elem1.2b6, @BitXorWith.WithSelf.Op(%T.as_type.501, %BitXorWith.facet.538) [symbolic]
// CHECK:STDOUT:   %pattern_type.270: type = pattern_type %BitXorAssign.type [concrete]
// CHECK:STDOUT:   %T.patt.0ba: %pattern_type.270 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.c23: %BitXorAssign.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.458: type = facet_access_type %T.c23 [symbolic]
// CHECK:STDOUT:   %ptr.baf: type = ptr_type %T.as_type.458 [symbolic]
// CHECK:STDOUT:   %pattern_type.5d5: type = pattern_type %ptr.baf [symbolic]
// CHECK:STDOUT:   %a.param_patt.c15: %pattern_type.5d5 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %a.patt.cc6: %pattern_type.5d5 = wrapper_binding_pattern a, %a.param_patt.c15 [symbolic]
// CHECK:STDOUT:   %pattern_type.53e: type = pattern_type %T.as_type.458 [symbolic]
// CHECK:STDOUT:   %b.param_patt.600: %pattern_type.53e = value_param_pattern [symbolic]
// CHECK:STDOUT:   %b.patt.18c: %pattern_type.53e = wrapper_binding_pattern b, %b.param_patt.600 [symbolic]
// CHECK:STDOUT:   %BitXorAssignWith.type.cc4ccd.2: type = facet_type <@BitXorAssignWith, @BitXorAssignWith(%T.as_type.458)> [symbolic]
// CHECK:STDOUT:   %BitXorAssignWith.assoc_type.2bbd2f.2: type = assoc_entity_type @BitXorAssignWith, @BitXorAssignWith(%T.as_type.458) [symbolic]
// CHECK:STDOUT:   %assoc0.6d3b36.2: %BitXorAssignWith.assoc_type.2bbd2f.2 = assoc_entity element0, imports.%Core.Op.742 [symbolic]
// CHECK:STDOUT:   %require_complete.b30bcc.2: <witness> = require_complete_type %BitXorAssignWith.type.cc4ccd.2 [symbolic]
// CHECK:STDOUT:   %BitXorAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.c23, @BitXorAssignWith, @BitXorAssignWith(%T.as_type.458) [symbolic]
// CHECK:STDOUT:   %BitXorAssignWith.facet.e31: %BitXorAssignWith.type.cc4ccd.2 = facet_value %T.as_type.458, (%BitXorAssignWith.lookup_impl_witness) [symbolic]
// CHECK:STDOUT:   %BitXorAssignWith.WithSelf.Op.type.600: type = fn_type @BitXorAssignWith.WithSelf.Op, @BitXorAssignWith.WithSelf(%T.as_type.458, %BitXorAssignWith.facet.e31) [symbolic]
// CHECK:STDOUT:   %.1b7: type = fn_type_with_self_type %BitXorAssignWith.WithSelf.Op.type.600, %BitXorAssignWith.facet.e31 [symbolic]
// CHECK:STDOUT:   %impl.elem0.ea4: %.1b7 = impl_witness_access %BitXorAssignWith.lookup_impl_witness, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.9cf: <specific function> = specific_impl_function %impl.elem0.ea4, @BitXorAssignWith.WithSelf.Op(%T.as_type.458, %BitXorAssignWith.facet.e31) [symbolic]
// CHECK:STDOUT:   %int_32: Core.IntLiteral = int_value 32 [concrete]
// CHECK:STDOUT:   %N: Core.IntLiteral = symbolic_binding N, 0 [symbolic]
// CHECK:STDOUT:   %Int.d4bbe0.1: type = class_type @Int, @Int(%N) [symbolic]
// CHECK:STDOUT:   %i32: type = class_type @Int, @Int(%int_32) [concrete]
// CHECK:STDOUT:   %pattern_type.d94: type = pattern_type %i32 [concrete]
// CHECK:STDOUT:   %ptr.a17: type = ptr_type %i32 [concrete]
// CHECK:STDOUT:   %pattern_type.7dc: type = pattern_type %ptr.a17 [concrete]
// CHECK:STDOUT:   %i32.builtin: type = int_type signed, %int_32 [concrete]
// CHECK:STDOUT:   %complete_type.f8a: <witness> = complete_type_witness %i32.builtin [concrete]
// CHECK:STDOUT:   %BitXor.facet.df7: %BitXor.type = facet_value %C, (%BitXorWith.impl_witness.9b3) [concrete]
// CHECK:STDOUT:   %BitXorAssign.facet.56b: %BitXorAssign.type = facet_value %C, (%BitXorAssignWith.impl_witness.02a) [concrete]
// CHECK:STDOUT:   %BitXor.facet.0f2: %BitXor.type = facet_value %D, (%BitXorWith.impl_witness.3e3) [concrete]
// CHECK:STDOUT:   %BitXorAssign.facet.6cc: %BitXorAssign.type = facet_value %D, (%BitXorAssignWith.impl_witness.96d) [concrete]
// CHECK:STDOUT:   %Int.as.BitXorWith.impl.Op.type.27f: type = fn_type @Int.as.BitXorWith.impl.Op.1, @Int.as.BitXorWith.impl.770(%N) [symbolic]
// CHECK:STDOUT:   %Int.as.BitXorWith.impl.Op.3c7: %Int.as.BitXorWith.impl.Op.type.27f = struct_value () [symbolic]
// CHECK:STDOUT:   %ImplicitAs.type.588eac.1: type = facet_type <@ImplicitAs, @ImplicitAs(%Int.d4bbe0.1)> [symbolic]
// CHECK:STDOUT:   %U.198: %ImplicitAs.type.588eac.1 = symbolic_binding U, 1 [symbolic]
// CHECK:STDOUT:   %BitXorWith.type.8d7: type = facet_type <@BitXorWith, @BitXorWith(%i32)> [concrete]
// CHECK:STDOUT:   %BitXorWith.impl_witness.c06: <witness> = impl_witness imports.%BitXorWith.impl_witness_table.997, @Int.as.BitXorWith.impl.770(%int_32) [concrete]
// CHECK:STDOUT:   %BitXorWith.assoc_type.38b: type = assoc_entity_type @BitXorWith, @BitXorWith(%i32) [concrete]
// CHECK:STDOUT:   %assoc1.84c: %BitXorWith.assoc_type.38b = assoc_entity element1, imports.%Core.Op.a36 [concrete]
// CHECK:STDOUT:   %complete_type.1cc: <witness> = complete_type_witness %BitXorWith.type.8d7 [concrete]
// CHECK:STDOUT:   %Int.as.BitXorWith.impl.Op.type.ab5: type = fn_type @Int.as.BitXorWith.impl.Op.1, @Int.as.BitXorWith.impl.770(%int_32) [concrete]
// CHECK:STDOUT:   %Int.as.BitXorWith.impl.Op.dc2: %Int.as.BitXorWith.impl.Op.type.ab5 = struct_value () [concrete]
// CHECK:STDOUT:   %BitXor.facet.fcd: %BitXor.type = facet_value %i32, (%BitXorWith.impl_witness.c06) [concrete]
// CHECK:STDOUT:   %a.param_patt.076: %pattern_type.d94 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.96f: %pattern_type.d94 = wrapper_binding_pattern a, %a.param_patt.076 [concrete]
// CHECK:STDOUT:   %b.param_patt.1a2: %pattern_type.d94 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.3ca: %pattern_type.d94 = wrapper_binding_pattern b, %b.param_patt.1a2 [concrete]
// CHECK:STDOUT:   %.0b3: Core.Form = init_form %i32 [concrete]
// CHECK:STDOUT:   %return.param_patt.299: %pattern_type.d94 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.6fa: %pattern_type.d94 = return_slot_pattern %return.param_patt.299, %i32 [concrete]
// CHECK:STDOUT:   %Int.as.BitXorAssignWith.impl.Op.type.b979a4.1: type = fn_type @Int.as.BitXorAssignWith.impl.Op.1, @Int.as.BitXorAssignWith.impl(%N, %U.198) [symbolic]
// CHECK:STDOUT:   %Int.as.BitXorAssignWith.impl.Op.0df775.1: %Int.as.BitXorAssignWith.impl.Op.type.b979a4.1 = struct_value () [symbolic]
// CHECK:STDOUT:   %ImplicitAs.type.c1f: type = facet_type <@ImplicitAs, @ImplicitAs(%i32)> [concrete]
// CHECK:STDOUT:   %To: Core.IntLiteral = symbolic_binding To, 0 [symbolic]
// CHECK:STDOUT:   %Int.d4bbe0.2: type = class_type @Int, @Int(%To) [symbolic]
// CHECK:STDOUT:   %facet_type.b1a: type = facet_type <@AnyInt & @IntFitsIn, @IntFitsIn(%Int.d4bbe0.2)> [symbolic]
// CHECK:STDOUT:   %From.db8: %facet_type.b1a = symbolic_binding From, 1 [symbolic]
// CHECK:STDOUT:   %From.as_type.as.ImplicitAs.impl.Convert.type.23d: type = fn_type @From.as_type.as.ImplicitAs.impl.Convert, @From.as_type.as.ImplicitAs.impl(%To, %From.db8) [symbolic]
// CHECK:STDOUT:   %From.as_type.as.ImplicitAs.impl.Convert.486: %From.as_type.as.ImplicitAs.impl.Convert.type.23d = struct_value () [symbolic]
// CHECK:STDOUT:   %Int.as.AnyInt.impl.AsInt.type.a4c: type = fn_type @Int.as.AnyInt.impl.AsInt, @Int.as.AnyInt.impl(%N) [symbolic]
// CHECK:STDOUT:   %Int.as.AnyInt.impl.AsInt.306: %Int.as.AnyInt.impl.AsInt.type.a4c = struct_value () [symbolic]
// CHECK:STDOUT:   %facet_type.bd2: type = facet_type <@AnyInt & @IntFitsIn, @IntFitsIn(%i32)> [concrete]
// CHECK:STDOUT:   %custom_witness.633: <witness> = custom_witness (), @IntFitsIn, @IntFitsIn(%i32) [concrete]
// CHECK:STDOUT:   %AnyInt.impl_witness.72d: <witness> = impl_witness imports.%AnyInt.impl_witness_table, @Int.as.AnyInt.impl(%int_32) [concrete]
// CHECK:STDOUT:   %facet_value: %facet_type.bd2 = facet_value %i32, (%custom_witness.633, %AnyInt.impl_witness.72d) [concrete]
// CHECK:STDOUT:   %ImplicitAs.impl_witness.3fb: <witness> = impl_witness imports.%ImplicitAs.impl_witness_table.4a5, @From.as_type.as.ImplicitAs.impl(%int_32, %facet_value) [concrete]
// CHECK:STDOUT:   %ImplicitAs.facet: %ImplicitAs.type.c1f = facet_value %i32, (%ImplicitAs.impl_witness.3fb) [concrete]
// CHECK:STDOUT:   %BitXorAssignWith.type.b31: type = facet_type <@BitXorAssignWith, @BitXorAssignWith(%i32)> [concrete]
// CHECK:STDOUT:   %BitXorAssignWith.impl_witness.279: <witness> = impl_witness imports.%BitXorAssignWith.impl_witness_table, @Int.as.BitXorAssignWith.impl(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %BitXorAssign.facet.0a2: %BitXorAssign.type = facet_value %i32, (%BitXorAssignWith.impl_witness.279) [concrete]
// CHECK:STDOUT:   %a.param_patt.977: %pattern_type.7dc = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.b70: %pattern_type.7dc = wrapper_binding_pattern a, %a.param_patt.977 [concrete]
// CHECK:STDOUT:   %complete_type.049: <witness> = complete_type_witness %BitXorWith.type.fdf [concrete]
// CHECK:STDOUT:   %complete_type.a56: <witness> = complete_type_witness %ptr.00e [concrete]
// CHECK:STDOUT:   %complete_type.2a9: <witness> = complete_type_witness %BitXorAssignWith.type.2b7 [concrete]
// CHECK:STDOUT:   %complete_type.435: <witness> = complete_type_witness %BitXorWith.type.d0a [concrete]
// CHECK:STDOUT:   %complete_type.320: <witness> = complete_type_witness %ptr.4a5 [concrete]
// CHECK:STDOUT:   %complete_type.0b2: <witness> = complete_type_witness %BitXorAssignWith.type.be7 [concrete]
// CHECK:STDOUT:   %BitXorWith.facet.29e: %BitXorWith.type.8d7 = facet_value %i32, (%BitXorWith.impl_witness.c06) [concrete]
// CHECK:STDOUT:   %BitXorWith.WithSelf.Op.type.45d: type = fn_type @BitXorWith.WithSelf.Op, @BitXorWith.WithSelf(%i32, %BitXorWith.facet.29e) [concrete]
// CHECK:STDOUT:   %.682: type = fn_type_with_self_type %BitXorWith.WithSelf.Op.type.45d, %BitXorWith.facet.29e [concrete]
// CHECK:STDOUT:   %Int.as.BitXorWith.impl.Op.specific_fn.a36: <specific function> = specific_function %Int.as.BitXorWith.impl.Op.dc2, @Int.as.BitXorWith.impl.Op.1(%int_32) [concrete]
// CHECK:STDOUT:   %complete_type.1b1: <witness> = complete_type_witness %ptr.a17 [concrete]
// CHECK:STDOUT:   %BitXorAssignWith.assoc_type.874: type = assoc_entity_type @BitXorAssignWith, @BitXorAssignWith(%i32) [concrete]
// CHECK:STDOUT:   %assoc0.ba7: %BitXorAssignWith.assoc_type.874 = assoc_entity element0, imports.%Core.Op.742 [concrete]
// CHECK:STDOUT:   %complete_type.f2e: <witness> = complete_type_witness %BitXorAssignWith.type.b31 [concrete]
// CHECK:STDOUT:   %BitXorAssignWith.facet.376: %BitXorAssignWith.type.b31 = facet_value %i32, (%BitXorAssignWith.impl_witness.279) [concrete]
// CHECK:STDOUT:   %BitXorAssignWith.WithSelf.Op.type.535: type = fn_type @BitXorAssignWith.WithSelf.Op, @BitXorAssignWith.WithSelf(%i32, %BitXorAssignWith.facet.376) [concrete]
// CHECK:STDOUT:   %.572: type = fn_type_with_self_type %BitXorAssignWith.WithSelf.Op.type.535, %BitXorAssignWith.facet.376 [concrete]
// CHECK:STDOUT:   %Int.as.BitXorAssignWith.impl.Op.type.4eb74e.2: type = fn_type @Int.as.BitXorAssignWith.impl.Op.1, @Int.as.BitXorAssignWith.impl(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %Int.as.BitXorAssignWith.impl.Op.9119f0.2: %Int.as.BitXorAssignWith.impl.Op.type.4eb74e.2 = struct_value () [concrete]
// CHECK:STDOUT:   %Int.as.BitXorAssignWith.impl.Op.specific_fn.beaf43.1: <specific function> = specific_function %Int.as.BitXorAssignWith.impl.Op.9119f0.2, @Int.as.BitXorAssignWith.impl.Op.1(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core.import_ref.2a6: @BitXorWith.WithSelf.%BitXorWith.assoc_type (%BitXorWith.assoc_type.b45) = import_ref Core//prelude/operators/bitwise, loc{{\d+_\d+}}, loaded [symbolic = @BitXorWith.WithSelf.%assoc1 (constants.%assoc1.1fa)]
// CHECK:STDOUT:   %Core.Op.a36: @BitXorWith.WithSelf.%BitXorWith.WithSelf.Op.type (%BitXorWith.WithSelf.Op.type.c1c) = import_ref Core//prelude/operators/bitwise, Op, loaded [symbolic = @BitXorWith.WithSelf.%BitXorWith.WithSelf.Op (constants.%BitXorWith.WithSelf.Op.0e8)]
// CHECK:STDOUT:   %Core.import_ref.75a: @BitXorAssignWith.WithSelf.%BitXorAssignWith.assoc_type (%BitXorAssignWith.assoc_type.832) = import_ref Core//prelude/operators/bitwise, loc{{\d+_\d+}}, loaded [symbolic = @BitXorAssignWith.WithSelf.%assoc0 (constants.%assoc0.0d0)]
// CHECK:STDOUT:   %Core.Op.742: @BitXorAssignWith.WithSelf.%BitXorAssignWith.WithSelf.Op.type (%BitXorAssignWith.WithSelf.Op.type.9b0) = import_ref Core//prelude/operators/bitwise, Op, loaded [symbolic = @BitXorAssignWith.WithSelf.%BitXorAssignWith.WithSelf.Op (constants.%BitXorAssignWith.WithSelf.Op.179)]
// CHECK:STDOUT:   %Core.import_ref.ebd: type = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.BitXorWith.impl.770.%Int (constants.%Int.d4bbe0.1)]
// CHECK:STDOUT:   %Core.import_ref.d90: @Int.as.BitXorWith.impl.770.%Int.as.BitXorWith.impl.Op.type (%Int.as.BitXorWith.impl.Op.type.27f) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.BitXorWith.impl.770.%Int.as.BitXorWith.impl.Op (constants.%Int.as.BitXorWith.impl.Op.3c7)]
// CHECK:STDOUT:   %BitXorWith.impl_witness_table.997 = impl_witness_table (%Core.import_ref.ebd, %Core.import_ref.d90), @Int.as.BitXorWith.impl.770 [concrete]
// CHECK:STDOUT:   %Core.import_ref.ba56: @Int.as.BitXorAssignWith.impl.%Int.as.BitXorAssignWith.impl.Op.type.2 (%Int.as.BitXorAssignWith.impl.Op.type.b979a4.1) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.BitXorAssignWith.impl.%Int.as.BitXorAssignWith.impl.Op.2 (constants.%Int.as.BitXorAssignWith.impl.Op.0df775.1)]
// CHECK:STDOUT:   %BitXorAssignWith.impl_witness_table = impl_witness_table (%Core.import_ref.ba56), @Int.as.BitXorAssignWith.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.27b: @From.as_type.as.ImplicitAs.impl.%From.as_type.as.ImplicitAs.impl.Convert.type (%From.as_type.as.ImplicitAs.impl.Convert.type.23d) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @From.as_type.as.ImplicitAs.impl.%From.as_type.as.ImplicitAs.impl.Convert (constants.%From.as_type.as.ImplicitAs.impl.Convert.486)]
// CHECK:STDOUT:   %ImplicitAs.impl_witness_table.4a5 = impl_witness_table (%Core.import_ref.27b), @From.as_type.as.ImplicitAs.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.47b: Core.IntLiteral = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.AnyInt.impl.%N (constants.%N)]
// CHECK:STDOUT:   %Core.import_ref.0fd0: @Int.as.AnyInt.impl.%Int.as.AnyInt.impl.AsInt.type (%Int.as.AnyInt.impl.AsInt.type.a4c) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.AnyInt.impl.%Int.as.AnyInt.impl.AsInt (constants.%Int.as.AnyInt.impl.AsInt.306)]
// CHECK:STDOUT:   %AnyInt.impl_witness_table = impl_witness_table (%Core.import_ref.47b, %Core.import_ref.0fd0), @Int.as.AnyInt.impl [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestOp(%a.param: %C, %b.param: %C) -> out %return.param: %C {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.ref: %C = name_ref a, %a
// CHECK:STDOUT:   %b.ref: %C = name_ref b, %b
// CHECK:STDOUT:   %impl.elem1: %.fbd = impl_witness_access constants.%BitXorWith.impl_witness.9b3, element1 [concrete = constants.%C.as.BitXorWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %a.ref, %impl.elem1
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %C.as.BitXorWith.impl.Op.call: init %C to %.loc28_26.1 = call %bound_method(%a.ref, %b.ref)
// CHECK:STDOUT:   return %C.as.BitXorWith.impl.Op.call to %return.param
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestAssign(%a.param: %ptr.00e, %b.param: %C) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.ref: %ptr.00e = name_ref a, %a
// CHECK:STDOUT:   %.loc36: ref %C = deref %a.ref
// CHECK:STDOUT:   %b.ref: %C = name_ref b, %b
// CHECK:STDOUT:   %impl.elem0: %.1fc = impl_witness_access constants.%BitXorAssignWith.impl_witness.02a, element0 [concrete = constants.%C.as.BitXorAssignWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %.loc36, %impl.elem0
// CHECK:STDOUT:   %C.as.BitXorAssignWith.impl.Op.call: init %empty_tuple.type = call %bound_method(%.loc36, %b.ref)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestNamedConstraintOp(%a.param: %D, %b.param: %D) -> out %return.param: %D {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.ref: %D = name_ref a, %a
// CHECK:STDOUT:   %b.ref: %D = name_ref b, %b
// CHECK:STDOUT:   %impl.elem1: %.4f9 = impl_witness_access constants.%BitXorWith.impl_witness.3e3, element1 [concrete = constants.%D.as.BitXorWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %a.ref, %impl.elem1
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %D.as.BitXorWith.impl.Op.call: init %D to %.loc51_41.1 = call %bound_method(%a.ref, %b.ref)
// CHECK:STDOUT:   return %D.as.BitXorWith.impl.Op.call to %return.param
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestNamedConstraintAssign(%a.param: %ptr.4a5, %b.param: %D) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.ref: %ptr.4a5 = name_ref a, %a
// CHECK:STDOUT:   %.loc59: ref %D = deref %a.ref
// CHECK:STDOUT:   %b.ref: %D = name_ref b, %b
// CHECK:STDOUT:   %impl.elem0: %.8d5 = impl_witness_access constants.%BitXorAssignWith.impl_witness.96d, element0 [concrete = constants.%D.as.BitXorAssignWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %.loc59, %impl.elem0
// CHECK:STDOUT:   %D.as.BitXorAssignWith.impl.Op.call: init %empty_tuple.type = call %bound_method(%.loc59, %b.ref)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestGenericOp(%T.loc63_19.2: %BitXor.type) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %BitXorWith.type.loc65_12.2: type = facet_type <@BitXorWith, @BitXorWith(%T.as_type.loc63_37.1)> [symbolic = %BitXorWith.type.loc65_12.2 (constants.%BitXorWith.type.454b24.2)]
// CHECK:STDOUT:   %require_complete.loc65: <witness> = require_complete_type %BitXorWith.type.loc65_12.2 [symbolic = %require_complete.loc65 (constants.%require_complete.1f7)]
// CHECK:STDOUT:   %BitXorWith.assoc_type: type = assoc_entity_type @BitXorWith, @BitXorWith(%T.as_type.loc63_37.1) [symbolic = %BitXorWith.assoc_type (constants.%BitXorWith.assoc_type.2b290a.2)]
// CHECK:STDOUT:   %assoc1: @TestGenericOp.%BitXorWith.assoc_type (%BitXorWith.assoc_type.2b290a.2) = assoc_entity element1, imports.%Core.Op.a36 [symbolic = %assoc1 (constants.%assoc1.790c62.2)]
// CHECK:STDOUT:   %BitXorWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc63_19.1, @BitXorWith, @BitXorWith(%T.as_type.loc63_37.1) [symbolic = %BitXorWith.lookup_impl_witness (constants.%BitXorWith.lookup_impl_witness.99f)]
// CHECK:STDOUT:   %BitXorWith.facet: @TestGenericOp.%BitXorWith.type.loc65_12.2 (%BitXorWith.type.454b24.2) = facet_value %T.as_type.loc63_37.1, (%BitXorWith.lookup_impl_witness) [symbolic = %BitXorWith.facet (constants.%BitXorWith.facet.538)]
// CHECK:STDOUT:   %BitXorWith.WithSelf.Op.type: type = fn_type @BitXorWith.WithSelf.Op, @BitXorWith.WithSelf(%T.as_type.loc63_37.1, %BitXorWith.facet) [symbolic = %BitXorWith.WithSelf.Op.type (constants.%BitXorWith.WithSelf.Op.type.188)]
// CHECK:STDOUT:   %.loc65_12.2: type = fn_type_with_self_type %BitXorWith.WithSelf.Op.type, %BitXorWith.facet [symbolic = %.loc65_12.2 (constants.%.b85)]
// CHECK:STDOUT:   %impl.elem1.loc65_12.2: @TestGenericOp.%.loc65_12.2 (%.b85) = impl_witness_access %BitXorWith.lookup_impl_witness, element1 [symbolic = %impl.elem1.loc65_12.2 (constants.%impl.elem1.2b6)]
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2: <specific function> = specific_impl_function %impl.elem1.loc65_12.2, @BitXorWith.WithSelf.Op(%T.as_type.loc63_37.1, %BitXorWith.facet) [symbolic = %specific_impl_fn.loc65_12.2 (constants.%specific_impl_fn.e00)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%a.param: @TestGenericOp.%T.as_type.loc63_37.1 (%T.as_type.501), %b.param: @TestGenericOp.%T.as_type.loc63_37.1 (%T.as_type.501)) -> out %return.param: @TestGenericOp.%T.as_type.loc63_37.1 (%T.as_type.501) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %a.ref: @TestGenericOp.%T.as_type.loc63_37.1 (%T.as_type.501) = name_ref a, %a
// CHECK:STDOUT:     %b.ref: @TestGenericOp.%T.as_type.loc63_37.1 (%T.as_type.501) = name_ref b, %b
// CHECK:STDOUT:     %BitXorWith.type.loc65_12.1: type = facet_type <@BitXorWith, @BitXorWith(constants.%T.as_type.501)> [symbolic = %BitXorWith.type.loc65_12.2 (constants.%BitXorWith.type.454b24.2)]
// CHECK:STDOUT:     %.loc65_12.1: @TestGenericOp.%BitXorWith.assoc_type (%BitXorWith.assoc_type.2b290a.2) = specific_constant imports.%Core.import_ref.2a6, @BitXorWith.WithSelf(constants.%T.as_type.501, constants.%Self.57b) [symbolic = %assoc1 (constants.%assoc1.790c62.2)]
// CHECK:STDOUT:     %Op.ref: @TestGenericOp.%BitXorWith.assoc_type (%BitXorWith.assoc_type.2b290a.2) = name_ref Op, %.loc65_12.1 [symbolic = %assoc1 (constants.%assoc1.790c62.2)]
// CHECK:STDOUT:     %impl.elem1.loc65_12.1: @TestGenericOp.%.loc65_12.2 (%.b85) = impl_witness_access constants.%BitXorWith.lookup_impl_witness.99f, element1 [symbolic = %impl.elem1.loc65_12.2 (constants.%impl.elem1.2b6)]
// CHECK:STDOUT:     %bound_method.loc65_12.1: <bound method> = bound_method %a.ref, %impl.elem1.loc65_12.1
// CHECK:STDOUT:     %specific_impl_fn.loc65_12.1: <specific function> = specific_impl_function %impl.elem1.loc65_12.1, @BitXorWith.WithSelf.Op(constants.%T.as_type.501, constants.%BitXorWith.facet.538) [symbolic = %specific_impl_fn.loc65_12.2 (constants.%specific_impl_fn.e00)]
// CHECK:STDOUT:     %bound_method.loc65_12.2: <bound method> = bound_method %a.ref, %specific_impl_fn.loc65_12.1
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %BitXorWith.WithSelf.Op.call: init @TestGenericOp.%T.as_type.loc63_37.1 (%T.as_type.501) to %.loc63_49.1 = call %bound_method.loc65_12.2(%a.ref, %b.ref)
// CHECK:STDOUT:     return %BitXorWith.WithSelf.Op.call to %return.param
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestGenericAssign(%T.loc69_23.2: %BitXorAssign.type) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %BitXorAssignWith.type.loc71_6.2: type = facet_type <@BitXorAssignWith, @BitXorAssignWith(%T.as_type.loc69_48.1)> [symbolic = %BitXorAssignWith.type.loc71_6.2 (constants.%BitXorAssignWith.type.cc4ccd.2)]
// CHECK:STDOUT:   %require_complete.loc71: <witness> = require_complete_type %BitXorAssignWith.type.loc71_6.2 [symbolic = %require_complete.loc71 (constants.%require_complete.b30bcc.2)]
// CHECK:STDOUT:   %BitXorAssignWith.assoc_type: type = assoc_entity_type @BitXorAssignWith, @BitXorAssignWith(%T.as_type.loc69_48.1) [symbolic = %BitXorAssignWith.assoc_type (constants.%BitXorAssignWith.assoc_type.2bbd2f.2)]
// CHECK:STDOUT:   %assoc0: @TestGenericAssign.%BitXorAssignWith.assoc_type (%BitXorAssignWith.assoc_type.2bbd2f.2) = assoc_entity element0, imports.%Core.Op.742 [symbolic = %assoc0 (constants.%assoc0.6d3b36.2)]
// CHECK:STDOUT:   %BitXorAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc69_23.1, @BitXorAssignWith, @BitXorAssignWith(%T.as_type.loc69_48.1) [symbolic = %BitXorAssignWith.lookup_impl_witness (constants.%BitXorAssignWith.lookup_impl_witness)]
// CHECK:STDOUT:   %BitXorAssignWith.facet: @TestGenericAssign.%BitXorAssignWith.type.loc71_6.2 (%BitXorAssignWith.type.cc4ccd.2) = facet_value %T.as_type.loc69_48.1, (%BitXorAssignWith.lookup_impl_witness) [symbolic = %BitXorAssignWith.facet (constants.%BitXorAssignWith.facet.e31)]
// CHECK:STDOUT:   %BitXorAssignWith.WithSelf.Op.type: type = fn_type @BitXorAssignWith.WithSelf.Op, @BitXorAssignWith.WithSelf(%T.as_type.loc69_48.1, %BitXorAssignWith.facet) [symbolic = %BitXorAssignWith.WithSelf.Op.type (constants.%BitXorAssignWith.WithSelf.Op.type.600)]
// CHECK:STDOUT:   %.loc71_6.2: type = fn_type_with_self_type %BitXorAssignWith.WithSelf.Op.type, %BitXorAssignWith.facet [symbolic = %.loc71_6.2 (constants.%.1b7)]
// CHECK:STDOUT:   %impl.elem0.loc71_6.2: @TestGenericAssign.%.loc71_6.2 (%.1b7) = impl_witness_access %BitXorAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc71_6.2 (constants.%impl.elem0.ea4)]
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2: <specific function> = specific_impl_function %impl.elem0.loc71_6.2, @BitXorAssignWith.WithSelf.Op(%T.as_type.loc69_48.1, %BitXorAssignWith.facet) [symbolic = %specific_impl_fn.loc71_6.2 (constants.%specific_impl_fn.9cf)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%a.param: @TestGenericAssign.%ptr.loc69_48.1 (%ptr.baf), %b.param: @TestGenericAssign.%T.as_type.loc69_48.1 (%T.as_type.458)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %a.ref: @TestGenericAssign.%ptr.loc69_48.1 (%ptr.baf) = name_ref a, %a
// CHECK:STDOUT:     %.loc71_3: ref @TestGenericAssign.%T.as_type.loc69_48.1 (%T.as_type.458) = deref %a.ref
// CHECK:STDOUT:     %b.ref: @TestGenericAssign.%T.as_type.loc69_48.1 (%T.as_type.458) = name_ref b, %b
// CHECK:STDOUT:     %BitXorAssignWith.type.loc71_6.1: type = facet_type <@BitXorAssignWith, @BitXorAssignWith(constants.%T.as_type.458)> [symbolic = %BitXorAssignWith.type.loc71_6.2 (constants.%BitXorAssignWith.type.cc4ccd.2)]
// CHECK:STDOUT:     %.loc71_6.1: @TestGenericAssign.%BitXorAssignWith.assoc_type (%BitXorAssignWith.assoc_type.2bbd2f.2) = specific_constant imports.%Core.import_ref.75a, @BitXorAssignWith.WithSelf(constants.%T.as_type.458, constants.%Self.8d4) [symbolic = %assoc0 (constants.%assoc0.6d3b36.2)]
// CHECK:STDOUT:     %Op.ref: @TestGenericAssign.%BitXorAssignWith.assoc_type (%BitXorAssignWith.assoc_type.2bbd2f.2) = name_ref Op, %.loc71_6.1 [symbolic = %assoc0 (constants.%assoc0.6d3b36.2)]
// CHECK:STDOUT:     %impl.elem0.loc71_6.1: @TestGenericAssign.%.loc71_6.2 (%.1b7) = impl_witness_access constants.%BitXorAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc71_6.2 (constants.%impl.elem0.ea4)]
// CHECK:STDOUT:     %bound_method.loc71_6.1: <bound method> = bound_method %.loc71_3, %impl.elem0.loc71_6.1
// CHECK:STDOUT:     %specific_impl_fn.loc71_6.1: <specific function> = specific_impl_function %impl.elem0.loc71_6.1, @BitXorAssignWith.WithSelf.Op(constants.%T.as_type.458, constants.%BitXorAssignWith.facet.e31) [symbolic = %specific_impl_fn.loc71_6.2 (constants.%specific_impl_fn.9cf)]
// CHECK:STDOUT:     %bound_method.loc71_6.2: <bound method> = bound_method %.loc71_3, %specific_impl_fn.loc71_6.1
// CHECK:STDOUT:     %BitXorAssignWith.WithSelf.Op.call: init %empty_tuple.type = call %bound_method.loc71_6.2(%.loc71_3, %b.ref)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%T.4f0) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.a7e
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%T.4f0
// CHECK:STDOUT:   %T.as_type.loc63_37.1 => constants.%T.as_type.501
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.6ab
// CHECK:STDOUT:   %a.param_patt.loc63_35.2 => constants.%a.param_patt.e8d
// CHECK:STDOUT:   %a.patt.loc63_35.2 => constants.%a.patt.c6f
// CHECK:STDOUT:   %b.param_patt.loc63_41.2 => constants.%b.param_patt.7ec
// CHECK:STDOUT:   %b.patt.loc63_41.2 => constants.%b.patt.996
// CHECK:STDOUT:   %.loc63_49.2 => constants.%.569
// CHECK:STDOUT:   %return.param_patt.loc63_49.2 => constants.%return.param_patt.d37
// CHECK:STDOUT:   %return.patt.loc63_46.2 => constants.%return.patt.26e
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%T.c23) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.0ba
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%T.c23
// CHECK:STDOUT:   %T.as_type.loc69_48.1 => constants.%T.as_type.458
// CHECK:STDOUT:   %ptr.loc69_48.1 => constants.%ptr.baf
// CHECK:STDOUT:   %pattern_type.loc69_45 => constants.%pattern_type.5d5
// CHECK:STDOUT:   %a.param_patt.loc69_45.2 => constants.%a.param_patt.c15
// CHECK:STDOUT:   %a.patt.loc69_45.2 => constants.%a.patt.cc6
// CHECK:STDOUT:   %pattern_type.loc69_52 => constants.%pattern_type.53e
// CHECK:STDOUT:   %b.param_patt.loc69_52.2 => constants.%b.param_patt.600
// CHECK:STDOUT:   %b.patt.loc69_52.2 => constants.%b.patt.18c
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%BitXor.facet.df7) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.a7e
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%BitXor.facet.df7
// CHECK:STDOUT:   %T.as_type.loc63_37.1 => constants.%C
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.4a7
// CHECK:STDOUT:   %a.param_patt.loc63_35.2 => constants.%a.param_patt.2a5
// CHECK:STDOUT:   %a.patt.loc63_35.2 => constants.%a.patt.a30
// CHECK:STDOUT:   %b.param_patt.loc63_41.2 => constants.%b.param_patt.45f
// CHECK:STDOUT:   %b.patt.loc63_41.2 => constants.%b.patt.562
// CHECK:STDOUT:   %.loc63_49.2 => constants.%.79c3
// CHECK:STDOUT:   %return.param_patt.loc63_49.2 => constants.%return.param_patt.415
// CHECK:STDOUT:   %return.patt.loc63_46.2 => constants.%return.patt.340
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc63 => constants.%complete_type.357
// CHECK:STDOUT:   %BitXorWith.type.loc65_12.2 => constants.%BitXorWith.type.fdf
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.049
// CHECK:STDOUT:   %BitXorWith.assoc_type => constants.%BitXorWith.assoc_type.2ce
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.456
// CHECK:STDOUT:   %BitXorWith.lookup_impl_witness => constants.%BitXorWith.impl_witness.9b3
// CHECK:STDOUT:   %BitXorWith.facet => constants.%BitXorWith.facet.d4a
// CHECK:STDOUT:   %BitXorWith.WithSelf.Op.type => constants.%BitXorWith.WithSelf.Op.type.0e1
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.fbd
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%C.as.BitXorWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%C.as.BitXorWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%BitXorAssign.facet.56b) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.0ba
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%BitXorAssign.facet.56b
// CHECK:STDOUT:   %T.as_type.loc69_48.1 => constants.%C
// CHECK:STDOUT:   %ptr.loc69_48.1 => constants.%ptr.00e
// CHECK:STDOUT:   %pattern_type.loc69_45 => constants.%pattern_type.842
// CHECK:STDOUT:   %a.param_patt.loc69_45.2 => constants.%a.param_patt.4fa
// CHECK:STDOUT:   %a.patt.loc69_45.2 => constants.%a.patt.eba
// CHECK:STDOUT:   %pattern_type.loc69_52 => constants.%pattern_type.4a7
// CHECK:STDOUT:   %b.param_patt.loc69_52.2 => constants.%b.param_patt.45f
// CHECK:STDOUT:   %b.patt.loc69_52.2 => constants.%b.patt.562
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc69_45 => constants.%complete_type.a56
// CHECK:STDOUT:   %require_complete.loc69_52 => constants.%complete_type.357
// CHECK:STDOUT:   %BitXorAssignWith.type.loc71_6.2 => constants.%BitXorAssignWith.type.2b7
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.2a9
// CHECK:STDOUT:   %BitXorAssignWith.assoc_type => constants.%BitXorAssignWith.assoc_type.ec9
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.233
// CHECK:STDOUT:   %BitXorAssignWith.lookup_impl_witness => constants.%BitXorAssignWith.impl_witness.02a
// CHECK:STDOUT:   %BitXorAssignWith.facet => constants.%BitXorAssignWith.facet.c34
// CHECK:STDOUT:   %BitXorAssignWith.WithSelf.Op.type => constants.%BitXorAssignWith.WithSelf.Op.type.c3f
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.1fc
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%C.as.BitXorAssignWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%C.as.BitXorAssignWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%BitXor.facet.0f2) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.a7e
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%BitXor.facet.0f2
// CHECK:STDOUT:   %T.as_type.loc63_37.1 => constants.%D
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.331
// CHECK:STDOUT:   %a.param_patt.loc63_35.2 => constants.%a.param_patt.d0e
// CHECK:STDOUT:   %a.patt.loc63_35.2 => constants.%a.patt.ec5
// CHECK:STDOUT:   %b.param_patt.loc63_41.2 => constants.%b.param_patt.110
// CHECK:STDOUT:   %b.patt.loc63_41.2 => constants.%b.patt.14c
// CHECK:STDOUT:   %.loc63_49.2 => constants.%.84d
// CHECK:STDOUT:   %return.param_patt.loc63_49.2 => constants.%return.param_patt.835
// CHECK:STDOUT:   %return.patt.loc63_46.2 => constants.%return.patt.5ef
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc63 => constants.%complete_type.357
// CHECK:STDOUT:   %BitXorWith.type.loc65_12.2 => constants.%BitXorWith.type.d0a
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.435
// CHECK:STDOUT:   %BitXorWith.assoc_type => constants.%BitXorWith.assoc_type.a37
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.bf4
// CHECK:STDOUT:   %BitXorWith.lookup_impl_witness => constants.%BitXorWith.impl_witness.3e3
// CHECK:STDOUT:   %BitXorWith.facet => constants.%BitXorWith.facet.dcf
// CHECK:STDOUT:   %BitXorWith.WithSelf.Op.type => constants.%BitXorWith.WithSelf.Op.type.3f2
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.4f9
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%D.as.BitXorWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%D.as.BitXorWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%BitXorAssign.facet.6cc) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.0ba
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%BitXorAssign.facet.6cc
// CHECK:STDOUT:   %T.as_type.loc69_48.1 => constants.%D
// CHECK:STDOUT:   %ptr.loc69_48.1 => constants.%ptr.4a5
// CHECK:STDOUT:   %pattern_type.loc69_45 => constants.%pattern_type.ceb
// CHECK:STDOUT:   %a.param_patt.loc69_45.2 => constants.%a.param_patt.609
// CHECK:STDOUT:   %a.patt.loc69_45.2 => constants.%a.patt.fac
// CHECK:STDOUT:   %pattern_type.loc69_52 => constants.%pattern_type.331
// CHECK:STDOUT:   %b.param_patt.loc69_52.2 => constants.%b.param_patt.110
// CHECK:STDOUT:   %b.patt.loc69_52.2 => constants.%b.patt.14c
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc69_45 => constants.%complete_type.320
// CHECK:STDOUT:   %require_complete.loc69_52 => constants.%complete_type.357
// CHECK:STDOUT:   %BitXorAssignWith.type.loc71_6.2 => constants.%BitXorAssignWith.type.be7
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.0b2
// CHECK:STDOUT:   %BitXorAssignWith.assoc_type => constants.%BitXorAssignWith.assoc_type.545
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.a77
// CHECK:STDOUT:   %BitXorAssignWith.lookup_impl_witness => constants.%BitXorAssignWith.impl_witness.96d
// CHECK:STDOUT:   %BitXorAssignWith.facet => constants.%BitXorAssignWith.facet.808
// CHECK:STDOUT:   %BitXorAssignWith.WithSelf.Op.type => constants.%BitXorAssignWith.WithSelf.Op.type.ab6
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.8d5
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%D.as.BitXorAssignWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%D.as.BitXorAssignWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%BitXor.facet.fcd) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.a7e
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%BitXor.facet.fcd
// CHECK:STDOUT:   %T.as_type.loc63_37.1 => constants.%i32
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.d94
// CHECK:STDOUT:   %a.param_patt.loc63_35.2 => constants.%a.param_patt.076
// CHECK:STDOUT:   %a.patt.loc63_35.2 => constants.%a.patt.96f
// CHECK:STDOUT:   %b.param_patt.loc63_41.2 => constants.%b.param_patt.1a2
// CHECK:STDOUT:   %b.patt.loc63_41.2 => constants.%b.patt.3ca
// CHECK:STDOUT:   %.loc63_49.2 => constants.%.0b3
// CHECK:STDOUT:   %return.param_patt.loc63_49.2 => constants.%return.param_patt.299
// CHECK:STDOUT:   %return.patt.loc63_46.2 => constants.%return.patt.6fa
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc63 => constants.%complete_type.f8a
// CHECK:STDOUT:   %BitXorWith.type.loc65_12.2 => constants.%BitXorWith.type.8d7
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.1cc
// CHECK:STDOUT:   %BitXorWith.assoc_type => constants.%BitXorWith.assoc_type.38b
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.84c
// CHECK:STDOUT:   %BitXorWith.lookup_impl_witness => constants.%BitXorWith.impl_witness.c06
// CHECK:STDOUT:   %BitXorWith.facet => constants.%BitXorWith.facet.29e
// CHECK:STDOUT:   %BitXorWith.WithSelf.Op.type => constants.%BitXorWith.WithSelf.Op.type.45d
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.682
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%Int.as.BitXorWith.impl.Op.dc2
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%Int.as.BitXorWith.impl.Op.specific_fn.a36
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%BitXorAssign.facet.0a2) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.0ba
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%BitXorAssign.facet.0a2
// CHECK:STDOUT:   %T.as_type.loc69_48.1 => constants.%i32
// CHECK:STDOUT:   %ptr.loc69_48.1 => constants.%ptr.a17
// CHECK:STDOUT:   %pattern_type.loc69_45 => constants.%pattern_type.7dc
// CHECK:STDOUT:   %a.param_patt.loc69_45.2 => constants.%a.param_patt.977
// CHECK:STDOUT:   %a.patt.loc69_45.2 => constants.%a.patt.b70
// CHECK:STDOUT:   %pattern_type.loc69_52 => constants.%pattern_type.d94
// CHECK:STDOUT:   %b.param_patt.loc69_52.2 => constants.%b.param_patt.1a2
// CHECK:STDOUT:   %b.patt.loc69_52.2 => constants.%b.patt.3ca
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc69_45 => constants.%complete_type.1b1
// CHECK:STDOUT:   %require_complete.loc69_52 => constants.%complete_type.f8a
// CHECK:STDOUT:   %BitXorAssignWith.type.loc71_6.2 => constants.%BitXorAssignWith.type.b31
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.f2e
// CHECK:STDOUT:   %BitXorAssignWith.assoc_type => constants.%BitXorAssignWith.assoc_type.874
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.ba7
// CHECK:STDOUT:   %BitXorAssignWith.lookup_impl_witness => constants.%BitXorAssignWith.impl_witness.279
// CHECK:STDOUT:   %BitXorAssignWith.facet => constants.%BitXorAssignWith.facet.376
// CHECK:STDOUT:   %BitXorAssignWith.WithSelf.Op.type => constants.%BitXorAssignWith.WithSelf.Op.type.535
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.572
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%Int.as.BitXorAssignWith.impl.Op.9119f0.2
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%Int.as.BitXorAssignWith.impl.Op.specific_fn.beaf43.1
// CHECK:STDOUT: }
// CHECK:STDOUT:
