// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/full.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/operators/overloaded/bit_and.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/operators/overloaded/bit_and.carbon

// This file was generated from binary_op.carbon.tmpl. Run make_tests.sh to regenerate.

package User;

class C {};

impl C as Core.BitAndWith(C) where .Result = C {
  fn Op(unused self: C, unused other: C) -> C {
    return {};
  }
}
impl C as Core.BitAndAssignWith(C) {
  fn Op(unused ref self: C, unused other: C) {}
}

fn TestOp(a: C, b: C) -> C {
  //@dump-sem-ir-begin
  return a & b;
  //@dump-sem-ir-end
}

fn TestAssign(a: C*, b: C) {
  //@dump-sem-ir-begin
  *a &= b;
  //@dump-sem-ir-end
}

class D {};

impl D as Core.BitAnd {
  fn Op(unused self: D, unused other: D) -> D {
    return {};
  }
}
impl D as Core.BitAndAssign {
  fn Op(unused ref self: D, unused other: D) {}
}

fn TestNamedConstraintOp(a: D, b: D) -> D {
  //@dump-sem-ir-begin
  return a & b;
  //@dump-sem-ir-end
}

fn TestNamedConstraintAssign(a: D*, b: D) {
  //@dump-sem-ir-begin
  *a &= b;
  //@dump-sem-ir-end
}

fn TestGenericOp[T: Core.BitAnd](a: T, b: T) -> T {
  //@dump-sem-ir-begin
  return a & b;
  //@dump-sem-ir-end
}

fn TestGenericAssign[T: Core.BitAndAssign](a: T*, b: T) {
  //@dump-sem-ir-begin
  *a &= b;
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

// CHECK:STDOUT: --- bit_and.carbon = $bit_and
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %C: type = class_type @C [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %complete_type.357: <witness> = complete_type_witness %empty_struct_type [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %Other: type = symbolic_binding Other, 0 [symbolic]
// CHECK:STDOUT:   %BitAndWith.type.eb4: type = facet_type <@BitAndWith, @BitAndWith(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.96a: %BitAndWith.type.eb4 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %BitAndWith.assoc_type.657: type = assoc_entity_type @BitAndWith, @BitAndWith(%Other) [symbolic]
// CHECK:STDOUT:   %assoc1.7dc: %BitAndWith.assoc_type.657 = assoc_entity element1, imports.%Core.Op.d5f [symbolic]
// CHECK:STDOUT:   %BitAndWith.WithSelf.Op.type.2e4: type = fn_type @BitAndWith.WithSelf.Op, @BitAndWith.WithSelf(%Other, %Self.96a) [symbolic]
// CHECK:STDOUT:   %BitAndWith.WithSelf.Op.260: %BitAndWith.WithSelf.Op.type.2e4 = struct_value () [symbolic]
// CHECK:STDOUT:   %BitAndWith.type.e87: type = facet_type <@BitAndWith, @BitAndWith(%C)> [concrete]
// CHECK:STDOUT:   %BitAndWith.assoc_type.409: type = assoc_entity_type @BitAndWith, @BitAndWith(%C) [concrete]
// CHECK:STDOUT:   %assoc1.3f1: %BitAndWith.assoc_type.409 = assoc_entity element1, imports.%Core.Op.d5f [concrete]
// CHECK:STDOUT:   %BitAndWith.impl_witness.f5e: <witness> = impl_witness @C.as.BitAndWith.impl.%BitAndWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %pattern_type.4a7: type = pattern_type %C [concrete]
// CHECK:STDOUT:   %.79c3: Core.Form = init_form %C [concrete]
// CHECK:STDOUT:   %return.param_patt.415: %pattern_type.4a7 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.340: %pattern_type.4a7 = return_slot_pattern %return.param_patt.415, %C [concrete]
// CHECK:STDOUT:   %C.as.BitAndWith.impl.Op.type: type = fn_type @C.as.BitAndWith.impl.Op [concrete]
// CHECK:STDOUT:   %C.as.BitAndWith.impl.Op: %C.as.BitAndWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %BitAndWith.facet.cb3: %BitAndWith.type.e87 = facet_value %C, (%BitAndWith.impl_witness.f5e) [concrete]
// CHECK:STDOUT:   %BitAndWith.WithSelf.Op.type.c7e: type = fn_type @BitAndWith.WithSelf.Op, @BitAndWith.WithSelf(%C, %BitAndWith.facet.cb3) [concrete]
// CHECK:STDOUT:   %BitAndAssignWith.type.e25: type = facet_type <@BitAndAssignWith, @BitAndAssignWith(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.810: %BitAndAssignWith.type.e25 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %BitAndAssignWith.assoc_type.867: type = assoc_entity_type @BitAndAssignWith, @BitAndAssignWith(%Other) [symbolic]
// CHECK:STDOUT:   %assoc0.43a: %BitAndAssignWith.assoc_type.867 = assoc_entity element0, imports.%Core.Op.6ae [symbolic]
// CHECK:STDOUT:   %BitAndAssignWith.WithSelf.Op.type.181: type = fn_type @BitAndAssignWith.WithSelf.Op, @BitAndAssignWith.WithSelf(%Other, %Self.810) [symbolic]
// CHECK:STDOUT:   %BitAndAssignWith.WithSelf.Op.a5b: %BitAndAssignWith.WithSelf.Op.type.181 = struct_value () [symbolic]
// CHECK:STDOUT:   %BitAndAssignWith.type.48e: type = facet_type <@BitAndAssignWith, @BitAndAssignWith(%C)> [concrete]
// CHECK:STDOUT:   %BitAndAssignWith.impl_witness.d7a: <witness> = impl_witness @C.as.BitAndAssignWith.impl.%BitAndAssignWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %BitAndAssignWith.assoc_type.c8f: type = assoc_entity_type @BitAndAssignWith, @BitAndAssignWith(%C) [concrete]
// CHECK:STDOUT:   %assoc0.087: %BitAndAssignWith.assoc_type.c8f = assoc_entity element0, imports.%Core.Op.6ae [concrete]
// CHECK:STDOUT:   %C.as.BitAndAssignWith.impl.Op.type: type = fn_type @C.as.BitAndAssignWith.impl.Op [concrete]
// CHECK:STDOUT:   %C.as.BitAndAssignWith.impl.Op: %C.as.BitAndAssignWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %BitAndAssignWith.facet.348: %BitAndAssignWith.type.48e = facet_value %C, (%BitAndAssignWith.impl_witness.d7a) [concrete]
// CHECK:STDOUT:   %BitAndAssignWith.WithSelf.Op.type.d70: type = fn_type @BitAndAssignWith.WithSelf.Op, @BitAndAssignWith.WithSelf(%C, %BitAndAssignWith.facet.348) [concrete]
// CHECK:STDOUT:   %a.param_patt.2a5: %pattern_type.4a7 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.a30: %pattern_type.4a7 = wrapper_binding_pattern a, %a.param_patt.2a5 [concrete]
// CHECK:STDOUT:   %b.param_patt.45f: %pattern_type.4a7 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.562: %pattern_type.4a7 = wrapper_binding_pattern b, %b.param_patt.45f [concrete]
// CHECK:STDOUT:   %.41d: type = fn_type_with_self_type %BitAndWith.WithSelf.Op.type.c7e, %BitAndWith.facet.cb3 [concrete]
// CHECK:STDOUT:   %ptr.00e: type = ptr_type %C [concrete]
// CHECK:STDOUT:   %pattern_type.842: type = pattern_type %ptr.00e [concrete]
// CHECK:STDOUT:   %a.param_patt.4fa: %pattern_type.842 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.eba: %pattern_type.842 = wrapper_binding_pattern a, %a.param_patt.4fa [concrete]
// CHECK:STDOUT:   %.a2b: type = fn_type_with_self_type %BitAndAssignWith.WithSelf.Op.type.d70, %BitAndAssignWith.facet.348 [concrete]
// CHECK:STDOUT:   %D: type = class_type @D [concrete]
// CHECK:STDOUT:   %BitAnd.type: type = facet_type <@BitAnd> [concrete]
// CHECK:STDOUT:   %BitAndWith.impl_witness.e35: <witness> = impl_witness @D.as.BitAndWith.impl.%BitAndWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %pattern_type.331: type = pattern_type %D [concrete]
// CHECK:STDOUT:   %.84d: Core.Form = init_form %D [concrete]
// CHECK:STDOUT:   %return.param_patt.835: %pattern_type.331 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.5ef: %pattern_type.331 = return_slot_pattern %return.param_patt.835, %D [concrete]
// CHECK:STDOUT:   %D.as.BitAndWith.impl.Op.type: type = fn_type @D.as.BitAndWith.impl.Op [concrete]
// CHECK:STDOUT:   %D.as.BitAndWith.impl.Op: %D.as.BitAndWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %BitAndWith.type.a2e: type = facet_type <@BitAndWith, @BitAndWith(%D)> [concrete]
// CHECK:STDOUT:   %BitAndWith.facet.347: %BitAndWith.type.a2e = facet_value %D, (%BitAndWith.impl_witness.e35) [concrete]
// CHECK:STDOUT:   %BitAndWith.assoc_type.aa1: type = assoc_entity_type @BitAndWith, @BitAndWith(%D) [concrete]
// CHECK:STDOUT:   %BitAndWith.WithSelf.Op.type.5d3: type = fn_type @BitAndWith.WithSelf.Op, @BitAndWith.WithSelf(%D, %BitAndWith.facet.347) [concrete]
// CHECK:STDOUT:   %assoc1.edf: %BitAndWith.assoc_type.aa1 = assoc_entity element1, imports.%Core.Op.d5f [concrete]
// CHECK:STDOUT:   %BitAndAssign.type: type = facet_type <@BitAndAssign> [concrete]
// CHECK:STDOUT:   %BitAndAssignWith.impl_witness.2bf: <witness> = impl_witness @D.as.BitAndAssignWith.impl.%BitAndAssignWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %D.as.BitAndAssignWith.impl.Op.type: type = fn_type @D.as.BitAndAssignWith.impl.Op [concrete]
// CHECK:STDOUT:   %D.as.BitAndAssignWith.impl.Op: %D.as.BitAndAssignWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %BitAndAssignWith.type.316: type = facet_type <@BitAndAssignWith, @BitAndAssignWith(%D)> [concrete]
// CHECK:STDOUT:   %BitAndAssignWith.facet.9c7: %BitAndAssignWith.type.316 = facet_value %D, (%BitAndAssignWith.impl_witness.2bf) [concrete]
// CHECK:STDOUT:   %BitAndAssignWith.WithSelf.Op.type.306: type = fn_type @BitAndAssignWith.WithSelf.Op, @BitAndAssignWith.WithSelf(%D, %BitAndAssignWith.facet.9c7) [concrete]
// CHECK:STDOUT:   %BitAndAssignWith.assoc_type.dd9: type = assoc_entity_type @BitAndAssignWith, @BitAndAssignWith(%D) [concrete]
// CHECK:STDOUT:   %assoc0.3af: %BitAndAssignWith.assoc_type.dd9 = assoc_entity element0, imports.%Core.Op.6ae [concrete]
// CHECK:STDOUT:   %a.param_patt.d0e: %pattern_type.331 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.ec5: %pattern_type.331 = wrapper_binding_pattern a, %a.param_patt.d0e [concrete]
// CHECK:STDOUT:   %b.param_patt.110: %pattern_type.331 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.14c: %pattern_type.331 = wrapper_binding_pattern b, %b.param_patt.110 [concrete]
// CHECK:STDOUT:   %.89c: type = fn_type_with_self_type %BitAndWith.WithSelf.Op.type.5d3, %BitAndWith.facet.347 [concrete]
// CHECK:STDOUT:   %ptr.4a5: type = ptr_type %D [concrete]
// CHECK:STDOUT:   %pattern_type.ceb: type = pattern_type %ptr.4a5 [concrete]
// CHECK:STDOUT:   %a.param_patt.609: %pattern_type.ceb = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.fac: %pattern_type.ceb = wrapper_binding_pattern a, %a.param_patt.609 [concrete]
// CHECK:STDOUT:   %.a6c: type = fn_type_with_self_type %BitAndAssignWith.WithSelf.Op.type.306, %BitAndAssignWith.facet.9c7 [concrete]
// CHECK:STDOUT:   %pattern_type.162: type = pattern_type %BitAnd.type [concrete]
// CHECK:STDOUT:   %T.patt.a7d: %pattern_type.162 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.e2f: %BitAnd.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.e81: type = facet_access_type %T.e2f [symbolic]
// CHECK:STDOUT:   %pattern_type.5d2: type = pattern_type %T.as_type.e81 [symbolic]
// CHECK:STDOUT:   %a.param_patt.7a1: %pattern_type.5d2 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %a.patt.03e: %pattern_type.5d2 = wrapper_binding_pattern a, %a.param_patt.7a1 [symbolic]
// CHECK:STDOUT:   %b.param_patt.a93: %pattern_type.5d2 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %b.patt.39b: %pattern_type.5d2 = wrapper_binding_pattern b, %b.param_patt.a93 [symbolic]
// CHECK:STDOUT:   %.7f3: Core.Form = init_form %T.as_type.e81 [symbolic]
// CHECK:STDOUT:   %return.param_patt.f76: %pattern_type.5d2 = out_param_pattern [symbolic]
// CHECK:STDOUT:   %return.patt.ad3: %pattern_type.5d2 = return_slot_pattern %return.param_patt.f76, %T.as_type.e81 [symbolic]
// CHECK:STDOUT:   %BitAndWith.type.b9c74f.2: type = facet_type <@BitAndWith, @BitAndWith(%T.as_type.e81)> [symbolic]
// CHECK:STDOUT:   %BitAndWith.assoc_type.d69863.2: type = assoc_entity_type @BitAndWith, @BitAndWith(%T.as_type.e81) [symbolic]
// CHECK:STDOUT:   %assoc1.69b7de.2: %BitAndWith.assoc_type.d69863.2 = assoc_entity element1, imports.%Core.Op.d5f [symbolic]
// CHECK:STDOUT:   %require_complete.32f: <witness> = require_complete_type %BitAndWith.type.b9c74f.2 [symbolic]
// CHECK:STDOUT:   %BitAndWith.lookup_impl_witness.452: <witness> = lookup_impl_witness %T.e2f, @BitAndWith, @BitAndWith(%T.as_type.e81) [symbolic]
// CHECK:STDOUT:   %BitAndWith.facet.399: %BitAndWith.type.b9c74f.2 = facet_value %T.as_type.e81, (%BitAndWith.lookup_impl_witness.452) [symbolic]
// CHECK:STDOUT:   %BitAndWith.WithSelf.Op.type.995: type = fn_type @BitAndWith.WithSelf.Op, @BitAndWith.WithSelf(%T.as_type.e81, %BitAndWith.facet.399) [symbolic]
// CHECK:STDOUT:   %.644: type = fn_type_with_self_type %BitAndWith.WithSelf.Op.type.995, %BitAndWith.facet.399 [symbolic]
// CHECK:STDOUT:   %impl.elem1.0f8: %.644 = impl_witness_access %BitAndWith.lookup_impl_witness.452, element1 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.d48: <specific function> = specific_impl_function %impl.elem1.0f8, @BitAndWith.WithSelf.Op(%T.as_type.e81, %BitAndWith.facet.399) [symbolic]
// CHECK:STDOUT:   %pattern_type.e2a: type = pattern_type %BitAndAssign.type [concrete]
// CHECK:STDOUT:   %T.patt.403: %pattern_type.e2a = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.a91: %BitAndAssign.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.240: type = facet_access_type %T.a91 [symbolic]
// CHECK:STDOUT:   %ptr.51d: type = ptr_type %T.as_type.240 [symbolic]
// CHECK:STDOUT:   %pattern_type.bb1: type = pattern_type %ptr.51d [symbolic]
// CHECK:STDOUT:   %a.param_patt.07f: %pattern_type.bb1 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %a.patt.dfc: %pattern_type.bb1 = wrapper_binding_pattern a, %a.param_patt.07f [symbolic]
// CHECK:STDOUT:   %pattern_type.249: type = pattern_type %T.as_type.240 [symbolic]
// CHECK:STDOUT:   %b.param_patt.34f: %pattern_type.249 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %b.patt.11d: %pattern_type.249 = wrapper_binding_pattern b, %b.param_patt.34f [symbolic]
// CHECK:STDOUT:   %BitAndAssignWith.type.965fda.2: type = facet_type <@BitAndAssignWith, @BitAndAssignWith(%T.as_type.240)> [symbolic]
// CHECK:STDOUT:   %BitAndAssignWith.assoc_type.fdc85a.2: type = assoc_entity_type @BitAndAssignWith, @BitAndAssignWith(%T.as_type.240) [symbolic]
// CHECK:STDOUT:   %assoc0.11c099.2: %BitAndAssignWith.assoc_type.fdc85a.2 = assoc_entity element0, imports.%Core.Op.6ae [symbolic]
// CHECK:STDOUT:   %require_complete.6ae44b.2: <witness> = require_complete_type %BitAndAssignWith.type.965fda.2 [symbolic]
// CHECK:STDOUT:   %BitAndAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.a91, @BitAndAssignWith, @BitAndAssignWith(%T.as_type.240) [symbolic]
// CHECK:STDOUT:   %BitAndAssignWith.facet.a47: %BitAndAssignWith.type.965fda.2 = facet_value %T.as_type.240, (%BitAndAssignWith.lookup_impl_witness) [symbolic]
// CHECK:STDOUT:   %BitAndAssignWith.WithSelf.Op.type.07e: type = fn_type @BitAndAssignWith.WithSelf.Op, @BitAndAssignWith.WithSelf(%T.as_type.240, %BitAndAssignWith.facet.a47) [symbolic]
// CHECK:STDOUT:   %.845: type = fn_type_with_self_type %BitAndAssignWith.WithSelf.Op.type.07e, %BitAndAssignWith.facet.a47 [symbolic]
// CHECK:STDOUT:   %impl.elem0.827: %.845 = impl_witness_access %BitAndAssignWith.lookup_impl_witness, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.655: <specific function> = specific_impl_function %impl.elem0.827, @BitAndAssignWith.WithSelf.Op(%T.as_type.240, %BitAndAssignWith.facet.a47) [symbolic]
// CHECK:STDOUT:   %int_32: Core.IntLiteral = int_value 32 [concrete]
// CHECK:STDOUT:   %N: Core.IntLiteral = symbolic_binding N, 0 [symbolic]
// CHECK:STDOUT:   %Int.d4bbe0.1: type = class_type @Int, @Int(%N) [symbolic]
// CHECK:STDOUT:   %i32: type = class_type @Int, @Int(%int_32) [concrete]
// CHECK:STDOUT:   %pattern_type.d94: type = pattern_type %i32 [concrete]
// CHECK:STDOUT:   %ptr.a17: type = ptr_type %i32 [concrete]
// CHECK:STDOUT:   %pattern_type.7dc: type = pattern_type %ptr.a17 [concrete]
// CHECK:STDOUT:   %i32.builtin: type = int_type signed, %int_32 [concrete]
// CHECK:STDOUT:   %complete_type.f8a: <witness> = complete_type_witness %i32.builtin [concrete]
// CHECK:STDOUT:   %BitAnd.facet.ab5: %BitAnd.type = facet_value %C, (%BitAndWith.impl_witness.f5e) [concrete]
// CHECK:STDOUT:   %BitAndAssign.facet.82d: %BitAndAssign.type = facet_value %C, (%BitAndAssignWith.impl_witness.d7a) [concrete]
// CHECK:STDOUT:   %BitAnd.facet.e78: %BitAnd.type = facet_value %D, (%BitAndWith.impl_witness.e35) [concrete]
// CHECK:STDOUT:   %BitAndAssign.facet.800: %BitAndAssign.type = facet_value %D, (%BitAndAssignWith.impl_witness.2bf) [concrete]
// CHECK:STDOUT:   %Int.as.BitAndWith.impl.Op.type.9b6: type = fn_type @Int.as.BitAndWith.impl.Op.1, @Int.as.BitAndWith.impl.da8(%N) [symbolic]
// CHECK:STDOUT:   %Int.as.BitAndWith.impl.Op.ad2: %Int.as.BitAndWith.impl.Op.type.9b6 = struct_value () [symbolic]
// CHECK:STDOUT:   %ImplicitAs.type.588eac.1: type = facet_type <@ImplicitAs, @ImplicitAs(%Int.d4bbe0.1)> [symbolic]
// CHECK:STDOUT:   %U.198: %ImplicitAs.type.588eac.1 = symbolic_binding U, 1 [symbolic]
// CHECK:STDOUT:   %BitAndWith.type.92d: type = facet_type <@BitAndWith, @BitAndWith(%i32)> [concrete]
// CHECK:STDOUT:   %BitAndWith.impl_witness.0b2: <witness> = impl_witness imports.%BitAndWith.impl_witness_table.949, @Int.as.BitAndWith.impl.da8(%int_32) [concrete]
// CHECK:STDOUT:   %BitAndWith.assoc_type.4cc: type = assoc_entity_type @BitAndWith, @BitAndWith(%i32) [concrete]
// CHECK:STDOUT:   %assoc1.5ea: %BitAndWith.assoc_type.4cc = assoc_entity element1, imports.%Core.Op.d5f [concrete]
// CHECK:STDOUT:   %complete_type.6b9: <witness> = complete_type_witness %BitAndWith.type.92d [concrete]
// CHECK:STDOUT:   %Int.as.BitAndWith.impl.Op.type.408: type = fn_type @Int.as.BitAndWith.impl.Op.1, @Int.as.BitAndWith.impl.da8(%int_32) [concrete]
// CHECK:STDOUT:   %Int.as.BitAndWith.impl.Op.fb7: %Int.as.BitAndWith.impl.Op.type.408 = struct_value () [concrete]
// CHECK:STDOUT:   %BitAnd.facet.67f: %BitAnd.type = facet_value %i32, (%BitAndWith.impl_witness.0b2) [concrete]
// CHECK:STDOUT:   %a.param_patt.076: %pattern_type.d94 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.96f: %pattern_type.d94 = wrapper_binding_pattern a, %a.param_patt.076 [concrete]
// CHECK:STDOUT:   %b.param_patt.1a2: %pattern_type.d94 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.3ca: %pattern_type.d94 = wrapper_binding_pattern b, %b.param_patt.1a2 [concrete]
// CHECK:STDOUT:   %.0b3: Core.Form = init_form %i32 [concrete]
// CHECK:STDOUT:   %return.param_patt.299: %pattern_type.d94 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.6fa: %pattern_type.d94 = return_slot_pattern %return.param_patt.299, %i32 [concrete]
// CHECK:STDOUT:   %Int.as.BitAndAssignWith.impl.Op.type.fdfc49.1: type = fn_type @Int.as.BitAndAssignWith.impl.Op.1, @Int.as.BitAndAssignWith.impl(%N, %U.198) [symbolic]
// CHECK:STDOUT:   %Int.as.BitAndAssignWith.impl.Op.4dcc4c.1: %Int.as.BitAndAssignWith.impl.Op.type.fdfc49.1 = struct_value () [symbolic]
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
// CHECK:STDOUT:   %BitAndAssignWith.type.570: type = facet_type <@BitAndAssignWith, @BitAndAssignWith(%i32)> [concrete]
// CHECK:STDOUT:   %BitAndAssignWith.impl_witness.279: <witness> = impl_witness imports.%BitAndAssignWith.impl_witness_table, @Int.as.BitAndAssignWith.impl(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %BitAndAssign.facet.4c0: %BitAndAssign.type = facet_value %i32, (%BitAndAssignWith.impl_witness.279) [concrete]
// CHECK:STDOUT:   %a.param_patt.977: %pattern_type.7dc = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.b70: %pattern_type.7dc = wrapper_binding_pattern a, %a.param_patt.977 [concrete]
// CHECK:STDOUT:   %complete_type.5b4: <witness> = complete_type_witness %BitAndWith.type.e87 [concrete]
// CHECK:STDOUT:   %complete_type.a56: <witness> = complete_type_witness %ptr.00e [concrete]
// CHECK:STDOUT:   %complete_type.08d: <witness> = complete_type_witness %BitAndAssignWith.type.48e [concrete]
// CHECK:STDOUT:   %complete_type.d9e: <witness> = complete_type_witness %BitAndWith.type.a2e [concrete]
// CHECK:STDOUT:   %complete_type.320: <witness> = complete_type_witness %ptr.4a5 [concrete]
// CHECK:STDOUT:   %complete_type.12b: <witness> = complete_type_witness %BitAndAssignWith.type.316 [concrete]
// CHECK:STDOUT:   %BitAndWith.facet.ae7: %BitAndWith.type.92d = facet_value %i32, (%BitAndWith.impl_witness.0b2) [concrete]
// CHECK:STDOUT:   %BitAndWith.WithSelf.Op.type.31d: type = fn_type @BitAndWith.WithSelf.Op, @BitAndWith.WithSelf(%i32, %BitAndWith.facet.ae7) [concrete]
// CHECK:STDOUT:   %.ccc: type = fn_type_with_self_type %BitAndWith.WithSelf.Op.type.31d, %BitAndWith.facet.ae7 [concrete]
// CHECK:STDOUT:   %Int.as.BitAndWith.impl.Op.specific_fn.0f1: <specific function> = specific_function %Int.as.BitAndWith.impl.Op.fb7, @Int.as.BitAndWith.impl.Op.1(%int_32) [concrete]
// CHECK:STDOUT:   %complete_type.1b1: <witness> = complete_type_witness %ptr.a17 [concrete]
// CHECK:STDOUT:   %BitAndAssignWith.assoc_type.875: type = assoc_entity_type @BitAndAssignWith, @BitAndAssignWith(%i32) [concrete]
// CHECK:STDOUT:   %assoc0.0bf: %BitAndAssignWith.assoc_type.875 = assoc_entity element0, imports.%Core.Op.6ae [concrete]
// CHECK:STDOUT:   %complete_type.83a: <witness> = complete_type_witness %BitAndAssignWith.type.570 [concrete]
// CHECK:STDOUT:   %BitAndAssignWith.facet.360: %BitAndAssignWith.type.570 = facet_value %i32, (%BitAndAssignWith.impl_witness.279) [concrete]
// CHECK:STDOUT:   %BitAndAssignWith.WithSelf.Op.type.204: type = fn_type @BitAndAssignWith.WithSelf.Op, @BitAndAssignWith.WithSelf(%i32, %BitAndAssignWith.facet.360) [concrete]
// CHECK:STDOUT:   %.244: type = fn_type_with_self_type %BitAndAssignWith.WithSelf.Op.type.204, %BitAndAssignWith.facet.360 [concrete]
// CHECK:STDOUT:   %Int.as.BitAndAssignWith.impl.Op.type.835a72.2: type = fn_type @Int.as.BitAndAssignWith.impl.Op.1, @Int.as.BitAndAssignWith.impl(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %Int.as.BitAndAssignWith.impl.Op.b447d9.2: %Int.as.BitAndAssignWith.impl.Op.type.835a72.2 = struct_value () [concrete]
// CHECK:STDOUT:   %Int.as.BitAndAssignWith.impl.Op.specific_fn.73e41e.1: <specific function> = specific_function %Int.as.BitAndAssignWith.impl.Op.b447d9.2, @Int.as.BitAndAssignWith.impl.Op.1(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core.import_ref.595: @BitAndWith.WithSelf.%BitAndWith.assoc_type (%BitAndWith.assoc_type.657) = import_ref Core//prelude/operators/bitwise, loc{{\d+_\d+}}, loaded [symbolic = @BitAndWith.WithSelf.%assoc1 (constants.%assoc1.7dc)]
// CHECK:STDOUT:   %Core.Op.d5f: @BitAndWith.WithSelf.%BitAndWith.WithSelf.Op.type (%BitAndWith.WithSelf.Op.type.2e4) = import_ref Core//prelude/operators/bitwise, Op, loaded [symbolic = @BitAndWith.WithSelf.%BitAndWith.WithSelf.Op (constants.%BitAndWith.WithSelf.Op.260)]
// CHECK:STDOUT:   %Core.import_ref.fab: @BitAndAssignWith.WithSelf.%BitAndAssignWith.assoc_type (%BitAndAssignWith.assoc_type.867) = import_ref Core//prelude/operators/bitwise, loc{{\d+_\d+}}, loaded [symbolic = @BitAndAssignWith.WithSelf.%assoc0 (constants.%assoc0.43a)]
// CHECK:STDOUT:   %Core.Op.6ae: @BitAndAssignWith.WithSelf.%BitAndAssignWith.WithSelf.Op.type (%BitAndAssignWith.WithSelf.Op.type.181) = import_ref Core//prelude/operators/bitwise, Op, loaded [symbolic = @BitAndAssignWith.WithSelf.%BitAndAssignWith.WithSelf.Op (constants.%BitAndAssignWith.WithSelf.Op.a5b)]
// CHECK:STDOUT:   %Core.import_ref.ebd: type = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.BitAndWith.impl.da8.%Int (constants.%Int.d4bbe0.1)]
// CHECK:STDOUT:   %Core.import_ref.f97: @Int.as.BitAndWith.impl.da8.%Int.as.BitAndWith.impl.Op.type (%Int.as.BitAndWith.impl.Op.type.9b6) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.BitAndWith.impl.da8.%Int.as.BitAndWith.impl.Op (constants.%Int.as.BitAndWith.impl.Op.ad2)]
// CHECK:STDOUT:   %BitAndWith.impl_witness_table.949 = impl_witness_table (%Core.import_ref.ebd, %Core.import_ref.f97), @Int.as.BitAndWith.impl.da8 [concrete]
// CHECK:STDOUT:   %Core.import_ref.a45: @Int.as.BitAndAssignWith.impl.%Int.as.BitAndAssignWith.impl.Op.type.2 (%Int.as.BitAndAssignWith.impl.Op.type.fdfc49.1) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.BitAndAssignWith.impl.%Int.as.BitAndAssignWith.impl.Op.2 (constants.%Int.as.BitAndAssignWith.impl.Op.4dcc4c.1)]
// CHECK:STDOUT:   %BitAndAssignWith.impl_witness_table = impl_witness_table (%Core.import_ref.a45), @Int.as.BitAndAssignWith.impl [concrete]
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
// CHECK:STDOUT:   %impl.elem1: %.41d = impl_witness_access constants.%BitAndWith.impl_witness.f5e, element1 [concrete = constants.%C.as.BitAndWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %a.ref, %impl.elem1
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %C.as.BitAndWith.impl.Op.call: init %C to %.loc28_26.1 = call %bound_method(%a.ref, %b.ref)
// CHECK:STDOUT:   return %C.as.BitAndWith.impl.Op.call to %return.param
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestAssign(%a.param: %ptr.00e, %b.param: %C) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.ref: %ptr.00e = name_ref a, %a
// CHECK:STDOUT:   %.loc36: ref %C = deref %a.ref
// CHECK:STDOUT:   %b.ref: %C = name_ref b, %b
// CHECK:STDOUT:   %impl.elem0: %.a2b = impl_witness_access constants.%BitAndAssignWith.impl_witness.d7a, element0 [concrete = constants.%C.as.BitAndAssignWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %.loc36, %impl.elem0
// CHECK:STDOUT:   %C.as.BitAndAssignWith.impl.Op.call: init %empty_tuple.type = call %bound_method(%.loc36, %b.ref)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestNamedConstraintOp(%a.param: %D, %b.param: %D) -> out %return.param: %D {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.ref: %D = name_ref a, %a
// CHECK:STDOUT:   %b.ref: %D = name_ref b, %b
// CHECK:STDOUT:   %impl.elem1: %.89c = impl_witness_access constants.%BitAndWith.impl_witness.e35, element1 [concrete = constants.%D.as.BitAndWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %a.ref, %impl.elem1
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %D.as.BitAndWith.impl.Op.call: init %D to %.loc51_41.1 = call %bound_method(%a.ref, %b.ref)
// CHECK:STDOUT:   return %D.as.BitAndWith.impl.Op.call to %return.param
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestNamedConstraintAssign(%a.param: %ptr.4a5, %b.param: %D) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.ref: %ptr.4a5 = name_ref a, %a
// CHECK:STDOUT:   %.loc59: ref %D = deref %a.ref
// CHECK:STDOUT:   %b.ref: %D = name_ref b, %b
// CHECK:STDOUT:   %impl.elem0: %.a6c = impl_witness_access constants.%BitAndAssignWith.impl_witness.2bf, element0 [concrete = constants.%D.as.BitAndAssignWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %.loc59, %impl.elem0
// CHECK:STDOUT:   %D.as.BitAndAssignWith.impl.Op.call: init %empty_tuple.type = call %bound_method(%.loc59, %b.ref)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestGenericOp(%T.loc63_19.2: %BitAnd.type) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %BitAndWith.type.loc65_12.2: type = facet_type <@BitAndWith, @BitAndWith(%T.as_type.loc63_37.1)> [symbolic = %BitAndWith.type.loc65_12.2 (constants.%BitAndWith.type.b9c74f.2)]
// CHECK:STDOUT:   %require_complete.loc65: <witness> = require_complete_type %BitAndWith.type.loc65_12.2 [symbolic = %require_complete.loc65 (constants.%require_complete.32f)]
// CHECK:STDOUT:   %BitAndWith.assoc_type: type = assoc_entity_type @BitAndWith, @BitAndWith(%T.as_type.loc63_37.1) [symbolic = %BitAndWith.assoc_type (constants.%BitAndWith.assoc_type.d69863.2)]
// CHECK:STDOUT:   %assoc1: @TestGenericOp.%BitAndWith.assoc_type (%BitAndWith.assoc_type.d69863.2) = assoc_entity element1, imports.%Core.Op.d5f [symbolic = %assoc1 (constants.%assoc1.69b7de.2)]
// CHECK:STDOUT:   %BitAndWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc63_19.1, @BitAndWith, @BitAndWith(%T.as_type.loc63_37.1) [symbolic = %BitAndWith.lookup_impl_witness (constants.%BitAndWith.lookup_impl_witness.452)]
// CHECK:STDOUT:   %BitAndWith.facet: @TestGenericOp.%BitAndWith.type.loc65_12.2 (%BitAndWith.type.b9c74f.2) = facet_value %T.as_type.loc63_37.1, (%BitAndWith.lookup_impl_witness) [symbolic = %BitAndWith.facet (constants.%BitAndWith.facet.399)]
// CHECK:STDOUT:   %BitAndWith.WithSelf.Op.type: type = fn_type @BitAndWith.WithSelf.Op, @BitAndWith.WithSelf(%T.as_type.loc63_37.1, %BitAndWith.facet) [symbolic = %BitAndWith.WithSelf.Op.type (constants.%BitAndWith.WithSelf.Op.type.995)]
// CHECK:STDOUT:   %.loc65_12.2: type = fn_type_with_self_type %BitAndWith.WithSelf.Op.type, %BitAndWith.facet [symbolic = %.loc65_12.2 (constants.%.644)]
// CHECK:STDOUT:   %impl.elem1.loc65_12.2: @TestGenericOp.%.loc65_12.2 (%.644) = impl_witness_access %BitAndWith.lookup_impl_witness, element1 [symbolic = %impl.elem1.loc65_12.2 (constants.%impl.elem1.0f8)]
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2: <specific function> = specific_impl_function %impl.elem1.loc65_12.2, @BitAndWith.WithSelf.Op(%T.as_type.loc63_37.1, %BitAndWith.facet) [symbolic = %specific_impl_fn.loc65_12.2 (constants.%specific_impl_fn.d48)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%a.param: @TestGenericOp.%T.as_type.loc63_37.1 (%T.as_type.e81), %b.param: @TestGenericOp.%T.as_type.loc63_37.1 (%T.as_type.e81)) -> out %return.param: @TestGenericOp.%T.as_type.loc63_37.1 (%T.as_type.e81) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %a.ref: @TestGenericOp.%T.as_type.loc63_37.1 (%T.as_type.e81) = name_ref a, %a
// CHECK:STDOUT:     %b.ref: @TestGenericOp.%T.as_type.loc63_37.1 (%T.as_type.e81) = name_ref b, %b
// CHECK:STDOUT:     %BitAndWith.type.loc65_12.1: type = facet_type <@BitAndWith, @BitAndWith(constants.%T.as_type.e81)> [symbolic = %BitAndWith.type.loc65_12.2 (constants.%BitAndWith.type.b9c74f.2)]
// CHECK:STDOUT:     %.loc65_12.1: @TestGenericOp.%BitAndWith.assoc_type (%BitAndWith.assoc_type.d69863.2) = specific_constant imports.%Core.import_ref.595, @BitAndWith.WithSelf(constants.%T.as_type.e81, constants.%Self.96a) [symbolic = %assoc1 (constants.%assoc1.69b7de.2)]
// CHECK:STDOUT:     %Op.ref: @TestGenericOp.%BitAndWith.assoc_type (%BitAndWith.assoc_type.d69863.2) = name_ref Op, %.loc65_12.1 [symbolic = %assoc1 (constants.%assoc1.69b7de.2)]
// CHECK:STDOUT:     %impl.elem1.loc65_12.1: @TestGenericOp.%.loc65_12.2 (%.644) = impl_witness_access constants.%BitAndWith.lookup_impl_witness.452, element1 [symbolic = %impl.elem1.loc65_12.2 (constants.%impl.elem1.0f8)]
// CHECK:STDOUT:     %bound_method.loc65_12.1: <bound method> = bound_method %a.ref, %impl.elem1.loc65_12.1
// CHECK:STDOUT:     %specific_impl_fn.loc65_12.1: <specific function> = specific_impl_function %impl.elem1.loc65_12.1, @BitAndWith.WithSelf.Op(constants.%T.as_type.e81, constants.%BitAndWith.facet.399) [symbolic = %specific_impl_fn.loc65_12.2 (constants.%specific_impl_fn.d48)]
// CHECK:STDOUT:     %bound_method.loc65_12.2: <bound method> = bound_method %a.ref, %specific_impl_fn.loc65_12.1
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %BitAndWith.WithSelf.Op.call: init @TestGenericOp.%T.as_type.loc63_37.1 (%T.as_type.e81) to %.loc63_49.1 = call %bound_method.loc65_12.2(%a.ref, %b.ref)
// CHECK:STDOUT:     return %BitAndWith.WithSelf.Op.call to %return.param
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestGenericAssign(%T.loc69_23.2: %BitAndAssign.type) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %BitAndAssignWith.type.loc71_6.2: type = facet_type <@BitAndAssignWith, @BitAndAssignWith(%T.as_type.loc69_48.1)> [symbolic = %BitAndAssignWith.type.loc71_6.2 (constants.%BitAndAssignWith.type.965fda.2)]
// CHECK:STDOUT:   %require_complete.loc71: <witness> = require_complete_type %BitAndAssignWith.type.loc71_6.2 [symbolic = %require_complete.loc71 (constants.%require_complete.6ae44b.2)]
// CHECK:STDOUT:   %BitAndAssignWith.assoc_type: type = assoc_entity_type @BitAndAssignWith, @BitAndAssignWith(%T.as_type.loc69_48.1) [symbolic = %BitAndAssignWith.assoc_type (constants.%BitAndAssignWith.assoc_type.fdc85a.2)]
// CHECK:STDOUT:   %assoc0: @TestGenericAssign.%BitAndAssignWith.assoc_type (%BitAndAssignWith.assoc_type.fdc85a.2) = assoc_entity element0, imports.%Core.Op.6ae [symbolic = %assoc0 (constants.%assoc0.11c099.2)]
// CHECK:STDOUT:   %BitAndAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc69_23.1, @BitAndAssignWith, @BitAndAssignWith(%T.as_type.loc69_48.1) [symbolic = %BitAndAssignWith.lookup_impl_witness (constants.%BitAndAssignWith.lookup_impl_witness)]
// CHECK:STDOUT:   %BitAndAssignWith.facet: @TestGenericAssign.%BitAndAssignWith.type.loc71_6.2 (%BitAndAssignWith.type.965fda.2) = facet_value %T.as_type.loc69_48.1, (%BitAndAssignWith.lookup_impl_witness) [symbolic = %BitAndAssignWith.facet (constants.%BitAndAssignWith.facet.a47)]
// CHECK:STDOUT:   %BitAndAssignWith.WithSelf.Op.type: type = fn_type @BitAndAssignWith.WithSelf.Op, @BitAndAssignWith.WithSelf(%T.as_type.loc69_48.1, %BitAndAssignWith.facet) [symbolic = %BitAndAssignWith.WithSelf.Op.type (constants.%BitAndAssignWith.WithSelf.Op.type.07e)]
// CHECK:STDOUT:   %.loc71_6.2: type = fn_type_with_self_type %BitAndAssignWith.WithSelf.Op.type, %BitAndAssignWith.facet [symbolic = %.loc71_6.2 (constants.%.845)]
// CHECK:STDOUT:   %impl.elem0.loc71_6.2: @TestGenericAssign.%.loc71_6.2 (%.845) = impl_witness_access %BitAndAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc71_6.2 (constants.%impl.elem0.827)]
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2: <specific function> = specific_impl_function %impl.elem0.loc71_6.2, @BitAndAssignWith.WithSelf.Op(%T.as_type.loc69_48.1, %BitAndAssignWith.facet) [symbolic = %specific_impl_fn.loc71_6.2 (constants.%specific_impl_fn.655)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%a.param: @TestGenericAssign.%ptr.loc69_48.1 (%ptr.51d), %b.param: @TestGenericAssign.%T.as_type.loc69_48.1 (%T.as_type.240)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %a.ref: @TestGenericAssign.%ptr.loc69_48.1 (%ptr.51d) = name_ref a, %a
// CHECK:STDOUT:     %.loc71_3: ref @TestGenericAssign.%T.as_type.loc69_48.1 (%T.as_type.240) = deref %a.ref
// CHECK:STDOUT:     %b.ref: @TestGenericAssign.%T.as_type.loc69_48.1 (%T.as_type.240) = name_ref b, %b
// CHECK:STDOUT:     %BitAndAssignWith.type.loc71_6.1: type = facet_type <@BitAndAssignWith, @BitAndAssignWith(constants.%T.as_type.240)> [symbolic = %BitAndAssignWith.type.loc71_6.2 (constants.%BitAndAssignWith.type.965fda.2)]
// CHECK:STDOUT:     %.loc71_6.1: @TestGenericAssign.%BitAndAssignWith.assoc_type (%BitAndAssignWith.assoc_type.fdc85a.2) = specific_constant imports.%Core.import_ref.fab, @BitAndAssignWith.WithSelf(constants.%T.as_type.240, constants.%Self.810) [symbolic = %assoc0 (constants.%assoc0.11c099.2)]
// CHECK:STDOUT:     %Op.ref: @TestGenericAssign.%BitAndAssignWith.assoc_type (%BitAndAssignWith.assoc_type.fdc85a.2) = name_ref Op, %.loc71_6.1 [symbolic = %assoc0 (constants.%assoc0.11c099.2)]
// CHECK:STDOUT:     %impl.elem0.loc71_6.1: @TestGenericAssign.%.loc71_6.2 (%.845) = impl_witness_access constants.%BitAndAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc71_6.2 (constants.%impl.elem0.827)]
// CHECK:STDOUT:     %bound_method.loc71_6.1: <bound method> = bound_method %.loc71_3, %impl.elem0.loc71_6.1
// CHECK:STDOUT:     %specific_impl_fn.loc71_6.1: <specific function> = specific_impl_function %impl.elem0.loc71_6.1, @BitAndAssignWith.WithSelf.Op(constants.%T.as_type.240, constants.%BitAndAssignWith.facet.a47) [symbolic = %specific_impl_fn.loc71_6.2 (constants.%specific_impl_fn.655)]
// CHECK:STDOUT:     %bound_method.loc71_6.2: <bound method> = bound_method %.loc71_3, %specific_impl_fn.loc71_6.1
// CHECK:STDOUT:     %BitAndAssignWith.WithSelf.Op.call: init %empty_tuple.type = call %bound_method.loc71_6.2(%.loc71_3, %b.ref)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%T.e2f) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.a7d
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%T.e2f
// CHECK:STDOUT:   %T.as_type.loc63_37.1 => constants.%T.as_type.e81
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.5d2
// CHECK:STDOUT:   %a.param_patt.loc63_35.2 => constants.%a.param_patt.7a1
// CHECK:STDOUT:   %a.patt.loc63_35.2 => constants.%a.patt.03e
// CHECK:STDOUT:   %b.param_patt.loc63_41.2 => constants.%b.param_patt.a93
// CHECK:STDOUT:   %b.patt.loc63_41.2 => constants.%b.patt.39b
// CHECK:STDOUT:   %.loc63_49.2 => constants.%.7f3
// CHECK:STDOUT:   %return.param_patt.loc63_49.2 => constants.%return.param_patt.f76
// CHECK:STDOUT:   %return.patt.loc63_46.2 => constants.%return.patt.ad3
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%T.a91) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.403
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%T.a91
// CHECK:STDOUT:   %T.as_type.loc69_48.1 => constants.%T.as_type.240
// CHECK:STDOUT:   %ptr.loc69_48.1 => constants.%ptr.51d
// CHECK:STDOUT:   %pattern_type.loc69_45 => constants.%pattern_type.bb1
// CHECK:STDOUT:   %a.param_patt.loc69_45.2 => constants.%a.param_patt.07f
// CHECK:STDOUT:   %a.patt.loc69_45.2 => constants.%a.patt.dfc
// CHECK:STDOUT:   %pattern_type.loc69_52 => constants.%pattern_type.249
// CHECK:STDOUT:   %b.param_patt.loc69_52.2 => constants.%b.param_patt.34f
// CHECK:STDOUT:   %b.patt.loc69_52.2 => constants.%b.patt.11d
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%BitAnd.facet.ab5) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.a7d
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%BitAnd.facet.ab5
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
// CHECK:STDOUT:   %BitAndWith.type.loc65_12.2 => constants.%BitAndWith.type.e87
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.5b4
// CHECK:STDOUT:   %BitAndWith.assoc_type => constants.%BitAndWith.assoc_type.409
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.3f1
// CHECK:STDOUT:   %BitAndWith.lookup_impl_witness => constants.%BitAndWith.impl_witness.f5e
// CHECK:STDOUT:   %BitAndWith.facet => constants.%BitAndWith.facet.cb3
// CHECK:STDOUT:   %BitAndWith.WithSelf.Op.type => constants.%BitAndWith.WithSelf.Op.type.c7e
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.41d
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%C.as.BitAndWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%C.as.BitAndWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%BitAndAssign.facet.82d) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.403
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%BitAndAssign.facet.82d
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
// CHECK:STDOUT:   %BitAndAssignWith.type.loc71_6.2 => constants.%BitAndAssignWith.type.48e
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.08d
// CHECK:STDOUT:   %BitAndAssignWith.assoc_type => constants.%BitAndAssignWith.assoc_type.c8f
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.087
// CHECK:STDOUT:   %BitAndAssignWith.lookup_impl_witness => constants.%BitAndAssignWith.impl_witness.d7a
// CHECK:STDOUT:   %BitAndAssignWith.facet => constants.%BitAndAssignWith.facet.348
// CHECK:STDOUT:   %BitAndAssignWith.WithSelf.Op.type => constants.%BitAndAssignWith.WithSelf.Op.type.d70
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.a2b
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%C.as.BitAndAssignWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%C.as.BitAndAssignWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%BitAnd.facet.e78) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.a7d
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%BitAnd.facet.e78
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
// CHECK:STDOUT:   %BitAndWith.type.loc65_12.2 => constants.%BitAndWith.type.a2e
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.d9e
// CHECK:STDOUT:   %BitAndWith.assoc_type => constants.%BitAndWith.assoc_type.aa1
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.edf
// CHECK:STDOUT:   %BitAndWith.lookup_impl_witness => constants.%BitAndWith.impl_witness.e35
// CHECK:STDOUT:   %BitAndWith.facet => constants.%BitAndWith.facet.347
// CHECK:STDOUT:   %BitAndWith.WithSelf.Op.type => constants.%BitAndWith.WithSelf.Op.type.5d3
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.89c
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%D.as.BitAndWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%D.as.BitAndWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%BitAndAssign.facet.800) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.403
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%BitAndAssign.facet.800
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
// CHECK:STDOUT:   %BitAndAssignWith.type.loc71_6.2 => constants.%BitAndAssignWith.type.316
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.12b
// CHECK:STDOUT:   %BitAndAssignWith.assoc_type => constants.%BitAndAssignWith.assoc_type.dd9
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.3af
// CHECK:STDOUT:   %BitAndAssignWith.lookup_impl_witness => constants.%BitAndAssignWith.impl_witness.2bf
// CHECK:STDOUT:   %BitAndAssignWith.facet => constants.%BitAndAssignWith.facet.9c7
// CHECK:STDOUT:   %BitAndAssignWith.WithSelf.Op.type => constants.%BitAndAssignWith.WithSelf.Op.type.306
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.a6c
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%D.as.BitAndAssignWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%D.as.BitAndAssignWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%BitAnd.facet.67f) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.a7d
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%BitAnd.facet.67f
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
// CHECK:STDOUT:   %BitAndWith.type.loc65_12.2 => constants.%BitAndWith.type.92d
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.6b9
// CHECK:STDOUT:   %BitAndWith.assoc_type => constants.%BitAndWith.assoc_type.4cc
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.5ea
// CHECK:STDOUT:   %BitAndWith.lookup_impl_witness => constants.%BitAndWith.impl_witness.0b2
// CHECK:STDOUT:   %BitAndWith.facet => constants.%BitAndWith.facet.ae7
// CHECK:STDOUT:   %BitAndWith.WithSelf.Op.type => constants.%BitAndWith.WithSelf.Op.type.31d
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.ccc
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%Int.as.BitAndWith.impl.Op.fb7
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%Int.as.BitAndWith.impl.Op.specific_fn.0f1
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%BitAndAssign.facet.4c0) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.403
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%BitAndAssign.facet.4c0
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
// CHECK:STDOUT:   %BitAndAssignWith.type.loc71_6.2 => constants.%BitAndAssignWith.type.570
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.83a
// CHECK:STDOUT:   %BitAndAssignWith.assoc_type => constants.%BitAndAssignWith.assoc_type.875
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.0bf
// CHECK:STDOUT:   %BitAndAssignWith.lookup_impl_witness => constants.%BitAndAssignWith.impl_witness.279
// CHECK:STDOUT:   %BitAndAssignWith.facet => constants.%BitAndAssignWith.facet.360
// CHECK:STDOUT:   %BitAndAssignWith.WithSelf.Op.type => constants.%BitAndAssignWith.WithSelf.Op.type.204
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.244
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%Int.as.BitAndAssignWith.impl.Op.b447d9.2
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%Int.as.BitAndAssignWith.impl.Op.specific_fn.73e41e.1
// CHECK:STDOUT: }
// CHECK:STDOUT:
