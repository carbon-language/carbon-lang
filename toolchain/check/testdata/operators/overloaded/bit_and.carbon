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
// CHECK:STDOUT:   %BitAndWith.type.db7: type = facet_type <@BitAndWith, @BitAndWith(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.cf1: %BitAndWith.type.db7 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %BitAndWith.assoc_type.657: type = assoc_entity_type @BitAndWith, @BitAndWith(%Other) [symbolic]
// CHECK:STDOUT:   %BitAndWith.WithSelf.Op.type.e84: type = fn_type @BitAndWith.WithSelf.Op, @BitAndWith.WithSelf(%Other, %Self.cf1) [symbolic]
// CHECK:STDOUT:   %BitAndWith.WithSelf.Op.fc5: %BitAndWith.WithSelf.Op.type.e84 = struct_value () [symbolic]
// CHECK:STDOUT:   %BitAndWith.type.d29: type = facet_type <@BitAndWith, @BitAndWith(%C)> [concrete]
// CHECK:STDOUT:   %BitAndWith.assoc_type.409: type = assoc_entity_type @BitAndWith, @BitAndWith(%C) [concrete]
// CHECK:STDOUT:   %assoc1.7b8: %BitAndWith.assoc_type.409 = assoc_entity element1, imports.%Core.import_ref.f96 [concrete]
// CHECK:STDOUT:   %BitAndWith.impl_witness.17b: <witness> = impl_witness @C.as.BitAndWith.impl.%BitAndWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %pattern_type.4a7: type = pattern_type %C [concrete]
// CHECK:STDOUT:   %.79c: Core.Form = init_form %C [concrete]
// CHECK:STDOUT:   %return.param_patt.415: %pattern_type.4a7 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.340: %pattern_type.4a7 = return_slot_pattern %return.param_patt.415, %C [concrete]
// CHECK:STDOUT:   %C.as.BitAndWith.impl.Op.type: type = fn_type @C.as.BitAndWith.impl.Op [concrete]
// CHECK:STDOUT:   %C.as.BitAndWith.impl.Op: %C.as.BitAndWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %BitAndWith.facet.921: %BitAndWith.type.d29 = facet_value %C, (%BitAndWith.impl_witness.17b) [concrete]
// CHECK:STDOUT:   %BitAndWith.WithSelf.Op.type.e83: type = fn_type @BitAndWith.WithSelf.Op, @BitAndWith.WithSelf(%C, %BitAndWith.facet.921) [concrete]
// CHECK:STDOUT:   %BitAndAssignWith.type.31e: type = facet_type <@BitAndAssignWith, @BitAndAssignWith(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.579: %BitAndAssignWith.type.31e = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %BitAndAssignWith.assoc_type.867: type = assoc_entity_type @BitAndAssignWith, @BitAndAssignWith(%Other) [symbolic]
// CHECK:STDOUT:   %BitAndAssignWith.WithSelf.Op.type.90a: type = fn_type @BitAndAssignWith.WithSelf.Op, @BitAndAssignWith.WithSelf(%Other, %Self.579) [symbolic]
// CHECK:STDOUT:   %BitAndAssignWith.WithSelf.Op.3e3: %BitAndAssignWith.WithSelf.Op.type.90a = struct_value () [symbolic]
// CHECK:STDOUT:   %BitAndAssignWith.type.5ad: type = facet_type <@BitAndAssignWith, @BitAndAssignWith(%C)> [concrete]
// CHECK:STDOUT:   %BitAndAssignWith.impl_witness.0e7: <witness> = impl_witness @C.as.BitAndAssignWith.impl.%BitAndAssignWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %BitAndAssignWith.assoc_type.c8f: type = assoc_entity_type @BitAndAssignWith, @BitAndAssignWith(%C) [concrete]
// CHECK:STDOUT:   %assoc0.b95: %BitAndAssignWith.assoc_type.c8f = assoc_entity element0, imports.%Core.import_ref.429 [concrete]
// CHECK:STDOUT:   %C.as.BitAndAssignWith.impl.Op.type: type = fn_type @C.as.BitAndAssignWith.impl.Op [concrete]
// CHECK:STDOUT:   %C.as.BitAndAssignWith.impl.Op: %C.as.BitAndAssignWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %BitAndAssignWith.facet.289: %BitAndAssignWith.type.5ad = facet_value %C, (%BitAndAssignWith.impl_witness.0e7) [concrete]
// CHECK:STDOUT:   %BitAndAssignWith.WithSelf.Op.type.fbf: type = fn_type @BitAndAssignWith.WithSelf.Op, @BitAndAssignWith.WithSelf(%C, %BitAndAssignWith.facet.289) [concrete]
// CHECK:STDOUT:   %a.param_patt.2a5: %pattern_type.4a7 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.a30: %pattern_type.4a7 = wrapper_binding_pattern a, %a.param_patt.2a5 [concrete]
// CHECK:STDOUT:   %b.param_patt.45f: %pattern_type.4a7 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.562: %pattern_type.4a7 = wrapper_binding_pattern b, %b.param_patt.45f [concrete]
// CHECK:STDOUT:   %assoc1.9ae: %BitAndWith.assoc_type.657 = assoc_entity element1, imports.%Core.import_ref.f93 [symbolic]
// CHECK:STDOUT:   %.354: type = fn_type_with_self_type %BitAndWith.WithSelf.Op.type.e83, %BitAndWith.facet.921 [concrete]
// CHECK:STDOUT:   %ptr.00e: type = ptr_type %C [concrete]
// CHECK:STDOUT:   %pattern_type.842: type = pattern_type %ptr.00e [concrete]
// CHECK:STDOUT:   %a.param_patt.4fa: %pattern_type.842 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.eba: %pattern_type.842 = wrapper_binding_pattern a, %a.param_patt.4fa [concrete]
// CHECK:STDOUT:   %assoc0.7f7: %BitAndAssignWith.assoc_type.867 = assoc_entity element0, imports.%Core.import_ref.0d6 [symbolic]
// CHECK:STDOUT:   %.8d1: type = fn_type_with_self_type %BitAndAssignWith.WithSelf.Op.type.fbf, %BitAndAssignWith.facet.289 [concrete]
// CHECK:STDOUT:   %D: type = class_type @D [concrete]
// CHECK:STDOUT:   %BitAnd.type: type = facet_type <@BitAnd> [concrete]
// CHECK:STDOUT:   %BitAndWith.impl_witness.2f2: <witness> = impl_witness @D.as.BitAndWith.impl.%BitAndWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %pattern_type.331: type = pattern_type %D [concrete]
// CHECK:STDOUT:   %.84d: Core.Form = init_form %D [concrete]
// CHECK:STDOUT:   %return.param_patt.835: %pattern_type.331 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.5ef: %pattern_type.331 = return_slot_pattern %return.param_patt.835, %D [concrete]
// CHECK:STDOUT:   %D.as.BitAndWith.impl.Op.type: type = fn_type @D.as.BitAndWith.impl.Op [concrete]
// CHECK:STDOUT:   %D.as.BitAndWith.impl.Op: %D.as.BitAndWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %BitAndWith.type.335: type = facet_type <@BitAndWith, @BitAndWith(%D)> [concrete]
// CHECK:STDOUT:   %BitAndWith.facet.cef: %BitAndWith.type.335 = facet_value %D, (%BitAndWith.impl_witness.2f2) [concrete]
// CHECK:STDOUT:   %BitAndWith.assoc_type.aa1: type = assoc_entity_type @BitAndWith, @BitAndWith(%D) [concrete]
// CHECK:STDOUT:   %BitAndWith.WithSelf.Op.type.801: type = fn_type @BitAndWith.WithSelf.Op, @BitAndWith.WithSelf(%D, %BitAndWith.facet.cef) [concrete]
// CHECK:STDOUT:   %assoc1.9c3: %BitAndWith.assoc_type.aa1 = assoc_entity element1, imports.%Core.import_ref.f96 [concrete]
// CHECK:STDOUT:   %BitAndAssign.type: type = facet_type <@BitAndAssign> [concrete]
// CHECK:STDOUT:   %BitAndAssignWith.impl_witness.224: <witness> = impl_witness @D.as.BitAndAssignWith.impl.%BitAndAssignWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %D.as.BitAndAssignWith.impl.Op.type: type = fn_type @D.as.BitAndAssignWith.impl.Op [concrete]
// CHECK:STDOUT:   %D.as.BitAndAssignWith.impl.Op: %D.as.BitAndAssignWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %BitAndAssignWith.type.f36: type = facet_type <@BitAndAssignWith, @BitAndAssignWith(%D)> [concrete]
// CHECK:STDOUT:   %BitAndAssignWith.facet.695: %BitAndAssignWith.type.f36 = facet_value %D, (%BitAndAssignWith.impl_witness.224) [concrete]
// CHECK:STDOUT:   %BitAndAssignWith.WithSelf.Op.type.e86: type = fn_type @BitAndAssignWith.WithSelf.Op, @BitAndAssignWith.WithSelf(%D, %BitAndAssignWith.facet.695) [concrete]
// CHECK:STDOUT:   %BitAndAssignWith.assoc_type.dd9: type = assoc_entity_type @BitAndAssignWith, @BitAndAssignWith(%D) [concrete]
// CHECK:STDOUT:   %assoc0.05c: %BitAndAssignWith.assoc_type.dd9 = assoc_entity element0, imports.%Core.import_ref.429 [concrete]
// CHECK:STDOUT:   %a.param_patt.d0e: %pattern_type.331 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.ec5: %pattern_type.331 = wrapper_binding_pattern a, %a.param_patt.d0e [concrete]
// CHECK:STDOUT:   %b.param_patt.110: %pattern_type.331 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.14c: %pattern_type.331 = wrapper_binding_pattern b, %b.param_patt.110 [concrete]
// CHECK:STDOUT:   %.b31: type = fn_type_with_self_type %BitAndWith.WithSelf.Op.type.801, %BitAndWith.facet.cef [concrete]
// CHECK:STDOUT:   %ptr.4a5: type = ptr_type %D [concrete]
// CHECK:STDOUT:   %pattern_type.ceb: type = pattern_type %ptr.4a5 [concrete]
// CHECK:STDOUT:   %a.param_patt.609: %pattern_type.ceb = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.fac: %pattern_type.ceb = wrapper_binding_pattern a, %a.param_patt.609 [concrete]
// CHECK:STDOUT:   %.de9: type = fn_type_with_self_type %BitAndAssignWith.WithSelf.Op.type.e86, %BitAndAssignWith.facet.695 [concrete]
// CHECK:STDOUT:   %pattern_type.a87: type = pattern_type %BitAnd.type [concrete]
// CHECK:STDOUT:   %T.patt.8e1: %pattern_type.a87 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.f09: %BitAnd.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.dda: type = facet_access_type %T.f09 [symbolic]
// CHECK:STDOUT:   %pattern_type.d0b: type = pattern_type %T.as_type.dda [symbolic]
// CHECK:STDOUT:   %a.param_patt.44d: %pattern_type.d0b = value_param_pattern [symbolic]
// CHECK:STDOUT:   %a.patt.a9c: %pattern_type.d0b = wrapper_binding_pattern a, %a.param_patt.44d [symbolic]
// CHECK:STDOUT:   %b.param_patt.dd7: %pattern_type.d0b = value_param_pattern [symbolic]
// CHECK:STDOUT:   %b.patt.1c2: %pattern_type.d0b = wrapper_binding_pattern b, %b.param_patt.dd7 [symbolic]
// CHECK:STDOUT:   %.88b: Core.Form = init_form %T.as_type.dda [symbolic]
// CHECK:STDOUT:   %return.param_patt.7e7: %pattern_type.d0b = out_param_pattern [symbolic]
// CHECK:STDOUT:   %return.patt.dbf: %pattern_type.d0b = return_slot_pattern %return.param_patt.7e7, %T.as_type.dda [symbolic]
// CHECK:STDOUT:   %BitAndWith.type.b05c4f.2: type = facet_type <@BitAndWith, @BitAndWith(%T.as_type.dda)> [symbolic]
// CHECK:STDOUT:   %BitAndWith.assoc_type.b4cacf.2: type = assoc_entity_type @BitAndWith, @BitAndWith(%T.as_type.dda) [symbolic]
// CHECK:STDOUT:   %assoc1.e6ae5d.2: %BitAndWith.assoc_type.b4cacf.2 = assoc_entity element1, imports.%Core.import_ref.f96 [symbolic]
// CHECK:STDOUT:   %require_complete.618: <witness> = require_complete_type %BitAndWith.type.b05c4f.2 [symbolic]
// CHECK:STDOUT:   %BitAndWith.lookup_impl_witness.9acee9.2: <witness> = lookup_impl_witness %T.f09, @BitAndWith, @BitAndWith(%T.as_type.dda) [symbolic]
// CHECK:STDOUT:   %BitAndWith.facet.442: %BitAndWith.type.b05c4f.2 = facet_value %T.as_type.dda, (%BitAndWith.lookup_impl_witness.9acee9.2) [symbolic]
// CHECK:STDOUT:   %BitAndWith.WithSelf.Op.type.e2e: type = fn_type @BitAndWith.WithSelf.Op, @BitAndWith.WithSelf(%T.as_type.dda, %BitAndWith.facet.442) [symbolic]
// CHECK:STDOUT:   %.ca3: type = fn_type_with_self_type %BitAndWith.WithSelf.Op.type.e2e, %BitAndWith.facet.442 [symbolic]
// CHECK:STDOUT:   %impl.elem1.a40: %.ca3 = impl_witness_access %BitAndWith.lookup_impl_witness.9acee9.2, element1 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.8a1: <specific function> = specific_impl_function %impl.elem1.a40, @BitAndWith.WithSelf.Op(%T.as_type.dda, %BitAndWith.facet.442) [symbolic]
// CHECK:STDOUT:   %pattern_type.a03: type = pattern_type %BitAndAssign.type [concrete]
// CHECK:STDOUT:   %T.patt.dfe: %pattern_type.a03 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.ed6: %BitAndAssign.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.c81: type = facet_access_type %T.ed6 [symbolic]
// CHECK:STDOUT:   %ptr.075: type = ptr_type %T.as_type.c81 [symbolic]
// CHECK:STDOUT:   %pattern_type.7cd: type = pattern_type %ptr.075 [symbolic]
// CHECK:STDOUT:   %a.param_patt.213: %pattern_type.7cd = value_param_pattern [symbolic]
// CHECK:STDOUT:   %a.patt.88b: %pattern_type.7cd = wrapper_binding_pattern a, %a.param_patt.213 [symbolic]
// CHECK:STDOUT:   %pattern_type.e34: type = pattern_type %T.as_type.c81 [symbolic]
// CHECK:STDOUT:   %b.param_patt.9a6: %pattern_type.e34 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %b.patt.4b1: %pattern_type.e34 = wrapper_binding_pattern b, %b.param_patt.9a6 [symbolic]
// CHECK:STDOUT:   %BitAndAssignWith.type.5dfe66.2: type = facet_type <@BitAndAssignWith, @BitAndAssignWith(%T.as_type.c81)> [symbolic]
// CHECK:STDOUT:   %BitAndAssignWith.assoc_type.0d809f.2: type = assoc_entity_type @BitAndAssignWith, @BitAndAssignWith(%T.as_type.c81) [symbolic]
// CHECK:STDOUT:   %assoc0.c3e2d4.2: %BitAndAssignWith.assoc_type.0d809f.2 = assoc_entity element0, imports.%Core.import_ref.429 [symbolic]
// CHECK:STDOUT:   %require_complete.ef0426.2: <witness> = require_complete_type %BitAndAssignWith.type.5dfe66.2 [symbolic]
// CHECK:STDOUT:   %BitAndAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.ed6, @BitAndAssignWith, @BitAndAssignWith(%T.as_type.c81) [symbolic]
// CHECK:STDOUT:   %BitAndAssignWith.facet.4d8: %BitAndAssignWith.type.5dfe66.2 = facet_value %T.as_type.c81, (%BitAndAssignWith.lookup_impl_witness) [symbolic]
// CHECK:STDOUT:   %BitAndAssignWith.WithSelf.Op.type.879: type = fn_type @BitAndAssignWith.WithSelf.Op, @BitAndAssignWith.WithSelf(%T.as_type.c81, %BitAndAssignWith.facet.4d8) [symbolic]
// CHECK:STDOUT:   %.fa9: type = fn_type_with_self_type %BitAndAssignWith.WithSelf.Op.type.879, %BitAndAssignWith.facet.4d8 [symbolic]
// CHECK:STDOUT:   %impl.elem0.189: %.fa9 = impl_witness_access %BitAndAssignWith.lookup_impl_witness, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.a3a: <specific function> = specific_impl_function %impl.elem0.189, @BitAndAssignWith.WithSelf.Op(%T.as_type.c81, %BitAndAssignWith.facet.4d8) [symbolic]
// CHECK:STDOUT:   %int_32: Core.IntLiteral = int_value 32 [concrete]
// CHECK:STDOUT:   %N: Core.IntLiteral = symbolic_binding N, 0 [symbolic]
// CHECK:STDOUT:   %Int.d4bbe0.1: type = class_type @Int, @Int(%N) [symbolic]
// CHECK:STDOUT:   %i32: type = class_type @Int, @Int(%int_32) [concrete]
// CHECK:STDOUT:   %pattern_type.d94: type = pattern_type %i32 [concrete]
// CHECK:STDOUT:   %ptr.a17: type = ptr_type %i32 [concrete]
// CHECK:STDOUT:   %pattern_type.7dc: type = pattern_type %ptr.a17 [concrete]
// CHECK:STDOUT:   %i32.builtin: type = int_type signed, %int_32 [concrete]
// CHECK:STDOUT:   %complete_type.f8a: <witness> = complete_type_witness %i32.builtin [concrete]
// CHECK:STDOUT:   %BitAnd.facet.edf: %BitAnd.type = facet_value %C, (%BitAndWith.impl_witness.17b) [concrete]
// CHECK:STDOUT:   %BitAndAssign.facet.8bd: %BitAndAssign.type = facet_value %C, (%BitAndAssignWith.impl_witness.0e7) [concrete]
// CHECK:STDOUT:   %BitAnd.facet.479: %BitAnd.type = facet_value %D, (%BitAndWith.impl_witness.2f2) [concrete]
// CHECK:STDOUT:   %BitAndAssign.facet.de6: %BitAndAssign.type = facet_value %D, (%BitAndAssignWith.impl_witness.224) [concrete]
// CHECK:STDOUT:   %Int.as.BitAndWith.impl.Op.type.dd1: type = fn_type @Int.as.BitAndWith.impl.Op.1, @Int.as.BitAndWith.impl.c44(%N) [symbolic]
// CHECK:STDOUT:   %Int.as.BitAndWith.impl.Op.971: %Int.as.BitAndWith.impl.Op.type.dd1 = struct_value () [symbolic]
// CHECK:STDOUT:   %ImplicitAs.type.2af437.1: type = facet_type <@ImplicitAs, @ImplicitAs(%Int.d4bbe0.1)> [symbolic]
// CHECK:STDOUT:   %U.4e4: %ImplicitAs.type.2af437.1 = symbolic_binding U, 1 [symbolic]
// CHECK:STDOUT:   %BitAndWith.type.f60: type = facet_type <@BitAndWith, @BitAndWith(%i32)> [concrete]
// CHECK:STDOUT:   %BitAndWith.impl_witness.593: <witness> = impl_witness imports.%BitAndWith.impl_witness_table.91b, @Int.as.BitAndWith.impl.c44(%int_32) [concrete]
// CHECK:STDOUT:   %BitAndWith.assoc_type.4cc: type = assoc_entity_type @BitAndWith, @BitAndWith(%i32) [concrete]
// CHECK:STDOUT:   %assoc1.857: %BitAndWith.assoc_type.4cc = assoc_entity element1, imports.%Core.import_ref.f96 [concrete]
// CHECK:STDOUT:   %complete_type.45e: <witness> = complete_type_witness %BitAndWith.type.f60 [concrete]
// CHECK:STDOUT:   %Int.as.BitAndWith.impl.Op.type.d1c: type = fn_type @Int.as.BitAndWith.impl.Op.1, @Int.as.BitAndWith.impl.c44(%int_32) [concrete]
// CHECK:STDOUT:   %Int.as.BitAndWith.impl.Op.8fd: %Int.as.BitAndWith.impl.Op.type.d1c = struct_value () [concrete]
// CHECK:STDOUT:   %BitAnd.facet.35b: %BitAnd.type = facet_value %i32, (%BitAndWith.impl_witness.593) [concrete]
// CHECK:STDOUT:   %a.param_patt.076: %pattern_type.d94 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.96f: %pattern_type.d94 = wrapper_binding_pattern a, %a.param_patt.076 [concrete]
// CHECK:STDOUT:   %b.param_patt.1a2: %pattern_type.d94 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.3ca: %pattern_type.d94 = wrapper_binding_pattern b, %b.param_patt.1a2 [concrete]
// CHECK:STDOUT:   %.0b3: Core.Form = init_form %i32 [concrete]
// CHECK:STDOUT:   %return.param_patt.299: %pattern_type.d94 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.6fa: %pattern_type.d94 = return_slot_pattern %return.param_patt.299, %i32 [concrete]
// CHECK:STDOUT:   %Int.as.BitAndAssignWith.impl.Op.type.5dc255.1: type = fn_type @Int.as.BitAndAssignWith.impl.Op.1, @Int.as.BitAndAssignWith.impl(%N, %U.4e4) [symbolic]
// CHECK:STDOUT:   %Int.as.BitAndAssignWith.impl.Op.0eadce.1: %Int.as.BitAndAssignWith.impl.Op.type.5dc255.1 = struct_value () [symbolic]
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
// CHECK:STDOUT:   %BitAndAssignWith.type.bff: type = facet_type <@BitAndAssignWith, @BitAndAssignWith(%i32)> [concrete]
// CHECK:STDOUT:   %BitAndAssignWith.impl_witness.852: <witness> = impl_witness imports.%BitAndAssignWith.impl_witness_table, @Int.as.BitAndAssignWith.impl(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %BitAndAssign.facet.106: %BitAndAssign.type = facet_value %i32, (%BitAndAssignWith.impl_witness.852) [concrete]
// CHECK:STDOUT:   %a.param_patt.977: %pattern_type.7dc = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.b70: %pattern_type.7dc = wrapper_binding_pattern a, %a.param_patt.977 [concrete]
// CHECK:STDOUT:   %complete_type.cda: <witness> = complete_type_witness %BitAndWith.type.d29 [concrete]
// CHECK:STDOUT:   %complete_type.a56: <witness> = complete_type_witness %ptr.00e [concrete]
// CHECK:STDOUT:   %complete_type.397b: <witness> = complete_type_witness %BitAndAssignWith.type.5ad [concrete]
// CHECK:STDOUT:   %complete_type.92d: <witness> = complete_type_witness %BitAndWith.type.335 [concrete]
// CHECK:STDOUT:   %complete_type.320: <witness> = complete_type_witness %ptr.4a5 [concrete]
// CHECK:STDOUT:   %complete_type.e61: <witness> = complete_type_witness %BitAndAssignWith.type.f36 [concrete]
// CHECK:STDOUT:   %BitAndWith.facet.329: %BitAndWith.type.f60 = facet_value %i32, (%BitAndWith.impl_witness.593) [concrete]
// CHECK:STDOUT:   %BitAndWith.WithSelf.Op.type.8bf: type = fn_type @BitAndWith.WithSelf.Op, @BitAndWith.WithSelf(%i32, %BitAndWith.facet.329) [concrete]
// CHECK:STDOUT:   %.dd7: type = fn_type_with_self_type %BitAndWith.WithSelf.Op.type.8bf, %BitAndWith.facet.329 [concrete]
// CHECK:STDOUT:   %Int.as.BitAndWith.impl.Op.specific_fn.ba5: <specific function> = specific_function %Int.as.BitAndWith.impl.Op.8fd, @Int.as.BitAndWith.impl.Op.1(%int_32) [concrete]
// CHECK:STDOUT:   %complete_type.1b1: <witness> = complete_type_witness %ptr.a17 [concrete]
// CHECK:STDOUT:   %BitAndAssignWith.assoc_type.875: type = assoc_entity_type @BitAndAssignWith, @BitAndAssignWith(%i32) [concrete]
// CHECK:STDOUT:   %assoc0.9fc: %BitAndAssignWith.assoc_type.875 = assoc_entity element0, imports.%Core.import_ref.429 [concrete]
// CHECK:STDOUT:   %complete_type.5f2: <witness> = complete_type_witness %BitAndAssignWith.type.bff [concrete]
// CHECK:STDOUT:   %BitAndAssignWith.facet.265: %BitAndAssignWith.type.bff = facet_value %i32, (%BitAndAssignWith.impl_witness.852) [concrete]
// CHECK:STDOUT:   %BitAndAssignWith.WithSelf.Op.type.a37: type = fn_type @BitAndAssignWith.WithSelf.Op, @BitAndAssignWith.WithSelf(%i32, %BitAndAssignWith.facet.265) [concrete]
// CHECK:STDOUT:   %.118: type = fn_type_with_self_type %BitAndAssignWith.WithSelf.Op.type.a37, %BitAndAssignWith.facet.265 [concrete]
// CHECK:STDOUT:   %Int.as.BitAndAssignWith.impl.Op.type.a01db1.2: type = fn_type @Int.as.BitAndAssignWith.impl.Op.1, @Int.as.BitAndAssignWith.impl(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %Int.as.BitAndAssignWith.impl.Op.f6b621.2: %Int.as.BitAndAssignWith.impl.Op.type.a01db1.2 = struct_value () [concrete]
// CHECK:STDOUT:   %Int.as.BitAndAssignWith.impl.Op.specific_fn.5f674c.1: <specific function> = specific_function %Int.as.BitAndAssignWith.impl.Op.f6b621.2, @Int.as.BitAndAssignWith.impl.Op.1(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core.import_ref.7c5: @BitAndWith.WithSelf.%BitAndWith.assoc_type (%BitAndWith.assoc_type.657) = import_ref Core//prelude/operators/bitwise, loc{{\d+_\d+}}, loaded [symbolic = @BitAndWith.WithSelf.%assoc1 (constants.%assoc1.9ae)]
// CHECK:STDOUT:   %Core.import_ref.f96: @BitAndWith.WithSelf.%BitAndWith.WithSelf.Op.type (%BitAndWith.WithSelf.Op.type.e84) = import_ref Core//prelude/operators/bitwise, loc{{\d+_\d+}}, loaded [symbolic = @BitAndWith.WithSelf.%BitAndWith.WithSelf.Op (constants.%BitAndWith.WithSelf.Op.fc5)]
// CHECK:STDOUT:   %Core.import_ref.abf: @BitAndAssignWith.WithSelf.%BitAndAssignWith.assoc_type (%BitAndAssignWith.assoc_type.867) = import_ref Core//prelude/operators/bitwise, loc{{\d+_\d+}}, loaded [symbolic = @BitAndAssignWith.WithSelf.%assoc0 (constants.%assoc0.7f7)]
// CHECK:STDOUT:   %Core.import_ref.429: @BitAndAssignWith.WithSelf.%BitAndAssignWith.WithSelf.Op.type (%BitAndAssignWith.WithSelf.Op.type.90a) = import_ref Core//prelude/operators/bitwise, loc{{\d+_\d+}}, loaded [symbolic = @BitAndAssignWith.WithSelf.%BitAndAssignWith.WithSelf.Op (constants.%BitAndAssignWith.WithSelf.Op.3e3)]
// CHECK:STDOUT:   %Core.import_ref.f93 = import_ref Core//prelude/operators/bitwise, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %Core.import_ref.0d6 = import_ref Core//prelude/operators/bitwise, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %Core.import_ref.ebd: type = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.BitAndWith.impl.c44.%Int (constants.%Int.d4bbe0.1)]
// CHECK:STDOUT:   %Core.import_ref.8c2: @Int.as.BitAndWith.impl.c44.%Int.as.BitAndWith.impl.Op.type (%Int.as.BitAndWith.impl.Op.type.dd1) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.BitAndWith.impl.c44.%Int.as.BitAndWith.impl.Op (constants.%Int.as.BitAndWith.impl.Op.971)]
// CHECK:STDOUT:   %BitAndWith.impl_witness_table.91b = impl_witness_table (%Core.import_ref.ebd, %Core.import_ref.8c2), @Int.as.BitAndWith.impl.c44 [concrete]
// CHECK:STDOUT:   %Core.import_ref.411: @Int.as.BitAndAssignWith.impl.%Int.as.BitAndAssignWith.impl.Op.type.2 (%Int.as.BitAndAssignWith.impl.Op.type.5dc255.1) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.BitAndAssignWith.impl.%Int.as.BitAndAssignWith.impl.Op.2 (constants.%Int.as.BitAndAssignWith.impl.Op.0eadce.1)]
// CHECK:STDOUT:   %BitAndAssignWith.impl_witness_table = impl_witness_table (%Core.import_ref.411), @Int.as.BitAndAssignWith.impl [concrete]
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
// CHECK:STDOUT:   %impl.elem1: %.354 = impl_witness_access constants.%BitAndWith.impl_witness.17b, element1 [concrete = constants.%C.as.BitAndWith.impl.Op]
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
// CHECK:STDOUT:   %impl.elem0: %.8d1 = impl_witness_access constants.%BitAndAssignWith.impl_witness.0e7, element0 [concrete = constants.%C.as.BitAndAssignWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %.loc36, %impl.elem0
// CHECK:STDOUT:   %C.as.BitAndAssignWith.impl.Op.call: init %empty_tuple.type = call %bound_method(%.loc36, %b.ref)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestNamedConstraintOp(%a.param: %D, %b.param: %D) -> out %return.param: %D {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.ref: %D = name_ref a, %a
// CHECK:STDOUT:   %b.ref: %D = name_ref b, %b
// CHECK:STDOUT:   %impl.elem1: %.b31 = impl_witness_access constants.%BitAndWith.impl_witness.2f2, element1 [concrete = constants.%D.as.BitAndWith.impl.Op]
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
// CHECK:STDOUT:   %impl.elem0: %.de9 = impl_witness_access constants.%BitAndAssignWith.impl_witness.224, element0 [concrete = constants.%D.as.BitAndAssignWith.impl.Op]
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
// CHECK:STDOUT:   %BitAndWith.type.loc65_12.2: type = facet_type <@BitAndWith, @BitAndWith(%T.as_type.loc63_37.1)> [symbolic = %BitAndWith.type.loc65_12.2 (constants.%BitAndWith.type.b05c4f.2)]
// CHECK:STDOUT:   %require_complete.loc65: <witness> = require_complete_type %BitAndWith.type.loc65_12.2 [symbolic = %require_complete.loc65 (constants.%require_complete.618)]
// CHECK:STDOUT:   %BitAndWith.assoc_type: type = assoc_entity_type @BitAndWith, @BitAndWith(%T.as_type.loc63_37.1) [symbolic = %BitAndWith.assoc_type (constants.%BitAndWith.assoc_type.b4cacf.2)]
// CHECK:STDOUT:   %assoc1: @TestGenericOp.%BitAndWith.assoc_type (%BitAndWith.assoc_type.b4cacf.2) = assoc_entity element1, imports.%Core.import_ref.f96 [symbolic = %assoc1 (constants.%assoc1.e6ae5d.2)]
// CHECK:STDOUT:   %BitAndWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc63_19.1, @BitAndWith, @BitAndWith(%T.as_type.loc63_37.1) [symbolic = %BitAndWith.lookup_impl_witness (constants.%BitAndWith.lookup_impl_witness.9acee9.2)]
// CHECK:STDOUT:   %BitAndWith.facet: @TestGenericOp.%BitAndWith.type.loc65_12.2 (%BitAndWith.type.b05c4f.2) = facet_value %T.as_type.loc63_37.1, (%BitAndWith.lookup_impl_witness) [symbolic = %BitAndWith.facet (constants.%BitAndWith.facet.442)]
// CHECK:STDOUT:   %BitAndWith.WithSelf.Op.type: type = fn_type @BitAndWith.WithSelf.Op, @BitAndWith.WithSelf(%T.as_type.loc63_37.1, %BitAndWith.facet) [symbolic = %BitAndWith.WithSelf.Op.type (constants.%BitAndWith.WithSelf.Op.type.e2e)]
// CHECK:STDOUT:   %.loc65_12.2: type = fn_type_with_self_type %BitAndWith.WithSelf.Op.type, %BitAndWith.facet [symbolic = %.loc65_12.2 (constants.%.ca3)]
// CHECK:STDOUT:   %impl.elem1.loc65_12.2: @TestGenericOp.%.loc65_12.2 (%.ca3) = impl_witness_access %BitAndWith.lookup_impl_witness, element1 [symbolic = %impl.elem1.loc65_12.2 (constants.%impl.elem1.a40)]
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2: <specific function> = specific_impl_function %impl.elem1.loc65_12.2, @BitAndWith.WithSelf.Op(%T.as_type.loc63_37.1, %BitAndWith.facet) [symbolic = %specific_impl_fn.loc65_12.2 (constants.%specific_impl_fn.8a1)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%a.param: @TestGenericOp.%T.as_type.loc63_37.1 (%T.as_type.dda), %b.param: @TestGenericOp.%T.as_type.loc63_37.1 (%T.as_type.dda)) -> out %return.param: @TestGenericOp.%T.as_type.loc63_37.1 (%T.as_type.dda) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %a.ref: @TestGenericOp.%T.as_type.loc63_37.1 (%T.as_type.dda) = name_ref a, %a
// CHECK:STDOUT:     %b.ref: @TestGenericOp.%T.as_type.loc63_37.1 (%T.as_type.dda) = name_ref b, %b
// CHECK:STDOUT:     %BitAndWith.type.loc65_12.1: type = facet_type <@BitAndWith, @BitAndWith(constants.%T.as_type.dda)> [symbolic = %BitAndWith.type.loc65_12.2 (constants.%BitAndWith.type.b05c4f.2)]
// CHECK:STDOUT:     %.loc65_12.1: @TestGenericOp.%BitAndWith.assoc_type (%BitAndWith.assoc_type.b4cacf.2) = specific_constant imports.%Core.import_ref.7c5, @BitAndWith.WithSelf(constants.%T.as_type.dda, constants.%Self.cf1) [symbolic = %assoc1 (constants.%assoc1.e6ae5d.2)]
// CHECK:STDOUT:     %Op.ref: @TestGenericOp.%BitAndWith.assoc_type (%BitAndWith.assoc_type.b4cacf.2) = name_ref Op, %.loc65_12.1 [symbolic = %assoc1 (constants.%assoc1.e6ae5d.2)]
// CHECK:STDOUT:     %impl.elem1.loc65_12.1: @TestGenericOp.%.loc65_12.2 (%.ca3) = impl_witness_access constants.%BitAndWith.lookup_impl_witness.9acee9.2, element1 [symbolic = %impl.elem1.loc65_12.2 (constants.%impl.elem1.a40)]
// CHECK:STDOUT:     %bound_method.loc65_12.1: <bound method> = bound_method %a.ref, %impl.elem1.loc65_12.1
// CHECK:STDOUT:     %specific_impl_fn.loc65_12.1: <specific function> = specific_impl_function %impl.elem1.loc65_12.1, @BitAndWith.WithSelf.Op(constants.%T.as_type.dda, constants.%BitAndWith.facet.442) [symbolic = %specific_impl_fn.loc65_12.2 (constants.%specific_impl_fn.8a1)]
// CHECK:STDOUT:     %bound_method.loc65_12.2: <bound method> = bound_method %a.ref, %specific_impl_fn.loc65_12.1
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %BitAndWith.WithSelf.Op.call: init @TestGenericOp.%T.as_type.loc63_37.1 (%T.as_type.dda) to %.loc63_49.1 = call %bound_method.loc65_12.2(%a.ref, %b.ref)
// CHECK:STDOUT:     return %BitAndWith.WithSelf.Op.call to %return.param
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestGenericAssign(%T.loc69_23.2: %BitAndAssign.type) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %BitAndAssignWith.type.loc71_6.2: type = facet_type <@BitAndAssignWith, @BitAndAssignWith(%T.as_type.loc69_48.1)> [symbolic = %BitAndAssignWith.type.loc71_6.2 (constants.%BitAndAssignWith.type.5dfe66.2)]
// CHECK:STDOUT:   %require_complete.loc71: <witness> = require_complete_type %BitAndAssignWith.type.loc71_6.2 [symbolic = %require_complete.loc71 (constants.%require_complete.ef0426.2)]
// CHECK:STDOUT:   %BitAndAssignWith.assoc_type: type = assoc_entity_type @BitAndAssignWith, @BitAndAssignWith(%T.as_type.loc69_48.1) [symbolic = %BitAndAssignWith.assoc_type (constants.%BitAndAssignWith.assoc_type.0d809f.2)]
// CHECK:STDOUT:   %assoc0: @TestGenericAssign.%BitAndAssignWith.assoc_type (%BitAndAssignWith.assoc_type.0d809f.2) = assoc_entity element0, imports.%Core.import_ref.429 [symbolic = %assoc0 (constants.%assoc0.c3e2d4.2)]
// CHECK:STDOUT:   %BitAndAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc69_23.1, @BitAndAssignWith, @BitAndAssignWith(%T.as_type.loc69_48.1) [symbolic = %BitAndAssignWith.lookup_impl_witness (constants.%BitAndAssignWith.lookup_impl_witness)]
// CHECK:STDOUT:   %BitAndAssignWith.facet: @TestGenericAssign.%BitAndAssignWith.type.loc71_6.2 (%BitAndAssignWith.type.5dfe66.2) = facet_value %T.as_type.loc69_48.1, (%BitAndAssignWith.lookup_impl_witness) [symbolic = %BitAndAssignWith.facet (constants.%BitAndAssignWith.facet.4d8)]
// CHECK:STDOUT:   %BitAndAssignWith.WithSelf.Op.type: type = fn_type @BitAndAssignWith.WithSelf.Op, @BitAndAssignWith.WithSelf(%T.as_type.loc69_48.1, %BitAndAssignWith.facet) [symbolic = %BitAndAssignWith.WithSelf.Op.type (constants.%BitAndAssignWith.WithSelf.Op.type.879)]
// CHECK:STDOUT:   %.loc71_6.2: type = fn_type_with_self_type %BitAndAssignWith.WithSelf.Op.type, %BitAndAssignWith.facet [symbolic = %.loc71_6.2 (constants.%.fa9)]
// CHECK:STDOUT:   %impl.elem0.loc71_6.2: @TestGenericAssign.%.loc71_6.2 (%.fa9) = impl_witness_access %BitAndAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc71_6.2 (constants.%impl.elem0.189)]
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2: <specific function> = specific_impl_function %impl.elem0.loc71_6.2, @BitAndAssignWith.WithSelf.Op(%T.as_type.loc69_48.1, %BitAndAssignWith.facet) [symbolic = %specific_impl_fn.loc71_6.2 (constants.%specific_impl_fn.a3a)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%a.param: @TestGenericAssign.%ptr.loc69_48.1 (%ptr.075), %b.param: @TestGenericAssign.%T.as_type.loc69_48.1 (%T.as_type.c81)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %a.ref: @TestGenericAssign.%ptr.loc69_48.1 (%ptr.075) = name_ref a, %a
// CHECK:STDOUT:     %.loc71_3: ref @TestGenericAssign.%T.as_type.loc69_48.1 (%T.as_type.c81) = deref %a.ref
// CHECK:STDOUT:     %b.ref: @TestGenericAssign.%T.as_type.loc69_48.1 (%T.as_type.c81) = name_ref b, %b
// CHECK:STDOUT:     %BitAndAssignWith.type.loc71_6.1: type = facet_type <@BitAndAssignWith, @BitAndAssignWith(constants.%T.as_type.c81)> [symbolic = %BitAndAssignWith.type.loc71_6.2 (constants.%BitAndAssignWith.type.5dfe66.2)]
// CHECK:STDOUT:     %.loc71_6.1: @TestGenericAssign.%BitAndAssignWith.assoc_type (%BitAndAssignWith.assoc_type.0d809f.2) = specific_constant imports.%Core.import_ref.abf, @BitAndAssignWith.WithSelf(constants.%T.as_type.c81, constants.%Self.579) [symbolic = %assoc0 (constants.%assoc0.c3e2d4.2)]
// CHECK:STDOUT:     %Op.ref: @TestGenericAssign.%BitAndAssignWith.assoc_type (%BitAndAssignWith.assoc_type.0d809f.2) = name_ref Op, %.loc71_6.1 [symbolic = %assoc0 (constants.%assoc0.c3e2d4.2)]
// CHECK:STDOUT:     %impl.elem0.loc71_6.1: @TestGenericAssign.%.loc71_6.2 (%.fa9) = impl_witness_access constants.%BitAndAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc71_6.2 (constants.%impl.elem0.189)]
// CHECK:STDOUT:     %bound_method.loc71_6.1: <bound method> = bound_method %.loc71_3, %impl.elem0.loc71_6.1
// CHECK:STDOUT:     %specific_impl_fn.loc71_6.1: <specific function> = specific_impl_function %impl.elem0.loc71_6.1, @BitAndAssignWith.WithSelf.Op(constants.%T.as_type.c81, constants.%BitAndAssignWith.facet.4d8) [symbolic = %specific_impl_fn.loc71_6.2 (constants.%specific_impl_fn.a3a)]
// CHECK:STDOUT:     %bound_method.loc71_6.2: <bound method> = bound_method %.loc71_3, %specific_impl_fn.loc71_6.1
// CHECK:STDOUT:     %BitAndAssignWith.WithSelf.Op.call: init %empty_tuple.type = call %bound_method.loc71_6.2(%.loc71_3, %b.ref)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%T.f09) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.8e1
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%T.f09
// CHECK:STDOUT:   %T.as_type.loc63_37.1 => constants.%T.as_type.dda
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.d0b
// CHECK:STDOUT:   %a.param_patt.loc63_35.2 => constants.%a.param_patt.44d
// CHECK:STDOUT:   %a.patt.loc63_35.2 => constants.%a.patt.a9c
// CHECK:STDOUT:   %b.param_patt.loc63_41.2 => constants.%b.param_patt.dd7
// CHECK:STDOUT:   %b.patt.loc63_41.2 => constants.%b.patt.1c2
// CHECK:STDOUT:   %.loc63_49.2 => constants.%.88b
// CHECK:STDOUT:   %return.param_patt.loc63_49.2 => constants.%return.param_patt.7e7
// CHECK:STDOUT:   %return.patt.loc63_46.2 => constants.%return.patt.dbf
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%T.ed6) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.dfe
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%T.ed6
// CHECK:STDOUT:   %T.as_type.loc69_48.1 => constants.%T.as_type.c81
// CHECK:STDOUT:   %ptr.loc69_48.1 => constants.%ptr.075
// CHECK:STDOUT:   %pattern_type.loc69_45 => constants.%pattern_type.7cd
// CHECK:STDOUT:   %a.param_patt.loc69_45.2 => constants.%a.param_patt.213
// CHECK:STDOUT:   %a.patt.loc69_45.2 => constants.%a.patt.88b
// CHECK:STDOUT:   %pattern_type.loc69_52 => constants.%pattern_type.e34
// CHECK:STDOUT:   %b.param_patt.loc69_52.2 => constants.%b.param_patt.9a6
// CHECK:STDOUT:   %b.patt.loc69_52.2 => constants.%b.patt.4b1
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%BitAnd.facet.edf) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.8e1
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%BitAnd.facet.edf
// CHECK:STDOUT:   %T.as_type.loc63_37.1 => constants.%C
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.4a7
// CHECK:STDOUT:   %a.param_patt.loc63_35.2 => constants.%a.param_patt.2a5
// CHECK:STDOUT:   %a.patt.loc63_35.2 => constants.%a.patt.a30
// CHECK:STDOUT:   %b.param_patt.loc63_41.2 => constants.%b.param_patt.45f
// CHECK:STDOUT:   %b.patt.loc63_41.2 => constants.%b.patt.562
// CHECK:STDOUT:   %.loc63_49.2 => constants.%.79c
// CHECK:STDOUT:   %return.param_patt.loc63_49.2 => constants.%return.param_patt.415
// CHECK:STDOUT:   %return.patt.loc63_46.2 => constants.%return.patt.340
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc63 => constants.%complete_type.357
// CHECK:STDOUT:   %BitAndWith.type.loc65_12.2 => constants.%BitAndWith.type.d29
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.cda
// CHECK:STDOUT:   %BitAndWith.assoc_type => constants.%BitAndWith.assoc_type.409
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.7b8
// CHECK:STDOUT:   %BitAndWith.lookup_impl_witness => constants.%BitAndWith.impl_witness.17b
// CHECK:STDOUT:   %BitAndWith.facet => constants.%BitAndWith.facet.921
// CHECK:STDOUT:   %BitAndWith.WithSelf.Op.type => constants.%BitAndWith.WithSelf.Op.type.e83
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.354
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%C.as.BitAndWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%C.as.BitAndWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%BitAndAssign.facet.8bd) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.dfe
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%BitAndAssign.facet.8bd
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
// CHECK:STDOUT:   %BitAndAssignWith.type.loc71_6.2 => constants.%BitAndAssignWith.type.5ad
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.397b
// CHECK:STDOUT:   %BitAndAssignWith.assoc_type => constants.%BitAndAssignWith.assoc_type.c8f
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.b95
// CHECK:STDOUT:   %BitAndAssignWith.lookup_impl_witness => constants.%BitAndAssignWith.impl_witness.0e7
// CHECK:STDOUT:   %BitAndAssignWith.facet => constants.%BitAndAssignWith.facet.289
// CHECK:STDOUT:   %BitAndAssignWith.WithSelf.Op.type => constants.%BitAndAssignWith.WithSelf.Op.type.fbf
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.8d1
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%C.as.BitAndAssignWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%C.as.BitAndAssignWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%BitAnd.facet.479) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.8e1
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%BitAnd.facet.479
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
// CHECK:STDOUT:   %BitAndWith.type.loc65_12.2 => constants.%BitAndWith.type.335
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.92d
// CHECK:STDOUT:   %BitAndWith.assoc_type => constants.%BitAndWith.assoc_type.aa1
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.9c3
// CHECK:STDOUT:   %BitAndWith.lookup_impl_witness => constants.%BitAndWith.impl_witness.2f2
// CHECK:STDOUT:   %BitAndWith.facet => constants.%BitAndWith.facet.cef
// CHECK:STDOUT:   %BitAndWith.WithSelf.Op.type => constants.%BitAndWith.WithSelf.Op.type.801
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.b31
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%D.as.BitAndWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%D.as.BitAndWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%BitAndAssign.facet.de6) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.dfe
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%BitAndAssign.facet.de6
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
// CHECK:STDOUT:   %BitAndAssignWith.type.loc71_6.2 => constants.%BitAndAssignWith.type.f36
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.e61
// CHECK:STDOUT:   %BitAndAssignWith.assoc_type => constants.%BitAndAssignWith.assoc_type.dd9
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.05c
// CHECK:STDOUT:   %BitAndAssignWith.lookup_impl_witness => constants.%BitAndAssignWith.impl_witness.224
// CHECK:STDOUT:   %BitAndAssignWith.facet => constants.%BitAndAssignWith.facet.695
// CHECK:STDOUT:   %BitAndAssignWith.WithSelf.Op.type => constants.%BitAndAssignWith.WithSelf.Op.type.e86
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.de9
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%D.as.BitAndAssignWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%D.as.BitAndAssignWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%BitAnd.facet.35b) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.8e1
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%BitAnd.facet.35b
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
// CHECK:STDOUT:   %BitAndWith.type.loc65_12.2 => constants.%BitAndWith.type.f60
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.45e
// CHECK:STDOUT:   %BitAndWith.assoc_type => constants.%BitAndWith.assoc_type.4cc
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.857
// CHECK:STDOUT:   %BitAndWith.lookup_impl_witness => constants.%BitAndWith.impl_witness.593
// CHECK:STDOUT:   %BitAndWith.facet => constants.%BitAndWith.facet.329
// CHECK:STDOUT:   %BitAndWith.WithSelf.Op.type => constants.%BitAndWith.WithSelf.Op.type.8bf
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.dd7
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%Int.as.BitAndWith.impl.Op.8fd
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%Int.as.BitAndWith.impl.Op.specific_fn.ba5
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%BitAndAssign.facet.106) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.dfe
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%BitAndAssign.facet.106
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
// CHECK:STDOUT:   %BitAndAssignWith.type.loc71_6.2 => constants.%BitAndAssignWith.type.bff
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.5f2
// CHECK:STDOUT:   %BitAndAssignWith.assoc_type => constants.%BitAndAssignWith.assoc_type.875
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.9fc
// CHECK:STDOUT:   %BitAndAssignWith.lookup_impl_witness => constants.%BitAndAssignWith.impl_witness.852
// CHECK:STDOUT:   %BitAndAssignWith.facet => constants.%BitAndAssignWith.facet.265
// CHECK:STDOUT:   %BitAndAssignWith.WithSelf.Op.type => constants.%BitAndAssignWith.WithSelf.Op.type.a37
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.118
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%Int.as.BitAndAssignWith.impl.Op.f6b621.2
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%Int.as.BitAndAssignWith.impl.Op.specific_fn.5f674c.1
// CHECK:STDOUT: }
// CHECK:STDOUT:
