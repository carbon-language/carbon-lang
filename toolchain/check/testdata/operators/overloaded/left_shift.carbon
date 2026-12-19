// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/full.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/operators/overloaded/left_shift.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/operators/overloaded/left_shift.carbon

// This file was generated from binary_op.carbon.tmpl. Run make_tests.sh to regenerate.

package User;

class C {};

impl C as Core.LeftShiftWith(C) where .Result = C {
  fn Op(unused self: C, unused other: C) -> C {
    return {};
  }
}
impl C as Core.LeftShiftAssignWith(C) {
  fn Op(unused ref self: C, unused other: C) {}
}

fn TestOp(a: C, b: C) -> C {
  //@dump-sem-ir-begin
  return a << b;
  //@dump-sem-ir-end
}

fn TestAssign(a: C*, b: C) {
  //@dump-sem-ir-begin
  *a <<= b;
  //@dump-sem-ir-end
}

class D {};

impl D as Core.LeftShift {
  fn Op(unused self: D, unused other: D) -> D {
    return {};
  }
}
impl D as Core.LeftShiftAssign {
  fn Op(unused ref self: D, unused other: D) {}
}

fn TestNamedConstraintOp(a: D, b: D) -> D {
  //@dump-sem-ir-begin
  return a << b;
  //@dump-sem-ir-end
}

fn TestNamedConstraintAssign(a: D*, b: D) {
  //@dump-sem-ir-begin
  *a <<= b;
  //@dump-sem-ir-end
}

fn TestGenericOp[T: Core.LeftShift](a: T, b: T) -> T {
  //@dump-sem-ir-begin
  return a << b;
  //@dump-sem-ir-end
}

fn TestGenericAssign[T: Core.LeftShiftAssign](a: T*, b: T) {
  //@dump-sem-ir-begin
  *a <<= b;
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

// CHECK:STDOUT: --- left_shift.carbon = $left_shift
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %C: type = class_type @C [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %complete_type.357: <witness> = complete_type_witness %empty_struct_type [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %Other: type = symbolic_binding Other, 0 [symbolic]
// CHECK:STDOUT:   %LeftShiftWith.type.92a: type = facet_type <@LeftShiftWith, @LeftShiftWith(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.d79: %LeftShiftWith.type.92a = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %LeftShiftWith.assoc_type.1c1: type = assoc_entity_type @LeftShiftWith, @LeftShiftWith(%Other) [symbolic]
// CHECK:STDOUT:   %assoc1.525: %LeftShiftWith.assoc_type.1c1 = assoc_entity element1, imports.%Core.Op.b3a [symbolic]
// CHECK:STDOUT:   %LeftShiftWith.WithSelf.Op.type.48d: type = fn_type @LeftShiftWith.WithSelf.Op, @LeftShiftWith.WithSelf(%Other, %Self.d79) [symbolic]
// CHECK:STDOUT:   %LeftShiftWith.WithSelf.Op.a1c: %LeftShiftWith.WithSelf.Op.type.48d = struct_value () [symbolic]
// CHECK:STDOUT:   %LeftShiftWith.type.ee4: type = facet_type <@LeftShiftWith, @LeftShiftWith(%C)> [concrete]
// CHECK:STDOUT:   %LeftShiftWith.assoc_type.deb: type = assoc_entity_type @LeftShiftWith, @LeftShiftWith(%C) [concrete]
// CHECK:STDOUT:   %assoc1.10c: %LeftShiftWith.assoc_type.deb = assoc_entity element1, imports.%Core.Op.b3a [concrete]
// CHECK:STDOUT:   %LeftShiftWith.impl_witness.2cb: <witness> = impl_witness @C.as.LeftShiftWith.impl.%LeftShiftWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %pattern_type.4a7: type = pattern_type %C [concrete]
// CHECK:STDOUT:   %.79c3: Core.Form = init_form %C [concrete]
// CHECK:STDOUT:   %return.param_patt.415: %pattern_type.4a7 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.340: %pattern_type.4a7 = return_slot_pattern %return.param_patt.415, %C [concrete]
// CHECK:STDOUT:   %C.as.LeftShiftWith.impl.Op.type: type = fn_type @C.as.LeftShiftWith.impl.Op [concrete]
// CHECK:STDOUT:   %C.as.LeftShiftWith.impl.Op: %C.as.LeftShiftWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %LeftShiftWith.facet.889: %LeftShiftWith.type.ee4 = facet_value %C, (%LeftShiftWith.impl_witness.2cb) [concrete]
// CHECK:STDOUT:   %LeftShiftWith.WithSelf.Op.type.df5: type = fn_type @LeftShiftWith.WithSelf.Op, @LeftShiftWith.WithSelf(%C, %LeftShiftWith.facet.889) [concrete]
// CHECK:STDOUT:   %LeftShiftAssignWith.type.a01: type = facet_type <@LeftShiftAssignWith, @LeftShiftAssignWith(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.8cf: %LeftShiftAssignWith.type.a01 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %LeftShiftAssignWith.assoc_type.dd3: type = assoc_entity_type @LeftShiftAssignWith, @LeftShiftAssignWith(%Other) [symbolic]
// CHECK:STDOUT:   %assoc0.213: %LeftShiftAssignWith.assoc_type.dd3 = assoc_entity element0, imports.%Core.Op.f43 [symbolic]
// CHECK:STDOUT:   %LeftShiftAssignWith.WithSelf.Op.type.559: type = fn_type @LeftShiftAssignWith.WithSelf.Op, @LeftShiftAssignWith.WithSelf(%Other, %Self.8cf) [symbolic]
// CHECK:STDOUT:   %LeftShiftAssignWith.WithSelf.Op.73c: %LeftShiftAssignWith.WithSelf.Op.type.559 = struct_value () [symbolic]
// CHECK:STDOUT:   %LeftShiftAssignWith.type.dd2: type = facet_type <@LeftShiftAssignWith, @LeftShiftAssignWith(%C)> [concrete]
// CHECK:STDOUT:   %LeftShiftAssignWith.impl_witness.074: <witness> = impl_witness @C.as.LeftShiftAssignWith.impl.%LeftShiftAssignWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %LeftShiftAssignWith.assoc_type.5fb: type = assoc_entity_type @LeftShiftAssignWith, @LeftShiftAssignWith(%C) [concrete]
// CHECK:STDOUT:   %assoc0.fe40: %LeftShiftAssignWith.assoc_type.5fb = assoc_entity element0, imports.%Core.Op.f43 [concrete]
// CHECK:STDOUT:   %C.as.LeftShiftAssignWith.impl.Op.type: type = fn_type @C.as.LeftShiftAssignWith.impl.Op [concrete]
// CHECK:STDOUT:   %C.as.LeftShiftAssignWith.impl.Op: %C.as.LeftShiftAssignWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %LeftShiftAssignWith.facet.147: %LeftShiftAssignWith.type.dd2 = facet_value %C, (%LeftShiftAssignWith.impl_witness.074) [concrete]
// CHECK:STDOUT:   %LeftShiftAssignWith.WithSelf.Op.type.4ab: type = fn_type @LeftShiftAssignWith.WithSelf.Op, @LeftShiftAssignWith.WithSelf(%C, %LeftShiftAssignWith.facet.147) [concrete]
// CHECK:STDOUT:   %a.param_patt.2a5: %pattern_type.4a7 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.a30: %pattern_type.4a7 = wrapper_binding_pattern a, %a.param_patt.2a5 [concrete]
// CHECK:STDOUT:   %b.param_patt.45f: %pattern_type.4a7 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.562: %pattern_type.4a7 = wrapper_binding_pattern b, %b.param_patt.45f [concrete]
// CHECK:STDOUT:   %.c1f: type = fn_type_with_self_type %LeftShiftWith.WithSelf.Op.type.df5, %LeftShiftWith.facet.889 [concrete]
// CHECK:STDOUT:   %ptr.00e: type = ptr_type %C [concrete]
// CHECK:STDOUT:   %pattern_type.842: type = pattern_type %ptr.00e [concrete]
// CHECK:STDOUT:   %a.param_patt.4fa: %pattern_type.842 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.eba: %pattern_type.842 = wrapper_binding_pattern a, %a.param_patt.4fa [concrete]
// CHECK:STDOUT:   %.9d6: type = fn_type_with_self_type %LeftShiftAssignWith.WithSelf.Op.type.4ab, %LeftShiftAssignWith.facet.147 [concrete]
// CHECK:STDOUT:   %D: type = class_type @D [concrete]
// CHECK:STDOUT:   %LeftShift.type: type = facet_type <@LeftShift> [concrete]
// CHECK:STDOUT:   %LeftShiftWith.impl_witness.2f3: <witness> = impl_witness @D.as.LeftShiftWith.impl.%LeftShiftWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %pattern_type.331: type = pattern_type %D [concrete]
// CHECK:STDOUT:   %.84d: Core.Form = init_form %D [concrete]
// CHECK:STDOUT:   %return.param_patt.835: %pattern_type.331 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.5ef: %pattern_type.331 = return_slot_pattern %return.param_patt.835, %D [concrete]
// CHECK:STDOUT:   %D.as.LeftShiftWith.impl.Op.type: type = fn_type @D.as.LeftShiftWith.impl.Op [concrete]
// CHECK:STDOUT:   %D.as.LeftShiftWith.impl.Op: %D.as.LeftShiftWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %LeftShiftWith.type.759: type = facet_type <@LeftShiftWith, @LeftShiftWith(%D)> [concrete]
// CHECK:STDOUT:   %LeftShiftWith.facet.0cd: %LeftShiftWith.type.759 = facet_value %D, (%LeftShiftWith.impl_witness.2f3) [concrete]
// CHECK:STDOUT:   %LeftShiftWith.assoc_type.c17: type = assoc_entity_type @LeftShiftWith, @LeftShiftWith(%D) [concrete]
// CHECK:STDOUT:   %LeftShiftWith.WithSelf.Op.type.458: type = fn_type @LeftShiftWith.WithSelf.Op, @LeftShiftWith.WithSelf(%D, %LeftShiftWith.facet.0cd) [concrete]
// CHECK:STDOUT:   %assoc1.4d9: %LeftShiftWith.assoc_type.c17 = assoc_entity element1, imports.%Core.Op.b3a [concrete]
// CHECK:STDOUT:   %LeftShiftAssign.type: type = facet_type <@LeftShiftAssign> [concrete]
// CHECK:STDOUT:   %LeftShiftAssignWith.impl_witness.4fb: <witness> = impl_witness @D.as.LeftShiftAssignWith.impl.%LeftShiftAssignWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %D.as.LeftShiftAssignWith.impl.Op.type: type = fn_type @D.as.LeftShiftAssignWith.impl.Op [concrete]
// CHECK:STDOUT:   %D.as.LeftShiftAssignWith.impl.Op: %D.as.LeftShiftAssignWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %LeftShiftAssignWith.type.71f: type = facet_type <@LeftShiftAssignWith, @LeftShiftAssignWith(%D)> [concrete]
// CHECK:STDOUT:   %LeftShiftAssignWith.facet.8d1: %LeftShiftAssignWith.type.71f = facet_value %D, (%LeftShiftAssignWith.impl_witness.4fb) [concrete]
// CHECK:STDOUT:   %LeftShiftAssignWith.WithSelf.Op.type.ae1: type = fn_type @LeftShiftAssignWith.WithSelf.Op, @LeftShiftAssignWith.WithSelf(%D, %LeftShiftAssignWith.facet.8d1) [concrete]
// CHECK:STDOUT:   %LeftShiftAssignWith.assoc_type.2fa: type = assoc_entity_type @LeftShiftAssignWith, @LeftShiftAssignWith(%D) [concrete]
// CHECK:STDOUT:   %assoc0.a03: %LeftShiftAssignWith.assoc_type.2fa = assoc_entity element0, imports.%Core.Op.f43 [concrete]
// CHECK:STDOUT:   %a.param_patt.d0e: %pattern_type.331 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.ec5: %pattern_type.331 = wrapper_binding_pattern a, %a.param_patt.d0e [concrete]
// CHECK:STDOUT:   %b.param_patt.110: %pattern_type.331 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.14c: %pattern_type.331 = wrapper_binding_pattern b, %b.param_patt.110 [concrete]
// CHECK:STDOUT:   %.df50: type = fn_type_with_self_type %LeftShiftWith.WithSelf.Op.type.458, %LeftShiftWith.facet.0cd [concrete]
// CHECK:STDOUT:   %ptr.4a5: type = ptr_type %D [concrete]
// CHECK:STDOUT:   %pattern_type.ceb: type = pattern_type %ptr.4a5 [concrete]
// CHECK:STDOUT:   %a.param_patt.609: %pattern_type.ceb = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.fac: %pattern_type.ceb = wrapper_binding_pattern a, %a.param_patt.609 [concrete]
// CHECK:STDOUT:   %.07b: type = fn_type_with_self_type %LeftShiftAssignWith.WithSelf.Op.type.ae1, %LeftShiftAssignWith.facet.8d1 [concrete]
// CHECK:STDOUT:   %pattern_type.681: type = pattern_type %LeftShift.type [concrete]
// CHECK:STDOUT:   %T.patt.fd4: %pattern_type.681 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.8a0: %LeftShift.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.769: type = facet_access_type %T.8a0 [symbolic]
// CHECK:STDOUT:   %pattern_type.6ce: type = pattern_type %T.as_type.769 [symbolic]
// CHECK:STDOUT:   %a.param_patt.2ed: %pattern_type.6ce = value_param_pattern [symbolic]
// CHECK:STDOUT:   %a.patt.002: %pattern_type.6ce = wrapper_binding_pattern a, %a.param_patt.2ed [symbolic]
// CHECK:STDOUT:   %b.param_patt.3c9: %pattern_type.6ce = value_param_pattern [symbolic]
// CHECK:STDOUT:   %b.patt.54f: %pattern_type.6ce = wrapper_binding_pattern b, %b.param_patt.3c9 [symbolic]
// CHECK:STDOUT:   %.9ea: Core.Form = init_form %T.as_type.769 [symbolic]
// CHECK:STDOUT:   %return.param_patt.cd6: %pattern_type.6ce = out_param_pattern [symbolic]
// CHECK:STDOUT:   %return.patt.26d: %pattern_type.6ce = return_slot_pattern %return.param_patt.cd6, %T.as_type.769 [symbolic]
// CHECK:STDOUT:   %LeftShiftWith.type.5ad17a.2: type = facet_type <@LeftShiftWith, @LeftShiftWith(%T.as_type.769)> [symbolic]
// CHECK:STDOUT:   %LeftShiftWith.assoc_type.1ccb62.2: type = assoc_entity_type @LeftShiftWith, @LeftShiftWith(%T.as_type.769) [symbolic]
// CHECK:STDOUT:   %assoc1.4f4417.2: %LeftShiftWith.assoc_type.1ccb62.2 = assoc_entity element1, imports.%Core.Op.b3a [symbolic]
// CHECK:STDOUT:   %require_complete.bbf: <witness> = require_complete_type %LeftShiftWith.type.5ad17a.2 [symbolic]
// CHECK:STDOUT:   %LeftShiftWith.lookup_impl_witness.9b3: <witness> = lookup_impl_witness %T.8a0, @LeftShiftWith, @LeftShiftWith(%T.as_type.769) [symbolic]
// CHECK:STDOUT:   %LeftShiftWith.facet.94d: %LeftShiftWith.type.5ad17a.2 = facet_value %T.as_type.769, (%LeftShiftWith.lookup_impl_witness.9b3) [symbolic]
// CHECK:STDOUT:   %LeftShiftWith.WithSelf.Op.type.58e: type = fn_type @LeftShiftWith.WithSelf.Op, @LeftShiftWith.WithSelf(%T.as_type.769, %LeftShiftWith.facet.94d) [symbolic]
// CHECK:STDOUT:   %.594: type = fn_type_with_self_type %LeftShiftWith.WithSelf.Op.type.58e, %LeftShiftWith.facet.94d [symbolic]
// CHECK:STDOUT:   %impl.elem1.a15: %.594 = impl_witness_access %LeftShiftWith.lookup_impl_witness.9b3, element1 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.4c3: <specific function> = specific_impl_function %impl.elem1.a15, @LeftShiftWith.WithSelf.Op(%T.as_type.769, %LeftShiftWith.facet.94d) [symbolic]
// CHECK:STDOUT:   %pattern_type.a0b: type = pattern_type %LeftShiftAssign.type [concrete]
// CHECK:STDOUT:   %T.patt.4f3: %pattern_type.a0b = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.e8e: %LeftShiftAssign.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.23c: type = facet_access_type %T.e8e [symbolic]
// CHECK:STDOUT:   %ptr.31b: type = ptr_type %T.as_type.23c [symbolic]
// CHECK:STDOUT:   %pattern_type.e3a: type = pattern_type %ptr.31b [symbolic]
// CHECK:STDOUT:   %a.param_patt.2c0: %pattern_type.e3a = value_param_pattern [symbolic]
// CHECK:STDOUT:   %a.patt.3ea: %pattern_type.e3a = wrapper_binding_pattern a, %a.param_patt.2c0 [symbolic]
// CHECK:STDOUT:   %pattern_type.afb: type = pattern_type %T.as_type.23c [symbolic]
// CHECK:STDOUT:   %b.param_patt.e26: %pattern_type.afb = value_param_pattern [symbolic]
// CHECK:STDOUT:   %b.patt.3c5: %pattern_type.afb = wrapper_binding_pattern b, %b.param_patt.e26 [symbolic]
// CHECK:STDOUT:   %LeftShiftAssignWith.type.ac247d.2: type = facet_type <@LeftShiftAssignWith, @LeftShiftAssignWith(%T.as_type.23c)> [symbolic]
// CHECK:STDOUT:   %LeftShiftAssignWith.assoc_type.f7542c.2: type = assoc_entity_type @LeftShiftAssignWith, @LeftShiftAssignWith(%T.as_type.23c) [symbolic]
// CHECK:STDOUT:   %assoc0.fe46a2.2: %LeftShiftAssignWith.assoc_type.f7542c.2 = assoc_entity element0, imports.%Core.Op.f43 [symbolic]
// CHECK:STDOUT:   %require_complete.f4c968.2: <witness> = require_complete_type %LeftShiftAssignWith.type.ac247d.2 [symbolic]
// CHECK:STDOUT:   %LeftShiftAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.e8e, @LeftShiftAssignWith, @LeftShiftAssignWith(%T.as_type.23c) [symbolic]
// CHECK:STDOUT:   %LeftShiftAssignWith.facet.80c: %LeftShiftAssignWith.type.ac247d.2 = facet_value %T.as_type.23c, (%LeftShiftAssignWith.lookup_impl_witness) [symbolic]
// CHECK:STDOUT:   %LeftShiftAssignWith.WithSelf.Op.type.3ec: type = fn_type @LeftShiftAssignWith.WithSelf.Op, @LeftShiftAssignWith.WithSelf(%T.as_type.23c, %LeftShiftAssignWith.facet.80c) [symbolic]
// CHECK:STDOUT:   %.561: type = fn_type_with_self_type %LeftShiftAssignWith.WithSelf.Op.type.3ec, %LeftShiftAssignWith.facet.80c [symbolic]
// CHECK:STDOUT:   %impl.elem0.5c1: %.561 = impl_witness_access %LeftShiftAssignWith.lookup_impl_witness, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.6e4: <specific function> = specific_impl_function %impl.elem0.5c1, @LeftShiftAssignWith.WithSelf.Op(%T.as_type.23c, %LeftShiftAssignWith.facet.80c) [symbolic]
// CHECK:STDOUT:   %int_32: Core.IntLiteral = int_value 32 [concrete]
// CHECK:STDOUT:   %N: Core.IntLiteral = symbolic_binding N, 0 [symbolic]
// CHECK:STDOUT:   %Int.d4bbe0.1: type = class_type @Int, @Int(%N) [symbolic]
// CHECK:STDOUT:   %i32: type = class_type @Int, @Int(%int_32) [concrete]
// CHECK:STDOUT:   %pattern_type.d94: type = pattern_type %i32 [concrete]
// CHECK:STDOUT:   %ptr.a17: type = ptr_type %i32 [concrete]
// CHECK:STDOUT:   %pattern_type.7dc: type = pattern_type %ptr.a17 [concrete]
// CHECK:STDOUT:   %i32.builtin: type = int_type signed, %int_32 [concrete]
// CHECK:STDOUT:   %complete_type.f8a: <witness> = complete_type_witness %i32.builtin [concrete]
// CHECK:STDOUT:   %LeftShift.facet.7dd: %LeftShift.type = facet_value %C, (%LeftShiftWith.impl_witness.2cb) [concrete]
// CHECK:STDOUT:   %LeftShiftAssign.facet.0aa: %LeftShiftAssign.type = facet_value %C, (%LeftShiftAssignWith.impl_witness.074) [concrete]
// CHECK:STDOUT:   %LeftShift.facet.ef7: %LeftShift.type = facet_value %D, (%LeftShiftWith.impl_witness.2f3) [concrete]
// CHECK:STDOUT:   %LeftShiftAssign.facet.c9f: %LeftShiftAssign.type = facet_value %D, (%LeftShiftAssignWith.impl_witness.4fb) [concrete]
// CHECK:STDOUT:   %Int.as.LeftShiftWith.impl.Op.type.8d6: type = fn_type @Int.as.LeftShiftWith.impl.Op.1, @Int.as.LeftShiftWith.impl.f04(%N) [symbolic]
// CHECK:STDOUT:   %Int.as.LeftShiftWith.impl.Op.e29: %Int.as.LeftShiftWith.impl.Op.type.8d6 = struct_value () [symbolic]
// CHECK:STDOUT:   %ImplicitAs.type.588eac.1: type = facet_type <@ImplicitAs, @ImplicitAs(%Int.d4bbe0.1)> [symbolic]
// CHECK:STDOUT:   %U.198: %ImplicitAs.type.588eac.1 = symbolic_binding U, 1 [symbolic]
// CHECK:STDOUT:   %LeftShiftWith.type.2af: type = facet_type <@LeftShiftWith, @LeftShiftWith(%i32)> [concrete]
// CHECK:STDOUT:   %LeftShiftWith.impl_witness.b97: <witness> = impl_witness imports.%LeftShiftWith.impl_witness_table.a58, @Int.as.LeftShiftWith.impl.f04(%int_32) [concrete]
// CHECK:STDOUT:   %LeftShiftWith.assoc_type.3a2: type = assoc_entity_type @LeftShiftWith, @LeftShiftWith(%i32) [concrete]
// CHECK:STDOUT:   %assoc1.e2d: %LeftShiftWith.assoc_type.3a2 = assoc_entity element1, imports.%Core.Op.b3a [concrete]
// CHECK:STDOUT:   %complete_type.8b9: <witness> = complete_type_witness %LeftShiftWith.type.2af [concrete]
// CHECK:STDOUT:   %Int.as.LeftShiftWith.impl.Op.type.c10: type = fn_type @Int.as.LeftShiftWith.impl.Op.1, @Int.as.LeftShiftWith.impl.f04(%int_32) [concrete]
// CHECK:STDOUT:   %Int.as.LeftShiftWith.impl.Op.e6e: %Int.as.LeftShiftWith.impl.Op.type.c10 = struct_value () [concrete]
// CHECK:STDOUT:   %LeftShift.facet.a8a: %LeftShift.type = facet_value %i32, (%LeftShiftWith.impl_witness.b97) [concrete]
// CHECK:STDOUT:   %a.param_patt.076: %pattern_type.d94 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.96f: %pattern_type.d94 = wrapper_binding_pattern a, %a.param_patt.076 [concrete]
// CHECK:STDOUT:   %b.param_patt.1a2: %pattern_type.d94 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.3ca: %pattern_type.d94 = wrapper_binding_pattern b, %b.param_patt.1a2 [concrete]
// CHECK:STDOUT:   %.0b3: Core.Form = init_form %i32 [concrete]
// CHECK:STDOUT:   %return.param_patt.299: %pattern_type.d94 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.6fa: %pattern_type.d94 = return_slot_pattern %return.param_patt.299, %i32 [concrete]
// CHECK:STDOUT:   %Int.as.LeftShiftAssignWith.impl.Op.type.52f472.1: type = fn_type @Int.as.LeftShiftAssignWith.impl.Op.1, @Int.as.LeftShiftAssignWith.impl(%N, %U.198) [symbolic]
// CHECK:STDOUT:   %Int.as.LeftShiftAssignWith.impl.Op.41fe18.1: %Int.as.LeftShiftAssignWith.impl.Op.type.52f472.1 = struct_value () [symbolic]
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
// CHECK:STDOUT:   %LeftShiftAssignWith.type.772: type = facet_type <@LeftShiftAssignWith, @LeftShiftAssignWith(%i32)> [concrete]
// CHECK:STDOUT:   %LeftShiftAssignWith.impl_witness.250: <witness> = impl_witness imports.%LeftShiftAssignWith.impl_witness_table, @Int.as.LeftShiftAssignWith.impl(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %LeftShiftAssign.facet.40b: %LeftShiftAssign.type = facet_value %i32, (%LeftShiftAssignWith.impl_witness.250) [concrete]
// CHECK:STDOUT:   %a.param_patt.977: %pattern_type.7dc = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.b70: %pattern_type.7dc = wrapper_binding_pattern a, %a.param_patt.977 [concrete]
// CHECK:STDOUT:   %complete_type.1bb: <witness> = complete_type_witness %LeftShiftWith.type.ee4 [concrete]
// CHECK:STDOUT:   %complete_type.a56: <witness> = complete_type_witness %ptr.00e [concrete]
// CHECK:STDOUT:   %complete_type.3d3: <witness> = complete_type_witness %LeftShiftAssignWith.type.dd2 [concrete]
// CHECK:STDOUT:   %complete_type.82d: <witness> = complete_type_witness %LeftShiftWith.type.759 [concrete]
// CHECK:STDOUT:   %complete_type.320: <witness> = complete_type_witness %ptr.4a5 [concrete]
// CHECK:STDOUT:   %complete_type.51e: <witness> = complete_type_witness %LeftShiftAssignWith.type.71f [concrete]
// CHECK:STDOUT:   %LeftShiftWith.facet.ccb: %LeftShiftWith.type.2af = facet_value %i32, (%LeftShiftWith.impl_witness.b97) [concrete]
// CHECK:STDOUT:   %LeftShiftWith.WithSelf.Op.type.ae3: type = fn_type @LeftShiftWith.WithSelf.Op, @LeftShiftWith.WithSelf(%i32, %LeftShiftWith.facet.ccb) [concrete]
// CHECK:STDOUT:   %.89b: type = fn_type_with_self_type %LeftShiftWith.WithSelf.Op.type.ae3, %LeftShiftWith.facet.ccb [concrete]
// CHECK:STDOUT:   %Int.as.LeftShiftWith.impl.Op.specific_fn.805: <specific function> = specific_function %Int.as.LeftShiftWith.impl.Op.e6e, @Int.as.LeftShiftWith.impl.Op.1(%int_32) [concrete]
// CHECK:STDOUT:   %complete_type.1b1: <witness> = complete_type_witness %ptr.a17 [concrete]
// CHECK:STDOUT:   %LeftShiftAssignWith.assoc_type.7f9: type = assoc_entity_type @LeftShiftAssignWith, @LeftShiftAssignWith(%i32) [concrete]
// CHECK:STDOUT:   %assoc0.0ff: %LeftShiftAssignWith.assoc_type.7f9 = assoc_entity element0, imports.%Core.Op.f43 [concrete]
// CHECK:STDOUT:   %complete_type.92c: <witness> = complete_type_witness %LeftShiftAssignWith.type.772 [concrete]
// CHECK:STDOUT:   %LeftShiftAssignWith.facet.0b9: %LeftShiftAssignWith.type.772 = facet_value %i32, (%LeftShiftAssignWith.impl_witness.250) [concrete]
// CHECK:STDOUT:   %LeftShiftAssignWith.WithSelf.Op.type.a01: type = fn_type @LeftShiftAssignWith.WithSelf.Op, @LeftShiftAssignWith.WithSelf(%i32, %LeftShiftAssignWith.facet.0b9) [concrete]
// CHECK:STDOUT:   %.321: type = fn_type_with_self_type %LeftShiftAssignWith.WithSelf.Op.type.a01, %LeftShiftAssignWith.facet.0b9 [concrete]
// CHECK:STDOUT:   %Int.as.LeftShiftAssignWith.impl.Op.type.6a404a.2: type = fn_type @Int.as.LeftShiftAssignWith.impl.Op.1, @Int.as.LeftShiftAssignWith.impl(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %Int.as.LeftShiftAssignWith.impl.Op.1e624a.2: %Int.as.LeftShiftAssignWith.impl.Op.type.6a404a.2 = struct_value () [concrete]
// CHECK:STDOUT:   %Int.as.LeftShiftAssignWith.impl.Op.specific_fn.389f68.1: <specific function> = specific_function %Int.as.LeftShiftAssignWith.impl.Op.1e624a.2, @Int.as.LeftShiftAssignWith.impl.Op.1(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core.import_ref.b24: @LeftShiftWith.WithSelf.%LeftShiftWith.assoc_type (%LeftShiftWith.assoc_type.1c1) = import_ref Core//prelude/operators/bitwise, loc{{\d+_\d+}}, loaded [symbolic = @LeftShiftWith.WithSelf.%assoc1 (constants.%assoc1.525)]
// CHECK:STDOUT:   %Core.Op.b3a: @LeftShiftWith.WithSelf.%LeftShiftWith.WithSelf.Op.type (%LeftShiftWith.WithSelf.Op.type.48d) = import_ref Core//prelude/operators/bitwise, Op, loaded [symbolic = @LeftShiftWith.WithSelf.%LeftShiftWith.WithSelf.Op (constants.%LeftShiftWith.WithSelf.Op.a1c)]
// CHECK:STDOUT:   %Core.import_ref.6e2: @LeftShiftAssignWith.WithSelf.%LeftShiftAssignWith.assoc_type (%LeftShiftAssignWith.assoc_type.dd3) = import_ref Core//prelude/operators/bitwise, loc{{\d+_\d+}}, loaded [symbolic = @LeftShiftAssignWith.WithSelf.%assoc0 (constants.%assoc0.213)]
// CHECK:STDOUT:   %Core.Op.f43: @LeftShiftAssignWith.WithSelf.%LeftShiftAssignWith.WithSelf.Op.type (%LeftShiftAssignWith.WithSelf.Op.type.559) = import_ref Core//prelude/operators/bitwise, Op, loaded [symbolic = @LeftShiftAssignWith.WithSelf.%LeftShiftAssignWith.WithSelf.Op (constants.%LeftShiftAssignWith.WithSelf.Op.73c)]
// CHECK:STDOUT:   %Core.import_ref.ebd: type = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.LeftShiftWith.impl.f04.%Int (constants.%Int.d4bbe0.1)]
// CHECK:STDOUT:   %Core.import_ref.004: @Int.as.LeftShiftWith.impl.f04.%Int.as.LeftShiftWith.impl.Op.type (%Int.as.LeftShiftWith.impl.Op.type.8d6) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.LeftShiftWith.impl.f04.%Int.as.LeftShiftWith.impl.Op (constants.%Int.as.LeftShiftWith.impl.Op.e29)]
// CHECK:STDOUT:   %LeftShiftWith.impl_witness_table.a58 = impl_witness_table (%Core.import_ref.ebd, %Core.import_ref.004), @Int.as.LeftShiftWith.impl.f04 [concrete]
// CHECK:STDOUT:   %Core.import_ref.954: @Int.as.LeftShiftAssignWith.impl.%Int.as.LeftShiftAssignWith.impl.Op.type.2 (%Int.as.LeftShiftAssignWith.impl.Op.type.52f472.1) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.LeftShiftAssignWith.impl.%Int.as.LeftShiftAssignWith.impl.Op.2 (constants.%Int.as.LeftShiftAssignWith.impl.Op.41fe18.1)]
// CHECK:STDOUT:   %LeftShiftAssignWith.impl_witness_table = impl_witness_table (%Core.import_ref.954), @Int.as.LeftShiftAssignWith.impl [concrete]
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
// CHECK:STDOUT:   %impl.elem1: %.c1f = impl_witness_access constants.%LeftShiftWith.impl_witness.2cb, element1 [concrete = constants.%C.as.LeftShiftWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %a.ref, %impl.elem1
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %C.as.LeftShiftWith.impl.Op.call: init %C to %.loc28_26.1 = call %bound_method(%a.ref, %b.ref)
// CHECK:STDOUT:   return %C.as.LeftShiftWith.impl.Op.call to %return.param
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestAssign(%a.param: %ptr.00e, %b.param: %C) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.ref: %ptr.00e = name_ref a, %a
// CHECK:STDOUT:   %.loc36: ref %C = deref %a.ref
// CHECK:STDOUT:   %b.ref: %C = name_ref b, %b
// CHECK:STDOUT:   %impl.elem0: %.9d6 = impl_witness_access constants.%LeftShiftAssignWith.impl_witness.074, element0 [concrete = constants.%C.as.LeftShiftAssignWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %.loc36, %impl.elem0
// CHECK:STDOUT:   %C.as.LeftShiftAssignWith.impl.Op.call: init %empty_tuple.type = call %bound_method(%.loc36, %b.ref)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestNamedConstraintOp(%a.param: %D, %b.param: %D) -> out %return.param: %D {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.ref: %D = name_ref a, %a
// CHECK:STDOUT:   %b.ref: %D = name_ref b, %b
// CHECK:STDOUT:   %impl.elem1: %.df50 = impl_witness_access constants.%LeftShiftWith.impl_witness.2f3, element1 [concrete = constants.%D.as.LeftShiftWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %a.ref, %impl.elem1
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %D.as.LeftShiftWith.impl.Op.call: init %D to %.loc51_41.1 = call %bound_method(%a.ref, %b.ref)
// CHECK:STDOUT:   return %D.as.LeftShiftWith.impl.Op.call to %return.param
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestNamedConstraintAssign(%a.param: %ptr.4a5, %b.param: %D) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.ref: %ptr.4a5 = name_ref a, %a
// CHECK:STDOUT:   %.loc59: ref %D = deref %a.ref
// CHECK:STDOUT:   %b.ref: %D = name_ref b, %b
// CHECK:STDOUT:   %impl.elem0: %.07b = impl_witness_access constants.%LeftShiftAssignWith.impl_witness.4fb, element0 [concrete = constants.%D.as.LeftShiftAssignWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %.loc59, %impl.elem0
// CHECK:STDOUT:   %D.as.LeftShiftAssignWith.impl.Op.call: init %empty_tuple.type = call %bound_method(%.loc59, %b.ref)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestGenericOp(%T.loc63_19.2: %LeftShift.type) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %LeftShiftWith.type.loc65_12.2: type = facet_type <@LeftShiftWith, @LeftShiftWith(%T.as_type.loc63_40.1)> [symbolic = %LeftShiftWith.type.loc65_12.2 (constants.%LeftShiftWith.type.5ad17a.2)]
// CHECK:STDOUT:   %require_complete.loc65: <witness> = require_complete_type %LeftShiftWith.type.loc65_12.2 [symbolic = %require_complete.loc65 (constants.%require_complete.bbf)]
// CHECK:STDOUT:   %LeftShiftWith.assoc_type: type = assoc_entity_type @LeftShiftWith, @LeftShiftWith(%T.as_type.loc63_40.1) [symbolic = %LeftShiftWith.assoc_type (constants.%LeftShiftWith.assoc_type.1ccb62.2)]
// CHECK:STDOUT:   %assoc1: @TestGenericOp.%LeftShiftWith.assoc_type (%LeftShiftWith.assoc_type.1ccb62.2) = assoc_entity element1, imports.%Core.Op.b3a [symbolic = %assoc1 (constants.%assoc1.4f4417.2)]
// CHECK:STDOUT:   %LeftShiftWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc63_19.1, @LeftShiftWith, @LeftShiftWith(%T.as_type.loc63_40.1) [symbolic = %LeftShiftWith.lookup_impl_witness (constants.%LeftShiftWith.lookup_impl_witness.9b3)]
// CHECK:STDOUT:   %LeftShiftWith.facet: @TestGenericOp.%LeftShiftWith.type.loc65_12.2 (%LeftShiftWith.type.5ad17a.2) = facet_value %T.as_type.loc63_40.1, (%LeftShiftWith.lookup_impl_witness) [symbolic = %LeftShiftWith.facet (constants.%LeftShiftWith.facet.94d)]
// CHECK:STDOUT:   %LeftShiftWith.WithSelf.Op.type: type = fn_type @LeftShiftWith.WithSelf.Op, @LeftShiftWith.WithSelf(%T.as_type.loc63_40.1, %LeftShiftWith.facet) [symbolic = %LeftShiftWith.WithSelf.Op.type (constants.%LeftShiftWith.WithSelf.Op.type.58e)]
// CHECK:STDOUT:   %.loc65_12.2: type = fn_type_with_self_type %LeftShiftWith.WithSelf.Op.type, %LeftShiftWith.facet [symbolic = %.loc65_12.2 (constants.%.594)]
// CHECK:STDOUT:   %impl.elem1.loc65_12.2: @TestGenericOp.%.loc65_12.2 (%.594) = impl_witness_access %LeftShiftWith.lookup_impl_witness, element1 [symbolic = %impl.elem1.loc65_12.2 (constants.%impl.elem1.a15)]
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2: <specific function> = specific_impl_function %impl.elem1.loc65_12.2, @LeftShiftWith.WithSelf.Op(%T.as_type.loc63_40.1, %LeftShiftWith.facet) [symbolic = %specific_impl_fn.loc65_12.2 (constants.%specific_impl_fn.4c3)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%a.param: @TestGenericOp.%T.as_type.loc63_40.1 (%T.as_type.769), %b.param: @TestGenericOp.%T.as_type.loc63_40.1 (%T.as_type.769)) -> out %return.param: @TestGenericOp.%T.as_type.loc63_40.1 (%T.as_type.769) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %a.ref: @TestGenericOp.%T.as_type.loc63_40.1 (%T.as_type.769) = name_ref a, %a
// CHECK:STDOUT:     %b.ref: @TestGenericOp.%T.as_type.loc63_40.1 (%T.as_type.769) = name_ref b, %b
// CHECK:STDOUT:     %LeftShiftWith.type.loc65_12.1: type = facet_type <@LeftShiftWith, @LeftShiftWith(constants.%T.as_type.769)> [symbolic = %LeftShiftWith.type.loc65_12.2 (constants.%LeftShiftWith.type.5ad17a.2)]
// CHECK:STDOUT:     %.loc65_12.1: @TestGenericOp.%LeftShiftWith.assoc_type (%LeftShiftWith.assoc_type.1ccb62.2) = specific_constant imports.%Core.import_ref.b24, @LeftShiftWith.WithSelf(constants.%T.as_type.769, constants.%Self.d79) [symbolic = %assoc1 (constants.%assoc1.4f4417.2)]
// CHECK:STDOUT:     %Op.ref: @TestGenericOp.%LeftShiftWith.assoc_type (%LeftShiftWith.assoc_type.1ccb62.2) = name_ref Op, %.loc65_12.1 [symbolic = %assoc1 (constants.%assoc1.4f4417.2)]
// CHECK:STDOUT:     %impl.elem1.loc65_12.1: @TestGenericOp.%.loc65_12.2 (%.594) = impl_witness_access constants.%LeftShiftWith.lookup_impl_witness.9b3, element1 [symbolic = %impl.elem1.loc65_12.2 (constants.%impl.elem1.a15)]
// CHECK:STDOUT:     %bound_method.loc65_12.1: <bound method> = bound_method %a.ref, %impl.elem1.loc65_12.1
// CHECK:STDOUT:     %specific_impl_fn.loc65_12.1: <specific function> = specific_impl_function %impl.elem1.loc65_12.1, @LeftShiftWith.WithSelf.Op(constants.%T.as_type.769, constants.%LeftShiftWith.facet.94d) [symbolic = %specific_impl_fn.loc65_12.2 (constants.%specific_impl_fn.4c3)]
// CHECK:STDOUT:     %bound_method.loc65_12.2: <bound method> = bound_method %a.ref, %specific_impl_fn.loc65_12.1
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %LeftShiftWith.WithSelf.Op.call: init @TestGenericOp.%T.as_type.loc63_40.1 (%T.as_type.769) to %.loc63_52.1 = call %bound_method.loc65_12.2(%a.ref, %b.ref)
// CHECK:STDOUT:     return %LeftShiftWith.WithSelf.Op.call to %return.param
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestGenericAssign(%T.loc69_23.2: %LeftShiftAssign.type) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %LeftShiftAssignWith.type.loc71_6.2: type = facet_type <@LeftShiftAssignWith, @LeftShiftAssignWith(%T.as_type.loc69_51.1)> [symbolic = %LeftShiftAssignWith.type.loc71_6.2 (constants.%LeftShiftAssignWith.type.ac247d.2)]
// CHECK:STDOUT:   %require_complete.loc71: <witness> = require_complete_type %LeftShiftAssignWith.type.loc71_6.2 [symbolic = %require_complete.loc71 (constants.%require_complete.f4c968.2)]
// CHECK:STDOUT:   %LeftShiftAssignWith.assoc_type: type = assoc_entity_type @LeftShiftAssignWith, @LeftShiftAssignWith(%T.as_type.loc69_51.1) [symbolic = %LeftShiftAssignWith.assoc_type (constants.%LeftShiftAssignWith.assoc_type.f7542c.2)]
// CHECK:STDOUT:   %assoc0: @TestGenericAssign.%LeftShiftAssignWith.assoc_type (%LeftShiftAssignWith.assoc_type.f7542c.2) = assoc_entity element0, imports.%Core.Op.f43 [symbolic = %assoc0 (constants.%assoc0.fe46a2.2)]
// CHECK:STDOUT:   %LeftShiftAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc69_23.1, @LeftShiftAssignWith, @LeftShiftAssignWith(%T.as_type.loc69_51.1) [symbolic = %LeftShiftAssignWith.lookup_impl_witness (constants.%LeftShiftAssignWith.lookup_impl_witness)]
// CHECK:STDOUT:   %LeftShiftAssignWith.facet: @TestGenericAssign.%LeftShiftAssignWith.type.loc71_6.2 (%LeftShiftAssignWith.type.ac247d.2) = facet_value %T.as_type.loc69_51.1, (%LeftShiftAssignWith.lookup_impl_witness) [symbolic = %LeftShiftAssignWith.facet (constants.%LeftShiftAssignWith.facet.80c)]
// CHECK:STDOUT:   %LeftShiftAssignWith.WithSelf.Op.type: type = fn_type @LeftShiftAssignWith.WithSelf.Op, @LeftShiftAssignWith.WithSelf(%T.as_type.loc69_51.1, %LeftShiftAssignWith.facet) [symbolic = %LeftShiftAssignWith.WithSelf.Op.type (constants.%LeftShiftAssignWith.WithSelf.Op.type.3ec)]
// CHECK:STDOUT:   %.loc71_6.2: type = fn_type_with_self_type %LeftShiftAssignWith.WithSelf.Op.type, %LeftShiftAssignWith.facet [symbolic = %.loc71_6.2 (constants.%.561)]
// CHECK:STDOUT:   %impl.elem0.loc71_6.2: @TestGenericAssign.%.loc71_6.2 (%.561) = impl_witness_access %LeftShiftAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc71_6.2 (constants.%impl.elem0.5c1)]
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2: <specific function> = specific_impl_function %impl.elem0.loc71_6.2, @LeftShiftAssignWith.WithSelf.Op(%T.as_type.loc69_51.1, %LeftShiftAssignWith.facet) [symbolic = %specific_impl_fn.loc71_6.2 (constants.%specific_impl_fn.6e4)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%a.param: @TestGenericAssign.%ptr.loc69_51.1 (%ptr.31b), %b.param: @TestGenericAssign.%T.as_type.loc69_51.1 (%T.as_type.23c)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %a.ref: @TestGenericAssign.%ptr.loc69_51.1 (%ptr.31b) = name_ref a, %a
// CHECK:STDOUT:     %.loc71_3: ref @TestGenericAssign.%T.as_type.loc69_51.1 (%T.as_type.23c) = deref %a.ref
// CHECK:STDOUT:     %b.ref: @TestGenericAssign.%T.as_type.loc69_51.1 (%T.as_type.23c) = name_ref b, %b
// CHECK:STDOUT:     %LeftShiftAssignWith.type.loc71_6.1: type = facet_type <@LeftShiftAssignWith, @LeftShiftAssignWith(constants.%T.as_type.23c)> [symbolic = %LeftShiftAssignWith.type.loc71_6.2 (constants.%LeftShiftAssignWith.type.ac247d.2)]
// CHECK:STDOUT:     %.loc71_6.1: @TestGenericAssign.%LeftShiftAssignWith.assoc_type (%LeftShiftAssignWith.assoc_type.f7542c.2) = specific_constant imports.%Core.import_ref.6e2, @LeftShiftAssignWith.WithSelf(constants.%T.as_type.23c, constants.%Self.8cf) [symbolic = %assoc0 (constants.%assoc0.fe46a2.2)]
// CHECK:STDOUT:     %Op.ref: @TestGenericAssign.%LeftShiftAssignWith.assoc_type (%LeftShiftAssignWith.assoc_type.f7542c.2) = name_ref Op, %.loc71_6.1 [symbolic = %assoc0 (constants.%assoc0.fe46a2.2)]
// CHECK:STDOUT:     %impl.elem0.loc71_6.1: @TestGenericAssign.%.loc71_6.2 (%.561) = impl_witness_access constants.%LeftShiftAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc71_6.2 (constants.%impl.elem0.5c1)]
// CHECK:STDOUT:     %bound_method.loc71_6.1: <bound method> = bound_method %.loc71_3, %impl.elem0.loc71_6.1
// CHECK:STDOUT:     %specific_impl_fn.loc71_6.1: <specific function> = specific_impl_function %impl.elem0.loc71_6.1, @LeftShiftAssignWith.WithSelf.Op(constants.%T.as_type.23c, constants.%LeftShiftAssignWith.facet.80c) [symbolic = %specific_impl_fn.loc71_6.2 (constants.%specific_impl_fn.6e4)]
// CHECK:STDOUT:     %bound_method.loc71_6.2: <bound method> = bound_method %.loc71_3, %specific_impl_fn.loc71_6.1
// CHECK:STDOUT:     %LeftShiftAssignWith.WithSelf.Op.call: init %empty_tuple.type = call %bound_method.loc71_6.2(%.loc71_3, %b.ref)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%T.8a0) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.fd4
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%T.8a0
// CHECK:STDOUT:   %T.as_type.loc63_40.1 => constants.%T.as_type.769
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.6ce
// CHECK:STDOUT:   %a.param_patt.loc63_38.2 => constants.%a.param_patt.2ed
// CHECK:STDOUT:   %a.patt.loc63_38.2 => constants.%a.patt.002
// CHECK:STDOUT:   %b.param_patt.loc63_44.2 => constants.%b.param_patt.3c9
// CHECK:STDOUT:   %b.patt.loc63_44.2 => constants.%b.patt.54f
// CHECK:STDOUT:   %.loc63_52.2 => constants.%.9ea
// CHECK:STDOUT:   %return.param_patt.loc63_52.2 => constants.%return.param_patt.cd6
// CHECK:STDOUT:   %return.patt.loc63_49.2 => constants.%return.patt.26d
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%T.e8e) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.4f3
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%T.e8e
// CHECK:STDOUT:   %T.as_type.loc69_51.1 => constants.%T.as_type.23c
// CHECK:STDOUT:   %ptr.loc69_51.1 => constants.%ptr.31b
// CHECK:STDOUT:   %pattern_type.loc69_48 => constants.%pattern_type.e3a
// CHECK:STDOUT:   %a.param_patt.loc69_48.2 => constants.%a.param_patt.2c0
// CHECK:STDOUT:   %a.patt.loc69_48.2 => constants.%a.patt.3ea
// CHECK:STDOUT:   %pattern_type.loc69_55 => constants.%pattern_type.afb
// CHECK:STDOUT:   %b.param_patt.loc69_55.2 => constants.%b.param_patt.e26
// CHECK:STDOUT:   %b.patt.loc69_55.2 => constants.%b.patt.3c5
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%LeftShift.facet.7dd) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.fd4
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%LeftShift.facet.7dd
// CHECK:STDOUT:   %T.as_type.loc63_40.1 => constants.%C
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.4a7
// CHECK:STDOUT:   %a.param_patt.loc63_38.2 => constants.%a.param_patt.2a5
// CHECK:STDOUT:   %a.patt.loc63_38.2 => constants.%a.patt.a30
// CHECK:STDOUT:   %b.param_patt.loc63_44.2 => constants.%b.param_patt.45f
// CHECK:STDOUT:   %b.patt.loc63_44.2 => constants.%b.patt.562
// CHECK:STDOUT:   %.loc63_52.2 => constants.%.79c3
// CHECK:STDOUT:   %return.param_patt.loc63_52.2 => constants.%return.param_patt.415
// CHECK:STDOUT:   %return.patt.loc63_49.2 => constants.%return.patt.340
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc63 => constants.%complete_type.357
// CHECK:STDOUT:   %LeftShiftWith.type.loc65_12.2 => constants.%LeftShiftWith.type.ee4
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.1bb
// CHECK:STDOUT:   %LeftShiftWith.assoc_type => constants.%LeftShiftWith.assoc_type.deb
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.10c
// CHECK:STDOUT:   %LeftShiftWith.lookup_impl_witness => constants.%LeftShiftWith.impl_witness.2cb
// CHECK:STDOUT:   %LeftShiftWith.facet => constants.%LeftShiftWith.facet.889
// CHECK:STDOUT:   %LeftShiftWith.WithSelf.Op.type => constants.%LeftShiftWith.WithSelf.Op.type.df5
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.c1f
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%C.as.LeftShiftWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%C.as.LeftShiftWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%LeftShiftAssign.facet.0aa) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.4f3
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%LeftShiftAssign.facet.0aa
// CHECK:STDOUT:   %T.as_type.loc69_51.1 => constants.%C
// CHECK:STDOUT:   %ptr.loc69_51.1 => constants.%ptr.00e
// CHECK:STDOUT:   %pattern_type.loc69_48 => constants.%pattern_type.842
// CHECK:STDOUT:   %a.param_patt.loc69_48.2 => constants.%a.param_patt.4fa
// CHECK:STDOUT:   %a.patt.loc69_48.2 => constants.%a.patt.eba
// CHECK:STDOUT:   %pattern_type.loc69_55 => constants.%pattern_type.4a7
// CHECK:STDOUT:   %b.param_patt.loc69_55.2 => constants.%b.param_patt.45f
// CHECK:STDOUT:   %b.patt.loc69_55.2 => constants.%b.patt.562
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc69_48 => constants.%complete_type.a56
// CHECK:STDOUT:   %require_complete.loc69_55 => constants.%complete_type.357
// CHECK:STDOUT:   %LeftShiftAssignWith.type.loc71_6.2 => constants.%LeftShiftAssignWith.type.dd2
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.3d3
// CHECK:STDOUT:   %LeftShiftAssignWith.assoc_type => constants.%LeftShiftAssignWith.assoc_type.5fb
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.fe40
// CHECK:STDOUT:   %LeftShiftAssignWith.lookup_impl_witness => constants.%LeftShiftAssignWith.impl_witness.074
// CHECK:STDOUT:   %LeftShiftAssignWith.facet => constants.%LeftShiftAssignWith.facet.147
// CHECK:STDOUT:   %LeftShiftAssignWith.WithSelf.Op.type => constants.%LeftShiftAssignWith.WithSelf.Op.type.4ab
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.9d6
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%C.as.LeftShiftAssignWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%C.as.LeftShiftAssignWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%LeftShift.facet.ef7) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.fd4
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%LeftShift.facet.ef7
// CHECK:STDOUT:   %T.as_type.loc63_40.1 => constants.%D
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.331
// CHECK:STDOUT:   %a.param_patt.loc63_38.2 => constants.%a.param_patt.d0e
// CHECK:STDOUT:   %a.patt.loc63_38.2 => constants.%a.patt.ec5
// CHECK:STDOUT:   %b.param_patt.loc63_44.2 => constants.%b.param_patt.110
// CHECK:STDOUT:   %b.patt.loc63_44.2 => constants.%b.patt.14c
// CHECK:STDOUT:   %.loc63_52.2 => constants.%.84d
// CHECK:STDOUT:   %return.param_patt.loc63_52.2 => constants.%return.param_patt.835
// CHECK:STDOUT:   %return.patt.loc63_49.2 => constants.%return.patt.5ef
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc63 => constants.%complete_type.357
// CHECK:STDOUT:   %LeftShiftWith.type.loc65_12.2 => constants.%LeftShiftWith.type.759
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.82d
// CHECK:STDOUT:   %LeftShiftWith.assoc_type => constants.%LeftShiftWith.assoc_type.c17
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.4d9
// CHECK:STDOUT:   %LeftShiftWith.lookup_impl_witness => constants.%LeftShiftWith.impl_witness.2f3
// CHECK:STDOUT:   %LeftShiftWith.facet => constants.%LeftShiftWith.facet.0cd
// CHECK:STDOUT:   %LeftShiftWith.WithSelf.Op.type => constants.%LeftShiftWith.WithSelf.Op.type.458
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.df50
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%D.as.LeftShiftWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%D.as.LeftShiftWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%LeftShiftAssign.facet.c9f) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.4f3
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%LeftShiftAssign.facet.c9f
// CHECK:STDOUT:   %T.as_type.loc69_51.1 => constants.%D
// CHECK:STDOUT:   %ptr.loc69_51.1 => constants.%ptr.4a5
// CHECK:STDOUT:   %pattern_type.loc69_48 => constants.%pattern_type.ceb
// CHECK:STDOUT:   %a.param_patt.loc69_48.2 => constants.%a.param_patt.609
// CHECK:STDOUT:   %a.patt.loc69_48.2 => constants.%a.patt.fac
// CHECK:STDOUT:   %pattern_type.loc69_55 => constants.%pattern_type.331
// CHECK:STDOUT:   %b.param_patt.loc69_55.2 => constants.%b.param_patt.110
// CHECK:STDOUT:   %b.patt.loc69_55.2 => constants.%b.patt.14c
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc69_48 => constants.%complete_type.320
// CHECK:STDOUT:   %require_complete.loc69_55 => constants.%complete_type.357
// CHECK:STDOUT:   %LeftShiftAssignWith.type.loc71_6.2 => constants.%LeftShiftAssignWith.type.71f
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.51e
// CHECK:STDOUT:   %LeftShiftAssignWith.assoc_type => constants.%LeftShiftAssignWith.assoc_type.2fa
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.a03
// CHECK:STDOUT:   %LeftShiftAssignWith.lookup_impl_witness => constants.%LeftShiftAssignWith.impl_witness.4fb
// CHECK:STDOUT:   %LeftShiftAssignWith.facet => constants.%LeftShiftAssignWith.facet.8d1
// CHECK:STDOUT:   %LeftShiftAssignWith.WithSelf.Op.type => constants.%LeftShiftAssignWith.WithSelf.Op.type.ae1
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.07b
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%D.as.LeftShiftAssignWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%D.as.LeftShiftAssignWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%LeftShift.facet.a8a) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.fd4
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%LeftShift.facet.a8a
// CHECK:STDOUT:   %T.as_type.loc63_40.1 => constants.%i32
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.d94
// CHECK:STDOUT:   %a.param_patt.loc63_38.2 => constants.%a.param_patt.076
// CHECK:STDOUT:   %a.patt.loc63_38.2 => constants.%a.patt.96f
// CHECK:STDOUT:   %b.param_patt.loc63_44.2 => constants.%b.param_patt.1a2
// CHECK:STDOUT:   %b.patt.loc63_44.2 => constants.%b.patt.3ca
// CHECK:STDOUT:   %.loc63_52.2 => constants.%.0b3
// CHECK:STDOUT:   %return.param_patt.loc63_52.2 => constants.%return.param_patt.299
// CHECK:STDOUT:   %return.patt.loc63_49.2 => constants.%return.patt.6fa
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc63 => constants.%complete_type.f8a
// CHECK:STDOUT:   %LeftShiftWith.type.loc65_12.2 => constants.%LeftShiftWith.type.2af
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.8b9
// CHECK:STDOUT:   %LeftShiftWith.assoc_type => constants.%LeftShiftWith.assoc_type.3a2
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.e2d
// CHECK:STDOUT:   %LeftShiftWith.lookup_impl_witness => constants.%LeftShiftWith.impl_witness.b97
// CHECK:STDOUT:   %LeftShiftWith.facet => constants.%LeftShiftWith.facet.ccb
// CHECK:STDOUT:   %LeftShiftWith.WithSelf.Op.type => constants.%LeftShiftWith.WithSelf.Op.type.ae3
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.89b
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%Int.as.LeftShiftWith.impl.Op.e6e
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%Int.as.LeftShiftWith.impl.Op.specific_fn.805
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%LeftShiftAssign.facet.40b) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.4f3
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%LeftShiftAssign.facet.40b
// CHECK:STDOUT:   %T.as_type.loc69_51.1 => constants.%i32
// CHECK:STDOUT:   %ptr.loc69_51.1 => constants.%ptr.a17
// CHECK:STDOUT:   %pattern_type.loc69_48 => constants.%pattern_type.7dc
// CHECK:STDOUT:   %a.param_patt.loc69_48.2 => constants.%a.param_patt.977
// CHECK:STDOUT:   %a.patt.loc69_48.2 => constants.%a.patt.b70
// CHECK:STDOUT:   %pattern_type.loc69_55 => constants.%pattern_type.d94
// CHECK:STDOUT:   %b.param_patt.loc69_55.2 => constants.%b.param_patt.1a2
// CHECK:STDOUT:   %b.patt.loc69_55.2 => constants.%b.patt.3ca
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc69_48 => constants.%complete_type.1b1
// CHECK:STDOUT:   %require_complete.loc69_55 => constants.%complete_type.f8a
// CHECK:STDOUT:   %LeftShiftAssignWith.type.loc71_6.2 => constants.%LeftShiftAssignWith.type.772
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.92c
// CHECK:STDOUT:   %LeftShiftAssignWith.assoc_type => constants.%LeftShiftAssignWith.assoc_type.7f9
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.0ff
// CHECK:STDOUT:   %LeftShiftAssignWith.lookup_impl_witness => constants.%LeftShiftAssignWith.impl_witness.250
// CHECK:STDOUT:   %LeftShiftAssignWith.facet => constants.%LeftShiftAssignWith.facet.0b9
// CHECK:STDOUT:   %LeftShiftAssignWith.WithSelf.Op.type => constants.%LeftShiftAssignWith.WithSelf.Op.type.a01
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.321
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%Int.as.LeftShiftAssignWith.impl.Op.1e624a.2
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%Int.as.LeftShiftAssignWith.impl.Op.specific_fn.389f68.1
// CHECK:STDOUT: }
// CHECK:STDOUT:
