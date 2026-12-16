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
// CHECK:STDOUT:   %BitOrWith.type.486: type = facet_type <@BitOrWith, @BitOrWith(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.1d6: %BitOrWith.type.486 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %BitOrWith.assoc_type.ca1: type = assoc_entity_type @BitOrWith, @BitOrWith(%Other) [symbolic]
// CHECK:STDOUT:   %assoc1.c72: %BitOrWith.assoc_type.ca1 = assoc_entity element1, imports.%Core.Op.0d0 [symbolic]
// CHECK:STDOUT:   %BitOrWith.WithSelf.Op.type.ce5: type = fn_type @BitOrWith.WithSelf.Op, @BitOrWith.WithSelf(%Other, %Self.1d6) [symbolic]
// CHECK:STDOUT:   %BitOrWith.WithSelf.Op.d69: %BitOrWith.WithSelf.Op.type.ce5 = struct_value () [symbolic]
// CHECK:STDOUT:   %BitOrWith.type.3ee: type = facet_type <@BitOrWith, @BitOrWith(%C)> [concrete]
// CHECK:STDOUT:   %BitOrWith.assoc_type.a18: type = assoc_entity_type @BitOrWith, @BitOrWith(%C) [concrete]
// CHECK:STDOUT:   %assoc1.332: %BitOrWith.assoc_type.a18 = assoc_entity element1, imports.%Core.Op.0d0 [concrete]
// CHECK:STDOUT:   %BitOrWith.impl_witness.b10: <witness> = impl_witness @C.as.BitOrWith.impl.%BitOrWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %pattern_type.4a7: type = pattern_type %C [concrete]
// CHECK:STDOUT:   %.79c3: Core.Form = init_form %C [concrete]
// CHECK:STDOUT:   %return.param_patt.415: %pattern_type.4a7 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.340: %pattern_type.4a7 = return_slot_pattern %return.param_patt.415, %C [concrete]
// CHECK:STDOUT:   %C.as.BitOrWith.impl.Op.type: type = fn_type @C.as.BitOrWith.impl.Op [concrete]
// CHECK:STDOUT:   %C.as.BitOrWith.impl.Op: %C.as.BitOrWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %BitOrWith.facet.920: %BitOrWith.type.3ee = facet_value %C, (%BitOrWith.impl_witness.b10) [concrete]
// CHECK:STDOUT:   %BitOrWith.WithSelf.Op.type.d7a: type = fn_type @BitOrWith.WithSelf.Op, @BitOrWith.WithSelf(%C, %BitOrWith.facet.920) [concrete]
// CHECK:STDOUT:   %BitOrAssignWith.type.891: type = facet_type <@BitOrAssignWith, @BitOrAssignWith(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.c38: %BitOrAssignWith.type.891 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %BitOrAssignWith.assoc_type.13c: type = assoc_entity_type @BitOrAssignWith, @BitOrAssignWith(%Other) [symbolic]
// CHECK:STDOUT:   %assoc0.0c0: %BitOrAssignWith.assoc_type.13c = assoc_entity element0, imports.%Core.Op.883 [symbolic]
// CHECK:STDOUT:   %BitOrAssignWith.WithSelf.Op.type.390: type = fn_type @BitOrAssignWith.WithSelf.Op, @BitOrAssignWith.WithSelf(%Other, %Self.c38) [symbolic]
// CHECK:STDOUT:   %BitOrAssignWith.WithSelf.Op.9b9: %BitOrAssignWith.WithSelf.Op.type.390 = struct_value () [symbolic]
// CHECK:STDOUT:   %BitOrAssignWith.type.fba: type = facet_type <@BitOrAssignWith, @BitOrAssignWith(%C)> [concrete]
// CHECK:STDOUT:   %BitOrAssignWith.impl_witness.d73: <witness> = impl_witness @C.as.BitOrAssignWith.impl.%BitOrAssignWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %BitOrAssignWith.assoc_type.57a: type = assoc_entity_type @BitOrAssignWith, @BitOrAssignWith(%C) [concrete]
// CHECK:STDOUT:   %assoc0.41c: %BitOrAssignWith.assoc_type.57a = assoc_entity element0, imports.%Core.Op.883 [concrete]
// CHECK:STDOUT:   %C.as.BitOrAssignWith.impl.Op.type: type = fn_type @C.as.BitOrAssignWith.impl.Op [concrete]
// CHECK:STDOUT:   %C.as.BitOrAssignWith.impl.Op: %C.as.BitOrAssignWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %BitOrAssignWith.facet.b00: %BitOrAssignWith.type.fba = facet_value %C, (%BitOrAssignWith.impl_witness.d73) [concrete]
// CHECK:STDOUT:   %BitOrAssignWith.WithSelf.Op.type.d4e: type = fn_type @BitOrAssignWith.WithSelf.Op, @BitOrAssignWith.WithSelf(%C, %BitOrAssignWith.facet.b00) [concrete]
// CHECK:STDOUT:   %a.param_patt.2a5: %pattern_type.4a7 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.a30: %pattern_type.4a7 = wrapper_binding_pattern a, %a.param_patt.2a5 [concrete]
// CHECK:STDOUT:   %b.param_patt.45f: %pattern_type.4a7 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.562: %pattern_type.4a7 = wrapper_binding_pattern b, %b.param_patt.45f [concrete]
// CHECK:STDOUT:   %.4fd: type = fn_type_with_self_type %BitOrWith.WithSelf.Op.type.d7a, %BitOrWith.facet.920 [concrete]
// CHECK:STDOUT:   %ptr.00e: type = ptr_type %C [concrete]
// CHECK:STDOUT:   %pattern_type.842: type = pattern_type %ptr.00e [concrete]
// CHECK:STDOUT:   %a.param_patt.4fa: %pattern_type.842 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.eba: %pattern_type.842 = wrapper_binding_pattern a, %a.param_patt.4fa [concrete]
// CHECK:STDOUT:   %.a613: type = fn_type_with_self_type %BitOrAssignWith.WithSelf.Op.type.d4e, %BitOrAssignWith.facet.b00 [concrete]
// CHECK:STDOUT:   %D: type = class_type @D [concrete]
// CHECK:STDOUT:   %BitOr.type: type = facet_type <@BitOr> [concrete]
// CHECK:STDOUT:   %BitOrWith.impl_witness.f29: <witness> = impl_witness @D.as.BitOrWith.impl.%BitOrWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %pattern_type.331: type = pattern_type %D [concrete]
// CHECK:STDOUT:   %.84d: Core.Form = init_form %D [concrete]
// CHECK:STDOUT:   %return.param_patt.835: %pattern_type.331 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.5ef: %pattern_type.331 = return_slot_pattern %return.param_patt.835, %D [concrete]
// CHECK:STDOUT:   %D.as.BitOrWith.impl.Op.type: type = fn_type @D.as.BitOrWith.impl.Op [concrete]
// CHECK:STDOUT:   %D.as.BitOrWith.impl.Op: %D.as.BitOrWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %BitOrWith.type.c0a: type = facet_type <@BitOrWith, @BitOrWith(%D)> [concrete]
// CHECK:STDOUT:   %BitOrWith.facet.567: %BitOrWith.type.c0a = facet_value %D, (%BitOrWith.impl_witness.f29) [concrete]
// CHECK:STDOUT:   %BitOrWith.assoc_type.35d: type = assoc_entity_type @BitOrWith, @BitOrWith(%D) [concrete]
// CHECK:STDOUT:   %BitOrWith.WithSelf.Op.type.1d0: type = fn_type @BitOrWith.WithSelf.Op, @BitOrWith.WithSelf(%D, %BitOrWith.facet.567) [concrete]
// CHECK:STDOUT:   %assoc1.999: %BitOrWith.assoc_type.35d = assoc_entity element1, imports.%Core.Op.0d0 [concrete]
// CHECK:STDOUT:   %BitOrAssign.type: type = facet_type <@BitOrAssign> [concrete]
// CHECK:STDOUT:   %BitOrAssignWith.impl_witness.11a: <witness> = impl_witness @D.as.BitOrAssignWith.impl.%BitOrAssignWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %D.as.BitOrAssignWith.impl.Op.type: type = fn_type @D.as.BitOrAssignWith.impl.Op [concrete]
// CHECK:STDOUT:   %D.as.BitOrAssignWith.impl.Op: %D.as.BitOrAssignWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %BitOrAssignWith.type.3e8: type = facet_type <@BitOrAssignWith, @BitOrAssignWith(%D)> [concrete]
// CHECK:STDOUT:   %BitOrAssignWith.facet.c55: %BitOrAssignWith.type.3e8 = facet_value %D, (%BitOrAssignWith.impl_witness.11a) [concrete]
// CHECK:STDOUT:   %BitOrAssignWith.WithSelf.Op.type.7a2: type = fn_type @BitOrAssignWith.WithSelf.Op, @BitOrAssignWith.WithSelf(%D, %BitOrAssignWith.facet.c55) [concrete]
// CHECK:STDOUT:   %BitOrAssignWith.assoc_type.2dc: type = assoc_entity_type @BitOrAssignWith, @BitOrAssignWith(%D) [concrete]
// CHECK:STDOUT:   %assoc0.b57: %BitOrAssignWith.assoc_type.2dc = assoc_entity element0, imports.%Core.Op.883 [concrete]
// CHECK:STDOUT:   %a.param_patt.d0e: %pattern_type.331 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.ec5: %pattern_type.331 = wrapper_binding_pattern a, %a.param_patt.d0e [concrete]
// CHECK:STDOUT:   %b.param_patt.110: %pattern_type.331 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.14c: %pattern_type.331 = wrapper_binding_pattern b, %b.param_patt.110 [concrete]
// CHECK:STDOUT:   %.277: type = fn_type_with_self_type %BitOrWith.WithSelf.Op.type.1d0, %BitOrWith.facet.567 [concrete]
// CHECK:STDOUT:   %ptr.4a5: type = ptr_type %D [concrete]
// CHECK:STDOUT:   %pattern_type.ceb: type = pattern_type %ptr.4a5 [concrete]
// CHECK:STDOUT:   %a.param_patt.609: %pattern_type.ceb = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.fac: %pattern_type.ceb = wrapper_binding_pattern a, %a.param_patt.609 [concrete]
// CHECK:STDOUT:   %.de4: type = fn_type_with_self_type %BitOrAssignWith.WithSelf.Op.type.7a2, %BitOrAssignWith.facet.c55 [concrete]
// CHECK:STDOUT:   %pattern_type.a48: type = pattern_type %BitOr.type [concrete]
// CHECK:STDOUT:   %T.patt.08a: %pattern_type.a48 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.0ae: %BitOr.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.3f6: type = facet_access_type %T.0ae [symbolic]
// CHECK:STDOUT:   %pattern_type.c0f: type = pattern_type %T.as_type.3f6 [symbolic]
// CHECK:STDOUT:   %a.param_patt.30b: %pattern_type.c0f = value_param_pattern [symbolic]
// CHECK:STDOUT:   %a.patt.852: %pattern_type.c0f = wrapper_binding_pattern a, %a.param_patt.30b [symbolic]
// CHECK:STDOUT:   %b.param_patt.414: %pattern_type.c0f = value_param_pattern [symbolic]
// CHECK:STDOUT:   %b.patt.9ea: %pattern_type.c0f = wrapper_binding_pattern b, %b.param_patt.414 [symbolic]
// CHECK:STDOUT:   %.409: Core.Form = init_form %T.as_type.3f6 [symbolic]
// CHECK:STDOUT:   %return.param_patt.c63: %pattern_type.c0f = out_param_pattern [symbolic]
// CHECK:STDOUT:   %return.patt.5e6: %pattern_type.c0f = return_slot_pattern %return.param_patt.c63, %T.as_type.3f6 [symbolic]
// CHECK:STDOUT:   %BitOrWith.type.33ac8c.2: type = facet_type <@BitOrWith, @BitOrWith(%T.as_type.3f6)> [symbolic]
// CHECK:STDOUT:   %BitOrWith.assoc_type.cdf426.2: type = assoc_entity_type @BitOrWith, @BitOrWith(%T.as_type.3f6) [symbolic]
// CHECK:STDOUT:   %assoc1.33a3a7.2: %BitOrWith.assoc_type.cdf426.2 = assoc_entity element1, imports.%Core.Op.0d0 [symbolic]
// CHECK:STDOUT:   %require_complete.dcb: <witness> = require_complete_type %BitOrWith.type.33ac8c.2 [symbolic]
// CHECK:STDOUT:   %BitOrWith.lookup_impl_witness.f23: <witness> = lookup_impl_witness %T.0ae, @BitOrWith, @BitOrWith(%T.as_type.3f6) [symbolic]
// CHECK:STDOUT:   %BitOrWith.facet.14e: %BitOrWith.type.33ac8c.2 = facet_value %T.as_type.3f6, (%BitOrWith.lookup_impl_witness.f23) [symbolic]
// CHECK:STDOUT:   %BitOrWith.WithSelf.Op.type.a39: type = fn_type @BitOrWith.WithSelf.Op, @BitOrWith.WithSelf(%T.as_type.3f6, %BitOrWith.facet.14e) [symbolic]
// CHECK:STDOUT:   %.782: type = fn_type_with_self_type %BitOrWith.WithSelf.Op.type.a39, %BitOrWith.facet.14e [symbolic]
// CHECK:STDOUT:   %impl.elem1.224: %.782 = impl_witness_access %BitOrWith.lookup_impl_witness.f23, element1 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.0ac: <specific function> = specific_impl_function %impl.elem1.224, @BitOrWith.WithSelf.Op(%T.as_type.3f6, %BitOrWith.facet.14e) [symbolic]
// CHECK:STDOUT:   %pattern_type.0e8: type = pattern_type %BitOrAssign.type [concrete]
// CHECK:STDOUT:   %T.patt.4a1: %pattern_type.0e8 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.17c: %BitOrAssign.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.0f1: type = facet_access_type %T.17c [symbolic]
// CHECK:STDOUT:   %ptr.fcf: type = ptr_type %T.as_type.0f1 [symbolic]
// CHECK:STDOUT:   %pattern_type.cef: type = pattern_type %ptr.fcf [symbolic]
// CHECK:STDOUT:   %a.param_patt.a4d: %pattern_type.cef = value_param_pattern [symbolic]
// CHECK:STDOUT:   %a.patt.f3f: %pattern_type.cef = wrapper_binding_pattern a, %a.param_patt.a4d [symbolic]
// CHECK:STDOUT:   %pattern_type.52c: type = pattern_type %T.as_type.0f1 [symbolic]
// CHECK:STDOUT:   %b.param_patt.30f: %pattern_type.52c = value_param_pattern [symbolic]
// CHECK:STDOUT:   %b.patt.d5f: %pattern_type.52c = wrapper_binding_pattern b, %b.param_patt.30f [symbolic]
// CHECK:STDOUT:   %BitOrAssignWith.type.a75bea.2: type = facet_type <@BitOrAssignWith, @BitOrAssignWith(%T.as_type.0f1)> [symbolic]
// CHECK:STDOUT:   %BitOrAssignWith.assoc_type.c44966.2: type = assoc_entity_type @BitOrAssignWith, @BitOrAssignWith(%T.as_type.0f1) [symbolic]
// CHECK:STDOUT:   %assoc0.828e60.2: %BitOrAssignWith.assoc_type.c44966.2 = assoc_entity element0, imports.%Core.Op.883 [symbolic]
// CHECK:STDOUT:   %require_complete.2e5598.2: <witness> = require_complete_type %BitOrAssignWith.type.a75bea.2 [symbolic]
// CHECK:STDOUT:   %BitOrAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.17c, @BitOrAssignWith, @BitOrAssignWith(%T.as_type.0f1) [symbolic]
// CHECK:STDOUT:   %BitOrAssignWith.facet.09e: %BitOrAssignWith.type.a75bea.2 = facet_value %T.as_type.0f1, (%BitOrAssignWith.lookup_impl_witness) [symbolic]
// CHECK:STDOUT:   %BitOrAssignWith.WithSelf.Op.type.df5: type = fn_type @BitOrAssignWith.WithSelf.Op, @BitOrAssignWith.WithSelf(%T.as_type.0f1, %BitOrAssignWith.facet.09e) [symbolic]
// CHECK:STDOUT:   %.2dc: type = fn_type_with_self_type %BitOrAssignWith.WithSelf.Op.type.df5, %BitOrAssignWith.facet.09e [symbolic]
// CHECK:STDOUT:   %impl.elem0.76a: %.2dc = impl_witness_access %BitOrAssignWith.lookup_impl_witness, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.1c8: <specific function> = specific_impl_function %impl.elem0.76a, @BitOrAssignWith.WithSelf.Op(%T.as_type.0f1, %BitOrAssignWith.facet.09e) [symbolic]
// CHECK:STDOUT:   %int_32: Core.IntLiteral = int_value 32 [concrete]
// CHECK:STDOUT:   %N: Core.IntLiteral = symbolic_binding N, 0 [symbolic]
// CHECK:STDOUT:   %Int.d4bbe0.1: type = class_type @Int, @Int(%N) [symbolic]
// CHECK:STDOUT:   %i32: type = class_type @Int, @Int(%int_32) [concrete]
// CHECK:STDOUT:   %pattern_type.d94: type = pattern_type %i32 [concrete]
// CHECK:STDOUT:   %ptr.a17: type = ptr_type %i32 [concrete]
// CHECK:STDOUT:   %pattern_type.7dc: type = pattern_type %ptr.a17 [concrete]
// CHECK:STDOUT:   %i32.builtin: type = int_type signed, %int_32 [concrete]
// CHECK:STDOUT:   %complete_type.f8a: <witness> = complete_type_witness %i32.builtin [concrete]
// CHECK:STDOUT:   %BitOr.facet.9ec: %BitOr.type = facet_value %C, (%BitOrWith.impl_witness.b10) [concrete]
// CHECK:STDOUT:   %BitOrAssign.facet.f31: %BitOrAssign.type = facet_value %C, (%BitOrAssignWith.impl_witness.d73) [concrete]
// CHECK:STDOUT:   %BitOr.facet.774: %BitOr.type = facet_value %D, (%BitOrWith.impl_witness.f29) [concrete]
// CHECK:STDOUT:   %BitOrAssign.facet.a35: %BitOrAssign.type = facet_value %D, (%BitOrAssignWith.impl_witness.11a) [concrete]
// CHECK:STDOUT:   %Int.as.BitOrWith.impl.Op.type.d47: type = fn_type @Int.as.BitOrWith.impl.Op.1, @Int.as.BitOrWith.impl.fe7(%N) [symbolic]
// CHECK:STDOUT:   %Int.as.BitOrWith.impl.Op.d48: %Int.as.BitOrWith.impl.Op.type.d47 = struct_value () [symbolic]
// CHECK:STDOUT:   %ImplicitAs.type.588eac.1: type = facet_type <@ImplicitAs, @ImplicitAs(%Int.d4bbe0.1)> [symbolic]
// CHECK:STDOUT:   %U.198: %ImplicitAs.type.588eac.1 = symbolic_binding U, 1 [symbolic]
// CHECK:STDOUT:   %BitOrWith.type.58b: type = facet_type <@BitOrWith, @BitOrWith(%i32)> [concrete]
// CHECK:STDOUT:   %BitOrWith.impl_witness.136: <witness> = impl_witness imports.%BitOrWith.impl_witness_table.573, @Int.as.BitOrWith.impl.fe7(%int_32) [concrete]
// CHECK:STDOUT:   %BitOrWith.assoc_type.e85: type = assoc_entity_type @BitOrWith, @BitOrWith(%i32) [concrete]
// CHECK:STDOUT:   %assoc1.7bd: %BitOrWith.assoc_type.e85 = assoc_entity element1, imports.%Core.Op.0d0 [concrete]
// CHECK:STDOUT:   %complete_type.640: <witness> = complete_type_witness %BitOrWith.type.58b [concrete]
// CHECK:STDOUT:   %Int.as.BitOrWith.impl.Op.type.7ac: type = fn_type @Int.as.BitOrWith.impl.Op.1, @Int.as.BitOrWith.impl.fe7(%int_32) [concrete]
// CHECK:STDOUT:   %Int.as.BitOrWith.impl.Op.08c: %Int.as.BitOrWith.impl.Op.type.7ac = struct_value () [concrete]
// CHECK:STDOUT:   %BitOr.facet.6e2: %BitOr.type = facet_value %i32, (%BitOrWith.impl_witness.136) [concrete]
// CHECK:STDOUT:   %a.param_patt.076: %pattern_type.d94 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.96f: %pattern_type.d94 = wrapper_binding_pattern a, %a.param_patt.076 [concrete]
// CHECK:STDOUT:   %b.param_patt.1a2: %pattern_type.d94 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.3ca: %pattern_type.d94 = wrapper_binding_pattern b, %b.param_patt.1a2 [concrete]
// CHECK:STDOUT:   %.0b3: Core.Form = init_form %i32 [concrete]
// CHECK:STDOUT:   %return.param_patt.299: %pattern_type.d94 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.6fa: %pattern_type.d94 = return_slot_pattern %return.param_patt.299, %i32 [concrete]
// CHECK:STDOUT:   %Int.as.BitOrAssignWith.impl.Op.type.631cda.1: type = fn_type @Int.as.BitOrAssignWith.impl.Op.1, @Int.as.BitOrAssignWith.impl(%N, %U.198) [symbolic]
// CHECK:STDOUT:   %Int.as.BitOrAssignWith.impl.Op.387d51.1: %Int.as.BitOrAssignWith.impl.Op.type.631cda.1 = struct_value () [symbolic]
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
// CHECK:STDOUT:   %BitOrAssignWith.type.8dc: type = facet_type <@BitOrAssignWith, @BitOrAssignWith(%i32)> [concrete]
// CHECK:STDOUT:   %BitOrAssignWith.impl_witness.321: <witness> = impl_witness imports.%BitOrAssignWith.impl_witness_table, @Int.as.BitOrAssignWith.impl(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %BitOrAssign.facet.ef0: %BitOrAssign.type = facet_value %i32, (%BitOrAssignWith.impl_witness.321) [concrete]
// CHECK:STDOUT:   %a.param_patt.977: %pattern_type.7dc = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.b70: %pattern_type.7dc = wrapper_binding_pattern a, %a.param_patt.977 [concrete]
// CHECK:STDOUT:   %complete_type.6fc: <witness> = complete_type_witness %BitOrWith.type.3ee [concrete]
// CHECK:STDOUT:   %complete_type.a56: <witness> = complete_type_witness %ptr.00e [concrete]
// CHECK:STDOUT:   %complete_type.0ff: <witness> = complete_type_witness %BitOrAssignWith.type.fba [concrete]
// CHECK:STDOUT:   %complete_type.762: <witness> = complete_type_witness %BitOrWith.type.c0a [concrete]
// CHECK:STDOUT:   %complete_type.320: <witness> = complete_type_witness %ptr.4a5 [concrete]
// CHECK:STDOUT:   %complete_type.b5f: <witness> = complete_type_witness %BitOrAssignWith.type.3e8 [concrete]
// CHECK:STDOUT:   %BitOrWith.facet.1e0: %BitOrWith.type.58b = facet_value %i32, (%BitOrWith.impl_witness.136) [concrete]
// CHECK:STDOUT:   %BitOrWith.WithSelf.Op.type.1d8: type = fn_type @BitOrWith.WithSelf.Op, @BitOrWith.WithSelf(%i32, %BitOrWith.facet.1e0) [concrete]
// CHECK:STDOUT:   %.436: type = fn_type_with_self_type %BitOrWith.WithSelf.Op.type.1d8, %BitOrWith.facet.1e0 [concrete]
// CHECK:STDOUT:   %Int.as.BitOrWith.impl.Op.specific_fn.165: <specific function> = specific_function %Int.as.BitOrWith.impl.Op.08c, @Int.as.BitOrWith.impl.Op.1(%int_32) [concrete]
// CHECK:STDOUT:   %complete_type.1b1: <witness> = complete_type_witness %ptr.a17 [concrete]
// CHECK:STDOUT:   %BitOrAssignWith.assoc_type.f2c: type = assoc_entity_type @BitOrAssignWith, @BitOrAssignWith(%i32) [concrete]
// CHECK:STDOUT:   %assoc0.98d: %BitOrAssignWith.assoc_type.f2c = assoc_entity element0, imports.%Core.Op.883 [concrete]
// CHECK:STDOUT:   %complete_type.995: <witness> = complete_type_witness %BitOrAssignWith.type.8dc [concrete]
// CHECK:STDOUT:   %BitOrAssignWith.facet.2d6: %BitOrAssignWith.type.8dc = facet_value %i32, (%BitOrAssignWith.impl_witness.321) [concrete]
// CHECK:STDOUT:   %BitOrAssignWith.WithSelf.Op.type.2c9: type = fn_type @BitOrAssignWith.WithSelf.Op, @BitOrAssignWith.WithSelf(%i32, %BitOrAssignWith.facet.2d6) [concrete]
// CHECK:STDOUT:   %.e49: type = fn_type_with_self_type %BitOrAssignWith.WithSelf.Op.type.2c9, %BitOrAssignWith.facet.2d6 [concrete]
// CHECK:STDOUT:   %Int.as.BitOrAssignWith.impl.Op.type.aeefc0.2: type = fn_type @Int.as.BitOrAssignWith.impl.Op.1, @Int.as.BitOrAssignWith.impl(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %Int.as.BitOrAssignWith.impl.Op.ad2667.2: %Int.as.BitOrAssignWith.impl.Op.type.aeefc0.2 = struct_value () [concrete]
// CHECK:STDOUT:   %Int.as.BitOrAssignWith.impl.Op.specific_fn.75f0c7.1: <specific function> = specific_function %Int.as.BitOrAssignWith.impl.Op.ad2667.2, @Int.as.BitOrAssignWith.impl.Op.1(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core.import_ref.2d5: @BitOrWith.WithSelf.%BitOrWith.assoc_type (%BitOrWith.assoc_type.ca1) = import_ref Core//prelude/operators/bitwise, loc{{\d+_\d+}}, loaded [symbolic = @BitOrWith.WithSelf.%assoc1 (constants.%assoc1.c72)]
// CHECK:STDOUT:   %Core.Op.0d0: @BitOrWith.WithSelf.%BitOrWith.WithSelf.Op.type (%BitOrWith.WithSelf.Op.type.ce5) = import_ref Core//prelude/operators/bitwise, Op, loaded [symbolic = @BitOrWith.WithSelf.%BitOrWith.WithSelf.Op (constants.%BitOrWith.WithSelf.Op.d69)]
// CHECK:STDOUT:   %Core.import_ref.bc2: @BitOrAssignWith.WithSelf.%BitOrAssignWith.assoc_type (%BitOrAssignWith.assoc_type.13c) = import_ref Core//prelude/operators/bitwise, loc{{\d+_\d+}}, loaded [symbolic = @BitOrAssignWith.WithSelf.%assoc0 (constants.%assoc0.0c0)]
// CHECK:STDOUT:   %Core.Op.883: @BitOrAssignWith.WithSelf.%BitOrAssignWith.WithSelf.Op.type (%BitOrAssignWith.WithSelf.Op.type.390) = import_ref Core//prelude/operators/bitwise, Op, loaded [symbolic = @BitOrAssignWith.WithSelf.%BitOrAssignWith.WithSelf.Op (constants.%BitOrAssignWith.WithSelf.Op.9b9)]
// CHECK:STDOUT:   %Core.import_ref.ebd: type = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.BitOrWith.impl.fe7.%Int (constants.%Int.d4bbe0.1)]
// CHECK:STDOUT:   %Core.import_ref.2a7: @Int.as.BitOrWith.impl.fe7.%Int.as.BitOrWith.impl.Op.type (%Int.as.BitOrWith.impl.Op.type.d47) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.BitOrWith.impl.fe7.%Int.as.BitOrWith.impl.Op (constants.%Int.as.BitOrWith.impl.Op.d48)]
// CHECK:STDOUT:   %BitOrWith.impl_witness_table.573 = impl_witness_table (%Core.import_ref.ebd, %Core.import_ref.2a7), @Int.as.BitOrWith.impl.fe7 [concrete]
// CHECK:STDOUT:   %Core.import_ref.65d: @Int.as.BitOrAssignWith.impl.%Int.as.BitOrAssignWith.impl.Op.type.2 (%Int.as.BitOrAssignWith.impl.Op.type.631cda.1) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.BitOrAssignWith.impl.%Int.as.BitOrAssignWith.impl.Op.2 (constants.%Int.as.BitOrAssignWith.impl.Op.387d51.1)]
// CHECK:STDOUT:   %BitOrAssignWith.impl_witness_table = impl_witness_table (%Core.import_ref.65d), @Int.as.BitOrAssignWith.impl [concrete]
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
// CHECK:STDOUT:   %impl.elem1: %.4fd = impl_witness_access constants.%BitOrWith.impl_witness.b10, element1 [concrete = constants.%C.as.BitOrWith.impl.Op]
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
// CHECK:STDOUT:   %impl.elem0: %.a613 = impl_witness_access constants.%BitOrAssignWith.impl_witness.d73, element0 [concrete = constants.%C.as.BitOrAssignWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %.loc36, %impl.elem0
// CHECK:STDOUT:   %C.as.BitOrAssignWith.impl.Op.call: init %empty_tuple.type = call %bound_method(%.loc36, %b.ref)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestNamedConstraintOp(%a.param: %D, %b.param: %D) -> out %return.param: %D {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.ref: %D = name_ref a, %a
// CHECK:STDOUT:   %b.ref: %D = name_ref b, %b
// CHECK:STDOUT:   %impl.elem1: %.277 = impl_witness_access constants.%BitOrWith.impl_witness.f29, element1 [concrete = constants.%D.as.BitOrWith.impl.Op]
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
// CHECK:STDOUT:   %impl.elem0: %.de4 = impl_witness_access constants.%BitOrAssignWith.impl_witness.11a, element0 [concrete = constants.%D.as.BitOrAssignWith.impl.Op]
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
// CHECK:STDOUT:   %BitOrWith.type.loc65_12.2: type = facet_type <@BitOrWith, @BitOrWith(%T.as_type.loc63_36.1)> [symbolic = %BitOrWith.type.loc65_12.2 (constants.%BitOrWith.type.33ac8c.2)]
// CHECK:STDOUT:   %require_complete.loc65: <witness> = require_complete_type %BitOrWith.type.loc65_12.2 [symbolic = %require_complete.loc65 (constants.%require_complete.dcb)]
// CHECK:STDOUT:   %BitOrWith.assoc_type: type = assoc_entity_type @BitOrWith, @BitOrWith(%T.as_type.loc63_36.1) [symbolic = %BitOrWith.assoc_type (constants.%BitOrWith.assoc_type.cdf426.2)]
// CHECK:STDOUT:   %assoc1: @TestGenericOp.%BitOrWith.assoc_type (%BitOrWith.assoc_type.cdf426.2) = assoc_entity element1, imports.%Core.Op.0d0 [symbolic = %assoc1 (constants.%assoc1.33a3a7.2)]
// CHECK:STDOUT:   %BitOrWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc63_19.1, @BitOrWith, @BitOrWith(%T.as_type.loc63_36.1) [symbolic = %BitOrWith.lookup_impl_witness (constants.%BitOrWith.lookup_impl_witness.f23)]
// CHECK:STDOUT:   %BitOrWith.facet: @TestGenericOp.%BitOrWith.type.loc65_12.2 (%BitOrWith.type.33ac8c.2) = facet_value %T.as_type.loc63_36.1, (%BitOrWith.lookup_impl_witness) [symbolic = %BitOrWith.facet (constants.%BitOrWith.facet.14e)]
// CHECK:STDOUT:   %BitOrWith.WithSelf.Op.type: type = fn_type @BitOrWith.WithSelf.Op, @BitOrWith.WithSelf(%T.as_type.loc63_36.1, %BitOrWith.facet) [symbolic = %BitOrWith.WithSelf.Op.type (constants.%BitOrWith.WithSelf.Op.type.a39)]
// CHECK:STDOUT:   %.loc65_12.2: type = fn_type_with_self_type %BitOrWith.WithSelf.Op.type, %BitOrWith.facet [symbolic = %.loc65_12.2 (constants.%.782)]
// CHECK:STDOUT:   %impl.elem1.loc65_12.2: @TestGenericOp.%.loc65_12.2 (%.782) = impl_witness_access %BitOrWith.lookup_impl_witness, element1 [symbolic = %impl.elem1.loc65_12.2 (constants.%impl.elem1.224)]
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2: <specific function> = specific_impl_function %impl.elem1.loc65_12.2, @BitOrWith.WithSelf.Op(%T.as_type.loc63_36.1, %BitOrWith.facet) [symbolic = %specific_impl_fn.loc65_12.2 (constants.%specific_impl_fn.0ac)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%a.param: @TestGenericOp.%T.as_type.loc63_36.1 (%T.as_type.3f6), %b.param: @TestGenericOp.%T.as_type.loc63_36.1 (%T.as_type.3f6)) -> out %return.param: @TestGenericOp.%T.as_type.loc63_36.1 (%T.as_type.3f6) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %a.ref: @TestGenericOp.%T.as_type.loc63_36.1 (%T.as_type.3f6) = name_ref a, %a
// CHECK:STDOUT:     %b.ref: @TestGenericOp.%T.as_type.loc63_36.1 (%T.as_type.3f6) = name_ref b, %b
// CHECK:STDOUT:     %BitOrWith.type.loc65_12.1: type = facet_type <@BitOrWith, @BitOrWith(constants.%T.as_type.3f6)> [symbolic = %BitOrWith.type.loc65_12.2 (constants.%BitOrWith.type.33ac8c.2)]
// CHECK:STDOUT:     %.loc65_12.1: @TestGenericOp.%BitOrWith.assoc_type (%BitOrWith.assoc_type.cdf426.2) = specific_constant imports.%Core.import_ref.2d5, @BitOrWith.WithSelf(constants.%T.as_type.3f6, constants.%Self.1d6) [symbolic = %assoc1 (constants.%assoc1.33a3a7.2)]
// CHECK:STDOUT:     %Op.ref: @TestGenericOp.%BitOrWith.assoc_type (%BitOrWith.assoc_type.cdf426.2) = name_ref Op, %.loc65_12.1 [symbolic = %assoc1 (constants.%assoc1.33a3a7.2)]
// CHECK:STDOUT:     %impl.elem1.loc65_12.1: @TestGenericOp.%.loc65_12.2 (%.782) = impl_witness_access constants.%BitOrWith.lookup_impl_witness.f23, element1 [symbolic = %impl.elem1.loc65_12.2 (constants.%impl.elem1.224)]
// CHECK:STDOUT:     %bound_method.loc65_12.1: <bound method> = bound_method %a.ref, %impl.elem1.loc65_12.1
// CHECK:STDOUT:     %specific_impl_fn.loc65_12.1: <specific function> = specific_impl_function %impl.elem1.loc65_12.1, @BitOrWith.WithSelf.Op(constants.%T.as_type.3f6, constants.%BitOrWith.facet.14e) [symbolic = %specific_impl_fn.loc65_12.2 (constants.%specific_impl_fn.0ac)]
// CHECK:STDOUT:     %bound_method.loc65_12.2: <bound method> = bound_method %a.ref, %specific_impl_fn.loc65_12.1
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %BitOrWith.WithSelf.Op.call: init @TestGenericOp.%T.as_type.loc63_36.1 (%T.as_type.3f6) to %.loc63_48.1 = call %bound_method.loc65_12.2(%a.ref, %b.ref)
// CHECK:STDOUT:     return %BitOrWith.WithSelf.Op.call to %return.param
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestGenericAssign(%T.loc69_23.2: %BitOrAssign.type) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %BitOrAssignWith.type.loc71_6.2: type = facet_type <@BitOrAssignWith, @BitOrAssignWith(%T.as_type.loc69_47.1)> [symbolic = %BitOrAssignWith.type.loc71_6.2 (constants.%BitOrAssignWith.type.a75bea.2)]
// CHECK:STDOUT:   %require_complete.loc71: <witness> = require_complete_type %BitOrAssignWith.type.loc71_6.2 [symbolic = %require_complete.loc71 (constants.%require_complete.2e5598.2)]
// CHECK:STDOUT:   %BitOrAssignWith.assoc_type: type = assoc_entity_type @BitOrAssignWith, @BitOrAssignWith(%T.as_type.loc69_47.1) [symbolic = %BitOrAssignWith.assoc_type (constants.%BitOrAssignWith.assoc_type.c44966.2)]
// CHECK:STDOUT:   %assoc0: @TestGenericAssign.%BitOrAssignWith.assoc_type (%BitOrAssignWith.assoc_type.c44966.2) = assoc_entity element0, imports.%Core.Op.883 [symbolic = %assoc0 (constants.%assoc0.828e60.2)]
// CHECK:STDOUT:   %BitOrAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc69_23.1, @BitOrAssignWith, @BitOrAssignWith(%T.as_type.loc69_47.1) [symbolic = %BitOrAssignWith.lookup_impl_witness (constants.%BitOrAssignWith.lookup_impl_witness)]
// CHECK:STDOUT:   %BitOrAssignWith.facet: @TestGenericAssign.%BitOrAssignWith.type.loc71_6.2 (%BitOrAssignWith.type.a75bea.2) = facet_value %T.as_type.loc69_47.1, (%BitOrAssignWith.lookup_impl_witness) [symbolic = %BitOrAssignWith.facet (constants.%BitOrAssignWith.facet.09e)]
// CHECK:STDOUT:   %BitOrAssignWith.WithSelf.Op.type: type = fn_type @BitOrAssignWith.WithSelf.Op, @BitOrAssignWith.WithSelf(%T.as_type.loc69_47.1, %BitOrAssignWith.facet) [symbolic = %BitOrAssignWith.WithSelf.Op.type (constants.%BitOrAssignWith.WithSelf.Op.type.df5)]
// CHECK:STDOUT:   %.loc71_6.2: type = fn_type_with_self_type %BitOrAssignWith.WithSelf.Op.type, %BitOrAssignWith.facet [symbolic = %.loc71_6.2 (constants.%.2dc)]
// CHECK:STDOUT:   %impl.elem0.loc71_6.2: @TestGenericAssign.%.loc71_6.2 (%.2dc) = impl_witness_access %BitOrAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc71_6.2 (constants.%impl.elem0.76a)]
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2: <specific function> = specific_impl_function %impl.elem0.loc71_6.2, @BitOrAssignWith.WithSelf.Op(%T.as_type.loc69_47.1, %BitOrAssignWith.facet) [symbolic = %specific_impl_fn.loc71_6.2 (constants.%specific_impl_fn.1c8)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%a.param: @TestGenericAssign.%ptr.loc69_47.1 (%ptr.fcf), %b.param: @TestGenericAssign.%T.as_type.loc69_47.1 (%T.as_type.0f1)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %a.ref: @TestGenericAssign.%ptr.loc69_47.1 (%ptr.fcf) = name_ref a, %a
// CHECK:STDOUT:     %.loc71_3: ref @TestGenericAssign.%T.as_type.loc69_47.1 (%T.as_type.0f1) = deref %a.ref
// CHECK:STDOUT:     %b.ref: @TestGenericAssign.%T.as_type.loc69_47.1 (%T.as_type.0f1) = name_ref b, %b
// CHECK:STDOUT:     %BitOrAssignWith.type.loc71_6.1: type = facet_type <@BitOrAssignWith, @BitOrAssignWith(constants.%T.as_type.0f1)> [symbolic = %BitOrAssignWith.type.loc71_6.2 (constants.%BitOrAssignWith.type.a75bea.2)]
// CHECK:STDOUT:     %.loc71_6.1: @TestGenericAssign.%BitOrAssignWith.assoc_type (%BitOrAssignWith.assoc_type.c44966.2) = specific_constant imports.%Core.import_ref.bc2, @BitOrAssignWith.WithSelf(constants.%T.as_type.0f1, constants.%Self.c38) [symbolic = %assoc0 (constants.%assoc0.828e60.2)]
// CHECK:STDOUT:     %Op.ref: @TestGenericAssign.%BitOrAssignWith.assoc_type (%BitOrAssignWith.assoc_type.c44966.2) = name_ref Op, %.loc71_6.1 [symbolic = %assoc0 (constants.%assoc0.828e60.2)]
// CHECK:STDOUT:     %impl.elem0.loc71_6.1: @TestGenericAssign.%.loc71_6.2 (%.2dc) = impl_witness_access constants.%BitOrAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc71_6.2 (constants.%impl.elem0.76a)]
// CHECK:STDOUT:     %bound_method.loc71_6.1: <bound method> = bound_method %.loc71_3, %impl.elem0.loc71_6.1
// CHECK:STDOUT:     %specific_impl_fn.loc71_6.1: <specific function> = specific_impl_function %impl.elem0.loc71_6.1, @BitOrAssignWith.WithSelf.Op(constants.%T.as_type.0f1, constants.%BitOrAssignWith.facet.09e) [symbolic = %specific_impl_fn.loc71_6.2 (constants.%specific_impl_fn.1c8)]
// CHECK:STDOUT:     %bound_method.loc71_6.2: <bound method> = bound_method %.loc71_3, %specific_impl_fn.loc71_6.1
// CHECK:STDOUT:     %BitOrAssignWith.WithSelf.Op.call: init %empty_tuple.type = call %bound_method.loc71_6.2(%.loc71_3, %b.ref)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%T.0ae) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.08a
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%T.0ae
// CHECK:STDOUT:   %T.as_type.loc63_36.1 => constants.%T.as_type.3f6
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.c0f
// CHECK:STDOUT:   %a.param_patt.loc63_34.2 => constants.%a.param_patt.30b
// CHECK:STDOUT:   %a.patt.loc63_34.2 => constants.%a.patt.852
// CHECK:STDOUT:   %b.param_patt.loc63_40.2 => constants.%b.param_patt.414
// CHECK:STDOUT:   %b.patt.loc63_40.2 => constants.%b.patt.9ea
// CHECK:STDOUT:   %.loc63_48.2 => constants.%.409
// CHECK:STDOUT:   %return.param_patt.loc63_48.2 => constants.%return.param_patt.c63
// CHECK:STDOUT:   %return.patt.loc63_45.2 => constants.%return.patt.5e6
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%T.17c) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.4a1
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%T.17c
// CHECK:STDOUT:   %T.as_type.loc69_47.1 => constants.%T.as_type.0f1
// CHECK:STDOUT:   %ptr.loc69_47.1 => constants.%ptr.fcf
// CHECK:STDOUT:   %pattern_type.loc69_44 => constants.%pattern_type.cef
// CHECK:STDOUT:   %a.param_patt.loc69_44.2 => constants.%a.param_patt.a4d
// CHECK:STDOUT:   %a.patt.loc69_44.2 => constants.%a.patt.f3f
// CHECK:STDOUT:   %pattern_type.loc69_51 => constants.%pattern_type.52c
// CHECK:STDOUT:   %b.param_patt.loc69_51.2 => constants.%b.param_patt.30f
// CHECK:STDOUT:   %b.patt.loc69_51.2 => constants.%b.patt.d5f
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%BitOr.facet.9ec) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.08a
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%BitOr.facet.9ec
// CHECK:STDOUT:   %T.as_type.loc63_36.1 => constants.%C
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.4a7
// CHECK:STDOUT:   %a.param_patt.loc63_34.2 => constants.%a.param_patt.2a5
// CHECK:STDOUT:   %a.patt.loc63_34.2 => constants.%a.patt.a30
// CHECK:STDOUT:   %b.param_patt.loc63_40.2 => constants.%b.param_patt.45f
// CHECK:STDOUT:   %b.patt.loc63_40.2 => constants.%b.patt.562
// CHECK:STDOUT:   %.loc63_48.2 => constants.%.79c3
// CHECK:STDOUT:   %return.param_patt.loc63_48.2 => constants.%return.param_patt.415
// CHECK:STDOUT:   %return.patt.loc63_45.2 => constants.%return.patt.340
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc63 => constants.%complete_type.357
// CHECK:STDOUT:   %BitOrWith.type.loc65_12.2 => constants.%BitOrWith.type.3ee
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.6fc
// CHECK:STDOUT:   %BitOrWith.assoc_type => constants.%BitOrWith.assoc_type.a18
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.332
// CHECK:STDOUT:   %BitOrWith.lookup_impl_witness => constants.%BitOrWith.impl_witness.b10
// CHECK:STDOUT:   %BitOrWith.facet => constants.%BitOrWith.facet.920
// CHECK:STDOUT:   %BitOrWith.WithSelf.Op.type => constants.%BitOrWith.WithSelf.Op.type.d7a
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.4fd
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%C.as.BitOrWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%C.as.BitOrWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%BitOrAssign.facet.f31) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.4a1
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%BitOrAssign.facet.f31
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
// CHECK:STDOUT:   %BitOrAssignWith.type.loc71_6.2 => constants.%BitOrAssignWith.type.fba
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.0ff
// CHECK:STDOUT:   %BitOrAssignWith.assoc_type => constants.%BitOrAssignWith.assoc_type.57a
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.41c
// CHECK:STDOUT:   %BitOrAssignWith.lookup_impl_witness => constants.%BitOrAssignWith.impl_witness.d73
// CHECK:STDOUT:   %BitOrAssignWith.facet => constants.%BitOrAssignWith.facet.b00
// CHECK:STDOUT:   %BitOrAssignWith.WithSelf.Op.type => constants.%BitOrAssignWith.WithSelf.Op.type.d4e
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.a613
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%C.as.BitOrAssignWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%C.as.BitOrAssignWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%BitOr.facet.774) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.08a
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%BitOr.facet.774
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
// CHECK:STDOUT:   %BitOrWith.type.loc65_12.2 => constants.%BitOrWith.type.c0a
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.762
// CHECK:STDOUT:   %BitOrWith.assoc_type => constants.%BitOrWith.assoc_type.35d
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.999
// CHECK:STDOUT:   %BitOrWith.lookup_impl_witness => constants.%BitOrWith.impl_witness.f29
// CHECK:STDOUT:   %BitOrWith.facet => constants.%BitOrWith.facet.567
// CHECK:STDOUT:   %BitOrWith.WithSelf.Op.type => constants.%BitOrWith.WithSelf.Op.type.1d0
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.277
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%D.as.BitOrWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%D.as.BitOrWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%BitOrAssign.facet.a35) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.4a1
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%BitOrAssign.facet.a35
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
// CHECK:STDOUT:   %BitOrAssignWith.type.loc71_6.2 => constants.%BitOrAssignWith.type.3e8
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.b5f
// CHECK:STDOUT:   %BitOrAssignWith.assoc_type => constants.%BitOrAssignWith.assoc_type.2dc
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.b57
// CHECK:STDOUT:   %BitOrAssignWith.lookup_impl_witness => constants.%BitOrAssignWith.impl_witness.11a
// CHECK:STDOUT:   %BitOrAssignWith.facet => constants.%BitOrAssignWith.facet.c55
// CHECK:STDOUT:   %BitOrAssignWith.WithSelf.Op.type => constants.%BitOrAssignWith.WithSelf.Op.type.7a2
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.de4
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%D.as.BitOrAssignWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%D.as.BitOrAssignWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%BitOr.facet.6e2) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.08a
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%BitOr.facet.6e2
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
// CHECK:STDOUT:   %BitOrWith.type.loc65_12.2 => constants.%BitOrWith.type.58b
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.640
// CHECK:STDOUT:   %BitOrWith.assoc_type => constants.%BitOrWith.assoc_type.e85
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.7bd
// CHECK:STDOUT:   %BitOrWith.lookup_impl_witness => constants.%BitOrWith.impl_witness.136
// CHECK:STDOUT:   %BitOrWith.facet => constants.%BitOrWith.facet.1e0
// CHECK:STDOUT:   %BitOrWith.WithSelf.Op.type => constants.%BitOrWith.WithSelf.Op.type.1d8
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.436
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%Int.as.BitOrWith.impl.Op.08c
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%Int.as.BitOrWith.impl.Op.specific_fn.165
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%BitOrAssign.facet.ef0) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.4a1
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%BitOrAssign.facet.ef0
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
// CHECK:STDOUT:   %BitOrAssignWith.type.loc71_6.2 => constants.%BitOrAssignWith.type.8dc
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.995
// CHECK:STDOUT:   %BitOrAssignWith.assoc_type => constants.%BitOrAssignWith.assoc_type.f2c
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.98d
// CHECK:STDOUT:   %BitOrAssignWith.lookup_impl_witness => constants.%BitOrAssignWith.impl_witness.321
// CHECK:STDOUT:   %BitOrAssignWith.facet => constants.%BitOrAssignWith.facet.2d6
// CHECK:STDOUT:   %BitOrAssignWith.WithSelf.Op.type => constants.%BitOrAssignWith.WithSelf.Op.type.2c9
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.e49
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%Int.as.BitOrAssignWith.impl.Op.ad2667.2
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%Int.as.BitOrAssignWith.impl.Op.specific_fn.75f0c7.1
// CHECK:STDOUT: }
// CHECK:STDOUT:
