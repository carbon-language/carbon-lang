// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/full.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/operators/overloaded/right_shift.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/operators/overloaded/right_shift.carbon

// This file was generated from binary_op.carbon.tmpl. Run make_tests.sh to regenerate.

package User;

class C {};

impl C as Core.RightShiftWith(C) where .Result = C {
  fn Op(unused self: C, unused other: C) -> C {
    return {};
  }
}
impl C as Core.RightShiftAssignWith(C) {
  fn Op(unused ref self: C, unused other: C) {}
}

fn TestOp(a: C, b: C) -> C {
  //@dump-sem-ir-begin
  return a >> b;
  //@dump-sem-ir-end
}

fn TestAssign(a: C*, b: C) {
  //@dump-sem-ir-begin
  *a >>= b;
  //@dump-sem-ir-end
}

class D {};

impl D as Core.RightShift {
  fn Op(unused self: D, unused other: D) -> D {
    return {};
  }
}
impl D as Core.RightShiftAssign {
  fn Op(unused ref self: D, unused other: D) {}
}

fn TestNamedConstraintOp(a: D, b: D) -> D {
  //@dump-sem-ir-begin
  return a >> b;
  //@dump-sem-ir-end
}

fn TestNamedConstraintAssign(a: D*, b: D) {
  //@dump-sem-ir-begin
  *a >>= b;
  //@dump-sem-ir-end
}

fn TestGenericOp[T: Core.RightShift](a: T, b: T) -> T {
  //@dump-sem-ir-begin
  return a >> b;
  //@dump-sem-ir-end
}

fn TestGenericAssign[T: Core.RightShiftAssign](a: T*, b: T) {
  //@dump-sem-ir-begin
  *a >>= b;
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

// CHECK:STDOUT: --- right_shift.carbon = $right_shift
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %C: type = class_type @C [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %complete_type.357: <witness> = complete_type_witness %empty_struct_type [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %Other: type = symbolic_binding Other, 0 [symbolic]
// CHECK:STDOUT:   %RightShiftWith.type.932: type = facet_type <@RightShiftWith, @RightShiftWith(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.95b: %RightShiftWith.type.932 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %RightShiftWith.assoc_type.377: type = assoc_entity_type @RightShiftWith, @RightShiftWith(%Other) [symbolic]
// CHECK:STDOUT:   %assoc1.8a3: %RightShiftWith.assoc_type.377 = assoc_entity element1, imports.%Core.Op.26f [symbolic]
// CHECK:STDOUT:   %RightShiftWith.WithSelf.Op.type.d09: type = fn_type @RightShiftWith.WithSelf.Op, @RightShiftWith.WithSelf(%Other, %Self.95b) [symbolic]
// CHECK:STDOUT:   %RightShiftWith.WithSelf.Op.5ce: %RightShiftWith.WithSelf.Op.type.d09 = struct_value () [symbolic]
// CHECK:STDOUT:   %RightShiftWith.type.8b1: type = facet_type <@RightShiftWith, @RightShiftWith(%C)> [concrete]
// CHECK:STDOUT:   %RightShiftWith.assoc_type.a32: type = assoc_entity_type @RightShiftWith, @RightShiftWith(%C) [concrete]
// CHECK:STDOUT:   %assoc1.a97: %RightShiftWith.assoc_type.a32 = assoc_entity element1, imports.%Core.Op.26f [concrete]
// CHECK:STDOUT:   %RightShiftWith.impl_witness.68d: <witness> = impl_witness @C.as.RightShiftWith.impl.%RightShiftWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %pattern_type.4a7: type = pattern_type %C [concrete]
// CHECK:STDOUT:   %.79c3: Core.Form = init_form %C [concrete]
// CHECK:STDOUT:   %return.param_patt.415: %pattern_type.4a7 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.340: %pattern_type.4a7 = return_slot_pattern %return.param_patt.415, %C [concrete]
// CHECK:STDOUT:   %C.as.RightShiftWith.impl.Op.type: type = fn_type @C.as.RightShiftWith.impl.Op [concrete]
// CHECK:STDOUT:   %C.as.RightShiftWith.impl.Op: %C.as.RightShiftWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %RightShiftWith.facet.3d2: %RightShiftWith.type.8b1 = facet_value %C, (%RightShiftWith.impl_witness.68d) [concrete]
// CHECK:STDOUT:   %RightShiftWith.WithSelf.Op.type.290: type = fn_type @RightShiftWith.WithSelf.Op, @RightShiftWith.WithSelf(%C, %RightShiftWith.facet.3d2) [concrete]
// CHECK:STDOUT:   %RightShiftAssignWith.type.0d8: type = facet_type <@RightShiftAssignWith, @RightShiftAssignWith(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.74e: %RightShiftAssignWith.type.0d8 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %RightShiftAssignWith.assoc_type.573: type = assoc_entity_type @RightShiftAssignWith, @RightShiftAssignWith(%Other) [symbolic]
// CHECK:STDOUT:   %assoc0.55e: %RightShiftAssignWith.assoc_type.573 = assoc_entity element0, imports.%Core.Op.e7a [symbolic]
// CHECK:STDOUT:   %RightShiftAssignWith.WithSelf.Op.type.ec9: type = fn_type @RightShiftAssignWith.WithSelf.Op, @RightShiftAssignWith.WithSelf(%Other, %Self.74e) [symbolic]
// CHECK:STDOUT:   %RightShiftAssignWith.WithSelf.Op.8a5: %RightShiftAssignWith.WithSelf.Op.type.ec9 = struct_value () [symbolic]
// CHECK:STDOUT:   %RightShiftAssignWith.type.dee: type = facet_type <@RightShiftAssignWith, @RightShiftAssignWith(%C)> [concrete]
// CHECK:STDOUT:   %RightShiftAssignWith.impl_witness.8ce: <witness> = impl_witness @C.as.RightShiftAssignWith.impl.%RightShiftAssignWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %RightShiftAssignWith.assoc_type.407: type = assoc_entity_type @RightShiftAssignWith, @RightShiftAssignWith(%C) [concrete]
// CHECK:STDOUT:   %assoc0.74a: %RightShiftAssignWith.assoc_type.407 = assoc_entity element0, imports.%Core.Op.e7a [concrete]
// CHECK:STDOUT:   %C.as.RightShiftAssignWith.impl.Op.type: type = fn_type @C.as.RightShiftAssignWith.impl.Op [concrete]
// CHECK:STDOUT:   %C.as.RightShiftAssignWith.impl.Op: %C.as.RightShiftAssignWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %RightShiftAssignWith.facet.3ac: %RightShiftAssignWith.type.dee = facet_value %C, (%RightShiftAssignWith.impl_witness.8ce) [concrete]
// CHECK:STDOUT:   %RightShiftAssignWith.WithSelf.Op.type.072: type = fn_type @RightShiftAssignWith.WithSelf.Op, @RightShiftAssignWith.WithSelf(%C, %RightShiftAssignWith.facet.3ac) [concrete]
// CHECK:STDOUT:   %a.param_patt.2a5: %pattern_type.4a7 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.a30: %pattern_type.4a7 = wrapper_binding_pattern a, %a.param_patt.2a5 [concrete]
// CHECK:STDOUT:   %b.param_patt.45f: %pattern_type.4a7 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.562: %pattern_type.4a7 = wrapper_binding_pattern b, %b.param_patt.45f [concrete]
// CHECK:STDOUT:   %.694: type = fn_type_with_self_type %RightShiftWith.WithSelf.Op.type.290, %RightShiftWith.facet.3d2 [concrete]
// CHECK:STDOUT:   %ptr.00e: type = ptr_type %C [concrete]
// CHECK:STDOUT:   %pattern_type.842: type = pattern_type %ptr.00e [concrete]
// CHECK:STDOUT:   %a.param_patt.4fa: %pattern_type.842 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.eba: %pattern_type.842 = wrapper_binding_pattern a, %a.param_patt.4fa [concrete]
// CHECK:STDOUT:   %.366: type = fn_type_with_self_type %RightShiftAssignWith.WithSelf.Op.type.072, %RightShiftAssignWith.facet.3ac [concrete]
// CHECK:STDOUT:   %D: type = class_type @D [concrete]
// CHECK:STDOUT:   %RightShift.type: type = facet_type <@RightShift> [concrete]
// CHECK:STDOUT:   %RightShiftWith.impl_witness.fcf: <witness> = impl_witness @D.as.RightShiftWith.impl.%RightShiftWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %pattern_type.331b: type = pattern_type %D [concrete]
// CHECK:STDOUT:   %.84d: Core.Form = init_form %D [concrete]
// CHECK:STDOUT:   %return.param_patt.835: %pattern_type.331b = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.5ef: %pattern_type.331b = return_slot_pattern %return.param_patt.835, %D [concrete]
// CHECK:STDOUT:   %D.as.RightShiftWith.impl.Op.type: type = fn_type @D.as.RightShiftWith.impl.Op [concrete]
// CHECK:STDOUT:   %D.as.RightShiftWith.impl.Op: %D.as.RightShiftWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %RightShiftWith.type.91a: type = facet_type <@RightShiftWith, @RightShiftWith(%D)> [concrete]
// CHECK:STDOUT:   %RightShiftWith.facet.801: %RightShiftWith.type.91a = facet_value %D, (%RightShiftWith.impl_witness.fcf) [concrete]
// CHECK:STDOUT:   %RightShiftWith.assoc_type.080: type = assoc_entity_type @RightShiftWith, @RightShiftWith(%D) [concrete]
// CHECK:STDOUT:   %RightShiftWith.WithSelf.Op.type.3ec: type = fn_type @RightShiftWith.WithSelf.Op, @RightShiftWith.WithSelf(%D, %RightShiftWith.facet.801) [concrete]
// CHECK:STDOUT:   %assoc1.9ac: %RightShiftWith.assoc_type.080 = assoc_entity element1, imports.%Core.Op.26f [concrete]
// CHECK:STDOUT:   %RightShiftAssign.type: type = facet_type <@RightShiftAssign> [concrete]
// CHECK:STDOUT:   %RightShiftAssignWith.impl_witness.14a: <witness> = impl_witness @D.as.RightShiftAssignWith.impl.%RightShiftAssignWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %D.as.RightShiftAssignWith.impl.Op.type: type = fn_type @D.as.RightShiftAssignWith.impl.Op [concrete]
// CHECK:STDOUT:   %D.as.RightShiftAssignWith.impl.Op: %D.as.RightShiftAssignWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %RightShiftAssignWith.type.7b9: type = facet_type <@RightShiftAssignWith, @RightShiftAssignWith(%D)> [concrete]
// CHECK:STDOUT:   %RightShiftAssignWith.facet.cd8: %RightShiftAssignWith.type.7b9 = facet_value %D, (%RightShiftAssignWith.impl_witness.14a) [concrete]
// CHECK:STDOUT:   %RightShiftAssignWith.WithSelf.Op.type.c8c: type = fn_type @RightShiftAssignWith.WithSelf.Op, @RightShiftAssignWith.WithSelf(%D, %RightShiftAssignWith.facet.cd8) [concrete]
// CHECK:STDOUT:   %RightShiftAssignWith.assoc_type.845: type = assoc_entity_type @RightShiftAssignWith, @RightShiftAssignWith(%D) [concrete]
// CHECK:STDOUT:   %assoc0.645: %RightShiftAssignWith.assoc_type.845 = assoc_entity element0, imports.%Core.Op.e7a [concrete]
// CHECK:STDOUT:   %a.param_patt.d0e: %pattern_type.331b = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.ec5: %pattern_type.331b = wrapper_binding_pattern a, %a.param_patt.d0e [concrete]
// CHECK:STDOUT:   %b.param_patt.110: %pattern_type.331b = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.14c: %pattern_type.331b = wrapper_binding_pattern b, %b.param_patt.110 [concrete]
// CHECK:STDOUT:   %.e47: type = fn_type_with_self_type %RightShiftWith.WithSelf.Op.type.3ec, %RightShiftWith.facet.801 [concrete]
// CHECK:STDOUT:   %ptr.4a5: type = ptr_type %D [concrete]
// CHECK:STDOUT:   %pattern_type.ceb: type = pattern_type %ptr.4a5 [concrete]
// CHECK:STDOUT:   %a.param_patt.609: %pattern_type.ceb = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.fac: %pattern_type.ceb = wrapper_binding_pattern a, %a.param_patt.609 [concrete]
// CHECK:STDOUT:   %.36b: type = fn_type_with_self_type %RightShiftAssignWith.WithSelf.Op.type.c8c, %RightShiftAssignWith.facet.cd8 [concrete]
// CHECK:STDOUT:   %pattern_type.824: type = pattern_type %RightShift.type [concrete]
// CHECK:STDOUT:   %T.patt.c85: %pattern_type.824 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.38d: %RightShift.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.18f: type = facet_access_type %T.38d [symbolic]
// CHECK:STDOUT:   %pattern_type.3318: type = pattern_type %T.as_type.18f [symbolic]
// CHECK:STDOUT:   %a.param_patt.543: %pattern_type.3318 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %a.patt.4e5: %pattern_type.3318 = wrapper_binding_pattern a, %a.param_patt.543 [symbolic]
// CHECK:STDOUT:   %b.param_patt.d3f: %pattern_type.3318 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %b.patt.fe9: %pattern_type.3318 = wrapper_binding_pattern b, %b.param_patt.d3f [symbolic]
// CHECK:STDOUT:   %.cba: Core.Form = init_form %T.as_type.18f [symbolic]
// CHECK:STDOUT:   %return.param_patt.45e: %pattern_type.3318 = out_param_pattern [symbolic]
// CHECK:STDOUT:   %return.patt.a39: %pattern_type.3318 = return_slot_pattern %return.param_patt.45e, %T.as_type.18f [symbolic]
// CHECK:STDOUT:   %RightShiftWith.type.1c71c4.2: type = facet_type <@RightShiftWith, @RightShiftWith(%T.as_type.18f)> [symbolic]
// CHECK:STDOUT:   %RightShiftWith.assoc_type.71f916.2: type = assoc_entity_type @RightShiftWith, @RightShiftWith(%T.as_type.18f) [symbolic]
// CHECK:STDOUT:   %assoc1.645837.2: %RightShiftWith.assoc_type.71f916.2 = assoc_entity element1, imports.%Core.Op.26f [symbolic]
// CHECK:STDOUT:   %require_complete.9a5: <witness> = require_complete_type %RightShiftWith.type.1c71c4.2 [symbolic]
// CHECK:STDOUT:   %RightShiftWith.lookup_impl_witness.4c4: <witness> = lookup_impl_witness %T.38d, @RightShiftWith, @RightShiftWith(%T.as_type.18f) [symbolic]
// CHECK:STDOUT:   %RightShiftWith.facet.56d: %RightShiftWith.type.1c71c4.2 = facet_value %T.as_type.18f, (%RightShiftWith.lookup_impl_witness.4c4) [symbolic]
// CHECK:STDOUT:   %RightShiftWith.WithSelf.Op.type.680: type = fn_type @RightShiftWith.WithSelf.Op, @RightShiftWith.WithSelf(%T.as_type.18f, %RightShiftWith.facet.56d) [symbolic]
// CHECK:STDOUT:   %.c70: type = fn_type_with_self_type %RightShiftWith.WithSelf.Op.type.680, %RightShiftWith.facet.56d [symbolic]
// CHECK:STDOUT:   %impl.elem1.9e7: %.c70 = impl_witness_access %RightShiftWith.lookup_impl_witness.4c4, element1 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.547: <specific function> = specific_impl_function %impl.elem1.9e7, @RightShiftWith.WithSelf.Op(%T.as_type.18f, %RightShiftWith.facet.56d) [symbolic]
// CHECK:STDOUT:   %pattern_type.2bf: type = pattern_type %RightShiftAssign.type [concrete]
// CHECK:STDOUT:   %T.patt.2bf: %pattern_type.2bf = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.afc: %RightShiftAssign.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.a5e: type = facet_access_type %T.afc [symbolic]
// CHECK:STDOUT:   %ptr.74f: type = ptr_type %T.as_type.a5e [symbolic]
// CHECK:STDOUT:   %pattern_type.ca0: type = pattern_type %ptr.74f [symbolic]
// CHECK:STDOUT:   %a.param_patt.7bb: %pattern_type.ca0 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %a.patt.79b: %pattern_type.ca0 = wrapper_binding_pattern a, %a.param_patt.7bb [symbolic]
// CHECK:STDOUT:   %pattern_type.ee5: type = pattern_type %T.as_type.a5e [symbolic]
// CHECK:STDOUT:   %b.param_patt.58c: %pattern_type.ee5 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %b.patt.bca: %pattern_type.ee5 = wrapper_binding_pattern b, %b.param_patt.58c [symbolic]
// CHECK:STDOUT:   %RightShiftAssignWith.type.e50972.2: type = facet_type <@RightShiftAssignWith, @RightShiftAssignWith(%T.as_type.a5e)> [symbolic]
// CHECK:STDOUT:   %RightShiftAssignWith.assoc_type.3dfc49.2: type = assoc_entity_type @RightShiftAssignWith, @RightShiftAssignWith(%T.as_type.a5e) [symbolic]
// CHECK:STDOUT:   %assoc0.82c87d.2: %RightShiftAssignWith.assoc_type.3dfc49.2 = assoc_entity element0, imports.%Core.Op.e7a [symbolic]
// CHECK:STDOUT:   %require_complete.258802.2: <witness> = require_complete_type %RightShiftAssignWith.type.e50972.2 [symbolic]
// CHECK:STDOUT:   %RightShiftAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.afc, @RightShiftAssignWith, @RightShiftAssignWith(%T.as_type.a5e) [symbolic]
// CHECK:STDOUT:   %RightShiftAssignWith.facet.986: %RightShiftAssignWith.type.e50972.2 = facet_value %T.as_type.a5e, (%RightShiftAssignWith.lookup_impl_witness) [symbolic]
// CHECK:STDOUT:   %RightShiftAssignWith.WithSelf.Op.type.127: type = fn_type @RightShiftAssignWith.WithSelf.Op, @RightShiftAssignWith.WithSelf(%T.as_type.a5e, %RightShiftAssignWith.facet.986) [symbolic]
// CHECK:STDOUT:   %.3c1: type = fn_type_with_self_type %RightShiftAssignWith.WithSelf.Op.type.127, %RightShiftAssignWith.facet.986 [symbolic]
// CHECK:STDOUT:   %impl.elem0.5d3: %.3c1 = impl_witness_access %RightShiftAssignWith.lookup_impl_witness, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.fdb: <specific function> = specific_impl_function %impl.elem0.5d3, @RightShiftAssignWith.WithSelf.Op(%T.as_type.a5e, %RightShiftAssignWith.facet.986) [symbolic]
// CHECK:STDOUT:   %int_32: Core.IntLiteral = int_value 32 [concrete]
// CHECK:STDOUT:   %N: Core.IntLiteral = symbolic_binding N, 0 [symbolic]
// CHECK:STDOUT:   %Int.d4bbe0.1: type = class_type @Int, @Int(%N) [symbolic]
// CHECK:STDOUT:   %i32: type = class_type @Int, @Int(%int_32) [concrete]
// CHECK:STDOUT:   %pattern_type.d94: type = pattern_type %i32 [concrete]
// CHECK:STDOUT:   %ptr.a17: type = ptr_type %i32 [concrete]
// CHECK:STDOUT:   %pattern_type.7dc: type = pattern_type %ptr.a17 [concrete]
// CHECK:STDOUT:   %i32.builtin: type = int_type signed, %int_32 [concrete]
// CHECK:STDOUT:   %complete_type.f8a: <witness> = complete_type_witness %i32.builtin [concrete]
// CHECK:STDOUT:   %RightShift.facet.b61: %RightShift.type = facet_value %C, (%RightShiftWith.impl_witness.68d) [concrete]
// CHECK:STDOUT:   %RightShiftAssign.facet.cd4: %RightShiftAssign.type = facet_value %C, (%RightShiftAssignWith.impl_witness.8ce) [concrete]
// CHECK:STDOUT:   %RightShift.facet.992: %RightShift.type = facet_value %D, (%RightShiftWith.impl_witness.fcf) [concrete]
// CHECK:STDOUT:   %RightShiftAssign.facet.5c3: %RightShiftAssign.type = facet_value %D, (%RightShiftAssignWith.impl_witness.14a) [concrete]
// CHECK:STDOUT:   %Int.as.RightShiftWith.impl.Op.type.dd2: type = fn_type @Int.as.RightShiftWith.impl.Op.1, @Int.as.RightShiftWith.impl.f3a(%N) [symbolic]
// CHECK:STDOUT:   %Int.as.RightShiftWith.impl.Op.b81: %Int.as.RightShiftWith.impl.Op.type.dd2 = struct_value () [symbolic]
// CHECK:STDOUT:   %ImplicitAs.type.588eac.1: type = facet_type <@ImplicitAs, @ImplicitAs(%Int.d4bbe0.1)> [symbolic]
// CHECK:STDOUT:   %U.198: %ImplicitAs.type.588eac.1 = symbolic_binding U, 1 [symbolic]
// CHECK:STDOUT:   %RightShiftWith.type.a4a: type = facet_type <@RightShiftWith, @RightShiftWith(%i32)> [concrete]
// CHECK:STDOUT:   %RightShiftWith.impl_witness.29b: <witness> = impl_witness imports.%RightShiftWith.impl_witness_table.5a8, @Int.as.RightShiftWith.impl.f3a(%int_32) [concrete]
// CHECK:STDOUT:   %RightShiftWith.assoc_type.415: type = assoc_entity_type @RightShiftWith, @RightShiftWith(%i32) [concrete]
// CHECK:STDOUT:   %assoc1.053: %RightShiftWith.assoc_type.415 = assoc_entity element1, imports.%Core.Op.26f [concrete]
// CHECK:STDOUT:   %complete_type.de9: <witness> = complete_type_witness %RightShiftWith.type.a4a [concrete]
// CHECK:STDOUT:   %Int.as.RightShiftWith.impl.Op.type.3a1: type = fn_type @Int.as.RightShiftWith.impl.Op.1, @Int.as.RightShiftWith.impl.f3a(%int_32) [concrete]
// CHECK:STDOUT:   %Int.as.RightShiftWith.impl.Op.826: %Int.as.RightShiftWith.impl.Op.type.3a1 = struct_value () [concrete]
// CHECK:STDOUT:   %RightShift.facet.93e: %RightShift.type = facet_value %i32, (%RightShiftWith.impl_witness.29b) [concrete]
// CHECK:STDOUT:   %a.param_patt.076: %pattern_type.d94 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.96f: %pattern_type.d94 = wrapper_binding_pattern a, %a.param_patt.076 [concrete]
// CHECK:STDOUT:   %b.param_patt.1a2: %pattern_type.d94 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.3ca: %pattern_type.d94 = wrapper_binding_pattern b, %b.param_patt.1a2 [concrete]
// CHECK:STDOUT:   %.0b3: Core.Form = init_form %i32 [concrete]
// CHECK:STDOUT:   %return.param_patt.299: %pattern_type.d94 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.6fa: %pattern_type.d94 = return_slot_pattern %return.param_patt.299, %i32 [concrete]
// CHECK:STDOUT:   %Int.as.RightShiftAssignWith.impl.Op.type.5c4bff.1: type = fn_type @Int.as.RightShiftAssignWith.impl.Op.1, @Int.as.RightShiftAssignWith.impl(%N, %U.198) [symbolic]
// CHECK:STDOUT:   %Int.as.RightShiftAssignWith.impl.Op.17400a.1: %Int.as.RightShiftAssignWith.impl.Op.type.5c4bff.1 = struct_value () [symbolic]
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
// CHECK:STDOUT:   %RightShiftAssignWith.type.872: type = facet_type <@RightShiftAssignWith, @RightShiftAssignWith(%i32)> [concrete]
// CHECK:STDOUT:   %RightShiftAssignWith.impl_witness.83e: <witness> = impl_witness imports.%RightShiftAssignWith.impl_witness_table, @Int.as.RightShiftAssignWith.impl(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %RightShiftAssign.facet.0ff: %RightShiftAssign.type = facet_value %i32, (%RightShiftAssignWith.impl_witness.83e) [concrete]
// CHECK:STDOUT:   %a.param_patt.977: %pattern_type.7dc = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.b70: %pattern_type.7dc = wrapper_binding_pattern a, %a.param_patt.977 [concrete]
// CHECK:STDOUT:   %complete_type.41f: <witness> = complete_type_witness %RightShiftWith.type.8b1 [concrete]
// CHECK:STDOUT:   %complete_type.a56: <witness> = complete_type_witness %ptr.00e [concrete]
// CHECK:STDOUT:   %complete_type.047: <witness> = complete_type_witness %RightShiftAssignWith.type.dee [concrete]
// CHECK:STDOUT:   %complete_type.023: <witness> = complete_type_witness %RightShiftWith.type.91a [concrete]
// CHECK:STDOUT:   %complete_type.320: <witness> = complete_type_witness %ptr.4a5 [concrete]
// CHECK:STDOUT:   %complete_type.8e5: <witness> = complete_type_witness %RightShiftAssignWith.type.7b9 [concrete]
// CHECK:STDOUT:   %RightShiftWith.facet.1bc: %RightShiftWith.type.a4a = facet_value %i32, (%RightShiftWith.impl_witness.29b) [concrete]
// CHECK:STDOUT:   %RightShiftWith.WithSelf.Op.type.d3a: type = fn_type @RightShiftWith.WithSelf.Op, @RightShiftWith.WithSelf(%i32, %RightShiftWith.facet.1bc) [concrete]
// CHECK:STDOUT:   %.4a0: type = fn_type_with_self_type %RightShiftWith.WithSelf.Op.type.d3a, %RightShiftWith.facet.1bc [concrete]
// CHECK:STDOUT:   %Int.as.RightShiftWith.impl.Op.specific_fn.546: <specific function> = specific_function %Int.as.RightShiftWith.impl.Op.826, @Int.as.RightShiftWith.impl.Op.1(%int_32) [concrete]
// CHECK:STDOUT:   %complete_type.1b1: <witness> = complete_type_witness %ptr.a17 [concrete]
// CHECK:STDOUT:   %RightShiftAssignWith.assoc_type.0da: type = assoc_entity_type @RightShiftAssignWith, @RightShiftAssignWith(%i32) [concrete]
// CHECK:STDOUT:   %assoc0.9ab: %RightShiftAssignWith.assoc_type.0da = assoc_entity element0, imports.%Core.Op.e7a [concrete]
// CHECK:STDOUT:   %complete_type.fce: <witness> = complete_type_witness %RightShiftAssignWith.type.872 [concrete]
// CHECK:STDOUT:   %RightShiftAssignWith.facet.134: %RightShiftAssignWith.type.872 = facet_value %i32, (%RightShiftAssignWith.impl_witness.83e) [concrete]
// CHECK:STDOUT:   %RightShiftAssignWith.WithSelf.Op.type.c7d: type = fn_type @RightShiftAssignWith.WithSelf.Op, @RightShiftAssignWith.WithSelf(%i32, %RightShiftAssignWith.facet.134) [concrete]
// CHECK:STDOUT:   %.8f7: type = fn_type_with_self_type %RightShiftAssignWith.WithSelf.Op.type.c7d, %RightShiftAssignWith.facet.134 [concrete]
// CHECK:STDOUT:   %Int.as.RightShiftAssignWith.impl.Op.type.a93644.2: type = fn_type @Int.as.RightShiftAssignWith.impl.Op.1, @Int.as.RightShiftAssignWith.impl(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %Int.as.RightShiftAssignWith.impl.Op.c4893c.2: %Int.as.RightShiftAssignWith.impl.Op.type.a93644.2 = struct_value () [concrete]
// CHECK:STDOUT:   %Int.as.RightShiftAssignWith.impl.Op.specific_fn.ccb72b.1: <specific function> = specific_function %Int.as.RightShiftAssignWith.impl.Op.c4893c.2, @Int.as.RightShiftAssignWith.impl.Op.1(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core.import_ref.785: @RightShiftWith.WithSelf.%RightShiftWith.assoc_type (%RightShiftWith.assoc_type.377) = import_ref Core//prelude/operators/bitwise, loc{{\d+_\d+}}, loaded [symbolic = @RightShiftWith.WithSelf.%assoc1 (constants.%assoc1.8a3)]
// CHECK:STDOUT:   %Core.Op.26f: @RightShiftWith.WithSelf.%RightShiftWith.WithSelf.Op.type (%RightShiftWith.WithSelf.Op.type.d09) = import_ref Core//prelude/operators/bitwise, Op, loaded [symbolic = @RightShiftWith.WithSelf.%RightShiftWith.WithSelf.Op (constants.%RightShiftWith.WithSelf.Op.5ce)]
// CHECK:STDOUT:   %Core.import_ref.3c9: @RightShiftAssignWith.WithSelf.%RightShiftAssignWith.assoc_type (%RightShiftAssignWith.assoc_type.573) = import_ref Core//prelude/operators/bitwise, loc{{\d+_\d+}}, loaded [symbolic = @RightShiftAssignWith.WithSelf.%assoc0 (constants.%assoc0.55e)]
// CHECK:STDOUT:   %Core.Op.e7a: @RightShiftAssignWith.WithSelf.%RightShiftAssignWith.WithSelf.Op.type (%RightShiftAssignWith.WithSelf.Op.type.ec9) = import_ref Core//prelude/operators/bitwise, Op, loaded [symbolic = @RightShiftAssignWith.WithSelf.%RightShiftAssignWith.WithSelf.Op (constants.%RightShiftAssignWith.WithSelf.Op.8a5)]
// CHECK:STDOUT:   %Core.import_ref.ebd: type = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.RightShiftWith.impl.f3a.%Int (constants.%Int.d4bbe0.1)]
// CHECK:STDOUT:   %Core.import_ref.a53: @Int.as.RightShiftWith.impl.f3a.%Int.as.RightShiftWith.impl.Op.type (%Int.as.RightShiftWith.impl.Op.type.dd2) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.RightShiftWith.impl.f3a.%Int.as.RightShiftWith.impl.Op (constants.%Int.as.RightShiftWith.impl.Op.b81)]
// CHECK:STDOUT:   %RightShiftWith.impl_witness_table.5a8 = impl_witness_table (%Core.import_ref.ebd, %Core.import_ref.a53), @Int.as.RightShiftWith.impl.f3a [concrete]
// CHECK:STDOUT:   %Core.import_ref.fa8: @Int.as.RightShiftAssignWith.impl.%Int.as.RightShiftAssignWith.impl.Op.type.2 (%Int.as.RightShiftAssignWith.impl.Op.type.5c4bff.1) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.RightShiftAssignWith.impl.%Int.as.RightShiftAssignWith.impl.Op.2 (constants.%Int.as.RightShiftAssignWith.impl.Op.17400a.1)]
// CHECK:STDOUT:   %RightShiftAssignWith.impl_witness_table = impl_witness_table (%Core.import_ref.fa8), @Int.as.RightShiftAssignWith.impl [concrete]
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
// CHECK:STDOUT:   %impl.elem1: %.694 = impl_witness_access constants.%RightShiftWith.impl_witness.68d, element1 [concrete = constants.%C.as.RightShiftWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %a.ref, %impl.elem1
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %C.as.RightShiftWith.impl.Op.call: init %C to %.loc28_26.1 = call %bound_method(%a.ref, %b.ref)
// CHECK:STDOUT:   return %C.as.RightShiftWith.impl.Op.call to %return.param
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestAssign(%a.param: %ptr.00e, %b.param: %C) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.ref: %ptr.00e = name_ref a, %a
// CHECK:STDOUT:   %.loc36: ref %C = deref %a.ref
// CHECK:STDOUT:   %b.ref: %C = name_ref b, %b
// CHECK:STDOUT:   %impl.elem0: %.366 = impl_witness_access constants.%RightShiftAssignWith.impl_witness.8ce, element0 [concrete = constants.%C.as.RightShiftAssignWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %.loc36, %impl.elem0
// CHECK:STDOUT:   %C.as.RightShiftAssignWith.impl.Op.call: init %empty_tuple.type = call %bound_method(%.loc36, %b.ref)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestNamedConstraintOp(%a.param: %D, %b.param: %D) -> out %return.param: %D {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.ref: %D = name_ref a, %a
// CHECK:STDOUT:   %b.ref: %D = name_ref b, %b
// CHECK:STDOUT:   %impl.elem1: %.e47 = impl_witness_access constants.%RightShiftWith.impl_witness.fcf, element1 [concrete = constants.%D.as.RightShiftWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %a.ref, %impl.elem1
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %D.as.RightShiftWith.impl.Op.call: init %D to %.loc51_41.1 = call %bound_method(%a.ref, %b.ref)
// CHECK:STDOUT:   return %D.as.RightShiftWith.impl.Op.call to %return.param
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestNamedConstraintAssign(%a.param: %ptr.4a5, %b.param: %D) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.ref: %ptr.4a5 = name_ref a, %a
// CHECK:STDOUT:   %.loc59: ref %D = deref %a.ref
// CHECK:STDOUT:   %b.ref: %D = name_ref b, %b
// CHECK:STDOUT:   %impl.elem0: %.36b = impl_witness_access constants.%RightShiftAssignWith.impl_witness.14a, element0 [concrete = constants.%D.as.RightShiftAssignWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %.loc59, %impl.elem0
// CHECK:STDOUT:   %D.as.RightShiftAssignWith.impl.Op.call: init %empty_tuple.type = call %bound_method(%.loc59, %b.ref)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestGenericOp(%T.loc63_19.2: %RightShift.type) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %RightShiftWith.type.loc65_12.2: type = facet_type <@RightShiftWith, @RightShiftWith(%T.as_type.loc63_41.1)> [symbolic = %RightShiftWith.type.loc65_12.2 (constants.%RightShiftWith.type.1c71c4.2)]
// CHECK:STDOUT:   %require_complete.loc65: <witness> = require_complete_type %RightShiftWith.type.loc65_12.2 [symbolic = %require_complete.loc65 (constants.%require_complete.9a5)]
// CHECK:STDOUT:   %RightShiftWith.assoc_type: type = assoc_entity_type @RightShiftWith, @RightShiftWith(%T.as_type.loc63_41.1) [symbolic = %RightShiftWith.assoc_type (constants.%RightShiftWith.assoc_type.71f916.2)]
// CHECK:STDOUT:   %assoc1: @TestGenericOp.%RightShiftWith.assoc_type (%RightShiftWith.assoc_type.71f916.2) = assoc_entity element1, imports.%Core.Op.26f [symbolic = %assoc1 (constants.%assoc1.645837.2)]
// CHECK:STDOUT:   %RightShiftWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc63_19.1, @RightShiftWith, @RightShiftWith(%T.as_type.loc63_41.1) [symbolic = %RightShiftWith.lookup_impl_witness (constants.%RightShiftWith.lookup_impl_witness.4c4)]
// CHECK:STDOUT:   %RightShiftWith.facet: @TestGenericOp.%RightShiftWith.type.loc65_12.2 (%RightShiftWith.type.1c71c4.2) = facet_value %T.as_type.loc63_41.1, (%RightShiftWith.lookup_impl_witness) [symbolic = %RightShiftWith.facet (constants.%RightShiftWith.facet.56d)]
// CHECK:STDOUT:   %RightShiftWith.WithSelf.Op.type: type = fn_type @RightShiftWith.WithSelf.Op, @RightShiftWith.WithSelf(%T.as_type.loc63_41.1, %RightShiftWith.facet) [symbolic = %RightShiftWith.WithSelf.Op.type (constants.%RightShiftWith.WithSelf.Op.type.680)]
// CHECK:STDOUT:   %.loc65_12.2: type = fn_type_with_self_type %RightShiftWith.WithSelf.Op.type, %RightShiftWith.facet [symbolic = %.loc65_12.2 (constants.%.c70)]
// CHECK:STDOUT:   %impl.elem1.loc65_12.2: @TestGenericOp.%.loc65_12.2 (%.c70) = impl_witness_access %RightShiftWith.lookup_impl_witness, element1 [symbolic = %impl.elem1.loc65_12.2 (constants.%impl.elem1.9e7)]
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2: <specific function> = specific_impl_function %impl.elem1.loc65_12.2, @RightShiftWith.WithSelf.Op(%T.as_type.loc63_41.1, %RightShiftWith.facet) [symbolic = %specific_impl_fn.loc65_12.2 (constants.%specific_impl_fn.547)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%a.param: @TestGenericOp.%T.as_type.loc63_41.1 (%T.as_type.18f), %b.param: @TestGenericOp.%T.as_type.loc63_41.1 (%T.as_type.18f)) -> out %return.param: @TestGenericOp.%T.as_type.loc63_41.1 (%T.as_type.18f) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %a.ref: @TestGenericOp.%T.as_type.loc63_41.1 (%T.as_type.18f) = name_ref a, %a
// CHECK:STDOUT:     %b.ref: @TestGenericOp.%T.as_type.loc63_41.1 (%T.as_type.18f) = name_ref b, %b
// CHECK:STDOUT:     %RightShiftWith.type.loc65_12.1: type = facet_type <@RightShiftWith, @RightShiftWith(constants.%T.as_type.18f)> [symbolic = %RightShiftWith.type.loc65_12.2 (constants.%RightShiftWith.type.1c71c4.2)]
// CHECK:STDOUT:     %.loc65_12.1: @TestGenericOp.%RightShiftWith.assoc_type (%RightShiftWith.assoc_type.71f916.2) = specific_constant imports.%Core.import_ref.785, @RightShiftWith.WithSelf(constants.%T.as_type.18f, constants.%Self.95b) [symbolic = %assoc1 (constants.%assoc1.645837.2)]
// CHECK:STDOUT:     %Op.ref: @TestGenericOp.%RightShiftWith.assoc_type (%RightShiftWith.assoc_type.71f916.2) = name_ref Op, %.loc65_12.1 [symbolic = %assoc1 (constants.%assoc1.645837.2)]
// CHECK:STDOUT:     %impl.elem1.loc65_12.1: @TestGenericOp.%.loc65_12.2 (%.c70) = impl_witness_access constants.%RightShiftWith.lookup_impl_witness.4c4, element1 [symbolic = %impl.elem1.loc65_12.2 (constants.%impl.elem1.9e7)]
// CHECK:STDOUT:     %bound_method.loc65_12.1: <bound method> = bound_method %a.ref, %impl.elem1.loc65_12.1
// CHECK:STDOUT:     %specific_impl_fn.loc65_12.1: <specific function> = specific_impl_function %impl.elem1.loc65_12.1, @RightShiftWith.WithSelf.Op(constants.%T.as_type.18f, constants.%RightShiftWith.facet.56d) [symbolic = %specific_impl_fn.loc65_12.2 (constants.%specific_impl_fn.547)]
// CHECK:STDOUT:     %bound_method.loc65_12.2: <bound method> = bound_method %a.ref, %specific_impl_fn.loc65_12.1
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %RightShiftWith.WithSelf.Op.call: init @TestGenericOp.%T.as_type.loc63_41.1 (%T.as_type.18f) to %.loc63_53.1 = call %bound_method.loc65_12.2(%a.ref, %b.ref)
// CHECK:STDOUT:     return %RightShiftWith.WithSelf.Op.call to %return.param
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestGenericAssign(%T.loc69_23.2: %RightShiftAssign.type) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %RightShiftAssignWith.type.loc71_6.2: type = facet_type <@RightShiftAssignWith, @RightShiftAssignWith(%T.as_type.loc69_52.1)> [symbolic = %RightShiftAssignWith.type.loc71_6.2 (constants.%RightShiftAssignWith.type.e50972.2)]
// CHECK:STDOUT:   %require_complete.loc71: <witness> = require_complete_type %RightShiftAssignWith.type.loc71_6.2 [symbolic = %require_complete.loc71 (constants.%require_complete.258802.2)]
// CHECK:STDOUT:   %RightShiftAssignWith.assoc_type: type = assoc_entity_type @RightShiftAssignWith, @RightShiftAssignWith(%T.as_type.loc69_52.1) [symbolic = %RightShiftAssignWith.assoc_type (constants.%RightShiftAssignWith.assoc_type.3dfc49.2)]
// CHECK:STDOUT:   %assoc0: @TestGenericAssign.%RightShiftAssignWith.assoc_type (%RightShiftAssignWith.assoc_type.3dfc49.2) = assoc_entity element0, imports.%Core.Op.e7a [symbolic = %assoc0 (constants.%assoc0.82c87d.2)]
// CHECK:STDOUT:   %RightShiftAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc69_23.1, @RightShiftAssignWith, @RightShiftAssignWith(%T.as_type.loc69_52.1) [symbolic = %RightShiftAssignWith.lookup_impl_witness (constants.%RightShiftAssignWith.lookup_impl_witness)]
// CHECK:STDOUT:   %RightShiftAssignWith.facet: @TestGenericAssign.%RightShiftAssignWith.type.loc71_6.2 (%RightShiftAssignWith.type.e50972.2) = facet_value %T.as_type.loc69_52.1, (%RightShiftAssignWith.lookup_impl_witness) [symbolic = %RightShiftAssignWith.facet (constants.%RightShiftAssignWith.facet.986)]
// CHECK:STDOUT:   %RightShiftAssignWith.WithSelf.Op.type: type = fn_type @RightShiftAssignWith.WithSelf.Op, @RightShiftAssignWith.WithSelf(%T.as_type.loc69_52.1, %RightShiftAssignWith.facet) [symbolic = %RightShiftAssignWith.WithSelf.Op.type (constants.%RightShiftAssignWith.WithSelf.Op.type.127)]
// CHECK:STDOUT:   %.loc71_6.2: type = fn_type_with_self_type %RightShiftAssignWith.WithSelf.Op.type, %RightShiftAssignWith.facet [symbolic = %.loc71_6.2 (constants.%.3c1)]
// CHECK:STDOUT:   %impl.elem0.loc71_6.2: @TestGenericAssign.%.loc71_6.2 (%.3c1) = impl_witness_access %RightShiftAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc71_6.2 (constants.%impl.elem0.5d3)]
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2: <specific function> = specific_impl_function %impl.elem0.loc71_6.2, @RightShiftAssignWith.WithSelf.Op(%T.as_type.loc69_52.1, %RightShiftAssignWith.facet) [symbolic = %specific_impl_fn.loc71_6.2 (constants.%specific_impl_fn.fdb)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%a.param: @TestGenericAssign.%ptr.loc69_52.1 (%ptr.74f), %b.param: @TestGenericAssign.%T.as_type.loc69_52.1 (%T.as_type.a5e)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %a.ref: @TestGenericAssign.%ptr.loc69_52.1 (%ptr.74f) = name_ref a, %a
// CHECK:STDOUT:     %.loc71_3: ref @TestGenericAssign.%T.as_type.loc69_52.1 (%T.as_type.a5e) = deref %a.ref
// CHECK:STDOUT:     %b.ref: @TestGenericAssign.%T.as_type.loc69_52.1 (%T.as_type.a5e) = name_ref b, %b
// CHECK:STDOUT:     %RightShiftAssignWith.type.loc71_6.1: type = facet_type <@RightShiftAssignWith, @RightShiftAssignWith(constants.%T.as_type.a5e)> [symbolic = %RightShiftAssignWith.type.loc71_6.2 (constants.%RightShiftAssignWith.type.e50972.2)]
// CHECK:STDOUT:     %.loc71_6.1: @TestGenericAssign.%RightShiftAssignWith.assoc_type (%RightShiftAssignWith.assoc_type.3dfc49.2) = specific_constant imports.%Core.import_ref.3c9, @RightShiftAssignWith.WithSelf(constants.%T.as_type.a5e, constants.%Self.74e) [symbolic = %assoc0 (constants.%assoc0.82c87d.2)]
// CHECK:STDOUT:     %Op.ref: @TestGenericAssign.%RightShiftAssignWith.assoc_type (%RightShiftAssignWith.assoc_type.3dfc49.2) = name_ref Op, %.loc71_6.1 [symbolic = %assoc0 (constants.%assoc0.82c87d.2)]
// CHECK:STDOUT:     %impl.elem0.loc71_6.1: @TestGenericAssign.%.loc71_6.2 (%.3c1) = impl_witness_access constants.%RightShiftAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc71_6.2 (constants.%impl.elem0.5d3)]
// CHECK:STDOUT:     %bound_method.loc71_6.1: <bound method> = bound_method %.loc71_3, %impl.elem0.loc71_6.1
// CHECK:STDOUT:     %specific_impl_fn.loc71_6.1: <specific function> = specific_impl_function %impl.elem0.loc71_6.1, @RightShiftAssignWith.WithSelf.Op(constants.%T.as_type.a5e, constants.%RightShiftAssignWith.facet.986) [symbolic = %specific_impl_fn.loc71_6.2 (constants.%specific_impl_fn.fdb)]
// CHECK:STDOUT:     %bound_method.loc71_6.2: <bound method> = bound_method %.loc71_3, %specific_impl_fn.loc71_6.1
// CHECK:STDOUT:     %RightShiftAssignWith.WithSelf.Op.call: init %empty_tuple.type = call %bound_method.loc71_6.2(%.loc71_3, %b.ref)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%T.38d) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.c85
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%T.38d
// CHECK:STDOUT:   %T.as_type.loc63_41.1 => constants.%T.as_type.18f
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.3318
// CHECK:STDOUT:   %a.param_patt.loc63_39.2 => constants.%a.param_patt.543
// CHECK:STDOUT:   %a.patt.loc63_39.2 => constants.%a.patt.4e5
// CHECK:STDOUT:   %b.param_patt.loc63_45.2 => constants.%b.param_patt.d3f
// CHECK:STDOUT:   %b.patt.loc63_45.2 => constants.%b.patt.fe9
// CHECK:STDOUT:   %.loc63_53.2 => constants.%.cba
// CHECK:STDOUT:   %return.param_patt.loc63_53.2 => constants.%return.param_patt.45e
// CHECK:STDOUT:   %return.patt.loc63_50.2 => constants.%return.patt.a39
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%T.afc) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.2bf
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%T.afc
// CHECK:STDOUT:   %T.as_type.loc69_52.1 => constants.%T.as_type.a5e
// CHECK:STDOUT:   %ptr.loc69_52.1 => constants.%ptr.74f
// CHECK:STDOUT:   %pattern_type.loc69_49 => constants.%pattern_type.ca0
// CHECK:STDOUT:   %a.param_patt.loc69_49.2 => constants.%a.param_patt.7bb
// CHECK:STDOUT:   %a.patt.loc69_49.2 => constants.%a.patt.79b
// CHECK:STDOUT:   %pattern_type.loc69_56 => constants.%pattern_type.ee5
// CHECK:STDOUT:   %b.param_patt.loc69_56.2 => constants.%b.param_patt.58c
// CHECK:STDOUT:   %b.patt.loc69_56.2 => constants.%b.patt.bca
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%RightShift.facet.b61) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.c85
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%RightShift.facet.b61
// CHECK:STDOUT:   %T.as_type.loc63_41.1 => constants.%C
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.4a7
// CHECK:STDOUT:   %a.param_patt.loc63_39.2 => constants.%a.param_patt.2a5
// CHECK:STDOUT:   %a.patt.loc63_39.2 => constants.%a.patt.a30
// CHECK:STDOUT:   %b.param_patt.loc63_45.2 => constants.%b.param_patt.45f
// CHECK:STDOUT:   %b.patt.loc63_45.2 => constants.%b.patt.562
// CHECK:STDOUT:   %.loc63_53.2 => constants.%.79c3
// CHECK:STDOUT:   %return.param_patt.loc63_53.2 => constants.%return.param_patt.415
// CHECK:STDOUT:   %return.patt.loc63_50.2 => constants.%return.patt.340
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc63 => constants.%complete_type.357
// CHECK:STDOUT:   %RightShiftWith.type.loc65_12.2 => constants.%RightShiftWith.type.8b1
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.41f
// CHECK:STDOUT:   %RightShiftWith.assoc_type => constants.%RightShiftWith.assoc_type.a32
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.a97
// CHECK:STDOUT:   %RightShiftWith.lookup_impl_witness => constants.%RightShiftWith.impl_witness.68d
// CHECK:STDOUT:   %RightShiftWith.facet => constants.%RightShiftWith.facet.3d2
// CHECK:STDOUT:   %RightShiftWith.WithSelf.Op.type => constants.%RightShiftWith.WithSelf.Op.type.290
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.694
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%C.as.RightShiftWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%C.as.RightShiftWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%RightShiftAssign.facet.cd4) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.2bf
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%RightShiftAssign.facet.cd4
// CHECK:STDOUT:   %T.as_type.loc69_52.1 => constants.%C
// CHECK:STDOUT:   %ptr.loc69_52.1 => constants.%ptr.00e
// CHECK:STDOUT:   %pattern_type.loc69_49 => constants.%pattern_type.842
// CHECK:STDOUT:   %a.param_patt.loc69_49.2 => constants.%a.param_patt.4fa
// CHECK:STDOUT:   %a.patt.loc69_49.2 => constants.%a.patt.eba
// CHECK:STDOUT:   %pattern_type.loc69_56 => constants.%pattern_type.4a7
// CHECK:STDOUT:   %b.param_patt.loc69_56.2 => constants.%b.param_patt.45f
// CHECK:STDOUT:   %b.patt.loc69_56.2 => constants.%b.patt.562
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc69_49 => constants.%complete_type.a56
// CHECK:STDOUT:   %require_complete.loc69_56 => constants.%complete_type.357
// CHECK:STDOUT:   %RightShiftAssignWith.type.loc71_6.2 => constants.%RightShiftAssignWith.type.dee
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.047
// CHECK:STDOUT:   %RightShiftAssignWith.assoc_type => constants.%RightShiftAssignWith.assoc_type.407
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.74a
// CHECK:STDOUT:   %RightShiftAssignWith.lookup_impl_witness => constants.%RightShiftAssignWith.impl_witness.8ce
// CHECK:STDOUT:   %RightShiftAssignWith.facet => constants.%RightShiftAssignWith.facet.3ac
// CHECK:STDOUT:   %RightShiftAssignWith.WithSelf.Op.type => constants.%RightShiftAssignWith.WithSelf.Op.type.072
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.366
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%C.as.RightShiftAssignWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%C.as.RightShiftAssignWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%RightShift.facet.992) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.c85
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%RightShift.facet.992
// CHECK:STDOUT:   %T.as_type.loc63_41.1 => constants.%D
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.331b
// CHECK:STDOUT:   %a.param_patt.loc63_39.2 => constants.%a.param_patt.d0e
// CHECK:STDOUT:   %a.patt.loc63_39.2 => constants.%a.patt.ec5
// CHECK:STDOUT:   %b.param_patt.loc63_45.2 => constants.%b.param_patt.110
// CHECK:STDOUT:   %b.patt.loc63_45.2 => constants.%b.patt.14c
// CHECK:STDOUT:   %.loc63_53.2 => constants.%.84d
// CHECK:STDOUT:   %return.param_patt.loc63_53.2 => constants.%return.param_patt.835
// CHECK:STDOUT:   %return.patt.loc63_50.2 => constants.%return.patt.5ef
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc63 => constants.%complete_type.357
// CHECK:STDOUT:   %RightShiftWith.type.loc65_12.2 => constants.%RightShiftWith.type.91a
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.023
// CHECK:STDOUT:   %RightShiftWith.assoc_type => constants.%RightShiftWith.assoc_type.080
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.9ac
// CHECK:STDOUT:   %RightShiftWith.lookup_impl_witness => constants.%RightShiftWith.impl_witness.fcf
// CHECK:STDOUT:   %RightShiftWith.facet => constants.%RightShiftWith.facet.801
// CHECK:STDOUT:   %RightShiftWith.WithSelf.Op.type => constants.%RightShiftWith.WithSelf.Op.type.3ec
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.e47
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%D.as.RightShiftWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%D.as.RightShiftWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%RightShiftAssign.facet.5c3) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.2bf
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%RightShiftAssign.facet.5c3
// CHECK:STDOUT:   %T.as_type.loc69_52.1 => constants.%D
// CHECK:STDOUT:   %ptr.loc69_52.1 => constants.%ptr.4a5
// CHECK:STDOUT:   %pattern_type.loc69_49 => constants.%pattern_type.ceb
// CHECK:STDOUT:   %a.param_patt.loc69_49.2 => constants.%a.param_patt.609
// CHECK:STDOUT:   %a.patt.loc69_49.2 => constants.%a.patt.fac
// CHECK:STDOUT:   %pattern_type.loc69_56 => constants.%pattern_type.331b
// CHECK:STDOUT:   %b.param_patt.loc69_56.2 => constants.%b.param_patt.110
// CHECK:STDOUT:   %b.patt.loc69_56.2 => constants.%b.patt.14c
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc69_49 => constants.%complete_type.320
// CHECK:STDOUT:   %require_complete.loc69_56 => constants.%complete_type.357
// CHECK:STDOUT:   %RightShiftAssignWith.type.loc71_6.2 => constants.%RightShiftAssignWith.type.7b9
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.8e5
// CHECK:STDOUT:   %RightShiftAssignWith.assoc_type => constants.%RightShiftAssignWith.assoc_type.845
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.645
// CHECK:STDOUT:   %RightShiftAssignWith.lookup_impl_witness => constants.%RightShiftAssignWith.impl_witness.14a
// CHECK:STDOUT:   %RightShiftAssignWith.facet => constants.%RightShiftAssignWith.facet.cd8
// CHECK:STDOUT:   %RightShiftAssignWith.WithSelf.Op.type => constants.%RightShiftAssignWith.WithSelf.Op.type.c8c
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.36b
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%D.as.RightShiftAssignWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%D.as.RightShiftAssignWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%RightShift.facet.93e) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.c85
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%RightShift.facet.93e
// CHECK:STDOUT:   %T.as_type.loc63_41.1 => constants.%i32
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.d94
// CHECK:STDOUT:   %a.param_patt.loc63_39.2 => constants.%a.param_patt.076
// CHECK:STDOUT:   %a.patt.loc63_39.2 => constants.%a.patt.96f
// CHECK:STDOUT:   %b.param_patt.loc63_45.2 => constants.%b.param_patt.1a2
// CHECK:STDOUT:   %b.patt.loc63_45.2 => constants.%b.patt.3ca
// CHECK:STDOUT:   %.loc63_53.2 => constants.%.0b3
// CHECK:STDOUT:   %return.param_patt.loc63_53.2 => constants.%return.param_patt.299
// CHECK:STDOUT:   %return.patt.loc63_50.2 => constants.%return.patt.6fa
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc63 => constants.%complete_type.f8a
// CHECK:STDOUT:   %RightShiftWith.type.loc65_12.2 => constants.%RightShiftWith.type.a4a
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.de9
// CHECK:STDOUT:   %RightShiftWith.assoc_type => constants.%RightShiftWith.assoc_type.415
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.053
// CHECK:STDOUT:   %RightShiftWith.lookup_impl_witness => constants.%RightShiftWith.impl_witness.29b
// CHECK:STDOUT:   %RightShiftWith.facet => constants.%RightShiftWith.facet.1bc
// CHECK:STDOUT:   %RightShiftWith.WithSelf.Op.type => constants.%RightShiftWith.WithSelf.Op.type.d3a
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.4a0
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%Int.as.RightShiftWith.impl.Op.826
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%Int.as.RightShiftWith.impl.Op.specific_fn.546
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%RightShiftAssign.facet.0ff) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.2bf
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%RightShiftAssign.facet.0ff
// CHECK:STDOUT:   %T.as_type.loc69_52.1 => constants.%i32
// CHECK:STDOUT:   %ptr.loc69_52.1 => constants.%ptr.a17
// CHECK:STDOUT:   %pattern_type.loc69_49 => constants.%pattern_type.7dc
// CHECK:STDOUT:   %a.param_patt.loc69_49.2 => constants.%a.param_patt.977
// CHECK:STDOUT:   %a.patt.loc69_49.2 => constants.%a.patt.b70
// CHECK:STDOUT:   %pattern_type.loc69_56 => constants.%pattern_type.d94
// CHECK:STDOUT:   %b.param_patt.loc69_56.2 => constants.%b.param_patt.1a2
// CHECK:STDOUT:   %b.patt.loc69_56.2 => constants.%b.patt.3ca
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc69_49 => constants.%complete_type.1b1
// CHECK:STDOUT:   %require_complete.loc69_56 => constants.%complete_type.f8a
// CHECK:STDOUT:   %RightShiftAssignWith.type.loc71_6.2 => constants.%RightShiftAssignWith.type.872
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.fce
// CHECK:STDOUT:   %RightShiftAssignWith.assoc_type => constants.%RightShiftAssignWith.assoc_type.0da
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.9ab
// CHECK:STDOUT:   %RightShiftAssignWith.lookup_impl_witness => constants.%RightShiftAssignWith.impl_witness.83e
// CHECK:STDOUT:   %RightShiftAssignWith.facet => constants.%RightShiftAssignWith.facet.134
// CHECK:STDOUT:   %RightShiftAssignWith.WithSelf.Op.type => constants.%RightShiftAssignWith.WithSelf.Op.type.c7d
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.8f7
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%Int.as.RightShiftAssignWith.impl.Op.c4893c.2
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%Int.as.RightShiftAssignWith.impl.Op.specific_fn.ccb72b.1
// CHECK:STDOUT: }
// CHECK:STDOUT:
