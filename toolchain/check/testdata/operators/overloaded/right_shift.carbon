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
// CHECK:STDOUT:   %RightShiftWith.type.969: type = facet_type <@RightShiftWith, @RightShiftWith(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.efb: %RightShiftWith.type.969 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %RightShiftWith.assoc_type.377: type = assoc_entity_type @RightShiftWith, @RightShiftWith(%Other) [symbolic]
// CHECK:STDOUT:   %RightShiftWith.WithSelf.Op.type.950: type = fn_type @RightShiftWith.WithSelf.Op, @RightShiftWith.WithSelf(%Other, %Self.efb) [symbolic]
// CHECK:STDOUT:   %RightShiftWith.WithSelf.Op.029: %RightShiftWith.WithSelf.Op.type.950 = struct_value () [symbolic]
// CHECK:STDOUT:   %RightShiftWith.type.a80: type = facet_type <@RightShiftWith, @RightShiftWith(%C)> [concrete]
// CHECK:STDOUT:   %RightShiftWith.assoc_type.a32: type = assoc_entity_type @RightShiftWith, @RightShiftWith(%C) [concrete]
// CHECK:STDOUT:   %assoc1.39d: %RightShiftWith.assoc_type.a32 = assoc_entity element1, imports.%Core.import_ref.a8b [concrete]
// CHECK:STDOUT:   %RightShiftWith.impl_witness.820: <witness> = impl_witness @C.as.RightShiftWith.impl.%RightShiftWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %pattern_type.4a7: type = pattern_type %C [concrete]
// CHECK:STDOUT:   %.79c: Core.Form = init_form %C [concrete]
// CHECK:STDOUT:   %return.param_patt.415: %pattern_type.4a7 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.340: %pattern_type.4a7 = return_slot_pattern %return.param_patt.415, %C [concrete]
// CHECK:STDOUT:   %C.as.RightShiftWith.impl.Op.type: type = fn_type @C.as.RightShiftWith.impl.Op [concrete]
// CHECK:STDOUT:   %C.as.RightShiftWith.impl.Op: %C.as.RightShiftWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %RightShiftWith.facet.4d9: %RightShiftWith.type.a80 = facet_value %C, (%RightShiftWith.impl_witness.820) [concrete]
// CHECK:STDOUT:   %RightShiftWith.WithSelf.Op.type.194: type = fn_type @RightShiftWith.WithSelf.Op, @RightShiftWith.WithSelf(%C, %RightShiftWith.facet.4d9) [concrete]
// CHECK:STDOUT:   %RightShiftAssignWith.type.252: type = facet_type <@RightShiftAssignWith, @RightShiftAssignWith(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.92d: %RightShiftAssignWith.type.252 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %RightShiftAssignWith.assoc_type.573: type = assoc_entity_type @RightShiftAssignWith, @RightShiftAssignWith(%Other) [symbolic]
// CHECK:STDOUT:   %RightShiftAssignWith.WithSelf.Op.type.709: type = fn_type @RightShiftAssignWith.WithSelf.Op, @RightShiftAssignWith.WithSelf(%Other, %Self.92d) [symbolic]
// CHECK:STDOUT:   %RightShiftAssignWith.WithSelf.Op.b19: %RightShiftAssignWith.WithSelf.Op.type.709 = struct_value () [symbolic]
// CHECK:STDOUT:   %RightShiftAssignWith.type.12a: type = facet_type <@RightShiftAssignWith, @RightShiftAssignWith(%C)> [concrete]
// CHECK:STDOUT:   %RightShiftAssignWith.impl_witness.29b: <witness> = impl_witness @C.as.RightShiftAssignWith.impl.%RightShiftAssignWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %RightShiftAssignWith.assoc_type.407: type = assoc_entity_type @RightShiftAssignWith, @RightShiftAssignWith(%C) [concrete]
// CHECK:STDOUT:   %assoc0.d71: %RightShiftAssignWith.assoc_type.407 = assoc_entity element0, imports.%Core.import_ref.5b6 [concrete]
// CHECK:STDOUT:   %C.as.RightShiftAssignWith.impl.Op.type: type = fn_type @C.as.RightShiftAssignWith.impl.Op [concrete]
// CHECK:STDOUT:   %C.as.RightShiftAssignWith.impl.Op: %C.as.RightShiftAssignWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %RightShiftAssignWith.facet.49e: %RightShiftAssignWith.type.12a = facet_value %C, (%RightShiftAssignWith.impl_witness.29b) [concrete]
// CHECK:STDOUT:   %RightShiftAssignWith.WithSelf.Op.type.c0f: type = fn_type @RightShiftAssignWith.WithSelf.Op, @RightShiftAssignWith.WithSelf(%C, %RightShiftAssignWith.facet.49e) [concrete]
// CHECK:STDOUT:   %a.param_patt.2a5: %pattern_type.4a7 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.a30: %pattern_type.4a7 = wrapper_binding_pattern a, %a.param_patt.2a5 [concrete]
// CHECK:STDOUT:   %b.param_patt.45f: %pattern_type.4a7 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.562: %pattern_type.4a7 = wrapper_binding_pattern b, %b.param_patt.45f [concrete]
// CHECK:STDOUT:   %assoc1.8d1: %RightShiftWith.assoc_type.377 = assoc_entity element1, imports.%Core.import_ref.717 [symbolic]
// CHECK:STDOUT:   %.0d0: type = fn_type_with_self_type %RightShiftWith.WithSelf.Op.type.194, %RightShiftWith.facet.4d9 [concrete]
// CHECK:STDOUT:   %ptr.00e: type = ptr_type %C [concrete]
// CHECK:STDOUT:   %pattern_type.842: type = pattern_type %ptr.00e [concrete]
// CHECK:STDOUT:   %a.param_patt.4fa: %pattern_type.842 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.eba: %pattern_type.842 = wrapper_binding_pattern a, %a.param_patt.4fa [concrete]
// CHECK:STDOUT:   %assoc0.380: %RightShiftAssignWith.assoc_type.573 = assoc_entity element0, imports.%Core.import_ref.b94 [symbolic]
// CHECK:STDOUT:   %.3d2: type = fn_type_with_self_type %RightShiftAssignWith.WithSelf.Op.type.c0f, %RightShiftAssignWith.facet.49e [concrete]
// CHECK:STDOUT:   %D: type = class_type @D [concrete]
// CHECK:STDOUT:   %RightShift.type: type = facet_type <@RightShift> [concrete]
// CHECK:STDOUT:   %RightShiftWith.impl_witness.69b: <witness> = impl_witness @D.as.RightShiftWith.impl.%RightShiftWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %pattern_type.331: type = pattern_type %D [concrete]
// CHECK:STDOUT:   %.84d: Core.Form = init_form %D [concrete]
// CHECK:STDOUT:   %return.param_patt.835: %pattern_type.331 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.5ef: %pattern_type.331 = return_slot_pattern %return.param_patt.835, %D [concrete]
// CHECK:STDOUT:   %D.as.RightShiftWith.impl.Op.type: type = fn_type @D.as.RightShiftWith.impl.Op [concrete]
// CHECK:STDOUT:   %D.as.RightShiftWith.impl.Op: %D.as.RightShiftWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %RightShiftWith.type.822: type = facet_type <@RightShiftWith, @RightShiftWith(%D)> [concrete]
// CHECK:STDOUT:   %RightShiftWith.facet.f99: %RightShiftWith.type.822 = facet_value %D, (%RightShiftWith.impl_witness.69b) [concrete]
// CHECK:STDOUT:   %RightShiftWith.assoc_type.080: type = assoc_entity_type @RightShiftWith, @RightShiftWith(%D) [concrete]
// CHECK:STDOUT:   %RightShiftWith.WithSelf.Op.type.434: type = fn_type @RightShiftWith.WithSelf.Op, @RightShiftWith.WithSelf(%D, %RightShiftWith.facet.f99) [concrete]
// CHECK:STDOUT:   %assoc1.967: %RightShiftWith.assoc_type.080 = assoc_entity element1, imports.%Core.import_ref.a8b [concrete]
// CHECK:STDOUT:   %RightShiftAssign.type: type = facet_type <@RightShiftAssign> [concrete]
// CHECK:STDOUT:   %RightShiftAssignWith.impl_witness.231: <witness> = impl_witness @D.as.RightShiftAssignWith.impl.%RightShiftAssignWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %D.as.RightShiftAssignWith.impl.Op.type: type = fn_type @D.as.RightShiftAssignWith.impl.Op [concrete]
// CHECK:STDOUT:   %D.as.RightShiftAssignWith.impl.Op: %D.as.RightShiftAssignWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %RightShiftAssignWith.type.adc: type = facet_type <@RightShiftAssignWith, @RightShiftAssignWith(%D)> [concrete]
// CHECK:STDOUT:   %RightShiftAssignWith.facet.93b: %RightShiftAssignWith.type.adc = facet_value %D, (%RightShiftAssignWith.impl_witness.231) [concrete]
// CHECK:STDOUT:   %RightShiftAssignWith.WithSelf.Op.type.f32: type = fn_type @RightShiftAssignWith.WithSelf.Op, @RightShiftAssignWith.WithSelf(%D, %RightShiftAssignWith.facet.93b) [concrete]
// CHECK:STDOUT:   %RightShiftAssignWith.assoc_type.845: type = assoc_entity_type @RightShiftAssignWith, @RightShiftAssignWith(%D) [concrete]
// CHECK:STDOUT:   %assoc0.da2: %RightShiftAssignWith.assoc_type.845 = assoc_entity element0, imports.%Core.import_ref.5b6 [concrete]
// CHECK:STDOUT:   %a.param_patt.d0e: %pattern_type.331 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.ec5: %pattern_type.331 = wrapper_binding_pattern a, %a.param_patt.d0e [concrete]
// CHECK:STDOUT:   %b.param_patt.110: %pattern_type.331 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.14c: %pattern_type.331 = wrapper_binding_pattern b, %b.param_patt.110 [concrete]
// CHECK:STDOUT:   %.0dd: type = fn_type_with_self_type %RightShiftWith.WithSelf.Op.type.434, %RightShiftWith.facet.f99 [concrete]
// CHECK:STDOUT:   %ptr.4a5: type = ptr_type %D [concrete]
// CHECK:STDOUT:   %pattern_type.ceb: type = pattern_type %ptr.4a5 [concrete]
// CHECK:STDOUT:   %a.param_patt.609: %pattern_type.ceb = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.fac: %pattern_type.ceb = wrapper_binding_pattern a, %a.param_patt.609 [concrete]
// CHECK:STDOUT:   %.236: type = fn_type_with_self_type %RightShiftAssignWith.WithSelf.Op.type.f32, %RightShiftAssignWith.facet.93b [concrete]
// CHECK:STDOUT:   %pattern_type.e76: type = pattern_type %RightShift.type [concrete]
// CHECK:STDOUT:   %T.patt.bba: %pattern_type.e76 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.9d3: %RightShift.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.c89: type = facet_access_type %T.9d3 [symbolic]
// CHECK:STDOUT:   %pattern_type.b96: type = pattern_type %T.as_type.c89 [symbolic]
// CHECK:STDOUT:   %a.param_patt.ed6: %pattern_type.b96 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %a.patt.0b0: %pattern_type.b96 = wrapper_binding_pattern a, %a.param_patt.ed6 [symbolic]
// CHECK:STDOUT:   %b.param_patt.ec4: %pattern_type.b96 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %b.patt.d2d: %pattern_type.b96 = wrapper_binding_pattern b, %b.param_patt.ec4 [symbolic]
// CHECK:STDOUT:   %.82b: Core.Form = init_form %T.as_type.c89 [symbolic]
// CHECK:STDOUT:   %return.param_patt.ed6: %pattern_type.b96 = out_param_pattern [symbolic]
// CHECK:STDOUT:   %return.patt.294: %pattern_type.b96 = return_slot_pattern %return.param_patt.ed6, %T.as_type.c89 [symbolic]
// CHECK:STDOUT:   %RightShiftWith.type.0e1026.2: type = facet_type <@RightShiftWith, @RightShiftWith(%T.as_type.c89)> [symbolic]
// CHECK:STDOUT:   %RightShiftWith.assoc_type.7f5706.2: type = assoc_entity_type @RightShiftWith, @RightShiftWith(%T.as_type.c89) [symbolic]
// CHECK:STDOUT:   %assoc1.da0c68.2: %RightShiftWith.assoc_type.7f5706.2 = assoc_entity element1, imports.%Core.import_ref.a8b [symbolic]
// CHECK:STDOUT:   %require_complete.8f9: <witness> = require_complete_type %RightShiftWith.type.0e1026.2 [symbolic]
// CHECK:STDOUT:   %RightShiftWith.lookup_impl_witness.e69356.2: <witness> = lookup_impl_witness %T.9d3, @RightShiftWith, @RightShiftWith(%T.as_type.c89) [symbolic]
// CHECK:STDOUT:   %RightShiftWith.facet.dee: %RightShiftWith.type.0e1026.2 = facet_value %T.as_type.c89, (%RightShiftWith.lookup_impl_witness.e69356.2) [symbolic]
// CHECK:STDOUT:   %RightShiftWith.WithSelf.Op.type.16b: type = fn_type @RightShiftWith.WithSelf.Op, @RightShiftWith.WithSelf(%T.as_type.c89, %RightShiftWith.facet.dee) [symbolic]
// CHECK:STDOUT:   %.093: type = fn_type_with_self_type %RightShiftWith.WithSelf.Op.type.16b, %RightShiftWith.facet.dee [symbolic]
// CHECK:STDOUT:   %impl.elem1.2a9: %.093 = impl_witness_access %RightShiftWith.lookup_impl_witness.e69356.2, element1 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.e42: <specific function> = specific_impl_function %impl.elem1.2a9, @RightShiftWith.WithSelf.Op(%T.as_type.c89, %RightShiftWith.facet.dee) [symbolic]
// CHECK:STDOUT:   %pattern_type.75a: type = pattern_type %RightShiftAssign.type [concrete]
// CHECK:STDOUT:   %T.patt.354: %pattern_type.75a = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.d48: %RightShiftAssign.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.e24: type = facet_access_type %T.d48 [symbolic]
// CHECK:STDOUT:   %ptr.d2a: type = ptr_type %T.as_type.e24 [symbolic]
// CHECK:STDOUT:   %pattern_type.6fc: type = pattern_type %ptr.d2a [symbolic]
// CHECK:STDOUT:   %a.param_patt.47a: %pattern_type.6fc = value_param_pattern [symbolic]
// CHECK:STDOUT:   %a.patt.ac8: %pattern_type.6fc = wrapper_binding_pattern a, %a.param_patt.47a [symbolic]
// CHECK:STDOUT:   %pattern_type.2ed: type = pattern_type %T.as_type.e24 [symbolic]
// CHECK:STDOUT:   %b.param_patt.210: %pattern_type.2ed = value_param_pattern [symbolic]
// CHECK:STDOUT:   %b.patt.fac: %pattern_type.2ed = wrapper_binding_pattern b, %b.param_patt.210 [symbolic]
// CHECK:STDOUT:   %RightShiftAssignWith.type.1d6986.2: type = facet_type <@RightShiftAssignWith, @RightShiftAssignWith(%T.as_type.e24)> [symbolic]
// CHECK:STDOUT:   %RightShiftAssignWith.assoc_type.7e6316.2: type = assoc_entity_type @RightShiftAssignWith, @RightShiftAssignWith(%T.as_type.e24) [symbolic]
// CHECK:STDOUT:   %assoc0.231686.2: %RightShiftAssignWith.assoc_type.7e6316.2 = assoc_entity element0, imports.%Core.import_ref.5b6 [symbolic]
// CHECK:STDOUT:   %require_complete.945ad1.2: <witness> = require_complete_type %RightShiftAssignWith.type.1d6986.2 [symbolic]
// CHECK:STDOUT:   %RightShiftAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.d48, @RightShiftAssignWith, @RightShiftAssignWith(%T.as_type.e24) [symbolic]
// CHECK:STDOUT:   %RightShiftAssignWith.facet.939: %RightShiftAssignWith.type.1d6986.2 = facet_value %T.as_type.e24, (%RightShiftAssignWith.lookup_impl_witness) [symbolic]
// CHECK:STDOUT:   %RightShiftAssignWith.WithSelf.Op.type.c44: type = fn_type @RightShiftAssignWith.WithSelf.Op, @RightShiftAssignWith.WithSelf(%T.as_type.e24, %RightShiftAssignWith.facet.939) [symbolic]
// CHECK:STDOUT:   %.409: type = fn_type_with_self_type %RightShiftAssignWith.WithSelf.Op.type.c44, %RightShiftAssignWith.facet.939 [symbolic]
// CHECK:STDOUT:   %impl.elem0.140: %.409 = impl_witness_access %RightShiftAssignWith.lookup_impl_witness, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.ddb: <specific function> = specific_impl_function %impl.elem0.140, @RightShiftAssignWith.WithSelf.Op(%T.as_type.e24, %RightShiftAssignWith.facet.939) [symbolic]
// CHECK:STDOUT:   %int_32: Core.IntLiteral = int_value 32 [concrete]
// CHECK:STDOUT:   %N: Core.IntLiteral = symbolic_binding N, 0 [symbolic]
// CHECK:STDOUT:   %Int.d4bbe0.1: type = class_type @Int, @Int(%N) [symbolic]
// CHECK:STDOUT:   %i32: type = class_type @Int, @Int(%int_32) [concrete]
// CHECK:STDOUT:   %pattern_type.d94: type = pattern_type %i32 [concrete]
// CHECK:STDOUT:   %ptr.a17: type = ptr_type %i32 [concrete]
// CHECK:STDOUT:   %pattern_type.7dc: type = pattern_type %ptr.a17 [concrete]
// CHECK:STDOUT:   %i32.builtin: type = int_type signed, %int_32 [concrete]
// CHECK:STDOUT:   %complete_type.f8a: <witness> = complete_type_witness %i32.builtin [concrete]
// CHECK:STDOUT:   %RightShift.facet.43f: %RightShift.type = facet_value %C, (%RightShiftWith.impl_witness.820) [concrete]
// CHECK:STDOUT:   %RightShiftAssign.facet.ed3: %RightShiftAssign.type = facet_value %C, (%RightShiftAssignWith.impl_witness.29b) [concrete]
// CHECK:STDOUT:   %RightShift.facet.c31: %RightShift.type = facet_value %D, (%RightShiftWith.impl_witness.69b) [concrete]
// CHECK:STDOUT:   %RightShiftAssign.facet.7ab: %RightShiftAssign.type = facet_value %D, (%RightShiftAssignWith.impl_witness.231) [concrete]
// CHECK:STDOUT:   %Int.as.RightShiftWith.impl.Op.type.326: type = fn_type @Int.as.RightShiftWith.impl.Op.1, @Int.as.RightShiftWith.impl.c2f(%N) [symbolic]
// CHECK:STDOUT:   %Int.as.RightShiftWith.impl.Op.c8e: %Int.as.RightShiftWith.impl.Op.type.326 = struct_value () [symbolic]
// CHECK:STDOUT:   %ImplicitAs.type.2af437.1: type = facet_type <@ImplicitAs, @ImplicitAs(%Int.d4bbe0.1)> [symbolic]
// CHECK:STDOUT:   %U.4e4: %ImplicitAs.type.2af437.1 = symbolic_binding U, 1 [symbolic]
// CHECK:STDOUT:   %RightShiftWith.type.97e: type = facet_type <@RightShiftWith, @RightShiftWith(%i32)> [concrete]
// CHECK:STDOUT:   %RightShiftWith.impl_witness.2a0: <witness> = impl_witness imports.%RightShiftWith.impl_witness_table.257, @Int.as.RightShiftWith.impl.c2f(%int_32) [concrete]
// CHECK:STDOUT:   %RightShiftWith.assoc_type.415: type = assoc_entity_type @RightShiftWith, @RightShiftWith(%i32) [concrete]
// CHECK:STDOUT:   %assoc1.a37: %RightShiftWith.assoc_type.415 = assoc_entity element1, imports.%Core.import_ref.a8b [concrete]
// CHECK:STDOUT:   %complete_type.749: <witness> = complete_type_witness %RightShiftWith.type.97e [concrete]
// CHECK:STDOUT:   %Int.as.RightShiftWith.impl.Op.type.9cc: type = fn_type @Int.as.RightShiftWith.impl.Op.1, @Int.as.RightShiftWith.impl.c2f(%int_32) [concrete]
// CHECK:STDOUT:   %Int.as.RightShiftWith.impl.Op.fb4: %Int.as.RightShiftWith.impl.Op.type.9cc = struct_value () [concrete]
// CHECK:STDOUT:   %RightShift.facet.e26: %RightShift.type = facet_value %i32, (%RightShiftWith.impl_witness.2a0) [concrete]
// CHECK:STDOUT:   %a.param_patt.076: %pattern_type.d94 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.96f: %pattern_type.d94 = wrapper_binding_pattern a, %a.param_patt.076 [concrete]
// CHECK:STDOUT:   %b.param_patt.1a2: %pattern_type.d94 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.3ca: %pattern_type.d94 = wrapper_binding_pattern b, %b.param_patt.1a2 [concrete]
// CHECK:STDOUT:   %.0b3: Core.Form = init_form %i32 [concrete]
// CHECK:STDOUT:   %return.param_patt.299: %pattern_type.d94 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.6fa: %pattern_type.d94 = return_slot_pattern %return.param_patt.299, %i32 [concrete]
// CHECK:STDOUT:   %Int.as.RightShiftAssignWith.impl.Op.type.3bdd14.1: type = fn_type @Int.as.RightShiftAssignWith.impl.Op.1, @Int.as.RightShiftAssignWith.impl(%N, %U.4e4) [symbolic]
// CHECK:STDOUT:   %Int.as.RightShiftAssignWith.impl.Op.ae1f7f.1: %Int.as.RightShiftAssignWith.impl.Op.type.3bdd14.1 = struct_value () [symbolic]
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
// CHECK:STDOUT:   %RightShiftAssignWith.type.ee2: type = facet_type <@RightShiftAssignWith, @RightShiftAssignWith(%i32)> [concrete]
// CHECK:STDOUT:   %RightShiftAssignWith.impl_witness.227: <witness> = impl_witness imports.%RightShiftAssignWith.impl_witness_table, @Int.as.RightShiftAssignWith.impl(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %RightShiftAssign.facet.555: %RightShiftAssign.type = facet_value %i32, (%RightShiftAssignWith.impl_witness.227) [concrete]
// CHECK:STDOUT:   %a.param_patt.977: %pattern_type.7dc = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.b70: %pattern_type.7dc = wrapper_binding_pattern a, %a.param_patt.977 [concrete]
// CHECK:STDOUT:   %complete_type.74c: <witness> = complete_type_witness %RightShiftWith.type.a80 [concrete]
// CHECK:STDOUT:   %complete_type.a56: <witness> = complete_type_witness %ptr.00e [concrete]
// CHECK:STDOUT:   %complete_type.ab8: <witness> = complete_type_witness %RightShiftAssignWith.type.12a [concrete]
// CHECK:STDOUT:   %complete_type.7e9: <witness> = complete_type_witness %RightShiftWith.type.822 [concrete]
// CHECK:STDOUT:   %complete_type.320: <witness> = complete_type_witness %ptr.4a5 [concrete]
// CHECK:STDOUT:   %complete_type.c3e: <witness> = complete_type_witness %RightShiftAssignWith.type.adc [concrete]
// CHECK:STDOUT:   %RightShiftWith.facet.4eb: %RightShiftWith.type.97e = facet_value %i32, (%RightShiftWith.impl_witness.2a0) [concrete]
// CHECK:STDOUT:   %RightShiftWith.WithSelf.Op.type.b5a: type = fn_type @RightShiftWith.WithSelf.Op, @RightShiftWith.WithSelf(%i32, %RightShiftWith.facet.4eb) [concrete]
// CHECK:STDOUT:   %.fb9: type = fn_type_with_self_type %RightShiftWith.WithSelf.Op.type.b5a, %RightShiftWith.facet.4eb [concrete]
// CHECK:STDOUT:   %Int.as.RightShiftWith.impl.Op.specific_fn.861: <specific function> = specific_function %Int.as.RightShiftWith.impl.Op.fb4, @Int.as.RightShiftWith.impl.Op.1(%int_32) [concrete]
// CHECK:STDOUT:   %complete_type.1b1: <witness> = complete_type_witness %ptr.a17 [concrete]
// CHECK:STDOUT:   %RightShiftAssignWith.assoc_type.0da: type = assoc_entity_type @RightShiftAssignWith, @RightShiftAssignWith(%i32) [concrete]
// CHECK:STDOUT:   %assoc0.399: %RightShiftAssignWith.assoc_type.0da = assoc_entity element0, imports.%Core.import_ref.5b6 [concrete]
// CHECK:STDOUT:   %complete_type.19b: <witness> = complete_type_witness %RightShiftAssignWith.type.ee2 [concrete]
// CHECK:STDOUT:   %RightShiftAssignWith.facet.e9a: %RightShiftAssignWith.type.ee2 = facet_value %i32, (%RightShiftAssignWith.impl_witness.227) [concrete]
// CHECK:STDOUT:   %RightShiftAssignWith.WithSelf.Op.type.db5: type = fn_type @RightShiftAssignWith.WithSelf.Op, @RightShiftAssignWith.WithSelf(%i32, %RightShiftAssignWith.facet.e9a) [concrete]
// CHECK:STDOUT:   %.09b: type = fn_type_with_self_type %RightShiftAssignWith.WithSelf.Op.type.db5, %RightShiftAssignWith.facet.e9a [concrete]
// CHECK:STDOUT:   %Int.as.RightShiftAssignWith.impl.Op.type.afc238.2: type = fn_type @Int.as.RightShiftAssignWith.impl.Op.1, @Int.as.RightShiftAssignWith.impl(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %Int.as.RightShiftAssignWith.impl.Op.1c2b89.2: %Int.as.RightShiftAssignWith.impl.Op.type.afc238.2 = struct_value () [concrete]
// CHECK:STDOUT:   %Int.as.RightShiftAssignWith.impl.Op.specific_fn.4be610.1: <specific function> = specific_function %Int.as.RightShiftAssignWith.impl.Op.1c2b89.2, @Int.as.RightShiftAssignWith.impl.Op.1(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core.import_ref.f8e: @RightShiftWith.WithSelf.%RightShiftWith.assoc_type (%RightShiftWith.assoc_type.377) = import_ref Core//prelude/operators/bitwise, loc{{\d+_\d+}}, loaded [symbolic = @RightShiftWith.WithSelf.%assoc1 (constants.%assoc1.8d1)]
// CHECK:STDOUT:   %Core.import_ref.a8b: @RightShiftWith.WithSelf.%RightShiftWith.WithSelf.Op.type (%RightShiftWith.WithSelf.Op.type.950) = import_ref Core//prelude/operators/bitwise, loc{{\d+_\d+}}, loaded [symbolic = @RightShiftWith.WithSelf.%RightShiftWith.WithSelf.Op (constants.%RightShiftWith.WithSelf.Op.029)]
// CHECK:STDOUT:   %Core.import_ref.7ca: @RightShiftAssignWith.WithSelf.%RightShiftAssignWith.assoc_type (%RightShiftAssignWith.assoc_type.573) = import_ref Core//prelude/operators/bitwise, loc{{\d+_\d+}}, loaded [symbolic = @RightShiftAssignWith.WithSelf.%assoc0 (constants.%assoc0.380)]
// CHECK:STDOUT:   %Core.import_ref.5b6: @RightShiftAssignWith.WithSelf.%RightShiftAssignWith.WithSelf.Op.type (%RightShiftAssignWith.WithSelf.Op.type.709) = import_ref Core//prelude/operators/bitwise, loc{{\d+_\d+}}, loaded [symbolic = @RightShiftAssignWith.WithSelf.%RightShiftAssignWith.WithSelf.Op (constants.%RightShiftAssignWith.WithSelf.Op.b19)]
// CHECK:STDOUT:   %Core.import_ref.717 = import_ref Core//prelude/operators/bitwise, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %Core.import_ref.b94 = import_ref Core//prelude/operators/bitwise, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %Core.import_ref.ebd: type = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.RightShiftWith.impl.c2f.%Int (constants.%Int.d4bbe0.1)]
// CHECK:STDOUT:   %Core.import_ref.c74: @Int.as.RightShiftWith.impl.c2f.%Int.as.RightShiftWith.impl.Op.type (%Int.as.RightShiftWith.impl.Op.type.326) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.RightShiftWith.impl.c2f.%Int.as.RightShiftWith.impl.Op (constants.%Int.as.RightShiftWith.impl.Op.c8e)]
// CHECK:STDOUT:   %RightShiftWith.impl_witness_table.257 = impl_witness_table (%Core.import_ref.ebd, %Core.import_ref.c74), @Int.as.RightShiftWith.impl.c2f [concrete]
// CHECK:STDOUT:   %Core.import_ref.9de3: @Int.as.RightShiftAssignWith.impl.%Int.as.RightShiftAssignWith.impl.Op.type.2 (%Int.as.RightShiftAssignWith.impl.Op.type.3bdd14.1) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.RightShiftAssignWith.impl.%Int.as.RightShiftAssignWith.impl.Op.2 (constants.%Int.as.RightShiftAssignWith.impl.Op.ae1f7f.1)]
// CHECK:STDOUT:   %RightShiftAssignWith.impl_witness_table = impl_witness_table (%Core.import_ref.9de3), @Int.as.RightShiftAssignWith.impl [concrete]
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
// CHECK:STDOUT:   %impl.elem1: %.0d0 = impl_witness_access constants.%RightShiftWith.impl_witness.820, element1 [concrete = constants.%C.as.RightShiftWith.impl.Op]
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
// CHECK:STDOUT:   %impl.elem0: %.3d2 = impl_witness_access constants.%RightShiftAssignWith.impl_witness.29b, element0 [concrete = constants.%C.as.RightShiftAssignWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %.loc36, %impl.elem0
// CHECK:STDOUT:   %C.as.RightShiftAssignWith.impl.Op.call: init %empty_tuple.type = call %bound_method(%.loc36, %b.ref)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestNamedConstraintOp(%a.param: %D, %b.param: %D) -> out %return.param: %D {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.ref: %D = name_ref a, %a
// CHECK:STDOUT:   %b.ref: %D = name_ref b, %b
// CHECK:STDOUT:   %impl.elem1: %.0dd = impl_witness_access constants.%RightShiftWith.impl_witness.69b, element1 [concrete = constants.%D.as.RightShiftWith.impl.Op]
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
// CHECK:STDOUT:   %impl.elem0: %.236 = impl_witness_access constants.%RightShiftAssignWith.impl_witness.231, element0 [concrete = constants.%D.as.RightShiftAssignWith.impl.Op]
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
// CHECK:STDOUT:   %RightShiftWith.type.loc65_12.2: type = facet_type <@RightShiftWith, @RightShiftWith(%T.as_type.loc63_41.1)> [symbolic = %RightShiftWith.type.loc65_12.2 (constants.%RightShiftWith.type.0e1026.2)]
// CHECK:STDOUT:   %require_complete.loc65: <witness> = require_complete_type %RightShiftWith.type.loc65_12.2 [symbolic = %require_complete.loc65 (constants.%require_complete.8f9)]
// CHECK:STDOUT:   %RightShiftWith.assoc_type: type = assoc_entity_type @RightShiftWith, @RightShiftWith(%T.as_type.loc63_41.1) [symbolic = %RightShiftWith.assoc_type (constants.%RightShiftWith.assoc_type.7f5706.2)]
// CHECK:STDOUT:   %assoc1: @TestGenericOp.%RightShiftWith.assoc_type (%RightShiftWith.assoc_type.7f5706.2) = assoc_entity element1, imports.%Core.import_ref.a8b [symbolic = %assoc1 (constants.%assoc1.da0c68.2)]
// CHECK:STDOUT:   %RightShiftWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc63_19.1, @RightShiftWith, @RightShiftWith(%T.as_type.loc63_41.1) [symbolic = %RightShiftWith.lookup_impl_witness (constants.%RightShiftWith.lookup_impl_witness.e69356.2)]
// CHECK:STDOUT:   %RightShiftWith.facet: @TestGenericOp.%RightShiftWith.type.loc65_12.2 (%RightShiftWith.type.0e1026.2) = facet_value %T.as_type.loc63_41.1, (%RightShiftWith.lookup_impl_witness) [symbolic = %RightShiftWith.facet (constants.%RightShiftWith.facet.dee)]
// CHECK:STDOUT:   %RightShiftWith.WithSelf.Op.type: type = fn_type @RightShiftWith.WithSelf.Op, @RightShiftWith.WithSelf(%T.as_type.loc63_41.1, %RightShiftWith.facet) [symbolic = %RightShiftWith.WithSelf.Op.type (constants.%RightShiftWith.WithSelf.Op.type.16b)]
// CHECK:STDOUT:   %.loc65_12.2: type = fn_type_with_self_type %RightShiftWith.WithSelf.Op.type, %RightShiftWith.facet [symbolic = %.loc65_12.2 (constants.%.093)]
// CHECK:STDOUT:   %impl.elem1.loc65_12.2: @TestGenericOp.%.loc65_12.2 (%.093) = impl_witness_access %RightShiftWith.lookup_impl_witness, element1 [symbolic = %impl.elem1.loc65_12.2 (constants.%impl.elem1.2a9)]
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2: <specific function> = specific_impl_function %impl.elem1.loc65_12.2, @RightShiftWith.WithSelf.Op(%T.as_type.loc63_41.1, %RightShiftWith.facet) [symbolic = %specific_impl_fn.loc65_12.2 (constants.%specific_impl_fn.e42)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%a.param: @TestGenericOp.%T.as_type.loc63_41.1 (%T.as_type.c89), %b.param: @TestGenericOp.%T.as_type.loc63_41.1 (%T.as_type.c89)) -> out %return.param: @TestGenericOp.%T.as_type.loc63_41.1 (%T.as_type.c89) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %a.ref: @TestGenericOp.%T.as_type.loc63_41.1 (%T.as_type.c89) = name_ref a, %a
// CHECK:STDOUT:     %b.ref: @TestGenericOp.%T.as_type.loc63_41.1 (%T.as_type.c89) = name_ref b, %b
// CHECK:STDOUT:     %RightShiftWith.type.loc65_12.1: type = facet_type <@RightShiftWith, @RightShiftWith(constants.%T.as_type.c89)> [symbolic = %RightShiftWith.type.loc65_12.2 (constants.%RightShiftWith.type.0e1026.2)]
// CHECK:STDOUT:     %.loc65_12.1: @TestGenericOp.%RightShiftWith.assoc_type (%RightShiftWith.assoc_type.7f5706.2) = specific_constant imports.%Core.import_ref.f8e, @RightShiftWith.WithSelf(constants.%T.as_type.c89, constants.%Self.efb) [symbolic = %assoc1 (constants.%assoc1.da0c68.2)]
// CHECK:STDOUT:     %Op.ref: @TestGenericOp.%RightShiftWith.assoc_type (%RightShiftWith.assoc_type.7f5706.2) = name_ref Op, %.loc65_12.1 [symbolic = %assoc1 (constants.%assoc1.da0c68.2)]
// CHECK:STDOUT:     %impl.elem1.loc65_12.1: @TestGenericOp.%.loc65_12.2 (%.093) = impl_witness_access constants.%RightShiftWith.lookup_impl_witness.e69356.2, element1 [symbolic = %impl.elem1.loc65_12.2 (constants.%impl.elem1.2a9)]
// CHECK:STDOUT:     %bound_method.loc65_12.1: <bound method> = bound_method %a.ref, %impl.elem1.loc65_12.1
// CHECK:STDOUT:     %specific_impl_fn.loc65_12.1: <specific function> = specific_impl_function %impl.elem1.loc65_12.1, @RightShiftWith.WithSelf.Op(constants.%T.as_type.c89, constants.%RightShiftWith.facet.dee) [symbolic = %specific_impl_fn.loc65_12.2 (constants.%specific_impl_fn.e42)]
// CHECK:STDOUT:     %bound_method.loc65_12.2: <bound method> = bound_method %a.ref, %specific_impl_fn.loc65_12.1
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %RightShiftWith.WithSelf.Op.call: init @TestGenericOp.%T.as_type.loc63_41.1 (%T.as_type.c89) to %.loc63_53.1 = call %bound_method.loc65_12.2(%a.ref, %b.ref)
// CHECK:STDOUT:     return %RightShiftWith.WithSelf.Op.call to %return.param
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestGenericAssign(%T.loc69_23.2: %RightShiftAssign.type) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %RightShiftAssignWith.type.loc71_6.2: type = facet_type <@RightShiftAssignWith, @RightShiftAssignWith(%T.as_type.loc69_52.1)> [symbolic = %RightShiftAssignWith.type.loc71_6.2 (constants.%RightShiftAssignWith.type.1d6986.2)]
// CHECK:STDOUT:   %require_complete.loc71: <witness> = require_complete_type %RightShiftAssignWith.type.loc71_6.2 [symbolic = %require_complete.loc71 (constants.%require_complete.945ad1.2)]
// CHECK:STDOUT:   %RightShiftAssignWith.assoc_type: type = assoc_entity_type @RightShiftAssignWith, @RightShiftAssignWith(%T.as_type.loc69_52.1) [symbolic = %RightShiftAssignWith.assoc_type (constants.%RightShiftAssignWith.assoc_type.7e6316.2)]
// CHECK:STDOUT:   %assoc0: @TestGenericAssign.%RightShiftAssignWith.assoc_type (%RightShiftAssignWith.assoc_type.7e6316.2) = assoc_entity element0, imports.%Core.import_ref.5b6 [symbolic = %assoc0 (constants.%assoc0.231686.2)]
// CHECK:STDOUT:   %RightShiftAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc69_23.1, @RightShiftAssignWith, @RightShiftAssignWith(%T.as_type.loc69_52.1) [symbolic = %RightShiftAssignWith.lookup_impl_witness (constants.%RightShiftAssignWith.lookup_impl_witness)]
// CHECK:STDOUT:   %RightShiftAssignWith.facet: @TestGenericAssign.%RightShiftAssignWith.type.loc71_6.2 (%RightShiftAssignWith.type.1d6986.2) = facet_value %T.as_type.loc69_52.1, (%RightShiftAssignWith.lookup_impl_witness) [symbolic = %RightShiftAssignWith.facet (constants.%RightShiftAssignWith.facet.939)]
// CHECK:STDOUT:   %RightShiftAssignWith.WithSelf.Op.type: type = fn_type @RightShiftAssignWith.WithSelf.Op, @RightShiftAssignWith.WithSelf(%T.as_type.loc69_52.1, %RightShiftAssignWith.facet) [symbolic = %RightShiftAssignWith.WithSelf.Op.type (constants.%RightShiftAssignWith.WithSelf.Op.type.c44)]
// CHECK:STDOUT:   %.loc71_6.2: type = fn_type_with_self_type %RightShiftAssignWith.WithSelf.Op.type, %RightShiftAssignWith.facet [symbolic = %.loc71_6.2 (constants.%.409)]
// CHECK:STDOUT:   %impl.elem0.loc71_6.2: @TestGenericAssign.%.loc71_6.2 (%.409) = impl_witness_access %RightShiftAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc71_6.2 (constants.%impl.elem0.140)]
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2: <specific function> = specific_impl_function %impl.elem0.loc71_6.2, @RightShiftAssignWith.WithSelf.Op(%T.as_type.loc69_52.1, %RightShiftAssignWith.facet) [symbolic = %specific_impl_fn.loc71_6.2 (constants.%specific_impl_fn.ddb)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%a.param: @TestGenericAssign.%ptr.loc69_52.1 (%ptr.d2a), %b.param: @TestGenericAssign.%T.as_type.loc69_52.1 (%T.as_type.e24)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %a.ref: @TestGenericAssign.%ptr.loc69_52.1 (%ptr.d2a) = name_ref a, %a
// CHECK:STDOUT:     %.loc71_3: ref @TestGenericAssign.%T.as_type.loc69_52.1 (%T.as_type.e24) = deref %a.ref
// CHECK:STDOUT:     %b.ref: @TestGenericAssign.%T.as_type.loc69_52.1 (%T.as_type.e24) = name_ref b, %b
// CHECK:STDOUT:     %RightShiftAssignWith.type.loc71_6.1: type = facet_type <@RightShiftAssignWith, @RightShiftAssignWith(constants.%T.as_type.e24)> [symbolic = %RightShiftAssignWith.type.loc71_6.2 (constants.%RightShiftAssignWith.type.1d6986.2)]
// CHECK:STDOUT:     %.loc71_6.1: @TestGenericAssign.%RightShiftAssignWith.assoc_type (%RightShiftAssignWith.assoc_type.7e6316.2) = specific_constant imports.%Core.import_ref.7ca, @RightShiftAssignWith.WithSelf(constants.%T.as_type.e24, constants.%Self.92d) [symbolic = %assoc0 (constants.%assoc0.231686.2)]
// CHECK:STDOUT:     %Op.ref: @TestGenericAssign.%RightShiftAssignWith.assoc_type (%RightShiftAssignWith.assoc_type.7e6316.2) = name_ref Op, %.loc71_6.1 [symbolic = %assoc0 (constants.%assoc0.231686.2)]
// CHECK:STDOUT:     %impl.elem0.loc71_6.1: @TestGenericAssign.%.loc71_6.2 (%.409) = impl_witness_access constants.%RightShiftAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc71_6.2 (constants.%impl.elem0.140)]
// CHECK:STDOUT:     %bound_method.loc71_6.1: <bound method> = bound_method %.loc71_3, %impl.elem0.loc71_6.1
// CHECK:STDOUT:     %specific_impl_fn.loc71_6.1: <specific function> = specific_impl_function %impl.elem0.loc71_6.1, @RightShiftAssignWith.WithSelf.Op(constants.%T.as_type.e24, constants.%RightShiftAssignWith.facet.939) [symbolic = %specific_impl_fn.loc71_6.2 (constants.%specific_impl_fn.ddb)]
// CHECK:STDOUT:     %bound_method.loc71_6.2: <bound method> = bound_method %.loc71_3, %specific_impl_fn.loc71_6.1
// CHECK:STDOUT:     %RightShiftAssignWith.WithSelf.Op.call: init %empty_tuple.type = call %bound_method.loc71_6.2(%.loc71_3, %b.ref)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%T.9d3) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.bba
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%T.9d3
// CHECK:STDOUT:   %T.as_type.loc63_41.1 => constants.%T.as_type.c89
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.b96
// CHECK:STDOUT:   %a.param_patt.loc63_39.2 => constants.%a.param_patt.ed6
// CHECK:STDOUT:   %a.patt.loc63_39.2 => constants.%a.patt.0b0
// CHECK:STDOUT:   %b.param_patt.loc63_45.2 => constants.%b.param_patt.ec4
// CHECK:STDOUT:   %b.patt.loc63_45.2 => constants.%b.patt.d2d
// CHECK:STDOUT:   %.loc63_53.2 => constants.%.82b
// CHECK:STDOUT:   %return.param_patt.loc63_53.2 => constants.%return.param_patt.ed6
// CHECK:STDOUT:   %return.patt.loc63_50.2 => constants.%return.patt.294
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%T.d48) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.354
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%T.d48
// CHECK:STDOUT:   %T.as_type.loc69_52.1 => constants.%T.as_type.e24
// CHECK:STDOUT:   %ptr.loc69_52.1 => constants.%ptr.d2a
// CHECK:STDOUT:   %pattern_type.loc69_49 => constants.%pattern_type.6fc
// CHECK:STDOUT:   %a.param_patt.loc69_49.2 => constants.%a.param_patt.47a
// CHECK:STDOUT:   %a.patt.loc69_49.2 => constants.%a.patt.ac8
// CHECK:STDOUT:   %pattern_type.loc69_56 => constants.%pattern_type.2ed
// CHECK:STDOUT:   %b.param_patt.loc69_56.2 => constants.%b.param_patt.210
// CHECK:STDOUT:   %b.patt.loc69_56.2 => constants.%b.patt.fac
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%RightShift.facet.43f) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.bba
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%RightShift.facet.43f
// CHECK:STDOUT:   %T.as_type.loc63_41.1 => constants.%C
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.4a7
// CHECK:STDOUT:   %a.param_patt.loc63_39.2 => constants.%a.param_patt.2a5
// CHECK:STDOUT:   %a.patt.loc63_39.2 => constants.%a.patt.a30
// CHECK:STDOUT:   %b.param_patt.loc63_45.2 => constants.%b.param_patt.45f
// CHECK:STDOUT:   %b.patt.loc63_45.2 => constants.%b.patt.562
// CHECK:STDOUT:   %.loc63_53.2 => constants.%.79c
// CHECK:STDOUT:   %return.param_patt.loc63_53.2 => constants.%return.param_patt.415
// CHECK:STDOUT:   %return.patt.loc63_50.2 => constants.%return.patt.340
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc63 => constants.%complete_type.357
// CHECK:STDOUT:   %RightShiftWith.type.loc65_12.2 => constants.%RightShiftWith.type.a80
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.74c
// CHECK:STDOUT:   %RightShiftWith.assoc_type => constants.%RightShiftWith.assoc_type.a32
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.39d
// CHECK:STDOUT:   %RightShiftWith.lookup_impl_witness => constants.%RightShiftWith.impl_witness.820
// CHECK:STDOUT:   %RightShiftWith.facet => constants.%RightShiftWith.facet.4d9
// CHECK:STDOUT:   %RightShiftWith.WithSelf.Op.type => constants.%RightShiftWith.WithSelf.Op.type.194
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.0d0
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%C.as.RightShiftWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%C.as.RightShiftWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%RightShiftAssign.facet.ed3) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.354
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%RightShiftAssign.facet.ed3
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
// CHECK:STDOUT:   %RightShiftAssignWith.type.loc71_6.2 => constants.%RightShiftAssignWith.type.12a
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.ab8
// CHECK:STDOUT:   %RightShiftAssignWith.assoc_type => constants.%RightShiftAssignWith.assoc_type.407
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.d71
// CHECK:STDOUT:   %RightShiftAssignWith.lookup_impl_witness => constants.%RightShiftAssignWith.impl_witness.29b
// CHECK:STDOUT:   %RightShiftAssignWith.facet => constants.%RightShiftAssignWith.facet.49e
// CHECK:STDOUT:   %RightShiftAssignWith.WithSelf.Op.type => constants.%RightShiftAssignWith.WithSelf.Op.type.c0f
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.3d2
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%C.as.RightShiftAssignWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%C.as.RightShiftAssignWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%RightShift.facet.c31) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.bba
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%RightShift.facet.c31
// CHECK:STDOUT:   %T.as_type.loc63_41.1 => constants.%D
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.331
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
// CHECK:STDOUT:   %RightShiftWith.type.loc65_12.2 => constants.%RightShiftWith.type.822
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.7e9
// CHECK:STDOUT:   %RightShiftWith.assoc_type => constants.%RightShiftWith.assoc_type.080
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.967
// CHECK:STDOUT:   %RightShiftWith.lookup_impl_witness => constants.%RightShiftWith.impl_witness.69b
// CHECK:STDOUT:   %RightShiftWith.facet => constants.%RightShiftWith.facet.f99
// CHECK:STDOUT:   %RightShiftWith.WithSelf.Op.type => constants.%RightShiftWith.WithSelf.Op.type.434
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.0dd
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%D.as.RightShiftWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%D.as.RightShiftWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%RightShiftAssign.facet.7ab) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.354
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%RightShiftAssign.facet.7ab
// CHECK:STDOUT:   %T.as_type.loc69_52.1 => constants.%D
// CHECK:STDOUT:   %ptr.loc69_52.1 => constants.%ptr.4a5
// CHECK:STDOUT:   %pattern_type.loc69_49 => constants.%pattern_type.ceb
// CHECK:STDOUT:   %a.param_patt.loc69_49.2 => constants.%a.param_patt.609
// CHECK:STDOUT:   %a.patt.loc69_49.2 => constants.%a.patt.fac
// CHECK:STDOUT:   %pattern_type.loc69_56 => constants.%pattern_type.331
// CHECK:STDOUT:   %b.param_patt.loc69_56.2 => constants.%b.param_patt.110
// CHECK:STDOUT:   %b.patt.loc69_56.2 => constants.%b.patt.14c
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc69_49 => constants.%complete_type.320
// CHECK:STDOUT:   %require_complete.loc69_56 => constants.%complete_type.357
// CHECK:STDOUT:   %RightShiftAssignWith.type.loc71_6.2 => constants.%RightShiftAssignWith.type.adc
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.c3e
// CHECK:STDOUT:   %RightShiftAssignWith.assoc_type => constants.%RightShiftAssignWith.assoc_type.845
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.da2
// CHECK:STDOUT:   %RightShiftAssignWith.lookup_impl_witness => constants.%RightShiftAssignWith.impl_witness.231
// CHECK:STDOUT:   %RightShiftAssignWith.facet => constants.%RightShiftAssignWith.facet.93b
// CHECK:STDOUT:   %RightShiftAssignWith.WithSelf.Op.type => constants.%RightShiftAssignWith.WithSelf.Op.type.f32
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.236
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%D.as.RightShiftAssignWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%D.as.RightShiftAssignWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%RightShift.facet.e26) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.bba
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%RightShift.facet.e26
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
// CHECK:STDOUT:   %RightShiftWith.type.loc65_12.2 => constants.%RightShiftWith.type.97e
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.749
// CHECK:STDOUT:   %RightShiftWith.assoc_type => constants.%RightShiftWith.assoc_type.415
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.a37
// CHECK:STDOUT:   %RightShiftWith.lookup_impl_witness => constants.%RightShiftWith.impl_witness.2a0
// CHECK:STDOUT:   %RightShiftWith.facet => constants.%RightShiftWith.facet.4eb
// CHECK:STDOUT:   %RightShiftWith.WithSelf.Op.type => constants.%RightShiftWith.WithSelf.Op.type.b5a
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.fb9
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%Int.as.RightShiftWith.impl.Op.fb4
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%Int.as.RightShiftWith.impl.Op.specific_fn.861
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%RightShiftAssign.facet.555) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.354
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%RightShiftAssign.facet.555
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
// CHECK:STDOUT:   %RightShiftAssignWith.type.loc71_6.2 => constants.%RightShiftAssignWith.type.ee2
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.19b
// CHECK:STDOUT:   %RightShiftAssignWith.assoc_type => constants.%RightShiftAssignWith.assoc_type.0da
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.399
// CHECK:STDOUT:   %RightShiftAssignWith.lookup_impl_witness => constants.%RightShiftAssignWith.impl_witness.227
// CHECK:STDOUT:   %RightShiftAssignWith.facet => constants.%RightShiftAssignWith.facet.e9a
// CHECK:STDOUT:   %RightShiftAssignWith.WithSelf.Op.type => constants.%RightShiftAssignWith.WithSelf.Op.type.db5
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.09b
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%Int.as.RightShiftAssignWith.impl.Op.1c2b89.2
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%Int.as.RightShiftAssignWith.impl.Op.specific_fn.4be610.1
// CHECK:STDOUT: }
// CHECK:STDOUT:
