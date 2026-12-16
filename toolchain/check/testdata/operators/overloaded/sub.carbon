// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/full.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/operators/overloaded/sub.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/operators/overloaded/sub.carbon

// This file was generated from binary_op.carbon.tmpl. Run make_tests.sh to regenerate.

package User;

class C {};

impl C as Core.SubWith(C) where .Result = C {
  fn Op(unused self: C, unused other: C) -> C {
    return {};
  }
}
impl C as Core.SubAssignWith(C) {
  fn Op(unused ref self: C, unused other: C) {}
}

fn TestOp(a: C, b: C) -> C {
  //@dump-sem-ir-begin
  return a - b;
  //@dump-sem-ir-end
}

fn TestAssign(a: C*, b: C) {
  //@dump-sem-ir-begin
  *a -= b;
  //@dump-sem-ir-end
}

class D {};

impl D as Core.Sub {
  fn Op(unused self: D, unused other: D) -> D {
    return {};
  }
}
impl D as Core.SubAssign {
  fn Op(unused ref self: D, unused other: D) {}
}

fn TestNamedConstraintOp(a: D, b: D) -> D {
  //@dump-sem-ir-begin
  return a - b;
  //@dump-sem-ir-end
}

fn TestNamedConstraintAssign(a: D*, b: D) {
  //@dump-sem-ir-begin
  *a -= b;
  //@dump-sem-ir-end
}

fn TestGenericOp[T: Core.Sub](a: T, b: T) -> T {
  //@dump-sem-ir-begin
  return a - b;
  //@dump-sem-ir-end
}

fn TestGenericAssign[T: Core.SubAssign](a: T*, b: T) {
  //@dump-sem-ir-begin
  *a -= b;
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

// CHECK:STDOUT: --- sub.carbon = $sub
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %C: type = class_type @C [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %complete_type.357: <witness> = complete_type_witness %empty_struct_type [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %Other: type = symbolic_binding Other, 0 [symbolic]
// CHECK:STDOUT:   %SubWith.type.502: type = facet_type <@SubWith, @SubWith(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.166: %SubWith.type.502 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %SubWith.assoc_type.300: type = assoc_entity_type @SubWith, @SubWith(%Other) [symbolic]
// CHECK:STDOUT:   %assoc1.f6a: %SubWith.assoc_type.300 = assoc_entity element1, imports.%Core.Op.c08 [symbolic]
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type.b2c: type = fn_type @SubWith.WithSelf.Op, @SubWith.WithSelf(%Other, %Self.166) [symbolic]
// CHECK:STDOUT:   %SubWith.WithSelf.Op.114: %SubWith.WithSelf.Op.type.b2c = struct_value () [symbolic]
// CHECK:STDOUT:   %SubWith.type.301: type = facet_type <@SubWith, @SubWith(%C)> [concrete]
// CHECK:STDOUT:   %SubWith.assoc_type.4d9: type = assoc_entity_type @SubWith, @SubWith(%C) [concrete]
// CHECK:STDOUT:   %assoc1.390: %SubWith.assoc_type.4d9 = assoc_entity element1, imports.%Core.Op.c08 [concrete]
// CHECK:STDOUT:   %SubWith.impl_witness.f14: <witness> = impl_witness @C.as.SubWith.impl.%SubWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %pattern_type.4a7: type = pattern_type %C [concrete]
// CHECK:STDOUT:   %.79c3: Core.Form = init_form %C [concrete]
// CHECK:STDOUT:   %return.param_patt.415: %pattern_type.4a7 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.340: %pattern_type.4a7 = return_slot_pattern %return.param_patt.415, %C [concrete]
// CHECK:STDOUT:   %C.as.SubWith.impl.Op.type: type = fn_type @C.as.SubWith.impl.Op [concrete]
// CHECK:STDOUT:   %C.as.SubWith.impl.Op: %C.as.SubWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubWith.facet.07a: %SubWith.type.301 = facet_value %C, (%SubWith.impl_witness.f14) [concrete]
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type.511: type = fn_type @SubWith.WithSelf.Op, @SubWith.WithSelf(%C, %SubWith.facet.07a) [concrete]
// CHECK:STDOUT:   %SubAssignWith.type.2db: type = facet_type <@SubAssignWith, @SubAssignWith(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.214: %SubAssignWith.type.2db = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %SubAssignWith.assoc_type.821: type = assoc_entity_type @SubAssignWith, @SubAssignWith(%Other) [symbolic]
// CHECK:STDOUT:   %assoc0.d12: %SubAssignWith.assoc_type.821 = assoc_entity element0, imports.%Core.Op.d7d [symbolic]
// CHECK:STDOUT:   %SubAssignWith.WithSelf.Op.type.4fb: type = fn_type @SubAssignWith.WithSelf.Op, @SubAssignWith.WithSelf(%Other, %Self.214) [symbolic]
// CHECK:STDOUT:   %SubAssignWith.WithSelf.Op.eb4: %SubAssignWith.WithSelf.Op.type.4fb = struct_value () [symbolic]
// CHECK:STDOUT:   %SubAssignWith.type.342: type = facet_type <@SubAssignWith, @SubAssignWith(%C)> [concrete]
// CHECK:STDOUT:   %SubAssignWith.impl_witness.d37: <witness> = impl_witness @C.as.SubAssignWith.impl.%SubAssignWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %SubAssignWith.assoc_type.4d8: type = assoc_entity_type @SubAssignWith, @SubAssignWith(%C) [concrete]
// CHECK:STDOUT:   %assoc0.a46: %SubAssignWith.assoc_type.4d8 = assoc_entity element0, imports.%Core.Op.d7d [concrete]
// CHECK:STDOUT:   %C.as.SubAssignWith.impl.Op.type: type = fn_type @C.as.SubAssignWith.impl.Op [concrete]
// CHECK:STDOUT:   %C.as.SubAssignWith.impl.Op: %C.as.SubAssignWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubAssignWith.facet.f04: %SubAssignWith.type.342 = facet_value %C, (%SubAssignWith.impl_witness.d37) [concrete]
// CHECK:STDOUT:   %SubAssignWith.WithSelf.Op.type.e54: type = fn_type @SubAssignWith.WithSelf.Op, @SubAssignWith.WithSelf(%C, %SubAssignWith.facet.f04) [concrete]
// CHECK:STDOUT:   %a.param_patt.2a5: %pattern_type.4a7 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.a30: %pattern_type.4a7 = wrapper_binding_pattern a, %a.param_patt.2a5 [concrete]
// CHECK:STDOUT:   %b.param_patt.45f: %pattern_type.4a7 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.562: %pattern_type.4a7 = wrapper_binding_pattern b, %b.param_patt.45f [concrete]
// CHECK:STDOUT:   %.0239: type = fn_type_with_self_type %SubWith.WithSelf.Op.type.511, %SubWith.facet.07a [concrete]
// CHECK:STDOUT:   %ptr.00e: type = ptr_type %C [concrete]
// CHECK:STDOUT:   %pattern_type.842: type = pattern_type %ptr.00e [concrete]
// CHECK:STDOUT:   %a.param_patt.4fa: %pattern_type.842 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.eba: %pattern_type.842 = wrapper_binding_pattern a, %a.param_patt.4fa [concrete]
// CHECK:STDOUT:   %.468: type = fn_type_with_self_type %SubAssignWith.WithSelf.Op.type.e54, %SubAssignWith.facet.f04 [concrete]
// CHECK:STDOUT:   %D: type = class_type @D [concrete]
// CHECK:STDOUT:   %Sub.type: type = facet_type <@Sub> [concrete]
// CHECK:STDOUT:   %SubWith.impl_witness.d20: <witness> = impl_witness @D.as.SubWith.impl.%SubWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %pattern_type.331: type = pattern_type %D [concrete]
// CHECK:STDOUT:   %.84d: Core.Form = init_form %D [concrete]
// CHECK:STDOUT:   %return.param_patt.835: %pattern_type.331 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.5ef: %pattern_type.331 = return_slot_pattern %return.param_patt.835, %D [concrete]
// CHECK:STDOUT:   %D.as.SubWith.impl.Op.type: type = fn_type @D.as.SubWith.impl.Op [concrete]
// CHECK:STDOUT:   %D.as.SubWith.impl.Op: %D.as.SubWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubWith.type.1a3: type = facet_type <@SubWith, @SubWith(%D)> [concrete]
// CHECK:STDOUT:   %SubWith.facet.139: %SubWith.type.1a3 = facet_value %D, (%SubWith.impl_witness.d20) [concrete]
// CHECK:STDOUT:   %SubWith.assoc_type.12c: type = assoc_entity_type @SubWith, @SubWith(%D) [concrete]
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type.335: type = fn_type @SubWith.WithSelf.Op, @SubWith.WithSelf(%D, %SubWith.facet.139) [concrete]
// CHECK:STDOUT:   %assoc1.cd6: %SubWith.assoc_type.12c = assoc_entity element1, imports.%Core.Op.c08 [concrete]
// CHECK:STDOUT:   %SubAssign.type: type = facet_type <@SubAssign> [concrete]
// CHECK:STDOUT:   %SubAssignWith.impl_witness.7870: <witness> = impl_witness @D.as.SubAssignWith.impl.%SubAssignWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %D.as.SubAssignWith.impl.Op.type: type = fn_type @D.as.SubAssignWith.impl.Op [concrete]
// CHECK:STDOUT:   %D.as.SubAssignWith.impl.Op: %D.as.SubAssignWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubAssignWith.type.040: type = facet_type <@SubAssignWith, @SubAssignWith(%D)> [concrete]
// CHECK:STDOUT:   %SubAssignWith.facet.cd2: %SubAssignWith.type.040 = facet_value %D, (%SubAssignWith.impl_witness.7870) [concrete]
// CHECK:STDOUT:   %SubAssignWith.WithSelf.Op.type.660: type = fn_type @SubAssignWith.WithSelf.Op, @SubAssignWith.WithSelf(%D, %SubAssignWith.facet.cd2) [concrete]
// CHECK:STDOUT:   %SubAssignWith.assoc_type.3bb: type = assoc_entity_type @SubAssignWith, @SubAssignWith(%D) [concrete]
// CHECK:STDOUT:   %assoc0.fff: %SubAssignWith.assoc_type.3bb = assoc_entity element0, imports.%Core.Op.d7d [concrete]
// CHECK:STDOUT:   %a.param_patt.d0e: %pattern_type.331 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.ec5: %pattern_type.331 = wrapper_binding_pattern a, %a.param_patt.d0e [concrete]
// CHECK:STDOUT:   %b.param_patt.110: %pattern_type.331 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.14c: %pattern_type.331 = wrapper_binding_pattern b, %b.param_patt.110 [concrete]
// CHECK:STDOUT:   %.0d1: type = fn_type_with_self_type %SubWith.WithSelf.Op.type.335, %SubWith.facet.139 [concrete]
// CHECK:STDOUT:   %ptr.4a5: type = ptr_type %D [concrete]
// CHECK:STDOUT:   %pattern_type.ceb: type = pattern_type %ptr.4a5 [concrete]
// CHECK:STDOUT:   %a.param_patt.609: %pattern_type.ceb = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.fac: %pattern_type.ceb = wrapper_binding_pattern a, %a.param_patt.609 [concrete]
// CHECK:STDOUT:   %.6a0: type = fn_type_with_self_type %SubAssignWith.WithSelf.Op.type.660, %SubAssignWith.facet.cd2 [concrete]
// CHECK:STDOUT:   %pattern_type.808: type = pattern_type %Sub.type [concrete]
// CHECK:STDOUT:   %T.patt.ed7: %pattern_type.808 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.287: %Sub.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.6b5: type = facet_access_type %T.287 [symbolic]
// CHECK:STDOUT:   %pattern_type.303: type = pattern_type %T.as_type.6b5 [symbolic]
// CHECK:STDOUT:   %a.param_patt.d20: %pattern_type.303 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %a.patt.cf1: %pattern_type.303 = wrapper_binding_pattern a, %a.param_patt.d20 [symbolic]
// CHECK:STDOUT:   %b.param_patt.b1b: %pattern_type.303 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %b.patt.9f9: %pattern_type.303 = wrapper_binding_pattern b, %b.param_patt.b1b [symbolic]
// CHECK:STDOUT:   %.1e4: Core.Form = init_form %T.as_type.6b5 [symbolic]
// CHECK:STDOUT:   %return.param_patt.4d7: %pattern_type.303 = out_param_pattern [symbolic]
// CHECK:STDOUT:   %return.patt.acb: %pattern_type.303 = return_slot_pattern %return.param_patt.4d7, %T.as_type.6b5 [symbolic]
// CHECK:STDOUT:   %SubWith.type.659ca3.2: type = facet_type <@SubWith, @SubWith(%T.as_type.6b5)> [symbolic]
// CHECK:STDOUT:   %SubWith.assoc_type.78f225.2: type = assoc_entity_type @SubWith, @SubWith(%T.as_type.6b5) [symbolic]
// CHECK:STDOUT:   %assoc1.1cb9e3.2: %SubWith.assoc_type.78f225.2 = assoc_entity element1, imports.%Core.Op.c08 [symbolic]
// CHECK:STDOUT:   %require_complete.baf: <witness> = require_complete_type %SubWith.type.659ca3.2 [symbolic]
// CHECK:STDOUT:   %SubWith.lookup_impl_witness.783: <witness> = lookup_impl_witness %T.287, @SubWith, @SubWith(%T.as_type.6b5) [symbolic]
// CHECK:STDOUT:   %SubWith.facet.062: %SubWith.type.659ca3.2 = facet_value %T.as_type.6b5, (%SubWith.lookup_impl_witness.783) [symbolic]
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type.ea0: type = fn_type @SubWith.WithSelf.Op, @SubWith.WithSelf(%T.as_type.6b5, %SubWith.facet.062) [symbolic]
// CHECK:STDOUT:   %.dde: type = fn_type_with_self_type %SubWith.WithSelf.Op.type.ea0, %SubWith.facet.062 [symbolic]
// CHECK:STDOUT:   %impl.elem1.05e: %.dde = impl_witness_access %SubWith.lookup_impl_witness.783, element1 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.078: <specific function> = specific_impl_function %impl.elem1.05e, @SubWith.WithSelf.Op(%T.as_type.6b5, %SubWith.facet.062) [symbolic]
// CHECK:STDOUT:   %pattern_type.386: type = pattern_type %SubAssign.type [concrete]
// CHECK:STDOUT:   %T.patt.f68: %pattern_type.386 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.77c: %SubAssign.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.aef: type = facet_access_type %T.77c [symbolic]
// CHECK:STDOUT:   %ptr.3fa: type = ptr_type %T.as_type.aef [symbolic]
// CHECK:STDOUT:   %pattern_type.33c: type = pattern_type %ptr.3fa [symbolic]
// CHECK:STDOUT:   %a.param_patt.ab2: %pattern_type.33c = value_param_pattern [symbolic]
// CHECK:STDOUT:   %a.patt.7bf: %pattern_type.33c = wrapper_binding_pattern a, %a.param_patt.ab2 [symbolic]
// CHECK:STDOUT:   %pattern_type.81f: type = pattern_type %T.as_type.aef [symbolic]
// CHECK:STDOUT:   %b.param_patt.1ed: %pattern_type.81f = value_param_pattern [symbolic]
// CHECK:STDOUT:   %b.patt.ae1: %pattern_type.81f = wrapper_binding_pattern b, %b.param_patt.1ed [symbolic]
// CHECK:STDOUT:   %SubAssignWith.type.5b1b79.2: type = facet_type <@SubAssignWith, @SubAssignWith(%T.as_type.aef)> [symbolic]
// CHECK:STDOUT:   %SubAssignWith.assoc_type.9feac7.2: type = assoc_entity_type @SubAssignWith, @SubAssignWith(%T.as_type.aef) [symbolic]
// CHECK:STDOUT:   %assoc0.f75b45.2: %SubAssignWith.assoc_type.9feac7.2 = assoc_entity element0, imports.%Core.Op.d7d [symbolic]
// CHECK:STDOUT:   %require_complete.5557b0.2: <witness> = require_complete_type %SubAssignWith.type.5b1b79.2 [symbolic]
// CHECK:STDOUT:   %SubAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.77c, @SubAssignWith, @SubAssignWith(%T.as_type.aef) [symbolic]
// CHECK:STDOUT:   %SubAssignWith.facet.d0b: %SubAssignWith.type.5b1b79.2 = facet_value %T.as_type.aef, (%SubAssignWith.lookup_impl_witness) [symbolic]
// CHECK:STDOUT:   %SubAssignWith.WithSelf.Op.type.518: type = fn_type @SubAssignWith.WithSelf.Op, @SubAssignWith.WithSelf(%T.as_type.aef, %SubAssignWith.facet.d0b) [symbolic]
// CHECK:STDOUT:   %.d45: type = fn_type_with_self_type %SubAssignWith.WithSelf.Op.type.518, %SubAssignWith.facet.d0b [symbolic]
// CHECK:STDOUT:   %impl.elem0.167: %.d45 = impl_witness_access %SubAssignWith.lookup_impl_witness, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.4c5: <specific function> = specific_impl_function %impl.elem0.167, @SubAssignWith.WithSelf.Op(%T.as_type.aef, %SubAssignWith.facet.d0b) [symbolic]
// CHECK:STDOUT:   %int_32: Core.IntLiteral = int_value 32 [concrete]
// CHECK:STDOUT:   %N: Core.IntLiteral = symbolic_binding N, 0 [symbolic]
// CHECK:STDOUT:   %Int.d4bbe0.1: type = class_type @Int, @Int(%N) [symbolic]
// CHECK:STDOUT:   %i32: type = class_type @Int, @Int(%int_32) [concrete]
// CHECK:STDOUT:   %pattern_type.d94: type = pattern_type %i32 [concrete]
// CHECK:STDOUT:   %ptr.a17: type = ptr_type %i32 [concrete]
// CHECK:STDOUT:   %pattern_type.7dc: type = pattern_type %ptr.a17 [concrete]
// CHECK:STDOUT:   %i32.builtin: type = int_type signed, %int_32 [concrete]
// CHECK:STDOUT:   %complete_type.f8a: <witness> = complete_type_witness %i32.builtin [concrete]
// CHECK:STDOUT:   %Sub.facet.2bd: %Sub.type = facet_value %C, (%SubWith.impl_witness.f14) [concrete]
// CHECK:STDOUT:   %SubAssign.facet.9d8: %SubAssign.type = facet_value %C, (%SubAssignWith.impl_witness.d37) [concrete]
// CHECK:STDOUT:   %Sub.facet.54d: %Sub.type = facet_value %D, (%SubWith.impl_witness.d20) [concrete]
// CHECK:STDOUT:   %SubAssign.facet.138: %SubAssign.type = facet_value %D, (%SubAssignWith.impl_witness.7870) [concrete]
// CHECK:STDOUT:   %Int.as.SubWith.impl.Op.type.bd9: type = fn_type @Int.as.SubWith.impl.Op.1, @Int.as.SubWith.impl.cd8(%N) [symbolic]
// CHECK:STDOUT:   %Int.as.SubWith.impl.Op.3bc: %Int.as.SubWith.impl.Op.type.bd9 = struct_value () [symbolic]
// CHECK:STDOUT:   %ImplicitAs.type.588eac.1: type = facet_type <@ImplicitAs, @ImplicitAs(%Int.d4bbe0.1)> [symbolic]
// CHECK:STDOUT:   %U.198: %ImplicitAs.type.588eac.1 = symbolic_binding U, 1 [symbolic]
// CHECK:STDOUT:   %SubWith.type.bf8: type = facet_type <@SubWith, @SubWith(%i32)> [concrete]
// CHECK:STDOUT:   %SubWith.impl_witness.4b1: <witness> = impl_witness imports.%SubWith.impl_witness_table.d27, @Int.as.SubWith.impl.cd8(%int_32) [concrete]
// CHECK:STDOUT:   %SubWith.assoc_type.9b6: type = assoc_entity_type @SubWith, @SubWith(%i32) [concrete]
// CHECK:STDOUT:   %assoc1.2ea: %SubWith.assoc_type.9b6 = assoc_entity element1, imports.%Core.Op.c08 [concrete]
// CHECK:STDOUT:   %complete_type.dc1: <witness> = complete_type_witness %SubWith.type.bf8 [concrete]
// CHECK:STDOUT:   %Int.as.SubWith.impl.Op.type.628: type = fn_type @Int.as.SubWith.impl.Op.1, @Int.as.SubWith.impl.cd8(%int_32) [concrete]
// CHECK:STDOUT:   %Int.as.SubWith.impl.Op.c17: %Int.as.SubWith.impl.Op.type.628 = struct_value () [concrete]
// CHECK:STDOUT:   %Sub.facet.be4: %Sub.type = facet_value %i32, (%SubWith.impl_witness.4b1) [concrete]
// CHECK:STDOUT:   %a.param_patt.076: %pattern_type.d94 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.96f: %pattern_type.d94 = wrapper_binding_pattern a, %a.param_patt.076 [concrete]
// CHECK:STDOUT:   %b.param_patt.1a2: %pattern_type.d94 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.3ca: %pattern_type.d94 = wrapper_binding_pattern b, %b.param_patt.1a2 [concrete]
// CHECK:STDOUT:   %.0b3: Core.Form = init_form %i32 [concrete]
// CHECK:STDOUT:   %return.param_patt.299: %pattern_type.d94 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.6fa: %pattern_type.d94 = return_slot_pattern %return.param_patt.299, %i32 [concrete]
// CHECK:STDOUT:   %Int.as.SubAssignWith.impl.Op.type.247a8c.1: type = fn_type @Int.as.SubAssignWith.impl.Op.1, @Int.as.SubAssignWith.impl(%N, %U.198) [symbolic]
// CHECK:STDOUT:   %Int.as.SubAssignWith.impl.Op.98e82a.1: %Int.as.SubAssignWith.impl.Op.type.247a8c.1 = struct_value () [symbolic]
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
// CHECK:STDOUT:   %SubAssignWith.type.d25: type = facet_type <@SubAssignWith, @SubAssignWith(%i32)> [concrete]
// CHECK:STDOUT:   %SubAssignWith.impl_witness.787c: <witness> = impl_witness imports.%SubAssignWith.impl_witness_table, @Int.as.SubAssignWith.impl(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %SubAssign.facet.012: %SubAssign.type = facet_value %i32, (%SubAssignWith.impl_witness.787c) [concrete]
// CHECK:STDOUT:   %a.param_patt.977: %pattern_type.7dc = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.b70: %pattern_type.7dc = wrapper_binding_pattern a, %a.param_patt.977 [concrete]
// CHECK:STDOUT:   %complete_type.21f: <witness> = complete_type_witness %SubWith.type.301 [concrete]
// CHECK:STDOUT:   %complete_type.a56: <witness> = complete_type_witness %ptr.00e [concrete]
// CHECK:STDOUT:   %complete_type.e4a: <witness> = complete_type_witness %SubAssignWith.type.342 [concrete]
// CHECK:STDOUT:   %complete_type.f66: <witness> = complete_type_witness %SubWith.type.1a3 [concrete]
// CHECK:STDOUT:   %complete_type.320: <witness> = complete_type_witness %ptr.4a5 [concrete]
// CHECK:STDOUT:   %complete_type.dc6: <witness> = complete_type_witness %SubAssignWith.type.040 [concrete]
// CHECK:STDOUT:   %SubWith.facet.aa0: %SubWith.type.bf8 = facet_value %i32, (%SubWith.impl_witness.4b1) [concrete]
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type.0f0: type = fn_type @SubWith.WithSelf.Op, @SubWith.WithSelf(%i32, %SubWith.facet.aa0) [concrete]
// CHECK:STDOUT:   %.5d1: type = fn_type_with_self_type %SubWith.WithSelf.Op.type.0f0, %SubWith.facet.aa0 [concrete]
// CHECK:STDOUT:   %Int.as.SubWith.impl.Op.specific_fn.a18: <specific function> = specific_function %Int.as.SubWith.impl.Op.c17, @Int.as.SubWith.impl.Op.1(%int_32) [concrete]
// CHECK:STDOUT:   %complete_type.1b1: <witness> = complete_type_witness %ptr.a17 [concrete]
// CHECK:STDOUT:   %SubAssignWith.assoc_type.ec0: type = assoc_entity_type @SubAssignWith, @SubAssignWith(%i32) [concrete]
// CHECK:STDOUT:   %assoc0.3e4: %SubAssignWith.assoc_type.ec0 = assoc_entity element0, imports.%Core.Op.d7d [concrete]
// CHECK:STDOUT:   %complete_type.20e: <witness> = complete_type_witness %SubAssignWith.type.d25 [concrete]
// CHECK:STDOUT:   %SubAssignWith.facet.fa5: %SubAssignWith.type.d25 = facet_value %i32, (%SubAssignWith.impl_witness.787c) [concrete]
// CHECK:STDOUT:   %SubAssignWith.WithSelf.Op.type.9e4: type = fn_type @SubAssignWith.WithSelf.Op, @SubAssignWith.WithSelf(%i32, %SubAssignWith.facet.fa5) [concrete]
// CHECK:STDOUT:   %.584: type = fn_type_with_self_type %SubAssignWith.WithSelf.Op.type.9e4, %SubAssignWith.facet.fa5 [concrete]
// CHECK:STDOUT:   %Int.as.SubAssignWith.impl.Op.type.3de1cf.2: type = fn_type @Int.as.SubAssignWith.impl.Op.1, @Int.as.SubAssignWith.impl(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %Int.as.SubAssignWith.impl.Op.6dc26f.2: %Int.as.SubAssignWith.impl.Op.type.3de1cf.2 = struct_value () [concrete]
// CHECK:STDOUT:   %Int.as.SubAssignWith.impl.Op.specific_fn.ee72a1.1: <specific function> = specific_function %Int.as.SubAssignWith.impl.Op.6dc26f.2, @Int.as.SubAssignWith.impl.Op.1(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core.import_ref.2f1: @SubWith.WithSelf.%SubWith.assoc_type (%SubWith.assoc_type.300) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @SubWith.WithSelf.%assoc1 (constants.%assoc1.f6a)]
// CHECK:STDOUT:   %Core.Op.c08: @SubWith.WithSelf.%SubWith.WithSelf.Op.type (%SubWith.WithSelf.Op.type.b2c) = import_ref Core//prelude/operators/arithmetic, Op, loaded [symbolic = @SubWith.WithSelf.%SubWith.WithSelf.Op (constants.%SubWith.WithSelf.Op.114)]
// CHECK:STDOUT:   %Core.import_ref.965: @SubAssignWith.WithSelf.%SubAssignWith.assoc_type (%SubAssignWith.assoc_type.821) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @SubAssignWith.WithSelf.%assoc0 (constants.%assoc0.d12)]
// CHECK:STDOUT:   %Core.Op.d7d: @SubAssignWith.WithSelf.%SubAssignWith.WithSelf.Op.type (%SubAssignWith.WithSelf.Op.type.4fb) = import_ref Core//prelude/operators/arithmetic, Op, loaded [symbolic = @SubAssignWith.WithSelf.%SubAssignWith.WithSelf.Op (constants.%SubAssignWith.WithSelf.Op.eb4)]
// CHECK:STDOUT:   %Core.import_ref.ebd: type = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.SubWith.impl.cd8.%Int (constants.%Int.d4bbe0.1)]
// CHECK:STDOUT:   %Core.import_ref.98f: @Int.as.SubWith.impl.cd8.%Int.as.SubWith.impl.Op.type (%Int.as.SubWith.impl.Op.type.bd9) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.SubWith.impl.cd8.%Int.as.SubWith.impl.Op (constants.%Int.as.SubWith.impl.Op.3bc)]
// CHECK:STDOUT:   %SubWith.impl_witness_table.d27 = impl_witness_table (%Core.import_ref.ebd, %Core.import_ref.98f), @Int.as.SubWith.impl.cd8 [concrete]
// CHECK:STDOUT:   %Core.import_ref.bd6b: @Int.as.SubAssignWith.impl.%Int.as.SubAssignWith.impl.Op.type.2 (%Int.as.SubAssignWith.impl.Op.type.247a8c.1) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.SubAssignWith.impl.%Int.as.SubAssignWith.impl.Op.2 (constants.%Int.as.SubAssignWith.impl.Op.98e82a.1)]
// CHECK:STDOUT:   %SubAssignWith.impl_witness_table = impl_witness_table (%Core.import_ref.bd6b), @Int.as.SubAssignWith.impl [concrete]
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
// CHECK:STDOUT:   %impl.elem1: %.0239 = impl_witness_access constants.%SubWith.impl_witness.f14, element1 [concrete = constants.%C.as.SubWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %a.ref, %impl.elem1
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %C.as.SubWith.impl.Op.call: init %C to %.loc28_26.1 = call %bound_method(%a.ref, %b.ref)
// CHECK:STDOUT:   return %C.as.SubWith.impl.Op.call to %return.param
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestAssign(%a.param: %ptr.00e, %b.param: %C) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.ref: %ptr.00e = name_ref a, %a
// CHECK:STDOUT:   %.loc36: ref %C = deref %a.ref
// CHECK:STDOUT:   %b.ref: %C = name_ref b, %b
// CHECK:STDOUT:   %impl.elem0: %.468 = impl_witness_access constants.%SubAssignWith.impl_witness.d37, element0 [concrete = constants.%C.as.SubAssignWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %.loc36, %impl.elem0
// CHECK:STDOUT:   %C.as.SubAssignWith.impl.Op.call: init %empty_tuple.type = call %bound_method(%.loc36, %b.ref)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestNamedConstraintOp(%a.param: %D, %b.param: %D) -> out %return.param: %D {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.ref: %D = name_ref a, %a
// CHECK:STDOUT:   %b.ref: %D = name_ref b, %b
// CHECK:STDOUT:   %impl.elem1: %.0d1 = impl_witness_access constants.%SubWith.impl_witness.d20, element1 [concrete = constants.%D.as.SubWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %a.ref, %impl.elem1
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %D.as.SubWith.impl.Op.call: init %D to %.loc51_41.1 = call %bound_method(%a.ref, %b.ref)
// CHECK:STDOUT:   return %D.as.SubWith.impl.Op.call to %return.param
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestNamedConstraintAssign(%a.param: %ptr.4a5, %b.param: %D) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.ref: %ptr.4a5 = name_ref a, %a
// CHECK:STDOUT:   %.loc59: ref %D = deref %a.ref
// CHECK:STDOUT:   %b.ref: %D = name_ref b, %b
// CHECK:STDOUT:   %impl.elem0: %.6a0 = impl_witness_access constants.%SubAssignWith.impl_witness.7870, element0 [concrete = constants.%D.as.SubAssignWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %.loc59, %impl.elem0
// CHECK:STDOUT:   %D.as.SubAssignWith.impl.Op.call: init %empty_tuple.type = call %bound_method(%.loc59, %b.ref)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestGenericOp(%T.loc63_19.2: %Sub.type) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SubWith.type.loc65_12.2: type = facet_type <@SubWith, @SubWith(%T.as_type.loc63_34.1)> [symbolic = %SubWith.type.loc65_12.2 (constants.%SubWith.type.659ca3.2)]
// CHECK:STDOUT:   %require_complete.loc65: <witness> = require_complete_type %SubWith.type.loc65_12.2 [symbolic = %require_complete.loc65 (constants.%require_complete.baf)]
// CHECK:STDOUT:   %SubWith.assoc_type: type = assoc_entity_type @SubWith, @SubWith(%T.as_type.loc63_34.1) [symbolic = %SubWith.assoc_type (constants.%SubWith.assoc_type.78f225.2)]
// CHECK:STDOUT:   %assoc1: @TestGenericOp.%SubWith.assoc_type (%SubWith.assoc_type.78f225.2) = assoc_entity element1, imports.%Core.Op.c08 [symbolic = %assoc1 (constants.%assoc1.1cb9e3.2)]
// CHECK:STDOUT:   %SubWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc63_19.1, @SubWith, @SubWith(%T.as_type.loc63_34.1) [symbolic = %SubWith.lookup_impl_witness (constants.%SubWith.lookup_impl_witness.783)]
// CHECK:STDOUT:   %SubWith.facet: @TestGenericOp.%SubWith.type.loc65_12.2 (%SubWith.type.659ca3.2) = facet_value %T.as_type.loc63_34.1, (%SubWith.lookup_impl_witness) [symbolic = %SubWith.facet (constants.%SubWith.facet.062)]
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type: type = fn_type @SubWith.WithSelf.Op, @SubWith.WithSelf(%T.as_type.loc63_34.1, %SubWith.facet) [symbolic = %SubWith.WithSelf.Op.type (constants.%SubWith.WithSelf.Op.type.ea0)]
// CHECK:STDOUT:   %.loc65_12.2: type = fn_type_with_self_type %SubWith.WithSelf.Op.type, %SubWith.facet [symbolic = %.loc65_12.2 (constants.%.dde)]
// CHECK:STDOUT:   %impl.elem1.loc65_12.2: @TestGenericOp.%.loc65_12.2 (%.dde) = impl_witness_access %SubWith.lookup_impl_witness, element1 [symbolic = %impl.elem1.loc65_12.2 (constants.%impl.elem1.05e)]
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2: <specific function> = specific_impl_function %impl.elem1.loc65_12.2, @SubWith.WithSelf.Op(%T.as_type.loc63_34.1, %SubWith.facet) [symbolic = %specific_impl_fn.loc65_12.2 (constants.%specific_impl_fn.078)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%a.param: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.6b5), %b.param: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.6b5)) -> out %return.param: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.6b5) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %a.ref: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.6b5) = name_ref a, %a
// CHECK:STDOUT:     %b.ref: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.6b5) = name_ref b, %b
// CHECK:STDOUT:     %SubWith.type.loc65_12.1: type = facet_type <@SubWith, @SubWith(constants.%T.as_type.6b5)> [symbolic = %SubWith.type.loc65_12.2 (constants.%SubWith.type.659ca3.2)]
// CHECK:STDOUT:     %.loc65_12.1: @TestGenericOp.%SubWith.assoc_type (%SubWith.assoc_type.78f225.2) = specific_constant imports.%Core.import_ref.2f1, @SubWith.WithSelf(constants.%T.as_type.6b5, constants.%Self.166) [symbolic = %assoc1 (constants.%assoc1.1cb9e3.2)]
// CHECK:STDOUT:     %Op.ref: @TestGenericOp.%SubWith.assoc_type (%SubWith.assoc_type.78f225.2) = name_ref Op, %.loc65_12.1 [symbolic = %assoc1 (constants.%assoc1.1cb9e3.2)]
// CHECK:STDOUT:     %impl.elem1.loc65_12.1: @TestGenericOp.%.loc65_12.2 (%.dde) = impl_witness_access constants.%SubWith.lookup_impl_witness.783, element1 [symbolic = %impl.elem1.loc65_12.2 (constants.%impl.elem1.05e)]
// CHECK:STDOUT:     %bound_method.loc65_12.1: <bound method> = bound_method %a.ref, %impl.elem1.loc65_12.1
// CHECK:STDOUT:     %specific_impl_fn.loc65_12.1: <specific function> = specific_impl_function %impl.elem1.loc65_12.1, @SubWith.WithSelf.Op(constants.%T.as_type.6b5, constants.%SubWith.facet.062) [symbolic = %specific_impl_fn.loc65_12.2 (constants.%specific_impl_fn.078)]
// CHECK:STDOUT:     %bound_method.loc65_12.2: <bound method> = bound_method %a.ref, %specific_impl_fn.loc65_12.1
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %SubWith.WithSelf.Op.call: init @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.6b5) to %.loc63_46.1 = call %bound_method.loc65_12.2(%a.ref, %b.ref)
// CHECK:STDOUT:     return %SubWith.WithSelf.Op.call to %return.param
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestGenericAssign(%T.loc69_23.2: %SubAssign.type) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SubAssignWith.type.loc71_6.2: type = facet_type <@SubAssignWith, @SubAssignWith(%T.as_type.loc69_45.1)> [symbolic = %SubAssignWith.type.loc71_6.2 (constants.%SubAssignWith.type.5b1b79.2)]
// CHECK:STDOUT:   %require_complete.loc71: <witness> = require_complete_type %SubAssignWith.type.loc71_6.2 [symbolic = %require_complete.loc71 (constants.%require_complete.5557b0.2)]
// CHECK:STDOUT:   %SubAssignWith.assoc_type: type = assoc_entity_type @SubAssignWith, @SubAssignWith(%T.as_type.loc69_45.1) [symbolic = %SubAssignWith.assoc_type (constants.%SubAssignWith.assoc_type.9feac7.2)]
// CHECK:STDOUT:   %assoc0: @TestGenericAssign.%SubAssignWith.assoc_type (%SubAssignWith.assoc_type.9feac7.2) = assoc_entity element0, imports.%Core.Op.d7d [symbolic = %assoc0 (constants.%assoc0.f75b45.2)]
// CHECK:STDOUT:   %SubAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc69_23.1, @SubAssignWith, @SubAssignWith(%T.as_type.loc69_45.1) [symbolic = %SubAssignWith.lookup_impl_witness (constants.%SubAssignWith.lookup_impl_witness)]
// CHECK:STDOUT:   %SubAssignWith.facet: @TestGenericAssign.%SubAssignWith.type.loc71_6.2 (%SubAssignWith.type.5b1b79.2) = facet_value %T.as_type.loc69_45.1, (%SubAssignWith.lookup_impl_witness) [symbolic = %SubAssignWith.facet (constants.%SubAssignWith.facet.d0b)]
// CHECK:STDOUT:   %SubAssignWith.WithSelf.Op.type: type = fn_type @SubAssignWith.WithSelf.Op, @SubAssignWith.WithSelf(%T.as_type.loc69_45.1, %SubAssignWith.facet) [symbolic = %SubAssignWith.WithSelf.Op.type (constants.%SubAssignWith.WithSelf.Op.type.518)]
// CHECK:STDOUT:   %.loc71_6.2: type = fn_type_with_self_type %SubAssignWith.WithSelf.Op.type, %SubAssignWith.facet [symbolic = %.loc71_6.2 (constants.%.d45)]
// CHECK:STDOUT:   %impl.elem0.loc71_6.2: @TestGenericAssign.%.loc71_6.2 (%.d45) = impl_witness_access %SubAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc71_6.2 (constants.%impl.elem0.167)]
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2: <specific function> = specific_impl_function %impl.elem0.loc71_6.2, @SubAssignWith.WithSelf.Op(%T.as_type.loc69_45.1, %SubAssignWith.facet) [symbolic = %specific_impl_fn.loc71_6.2 (constants.%specific_impl_fn.4c5)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%a.param: @TestGenericAssign.%ptr.loc69_45.1 (%ptr.3fa), %b.param: @TestGenericAssign.%T.as_type.loc69_45.1 (%T.as_type.aef)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %a.ref: @TestGenericAssign.%ptr.loc69_45.1 (%ptr.3fa) = name_ref a, %a
// CHECK:STDOUT:     %.loc71_3: ref @TestGenericAssign.%T.as_type.loc69_45.1 (%T.as_type.aef) = deref %a.ref
// CHECK:STDOUT:     %b.ref: @TestGenericAssign.%T.as_type.loc69_45.1 (%T.as_type.aef) = name_ref b, %b
// CHECK:STDOUT:     %SubAssignWith.type.loc71_6.1: type = facet_type <@SubAssignWith, @SubAssignWith(constants.%T.as_type.aef)> [symbolic = %SubAssignWith.type.loc71_6.2 (constants.%SubAssignWith.type.5b1b79.2)]
// CHECK:STDOUT:     %.loc71_6.1: @TestGenericAssign.%SubAssignWith.assoc_type (%SubAssignWith.assoc_type.9feac7.2) = specific_constant imports.%Core.import_ref.965, @SubAssignWith.WithSelf(constants.%T.as_type.aef, constants.%Self.214) [symbolic = %assoc0 (constants.%assoc0.f75b45.2)]
// CHECK:STDOUT:     %Op.ref: @TestGenericAssign.%SubAssignWith.assoc_type (%SubAssignWith.assoc_type.9feac7.2) = name_ref Op, %.loc71_6.1 [symbolic = %assoc0 (constants.%assoc0.f75b45.2)]
// CHECK:STDOUT:     %impl.elem0.loc71_6.1: @TestGenericAssign.%.loc71_6.2 (%.d45) = impl_witness_access constants.%SubAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc71_6.2 (constants.%impl.elem0.167)]
// CHECK:STDOUT:     %bound_method.loc71_6.1: <bound method> = bound_method %.loc71_3, %impl.elem0.loc71_6.1
// CHECK:STDOUT:     %specific_impl_fn.loc71_6.1: <specific function> = specific_impl_function %impl.elem0.loc71_6.1, @SubAssignWith.WithSelf.Op(constants.%T.as_type.aef, constants.%SubAssignWith.facet.d0b) [symbolic = %specific_impl_fn.loc71_6.2 (constants.%specific_impl_fn.4c5)]
// CHECK:STDOUT:     %bound_method.loc71_6.2: <bound method> = bound_method %.loc71_3, %specific_impl_fn.loc71_6.1
// CHECK:STDOUT:     %SubAssignWith.WithSelf.Op.call: init %empty_tuple.type = call %bound_method.loc71_6.2(%.loc71_3, %b.ref)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%T.287) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.ed7
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%T.287
// CHECK:STDOUT:   %T.as_type.loc63_34.1 => constants.%T.as_type.6b5
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.303
// CHECK:STDOUT:   %a.param_patt.loc63_32.2 => constants.%a.param_patt.d20
// CHECK:STDOUT:   %a.patt.loc63_32.2 => constants.%a.patt.cf1
// CHECK:STDOUT:   %b.param_patt.loc63_38.2 => constants.%b.param_patt.b1b
// CHECK:STDOUT:   %b.patt.loc63_38.2 => constants.%b.patt.9f9
// CHECK:STDOUT:   %.loc63_46.2 => constants.%.1e4
// CHECK:STDOUT:   %return.param_patt.loc63_46.2 => constants.%return.param_patt.4d7
// CHECK:STDOUT:   %return.patt.loc63_43.2 => constants.%return.patt.acb
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%T.77c) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.f68
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%T.77c
// CHECK:STDOUT:   %T.as_type.loc69_45.1 => constants.%T.as_type.aef
// CHECK:STDOUT:   %ptr.loc69_45.1 => constants.%ptr.3fa
// CHECK:STDOUT:   %pattern_type.loc69_42 => constants.%pattern_type.33c
// CHECK:STDOUT:   %a.param_patt.loc69_42.2 => constants.%a.param_patt.ab2
// CHECK:STDOUT:   %a.patt.loc69_42.2 => constants.%a.patt.7bf
// CHECK:STDOUT:   %pattern_type.loc69_49 => constants.%pattern_type.81f
// CHECK:STDOUT:   %b.param_patt.loc69_49.2 => constants.%b.param_patt.1ed
// CHECK:STDOUT:   %b.patt.loc69_49.2 => constants.%b.patt.ae1
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%Sub.facet.2bd) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.ed7
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%Sub.facet.2bd
// CHECK:STDOUT:   %T.as_type.loc63_34.1 => constants.%C
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.4a7
// CHECK:STDOUT:   %a.param_patt.loc63_32.2 => constants.%a.param_patt.2a5
// CHECK:STDOUT:   %a.patt.loc63_32.2 => constants.%a.patt.a30
// CHECK:STDOUT:   %b.param_patt.loc63_38.2 => constants.%b.param_patt.45f
// CHECK:STDOUT:   %b.patt.loc63_38.2 => constants.%b.patt.562
// CHECK:STDOUT:   %.loc63_46.2 => constants.%.79c3
// CHECK:STDOUT:   %return.param_patt.loc63_46.2 => constants.%return.param_patt.415
// CHECK:STDOUT:   %return.patt.loc63_43.2 => constants.%return.patt.340
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc63 => constants.%complete_type.357
// CHECK:STDOUT:   %SubWith.type.loc65_12.2 => constants.%SubWith.type.301
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.21f
// CHECK:STDOUT:   %SubWith.assoc_type => constants.%SubWith.assoc_type.4d9
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.390
// CHECK:STDOUT:   %SubWith.lookup_impl_witness => constants.%SubWith.impl_witness.f14
// CHECK:STDOUT:   %SubWith.facet => constants.%SubWith.facet.07a
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type => constants.%SubWith.WithSelf.Op.type.511
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.0239
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%C.as.SubWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%C.as.SubWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%SubAssign.facet.9d8) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.f68
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%SubAssign.facet.9d8
// CHECK:STDOUT:   %T.as_type.loc69_45.1 => constants.%C
// CHECK:STDOUT:   %ptr.loc69_45.1 => constants.%ptr.00e
// CHECK:STDOUT:   %pattern_type.loc69_42 => constants.%pattern_type.842
// CHECK:STDOUT:   %a.param_patt.loc69_42.2 => constants.%a.param_patt.4fa
// CHECK:STDOUT:   %a.patt.loc69_42.2 => constants.%a.patt.eba
// CHECK:STDOUT:   %pattern_type.loc69_49 => constants.%pattern_type.4a7
// CHECK:STDOUT:   %b.param_patt.loc69_49.2 => constants.%b.param_patt.45f
// CHECK:STDOUT:   %b.patt.loc69_49.2 => constants.%b.patt.562
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc69_42 => constants.%complete_type.a56
// CHECK:STDOUT:   %require_complete.loc69_49 => constants.%complete_type.357
// CHECK:STDOUT:   %SubAssignWith.type.loc71_6.2 => constants.%SubAssignWith.type.342
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.e4a
// CHECK:STDOUT:   %SubAssignWith.assoc_type => constants.%SubAssignWith.assoc_type.4d8
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.a46
// CHECK:STDOUT:   %SubAssignWith.lookup_impl_witness => constants.%SubAssignWith.impl_witness.d37
// CHECK:STDOUT:   %SubAssignWith.facet => constants.%SubAssignWith.facet.f04
// CHECK:STDOUT:   %SubAssignWith.WithSelf.Op.type => constants.%SubAssignWith.WithSelf.Op.type.e54
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.468
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%C.as.SubAssignWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%C.as.SubAssignWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%Sub.facet.54d) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.ed7
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%Sub.facet.54d
// CHECK:STDOUT:   %T.as_type.loc63_34.1 => constants.%D
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.331
// CHECK:STDOUT:   %a.param_patt.loc63_32.2 => constants.%a.param_patt.d0e
// CHECK:STDOUT:   %a.patt.loc63_32.2 => constants.%a.patt.ec5
// CHECK:STDOUT:   %b.param_patt.loc63_38.2 => constants.%b.param_patt.110
// CHECK:STDOUT:   %b.patt.loc63_38.2 => constants.%b.patt.14c
// CHECK:STDOUT:   %.loc63_46.2 => constants.%.84d
// CHECK:STDOUT:   %return.param_patt.loc63_46.2 => constants.%return.param_patt.835
// CHECK:STDOUT:   %return.patt.loc63_43.2 => constants.%return.patt.5ef
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc63 => constants.%complete_type.357
// CHECK:STDOUT:   %SubWith.type.loc65_12.2 => constants.%SubWith.type.1a3
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.f66
// CHECK:STDOUT:   %SubWith.assoc_type => constants.%SubWith.assoc_type.12c
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.cd6
// CHECK:STDOUT:   %SubWith.lookup_impl_witness => constants.%SubWith.impl_witness.d20
// CHECK:STDOUT:   %SubWith.facet => constants.%SubWith.facet.139
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type => constants.%SubWith.WithSelf.Op.type.335
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.0d1
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%D.as.SubWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%D.as.SubWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%SubAssign.facet.138) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.f68
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%SubAssign.facet.138
// CHECK:STDOUT:   %T.as_type.loc69_45.1 => constants.%D
// CHECK:STDOUT:   %ptr.loc69_45.1 => constants.%ptr.4a5
// CHECK:STDOUT:   %pattern_type.loc69_42 => constants.%pattern_type.ceb
// CHECK:STDOUT:   %a.param_patt.loc69_42.2 => constants.%a.param_patt.609
// CHECK:STDOUT:   %a.patt.loc69_42.2 => constants.%a.patt.fac
// CHECK:STDOUT:   %pattern_type.loc69_49 => constants.%pattern_type.331
// CHECK:STDOUT:   %b.param_patt.loc69_49.2 => constants.%b.param_patt.110
// CHECK:STDOUT:   %b.patt.loc69_49.2 => constants.%b.patt.14c
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc69_42 => constants.%complete_type.320
// CHECK:STDOUT:   %require_complete.loc69_49 => constants.%complete_type.357
// CHECK:STDOUT:   %SubAssignWith.type.loc71_6.2 => constants.%SubAssignWith.type.040
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.dc6
// CHECK:STDOUT:   %SubAssignWith.assoc_type => constants.%SubAssignWith.assoc_type.3bb
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.fff
// CHECK:STDOUT:   %SubAssignWith.lookup_impl_witness => constants.%SubAssignWith.impl_witness.7870
// CHECK:STDOUT:   %SubAssignWith.facet => constants.%SubAssignWith.facet.cd2
// CHECK:STDOUT:   %SubAssignWith.WithSelf.Op.type => constants.%SubAssignWith.WithSelf.Op.type.660
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.6a0
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%D.as.SubAssignWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%D.as.SubAssignWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%Sub.facet.be4) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.ed7
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%Sub.facet.be4
// CHECK:STDOUT:   %T.as_type.loc63_34.1 => constants.%i32
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.d94
// CHECK:STDOUT:   %a.param_patt.loc63_32.2 => constants.%a.param_patt.076
// CHECK:STDOUT:   %a.patt.loc63_32.2 => constants.%a.patt.96f
// CHECK:STDOUT:   %b.param_patt.loc63_38.2 => constants.%b.param_patt.1a2
// CHECK:STDOUT:   %b.patt.loc63_38.2 => constants.%b.patt.3ca
// CHECK:STDOUT:   %.loc63_46.2 => constants.%.0b3
// CHECK:STDOUT:   %return.param_patt.loc63_46.2 => constants.%return.param_patt.299
// CHECK:STDOUT:   %return.patt.loc63_43.2 => constants.%return.patt.6fa
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc63 => constants.%complete_type.f8a
// CHECK:STDOUT:   %SubWith.type.loc65_12.2 => constants.%SubWith.type.bf8
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.dc1
// CHECK:STDOUT:   %SubWith.assoc_type => constants.%SubWith.assoc_type.9b6
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.2ea
// CHECK:STDOUT:   %SubWith.lookup_impl_witness => constants.%SubWith.impl_witness.4b1
// CHECK:STDOUT:   %SubWith.facet => constants.%SubWith.facet.aa0
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type => constants.%SubWith.WithSelf.Op.type.0f0
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.5d1
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%Int.as.SubWith.impl.Op.c17
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%Int.as.SubWith.impl.Op.specific_fn.a18
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%SubAssign.facet.012) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.f68
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%SubAssign.facet.012
// CHECK:STDOUT:   %T.as_type.loc69_45.1 => constants.%i32
// CHECK:STDOUT:   %ptr.loc69_45.1 => constants.%ptr.a17
// CHECK:STDOUT:   %pattern_type.loc69_42 => constants.%pattern_type.7dc
// CHECK:STDOUT:   %a.param_patt.loc69_42.2 => constants.%a.param_patt.977
// CHECK:STDOUT:   %a.patt.loc69_42.2 => constants.%a.patt.b70
// CHECK:STDOUT:   %pattern_type.loc69_49 => constants.%pattern_type.d94
// CHECK:STDOUT:   %b.param_patt.loc69_49.2 => constants.%b.param_patt.1a2
// CHECK:STDOUT:   %b.patt.loc69_49.2 => constants.%b.patt.3ca
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc69_42 => constants.%complete_type.1b1
// CHECK:STDOUT:   %require_complete.loc69_49 => constants.%complete_type.f8a
// CHECK:STDOUT:   %SubAssignWith.type.loc71_6.2 => constants.%SubAssignWith.type.d25
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.20e
// CHECK:STDOUT:   %SubAssignWith.assoc_type => constants.%SubAssignWith.assoc_type.ec0
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.3e4
// CHECK:STDOUT:   %SubAssignWith.lookup_impl_witness => constants.%SubAssignWith.impl_witness.787c
// CHECK:STDOUT:   %SubAssignWith.facet => constants.%SubAssignWith.facet.fa5
// CHECK:STDOUT:   %SubAssignWith.WithSelf.Op.type => constants.%SubAssignWith.WithSelf.Op.type.9e4
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.584
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%Int.as.SubAssignWith.impl.Op.6dc26f.2
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%Int.as.SubAssignWith.impl.Op.specific_fn.ee72a1.1
// CHECK:STDOUT: }
// CHECK:STDOUT:
