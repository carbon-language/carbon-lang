// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/full.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/operators/overloaded/mod.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/operators/overloaded/mod.carbon

// This file was generated from binary_op.carbon.tmpl. Run make_tests.sh to regenerate.

package User;

class C {};

impl C as Core.ModWith(C) where .Result = C {
  fn Op(unused self: C, unused other: C) -> C {
    return {};
  }
}
impl C as Core.ModAssignWith(C) {
  fn Op(unused ref self: C, unused other: C) {}
}

fn TestOp(a: C, b: C) -> C {
  //@dump-sem-ir-begin
  return a % b;
  //@dump-sem-ir-end
}

fn TestAssign(a: C*, b: C) {
  //@dump-sem-ir-begin
  *a %= b;
  //@dump-sem-ir-end
}

class D {};

impl D as Core.Mod {
  fn Op(unused self: D, unused other: D) -> D {
    return {};
  }
}
impl D as Core.ModAssign {
  fn Op(unused ref self: D, unused other: D) {}
}

fn TestNamedConstraintOp(a: D, b: D) -> D {
  //@dump-sem-ir-begin
  return a % b;
  //@dump-sem-ir-end
}

fn TestNamedConstraintAssign(a: D*, b: D) {
  //@dump-sem-ir-begin
  *a %= b;
  //@dump-sem-ir-end
}

fn TestGenericOp[T: Core.Mod](a: T, b: T) -> T {
  //@dump-sem-ir-begin
  return a % b;
  //@dump-sem-ir-end
}

fn TestGenericAssign[T: Core.ModAssign](a: T*, b: T) {
  //@dump-sem-ir-begin
  *a %= b;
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

// CHECK:STDOUT: --- mod.carbon = $mod
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %C: type = class_type @C [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %complete_type.357: <witness> = complete_type_witness %empty_struct_type [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %Other: type = symbolic_binding Other, 0 [symbolic]
// CHECK:STDOUT:   %ModWith.type.412: type = facet_type <@ModWith, @ModWith(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.92d: %ModWith.type.412 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %ModWith.assoc_type.1f1: type = assoc_entity_type @ModWith, @ModWith(%Other) [symbolic]
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type.429: type = fn_type @ModWith.WithSelf.Op, @ModWith.WithSelf(%Other, %Self.92d) [symbolic]
// CHECK:STDOUT:   %ModWith.WithSelf.Op.47b: %ModWith.WithSelf.Op.type.429 = struct_value () [symbolic]
// CHECK:STDOUT:   %ModWith.type.21d: type = facet_type <@ModWith, @ModWith(%C)> [concrete]
// CHECK:STDOUT:   %ModWith.assoc_type.828: type = assoc_entity_type @ModWith, @ModWith(%C) [concrete]
// CHECK:STDOUT:   %assoc1.b9f: %ModWith.assoc_type.828 = assoc_entity element1, imports.%Core.import_ref.60dd [concrete]
// CHECK:STDOUT:   %ModWith.impl_witness.6c5: <witness> = impl_witness @C.as.ModWith.impl.%ModWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %pattern_type.4a7: type = pattern_type %C [concrete]
// CHECK:STDOUT:   %.79c: Core.Form = init_form %C [concrete]
// CHECK:STDOUT:   %return.param_patt.415: %pattern_type.4a7 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.340: %pattern_type.4a7 = return_slot_pattern %return.param_patt.415, %C [concrete]
// CHECK:STDOUT:   %C.as.ModWith.impl.Op.type: type = fn_type @C.as.ModWith.impl.Op [concrete]
// CHECK:STDOUT:   %C.as.ModWith.impl.Op: %C.as.ModWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %ModWith.facet.e87: %ModWith.type.21d = facet_value %C, (%ModWith.impl_witness.6c5) [concrete]
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type.a17: type = fn_type @ModWith.WithSelf.Op, @ModWith.WithSelf(%C, %ModWith.facet.e87) [concrete]
// CHECK:STDOUT:   %ModAssignWith.type.e8e: type = facet_type <@ModAssignWith, @ModAssignWith(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.01b: %ModAssignWith.type.e8e = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %ModAssignWith.assoc_type.01d: type = assoc_entity_type @ModAssignWith, @ModAssignWith(%Other) [symbolic]
// CHECK:STDOUT:   %ModAssignWith.WithSelf.Op.type.94c: type = fn_type @ModAssignWith.WithSelf.Op, @ModAssignWith.WithSelf(%Other, %Self.01b) [symbolic]
// CHECK:STDOUT:   %ModAssignWith.WithSelf.Op.68b: %ModAssignWith.WithSelf.Op.type.94c = struct_value () [symbolic]
// CHECK:STDOUT:   %ModAssignWith.type.ba7: type = facet_type <@ModAssignWith, @ModAssignWith(%C)> [concrete]
// CHECK:STDOUT:   %ModAssignWith.impl_witness.3fb: <witness> = impl_witness @C.as.ModAssignWith.impl.%ModAssignWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %ModAssignWith.assoc_type.183: type = assoc_entity_type @ModAssignWith, @ModAssignWith(%C) [concrete]
// CHECK:STDOUT:   %assoc0.ac8: %ModAssignWith.assoc_type.183 = assoc_entity element0, imports.%Core.import_ref.407 [concrete]
// CHECK:STDOUT:   %C.as.ModAssignWith.impl.Op.type: type = fn_type @C.as.ModAssignWith.impl.Op [concrete]
// CHECK:STDOUT:   %C.as.ModAssignWith.impl.Op: %C.as.ModAssignWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %ModAssignWith.facet.ac9: %ModAssignWith.type.ba7 = facet_value %C, (%ModAssignWith.impl_witness.3fb) [concrete]
// CHECK:STDOUT:   %ModAssignWith.WithSelf.Op.type.e60: type = fn_type @ModAssignWith.WithSelf.Op, @ModAssignWith.WithSelf(%C, %ModAssignWith.facet.ac9) [concrete]
// CHECK:STDOUT:   %a.param_patt.2a5: %pattern_type.4a7 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.a30: %pattern_type.4a7 = wrapper_binding_pattern a, %a.param_patt.2a5 [concrete]
// CHECK:STDOUT:   %b.param_patt.45f: %pattern_type.4a7 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.562: %pattern_type.4a7 = wrapper_binding_pattern b, %b.param_patt.45f [concrete]
// CHECK:STDOUT:   %assoc1.21d: %ModWith.assoc_type.1f1 = assoc_entity element1, imports.%Core.import_ref.7f6 [symbolic]
// CHECK:STDOUT:   %.173: type = fn_type_with_self_type %ModWith.WithSelf.Op.type.a17, %ModWith.facet.e87 [concrete]
// CHECK:STDOUT:   %ptr.00e: type = ptr_type %C [concrete]
// CHECK:STDOUT:   %pattern_type.842: type = pattern_type %ptr.00e [concrete]
// CHECK:STDOUT:   %a.param_patt.4fa: %pattern_type.842 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.eba: %pattern_type.842 = wrapper_binding_pattern a, %a.param_patt.4fa [concrete]
// CHECK:STDOUT:   %assoc0.bfa: %ModAssignWith.assoc_type.01d = assoc_entity element0, imports.%Core.import_ref.513 [symbolic]
// CHECK:STDOUT:   %.335: type = fn_type_with_self_type %ModAssignWith.WithSelf.Op.type.e60, %ModAssignWith.facet.ac9 [concrete]
// CHECK:STDOUT:   %D: type = class_type @D [concrete]
// CHECK:STDOUT:   %Mod.type: type = facet_type <@Mod> [concrete]
// CHECK:STDOUT:   %ModWith.impl_witness.791: <witness> = impl_witness @D.as.ModWith.impl.%ModWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %pattern_type.331: type = pattern_type %D [concrete]
// CHECK:STDOUT:   %.84d: Core.Form = init_form %D [concrete]
// CHECK:STDOUT:   %return.param_patt.835: %pattern_type.331 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.5ef: %pattern_type.331 = return_slot_pattern %return.param_patt.835, %D [concrete]
// CHECK:STDOUT:   %D.as.ModWith.impl.Op.type: type = fn_type @D.as.ModWith.impl.Op [concrete]
// CHECK:STDOUT:   %D.as.ModWith.impl.Op: %D.as.ModWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %ModWith.type.68a: type = facet_type <@ModWith, @ModWith(%D)> [concrete]
// CHECK:STDOUT:   %ModWith.facet.650: %ModWith.type.68a = facet_value %D, (%ModWith.impl_witness.791) [concrete]
// CHECK:STDOUT:   %ModWith.assoc_type.53e: type = assoc_entity_type @ModWith, @ModWith(%D) [concrete]
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type.427: type = fn_type @ModWith.WithSelf.Op, @ModWith.WithSelf(%D, %ModWith.facet.650) [concrete]
// CHECK:STDOUT:   %assoc1.6a4: %ModWith.assoc_type.53e = assoc_entity element1, imports.%Core.import_ref.60dd [concrete]
// CHECK:STDOUT:   %ModAssign.type: type = facet_type <@ModAssign> [concrete]
// CHECK:STDOUT:   %ModAssignWith.impl_witness.75f: <witness> = impl_witness @D.as.ModAssignWith.impl.%ModAssignWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %D.as.ModAssignWith.impl.Op.type: type = fn_type @D.as.ModAssignWith.impl.Op [concrete]
// CHECK:STDOUT:   %D.as.ModAssignWith.impl.Op: %D.as.ModAssignWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %ModAssignWith.type.d45: type = facet_type <@ModAssignWith, @ModAssignWith(%D)> [concrete]
// CHECK:STDOUT:   %ModAssignWith.facet.21c: %ModAssignWith.type.d45 = facet_value %D, (%ModAssignWith.impl_witness.75f) [concrete]
// CHECK:STDOUT:   %ModAssignWith.WithSelf.Op.type.f91: type = fn_type @ModAssignWith.WithSelf.Op, @ModAssignWith.WithSelf(%D, %ModAssignWith.facet.21c) [concrete]
// CHECK:STDOUT:   %ModAssignWith.assoc_type.d05: type = assoc_entity_type @ModAssignWith, @ModAssignWith(%D) [concrete]
// CHECK:STDOUT:   %assoc0.b41: %ModAssignWith.assoc_type.d05 = assoc_entity element0, imports.%Core.import_ref.407 [concrete]
// CHECK:STDOUT:   %a.param_patt.d0e: %pattern_type.331 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.ec5: %pattern_type.331 = wrapper_binding_pattern a, %a.param_patt.d0e [concrete]
// CHECK:STDOUT:   %b.param_patt.110: %pattern_type.331 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.14c: %pattern_type.331 = wrapper_binding_pattern b, %b.param_patt.110 [concrete]
// CHECK:STDOUT:   %.7f4: type = fn_type_with_self_type %ModWith.WithSelf.Op.type.427, %ModWith.facet.650 [concrete]
// CHECK:STDOUT:   %ptr.4a5: type = ptr_type %D [concrete]
// CHECK:STDOUT:   %pattern_type.ceb: type = pattern_type %ptr.4a5 [concrete]
// CHECK:STDOUT:   %a.param_patt.609: %pattern_type.ceb = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.fac: %pattern_type.ceb = wrapper_binding_pattern a, %a.param_patt.609 [concrete]
// CHECK:STDOUT:   %.251: type = fn_type_with_self_type %ModAssignWith.WithSelf.Op.type.f91, %ModAssignWith.facet.21c [concrete]
// CHECK:STDOUT:   %pattern_type.9de: type = pattern_type %Mod.type [concrete]
// CHECK:STDOUT:   %T.patt.0f0: %pattern_type.9de = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.4b6: %Mod.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.501: type = facet_access_type %T.4b6 [symbolic]
// CHECK:STDOUT:   %pattern_type.cbe: type = pattern_type %T.as_type.501 [symbolic]
// CHECK:STDOUT:   %a.param_patt.cb7: %pattern_type.cbe = value_param_pattern [symbolic]
// CHECK:STDOUT:   %a.patt.d61: %pattern_type.cbe = wrapper_binding_pattern a, %a.param_patt.cb7 [symbolic]
// CHECK:STDOUT:   %b.param_patt.0fa: %pattern_type.cbe = value_param_pattern [symbolic]
// CHECK:STDOUT:   %b.patt.171: %pattern_type.cbe = wrapper_binding_pattern b, %b.param_patt.0fa [symbolic]
// CHECK:STDOUT:   %.d86: Core.Form = init_form %T.as_type.501 [symbolic]
// CHECK:STDOUT:   %return.param_patt.52c: %pattern_type.cbe = out_param_pattern [symbolic]
// CHECK:STDOUT:   %return.patt.73d: %pattern_type.cbe = return_slot_pattern %return.param_patt.52c, %T.as_type.501 [symbolic]
// CHECK:STDOUT:   %ModWith.type.cda318.2: type = facet_type <@ModWith, @ModWith(%T.as_type.501)> [symbolic]
// CHECK:STDOUT:   %ModWith.assoc_type.4d253b.2: type = assoc_entity_type @ModWith, @ModWith(%T.as_type.501) [symbolic]
// CHECK:STDOUT:   %assoc1.dd7e1a.2: %ModWith.assoc_type.4d253b.2 = assoc_entity element1, imports.%Core.import_ref.60dd [symbolic]
// CHECK:STDOUT:   %require_complete.7f5: <witness> = require_complete_type %ModWith.type.cda318.2 [symbolic]
// CHECK:STDOUT:   %ModWith.lookup_impl_witness.969594.2: <witness> = lookup_impl_witness %T.4b6, @ModWith, @ModWith(%T.as_type.501) [symbolic]
// CHECK:STDOUT:   %ModWith.facet.cf2: %ModWith.type.cda318.2 = facet_value %T.as_type.501, (%ModWith.lookup_impl_witness.969594.2) [symbolic]
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type.3a2: type = fn_type @ModWith.WithSelf.Op, @ModWith.WithSelf(%T.as_type.501, %ModWith.facet.cf2) [symbolic]
// CHECK:STDOUT:   %.fcf: type = fn_type_with_self_type %ModWith.WithSelf.Op.type.3a2, %ModWith.facet.cf2 [symbolic]
// CHECK:STDOUT:   %impl.elem1.fee: %.fcf = impl_witness_access %ModWith.lookup_impl_witness.969594.2, element1 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.bf7: <specific function> = specific_impl_function %impl.elem1.fee, @ModWith.WithSelf.Op(%T.as_type.501, %ModWith.facet.cf2) [symbolic]
// CHECK:STDOUT:   %pattern_type.ccf: type = pattern_type %ModAssign.type [concrete]
// CHECK:STDOUT:   %T.patt.6b7: %pattern_type.ccf = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.f01: %ModAssign.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.b0b: type = facet_access_type %T.f01 [symbolic]
// CHECK:STDOUT:   %ptr.5e2: type = ptr_type %T.as_type.b0b [symbolic]
// CHECK:STDOUT:   %pattern_type.04f: type = pattern_type %ptr.5e2 [symbolic]
// CHECK:STDOUT:   %a.param_patt.9ef: %pattern_type.04f = value_param_pattern [symbolic]
// CHECK:STDOUT:   %a.patt.27e: %pattern_type.04f = wrapper_binding_pattern a, %a.param_patt.9ef [symbolic]
// CHECK:STDOUT:   %pattern_type.d1f: type = pattern_type %T.as_type.b0b [symbolic]
// CHECK:STDOUT:   %b.param_patt.57b: %pattern_type.d1f = value_param_pattern [symbolic]
// CHECK:STDOUT:   %b.patt.6df: %pattern_type.d1f = wrapper_binding_pattern b, %b.param_patt.57b [symbolic]
// CHECK:STDOUT:   %ModAssignWith.type.17ab8c.2: type = facet_type <@ModAssignWith, @ModAssignWith(%T.as_type.b0b)> [symbolic]
// CHECK:STDOUT:   %ModAssignWith.assoc_type.8bebfc.2: type = assoc_entity_type @ModAssignWith, @ModAssignWith(%T.as_type.b0b) [symbolic]
// CHECK:STDOUT:   %assoc0.2f6b7b.2: %ModAssignWith.assoc_type.8bebfc.2 = assoc_entity element0, imports.%Core.import_ref.407 [symbolic]
// CHECK:STDOUT:   %require_complete.15075a.2: <witness> = require_complete_type %ModAssignWith.type.17ab8c.2 [symbolic]
// CHECK:STDOUT:   %ModAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.f01, @ModAssignWith, @ModAssignWith(%T.as_type.b0b) [symbolic]
// CHECK:STDOUT:   %ModAssignWith.facet.441: %ModAssignWith.type.17ab8c.2 = facet_value %T.as_type.b0b, (%ModAssignWith.lookup_impl_witness) [symbolic]
// CHECK:STDOUT:   %ModAssignWith.WithSelf.Op.type.071: type = fn_type @ModAssignWith.WithSelf.Op, @ModAssignWith.WithSelf(%T.as_type.b0b, %ModAssignWith.facet.441) [symbolic]
// CHECK:STDOUT:   %.ba7: type = fn_type_with_self_type %ModAssignWith.WithSelf.Op.type.071, %ModAssignWith.facet.441 [symbolic]
// CHECK:STDOUT:   %impl.elem0.458: %.ba7 = impl_witness_access %ModAssignWith.lookup_impl_witness, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.7dd: <specific function> = specific_impl_function %impl.elem0.458, @ModAssignWith.WithSelf.Op(%T.as_type.b0b, %ModAssignWith.facet.441) [symbolic]
// CHECK:STDOUT:   %int_32: Core.IntLiteral = int_value 32 [concrete]
// CHECK:STDOUT:   %N: Core.IntLiteral = symbolic_binding N, 0 [symbolic]
// CHECK:STDOUT:   %Int.d4bbe0.1: type = class_type @Int, @Int(%N) [symbolic]
// CHECK:STDOUT:   %i32: type = class_type @Int, @Int(%int_32) [concrete]
// CHECK:STDOUT:   %pattern_type.d94: type = pattern_type %i32 [concrete]
// CHECK:STDOUT:   %ptr.a17: type = ptr_type %i32 [concrete]
// CHECK:STDOUT:   %pattern_type.7dc: type = pattern_type %ptr.a17 [concrete]
// CHECK:STDOUT:   %i32.builtin: type = int_type signed, %int_32 [concrete]
// CHECK:STDOUT:   %complete_type.f8a: <witness> = complete_type_witness %i32.builtin [concrete]
// CHECK:STDOUT:   %Mod.facet.69a: %Mod.type = facet_value %C, (%ModWith.impl_witness.6c5) [concrete]
// CHECK:STDOUT:   %ModAssign.facet.434: %ModAssign.type = facet_value %C, (%ModAssignWith.impl_witness.3fb) [concrete]
// CHECK:STDOUT:   %Mod.facet.a13: %Mod.type = facet_value %D, (%ModWith.impl_witness.791) [concrete]
// CHECK:STDOUT:   %ModAssign.facet.976: %ModAssign.type = facet_value %D, (%ModAssignWith.impl_witness.75f) [concrete]
// CHECK:STDOUT:   %Int.as.ModWith.impl.Op.type.ae4: type = fn_type @Int.as.ModWith.impl.Op.1, @Int.as.ModWith.impl.c29(%N) [symbolic]
// CHECK:STDOUT:   %Int.as.ModWith.impl.Op.99d: %Int.as.ModWith.impl.Op.type.ae4 = struct_value () [symbolic]
// CHECK:STDOUT:   %ImplicitAs.type.2af437.1: type = facet_type <@ImplicitAs, @ImplicitAs(%Int.d4bbe0.1)> [symbolic]
// CHECK:STDOUT:   %U.4e4: %ImplicitAs.type.2af437.1 = symbolic_binding U, 1 [symbolic]
// CHECK:STDOUT:   %ModWith.type.8e8: type = facet_type <@ModWith, @ModWith(%i32)> [concrete]
// CHECK:STDOUT:   %ModWith.impl_witness.44f: <witness> = impl_witness imports.%ModWith.impl_witness_table.25b, @Int.as.ModWith.impl.c29(%int_32) [concrete]
// CHECK:STDOUT:   %ModWith.assoc_type.61d: type = assoc_entity_type @ModWith, @ModWith(%i32) [concrete]
// CHECK:STDOUT:   %assoc1.991: %ModWith.assoc_type.61d = assoc_entity element1, imports.%Core.import_ref.60dd [concrete]
// CHECK:STDOUT:   %complete_type.e58: <witness> = complete_type_witness %ModWith.type.8e8 [concrete]
// CHECK:STDOUT:   %Int.as.ModWith.impl.Op.type.1ca: type = fn_type @Int.as.ModWith.impl.Op.1, @Int.as.ModWith.impl.c29(%int_32) [concrete]
// CHECK:STDOUT:   %Int.as.ModWith.impl.Op.233: %Int.as.ModWith.impl.Op.type.1ca = struct_value () [concrete]
// CHECK:STDOUT:   %Mod.facet.9ee: %Mod.type = facet_value %i32, (%ModWith.impl_witness.44f) [concrete]
// CHECK:STDOUT:   %a.param_patt.076: %pattern_type.d94 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.96f: %pattern_type.d94 = wrapper_binding_pattern a, %a.param_patt.076 [concrete]
// CHECK:STDOUT:   %b.param_patt.1a2: %pattern_type.d94 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.3ca: %pattern_type.d94 = wrapper_binding_pattern b, %b.param_patt.1a2 [concrete]
// CHECK:STDOUT:   %.0b3: Core.Form = init_form %i32 [concrete]
// CHECK:STDOUT:   %return.param_patt.299: %pattern_type.d94 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.6fa: %pattern_type.d94 = return_slot_pattern %return.param_patt.299, %i32 [concrete]
// CHECK:STDOUT:   %Int.as.ModAssignWith.impl.Op.type.612580.1: type = fn_type @Int.as.ModAssignWith.impl.Op.1, @Int.as.ModAssignWith.impl(%N, %U.4e4) [symbolic]
// CHECK:STDOUT:   %Int.as.ModAssignWith.impl.Op.f62c31.1: %Int.as.ModAssignWith.impl.Op.type.612580.1 = struct_value () [symbolic]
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
// CHECK:STDOUT:   %ModAssignWith.type.f8b: type = facet_type <@ModAssignWith, @ModAssignWith(%i32)> [concrete]
// CHECK:STDOUT:   %ModAssignWith.impl_witness.f4a: <witness> = impl_witness imports.%ModAssignWith.impl_witness_table, @Int.as.ModAssignWith.impl(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %ModAssign.facet.4f7: %ModAssign.type = facet_value %i32, (%ModAssignWith.impl_witness.f4a) [concrete]
// CHECK:STDOUT:   %a.param_patt.977: %pattern_type.7dc = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.b70: %pattern_type.7dc = wrapper_binding_pattern a, %a.param_patt.977 [concrete]
// CHECK:STDOUT:   %complete_type.9bb: <witness> = complete_type_witness %ModWith.type.21d [concrete]
// CHECK:STDOUT:   %complete_type.a56: <witness> = complete_type_witness %ptr.00e [concrete]
// CHECK:STDOUT:   %complete_type.946: <witness> = complete_type_witness %ModAssignWith.type.ba7 [concrete]
// CHECK:STDOUT:   %complete_type.eca: <witness> = complete_type_witness %ModWith.type.68a [concrete]
// CHECK:STDOUT:   %complete_type.320: <witness> = complete_type_witness %ptr.4a5 [concrete]
// CHECK:STDOUT:   %complete_type.2d8: <witness> = complete_type_witness %ModAssignWith.type.d45 [concrete]
// CHECK:STDOUT:   %ModWith.facet.316: %ModWith.type.8e8 = facet_value %i32, (%ModWith.impl_witness.44f) [concrete]
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type.a30: type = fn_type @ModWith.WithSelf.Op, @ModWith.WithSelf(%i32, %ModWith.facet.316) [concrete]
// CHECK:STDOUT:   %.3a0: type = fn_type_with_self_type %ModWith.WithSelf.Op.type.a30, %ModWith.facet.316 [concrete]
// CHECK:STDOUT:   %Int.as.ModWith.impl.Op.specific_fn.aa3: <specific function> = specific_function %Int.as.ModWith.impl.Op.233, @Int.as.ModWith.impl.Op.1(%int_32) [concrete]
// CHECK:STDOUT:   %complete_type.1b1: <witness> = complete_type_witness %ptr.a17 [concrete]
// CHECK:STDOUT:   %ModAssignWith.assoc_type.dae: type = assoc_entity_type @ModAssignWith, @ModAssignWith(%i32) [concrete]
// CHECK:STDOUT:   %assoc0.cac: %ModAssignWith.assoc_type.dae = assoc_entity element0, imports.%Core.import_ref.407 [concrete]
// CHECK:STDOUT:   %complete_type.512: <witness> = complete_type_witness %ModAssignWith.type.f8b [concrete]
// CHECK:STDOUT:   %ModAssignWith.facet.bfa: %ModAssignWith.type.f8b = facet_value %i32, (%ModAssignWith.impl_witness.f4a) [concrete]
// CHECK:STDOUT:   %ModAssignWith.WithSelf.Op.type.8cc: type = fn_type @ModAssignWith.WithSelf.Op, @ModAssignWith.WithSelf(%i32, %ModAssignWith.facet.bfa) [concrete]
// CHECK:STDOUT:   %.696: type = fn_type_with_self_type %ModAssignWith.WithSelf.Op.type.8cc, %ModAssignWith.facet.bfa [concrete]
// CHECK:STDOUT:   %Int.as.ModAssignWith.impl.Op.type.174dcd.2: type = fn_type @Int.as.ModAssignWith.impl.Op.1, @Int.as.ModAssignWith.impl(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %Int.as.ModAssignWith.impl.Op.4ff5f1.2: %Int.as.ModAssignWith.impl.Op.type.174dcd.2 = struct_value () [concrete]
// CHECK:STDOUT:   %Int.as.ModAssignWith.impl.Op.specific_fn.91a30a.1: <specific function> = specific_function %Int.as.ModAssignWith.impl.Op.4ff5f1.2, @Int.as.ModAssignWith.impl.Op.1(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core.import_ref.b42: @ModWith.WithSelf.%ModWith.assoc_type (%ModWith.assoc_type.1f1) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @ModWith.WithSelf.%assoc1 (constants.%assoc1.21d)]
// CHECK:STDOUT:   %Core.import_ref.60dd: @ModWith.WithSelf.%ModWith.WithSelf.Op.type (%ModWith.WithSelf.Op.type.429) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @ModWith.WithSelf.%ModWith.WithSelf.Op (constants.%ModWith.WithSelf.Op.47b)]
// CHECK:STDOUT:   %Core.import_ref.b96: @ModAssignWith.WithSelf.%ModAssignWith.assoc_type (%ModAssignWith.assoc_type.01d) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @ModAssignWith.WithSelf.%assoc0 (constants.%assoc0.bfa)]
// CHECK:STDOUT:   %Core.import_ref.407: @ModAssignWith.WithSelf.%ModAssignWith.WithSelf.Op.type (%ModAssignWith.WithSelf.Op.type.94c) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @ModAssignWith.WithSelf.%ModAssignWith.WithSelf.Op (constants.%ModAssignWith.WithSelf.Op.68b)]
// CHECK:STDOUT:   %Core.import_ref.7f6 = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %Core.import_ref.513 = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %Core.import_ref.ebd: type = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.ModWith.impl.c29.%Int (constants.%Int.d4bbe0.1)]
// CHECK:STDOUT:   %Core.import_ref.c74: @Int.as.ModWith.impl.c29.%Int.as.ModWith.impl.Op.type (%Int.as.ModWith.impl.Op.type.ae4) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.ModWith.impl.c29.%Int.as.ModWith.impl.Op (constants.%Int.as.ModWith.impl.Op.99d)]
// CHECK:STDOUT:   %ModWith.impl_witness_table.25b = impl_witness_table (%Core.import_ref.ebd, %Core.import_ref.c74), @Int.as.ModWith.impl.c29 [concrete]
// CHECK:STDOUT:   %Core.import_ref.1e5: @Int.as.ModAssignWith.impl.%Int.as.ModAssignWith.impl.Op.type.2 (%Int.as.ModAssignWith.impl.Op.type.612580.1) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.ModAssignWith.impl.%Int.as.ModAssignWith.impl.Op.2 (constants.%Int.as.ModAssignWith.impl.Op.f62c31.1)]
// CHECK:STDOUT:   %ModAssignWith.impl_witness_table = impl_witness_table (%Core.import_ref.1e5), @Int.as.ModAssignWith.impl [concrete]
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
// CHECK:STDOUT:   %impl.elem1: %.173 = impl_witness_access constants.%ModWith.impl_witness.6c5, element1 [concrete = constants.%C.as.ModWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %a.ref, %impl.elem1
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %C.as.ModWith.impl.Op.call: init %C to %.loc28_26.1 = call %bound_method(%a.ref, %b.ref)
// CHECK:STDOUT:   return %C.as.ModWith.impl.Op.call to %return.param
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestAssign(%a.param: %ptr.00e, %b.param: %C) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.ref: %ptr.00e = name_ref a, %a
// CHECK:STDOUT:   %.loc36: ref %C = deref %a.ref
// CHECK:STDOUT:   %b.ref: %C = name_ref b, %b
// CHECK:STDOUT:   %impl.elem0: %.335 = impl_witness_access constants.%ModAssignWith.impl_witness.3fb, element0 [concrete = constants.%C.as.ModAssignWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %.loc36, %impl.elem0
// CHECK:STDOUT:   %C.as.ModAssignWith.impl.Op.call: init %empty_tuple.type = call %bound_method(%.loc36, %b.ref)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestNamedConstraintOp(%a.param: %D, %b.param: %D) -> out %return.param: %D {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.ref: %D = name_ref a, %a
// CHECK:STDOUT:   %b.ref: %D = name_ref b, %b
// CHECK:STDOUT:   %impl.elem1: %.7f4 = impl_witness_access constants.%ModWith.impl_witness.791, element1 [concrete = constants.%D.as.ModWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %a.ref, %impl.elem1
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %D.as.ModWith.impl.Op.call: init %D to %.loc51_41.1 = call %bound_method(%a.ref, %b.ref)
// CHECK:STDOUT:   return %D.as.ModWith.impl.Op.call to %return.param
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestNamedConstraintAssign(%a.param: %ptr.4a5, %b.param: %D) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.ref: %ptr.4a5 = name_ref a, %a
// CHECK:STDOUT:   %.loc59: ref %D = deref %a.ref
// CHECK:STDOUT:   %b.ref: %D = name_ref b, %b
// CHECK:STDOUT:   %impl.elem0: %.251 = impl_witness_access constants.%ModAssignWith.impl_witness.75f, element0 [concrete = constants.%D.as.ModAssignWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %.loc59, %impl.elem0
// CHECK:STDOUT:   %D.as.ModAssignWith.impl.Op.call: init %empty_tuple.type = call %bound_method(%.loc59, %b.ref)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestGenericOp(%T.loc63_19.2: %Mod.type) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %ModWith.type.loc65_12.2: type = facet_type <@ModWith, @ModWith(%T.as_type.loc63_34.1)> [symbolic = %ModWith.type.loc65_12.2 (constants.%ModWith.type.cda318.2)]
// CHECK:STDOUT:   %require_complete.loc65: <witness> = require_complete_type %ModWith.type.loc65_12.2 [symbolic = %require_complete.loc65 (constants.%require_complete.7f5)]
// CHECK:STDOUT:   %ModWith.assoc_type: type = assoc_entity_type @ModWith, @ModWith(%T.as_type.loc63_34.1) [symbolic = %ModWith.assoc_type (constants.%ModWith.assoc_type.4d253b.2)]
// CHECK:STDOUT:   %assoc1: @TestGenericOp.%ModWith.assoc_type (%ModWith.assoc_type.4d253b.2) = assoc_entity element1, imports.%Core.import_ref.60dd [symbolic = %assoc1 (constants.%assoc1.dd7e1a.2)]
// CHECK:STDOUT:   %ModWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc63_19.1, @ModWith, @ModWith(%T.as_type.loc63_34.1) [symbolic = %ModWith.lookup_impl_witness (constants.%ModWith.lookup_impl_witness.969594.2)]
// CHECK:STDOUT:   %ModWith.facet: @TestGenericOp.%ModWith.type.loc65_12.2 (%ModWith.type.cda318.2) = facet_value %T.as_type.loc63_34.1, (%ModWith.lookup_impl_witness) [symbolic = %ModWith.facet (constants.%ModWith.facet.cf2)]
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type: type = fn_type @ModWith.WithSelf.Op, @ModWith.WithSelf(%T.as_type.loc63_34.1, %ModWith.facet) [symbolic = %ModWith.WithSelf.Op.type (constants.%ModWith.WithSelf.Op.type.3a2)]
// CHECK:STDOUT:   %.loc65_12.2: type = fn_type_with_self_type %ModWith.WithSelf.Op.type, %ModWith.facet [symbolic = %.loc65_12.2 (constants.%.fcf)]
// CHECK:STDOUT:   %impl.elem1.loc65_12.2: @TestGenericOp.%.loc65_12.2 (%.fcf) = impl_witness_access %ModWith.lookup_impl_witness, element1 [symbolic = %impl.elem1.loc65_12.2 (constants.%impl.elem1.fee)]
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2: <specific function> = specific_impl_function %impl.elem1.loc65_12.2, @ModWith.WithSelf.Op(%T.as_type.loc63_34.1, %ModWith.facet) [symbolic = %specific_impl_fn.loc65_12.2 (constants.%specific_impl_fn.bf7)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%a.param: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.501), %b.param: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.501)) -> out %return.param: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.501) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %a.ref: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.501) = name_ref a, %a
// CHECK:STDOUT:     %b.ref: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.501) = name_ref b, %b
// CHECK:STDOUT:     %ModWith.type.loc65_12.1: type = facet_type <@ModWith, @ModWith(constants.%T.as_type.501)> [symbolic = %ModWith.type.loc65_12.2 (constants.%ModWith.type.cda318.2)]
// CHECK:STDOUT:     %.loc65_12.1: @TestGenericOp.%ModWith.assoc_type (%ModWith.assoc_type.4d253b.2) = specific_constant imports.%Core.import_ref.b42, @ModWith.WithSelf(constants.%T.as_type.501, constants.%Self.92d) [symbolic = %assoc1 (constants.%assoc1.dd7e1a.2)]
// CHECK:STDOUT:     %Op.ref: @TestGenericOp.%ModWith.assoc_type (%ModWith.assoc_type.4d253b.2) = name_ref Op, %.loc65_12.1 [symbolic = %assoc1 (constants.%assoc1.dd7e1a.2)]
// CHECK:STDOUT:     %impl.elem1.loc65_12.1: @TestGenericOp.%.loc65_12.2 (%.fcf) = impl_witness_access constants.%ModWith.lookup_impl_witness.969594.2, element1 [symbolic = %impl.elem1.loc65_12.2 (constants.%impl.elem1.fee)]
// CHECK:STDOUT:     %bound_method.loc65_12.1: <bound method> = bound_method %a.ref, %impl.elem1.loc65_12.1
// CHECK:STDOUT:     %specific_impl_fn.loc65_12.1: <specific function> = specific_impl_function %impl.elem1.loc65_12.1, @ModWith.WithSelf.Op(constants.%T.as_type.501, constants.%ModWith.facet.cf2) [symbolic = %specific_impl_fn.loc65_12.2 (constants.%specific_impl_fn.bf7)]
// CHECK:STDOUT:     %bound_method.loc65_12.2: <bound method> = bound_method %a.ref, %specific_impl_fn.loc65_12.1
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %ModWith.WithSelf.Op.call: init @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.501) to %.loc63_46.1 = call %bound_method.loc65_12.2(%a.ref, %b.ref)
// CHECK:STDOUT:     return %ModWith.WithSelf.Op.call to %return.param
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestGenericAssign(%T.loc69_23.2: %ModAssign.type) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %ModAssignWith.type.loc71_6.2: type = facet_type <@ModAssignWith, @ModAssignWith(%T.as_type.loc69_45.1)> [symbolic = %ModAssignWith.type.loc71_6.2 (constants.%ModAssignWith.type.17ab8c.2)]
// CHECK:STDOUT:   %require_complete.loc71: <witness> = require_complete_type %ModAssignWith.type.loc71_6.2 [symbolic = %require_complete.loc71 (constants.%require_complete.15075a.2)]
// CHECK:STDOUT:   %ModAssignWith.assoc_type: type = assoc_entity_type @ModAssignWith, @ModAssignWith(%T.as_type.loc69_45.1) [symbolic = %ModAssignWith.assoc_type (constants.%ModAssignWith.assoc_type.8bebfc.2)]
// CHECK:STDOUT:   %assoc0: @TestGenericAssign.%ModAssignWith.assoc_type (%ModAssignWith.assoc_type.8bebfc.2) = assoc_entity element0, imports.%Core.import_ref.407 [symbolic = %assoc0 (constants.%assoc0.2f6b7b.2)]
// CHECK:STDOUT:   %ModAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc69_23.1, @ModAssignWith, @ModAssignWith(%T.as_type.loc69_45.1) [symbolic = %ModAssignWith.lookup_impl_witness (constants.%ModAssignWith.lookup_impl_witness)]
// CHECK:STDOUT:   %ModAssignWith.facet: @TestGenericAssign.%ModAssignWith.type.loc71_6.2 (%ModAssignWith.type.17ab8c.2) = facet_value %T.as_type.loc69_45.1, (%ModAssignWith.lookup_impl_witness) [symbolic = %ModAssignWith.facet (constants.%ModAssignWith.facet.441)]
// CHECK:STDOUT:   %ModAssignWith.WithSelf.Op.type: type = fn_type @ModAssignWith.WithSelf.Op, @ModAssignWith.WithSelf(%T.as_type.loc69_45.1, %ModAssignWith.facet) [symbolic = %ModAssignWith.WithSelf.Op.type (constants.%ModAssignWith.WithSelf.Op.type.071)]
// CHECK:STDOUT:   %.loc71_6.2: type = fn_type_with_self_type %ModAssignWith.WithSelf.Op.type, %ModAssignWith.facet [symbolic = %.loc71_6.2 (constants.%.ba7)]
// CHECK:STDOUT:   %impl.elem0.loc71_6.2: @TestGenericAssign.%.loc71_6.2 (%.ba7) = impl_witness_access %ModAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc71_6.2 (constants.%impl.elem0.458)]
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2: <specific function> = specific_impl_function %impl.elem0.loc71_6.2, @ModAssignWith.WithSelf.Op(%T.as_type.loc69_45.1, %ModAssignWith.facet) [symbolic = %specific_impl_fn.loc71_6.2 (constants.%specific_impl_fn.7dd)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%a.param: @TestGenericAssign.%ptr.loc69_45.1 (%ptr.5e2), %b.param: @TestGenericAssign.%T.as_type.loc69_45.1 (%T.as_type.b0b)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %a.ref: @TestGenericAssign.%ptr.loc69_45.1 (%ptr.5e2) = name_ref a, %a
// CHECK:STDOUT:     %.loc71_3: ref @TestGenericAssign.%T.as_type.loc69_45.1 (%T.as_type.b0b) = deref %a.ref
// CHECK:STDOUT:     %b.ref: @TestGenericAssign.%T.as_type.loc69_45.1 (%T.as_type.b0b) = name_ref b, %b
// CHECK:STDOUT:     %ModAssignWith.type.loc71_6.1: type = facet_type <@ModAssignWith, @ModAssignWith(constants.%T.as_type.b0b)> [symbolic = %ModAssignWith.type.loc71_6.2 (constants.%ModAssignWith.type.17ab8c.2)]
// CHECK:STDOUT:     %.loc71_6.1: @TestGenericAssign.%ModAssignWith.assoc_type (%ModAssignWith.assoc_type.8bebfc.2) = specific_constant imports.%Core.import_ref.b96, @ModAssignWith.WithSelf(constants.%T.as_type.b0b, constants.%Self.01b) [symbolic = %assoc0 (constants.%assoc0.2f6b7b.2)]
// CHECK:STDOUT:     %Op.ref: @TestGenericAssign.%ModAssignWith.assoc_type (%ModAssignWith.assoc_type.8bebfc.2) = name_ref Op, %.loc71_6.1 [symbolic = %assoc0 (constants.%assoc0.2f6b7b.2)]
// CHECK:STDOUT:     %impl.elem0.loc71_6.1: @TestGenericAssign.%.loc71_6.2 (%.ba7) = impl_witness_access constants.%ModAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc71_6.2 (constants.%impl.elem0.458)]
// CHECK:STDOUT:     %bound_method.loc71_6.1: <bound method> = bound_method %.loc71_3, %impl.elem0.loc71_6.1
// CHECK:STDOUT:     %specific_impl_fn.loc71_6.1: <specific function> = specific_impl_function %impl.elem0.loc71_6.1, @ModAssignWith.WithSelf.Op(constants.%T.as_type.b0b, constants.%ModAssignWith.facet.441) [symbolic = %specific_impl_fn.loc71_6.2 (constants.%specific_impl_fn.7dd)]
// CHECK:STDOUT:     %bound_method.loc71_6.2: <bound method> = bound_method %.loc71_3, %specific_impl_fn.loc71_6.1
// CHECK:STDOUT:     %ModAssignWith.WithSelf.Op.call: init %empty_tuple.type = call %bound_method.loc71_6.2(%.loc71_3, %b.ref)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%T.4b6) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.0f0
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%T.4b6
// CHECK:STDOUT:   %T.as_type.loc63_34.1 => constants.%T.as_type.501
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.cbe
// CHECK:STDOUT:   %a.param_patt.loc63_32.2 => constants.%a.param_patt.cb7
// CHECK:STDOUT:   %a.patt.loc63_32.2 => constants.%a.patt.d61
// CHECK:STDOUT:   %b.param_patt.loc63_38.2 => constants.%b.param_patt.0fa
// CHECK:STDOUT:   %b.patt.loc63_38.2 => constants.%b.patt.171
// CHECK:STDOUT:   %.loc63_46.2 => constants.%.d86
// CHECK:STDOUT:   %return.param_patt.loc63_46.2 => constants.%return.param_patt.52c
// CHECK:STDOUT:   %return.patt.loc63_43.2 => constants.%return.patt.73d
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%T.f01) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.6b7
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%T.f01
// CHECK:STDOUT:   %T.as_type.loc69_45.1 => constants.%T.as_type.b0b
// CHECK:STDOUT:   %ptr.loc69_45.1 => constants.%ptr.5e2
// CHECK:STDOUT:   %pattern_type.loc69_42 => constants.%pattern_type.04f
// CHECK:STDOUT:   %a.param_patt.loc69_42.2 => constants.%a.param_patt.9ef
// CHECK:STDOUT:   %a.patt.loc69_42.2 => constants.%a.patt.27e
// CHECK:STDOUT:   %pattern_type.loc69_49 => constants.%pattern_type.d1f
// CHECK:STDOUT:   %b.param_patt.loc69_49.2 => constants.%b.param_patt.57b
// CHECK:STDOUT:   %b.patt.loc69_49.2 => constants.%b.patt.6df
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%Mod.facet.69a) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.0f0
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%Mod.facet.69a
// CHECK:STDOUT:   %T.as_type.loc63_34.1 => constants.%C
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.4a7
// CHECK:STDOUT:   %a.param_patt.loc63_32.2 => constants.%a.param_patt.2a5
// CHECK:STDOUT:   %a.patt.loc63_32.2 => constants.%a.patt.a30
// CHECK:STDOUT:   %b.param_patt.loc63_38.2 => constants.%b.param_patt.45f
// CHECK:STDOUT:   %b.patt.loc63_38.2 => constants.%b.patt.562
// CHECK:STDOUT:   %.loc63_46.2 => constants.%.79c
// CHECK:STDOUT:   %return.param_patt.loc63_46.2 => constants.%return.param_patt.415
// CHECK:STDOUT:   %return.patt.loc63_43.2 => constants.%return.patt.340
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc63 => constants.%complete_type.357
// CHECK:STDOUT:   %ModWith.type.loc65_12.2 => constants.%ModWith.type.21d
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.9bb
// CHECK:STDOUT:   %ModWith.assoc_type => constants.%ModWith.assoc_type.828
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.b9f
// CHECK:STDOUT:   %ModWith.lookup_impl_witness => constants.%ModWith.impl_witness.6c5
// CHECK:STDOUT:   %ModWith.facet => constants.%ModWith.facet.e87
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type => constants.%ModWith.WithSelf.Op.type.a17
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.173
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%C.as.ModWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%C.as.ModWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%ModAssign.facet.434) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.6b7
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%ModAssign.facet.434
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
// CHECK:STDOUT:   %ModAssignWith.type.loc71_6.2 => constants.%ModAssignWith.type.ba7
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.946
// CHECK:STDOUT:   %ModAssignWith.assoc_type => constants.%ModAssignWith.assoc_type.183
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.ac8
// CHECK:STDOUT:   %ModAssignWith.lookup_impl_witness => constants.%ModAssignWith.impl_witness.3fb
// CHECK:STDOUT:   %ModAssignWith.facet => constants.%ModAssignWith.facet.ac9
// CHECK:STDOUT:   %ModAssignWith.WithSelf.Op.type => constants.%ModAssignWith.WithSelf.Op.type.e60
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.335
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%C.as.ModAssignWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%C.as.ModAssignWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%Mod.facet.a13) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.0f0
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%Mod.facet.a13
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
// CHECK:STDOUT:   %ModWith.type.loc65_12.2 => constants.%ModWith.type.68a
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.eca
// CHECK:STDOUT:   %ModWith.assoc_type => constants.%ModWith.assoc_type.53e
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.6a4
// CHECK:STDOUT:   %ModWith.lookup_impl_witness => constants.%ModWith.impl_witness.791
// CHECK:STDOUT:   %ModWith.facet => constants.%ModWith.facet.650
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type => constants.%ModWith.WithSelf.Op.type.427
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.7f4
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%D.as.ModWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%D.as.ModWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%ModAssign.facet.976) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.6b7
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%ModAssign.facet.976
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
// CHECK:STDOUT:   %ModAssignWith.type.loc71_6.2 => constants.%ModAssignWith.type.d45
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.2d8
// CHECK:STDOUT:   %ModAssignWith.assoc_type => constants.%ModAssignWith.assoc_type.d05
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.b41
// CHECK:STDOUT:   %ModAssignWith.lookup_impl_witness => constants.%ModAssignWith.impl_witness.75f
// CHECK:STDOUT:   %ModAssignWith.facet => constants.%ModAssignWith.facet.21c
// CHECK:STDOUT:   %ModAssignWith.WithSelf.Op.type => constants.%ModAssignWith.WithSelf.Op.type.f91
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.251
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%D.as.ModAssignWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%D.as.ModAssignWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%Mod.facet.9ee) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.0f0
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%Mod.facet.9ee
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
// CHECK:STDOUT:   %ModWith.type.loc65_12.2 => constants.%ModWith.type.8e8
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.e58
// CHECK:STDOUT:   %ModWith.assoc_type => constants.%ModWith.assoc_type.61d
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.991
// CHECK:STDOUT:   %ModWith.lookup_impl_witness => constants.%ModWith.impl_witness.44f
// CHECK:STDOUT:   %ModWith.facet => constants.%ModWith.facet.316
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type => constants.%ModWith.WithSelf.Op.type.a30
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.3a0
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%Int.as.ModWith.impl.Op.233
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%Int.as.ModWith.impl.Op.specific_fn.aa3
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%ModAssign.facet.4f7) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.6b7
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%ModAssign.facet.4f7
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
// CHECK:STDOUT:   %ModAssignWith.type.loc71_6.2 => constants.%ModAssignWith.type.f8b
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.512
// CHECK:STDOUT:   %ModAssignWith.assoc_type => constants.%ModAssignWith.assoc_type.dae
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.cac
// CHECK:STDOUT:   %ModAssignWith.lookup_impl_witness => constants.%ModAssignWith.impl_witness.f4a
// CHECK:STDOUT:   %ModAssignWith.facet => constants.%ModAssignWith.facet.bfa
// CHECK:STDOUT:   %ModAssignWith.WithSelf.Op.type => constants.%ModAssignWith.WithSelf.Op.type.8cc
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.696
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%Int.as.ModAssignWith.impl.Op.4ff5f1.2
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%Int.as.ModAssignWith.impl.Op.specific_fn.91a30a.1
// CHECK:STDOUT: }
// CHECK:STDOUT:
