// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/full.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/operators/overloaded/mul.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/operators/overloaded/mul.carbon

// This file was generated from binary_op.carbon.tmpl. Run make_tests.sh to regenerate.

package User;

class C {};

impl C as Core.MulWith(C) where .Result = C {
  fn Op(unused self: C, unused other: C) -> C {
    return {};
  }
}
impl C as Core.MulAssignWith(C) {
  fn Op(unused ref self: C, unused other: C) {}
}

fn TestOp(a: C, b: C) -> C {
  //@dump-sem-ir-begin
  return a * b;
  //@dump-sem-ir-end
}

fn TestAssign(a: C*, b: C) {
  //@dump-sem-ir-begin
  *a *= b;
  //@dump-sem-ir-end
}

class D {};

impl D as Core.Mul {
  fn Op(unused self: D, unused other: D) -> D {
    return {};
  }
}
impl D as Core.MulAssign {
  fn Op(unused ref self: D, unused other: D) {}
}

fn TestNamedConstraintOp(a: D, b: D) -> D {
  //@dump-sem-ir-begin
  return a * b;
  //@dump-sem-ir-end
}

fn TestNamedConstraintAssign(a: D*, b: D) {
  //@dump-sem-ir-begin
  *a *= b;
  //@dump-sem-ir-end
}

fn TestGenericOp[T: Core.Mul](a: T, b: T) -> T {
  //@dump-sem-ir-begin
  return a * b;
  //@dump-sem-ir-end
}

fn TestGenericAssign[T: Core.MulAssign](a: T*, b: T) {
  //@dump-sem-ir-begin
  *a *= b;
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

// CHECK:STDOUT: --- mul.carbon = $mul
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %C: type = class_type @C [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %complete_type.357: <witness> = complete_type_witness %empty_struct_type [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %Other: type = symbolic_binding Other, 0 [symbolic]
// CHECK:STDOUT:   %MulWith.type.c89: type = facet_type <@MulWith, @MulWith(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.023: %MulWith.type.c89 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %MulWith.assoc_type.c81: type = assoc_entity_type @MulWith, @MulWith(%Other) [symbolic]
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type.860: type = fn_type @MulWith.WithSelf.Op, @MulWith.WithSelf(%Other, %Self.023) [symbolic]
// CHECK:STDOUT:   %MulWith.WithSelf.Op.290: %MulWith.WithSelf.Op.type.860 = struct_value () [symbolic]
// CHECK:STDOUT:   %MulWith.type.965: type = facet_type <@MulWith, @MulWith(%C)> [concrete]
// CHECK:STDOUT:   %MulWith.assoc_type.813: type = assoc_entity_type @MulWith, @MulWith(%C) [concrete]
// CHECK:STDOUT:   %assoc1.930: %MulWith.assoc_type.813 = assoc_entity element1, imports.%Core.import_ref.7ec [concrete]
// CHECK:STDOUT:   %MulWith.impl_witness.aa7: <witness> = impl_witness @C.as.MulWith.impl.%MulWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %pattern_type.4a7: type = pattern_type %C [concrete]
// CHECK:STDOUT:   %.79c: Core.Form = init_form %C [concrete]
// CHECK:STDOUT:   %return.param_patt.415: %pattern_type.4a7 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.340: %pattern_type.4a7 = return_slot_pattern %return.param_patt.415, %C [concrete]
// CHECK:STDOUT:   %C.as.MulWith.impl.Op.type: type = fn_type @C.as.MulWith.impl.Op [concrete]
// CHECK:STDOUT:   %C.as.MulWith.impl.Op: %C.as.MulWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %MulWith.facet.c64: %MulWith.type.965 = facet_value %C, (%MulWith.impl_witness.aa7) [concrete]
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type.19a: type = fn_type @MulWith.WithSelf.Op, @MulWith.WithSelf(%C, %MulWith.facet.c64) [concrete]
// CHECK:STDOUT:   %MulAssignWith.type.9ac: type = facet_type <@MulAssignWith, @MulAssignWith(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.f09: %MulAssignWith.type.9ac = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %MulAssignWith.assoc_type.5ad: type = assoc_entity_type @MulAssignWith, @MulAssignWith(%Other) [symbolic]
// CHECK:STDOUT:   %MulAssignWith.WithSelf.Op.type.347: type = fn_type @MulAssignWith.WithSelf.Op, @MulAssignWith.WithSelf(%Other, %Self.f09) [symbolic]
// CHECK:STDOUT:   %MulAssignWith.WithSelf.Op.25f: %MulAssignWith.WithSelf.Op.type.347 = struct_value () [symbolic]
// CHECK:STDOUT:   %MulAssignWith.type.5f6: type = facet_type <@MulAssignWith, @MulAssignWith(%C)> [concrete]
// CHECK:STDOUT:   %MulAssignWith.impl_witness.cc2: <witness> = impl_witness @C.as.MulAssignWith.impl.%MulAssignWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %MulAssignWith.assoc_type.06c: type = assoc_entity_type @MulAssignWith, @MulAssignWith(%C) [concrete]
// CHECK:STDOUT:   %assoc0.4c2: %MulAssignWith.assoc_type.06c = assoc_entity element0, imports.%Core.import_ref.e66 [concrete]
// CHECK:STDOUT:   %C.as.MulAssignWith.impl.Op.type: type = fn_type @C.as.MulAssignWith.impl.Op [concrete]
// CHECK:STDOUT:   %C.as.MulAssignWith.impl.Op: %C.as.MulAssignWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %MulAssignWith.facet.c2e: %MulAssignWith.type.5f6 = facet_value %C, (%MulAssignWith.impl_witness.cc2) [concrete]
// CHECK:STDOUT:   %MulAssignWith.WithSelf.Op.type.164: type = fn_type @MulAssignWith.WithSelf.Op, @MulAssignWith.WithSelf(%C, %MulAssignWith.facet.c2e) [concrete]
// CHECK:STDOUT:   %a.param_patt.2a5: %pattern_type.4a7 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.a30: %pattern_type.4a7 = wrapper_binding_pattern a, %a.param_patt.2a5 [concrete]
// CHECK:STDOUT:   %b.param_patt.45f: %pattern_type.4a7 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.562: %pattern_type.4a7 = wrapper_binding_pattern b, %b.param_patt.45f [concrete]
// CHECK:STDOUT:   %assoc1.d88: %MulWith.assoc_type.c81 = assoc_entity element1, imports.%Core.import_ref.e85 [symbolic]
// CHECK:STDOUT:   %.c6d: type = fn_type_with_self_type %MulWith.WithSelf.Op.type.19a, %MulWith.facet.c64 [concrete]
// CHECK:STDOUT:   %ptr.00e: type = ptr_type %C [concrete]
// CHECK:STDOUT:   %pattern_type.842: type = pattern_type %ptr.00e [concrete]
// CHECK:STDOUT:   %a.param_patt.4fa: %pattern_type.842 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.eba: %pattern_type.842 = wrapper_binding_pattern a, %a.param_patt.4fa [concrete]
// CHECK:STDOUT:   %assoc0.498: %MulAssignWith.assoc_type.5ad = assoc_entity element0, imports.%Core.import_ref.758 [symbolic]
// CHECK:STDOUT:   %.6ae: type = fn_type_with_self_type %MulAssignWith.WithSelf.Op.type.164, %MulAssignWith.facet.c2e [concrete]
// CHECK:STDOUT:   %D: type = class_type @D [concrete]
// CHECK:STDOUT:   %Mul.type: type = facet_type <@Mul> [concrete]
// CHECK:STDOUT:   %MulWith.impl_witness.157: <witness> = impl_witness @D.as.MulWith.impl.%MulWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %pattern_type.331: type = pattern_type %D [concrete]
// CHECK:STDOUT:   %.84d: Core.Form = init_form %D [concrete]
// CHECK:STDOUT:   %return.param_patt.835: %pattern_type.331 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.5ef: %pattern_type.331 = return_slot_pattern %return.param_patt.835, %D [concrete]
// CHECK:STDOUT:   %D.as.MulWith.impl.Op.type: type = fn_type @D.as.MulWith.impl.Op [concrete]
// CHECK:STDOUT:   %D.as.MulWith.impl.Op: %D.as.MulWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %MulWith.type.181: type = facet_type <@MulWith, @MulWith(%D)> [concrete]
// CHECK:STDOUT:   %MulWith.facet.f87: %MulWith.type.181 = facet_value %D, (%MulWith.impl_witness.157) [concrete]
// CHECK:STDOUT:   %MulWith.assoc_type.1e9: type = assoc_entity_type @MulWith, @MulWith(%D) [concrete]
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type.cb5: type = fn_type @MulWith.WithSelf.Op, @MulWith.WithSelf(%D, %MulWith.facet.f87) [concrete]
// CHECK:STDOUT:   %assoc1.2af: %MulWith.assoc_type.1e9 = assoc_entity element1, imports.%Core.import_ref.7ec [concrete]
// CHECK:STDOUT:   %MulAssign.type: type = facet_type <@MulAssign> [concrete]
// CHECK:STDOUT:   %MulAssignWith.impl_witness.4bf: <witness> = impl_witness @D.as.MulAssignWith.impl.%MulAssignWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %D.as.MulAssignWith.impl.Op.type: type = fn_type @D.as.MulAssignWith.impl.Op [concrete]
// CHECK:STDOUT:   %D.as.MulAssignWith.impl.Op: %D.as.MulAssignWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %MulAssignWith.type.068: type = facet_type <@MulAssignWith, @MulAssignWith(%D)> [concrete]
// CHECK:STDOUT:   %MulAssignWith.facet.d39: %MulAssignWith.type.068 = facet_value %D, (%MulAssignWith.impl_witness.4bf) [concrete]
// CHECK:STDOUT:   %MulAssignWith.WithSelf.Op.type.2bf: type = fn_type @MulAssignWith.WithSelf.Op, @MulAssignWith.WithSelf(%D, %MulAssignWith.facet.d39) [concrete]
// CHECK:STDOUT:   %MulAssignWith.assoc_type.26b: type = assoc_entity_type @MulAssignWith, @MulAssignWith(%D) [concrete]
// CHECK:STDOUT:   %assoc0.770: %MulAssignWith.assoc_type.26b = assoc_entity element0, imports.%Core.import_ref.e66 [concrete]
// CHECK:STDOUT:   %a.param_patt.d0e: %pattern_type.331 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.ec5: %pattern_type.331 = wrapper_binding_pattern a, %a.param_patt.d0e [concrete]
// CHECK:STDOUT:   %b.param_patt.110: %pattern_type.331 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.14c: %pattern_type.331 = wrapper_binding_pattern b, %b.param_patt.110 [concrete]
// CHECK:STDOUT:   %.7df9: type = fn_type_with_self_type %MulWith.WithSelf.Op.type.cb5, %MulWith.facet.f87 [concrete]
// CHECK:STDOUT:   %ptr.4a5: type = ptr_type %D [concrete]
// CHECK:STDOUT:   %pattern_type.ceb: type = pattern_type %ptr.4a5 [concrete]
// CHECK:STDOUT:   %a.param_patt.609: %pattern_type.ceb = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.fac: %pattern_type.ceb = wrapper_binding_pattern a, %a.param_patt.609 [concrete]
// CHECK:STDOUT:   %.9dd: type = fn_type_with_self_type %MulAssignWith.WithSelf.Op.type.2bf, %MulAssignWith.facet.d39 [concrete]
// CHECK:STDOUT:   %pattern_type.ddb: type = pattern_type %Mul.type [concrete]
// CHECK:STDOUT:   %T.patt.de0: %pattern_type.ddb = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.cca: %Mul.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.754: type = facet_access_type %T.cca [symbolic]
// CHECK:STDOUT:   %pattern_type.707: type = pattern_type %T.as_type.754 [symbolic]
// CHECK:STDOUT:   %a.param_patt.322: %pattern_type.707 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %a.patt.40d: %pattern_type.707 = wrapper_binding_pattern a, %a.param_patt.322 [symbolic]
// CHECK:STDOUT:   %b.param_patt.c92: %pattern_type.707 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %b.patt.dbf: %pattern_type.707 = wrapper_binding_pattern b, %b.param_patt.c92 [symbolic]
// CHECK:STDOUT:   %.f6d: Core.Form = init_form %T.as_type.754 [symbolic]
// CHECK:STDOUT:   %return.param_patt.790: %pattern_type.707 = out_param_pattern [symbolic]
// CHECK:STDOUT:   %return.patt.159: %pattern_type.707 = return_slot_pattern %return.param_patt.790, %T.as_type.754 [symbolic]
// CHECK:STDOUT:   %MulWith.type.2c2c47.2: type = facet_type <@MulWith, @MulWith(%T.as_type.754)> [symbolic]
// CHECK:STDOUT:   %MulWith.assoc_type.2a7136.2: type = assoc_entity_type @MulWith, @MulWith(%T.as_type.754) [symbolic]
// CHECK:STDOUT:   %assoc1.be2f1a.2: %MulWith.assoc_type.2a7136.2 = assoc_entity element1, imports.%Core.import_ref.7ec [symbolic]
// CHECK:STDOUT:   %require_complete.be5: <witness> = require_complete_type %MulWith.type.2c2c47.2 [symbolic]
// CHECK:STDOUT:   %MulWith.lookup_impl_witness.557223.2: <witness> = lookup_impl_witness %T.cca, @MulWith, @MulWith(%T.as_type.754) [symbolic]
// CHECK:STDOUT:   %MulWith.facet.5d8: %MulWith.type.2c2c47.2 = facet_value %T.as_type.754, (%MulWith.lookup_impl_witness.557223.2) [symbolic]
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type.b92: type = fn_type @MulWith.WithSelf.Op, @MulWith.WithSelf(%T.as_type.754, %MulWith.facet.5d8) [symbolic]
// CHECK:STDOUT:   %.f8f: type = fn_type_with_self_type %MulWith.WithSelf.Op.type.b92, %MulWith.facet.5d8 [symbolic]
// CHECK:STDOUT:   %impl.elem1.50a: %.f8f = impl_witness_access %MulWith.lookup_impl_witness.557223.2, element1 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.d61: <specific function> = specific_impl_function %impl.elem1.50a, @MulWith.WithSelf.Op(%T.as_type.754, %MulWith.facet.5d8) [symbolic]
// CHECK:STDOUT:   %pattern_type.60d: type = pattern_type %MulAssign.type [concrete]
// CHECK:STDOUT:   %T.patt.0ac: %pattern_type.60d = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.83d: %MulAssign.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.157: type = facet_access_type %T.83d [symbolic]
// CHECK:STDOUT:   %ptr.d9b: type = ptr_type %T.as_type.157 [symbolic]
// CHECK:STDOUT:   %pattern_type.be0: type = pattern_type %ptr.d9b [symbolic]
// CHECK:STDOUT:   %a.param_patt.dc9: %pattern_type.be0 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %a.patt.5c5: %pattern_type.be0 = wrapper_binding_pattern a, %a.param_patt.dc9 [symbolic]
// CHECK:STDOUT:   %pattern_type.60f: type = pattern_type %T.as_type.157 [symbolic]
// CHECK:STDOUT:   %b.param_patt.6cf: %pattern_type.60f = value_param_pattern [symbolic]
// CHECK:STDOUT:   %b.patt.5f6: %pattern_type.60f = wrapper_binding_pattern b, %b.param_patt.6cf [symbolic]
// CHECK:STDOUT:   %MulAssignWith.type.7b07ae.2: type = facet_type <@MulAssignWith, @MulAssignWith(%T.as_type.157)> [symbolic]
// CHECK:STDOUT:   %MulAssignWith.assoc_type.f620a1.2: type = assoc_entity_type @MulAssignWith, @MulAssignWith(%T.as_type.157) [symbolic]
// CHECK:STDOUT:   %assoc0.26ef9d.2: %MulAssignWith.assoc_type.f620a1.2 = assoc_entity element0, imports.%Core.import_ref.e66 [symbolic]
// CHECK:STDOUT:   %require_complete.8f4020.2: <witness> = require_complete_type %MulAssignWith.type.7b07ae.2 [symbolic]
// CHECK:STDOUT:   %MulAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.83d, @MulAssignWith, @MulAssignWith(%T.as_type.157) [symbolic]
// CHECK:STDOUT:   %MulAssignWith.facet.f61: %MulAssignWith.type.7b07ae.2 = facet_value %T.as_type.157, (%MulAssignWith.lookup_impl_witness) [symbolic]
// CHECK:STDOUT:   %MulAssignWith.WithSelf.Op.type.acd: type = fn_type @MulAssignWith.WithSelf.Op, @MulAssignWith.WithSelf(%T.as_type.157, %MulAssignWith.facet.f61) [symbolic]
// CHECK:STDOUT:   %.812: type = fn_type_with_self_type %MulAssignWith.WithSelf.Op.type.acd, %MulAssignWith.facet.f61 [symbolic]
// CHECK:STDOUT:   %impl.elem0.13d: %.812 = impl_witness_access %MulAssignWith.lookup_impl_witness, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.ce8: <specific function> = specific_impl_function %impl.elem0.13d, @MulAssignWith.WithSelf.Op(%T.as_type.157, %MulAssignWith.facet.f61) [symbolic]
// CHECK:STDOUT:   %int_32: Core.IntLiteral = int_value 32 [concrete]
// CHECK:STDOUT:   %N: Core.IntLiteral = symbolic_binding N, 0 [symbolic]
// CHECK:STDOUT:   %Int.d4bbe0.1: type = class_type @Int, @Int(%N) [symbolic]
// CHECK:STDOUT:   %i32: type = class_type @Int, @Int(%int_32) [concrete]
// CHECK:STDOUT:   %pattern_type.d94: type = pattern_type %i32 [concrete]
// CHECK:STDOUT:   %ptr.a17: type = ptr_type %i32 [concrete]
// CHECK:STDOUT:   %pattern_type.7dc: type = pattern_type %ptr.a17 [concrete]
// CHECK:STDOUT:   %i32.builtin: type = int_type signed, %int_32 [concrete]
// CHECK:STDOUT:   %complete_type.f8a: <witness> = complete_type_witness %i32.builtin [concrete]
// CHECK:STDOUT:   %Mul.facet.ef0: %Mul.type = facet_value %C, (%MulWith.impl_witness.aa7) [concrete]
// CHECK:STDOUT:   %MulAssign.facet.644: %MulAssign.type = facet_value %C, (%MulAssignWith.impl_witness.cc2) [concrete]
// CHECK:STDOUT:   %Mul.facet.e20: %Mul.type = facet_value %D, (%MulWith.impl_witness.157) [concrete]
// CHECK:STDOUT:   %MulAssign.facet.e80: %MulAssign.type = facet_value %D, (%MulAssignWith.impl_witness.4bf) [concrete]
// CHECK:STDOUT:   %Int.as.MulWith.impl.Op.type.b88: type = fn_type @Int.as.MulWith.impl.Op.1, @Int.as.MulWith.impl.5a4(%N) [symbolic]
// CHECK:STDOUT:   %Int.as.MulWith.impl.Op.928: %Int.as.MulWith.impl.Op.type.b88 = struct_value () [symbolic]
// CHECK:STDOUT:   %ImplicitAs.type.2af437.1: type = facet_type <@ImplicitAs, @ImplicitAs(%Int.d4bbe0.1)> [symbolic]
// CHECK:STDOUT:   %U.4e4: %ImplicitAs.type.2af437.1 = symbolic_binding U, 1 [symbolic]
// CHECK:STDOUT:   %MulWith.type.5ad: type = facet_type <@MulWith, @MulWith(%i32)> [concrete]
// CHECK:STDOUT:   %MulWith.impl_witness.964: <witness> = impl_witness imports.%MulWith.impl_witness_table.6df, @Int.as.MulWith.impl.5a4(%int_32) [concrete]
// CHECK:STDOUT:   %MulWith.assoc_type.dd0: type = assoc_entity_type @MulWith, @MulWith(%i32) [concrete]
// CHECK:STDOUT:   %assoc1.16f: %MulWith.assoc_type.dd0 = assoc_entity element1, imports.%Core.import_ref.7ec [concrete]
// CHECK:STDOUT:   %complete_type.219: <witness> = complete_type_witness %MulWith.type.5ad [concrete]
// CHECK:STDOUT:   %Int.as.MulWith.impl.Op.type.fe6: type = fn_type @Int.as.MulWith.impl.Op.1, @Int.as.MulWith.impl.5a4(%int_32) [concrete]
// CHECK:STDOUT:   %Int.as.MulWith.impl.Op.b9c: %Int.as.MulWith.impl.Op.type.fe6 = struct_value () [concrete]
// CHECK:STDOUT:   %Mul.facet.0e4: %Mul.type = facet_value %i32, (%MulWith.impl_witness.964) [concrete]
// CHECK:STDOUT:   %a.param_patt.076: %pattern_type.d94 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.96f: %pattern_type.d94 = wrapper_binding_pattern a, %a.param_patt.076 [concrete]
// CHECK:STDOUT:   %b.param_patt.1a2: %pattern_type.d94 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.3ca: %pattern_type.d94 = wrapper_binding_pattern b, %b.param_patt.1a2 [concrete]
// CHECK:STDOUT:   %.0b3: Core.Form = init_form %i32 [concrete]
// CHECK:STDOUT:   %return.param_patt.299: %pattern_type.d94 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.6fa: %pattern_type.d94 = return_slot_pattern %return.param_patt.299, %i32 [concrete]
// CHECK:STDOUT:   %Int.as.MulAssignWith.impl.Op.type.c01552.1: type = fn_type @Int.as.MulAssignWith.impl.Op.1, @Int.as.MulAssignWith.impl(%N, %U.4e4) [symbolic]
// CHECK:STDOUT:   %Int.as.MulAssignWith.impl.Op.3a54bf.1: %Int.as.MulAssignWith.impl.Op.type.c01552.1 = struct_value () [symbolic]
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
// CHECK:STDOUT:   %MulAssignWith.type.806: type = facet_type <@MulAssignWith, @MulAssignWith(%i32)> [concrete]
// CHECK:STDOUT:   %MulAssignWith.impl_witness.23e: <witness> = impl_witness imports.%MulAssignWith.impl_witness_table, @Int.as.MulAssignWith.impl(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %MulAssign.facet.402: %MulAssign.type = facet_value %i32, (%MulAssignWith.impl_witness.23e) [concrete]
// CHECK:STDOUT:   %a.param_patt.977: %pattern_type.7dc = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.b70: %pattern_type.7dc = wrapper_binding_pattern a, %a.param_patt.977 [concrete]
// CHECK:STDOUT:   %complete_type.82c: <witness> = complete_type_witness %MulWith.type.965 [concrete]
// CHECK:STDOUT:   %complete_type.a56: <witness> = complete_type_witness %ptr.00e [concrete]
// CHECK:STDOUT:   %complete_type.772: <witness> = complete_type_witness %MulAssignWith.type.5f6 [concrete]
// CHECK:STDOUT:   %complete_type.dfa: <witness> = complete_type_witness %MulWith.type.181 [concrete]
// CHECK:STDOUT:   %complete_type.320: <witness> = complete_type_witness %ptr.4a5 [concrete]
// CHECK:STDOUT:   %complete_type.6d9: <witness> = complete_type_witness %MulAssignWith.type.068 [concrete]
// CHECK:STDOUT:   %MulWith.facet.d8b: %MulWith.type.5ad = facet_value %i32, (%MulWith.impl_witness.964) [concrete]
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type.d43: type = fn_type @MulWith.WithSelf.Op, @MulWith.WithSelf(%i32, %MulWith.facet.d8b) [concrete]
// CHECK:STDOUT:   %.e3f: type = fn_type_with_self_type %MulWith.WithSelf.Op.type.d43, %MulWith.facet.d8b [concrete]
// CHECK:STDOUT:   %Int.as.MulWith.impl.Op.specific_fn.121: <specific function> = specific_function %Int.as.MulWith.impl.Op.b9c, @Int.as.MulWith.impl.Op.1(%int_32) [concrete]
// CHECK:STDOUT:   %complete_type.1b1: <witness> = complete_type_witness %ptr.a17 [concrete]
// CHECK:STDOUT:   %MulAssignWith.assoc_type.fc8: type = assoc_entity_type @MulAssignWith, @MulAssignWith(%i32) [concrete]
// CHECK:STDOUT:   %assoc0.864: %MulAssignWith.assoc_type.fc8 = assoc_entity element0, imports.%Core.import_ref.e66 [concrete]
// CHECK:STDOUT:   %complete_type.e6a: <witness> = complete_type_witness %MulAssignWith.type.806 [concrete]
// CHECK:STDOUT:   %MulAssignWith.facet.93f: %MulAssignWith.type.806 = facet_value %i32, (%MulAssignWith.impl_witness.23e) [concrete]
// CHECK:STDOUT:   %MulAssignWith.WithSelf.Op.type.8c7: type = fn_type @MulAssignWith.WithSelf.Op, @MulAssignWith.WithSelf(%i32, %MulAssignWith.facet.93f) [concrete]
// CHECK:STDOUT:   %.aa3: type = fn_type_with_self_type %MulAssignWith.WithSelf.Op.type.8c7, %MulAssignWith.facet.93f [concrete]
// CHECK:STDOUT:   %Int.as.MulAssignWith.impl.Op.type.4cfb94.2: type = fn_type @Int.as.MulAssignWith.impl.Op.1, @Int.as.MulAssignWith.impl(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %Int.as.MulAssignWith.impl.Op.12cbf4.2: %Int.as.MulAssignWith.impl.Op.type.4cfb94.2 = struct_value () [concrete]
// CHECK:STDOUT:   %Int.as.MulAssignWith.impl.Op.specific_fn.129fdc.1: <specific function> = specific_function %Int.as.MulAssignWith.impl.Op.12cbf4.2, @Int.as.MulAssignWith.impl.Op.1(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core.import_ref.93b: @MulWith.WithSelf.%MulWith.assoc_type (%MulWith.assoc_type.c81) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @MulWith.WithSelf.%assoc1 (constants.%assoc1.d88)]
// CHECK:STDOUT:   %Core.import_ref.7ec: @MulWith.WithSelf.%MulWith.WithSelf.Op.type (%MulWith.WithSelf.Op.type.860) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @MulWith.WithSelf.%MulWith.WithSelf.Op (constants.%MulWith.WithSelf.Op.290)]
// CHECK:STDOUT:   %Core.import_ref.125: @MulAssignWith.WithSelf.%MulAssignWith.assoc_type (%MulAssignWith.assoc_type.5ad) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @MulAssignWith.WithSelf.%assoc0 (constants.%assoc0.498)]
// CHECK:STDOUT:   %Core.import_ref.e66: @MulAssignWith.WithSelf.%MulAssignWith.WithSelf.Op.type (%MulAssignWith.WithSelf.Op.type.347) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @MulAssignWith.WithSelf.%MulAssignWith.WithSelf.Op (constants.%MulAssignWith.WithSelf.Op.25f)]
// CHECK:STDOUT:   %Core.import_ref.e85 = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %Core.import_ref.758 = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %Core.import_ref.ebd: type = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.MulWith.impl.5a4.%Int (constants.%Int.d4bbe0.1)]
// CHECK:STDOUT:   %Core.import_ref.968: @Int.as.MulWith.impl.5a4.%Int.as.MulWith.impl.Op.type (%Int.as.MulWith.impl.Op.type.b88) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.MulWith.impl.5a4.%Int.as.MulWith.impl.Op (constants.%Int.as.MulWith.impl.Op.928)]
// CHECK:STDOUT:   %MulWith.impl_witness_table.6df = impl_witness_table (%Core.import_ref.ebd, %Core.import_ref.968), @Int.as.MulWith.impl.5a4 [concrete]
// CHECK:STDOUT:   %Core.import_ref.187: @Int.as.MulAssignWith.impl.%Int.as.MulAssignWith.impl.Op.type.2 (%Int.as.MulAssignWith.impl.Op.type.c01552.1) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.MulAssignWith.impl.%Int.as.MulAssignWith.impl.Op.2 (constants.%Int.as.MulAssignWith.impl.Op.3a54bf.1)]
// CHECK:STDOUT:   %MulAssignWith.impl_witness_table = impl_witness_table (%Core.import_ref.187), @Int.as.MulAssignWith.impl [concrete]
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
// CHECK:STDOUT:   %impl.elem1: %.c6d = impl_witness_access constants.%MulWith.impl_witness.aa7, element1 [concrete = constants.%C.as.MulWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %a.ref, %impl.elem1
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %C.as.MulWith.impl.Op.call: init %C to %.loc28_26.1 = call %bound_method(%a.ref, %b.ref)
// CHECK:STDOUT:   return %C.as.MulWith.impl.Op.call to %return.param
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestAssign(%a.param: %ptr.00e, %b.param: %C) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.ref: %ptr.00e = name_ref a, %a
// CHECK:STDOUT:   %.loc36: ref %C = deref %a.ref
// CHECK:STDOUT:   %b.ref: %C = name_ref b, %b
// CHECK:STDOUT:   %impl.elem0: %.6ae = impl_witness_access constants.%MulAssignWith.impl_witness.cc2, element0 [concrete = constants.%C.as.MulAssignWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %.loc36, %impl.elem0
// CHECK:STDOUT:   %C.as.MulAssignWith.impl.Op.call: init %empty_tuple.type = call %bound_method(%.loc36, %b.ref)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestNamedConstraintOp(%a.param: %D, %b.param: %D) -> out %return.param: %D {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.ref: %D = name_ref a, %a
// CHECK:STDOUT:   %b.ref: %D = name_ref b, %b
// CHECK:STDOUT:   %impl.elem1: %.7df9 = impl_witness_access constants.%MulWith.impl_witness.157, element1 [concrete = constants.%D.as.MulWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %a.ref, %impl.elem1
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %D.as.MulWith.impl.Op.call: init %D to %.loc51_41.1 = call %bound_method(%a.ref, %b.ref)
// CHECK:STDOUT:   return %D.as.MulWith.impl.Op.call to %return.param
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestNamedConstraintAssign(%a.param: %ptr.4a5, %b.param: %D) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.ref: %ptr.4a5 = name_ref a, %a
// CHECK:STDOUT:   %.loc59: ref %D = deref %a.ref
// CHECK:STDOUT:   %b.ref: %D = name_ref b, %b
// CHECK:STDOUT:   %impl.elem0: %.9dd = impl_witness_access constants.%MulAssignWith.impl_witness.4bf, element0 [concrete = constants.%D.as.MulAssignWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %.loc59, %impl.elem0
// CHECK:STDOUT:   %D.as.MulAssignWith.impl.Op.call: init %empty_tuple.type = call %bound_method(%.loc59, %b.ref)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestGenericOp(%T.loc63_19.2: %Mul.type) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %MulWith.type.loc65_12.2: type = facet_type <@MulWith, @MulWith(%T.as_type.loc63_34.1)> [symbolic = %MulWith.type.loc65_12.2 (constants.%MulWith.type.2c2c47.2)]
// CHECK:STDOUT:   %require_complete.loc65: <witness> = require_complete_type %MulWith.type.loc65_12.2 [symbolic = %require_complete.loc65 (constants.%require_complete.be5)]
// CHECK:STDOUT:   %MulWith.assoc_type: type = assoc_entity_type @MulWith, @MulWith(%T.as_type.loc63_34.1) [symbolic = %MulWith.assoc_type (constants.%MulWith.assoc_type.2a7136.2)]
// CHECK:STDOUT:   %assoc1: @TestGenericOp.%MulWith.assoc_type (%MulWith.assoc_type.2a7136.2) = assoc_entity element1, imports.%Core.import_ref.7ec [symbolic = %assoc1 (constants.%assoc1.be2f1a.2)]
// CHECK:STDOUT:   %MulWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc63_19.1, @MulWith, @MulWith(%T.as_type.loc63_34.1) [symbolic = %MulWith.lookup_impl_witness (constants.%MulWith.lookup_impl_witness.557223.2)]
// CHECK:STDOUT:   %MulWith.facet: @TestGenericOp.%MulWith.type.loc65_12.2 (%MulWith.type.2c2c47.2) = facet_value %T.as_type.loc63_34.1, (%MulWith.lookup_impl_witness) [symbolic = %MulWith.facet (constants.%MulWith.facet.5d8)]
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type: type = fn_type @MulWith.WithSelf.Op, @MulWith.WithSelf(%T.as_type.loc63_34.1, %MulWith.facet) [symbolic = %MulWith.WithSelf.Op.type (constants.%MulWith.WithSelf.Op.type.b92)]
// CHECK:STDOUT:   %.loc65_12.2: type = fn_type_with_self_type %MulWith.WithSelf.Op.type, %MulWith.facet [symbolic = %.loc65_12.2 (constants.%.f8f)]
// CHECK:STDOUT:   %impl.elem1.loc65_12.2: @TestGenericOp.%.loc65_12.2 (%.f8f) = impl_witness_access %MulWith.lookup_impl_witness, element1 [symbolic = %impl.elem1.loc65_12.2 (constants.%impl.elem1.50a)]
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2: <specific function> = specific_impl_function %impl.elem1.loc65_12.2, @MulWith.WithSelf.Op(%T.as_type.loc63_34.1, %MulWith.facet) [symbolic = %specific_impl_fn.loc65_12.2 (constants.%specific_impl_fn.d61)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%a.param: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.754), %b.param: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.754)) -> out %return.param: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.754) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %a.ref: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.754) = name_ref a, %a
// CHECK:STDOUT:     %b.ref: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.754) = name_ref b, %b
// CHECK:STDOUT:     %MulWith.type.loc65_12.1: type = facet_type <@MulWith, @MulWith(constants.%T.as_type.754)> [symbolic = %MulWith.type.loc65_12.2 (constants.%MulWith.type.2c2c47.2)]
// CHECK:STDOUT:     %.loc65_12.1: @TestGenericOp.%MulWith.assoc_type (%MulWith.assoc_type.2a7136.2) = specific_constant imports.%Core.import_ref.93b, @MulWith.WithSelf(constants.%T.as_type.754, constants.%Self.023) [symbolic = %assoc1 (constants.%assoc1.be2f1a.2)]
// CHECK:STDOUT:     %Op.ref: @TestGenericOp.%MulWith.assoc_type (%MulWith.assoc_type.2a7136.2) = name_ref Op, %.loc65_12.1 [symbolic = %assoc1 (constants.%assoc1.be2f1a.2)]
// CHECK:STDOUT:     %impl.elem1.loc65_12.1: @TestGenericOp.%.loc65_12.2 (%.f8f) = impl_witness_access constants.%MulWith.lookup_impl_witness.557223.2, element1 [symbolic = %impl.elem1.loc65_12.2 (constants.%impl.elem1.50a)]
// CHECK:STDOUT:     %bound_method.loc65_12.1: <bound method> = bound_method %a.ref, %impl.elem1.loc65_12.1
// CHECK:STDOUT:     %specific_impl_fn.loc65_12.1: <specific function> = specific_impl_function %impl.elem1.loc65_12.1, @MulWith.WithSelf.Op(constants.%T.as_type.754, constants.%MulWith.facet.5d8) [symbolic = %specific_impl_fn.loc65_12.2 (constants.%specific_impl_fn.d61)]
// CHECK:STDOUT:     %bound_method.loc65_12.2: <bound method> = bound_method %a.ref, %specific_impl_fn.loc65_12.1
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %MulWith.WithSelf.Op.call: init @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.754) to %.loc63_46.1 = call %bound_method.loc65_12.2(%a.ref, %b.ref)
// CHECK:STDOUT:     return %MulWith.WithSelf.Op.call to %return.param
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestGenericAssign(%T.loc69_23.2: %MulAssign.type) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %MulAssignWith.type.loc71_6.2: type = facet_type <@MulAssignWith, @MulAssignWith(%T.as_type.loc69_45.1)> [symbolic = %MulAssignWith.type.loc71_6.2 (constants.%MulAssignWith.type.7b07ae.2)]
// CHECK:STDOUT:   %require_complete.loc71: <witness> = require_complete_type %MulAssignWith.type.loc71_6.2 [symbolic = %require_complete.loc71 (constants.%require_complete.8f4020.2)]
// CHECK:STDOUT:   %MulAssignWith.assoc_type: type = assoc_entity_type @MulAssignWith, @MulAssignWith(%T.as_type.loc69_45.1) [symbolic = %MulAssignWith.assoc_type (constants.%MulAssignWith.assoc_type.f620a1.2)]
// CHECK:STDOUT:   %assoc0: @TestGenericAssign.%MulAssignWith.assoc_type (%MulAssignWith.assoc_type.f620a1.2) = assoc_entity element0, imports.%Core.import_ref.e66 [symbolic = %assoc0 (constants.%assoc0.26ef9d.2)]
// CHECK:STDOUT:   %MulAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc69_23.1, @MulAssignWith, @MulAssignWith(%T.as_type.loc69_45.1) [symbolic = %MulAssignWith.lookup_impl_witness (constants.%MulAssignWith.lookup_impl_witness)]
// CHECK:STDOUT:   %MulAssignWith.facet: @TestGenericAssign.%MulAssignWith.type.loc71_6.2 (%MulAssignWith.type.7b07ae.2) = facet_value %T.as_type.loc69_45.1, (%MulAssignWith.lookup_impl_witness) [symbolic = %MulAssignWith.facet (constants.%MulAssignWith.facet.f61)]
// CHECK:STDOUT:   %MulAssignWith.WithSelf.Op.type: type = fn_type @MulAssignWith.WithSelf.Op, @MulAssignWith.WithSelf(%T.as_type.loc69_45.1, %MulAssignWith.facet) [symbolic = %MulAssignWith.WithSelf.Op.type (constants.%MulAssignWith.WithSelf.Op.type.acd)]
// CHECK:STDOUT:   %.loc71_6.2: type = fn_type_with_self_type %MulAssignWith.WithSelf.Op.type, %MulAssignWith.facet [symbolic = %.loc71_6.2 (constants.%.812)]
// CHECK:STDOUT:   %impl.elem0.loc71_6.2: @TestGenericAssign.%.loc71_6.2 (%.812) = impl_witness_access %MulAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc71_6.2 (constants.%impl.elem0.13d)]
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2: <specific function> = specific_impl_function %impl.elem0.loc71_6.2, @MulAssignWith.WithSelf.Op(%T.as_type.loc69_45.1, %MulAssignWith.facet) [symbolic = %specific_impl_fn.loc71_6.2 (constants.%specific_impl_fn.ce8)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%a.param: @TestGenericAssign.%ptr.loc69_45.1 (%ptr.d9b), %b.param: @TestGenericAssign.%T.as_type.loc69_45.1 (%T.as_type.157)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %a.ref: @TestGenericAssign.%ptr.loc69_45.1 (%ptr.d9b) = name_ref a, %a
// CHECK:STDOUT:     %.loc71_3: ref @TestGenericAssign.%T.as_type.loc69_45.1 (%T.as_type.157) = deref %a.ref
// CHECK:STDOUT:     %b.ref: @TestGenericAssign.%T.as_type.loc69_45.1 (%T.as_type.157) = name_ref b, %b
// CHECK:STDOUT:     %MulAssignWith.type.loc71_6.1: type = facet_type <@MulAssignWith, @MulAssignWith(constants.%T.as_type.157)> [symbolic = %MulAssignWith.type.loc71_6.2 (constants.%MulAssignWith.type.7b07ae.2)]
// CHECK:STDOUT:     %.loc71_6.1: @TestGenericAssign.%MulAssignWith.assoc_type (%MulAssignWith.assoc_type.f620a1.2) = specific_constant imports.%Core.import_ref.125, @MulAssignWith.WithSelf(constants.%T.as_type.157, constants.%Self.f09) [symbolic = %assoc0 (constants.%assoc0.26ef9d.2)]
// CHECK:STDOUT:     %Op.ref: @TestGenericAssign.%MulAssignWith.assoc_type (%MulAssignWith.assoc_type.f620a1.2) = name_ref Op, %.loc71_6.1 [symbolic = %assoc0 (constants.%assoc0.26ef9d.2)]
// CHECK:STDOUT:     %impl.elem0.loc71_6.1: @TestGenericAssign.%.loc71_6.2 (%.812) = impl_witness_access constants.%MulAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc71_6.2 (constants.%impl.elem0.13d)]
// CHECK:STDOUT:     %bound_method.loc71_6.1: <bound method> = bound_method %.loc71_3, %impl.elem0.loc71_6.1
// CHECK:STDOUT:     %specific_impl_fn.loc71_6.1: <specific function> = specific_impl_function %impl.elem0.loc71_6.1, @MulAssignWith.WithSelf.Op(constants.%T.as_type.157, constants.%MulAssignWith.facet.f61) [symbolic = %specific_impl_fn.loc71_6.2 (constants.%specific_impl_fn.ce8)]
// CHECK:STDOUT:     %bound_method.loc71_6.2: <bound method> = bound_method %.loc71_3, %specific_impl_fn.loc71_6.1
// CHECK:STDOUT:     %MulAssignWith.WithSelf.Op.call: init %empty_tuple.type = call %bound_method.loc71_6.2(%.loc71_3, %b.ref)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%T.cca) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.de0
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%T.cca
// CHECK:STDOUT:   %T.as_type.loc63_34.1 => constants.%T.as_type.754
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.707
// CHECK:STDOUT:   %a.param_patt.loc63_32.2 => constants.%a.param_patt.322
// CHECK:STDOUT:   %a.patt.loc63_32.2 => constants.%a.patt.40d
// CHECK:STDOUT:   %b.param_patt.loc63_38.2 => constants.%b.param_patt.c92
// CHECK:STDOUT:   %b.patt.loc63_38.2 => constants.%b.patt.dbf
// CHECK:STDOUT:   %.loc63_46.2 => constants.%.f6d
// CHECK:STDOUT:   %return.param_patt.loc63_46.2 => constants.%return.param_patt.790
// CHECK:STDOUT:   %return.patt.loc63_43.2 => constants.%return.patt.159
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%T.83d) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.0ac
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%T.83d
// CHECK:STDOUT:   %T.as_type.loc69_45.1 => constants.%T.as_type.157
// CHECK:STDOUT:   %ptr.loc69_45.1 => constants.%ptr.d9b
// CHECK:STDOUT:   %pattern_type.loc69_42 => constants.%pattern_type.be0
// CHECK:STDOUT:   %a.param_patt.loc69_42.2 => constants.%a.param_patt.dc9
// CHECK:STDOUT:   %a.patt.loc69_42.2 => constants.%a.patt.5c5
// CHECK:STDOUT:   %pattern_type.loc69_49 => constants.%pattern_type.60f
// CHECK:STDOUT:   %b.param_patt.loc69_49.2 => constants.%b.param_patt.6cf
// CHECK:STDOUT:   %b.patt.loc69_49.2 => constants.%b.patt.5f6
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%Mul.facet.ef0) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.de0
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%Mul.facet.ef0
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
// CHECK:STDOUT:   %MulWith.type.loc65_12.2 => constants.%MulWith.type.965
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.82c
// CHECK:STDOUT:   %MulWith.assoc_type => constants.%MulWith.assoc_type.813
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.930
// CHECK:STDOUT:   %MulWith.lookup_impl_witness => constants.%MulWith.impl_witness.aa7
// CHECK:STDOUT:   %MulWith.facet => constants.%MulWith.facet.c64
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type => constants.%MulWith.WithSelf.Op.type.19a
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.c6d
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%C.as.MulWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%C.as.MulWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%MulAssign.facet.644) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.0ac
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%MulAssign.facet.644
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
// CHECK:STDOUT:   %MulAssignWith.type.loc71_6.2 => constants.%MulAssignWith.type.5f6
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.772
// CHECK:STDOUT:   %MulAssignWith.assoc_type => constants.%MulAssignWith.assoc_type.06c
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.4c2
// CHECK:STDOUT:   %MulAssignWith.lookup_impl_witness => constants.%MulAssignWith.impl_witness.cc2
// CHECK:STDOUT:   %MulAssignWith.facet => constants.%MulAssignWith.facet.c2e
// CHECK:STDOUT:   %MulAssignWith.WithSelf.Op.type => constants.%MulAssignWith.WithSelf.Op.type.164
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.6ae
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%C.as.MulAssignWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%C.as.MulAssignWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%Mul.facet.e20) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.de0
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%Mul.facet.e20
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
// CHECK:STDOUT:   %MulWith.type.loc65_12.2 => constants.%MulWith.type.181
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.dfa
// CHECK:STDOUT:   %MulWith.assoc_type => constants.%MulWith.assoc_type.1e9
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.2af
// CHECK:STDOUT:   %MulWith.lookup_impl_witness => constants.%MulWith.impl_witness.157
// CHECK:STDOUT:   %MulWith.facet => constants.%MulWith.facet.f87
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type => constants.%MulWith.WithSelf.Op.type.cb5
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.7df9
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%D.as.MulWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%D.as.MulWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%MulAssign.facet.e80) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.0ac
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%MulAssign.facet.e80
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
// CHECK:STDOUT:   %MulAssignWith.type.loc71_6.2 => constants.%MulAssignWith.type.068
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.6d9
// CHECK:STDOUT:   %MulAssignWith.assoc_type => constants.%MulAssignWith.assoc_type.26b
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.770
// CHECK:STDOUT:   %MulAssignWith.lookup_impl_witness => constants.%MulAssignWith.impl_witness.4bf
// CHECK:STDOUT:   %MulAssignWith.facet => constants.%MulAssignWith.facet.d39
// CHECK:STDOUT:   %MulAssignWith.WithSelf.Op.type => constants.%MulAssignWith.WithSelf.Op.type.2bf
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.9dd
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%D.as.MulAssignWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%D.as.MulAssignWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%Mul.facet.0e4) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.de0
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%Mul.facet.0e4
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
// CHECK:STDOUT:   %MulWith.type.loc65_12.2 => constants.%MulWith.type.5ad
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.219
// CHECK:STDOUT:   %MulWith.assoc_type => constants.%MulWith.assoc_type.dd0
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.16f
// CHECK:STDOUT:   %MulWith.lookup_impl_witness => constants.%MulWith.impl_witness.964
// CHECK:STDOUT:   %MulWith.facet => constants.%MulWith.facet.d8b
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type => constants.%MulWith.WithSelf.Op.type.d43
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.e3f
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%Int.as.MulWith.impl.Op.b9c
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%Int.as.MulWith.impl.Op.specific_fn.121
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%MulAssign.facet.402) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.0ac
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%MulAssign.facet.402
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
// CHECK:STDOUT:   %MulAssignWith.type.loc71_6.2 => constants.%MulAssignWith.type.806
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.e6a
// CHECK:STDOUT:   %MulAssignWith.assoc_type => constants.%MulAssignWith.assoc_type.fc8
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.864
// CHECK:STDOUT:   %MulAssignWith.lookup_impl_witness => constants.%MulAssignWith.impl_witness.23e
// CHECK:STDOUT:   %MulAssignWith.facet => constants.%MulAssignWith.facet.93f
// CHECK:STDOUT:   %MulAssignWith.WithSelf.Op.type => constants.%MulAssignWith.WithSelf.Op.type.8c7
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.aa3
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%Int.as.MulAssignWith.impl.Op.12cbf4.2
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%Int.as.MulAssignWith.impl.Op.specific_fn.129fdc.1
// CHECK:STDOUT: }
// CHECK:STDOUT:
