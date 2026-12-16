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
// CHECK:STDOUT:   %MulWith.type.b00: type = facet_type <@MulWith, @MulWith(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.ca7: %MulWith.type.b00 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %MulWith.assoc_type.c81: type = assoc_entity_type @MulWith, @MulWith(%Other) [symbolic]
// CHECK:STDOUT:   %assoc1.7de: %MulWith.assoc_type.c81 = assoc_entity element1, imports.%Core.Op.9cc [symbolic]
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type.a35: type = fn_type @MulWith.WithSelf.Op, @MulWith.WithSelf(%Other, %Self.ca7) [symbolic]
// CHECK:STDOUT:   %MulWith.WithSelf.Op.94b: %MulWith.WithSelf.Op.type.a35 = struct_value () [symbolic]
// CHECK:STDOUT:   %MulWith.type.1af: type = facet_type <@MulWith, @MulWith(%C)> [concrete]
// CHECK:STDOUT:   %MulWith.assoc_type.813: type = assoc_entity_type @MulWith, @MulWith(%C) [concrete]
// CHECK:STDOUT:   %assoc1.b11: %MulWith.assoc_type.813 = assoc_entity element1, imports.%Core.Op.9cc [concrete]
// CHECK:STDOUT:   %MulWith.impl_witness.fda: <witness> = impl_witness @C.as.MulWith.impl.%MulWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %pattern_type.4a7: type = pattern_type %C [concrete]
// CHECK:STDOUT:   %.79c3: Core.Form = init_form %C [concrete]
// CHECK:STDOUT:   %return.param_patt.415: %pattern_type.4a7 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.340: %pattern_type.4a7 = return_slot_pattern %return.param_patt.415, %C [concrete]
// CHECK:STDOUT:   %C.as.MulWith.impl.Op.type: type = fn_type @C.as.MulWith.impl.Op [concrete]
// CHECK:STDOUT:   %C.as.MulWith.impl.Op: %C.as.MulWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %MulWith.facet.472: %MulWith.type.1af = facet_value %C, (%MulWith.impl_witness.fda) [concrete]
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type.061: type = fn_type @MulWith.WithSelf.Op, @MulWith.WithSelf(%C, %MulWith.facet.472) [concrete]
// CHECK:STDOUT:   %MulAssignWith.type.5a2: type = facet_type <@MulAssignWith, @MulAssignWith(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.ac1: %MulAssignWith.type.5a2 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %MulAssignWith.assoc_type.5ad: type = assoc_entity_type @MulAssignWith, @MulAssignWith(%Other) [symbolic]
// CHECK:STDOUT:   %assoc0.1b9: %MulAssignWith.assoc_type.5ad = assoc_entity element0, imports.%Core.Op.d7d [symbolic]
// CHECK:STDOUT:   %MulAssignWith.WithSelf.Op.type.573: type = fn_type @MulAssignWith.WithSelf.Op, @MulAssignWith.WithSelf(%Other, %Self.ac1) [symbolic]
// CHECK:STDOUT:   %MulAssignWith.WithSelf.Op.1a9: %MulAssignWith.WithSelf.Op.type.573 = struct_value () [symbolic]
// CHECK:STDOUT:   %MulAssignWith.type.bdf: type = facet_type <@MulAssignWith, @MulAssignWith(%C)> [concrete]
// CHECK:STDOUT:   %MulAssignWith.impl_witness.233: <witness> = impl_witness @C.as.MulAssignWith.impl.%MulAssignWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %MulAssignWith.assoc_type.06c: type = assoc_entity_type @MulAssignWith, @MulAssignWith(%C) [concrete]
// CHECK:STDOUT:   %assoc0.7ff: %MulAssignWith.assoc_type.06c = assoc_entity element0, imports.%Core.Op.d7d [concrete]
// CHECK:STDOUT:   %C.as.MulAssignWith.impl.Op.type: type = fn_type @C.as.MulAssignWith.impl.Op [concrete]
// CHECK:STDOUT:   %C.as.MulAssignWith.impl.Op: %C.as.MulAssignWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %MulAssignWith.facet.09b: %MulAssignWith.type.bdf = facet_value %C, (%MulAssignWith.impl_witness.233) [concrete]
// CHECK:STDOUT:   %MulAssignWith.WithSelf.Op.type.4d5: type = fn_type @MulAssignWith.WithSelf.Op, @MulAssignWith.WithSelf(%C, %MulAssignWith.facet.09b) [concrete]
// CHECK:STDOUT:   %a.param_patt.2a5: %pattern_type.4a7 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.a30: %pattern_type.4a7 = wrapper_binding_pattern a, %a.param_patt.2a5 [concrete]
// CHECK:STDOUT:   %b.param_patt.45f: %pattern_type.4a7 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.562: %pattern_type.4a7 = wrapper_binding_pattern b, %b.param_patt.45f [concrete]
// CHECK:STDOUT:   %.3ee: type = fn_type_with_self_type %MulWith.WithSelf.Op.type.061, %MulWith.facet.472 [concrete]
// CHECK:STDOUT:   %ptr.00e: type = ptr_type %C [concrete]
// CHECK:STDOUT:   %pattern_type.842: type = pattern_type %ptr.00e [concrete]
// CHECK:STDOUT:   %a.param_patt.4fa: %pattern_type.842 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.eba3: %pattern_type.842 = wrapper_binding_pattern a, %a.param_patt.4fa [concrete]
// CHECK:STDOUT:   %.79d: type = fn_type_with_self_type %MulAssignWith.WithSelf.Op.type.4d5, %MulAssignWith.facet.09b [concrete]
// CHECK:STDOUT:   %D: type = class_type @D [concrete]
// CHECK:STDOUT:   %Mul.type: type = facet_type <@Mul> [concrete]
// CHECK:STDOUT:   %MulWith.impl_witness.5d8: <witness> = impl_witness @D.as.MulWith.impl.%MulWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %pattern_type.331: type = pattern_type %D [concrete]
// CHECK:STDOUT:   %.84d: Core.Form = init_form %D [concrete]
// CHECK:STDOUT:   %return.param_patt.835: %pattern_type.331 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.5ef: %pattern_type.331 = return_slot_pattern %return.param_patt.835, %D [concrete]
// CHECK:STDOUT:   %D.as.MulWith.impl.Op.type: type = fn_type @D.as.MulWith.impl.Op [concrete]
// CHECK:STDOUT:   %D.as.MulWith.impl.Op: %D.as.MulWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %MulWith.type.59e: type = facet_type <@MulWith, @MulWith(%D)> [concrete]
// CHECK:STDOUT:   %MulWith.facet.be3: %MulWith.type.59e = facet_value %D, (%MulWith.impl_witness.5d8) [concrete]
// CHECK:STDOUT:   %MulWith.assoc_type.1e9: type = assoc_entity_type @MulWith, @MulWith(%D) [concrete]
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type.771: type = fn_type @MulWith.WithSelf.Op, @MulWith.WithSelf(%D, %MulWith.facet.be3) [concrete]
// CHECK:STDOUT:   %assoc1.846: %MulWith.assoc_type.1e9 = assoc_entity element1, imports.%Core.Op.9cc [concrete]
// CHECK:STDOUT:   %MulAssign.type: type = facet_type <@MulAssign> [concrete]
// CHECK:STDOUT:   %MulAssignWith.impl_witness.b9c: <witness> = impl_witness @D.as.MulAssignWith.impl.%MulAssignWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %D.as.MulAssignWith.impl.Op.type: type = fn_type @D.as.MulAssignWith.impl.Op [concrete]
// CHECK:STDOUT:   %D.as.MulAssignWith.impl.Op: %D.as.MulAssignWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %MulAssignWith.type.e97: type = facet_type <@MulAssignWith, @MulAssignWith(%D)> [concrete]
// CHECK:STDOUT:   %MulAssignWith.facet.58a: %MulAssignWith.type.e97 = facet_value %D, (%MulAssignWith.impl_witness.b9c) [concrete]
// CHECK:STDOUT:   %MulAssignWith.WithSelf.Op.type.c4a: type = fn_type @MulAssignWith.WithSelf.Op, @MulAssignWith.WithSelf(%D, %MulAssignWith.facet.58a) [concrete]
// CHECK:STDOUT:   %MulAssignWith.assoc_type.26b: type = assoc_entity_type @MulAssignWith, @MulAssignWith(%D) [concrete]
// CHECK:STDOUT:   %assoc0.477: %MulAssignWith.assoc_type.26b = assoc_entity element0, imports.%Core.Op.d7d [concrete]
// CHECK:STDOUT:   %a.param_patt.d0e: %pattern_type.331 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.ec5: %pattern_type.331 = wrapper_binding_pattern a, %a.param_patt.d0e [concrete]
// CHECK:STDOUT:   %b.param_patt.110: %pattern_type.331 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.14c: %pattern_type.331 = wrapper_binding_pattern b, %b.param_patt.110 [concrete]
// CHECK:STDOUT:   %.6eb: type = fn_type_with_self_type %MulWith.WithSelf.Op.type.771, %MulWith.facet.be3 [concrete]
// CHECK:STDOUT:   %ptr.4a5: type = ptr_type %D [concrete]
// CHECK:STDOUT:   %pattern_type.ceb: type = pattern_type %ptr.4a5 [concrete]
// CHECK:STDOUT:   %a.param_patt.609: %pattern_type.ceb = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.fac: %pattern_type.ceb = wrapper_binding_pattern a, %a.param_patt.609 [concrete]
// CHECK:STDOUT:   %.bbcc: type = fn_type_with_self_type %MulAssignWith.WithSelf.Op.type.c4a, %MulAssignWith.facet.58a [concrete]
// CHECK:STDOUT:   %pattern_type.351: type = pattern_type %Mul.type [concrete]
// CHECK:STDOUT:   %T.patt.74b: %pattern_type.351 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.eb6: %Mul.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.8db: type = facet_access_type %T.eb6 [symbolic]
// CHECK:STDOUT:   %pattern_type.bb5: type = pattern_type %T.as_type.8db [symbolic]
// CHECK:STDOUT:   %a.param_patt.1f6: %pattern_type.bb5 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %a.patt.bbf: %pattern_type.bb5 = wrapper_binding_pattern a, %a.param_patt.1f6 [symbolic]
// CHECK:STDOUT:   %b.param_patt.343: %pattern_type.bb5 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %b.patt.8b9: %pattern_type.bb5 = wrapper_binding_pattern b, %b.param_patt.343 [symbolic]
// CHECK:STDOUT:   %.48d: Core.Form = init_form %T.as_type.8db [symbolic]
// CHECK:STDOUT:   %return.param_patt.24c: %pattern_type.bb5 = out_param_pattern [symbolic]
// CHECK:STDOUT:   %return.patt.b5b: %pattern_type.bb5 = return_slot_pattern %return.param_patt.24c, %T.as_type.8db [symbolic]
// CHECK:STDOUT:   %MulWith.type.8d936c.2: type = facet_type <@MulWith, @MulWith(%T.as_type.8db)> [symbolic]
// CHECK:STDOUT:   %MulWith.assoc_type.646c21.2: type = assoc_entity_type @MulWith, @MulWith(%T.as_type.8db) [symbolic]
// CHECK:STDOUT:   %assoc1.727cfc.2: %MulWith.assoc_type.646c21.2 = assoc_entity element1, imports.%Core.Op.9cc [symbolic]
// CHECK:STDOUT:   %require_complete.73d: <witness> = require_complete_type %MulWith.type.8d936c.2 [symbolic]
// CHECK:STDOUT:   %MulWith.lookup_impl_witness.ec6: <witness> = lookup_impl_witness %T.eb6, @MulWith, @MulWith(%T.as_type.8db) [symbolic]
// CHECK:STDOUT:   %MulWith.facet.f36: %MulWith.type.8d936c.2 = facet_value %T.as_type.8db, (%MulWith.lookup_impl_witness.ec6) [symbolic]
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type.62b: type = fn_type @MulWith.WithSelf.Op, @MulWith.WithSelf(%T.as_type.8db, %MulWith.facet.f36) [symbolic]
// CHECK:STDOUT:   %.232: type = fn_type_with_self_type %MulWith.WithSelf.Op.type.62b, %MulWith.facet.f36 [symbolic]
// CHECK:STDOUT:   %impl.elem1.880: %.232 = impl_witness_access %MulWith.lookup_impl_witness.ec6, element1 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.493: <specific function> = specific_impl_function %impl.elem1.880, @MulWith.WithSelf.Op(%T.as_type.8db, %MulWith.facet.f36) [symbolic]
// CHECK:STDOUT:   %pattern_type.d00: type = pattern_type %MulAssign.type [concrete]
// CHECK:STDOUT:   %T.patt.e28: %pattern_type.d00 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.36c: %MulAssign.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.07d: type = facet_access_type %T.36c [symbolic]
// CHECK:STDOUT:   %ptr.6e1: type = ptr_type %T.as_type.07d [symbolic]
// CHECK:STDOUT:   %pattern_type.2fd: type = pattern_type %ptr.6e1 [symbolic]
// CHECK:STDOUT:   %a.param_patt.80e: %pattern_type.2fd = value_param_pattern [symbolic]
// CHECK:STDOUT:   %a.patt.eba8: %pattern_type.2fd = wrapper_binding_pattern a, %a.param_patt.80e [symbolic]
// CHECK:STDOUT:   %pattern_type.349: type = pattern_type %T.as_type.07d [symbolic]
// CHECK:STDOUT:   %b.param_patt.136: %pattern_type.349 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %b.patt.27e: %pattern_type.349 = wrapper_binding_pattern b, %b.param_patt.136 [symbolic]
// CHECK:STDOUT:   %MulAssignWith.type.49360e.2: type = facet_type <@MulAssignWith, @MulAssignWith(%T.as_type.07d)> [symbolic]
// CHECK:STDOUT:   %MulAssignWith.assoc_type.da1efb.2: type = assoc_entity_type @MulAssignWith, @MulAssignWith(%T.as_type.07d) [symbolic]
// CHECK:STDOUT:   %assoc0.1e3dff.2: %MulAssignWith.assoc_type.da1efb.2 = assoc_entity element0, imports.%Core.Op.d7d [symbolic]
// CHECK:STDOUT:   %require_complete.bfd3f9.2: <witness> = require_complete_type %MulAssignWith.type.49360e.2 [symbolic]
// CHECK:STDOUT:   %MulAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.36c, @MulAssignWith, @MulAssignWith(%T.as_type.07d) [symbolic]
// CHECK:STDOUT:   %MulAssignWith.facet.bf0: %MulAssignWith.type.49360e.2 = facet_value %T.as_type.07d, (%MulAssignWith.lookup_impl_witness) [symbolic]
// CHECK:STDOUT:   %MulAssignWith.WithSelf.Op.type.31a: type = fn_type @MulAssignWith.WithSelf.Op, @MulAssignWith.WithSelf(%T.as_type.07d, %MulAssignWith.facet.bf0) [symbolic]
// CHECK:STDOUT:   %.94d: type = fn_type_with_self_type %MulAssignWith.WithSelf.Op.type.31a, %MulAssignWith.facet.bf0 [symbolic]
// CHECK:STDOUT:   %impl.elem0.d82: %.94d = impl_witness_access %MulAssignWith.lookup_impl_witness, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.131: <specific function> = specific_impl_function %impl.elem0.d82, @MulAssignWith.WithSelf.Op(%T.as_type.07d, %MulAssignWith.facet.bf0) [symbolic]
// CHECK:STDOUT:   %int_32: Core.IntLiteral = int_value 32 [concrete]
// CHECK:STDOUT:   %N: Core.IntLiteral = symbolic_binding N, 0 [symbolic]
// CHECK:STDOUT:   %Int.d4bbe0.1: type = class_type @Int, @Int(%N) [symbolic]
// CHECK:STDOUT:   %i32: type = class_type @Int, @Int(%int_32) [concrete]
// CHECK:STDOUT:   %pattern_type.d94: type = pattern_type %i32 [concrete]
// CHECK:STDOUT:   %ptr.a17: type = ptr_type %i32 [concrete]
// CHECK:STDOUT:   %pattern_type.7dc: type = pattern_type %ptr.a17 [concrete]
// CHECK:STDOUT:   %i32.builtin: type = int_type signed, %int_32 [concrete]
// CHECK:STDOUT:   %complete_type.f8a: <witness> = complete_type_witness %i32.builtin [concrete]
// CHECK:STDOUT:   %Mul.facet.18c: %Mul.type = facet_value %C, (%MulWith.impl_witness.fda) [concrete]
// CHECK:STDOUT:   %MulAssign.facet.262: %MulAssign.type = facet_value %C, (%MulAssignWith.impl_witness.233) [concrete]
// CHECK:STDOUT:   %Mul.facet.d1d: %Mul.type = facet_value %D, (%MulWith.impl_witness.5d8) [concrete]
// CHECK:STDOUT:   %MulAssign.facet.fd5: %MulAssign.type = facet_value %D, (%MulAssignWith.impl_witness.b9c) [concrete]
// CHECK:STDOUT:   %Int.as.MulWith.impl.Op.type.e1b: type = fn_type @Int.as.MulWith.impl.Op.1, @Int.as.MulWith.impl.092(%N) [symbolic]
// CHECK:STDOUT:   %Int.as.MulWith.impl.Op.9bc: %Int.as.MulWith.impl.Op.type.e1b = struct_value () [symbolic]
// CHECK:STDOUT:   %ImplicitAs.type.588eac.1: type = facet_type <@ImplicitAs, @ImplicitAs(%Int.d4bbe0.1)> [symbolic]
// CHECK:STDOUT:   %U.198: %ImplicitAs.type.588eac.1 = symbolic_binding U, 1 [symbolic]
// CHECK:STDOUT:   %MulWith.type.eac: type = facet_type <@MulWith, @MulWith(%i32)> [concrete]
// CHECK:STDOUT:   %MulWith.impl_witness.9e3: <witness> = impl_witness imports.%MulWith.impl_witness_table.88d, @Int.as.MulWith.impl.092(%int_32) [concrete]
// CHECK:STDOUT:   %MulWith.assoc_type.dd0: type = assoc_entity_type @MulWith, @MulWith(%i32) [concrete]
// CHECK:STDOUT:   %assoc1.a50: %MulWith.assoc_type.dd0 = assoc_entity element1, imports.%Core.Op.9cc [concrete]
// CHECK:STDOUT:   %complete_type.00c: <witness> = complete_type_witness %MulWith.type.eac [concrete]
// CHECK:STDOUT:   %Int.as.MulWith.impl.Op.type.f6f: type = fn_type @Int.as.MulWith.impl.Op.1, @Int.as.MulWith.impl.092(%int_32) [concrete]
// CHECK:STDOUT:   %Int.as.MulWith.impl.Op.7c7: %Int.as.MulWith.impl.Op.type.f6f = struct_value () [concrete]
// CHECK:STDOUT:   %Mul.facet.10c: %Mul.type = facet_value %i32, (%MulWith.impl_witness.9e3) [concrete]
// CHECK:STDOUT:   %a.param_patt.076: %pattern_type.d94 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.96f: %pattern_type.d94 = wrapper_binding_pattern a, %a.param_patt.076 [concrete]
// CHECK:STDOUT:   %b.param_patt.1a2: %pattern_type.d94 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.3ca: %pattern_type.d94 = wrapper_binding_pattern b, %b.param_patt.1a2 [concrete]
// CHECK:STDOUT:   %.0b3: Core.Form = init_form %i32 [concrete]
// CHECK:STDOUT:   %return.param_patt.299: %pattern_type.d94 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.6fa: %pattern_type.d94 = return_slot_pattern %return.param_patt.299, %i32 [concrete]
// CHECK:STDOUT:   %Int.as.MulAssignWith.impl.Op.type.60a1ac.1: type = fn_type @Int.as.MulAssignWith.impl.Op.1, @Int.as.MulAssignWith.impl(%N, %U.198) [symbolic]
// CHECK:STDOUT:   %Int.as.MulAssignWith.impl.Op.3bca81.1: %Int.as.MulAssignWith.impl.Op.type.60a1ac.1 = struct_value () [symbolic]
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
// CHECK:STDOUT:   %MulAssignWith.type.857: type = facet_type <@MulAssignWith, @MulAssignWith(%i32)> [concrete]
// CHECK:STDOUT:   %MulAssignWith.impl_witness.81b: <witness> = impl_witness imports.%MulAssignWith.impl_witness_table, @Int.as.MulAssignWith.impl(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %MulAssign.facet.0f6: %MulAssign.type = facet_value %i32, (%MulAssignWith.impl_witness.81b) [concrete]
// CHECK:STDOUT:   %a.param_patt.977: %pattern_type.7dc = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.b70: %pattern_type.7dc = wrapper_binding_pattern a, %a.param_patt.977 [concrete]
// CHECK:STDOUT:   %complete_type.498: <witness> = complete_type_witness %MulWith.type.1af [concrete]
// CHECK:STDOUT:   %complete_type.a56: <witness> = complete_type_witness %ptr.00e [concrete]
// CHECK:STDOUT:   %complete_type.512: <witness> = complete_type_witness %MulAssignWith.type.bdf [concrete]
// CHECK:STDOUT:   %complete_type.c7a: <witness> = complete_type_witness %MulWith.type.59e [concrete]
// CHECK:STDOUT:   %complete_type.320: <witness> = complete_type_witness %ptr.4a5 [concrete]
// CHECK:STDOUT:   %complete_type.bc3: <witness> = complete_type_witness %MulAssignWith.type.e97 [concrete]
// CHECK:STDOUT:   %MulWith.facet.16d: %MulWith.type.eac = facet_value %i32, (%MulWith.impl_witness.9e3) [concrete]
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type.426: type = fn_type @MulWith.WithSelf.Op, @MulWith.WithSelf(%i32, %MulWith.facet.16d) [concrete]
// CHECK:STDOUT:   %.07d: type = fn_type_with_self_type %MulWith.WithSelf.Op.type.426, %MulWith.facet.16d [concrete]
// CHECK:STDOUT:   %Int.as.MulWith.impl.Op.specific_fn.ebc: <specific function> = specific_function %Int.as.MulWith.impl.Op.7c7, @Int.as.MulWith.impl.Op.1(%int_32) [concrete]
// CHECK:STDOUT:   %complete_type.1b1: <witness> = complete_type_witness %ptr.a17 [concrete]
// CHECK:STDOUT:   %MulAssignWith.assoc_type.fc8: type = assoc_entity_type @MulAssignWith, @MulAssignWith(%i32) [concrete]
// CHECK:STDOUT:   %assoc0.48c: %MulAssignWith.assoc_type.fc8 = assoc_entity element0, imports.%Core.Op.d7d [concrete]
// CHECK:STDOUT:   %complete_type.273: <witness> = complete_type_witness %MulAssignWith.type.857 [concrete]
// CHECK:STDOUT:   %MulAssignWith.facet.f72: %MulAssignWith.type.857 = facet_value %i32, (%MulAssignWith.impl_witness.81b) [concrete]
// CHECK:STDOUT:   %MulAssignWith.WithSelf.Op.type.dd5: type = fn_type @MulAssignWith.WithSelf.Op, @MulAssignWith.WithSelf(%i32, %MulAssignWith.facet.f72) [concrete]
// CHECK:STDOUT:   %.ecd: type = fn_type_with_self_type %MulAssignWith.WithSelf.Op.type.dd5, %MulAssignWith.facet.f72 [concrete]
// CHECK:STDOUT:   %Int.as.MulAssignWith.impl.Op.type.500f5c.2: type = fn_type @Int.as.MulAssignWith.impl.Op.1, @Int.as.MulAssignWith.impl(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %Int.as.MulAssignWith.impl.Op.e1faf4.2: %Int.as.MulAssignWith.impl.Op.type.500f5c.2 = struct_value () [concrete]
// CHECK:STDOUT:   %Int.as.MulAssignWith.impl.Op.specific_fn.8afef6.1: <specific function> = specific_function %Int.as.MulAssignWith.impl.Op.e1faf4.2, @Int.as.MulAssignWith.impl.Op.1(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core.import_ref.c90: @MulWith.WithSelf.%MulWith.assoc_type (%MulWith.assoc_type.c81) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @MulWith.WithSelf.%assoc1 (constants.%assoc1.7de)]
// CHECK:STDOUT:   %Core.Op.9cc: @MulWith.WithSelf.%MulWith.WithSelf.Op.type (%MulWith.WithSelf.Op.type.a35) = import_ref Core//prelude/operators/arithmetic, Op, loaded [symbolic = @MulWith.WithSelf.%MulWith.WithSelf.Op (constants.%MulWith.WithSelf.Op.94b)]
// CHECK:STDOUT:   %Core.import_ref.b0a: @MulAssignWith.WithSelf.%MulAssignWith.assoc_type (%MulAssignWith.assoc_type.5ad) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @MulAssignWith.WithSelf.%assoc0 (constants.%assoc0.1b9)]
// CHECK:STDOUT:   %Core.Op.d7d: @MulAssignWith.WithSelf.%MulAssignWith.WithSelf.Op.type (%MulAssignWith.WithSelf.Op.type.573) = import_ref Core//prelude/operators/arithmetic, Op, loaded [symbolic = @MulAssignWith.WithSelf.%MulAssignWith.WithSelf.Op (constants.%MulAssignWith.WithSelf.Op.1a9)]
// CHECK:STDOUT:   %Core.import_ref.ebd: type = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.MulWith.impl.092.%Int (constants.%Int.d4bbe0.1)]
// CHECK:STDOUT:   %Core.import_ref.638: @Int.as.MulWith.impl.092.%Int.as.MulWith.impl.Op.type (%Int.as.MulWith.impl.Op.type.e1b) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.MulWith.impl.092.%Int.as.MulWith.impl.Op (constants.%Int.as.MulWith.impl.Op.9bc)]
// CHECK:STDOUT:   %MulWith.impl_witness_table.88d = impl_witness_table (%Core.import_ref.ebd, %Core.import_ref.638), @Int.as.MulWith.impl.092 [concrete]
// CHECK:STDOUT:   %Core.import_ref.207: @Int.as.MulAssignWith.impl.%Int.as.MulAssignWith.impl.Op.type.2 (%Int.as.MulAssignWith.impl.Op.type.60a1ac.1) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.MulAssignWith.impl.%Int.as.MulAssignWith.impl.Op.2 (constants.%Int.as.MulAssignWith.impl.Op.3bca81.1)]
// CHECK:STDOUT:   %MulAssignWith.impl_witness_table = impl_witness_table (%Core.import_ref.207), @Int.as.MulAssignWith.impl [concrete]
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
// CHECK:STDOUT:   %impl.elem1: %.3ee = impl_witness_access constants.%MulWith.impl_witness.fda, element1 [concrete = constants.%C.as.MulWith.impl.Op]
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
// CHECK:STDOUT:   %impl.elem0: %.79d = impl_witness_access constants.%MulAssignWith.impl_witness.233, element0 [concrete = constants.%C.as.MulAssignWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %.loc36, %impl.elem0
// CHECK:STDOUT:   %C.as.MulAssignWith.impl.Op.call: init %empty_tuple.type = call %bound_method(%.loc36, %b.ref)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestNamedConstraintOp(%a.param: %D, %b.param: %D) -> out %return.param: %D {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.ref: %D = name_ref a, %a
// CHECK:STDOUT:   %b.ref: %D = name_ref b, %b
// CHECK:STDOUT:   %impl.elem1: %.6eb = impl_witness_access constants.%MulWith.impl_witness.5d8, element1 [concrete = constants.%D.as.MulWith.impl.Op]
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
// CHECK:STDOUT:   %impl.elem0: %.bbcc = impl_witness_access constants.%MulAssignWith.impl_witness.b9c, element0 [concrete = constants.%D.as.MulAssignWith.impl.Op]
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
// CHECK:STDOUT:   %MulWith.type.loc65_12.2: type = facet_type <@MulWith, @MulWith(%T.as_type.loc63_34.1)> [symbolic = %MulWith.type.loc65_12.2 (constants.%MulWith.type.8d936c.2)]
// CHECK:STDOUT:   %require_complete.loc65: <witness> = require_complete_type %MulWith.type.loc65_12.2 [symbolic = %require_complete.loc65 (constants.%require_complete.73d)]
// CHECK:STDOUT:   %MulWith.assoc_type: type = assoc_entity_type @MulWith, @MulWith(%T.as_type.loc63_34.1) [symbolic = %MulWith.assoc_type (constants.%MulWith.assoc_type.646c21.2)]
// CHECK:STDOUT:   %assoc1: @TestGenericOp.%MulWith.assoc_type (%MulWith.assoc_type.646c21.2) = assoc_entity element1, imports.%Core.Op.9cc [symbolic = %assoc1 (constants.%assoc1.727cfc.2)]
// CHECK:STDOUT:   %MulWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc63_19.1, @MulWith, @MulWith(%T.as_type.loc63_34.1) [symbolic = %MulWith.lookup_impl_witness (constants.%MulWith.lookup_impl_witness.ec6)]
// CHECK:STDOUT:   %MulWith.facet: @TestGenericOp.%MulWith.type.loc65_12.2 (%MulWith.type.8d936c.2) = facet_value %T.as_type.loc63_34.1, (%MulWith.lookup_impl_witness) [symbolic = %MulWith.facet (constants.%MulWith.facet.f36)]
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type: type = fn_type @MulWith.WithSelf.Op, @MulWith.WithSelf(%T.as_type.loc63_34.1, %MulWith.facet) [symbolic = %MulWith.WithSelf.Op.type (constants.%MulWith.WithSelf.Op.type.62b)]
// CHECK:STDOUT:   %.loc65_12.2: type = fn_type_with_self_type %MulWith.WithSelf.Op.type, %MulWith.facet [symbolic = %.loc65_12.2 (constants.%.232)]
// CHECK:STDOUT:   %impl.elem1.loc65_12.2: @TestGenericOp.%.loc65_12.2 (%.232) = impl_witness_access %MulWith.lookup_impl_witness, element1 [symbolic = %impl.elem1.loc65_12.2 (constants.%impl.elem1.880)]
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2: <specific function> = specific_impl_function %impl.elem1.loc65_12.2, @MulWith.WithSelf.Op(%T.as_type.loc63_34.1, %MulWith.facet) [symbolic = %specific_impl_fn.loc65_12.2 (constants.%specific_impl_fn.493)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%a.param: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.8db), %b.param: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.8db)) -> out %return.param: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.8db) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %a.ref: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.8db) = name_ref a, %a
// CHECK:STDOUT:     %b.ref: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.8db) = name_ref b, %b
// CHECK:STDOUT:     %MulWith.type.loc65_12.1: type = facet_type <@MulWith, @MulWith(constants.%T.as_type.8db)> [symbolic = %MulWith.type.loc65_12.2 (constants.%MulWith.type.8d936c.2)]
// CHECK:STDOUT:     %.loc65_12.1: @TestGenericOp.%MulWith.assoc_type (%MulWith.assoc_type.646c21.2) = specific_constant imports.%Core.import_ref.c90, @MulWith.WithSelf(constants.%T.as_type.8db, constants.%Self.ca7) [symbolic = %assoc1 (constants.%assoc1.727cfc.2)]
// CHECK:STDOUT:     %Op.ref: @TestGenericOp.%MulWith.assoc_type (%MulWith.assoc_type.646c21.2) = name_ref Op, %.loc65_12.1 [symbolic = %assoc1 (constants.%assoc1.727cfc.2)]
// CHECK:STDOUT:     %impl.elem1.loc65_12.1: @TestGenericOp.%.loc65_12.2 (%.232) = impl_witness_access constants.%MulWith.lookup_impl_witness.ec6, element1 [symbolic = %impl.elem1.loc65_12.2 (constants.%impl.elem1.880)]
// CHECK:STDOUT:     %bound_method.loc65_12.1: <bound method> = bound_method %a.ref, %impl.elem1.loc65_12.1
// CHECK:STDOUT:     %specific_impl_fn.loc65_12.1: <specific function> = specific_impl_function %impl.elem1.loc65_12.1, @MulWith.WithSelf.Op(constants.%T.as_type.8db, constants.%MulWith.facet.f36) [symbolic = %specific_impl_fn.loc65_12.2 (constants.%specific_impl_fn.493)]
// CHECK:STDOUT:     %bound_method.loc65_12.2: <bound method> = bound_method %a.ref, %specific_impl_fn.loc65_12.1
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %MulWith.WithSelf.Op.call: init @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.8db) to %.loc63_46.1 = call %bound_method.loc65_12.2(%a.ref, %b.ref)
// CHECK:STDOUT:     return %MulWith.WithSelf.Op.call to %return.param
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestGenericAssign(%T.loc69_23.2: %MulAssign.type) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %MulAssignWith.type.loc71_6.2: type = facet_type <@MulAssignWith, @MulAssignWith(%T.as_type.loc69_45.1)> [symbolic = %MulAssignWith.type.loc71_6.2 (constants.%MulAssignWith.type.49360e.2)]
// CHECK:STDOUT:   %require_complete.loc71: <witness> = require_complete_type %MulAssignWith.type.loc71_6.2 [symbolic = %require_complete.loc71 (constants.%require_complete.bfd3f9.2)]
// CHECK:STDOUT:   %MulAssignWith.assoc_type: type = assoc_entity_type @MulAssignWith, @MulAssignWith(%T.as_type.loc69_45.1) [symbolic = %MulAssignWith.assoc_type (constants.%MulAssignWith.assoc_type.da1efb.2)]
// CHECK:STDOUT:   %assoc0: @TestGenericAssign.%MulAssignWith.assoc_type (%MulAssignWith.assoc_type.da1efb.2) = assoc_entity element0, imports.%Core.Op.d7d [symbolic = %assoc0 (constants.%assoc0.1e3dff.2)]
// CHECK:STDOUT:   %MulAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc69_23.1, @MulAssignWith, @MulAssignWith(%T.as_type.loc69_45.1) [symbolic = %MulAssignWith.lookup_impl_witness (constants.%MulAssignWith.lookup_impl_witness)]
// CHECK:STDOUT:   %MulAssignWith.facet: @TestGenericAssign.%MulAssignWith.type.loc71_6.2 (%MulAssignWith.type.49360e.2) = facet_value %T.as_type.loc69_45.1, (%MulAssignWith.lookup_impl_witness) [symbolic = %MulAssignWith.facet (constants.%MulAssignWith.facet.bf0)]
// CHECK:STDOUT:   %MulAssignWith.WithSelf.Op.type: type = fn_type @MulAssignWith.WithSelf.Op, @MulAssignWith.WithSelf(%T.as_type.loc69_45.1, %MulAssignWith.facet) [symbolic = %MulAssignWith.WithSelf.Op.type (constants.%MulAssignWith.WithSelf.Op.type.31a)]
// CHECK:STDOUT:   %.loc71_6.2: type = fn_type_with_self_type %MulAssignWith.WithSelf.Op.type, %MulAssignWith.facet [symbolic = %.loc71_6.2 (constants.%.94d)]
// CHECK:STDOUT:   %impl.elem0.loc71_6.2: @TestGenericAssign.%.loc71_6.2 (%.94d) = impl_witness_access %MulAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc71_6.2 (constants.%impl.elem0.d82)]
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2: <specific function> = specific_impl_function %impl.elem0.loc71_6.2, @MulAssignWith.WithSelf.Op(%T.as_type.loc69_45.1, %MulAssignWith.facet) [symbolic = %specific_impl_fn.loc71_6.2 (constants.%specific_impl_fn.131)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%a.param: @TestGenericAssign.%ptr.loc69_45.1 (%ptr.6e1), %b.param: @TestGenericAssign.%T.as_type.loc69_45.1 (%T.as_type.07d)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %a.ref: @TestGenericAssign.%ptr.loc69_45.1 (%ptr.6e1) = name_ref a, %a
// CHECK:STDOUT:     %.loc71_3: ref @TestGenericAssign.%T.as_type.loc69_45.1 (%T.as_type.07d) = deref %a.ref
// CHECK:STDOUT:     %b.ref: @TestGenericAssign.%T.as_type.loc69_45.1 (%T.as_type.07d) = name_ref b, %b
// CHECK:STDOUT:     %MulAssignWith.type.loc71_6.1: type = facet_type <@MulAssignWith, @MulAssignWith(constants.%T.as_type.07d)> [symbolic = %MulAssignWith.type.loc71_6.2 (constants.%MulAssignWith.type.49360e.2)]
// CHECK:STDOUT:     %.loc71_6.1: @TestGenericAssign.%MulAssignWith.assoc_type (%MulAssignWith.assoc_type.da1efb.2) = specific_constant imports.%Core.import_ref.b0a, @MulAssignWith.WithSelf(constants.%T.as_type.07d, constants.%Self.ac1) [symbolic = %assoc0 (constants.%assoc0.1e3dff.2)]
// CHECK:STDOUT:     %Op.ref: @TestGenericAssign.%MulAssignWith.assoc_type (%MulAssignWith.assoc_type.da1efb.2) = name_ref Op, %.loc71_6.1 [symbolic = %assoc0 (constants.%assoc0.1e3dff.2)]
// CHECK:STDOUT:     %impl.elem0.loc71_6.1: @TestGenericAssign.%.loc71_6.2 (%.94d) = impl_witness_access constants.%MulAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc71_6.2 (constants.%impl.elem0.d82)]
// CHECK:STDOUT:     %bound_method.loc71_6.1: <bound method> = bound_method %.loc71_3, %impl.elem0.loc71_6.1
// CHECK:STDOUT:     %specific_impl_fn.loc71_6.1: <specific function> = specific_impl_function %impl.elem0.loc71_6.1, @MulAssignWith.WithSelf.Op(constants.%T.as_type.07d, constants.%MulAssignWith.facet.bf0) [symbolic = %specific_impl_fn.loc71_6.2 (constants.%specific_impl_fn.131)]
// CHECK:STDOUT:     %bound_method.loc71_6.2: <bound method> = bound_method %.loc71_3, %specific_impl_fn.loc71_6.1
// CHECK:STDOUT:     %MulAssignWith.WithSelf.Op.call: init %empty_tuple.type = call %bound_method.loc71_6.2(%.loc71_3, %b.ref)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%T.eb6) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.74b
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%T.eb6
// CHECK:STDOUT:   %T.as_type.loc63_34.1 => constants.%T.as_type.8db
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.bb5
// CHECK:STDOUT:   %a.param_patt.loc63_32.2 => constants.%a.param_patt.1f6
// CHECK:STDOUT:   %a.patt.loc63_32.2 => constants.%a.patt.bbf
// CHECK:STDOUT:   %b.param_patt.loc63_38.2 => constants.%b.param_patt.343
// CHECK:STDOUT:   %b.patt.loc63_38.2 => constants.%b.patt.8b9
// CHECK:STDOUT:   %.loc63_46.2 => constants.%.48d
// CHECK:STDOUT:   %return.param_patt.loc63_46.2 => constants.%return.param_patt.24c
// CHECK:STDOUT:   %return.patt.loc63_43.2 => constants.%return.patt.b5b
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%T.36c) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.e28
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%T.36c
// CHECK:STDOUT:   %T.as_type.loc69_45.1 => constants.%T.as_type.07d
// CHECK:STDOUT:   %ptr.loc69_45.1 => constants.%ptr.6e1
// CHECK:STDOUT:   %pattern_type.loc69_42 => constants.%pattern_type.2fd
// CHECK:STDOUT:   %a.param_patt.loc69_42.2 => constants.%a.param_patt.80e
// CHECK:STDOUT:   %a.patt.loc69_42.2 => constants.%a.patt.eba8
// CHECK:STDOUT:   %pattern_type.loc69_49 => constants.%pattern_type.349
// CHECK:STDOUT:   %b.param_patt.loc69_49.2 => constants.%b.param_patt.136
// CHECK:STDOUT:   %b.patt.loc69_49.2 => constants.%b.patt.27e
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%Mul.facet.18c) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.74b
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%Mul.facet.18c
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
// CHECK:STDOUT:   %MulWith.type.loc65_12.2 => constants.%MulWith.type.1af
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.498
// CHECK:STDOUT:   %MulWith.assoc_type => constants.%MulWith.assoc_type.813
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.b11
// CHECK:STDOUT:   %MulWith.lookup_impl_witness => constants.%MulWith.impl_witness.fda
// CHECK:STDOUT:   %MulWith.facet => constants.%MulWith.facet.472
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type => constants.%MulWith.WithSelf.Op.type.061
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.3ee
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%C.as.MulWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%C.as.MulWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%MulAssign.facet.262) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.e28
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%MulAssign.facet.262
// CHECK:STDOUT:   %T.as_type.loc69_45.1 => constants.%C
// CHECK:STDOUT:   %ptr.loc69_45.1 => constants.%ptr.00e
// CHECK:STDOUT:   %pattern_type.loc69_42 => constants.%pattern_type.842
// CHECK:STDOUT:   %a.param_patt.loc69_42.2 => constants.%a.param_patt.4fa
// CHECK:STDOUT:   %a.patt.loc69_42.2 => constants.%a.patt.eba3
// CHECK:STDOUT:   %pattern_type.loc69_49 => constants.%pattern_type.4a7
// CHECK:STDOUT:   %b.param_patt.loc69_49.2 => constants.%b.param_patt.45f
// CHECK:STDOUT:   %b.patt.loc69_49.2 => constants.%b.patt.562
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc69_42 => constants.%complete_type.a56
// CHECK:STDOUT:   %require_complete.loc69_49 => constants.%complete_type.357
// CHECK:STDOUT:   %MulAssignWith.type.loc71_6.2 => constants.%MulAssignWith.type.bdf
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.512
// CHECK:STDOUT:   %MulAssignWith.assoc_type => constants.%MulAssignWith.assoc_type.06c
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.7ff
// CHECK:STDOUT:   %MulAssignWith.lookup_impl_witness => constants.%MulAssignWith.impl_witness.233
// CHECK:STDOUT:   %MulAssignWith.facet => constants.%MulAssignWith.facet.09b
// CHECK:STDOUT:   %MulAssignWith.WithSelf.Op.type => constants.%MulAssignWith.WithSelf.Op.type.4d5
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.79d
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%C.as.MulAssignWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%C.as.MulAssignWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%Mul.facet.d1d) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.74b
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%Mul.facet.d1d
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
// CHECK:STDOUT:   %MulWith.type.loc65_12.2 => constants.%MulWith.type.59e
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.c7a
// CHECK:STDOUT:   %MulWith.assoc_type => constants.%MulWith.assoc_type.1e9
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.846
// CHECK:STDOUT:   %MulWith.lookup_impl_witness => constants.%MulWith.impl_witness.5d8
// CHECK:STDOUT:   %MulWith.facet => constants.%MulWith.facet.be3
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type => constants.%MulWith.WithSelf.Op.type.771
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.6eb
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%D.as.MulWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%D.as.MulWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%MulAssign.facet.fd5) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.e28
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%MulAssign.facet.fd5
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
// CHECK:STDOUT:   %MulAssignWith.type.loc71_6.2 => constants.%MulAssignWith.type.e97
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.bc3
// CHECK:STDOUT:   %MulAssignWith.assoc_type => constants.%MulAssignWith.assoc_type.26b
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.477
// CHECK:STDOUT:   %MulAssignWith.lookup_impl_witness => constants.%MulAssignWith.impl_witness.b9c
// CHECK:STDOUT:   %MulAssignWith.facet => constants.%MulAssignWith.facet.58a
// CHECK:STDOUT:   %MulAssignWith.WithSelf.Op.type => constants.%MulAssignWith.WithSelf.Op.type.c4a
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.bbcc
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%D.as.MulAssignWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%D.as.MulAssignWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%Mul.facet.10c) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.74b
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%Mul.facet.10c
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
// CHECK:STDOUT:   %MulWith.type.loc65_12.2 => constants.%MulWith.type.eac
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.00c
// CHECK:STDOUT:   %MulWith.assoc_type => constants.%MulWith.assoc_type.dd0
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.a50
// CHECK:STDOUT:   %MulWith.lookup_impl_witness => constants.%MulWith.impl_witness.9e3
// CHECK:STDOUT:   %MulWith.facet => constants.%MulWith.facet.16d
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type => constants.%MulWith.WithSelf.Op.type.426
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.07d
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%Int.as.MulWith.impl.Op.7c7
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%Int.as.MulWith.impl.Op.specific_fn.ebc
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%MulAssign.facet.0f6) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.e28
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%MulAssign.facet.0f6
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
// CHECK:STDOUT:   %MulAssignWith.type.loc71_6.2 => constants.%MulAssignWith.type.857
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.273
// CHECK:STDOUT:   %MulAssignWith.assoc_type => constants.%MulAssignWith.assoc_type.fc8
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.48c
// CHECK:STDOUT:   %MulAssignWith.lookup_impl_witness => constants.%MulAssignWith.impl_witness.81b
// CHECK:STDOUT:   %MulAssignWith.facet => constants.%MulAssignWith.facet.f72
// CHECK:STDOUT:   %MulAssignWith.WithSelf.Op.type => constants.%MulAssignWith.WithSelf.Op.type.dd5
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.ecd
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%Int.as.MulAssignWith.impl.Op.e1faf4.2
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%Int.as.MulAssignWith.impl.Op.specific_fn.8afef6.1
// CHECK:STDOUT: }
// CHECK:STDOUT:
