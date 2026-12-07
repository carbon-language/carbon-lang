// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/full.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/operators/overloaded/div.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/operators/overloaded/div.carbon

// This file was generated from binary_op.carbon.tmpl. Run make_tests.sh to regenerate.

package User;

class C {};

impl C as Core.DivWith(C) where .Result = C {
  fn Op(unused self: C, unused other: C) -> C {
    return {};
  }
}
impl C as Core.DivAssignWith(C) {
  fn Op(unused ref self: C, unused other: C) {}
}

fn TestOp(a: C, b: C) -> C {
  //@dump-sem-ir-begin
  return a / b;
  //@dump-sem-ir-end
}

fn TestAssign(a: C*, b: C) {
  //@dump-sem-ir-begin
  *a /= b;
  //@dump-sem-ir-end
}

class D {};

impl D as Core.Div {
  fn Op(unused self: D, unused other: D) -> D {
    return {};
  }
}
impl D as Core.DivAssign {
  fn Op(unused ref self: D, unused other: D) {}
}

fn TestNamedConstraintOp(a: D, b: D) -> D {
  //@dump-sem-ir-begin
  return a / b;
  //@dump-sem-ir-end
}

fn TestNamedConstraintAssign(a: D*, b: D) {
  //@dump-sem-ir-begin
  *a /= b;
  //@dump-sem-ir-end
}

fn TestGenericOp[T: Core.Div](a: T, b: T) -> T {
  //@dump-sem-ir-begin
  return a / b;
  //@dump-sem-ir-end
}

fn TestGenericAssign[T: Core.DivAssign](a: T*, b: T) {
  //@dump-sem-ir-begin
  *a /= b;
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

// CHECK:STDOUT: --- div.carbon = $div
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %C: type = class_type @C [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %complete_type.357: <witness> = complete_type_witness %empty_struct_type [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %Other: type = symbolic_binding Other, 0 [symbolic]
// CHECK:STDOUT:   %DivWith.type.8bd: type = facet_type <@DivWith, @DivWith(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.322: %DivWith.type.8bd = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %DivWith.assoc_type.e7d: type = assoc_entity_type @DivWith, @DivWith(%Other) [symbolic]
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type.981: type = fn_type @DivWith.WithSelf.Op, @DivWith.WithSelf(%Other, %Self.322) [symbolic]
// CHECK:STDOUT:   %DivWith.WithSelf.Op.63e: %DivWith.WithSelf.Op.type.981 = struct_value () [symbolic]
// CHECK:STDOUT:   %DivWith.type.24f: type = facet_type <@DivWith, @DivWith(%C)> [concrete]
// CHECK:STDOUT:   %DivWith.assoc_type.64f: type = assoc_entity_type @DivWith, @DivWith(%C) [concrete]
// CHECK:STDOUT:   %assoc1.e83: %DivWith.assoc_type.64f = assoc_entity element1, imports.%Core.import_ref.1e3 [concrete]
// CHECK:STDOUT:   %DivWith.impl_witness.260: <witness> = impl_witness @C.as.DivWith.impl.%DivWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %pattern_type.4a7: type = pattern_type %C [concrete]
// CHECK:STDOUT:   %.79c: Core.Form = init_form %C [concrete]
// CHECK:STDOUT:   %return.param_patt.415: %pattern_type.4a7 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.340: %pattern_type.4a7 = return_slot_pattern %return.param_patt.415, %C [concrete]
// CHECK:STDOUT:   %C.as.DivWith.impl.Op.type: type = fn_type @C.as.DivWith.impl.Op [concrete]
// CHECK:STDOUT:   %C.as.DivWith.impl.Op: %C.as.DivWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %DivWith.facet.8fa: %DivWith.type.24f = facet_value %C, (%DivWith.impl_witness.260) [concrete]
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type.763: type = fn_type @DivWith.WithSelf.Op, @DivWith.WithSelf(%C, %DivWith.facet.8fa) [concrete]
// CHECK:STDOUT:   %DivAssignWith.type.42d: type = facet_type <@DivAssignWith, @DivAssignWith(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.205: %DivAssignWith.type.42d = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %DivAssignWith.assoc_type.4e8a: type = assoc_entity_type @DivAssignWith, @DivAssignWith(%Other) [symbolic]
// CHECK:STDOUT:   %DivAssignWith.WithSelf.Op.type.607: type = fn_type @DivAssignWith.WithSelf.Op, @DivAssignWith.WithSelf(%Other, %Self.205) [symbolic]
// CHECK:STDOUT:   %DivAssignWith.WithSelf.Op.a86: %DivAssignWith.WithSelf.Op.type.607 = struct_value () [symbolic]
// CHECK:STDOUT:   %DivAssignWith.type.823: type = facet_type <@DivAssignWith, @DivAssignWith(%C)> [concrete]
// CHECK:STDOUT:   %DivAssignWith.impl_witness.3c9: <witness> = impl_witness @C.as.DivAssignWith.impl.%DivAssignWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %DivAssignWith.assoc_type.3a7: type = assoc_entity_type @DivAssignWith, @DivAssignWith(%C) [concrete]
// CHECK:STDOUT:   %assoc0.a9c: %DivAssignWith.assoc_type.3a7 = assoc_entity element0, imports.%Core.import_ref.26b [concrete]
// CHECK:STDOUT:   %C.as.DivAssignWith.impl.Op.type: type = fn_type @C.as.DivAssignWith.impl.Op [concrete]
// CHECK:STDOUT:   %C.as.DivAssignWith.impl.Op: %C.as.DivAssignWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %DivAssignWith.facet.e56: %DivAssignWith.type.823 = facet_value %C, (%DivAssignWith.impl_witness.3c9) [concrete]
// CHECK:STDOUT:   %DivAssignWith.WithSelf.Op.type.ff9: type = fn_type @DivAssignWith.WithSelf.Op, @DivAssignWith.WithSelf(%C, %DivAssignWith.facet.e56) [concrete]
// CHECK:STDOUT:   %a.param_patt.2a5: %pattern_type.4a7 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.a30: %pattern_type.4a7 = wrapper_binding_pattern a, %a.param_patt.2a5 [concrete]
// CHECK:STDOUT:   %b.param_patt.45f: %pattern_type.4a7 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.562: %pattern_type.4a7 = wrapper_binding_pattern b, %b.param_patt.45f [concrete]
// CHECK:STDOUT:   %assoc1.dda: %DivWith.assoc_type.e7d = assoc_entity element1, imports.%Core.import_ref.0bd [symbolic]
// CHECK:STDOUT:   %.fc0: type = fn_type_with_self_type %DivWith.WithSelf.Op.type.763, %DivWith.facet.8fa [concrete]
// CHECK:STDOUT:   %ptr.00e: type = ptr_type %C [concrete]
// CHECK:STDOUT:   %pattern_type.842: type = pattern_type %ptr.00e [concrete]
// CHECK:STDOUT:   %a.param_patt.4fa: %pattern_type.842 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.eba: %pattern_type.842 = wrapper_binding_pattern a, %a.param_patt.4fa [concrete]
// CHECK:STDOUT:   %assoc0.bd0: %DivAssignWith.assoc_type.4e8a = assoc_entity element0, imports.%Core.import_ref.49f [symbolic]
// CHECK:STDOUT:   %.8ad: type = fn_type_with_self_type %DivAssignWith.WithSelf.Op.type.ff9, %DivAssignWith.facet.e56 [concrete]
// CHECK:STDOUT:   %D: type = class_type @D [concrete]
// CHECK:STDOUT:   %Div.type: type = facet_type <@Div> [concrete]
// CHECK:STDOUT:   %DivWith.impl_witness.db9: <witness> = impl_witness @D.as.DivWith.impl.%DivWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %pattern_type.331: type = pattern_type %D [concrete]
// CHECK:STDOUT:   %.84d: Core.Form = init_form %D [concrete]
// CHECK:STDOUT:   %return.param_patt.835: %pattern_type.331 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.5ef: %pattern_type.331 = return_slot_pattern %return.param_patt.835, %D [concrete]
// CHECK:STDOUT:   %D.as.DivWith.impl.Op.type: type = fn_type @D.as.DivWith.impl.Op [concrete]
// CHECK:STDOUT:   %D.as.DivWith.impl.Op: %D.as.DivWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %DivWith.type.1d0: type = facet_type <@DivWith, @DivWith(%D)> [concrete]
// CHECK:STDOUT:   %DivWith.facet.98c: %DivWith.type.1d0 = facet_value %D, (%DivWith.impl_witness.db9) [concrete]
// CHECK:STDOUT:   %DivWith.assoc_type.3ec: type = assoc_entity_type @DivWith, @DivWith(%D) [concrete]
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type.d6c: type = fn_type @DivWith.WithSelf.Op, @DivWith.WithSelf(%D, %DivWith.facet.98c) [concrete]
// CHECK:STDOUT:   %assoc1.cf7: %DivWith.assoc_type.3ec = assoc_entity element1, imports.%Core.import_ref.1e3 [concrete]
// CHECK:STDOUT:   %DivAssign.type: type = facet_type <@DivAssign> [concrete]
// CHECK:STDOUT:   %DivAssignWith.impl_witness.702: <witness> = impl_witness @D.as.DivAssignWith.impl.%DivAssignWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %D.as.DivAssignWith.impl.Op.type: type = fn_type @D.as.DivAssignWith.impl.Op [concrete]
// CHECK:STDOUT:   %D.as.DivAssignWith.impl.Op: %D.as.DivAssignWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %DivAssignWith.type.b08: type = facet_type <@DivAssignWith, @DivAssignWith(%D)> [concrete]
// CHECK:STDOUT:   %DivAssignWith.facet.5ef: %DivAssignWith.type.b08 = facet_value %D, (%DivAssignWith.impl_witness.702) [concrete]
// CHECK:STDOUT:   %DivAssignWith.WithSelf.Op.type.e18: type = fn_type @DivAssignWith.WithSelf.Op, @DivAssignWith.WithSelf(%D, %DivAssignWith.facet.5ef) [concrete]
// CHECK:STDOUT:   %DivAssignWith.assoc_type.4e8b: type = assoc_entity_type @DivAssignWith, @DivAssignWith(%D) [concrete]
// CHECK:STDOUT:   %assoc0.f87: %DivAssignWith.assoc_type.4e8b = assoc_entity element0, imports.%Core.import_ref.26b [concrete]
// CHECK:STDOUT:   %a.param_patt.d0e: %pattern_type.331 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.ec5: %pattern_type.331 = wrapper_binding_pattern a, %a.param_patt.d0e [concrete]
// CHECK:STDOUT:   %b.param_patt.110: %pattern_type.331 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.14c: %pattern_type.331 = wrapper_binding_pattern b, %b.param_patt.110 [concrete]
// CHECK:STDOUT:   %.7b8e: type = fn_type_with_self_type %DivWith.WithSelf.Op.type.d6c, %DivWith.facet.98c [concrete]
// CHECK:STDOUT:   %ptr.4a5: type = ptr_type %D [concrete]
// CHECK:STDOUT:   %pattern_type.ceb: type = pattern_type %ptr.4a5 [concrete]
// CHECK:STDOUT:   %a.param_patt.609: %pattern_type.ceb = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.fac: %pattern_type.ceb = wrapper_binding_pattern a, %a.param_patt.609 [concrete]
// CHECK:STDOUT:   %.24c: type = fn_type_with_self_type %DivAssignWith.WithSelf.Op.type.e18, %DivAssignWith.facet.5ef [concrete]
// CHECK:STDOUT:   %pattern_type.082: type = pattern_type %Div.type [concrete]
// CHECK:STDOUT:   %T.patt.f82: %pattern_type.082 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.d01: %Div.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.38d: type = facet_access_type %T.d01 [symbolic]
// CHECK:STDOUT:   %pattern_type.853: type = pattern_type %T.as_type.38d [symbolic]
// CHECK:STDOUT:   %a.param_patt.04d: %pattern_type.853 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %a.patt.ec0: %pattern_type.853 = wrapper_binding_pattern a, %a.param_patt.04d [symbolic]
// CHECK:STDOUT:   %b.param_patt.6cc: %pattern_type.853 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %b.patt.451: %pattern_type.853 = wrapper_binding_pattern b, %b.param_patt.6cc [symbolic]
// CHECK:STDOUT:   %.d0d: Core.Form = init_form %T.as_type.38d [symbolic]
// CHECK:STDOUT:   %return.param_patt.fbc: %pattern_type.853 = out_param_pattern [symbolic]
// CHECK:STDOUT:   %return.patt.f50: %pattern_type.853 = return_slot_pattern %return.param_patt.fbc, %T.as_type.38d [symbolic]
// CHECK:STDOUT:   %DivWith.type.a6d1a6.2: type = facet_type <@DivWith, @DivWith(%T.as_type.38d)> [symbolic]
// CHECK:STDOUT:   %DivWith.assoc_type.2f635c.2: type = assoc_entity_type @DivWith, @DivWith(%T.as_type.38d) [symbolic]
// CHECK:STDOUT:   %assoc1.2b9361.2: %DivWith.assoc_type.2f635c.2 = assoc_entity element1, imports.%Core.import_ref.1e3 [symbolic]
// CHECK:STDOUT:   %require_complete.58f: <witness> = require_complete_type %DivWith.type.a6d1a6.2 [symbolic]
// CHECK:STDOUT:   %DivWith.lookup_impl_witness.c58689.2: <witness> = lookup_impl_witness %T.d01, @DivWith, @DivWith(%T.as_type.38d) [symbolic]
// CHECK:STDOUT:   %DivWith.facet.0ed: %DivWith.type.a6d1a6.2 = facet_value %T.as_type.38d, (%DivWith.lookup_impl_witness.c58689.2) [symbolic]
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type.b67: type = fn_type @DivWith.WithSelf.Op, @DivWith.WithSelf(%T.as_type.38d, %DivWith.facet.0ed) [symbolic]
// CHECK:STDOUT:   %.b17: type = fn_type_with_self_type %DivWith.WithSelf.Op.type.b67, %DivWith.facet.0ed [symbolic]
// CHECK:STDOUT:   %impl.elem1.52a: %.b17 = impl_witness_access %DivWith.lookup_impl_witness.c58689.2, element1 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.42b: <specific function> = specific_impl_function %impl.elem1.52a, @DivWith.WithSelf.Op(%T.as_type.38d, %DivWith.facet.0ed) [symbolic]
// CHECK:STDOUT:   %pattern_type.246: type = pattern_type %DivAssign.type [concrete]
// CHECK:STDOUT:   %T.patt.495: %pattern_type.246 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.c79: %DivAssign.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.635: type = facet_access_type %T.c79 [symbolic]
// CHECK:STDOUT:   %ptr.1b9: type = ptr_type %T.as_type.635 [symbolic]
// CHECK:STDOUT:   %pattern_type.224: type = pattern_type %ptr.1b9 [symbolic]
// CHECK:STDOUT:   %a.param_patt.181: %pattern_type.224 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %a.patt.a4c: %pattern_type.224 = wrapper_binding_pattern a, %a.param_patt.181 [symbolic]
// CHECK:STDOUT:   %pattern_type.333: type = pattern_type %T.as_type.635 [symbolic]
// CHECK:STDOUT:   %b.param_patt.030: %pattern_type.333 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %b.patt.0a4: %pattern_type.333 = wrapper_binding_pattern b, %b.param_patt.030 [symbolic]
// CHECK:STDOUT:   %DivAssignWith.type.695000.2: type = facet_type <@DivAssignWith, @DivAssignWith(%T.as_type.635)> [symbolic]
// CHECK:STDOUT:   %DivAssignWith.assoc_type.2526fb.2: type = assoc_entity_type @DivAssignWith, @DivAssignWith(%T.as_type.635) [symbolic]
// CHECK:STDOUT:   %assoc0.777eb3.2: %DivAssignWith.assoc_type.2526fb.2 = assoc_entity element0, imports.%Core.import_ref.26b [symbolic]
// CHECK:STDOUT:   %require_complete.c9dbcb.2: <witness> = require_complete_type %DivAssignWith.type.695000.2 [symbolic]
// CHECK:STDOUT:   %DivAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.c79, @DivAssignWith, @DivAssignWith(%T.as_type.635) [symbolic]
// CHECK:STDOUT:   %DivAssignWith.facet.430: %DivAssignWith.type.695000.2 = facet_value %T.as_type.635, (%DivAssignWith.lookup_impl_witness) [symbolic]
// CHECK:STDOUT:   %DivAssignWith.WithSelf.Op.type.fb4: type = fn_type @DivAssignWith.WithSelf.Op, @DivAssignWith.WithSelf(%T.as_type.635, %DivAssignWith.facet.430) [symbolic]
// CHECK:STDOUT:   %.5fc: type = fn_type_with_self_type %DivAssignWith.WithSelf.Op.type.fb4, %DivAssignWith.facet.430 [symbolic]
// CHECK:STDOUT:   %impl.elem0.878: %.5fc = impl_witness_access %DivAssignWith.lookup_impl_witness, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.0da: <specific function> = specific_impl_function %impl.elem0.878, @DivAssignWith.WithSelf.Op(%T.as_type.635, %DivAssignWith.facet.430) [symbolic]
// CHECK:STDOUT:   %int_32: Core.IntLiteral = int_value 32 [concrete]
// CHECK:STDOUT:   %N: Core.IntLiteral = symbolic_binding N, 0 [symbolic]
// CHECK:STDOUT:   %Int.d4bbe0.1: type = class_type @Int, @Int(%N) [symbolic]
// CHECK:STDOUT:   %i32: type = class_type @Int, @Int(%int_32) [concrete]
// CHECK:STDOUT:   %pattern_type.d94: type = pattern_type %i32 [concrete]
// CHECK:STDOUT:   %ptr.a17: type = ptr_type %i32 [concrete]
// CHECK:STDOUT:   %pattern_type.7dc: type = pattern_type %ptr.a17 [concrete]
// CHECK:STDOUT:   %i32.builtin: type = int_type signed, %int_32 [concrete]
// CHECK:STDOUT:   %complete_type.f8a: <witness> = complete_type_witness %i32.builtin [concrete]
// CHECK:STDOUT:   %Div.facet.f25: %Div.type = facet_value %C, (%DivWith.impl_witness.260) [concrete]
// CHECK:STDOUT:   %DivAssign.facet.8db: %DivAssign.type = facet_value %C, (%DivAssignWith.impl_witness.3c9) [concrete]
// CHECK:STDOUT:   %Div.facet.5b4: %Div.type = facet_value %D, (%DivWith.impl_witness.db9) [concrete]
// CHECK:STDOUT:   %DivAssign.facet.de4: %DivAssign.type = facet_value %D, (%DivAssignWith.impl_witness.702) [concrete]
// CHECK:STDOUT:   %Int.as.DivWith.impl.Op.type.754: type = fn_type @Int.as.DivWith.impl.Op.1, @Int.as.DivWith.impl.667(%N) [symbolic]
// CHECK:STDOUT:   %Int.as.DivWith.impl.Op.e83: %Int.as.DivWith.impl.Op.type.754 = struct_value () [symbolic]
// CHECK:STDOUT:   %ImplicitAs.type.2af437.1: type = facet_type <@ImplicitAs, @ImplicitAs(%Int.d4bbe0.1)> [symbolic]
// CHECK:STDOUT:   %U.4e4: %ImplicitAs.type.2af437.1 = symbolic_binding U, 1 [symbolic]
// CHECK:STDOUT:   %DivWith.type.6ce: type = facet_type <@DivWith, @DivWith(%i32)> [concrete]
// CHECK:STDOUT:   %DivWith.impl_witness.b68: <witness> = impl_witness imports.%DivWith.impl_witness_table.05f, @Int.as.DivWith.impl.667(%int_32) [concrete]
// CHECK:STDOUT:   %DivWith.assoc_type.75d: type = assoc_entity_type @DivWith, @DivWith(%i32) [concrete]
// CHECK:STDOUT:   %assoc1.dac: %DivWith.assoc_type.75d = assoc_entity element1, imports.%Core.import_ref.1e3 [concrete]
// CHECK:STDOUT:   %complete_type.478: <witness> = complete_type_witness %DivWith.type.6ce [concrete]
// CHECK:STDOUT:   %Int.as.DivWith.impl.Op.type.5ca: type = fn_type @Int.as.DivWith.impl.Op.1, @Int.as.DivWith.impl.667(%int_32) [concrete]
// CHECK:STDOUT:   %Int.as.DivWith.impl.Op.676: %Int.as.DivWith.impl.Op.type.5ca = struct_value () [concrete]
// CHECK:STDOUT:   %Div.facet.f26: %Div.type = facet_value %i32, (%DivWith.impl_witness.b68) [concrete]
// CHECK:STDOUT:   %a.param_patt.076: %pattern_type.d94 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.96f: %pattern_type.d94 = wrapper_binding_pattern a, %a.param_patt.076 [concrete]
// CHECK:STDOUT:   %b.param_patt.1a2: %pattern_type.d94 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.3ca: %pattern_type.d94 = wrapper_binding_pattern b, %b.param_patt.1a2 [concrete]
// CHECK:STDOUT:   %.0b3: Core.Form = init_form %i32 [concrete]
// CHECK:STDOUT:   %return.param_patt.299: %pattern_type.d94 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.6fa: %pattern_type.d94 = return_slot_pattern %return.param_patt.299, %i32 [concrete]
// CHECK:STDOUT:   %Int.as.DivAssignWith.impl.Op.type.a1ff5c.1: type = fn_type @Int.as.DivAssignWith.impl.Op.1, @Int.as.DivAssignWith.impl(%N, %U.4e4) [symbolic]
// CHECK:STDOUT:   %Int.as.DivAssignWith.impl.Op.88838e.1: %Int.as.DivAssignWith.impl.Op.type.a1ff5c.1 = struct_value () [symbolic]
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
// CHECK:STDOUT:   %DivAssignWith.type.d5c: type = facet_type <@DivAssignWith, @DivAssignWith(%i32)> [concrete]
// CHECK:STDOUT:   %DivAssignWith.impl_witness.2b0: <witness> = impl_witness imports.%DivAssignWith.impl_witness_table, @Int.as.DivAssignWith.impl(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %DivAssign.facet.040: %DivAssign.type = facet_value %i32, (%DivAssignWith.impl_witness.2b0) [concrete]
// CHECK:STDOUT:   %a.param_patt.977: %pattern_type.7dc = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.b70: %pattern_type.7dc = wrapper_binding_pattern a, %a.param_patt.977 [concrete]
// CHECK:STDOUT:   %complete_type.33d: <witness> = complete_type_witness %DivWith.type.24f [concrete]
// CHECK:STDOUT:   %complete_type.a56: <witness> = complete_type_witness %ptr.00e [concrete]
// CHECK:STDOUT:   %complete_type.a99: <witness> = complete_type_witness %DivAssignWith.type.823 [concrete]
// CHECK:STDOUT:   %complete_type.375: <witness> = complete_type_witness %DivWith.type.1d0 [concrete]
// CHECK:STDOUT:   %complete_type.320: <witness> = complete_type_witness %ptr.4a5 [concrete]
// CHECK:STDOUT:   %complete_type.477: <witness> = complete_type_witness %DivAssignWith.type.b08 [concrete]
// CHECK:STDOUT:   %DivWith.facet.77b: %DivWith.type.6ce = facet_value %i32, (%DivWith.impl_witness.b68) [concrete]
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type.011: type = fn_type @DivWith.WithSelf.Op, @DivWith.WithSelf(%i32, %DivWith.facet.77b) [concrete]
// CHECK:STDOUT:   %.4ff: type = fn_type_with_self_type %DivWith.WithSelf.Op.type.011, %DivWith.facet.77b [concrete]
// CHECK:STDOUT:   %Int.as.DivWith.impl.Op.specific_fn.11d: <specific function> = specific_function %Int.as.DivWith.impl.Op.676, @Int.as.DivWith.impl.Op.1(%int_32) [concrete]
// CHECK:STDOUT:   %complete_type.1b1: <witness> = complete_type_witness %ptr.a17 [concrete]
// CHECK:STDOUT:   %DivAssignWith.assoc_type.4b8: type = assoc_entity_type @DivAssignWith, @DivAssignWith(%i32) [concrete]
// CHECK:STDOUT:   %assoc0.aa3: %DivAssignWith.assoc_type.4b8 = assoc_entity element0, imports.%Core.import_ref.26b [concrete]
// CHECK:STDOUT:   %complete_type.892: <witness> = complete_type_witness %DivAssignWith.type.d5c [concrete]
// CHECK:STDOUT:   %DivAssignWith.facet.49f: %DivAssignWith.type.d5c = facet_value %i32, (%DivAssignWith.impl_witness.2b0) [concrete]
// CHECK:STDOUT:   %DivAssignWith.WithSelf.Op.type.c5b: type = fn_type @DivAssignWith.WithSelf.Op, @DivAssignWith.WithSelf(%i32, %DivAssignWith.facet.49f) [concrete]
// CHECK:STDOUT:   %.7cb: type = fn_type_with_self_type %DivAssignWith.WithSelf.Op.type.c5b, %DivAssignWith.facet.49f [concrete]
// CHECK:STDOUT:   %Int.as.DivAssignWith.impl.Op.type.611596.2: type = fn_type @Int.as.DivAssignWith.impl.Op.1, @Int.as.DivAssignWith.impl(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %Int.as.DivAssignWith.impl.Op.913dc2.2: %Int.as.DivAssignWith.impl.Op.type.611596.2 = struct_value () [concrete]
// CHECK:STDOUT:   %Int.as.DivAssignWith.impl.Op.specific_fn.96edb0.1: <specific function> = specific_function %Int.as.DivAssignWith.impl.Op.913dc2.2, @Int.as.DivAssignWith.impl.Op.1(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core.import_ref.482: @DivWith.WithSelf.%DivWith.assoc_type (%DivWith.assoc_type.e7d) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @DivWith.WithSelf.%assoc1 (constants.%assoc1.dda)]
// CHECK:STDOUT:   %Core.import_ref.1e3: @DivWith.WithSelf.%DivWith.WithSelf.Op.type (%DivWith.WithSelf.Op.type.981) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @DivWith.WithSelf.%DivWith.WithSelf.Op (constants.%DivWith.WithSelf.Op.63e)]
// CHECK:STDOUT:   %Core.import_ref.96e: @DivAssignWith.WithSelf.%DivAssignWith.assoc_type (%DivAssignWith.assoc_type.4e8a) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @DivAssignWith.WithSelf.%assoc0 (constants.%assoc0.bd0)]
// CHECK:STDOUT:   %Core.import_ref.26b: @DivAssignWith.WithSelf.%DivAssignWith.WithSelf.Op.type (%DivAssignWith.WithSelf.Op.type.607) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @DivAssignWith.WithSelf.%DivAssignWith.WithSelf.Op (constants.%DivAssignWith.WithSelf.Op.a86)]
// CHECK:STDOUT:   %Core.import_ref.0bd = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %Core.import_ref.49f = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %Core.import_ref.ebd: type = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.DivWith.impl.667.%Int (constants.%Int.d4bbe0.1)]
// CHECK:STDOUT:   %Core.import_ref.8cb: @Int.as.DivWith.impl.667.%Int.as.DivWith.impl.Op.type (%Int.as.DivWith.impl.Op.type.754) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.DivWith.impl.667.%Int.as.DivWith.impl.Op (constants.%Int.as.DivWith.impl.Op.e83)]
// CHECK:STDOUT:   %DivWith.impl_witness_table.05f = impl_witness_table (%Core.import_ref.ebd, %Core.import_ref.8cb), @Int.as.DivWith.impl.667 [concrete]
// CHECK:STDOUT:   %Core.import_ref.af9: @Int.as.DivAssignWith.impl.%Int.as.DivAssignWith.impl.Op.type.2 (%Int.as.DivAssignWith.impl.Op.type.a1ff5c.1) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.DivAssignWith.impl.%Int.as.DivAssignWith.impl.Op.2 (constants.%Int.as.DivAssignWith.impl.Op.88838e.1)]
// CHECK:STDOUT:   %DivAssignWith.impl_witness_table = impl_witness_table (%Core.import_ref.af9), @Int.as.DivAssignWith.impl [concrete]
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
// CHECK:STDOUT:   %impl.elem1: %.fc0 = impl_witness_access constants.%DivWith.impl_witness.260, element1 [concrete = constants.%C.as.DivWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %a.ref, %impl.elem1
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %C.as.DivWith.impl.Op.call: init %C to %.loc28_26.1 = call %bound_method(%a.ref, %b.ref)
// CHECK:STDOUT:   return %C.as.DivWith.impl.Op.call to %return.param
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestAssign(%a.param: %ptr.00e, %b.param: %C) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.ref: %ptr.00e = name_ref a, %a
// CHECK:STDOUT:   %.loc36: ref %C = deref %a.ref
// CHECK:STDOUT:   %b.ref: %C = name_ref b, %b
// CHECK:STDOUT:   %impl.elem0: %.8ad = impl_witness_access constants.%DivAssignWith.impl_witness.3c9, element0 [concrete = constants.%C.as.DivAssignWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %.loc36, %impl.elem0
// CHECK:STDOUT:   %C.as.DivAssignWith.impl.Op.call: init %empty_tuple.type = call %bound_method(%.loc36, %b.ref)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestNamedConstraintOp(%a.param: %D, %b.param: %D) -> out %return.param: %D {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.ref: %D = name_ref a, %a
// CHECK:STDOUT:   %b.ref: %D = name_ref b, %b
// CHECK:STDOUT:   %impl.elem1: %.7b8e = impl_witness_access constants.%DivWith.impl_witness.db9, element1 [concrete = constants.%D.as.DivWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %a.ref, %impl.elem1
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %D.as.DivWith.impl.Op.call: init %D to %.loc51_41.1 = call %bound_method(%a.ref, %b.ref)
// CHECK:STDOUT:   return %D.as.DivWith.impl.Op.call to %return.param
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestNamedConstraintAssign(%a.param: %ptr.4a5, %b.param: %D) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.ref: %ptr.4a5 = name_ref a, %a
// CHECK:STDOUT:   %.loc59: ref %D = deref %a.ref
// CHECK:STDOUT:   %b.ref: %D = name_ref b, %b
// CHECK:STDOUT:   %impl.elem0: %.24c = impl_witness_access constants.%DivAssignWith.impl_witness.702, element0 [concrete = constants.%D.as.DivAssignWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %.loc59, %impl.elem0
// CHECK:STDOUT:   %D.as.DivAssignWith.impl.Op.call: init %empty_tuple.type = call %bound_method(%.loc59, %b.ref)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestGenericOp(%T.loc63_19.2: %Div.type) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %DivWith.type.loc65_12.2: type = facet_type <@DivWith, @DivWith(%T.as_type.loc63_34.1)> [symbolic = %DivWith.type.loc65_12.2 (constants.%DivWith.type.a6d1a6.2)]
// CHECK:STDOUT:   %require_complete.loc65: <witness> = require_complete_type %DivWith.type.loc65_12.2 [symbolic = %require_complete.loc65 (constants.%require_complete.58f)]
// CHECK:STDOUT:   %DivWith.assoc_type: type = assoc_entity_type @DivWith, @DivWith(%T.as_type.loc63_34.1) [symbolic = %DivWith.assoc_type (constants.%DivWith.assoc_type.2f635c.2)]
// CHECK:STDOUT:   %assoc1: @TestGenericOp.%DivWith.assoc_type (%DivWith.assoc_type.2f635c.2) = assoc_entity element1, imports.%Core.import_ref.1e3 [symbolic = %assoc1 (constants.%assoc1.2b9361.2)]
// CHECK:STDOUT:   %DivWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc63_19.1, @DivWith, @DivWith(%T.as_type.loc63_34.1) [symbolic = %DivWith.lookup_impl_witness (constants.%DivWith.lookup_impl_witness.c58689.2)]
// CHECK:STDOUT:   %DivWith.facet: @TestGenericOp.%DivWith.type.loc65_12.2 (%DivWith.type.a6d1a6.2) = facet_value %T.as_type.loc63_34.1, (%DivWith.lookup_impl_witness) [symbolic = %DivWith.facet (constants.%DivWith.facet.0ed)]
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type: type = fn_type @DivWith.WithSelf.Op, @DivWith.WithSelf(%T.as_type.loc63_34.1, %DivWith.facet) [symbolic = %DivWith.WithSelf.Op.type (constants.%DivWith.WithSelf.Op.type.b67)]
// CHECK:STDOUT:   %.loc65_12.2: type = fn_type_with_self_type %DivWith.WithSelf.Op.type, %DivWith.facet [symbolic = %.loc65_12.2 (constants.%.b17)]
// CHECK:STDOUT:   %impl.elem1.loc65_12.2: @TestGenericOp.%.loc65_12.2 (%.b17) = impl_witness_access %DivWith.lookup_impl_witness, element1 [symbolic = %impl.elem1.loc65_12.2 (constants.%impl.elem1.52a)]
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2: <specific function> = specific_impl_function %impl.elem1.loc65_12.2, @DivWith.WithSelf.Op(%T.as_type.loc63_34.1, %DivWith.facet) [symbolic = %specific_impl_fn.loc65_12.2 (constants.%specific_impl_fn.42b)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%a.param: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.38d), %b.param: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.38d)) -> out %return.param: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.38d) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %a.ref: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.38d) = name_ref a, %a
// CHECK:STDOUT:     %b.ref: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.38d) = name_ref b, %b
// CHECK:STDOUT:     %DivWith.type.loc65_12.1: type = facet_type <@DivWith, @DivWith(constants.%T.as_type.38d)> [symbolic = %DivWith.type.loc65_12.2 (constants.%DivWith.type.a6d1a6.2)]
// CHECK:STDOUT:     %.loc65_12.1: @TestGenericOp.%DivWith.assoc_type (%DivWith.assoc_type.2f635c.2) = specific_constant imports.%Core.import_ref.482, @DivWith.WithSelf(constants.%T.as_type.38d, constants.%Self.322) [symbolic = %assoc1 (constants.%assoc1.2b9361.2)]
// CHECK:STDOUT:     %Op.ref: @TestGenericOp.%DivWith.assoc_type (%DivWith.assoc_type.2f635c.2) = name_ref Op, %.loc65_12.1 [symbolic = %assoc1 (constants.%assoc1.2b9361.2)]
// CHECK:STDOUT:     %impl.elem1.loc65_12.1: @TestGenericOp.%.loc65_12.2 (%.b17) = impl_witness_access constants.%DivWith.lookup_impl_witness.c58689.2, element1 [symbolic = %impl.elem1.loc65_12.2 (constants.%impl.elem1.52a)]
// CHECK:STDOUT:     %bound_method.loc65_12.1: <bound method> = bound_method %a.ref, %impl.elem1.loc65_12.1
// CHECK:STDOUT:     %specific_impl_fn.loc65_12.1: <specific function> = specific_impl_function %impl.elem1.loc65_12.1, @DivWith.WithSelf.Op(constants.%T.as_type.38d, constants.%DivWith.facet.0ed) [symbolic = %specific_impl_fn.loc65_12.2 (constants.%specific_impl_fn.42b)]
// CHECK:STDOUT:     %bound_method.loc65_12.2: <bound method> = bound_method %a.ref, %specific_impl_fn.loc65_12.1
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %DivWith.WithSelf.Op.call: init @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.38d) to %.loc63_46.1 = call %bound_method.loc65_12.2(%a.ref, %b.ref)
// CHECK:STDOUT:     return %DivWith.WithSelf.Op.call to %return.param
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestGenericAssign(%T.loc69_23.2: %DivAssign.type) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %DivAssignWith.type.loc71_6.2: type = facet_type <@DivAssignWith, @DivAssignWith(%T.as_type.loc69_45.1)> [symbolic = %DivAssignWith.type.loc71_6.2 (constants.%DivAssignWith.type.695000.2)]
// CHECK:STDOUT:   %require_complete.loc71: <witness> = require_complete_type %DivAssignWith.type.loc71_6.2 [symbolic = %require_complete.loc71 (constants.%require_complete.c9dbcb.2)]
// CHECK:STDOUT:   %DivAssignWith.assoc_type: type = assoc_entity_type @DivAssignWith, @DivAssignWith(%T.as_type.loc69_45.1) [symbolic = %DivAssignWith.assoc_type (constants.%DivAssignWith.assoc_type.2526fb.2)]
// CHECK:STDOUT:   %assoc0: @TestGenericAssign.%DivAssignWith.assoc_type (%DivAssignWith.assoc_type.2526fb.2) = assoc_entity element0, imports.%Core.import_ref.26b [symbolic = %assoc0 (constants.%assoc0.777eb3.2)]
// CHECK:STDOUT:   %DivAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc69_23.1, @DivAssignWith, @DivAssignWith(%T.as_type.loc69_45.1) [symbolic = %DivAssignWith.lookup_impl_witness (constants.%DivAssignWith.lookup_impl_witness)]
// CHECK:STDOUT:   %DivAssignWith.facet: @TestGenericAssign.%DivAssignWith.type.loc71_6.2 (%DivAssignWith.type.695000.2) = facet_value %T.as_type.loc69_45.1, (%DivAssignWith.lookup_impl_witness) [symbolic = %DivAssignWith.facet (constants.%DivAssignWith.facet.430)]
// CHECK:STDOUT:   %DivAssignWith.WithSelf.Op.type: type = fn_type @DivAssignWith.WithSelf.Op, @DivAssignWith.WithSelf(%T.as_type.loc69_45.1, %DivAssignWith.facet) [symbolic = %DivAssignWith.WithSelf.Op.type (constants.%DivAssignWith.WithSelf.Op.type.fb4)]
// CHECK:STDOUT:   %.loc71_6.2: type = fn_type_with_self_type %DivAssignWith.WithSelf.Op.type, %DivAssignWith.facet [symbolic = %.loc71_6.2 (constants.%.5fc)]
// CHECK:STDOUT:   %impl.elem0.loc71_6.2: @TestGenericAssign.%.loc71_6.2 (%.5fc) = impl_witness_access %DivAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc71_6.2 (constants.%impl.elem0.878)]
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2: <specific function> = specific_impl_function %impl.elem0.loc71_6.2, @DivAssignWith.WithSelf.Op(%T.as_type.loc69_45.1, %DivAssignWith.facet) [symbolic = %specific_impl_fn.loc71_6.2 (constants.%specific_impl_fn.0da)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%a.param: @TestGenericAssign.%ptr.loc69_45.1 (%ptr.1b9), %b.param: @TestGenericAssign.%T.as_type.loc69_45.1 (%T.as_type.635)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %a.ref: @TestGenericAssign.%ptr.loc69_45.1 (%ptr.1b9) = name_ref a, %a
// CHECK:STDOUT:     %.loc71_3: ref @TestGenericAssign.%T.as_type.loc69_45.1 (%T.as_type.635) = deref %a.ref
// CHECK:STDOUT:     %b.ref: @TestGenericAssign.%T.as_type.loc69_45.1 (%T.as_type.635) = name_ref b, %b
// CHECK:STDOUT:     %DivAssignWith.type.loc71_6.1: type = facet_type <@DivAssignWith, @DivAssignWith(constants.%T.as_type.635)> [symbolic = %DivAssignWith.type.loc71_6.2 (constants.%DivAssignWith.type.695000.2)]
// CHECK:STDOUT:     %.loc71_6.1: @TestGenericAssign.%DivAssignWith.assoc_type (%DivAssignWith.assoc_type.2526fb.2) = specific_constant imports.%Core.import_ref.96e, @DivAssignWith.WithSelf(constants.%T.as_type.635, constants.%Self.205) [symbolic = %assoc0 (constants.%assoc0.777eb3.2)]
// CHECK:STDOUT:     %Op.ref: @TestGenericAssign.%DivAssignWith.assoc_type (%DivAssignWith.assoc_type.2526fb.2) = name_ref Op, %.loc71_6.1 [symbolic = %assoc0 (constants.%assoc0.777eb3.2)]
// CHECK:STDOUT:     %impl.elem0.loc71_6.1: @TestGenericAssign.%.loc71_6.2 (%.5fc) = impl_witness_access constants.%DivAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc71_6.2 (constants.%impl.elem0.878)]
// CHECK:STDOUT:     %bound_method.loc71_6.1: <bound method> = bound_method %.loc71_3, %impl.elem0.loc71_6.1
// CHECK:STDOUT:     %specific_impl_fn.loc71_6.1: <specific function> = specific_impl_function %impl.elem0.loc71_6.1, @DivAssignWith.WithSelf.Op(constants.%T.as_type.635, constants.%DivAssignWith.facet.430) [symbolic = %specific_impl_fn.loc71_6.2 (constants.%specific_impl_fn.0da)]
// CHECK:STDOUT:     %bound_method.loc71_6.2: <bound method> = bound_method %.loc71_3, %specific_impl_fn.loc71_6.1
// CHECK:STDOUT:     %DivAssignWith.WithSelf.Op.call: init %empty_tuple.type = call %bound_method.loc71_6.2(%.loc71_3, %b.ref)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%T.d01) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.f82
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%T.d01
// CHECK:STDOUT:   %T.as_type.loc63_34.1 => constants.%T.as_type.38d
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.853
// CHECK:STDOUT:   %a.param_patt.loc63_32.2 => constants.%a.param_patt.04d
// CHECK:STDOUT:   %a.patt.loc63_32.2 => constants.%a.patt.ec0
// CHECK:STDOUT:   %b.param_patt.loc63_38.2 => constants.%b.param_patt.6cc
// CHECK:STDOUT:   %b.patt.loc63_38.2 => constants.%b.patt.451
// CHECK:STDOUT:   %.loc63_46.2 => constants.%.d0d
// CHECK:STDOUT:   %return.param_patt.loc63_46.2 => constants.%return.param_patt.fbc
// CHECK:STDOUT:   %return.patt.loc63_43.2 => constants.%return.patt.f50
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%T.c79) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.495
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%T.c79
// CHECK:STDOUT:   %T.as_type.loc69_45.1 => constants.%T.as_type.635
// CHECK:STDOUT:   %ptr.loc69_45.1 => constants.%ptr.1b9
// CHECK:STDOUT:   %pattern_type.loc69_42 => constants.%pattern_type.224
// CHECK:STDOUT:   %a.param_patt.loc69_42.2 => constants.%a.param_patt.181
// CHECK:STDOUT:   %a.patt.loc69_42.2 => constants.%a.patt.a4c
// CHECK:STDOUT:   %pattern_type.loc69_49 => constants.%pattern_type.333
// CHECK:STDOUT:   %b.param_patt.loc69_49.2 => constants.%b.param_patt.030
// CHECK:STDOUT:   %b.patt.loc69_49.2 => constants.%b.patt.0a4
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%Div.facet.f25) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.f82
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%Div.facet.f25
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
// CHECK:STDOUT:   %DivWith.type.loc65_12.2 => constants.%DivWith.type.24f
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.33d
// CHECK:STDOUT:   %DivWith.assoc_type => constants.%DivWith.assoc_type.64f
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.e83
// CHECK:STDOUT:   %DivWith.lookup_impl_witness => constants.%DivWith.impl_witness.260
// CHECK:STDOUT:   %DivWith.facet => constants.%DivWith.facet.8fa
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type => constants.%DivWith.WithSelf.Op.type.763
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.fc0
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%C.as.DivWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%C.as.DivWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%DivAssign.facet.8db) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.495
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%DivAssign.facet.8db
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
// CHECK:STDOUT:   %DivAssignWith.type.loc71_6.2 => constants.%DivAssignWith.type.823
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.a99
// CHECK:STDOUT:   %DivAssignWith.assoc_type => constants.%DivAssignWith.assoc_type.3a7
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.a9c
// CHECK:STDOUT:   %DivAssignWith.lookup_impl_witness => constants.%DivAssignWith.impl_witness.3c9
// CHECK:STDOUT:   %DivAssignWith.facet => constants.%DivAssignWith.facet.e56
// CHECK:STDOUT:   %DivAssignWith.WithSelf.Op.type => constants.%DivAssignWith.WithSelf.Op.type.ff9
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.8ad
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%C.as.DivAssignWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%C.as.DivAssignWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%Div.facet.5b4) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.f82
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%Div.facet.5b4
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
// CHECK:STDOUT:   %DivWith.type.loc65_12.2 => constants.%DivWith.type.1d0
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.375
// CHECK:STDOUT:   %DivWith.assoc_type => constants.%DivWith.assoc_type.3ec
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.cf7
// CHECK:STDOUT:   %DivWith.lookup_impl_witness => constants.%DivWith.impl_witness.db9
// CHECK:STDOUT:   %DivWith.facet => constants.%DivWith.facet.98c
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type => constants.%DivWith.WithSelf.Op.type.d6c
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.7b8e
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%D.as.DivWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%D.as.DivWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%DivAssign.facet.de4) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.495
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%DivAssign.facet.de4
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
// CHECK:STDOUT:   %DivAssignWith.type.loc71_6.2 => constants.%DivAssignWith.type.b08
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.477
// CHECK:STDOUT:   %DivAssignWith.assoc_type => constants.%DivAssignWith.assoc_type.4e8b
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.f87
// CHECK:STDOUT:   %DivAssignWith.lookup_impl_witness => constants.%DivAssignWith.impl_witness.702
// CHECK:STDOUT:   %DivAssignWith.facet => constants.%DivAssignWith.facet.5ef
// CHECK:STDOUT:   %DivAssignWith.WithSelf.Op.type => constants.%DivAssignWith.WithSelf.Op.type.e18
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.24c
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%D.as.DivAssignWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%D.as.DivAssignWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%Div.facet.f26) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.f82
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%Div.facet.f26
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
// CHECK:STDOUT:   %DivWith.type.loc65_12.2 => constants.%DivWith.type.6ce
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.478
// CHECK:STDOUT:   %DivWith.assoc_type => constants.%DivWith.assoc_type.75d
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.dac
// CHECK:STDOUT:   %DivWith.lookup_impl_witness => constants.%DivWith.impl_witness.b68
// CHECK:STDOUT:   %DivWith.facet => constants.%DivWith.facet.77b
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type => constants.%DivWith.WithSelf.Op.type.011
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.4ff
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%Int.as.DivWith.impl.Op.676
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%Int.as.DivWith.impl.Op.specific_fn.11d
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%DivAssign.facet.040) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.495
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%DivAssign.facet.040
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
// CHECK:STDOUT:   %DivAssignWith.type.loc71_6.2 => constants.%DivAssignWith.type.d5c
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.892
// CHECK:STDOUT:   %DivAssignWith.assoc_type => constants.%DivAssignWith.assoc_type.4b8
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.aa3
// CHECK:STDOUT:   %DivAssignWith.lookup_impl_witness => constants.%DivAssignWith.impl_witness.2b0
// CHECK:STDOUT:   %DivAssignWith.facet => constants.%DivAssignWith.facet.49f
// CHECK:STDOUT:   %DivAssignWith.WithSelf.Op.type => constants.%DivAssignWith.WithSelf.Op.type.c5b
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.7cb
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%Int.as.DivAssignWith.impl.Op.913dc2.2
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%Int.as.DivAssignWith.impl.Op.specific_fn.96edb0.1
// CHECK:STDOUT: }
// CHECK:STDOUT:
