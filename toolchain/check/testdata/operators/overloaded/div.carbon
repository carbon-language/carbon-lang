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
// CHECK:STDOUT:   %DivWith.type.77c: type = facet_type <@DivWith, @DivWith(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.c91: %DivWith.type.77c = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %DivWith.assoc_type.e7d: type = assoc_entity_type @DivWith, @DivWith(%Other) [symbolic]
// CHECK:STDOUT:   %assoc1.8d1: %DivWith.assoc_type.e7d = assoc_entity element1, imports.%Core.Op.491 [symbolic]
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type.03f: type = fn_type @DivWith.WithSelf.Op, @DivWith.WithSelf(%Other, %Self.c91) [symbolic]
// CHECK:STDOUT:   %DivWith.WithSelf.Op.2a7: %DivWith.WithSelf.Op.type.03f = struct_value () [symbolic]
// CHECK:STDOUT:   %DivWith.type.c12: type = facet_type <@DivWith, @DivWith(%C)> [concrete]
// CHECK:STDOUT:   %DivWith.assoc_type.64f: type = assoc_entity_type @DivWith, @DivWith(%C) [concrete]
// CHECK:STDOUT:   %assoc1.f71: %DivWith.assoc_type.64f = assoc_entity element1, imports.%Core.Op.491 [concrete]
// CHECK:STDOUT:   %DivWith.impl_witness.e74: <witness> = impl_witness @C.as.DivWith.impl.%DivWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %pattern_type.4a7: type = pattern_type %C [concrete]
// CHECK:STDOUT:   %.79c3: Core.Form = init_form %C [concrete]
// CHECK:STDOUT:   %return.param_patt.415: %pattern_type.4a7 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.340: %pattern_type.4a7 = return_slot_pattern %return.param_patt.415, %C [concrete]
// CHECK:STDOUT:   %C.as.DivWith.impl.Op.type: type = fn_type @C.as.DivWith.impl.Op [concrete]
// CHECK:STDOUT:   %C.as.DivWith.impl.Op: %C.as.DivWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %DivWith.facet.9b8: %DivWith.type.c12 = facet_value %C, (%DivWith.impl_witness.e74) [concrete]
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type.0d1: type = fn_type @DivWith.WithSelf.Op, @DivWith.WithSelf(%C, %DivWith.facet.9b8) [concrete]
// CHECK:STDOUT:   %DivAssignWith.type.5de: type = facet_type <@DivAssignWith, @DivAssignWith(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.2ca: %DivAssignWith.type.5de = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %DivAssignWith.assoc_type.4e8a: type = assoc_entity_type @DivAssignWith, @DivAssignWith(%Other) [symbolic]
// CHECK:STDOUT:   %assoc0.3c2: %DivAssignWith.assoc_type.4e8a = assoc_entity element0, imports.%Core.Op.aa1 [symbolic]
// CHECK:STDOUT:   %DivAssignWith.WithSelf.Op.type.837: type = fn_type @DivAssignWith.WithSelf.Op, @DivAssignWith.WithSelf(%Other, %Self.2ca) [symbolic]
// CHECK:STDOUT:   %DivAssignWith.WithSelf.Op.875: %DivAssignWith.WithSelf.Op.type.837 = struct_value () [symbolic]
// CHECK:STDOUT:   %DivAssignWith.type.44c: type = facet_type <@DivAssignWith, @DivAssignWith(%C)> [concrete]
// CHECK:STDOUT:   %DivAssignWith.impl_witness.8aa: <witness> = impl_witness @C.as.DivAssignWith.impl.%DivAssignWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %DivAssignWith.assoc_type.3a7: type = assoc_entity_type @DivAssignWith, @DivAssignWith(%C) [concrete]
// CHECK:STDOUT:   %assoc0.489: %DivAssignWith.assoc_type.3a7 = assoc_entity element0, imports.%Core.Op.aa1 [concrete]
// CHECK:STDOUT:   %C.as.DivAssignWith.impl.Op.type: type = fn_type @C.as.DivAssignWith.impl.Op [concrete]
// CHECK:STDOUT:   %C.as.DivAssignWith.impl.Op: %C.as.DivAssignWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %DivAssignWith.facet.5bf: %DivAssignWith.type.44c = facet_value %C, (%DivAssignWith.impl_witness.8aa) [concrete]
// CHECK:STDOUT:   %DivAssignWith.WithSelf.Op.type.5bc: type = fn_type @DivAssignWith.WithSelf.Op, @DivAssignWith.WithSelf(%C, %DivAssignWith.facet.5bf) [concrete]
// CHECK:STDOUT:   %a.param_patt.2a5: %pattern_type.4a7 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.a30: %pattern_type.4a7 = wrapper_binding_pattern a, %a.param_patt.2a5 [concrete]
// CHECK:STDOUT:   %b.param_patt.45f: %pattern_type.4a7 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.562: %pattern_type.4a7 = wrapper_binding_pattern b, %b.param_patt.45f [concrete]
// CHECK:STDOUT:   %.594: type = fn_type_with_self_type %DivWith.WithSelf.Op.type.0d1, %DivWith.facet.9b8 [concrete]
// CHECK:STDOUT:   %ptr.00e: type = ptr_type %C [concrete]
// CHECK:STDOUT:   %pattern_type.842: type = pattern_type %ptr.00e [concrete]
// CHECK:STDOUT:   %a.param_patt.4fa: %pattern_type.842 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.eba: %pattern_type.842 = wrapper_binding_pattern a, %a.param_patt.4fa [concrete]
// CHECK:STDOUT:   %.1a7: type = fn_type_with_self_type %DivAssignWith.WithSelf.Op.type.5bc, %DivAssignWith.facet.5bf [concrete]
// CHECK:STDOUT:   %D: type = class_type @D [concrete]
// CHECK:STDOUT:   %Div.type: type = facet_type <@Div> [concrete]
// CHECK:STDOUT:   %DivWith.impl_witness.940: <witness> = impl_witness @D.as.DivWith.impl.%DivWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %pattern_type.331: type = pattern_type %D [concrete]
// CHECK:STDOUT:   %.84d: Core.Form = init_form %D [concrete]
// CHECK:STDOUT:   %return.param_patt.835: %pattern_type.331 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.5ef: %pattern_type.331 = return_slot_pattern %return.param_patt.835, %D [concrete]
// CHECK:STDOUT:   %D.as.DivWith.impl.Op.type: type = fn_type @D.as.DivWith.impl.Op [concrete]
// CHECK:STDOUT:   %D.as.DivWith.impl.Op: %D.as.DivWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %DivWith.type.f77: type = facet_type <@DivWith, @DivWith(%D)> [concrete]
// CHECK:STDOUT:   %DivWith.facet.c6e: %DivWith.type.f77 = facet_value %D, (%DivWith.impl_witness.940) [concrete]
// CHECK:STDOUT:   %DivWith.assoc_type.3ec: type = assoc_entity_type @DivWith, @DivWith(%D) [concrete]
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type.937: type = fn_type @DivWith.WithSelf.Op, @DivWith.WithSelf(%D, %DivWith.facet.c6e) [concrete]
// CHECK:STDOUT:   %assoc1.2fd: %DivWith.assoc_type.3ec = assoc_entity element1, imports.%Core.Op.491 [concrete]
// CHECK:STDOUT:   %DivAssign.type: type = facet_type <@DivAssign> [concrete]
// CHECK:STDOUT:   %DivAssignWith.impl_witness.b0e: <witness> = impl_witness @D.as.DivAssignWith.impl.%DivAssignWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %D.as.DivAssignWith.impl.Op.type: type = fn_type @D.as.DivAssignWith.impl.Op [concrete]
// CHECK:STDOUT:   %D.as.DivAssignWith.impl.Op: %D.as.DivAssignWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %DivAssignWith.type.bbc: type = facet_type <@DivAssignWith, @DivAssignWith(%D)> [concrete]
// CHECK:STDOUT:   %DivAssignWith.facet.8b2: %DivAssignWith.type.bbc = facet_value %D, (%DivAssignWith.impl_witness.b0e) [concrete]
// CHECK:STDOUT:   %DivAssignWith.WithSelf.Op.type.87a: type = fn_type @DivAssignWith.WithSelf.Op, @DivAssignWith.WithSelf(%D, %DivAssignWith.facet.8b2) [concrete]
// CHECK:STDOUT:   %DivAssignWith.assoc_type.4e8b: type = assoc_entity_type @DivAssignWith, @DivAssignWith(%D) [concrete]
// CHECK:STDOUT:   %assoc0.871: %DivAssignWith.assoc_type.4e8b = assoc_entity element0, imports.%Core.Op.aa1 [concrete]
// CHECK:STDOUT:   %a.param_patt.d0e: %pattern_type.331 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.ec5: %pattern_type.331 = wrapper_binding_pattern a, %a.param_patt.d0e [concrete]
// CHECK:STDOUT:   %b.param_patt.110: %pattern_type.331 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.14c: %pattern_type.331 = wrapper_binding_pattern b, %b.param_patt.110 [concrete]
// CHECK:STDOUT:   %.551: type = fn_type_with_self_type %DivWith.WithSelf.Op.type.937, %DivWith.facet.c6e [concrete]
// CHECK:STDOUT:   %ptr.4a5: type = ptr_type %D [concrete]
// CHECK:STDOUT:   %pattern_type.ceb: type = pattern_type %ptr.4a5 [concrete]
// CHECK:STDOUT:   %a.param_patt.609: %pattern_type.ceb = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.fac: %pattern_type.ceb = wrapper_binding_pattern a, %a.param_patt.609 [concrete]
// CHECK:STDOUT:   %.ccd: type = fn_type_with_self_type %DivAssignWith.WithSelf.Op.type.87a, %DivAssignWith.facet.8b2 [concrete]
// CHECK:STDOUT:   %pattern_type.6f2: type = pattern_type %Div.type [concrete]
// CHECK:STDOUT:   %T.patt.df4: %pattern_type.6f2 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.46d: %Div.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.961: type = facet_access_type %T.46d [symbolic]
// CHECK:STDOUT:   %pattern_type.413: type = pattern_type %T.as_type.961 [symbolic]
// CHECK:STDOUT:   %a.param_patt.6a5: %pattern_type.413 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %a.patt.cc8: %pattern_type.413 = wrapper_binding_pattern a, %a.param_patt.6a5 [symbolic]
// CHECK:STDOUT:   %b.param_patt.491: %pattern_type.413 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %b.patt.d88: %pattern_type.413 = wrapper_binding_pattern b, %b.param_patt.491 [symbolic]
// CHECK:STDOUT:   %.02f: Core.Form = init_form %T.as_type.961 [symbolic]
// CHECK:STDOUT:   %return.param_patt.21f: %pattern_type.413 = out_param_pattern [symbolic]
// CHECK:STDOUT:   %return.patt.7a2: %pattern_type.413 = return_slot_pattern %return.param_patt.21f, %T.as_type.961 [symbolic]
// CHECK:STDOUT:   %DivWith.type.1675fd.2: type = facet_type <@DivWith, @DivWith(%T.as_type.961)> [symbolic]
// CHECK:STDOUT:   %DivWith.assoc_type.a47b31.2: type = assoc_entity_type @DivWith, @DivWith(%T.as_type.961) [symbolic]
// CHECK:STDOUT:   %assoc1.f0eff7.2: %DivWith.assoc_type.a47b31.2 = assoc_entity element1, imports.%Core.Op.491 [symbolic]
// CHECK:STDOUT:   %require_complete.331: <witness> = require_complete_type %DivWith.type.1675fd.2 [symbolic]
// CHECK:STDOUT:   %DivWith.lookup_impl_witness.3b1: <witness> = lookup_impl_witness %T.46d, @DivWith, @DivWith(%T.as_type.961) [symbolic]
// CHECK:STDOUT:   %DivWith.facet.f3b: %DivWith.type.1675fd.2 = facet_value %T.as_type.961, (%DivWith.lookup_impl_witness.3b1) [symbolic]
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type.fd7: type = fn_type @DivWith.WithSelf.Op, @DivWith.WithSelf(%T.as_type.961, %DivWith.facet.f3b) [symbolic]
// CHECK:STDOUT:   %.2c7: type = fn_type_with_self_type %DivWith.WithSelf.Op.type.fd7, %DivWith.facet.f3b [symbolic]
// CHECK:STDOUT:   %impl.elem1.d24: %.2c7 = impl_witness_access %DivWith.lookup_impl_witness.3b1, element1 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.622: <specific function> = specific_impl_function %impl.elem1.d24, @DivWith.WithSelf.Op(%T.as_type.961, %DivWith.facet.f3b) [symbolic]
// CHECK:STDOUT:   %pattern_type.551f: type = pattern_type %DivAssign.type [concrete]
// CHECK:STDOUT:   %T.patt.199: %pattern_type.551f = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.289: %DivAssign.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.e04: type = facet_access_type %T.289 [symbolic]
// CHECK:STDOUT:   %ptr.4ae: type = ptr_type %T.as_type.e04 [symbolic]
// CHECK:STDOUT:   %pattern_type.473: type = pattern_type %ptr.4ae [symbolic]
// CHECK:STDOUT:   %a.param_patt.387: %pattern_type.473 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %a.patt.1cf: %pattern_type.473 = wrapper_binding_pattern a, %a.param_patt.387 [symbolic]
// CHECK:STDOUT:   %pattern_type.c71: type = pattern_type %T.as_type.e04 [symbolic]
// CHECK:STDOUT:   %b.param_patt.7c9: %pattern_type.c71 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %b.patt.b24: %pattern_type.c71 = wrapper_binding_pattern b, %b.param_patt.7c9 [symbolic]
// CHECK:STDOUT:   %DivAssignWith.type.3922f0.2: type = facet_type <@DivAssignWith, @DivAssignWith(%T.as_type.e04)> [symbolic]
// CHECK:STDOUT:   %DivAssignWith.assoc_type.1adb3a.2: type = assoc_entity_type @DivAssignWith, @DivAssignWith(%T.as_type.e04) [symbolic]
// CHECK:STDOUT:   %assoc0.5d70e7.2: %DivAssignWith.assoc_type.1adb3a.2 = assoc_entity element0, imports.%Core.Op.aa1 [symbolic]
// CHECK:STDOUT:   %require_complete.01e1c2.2: <witness> = require_complete_type %DivAssignWith.type.3922f0.2 [symbolic]
// CHECK:STDOUT:   %DivAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.289, @DivAssignWith, @DivAssignWith(%T.as_type.e04) [symbolic]
// CHECK:STDOUT:   %DivAssignWith.facet.605: %DivAssignWith.type.3922f0.2 = facet_value %T.as_type.e04, (%DivAssignWith.lookup_impl_witness) [symbolic]
// CHECK:STDOUT:   %DivAssignWith.WithSelf.Op.type.74f: type = fn_type @DivAssignWith.WithSelf.Op, @DivAssignWith.WithSelf(%T.as_type.e04, %DivAssignWith.facet.605) [symbolic]
// CHECK:STDOUT:   %.a23: type = fn_type_with_self_type %DivAssignWith.WithSelf.Op.type.74f, %DivAssignWith.facet.605 [symbolic]
// CHECK:STDOUT:   %impl.elem0.b6f: %.a23 = impl_witness_access %DivAssignWith.lookup_impl_witness, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.c1c: <specific function> = specific_impl_function %impl.elem0.b6f, @DivAssignWith.WithSelf.Op(%T.as_type.e04, %DivAssignWith.facet.605) [symbolic]
// CHECK:STDOUT:   %int_32: Core.IntLiteral = int_value 32 [concrete]
// CHECK:STDOUT:   %N: Core.IntLiteral = symbolic_binding N, 0 [symbolic]
// CHECK:STDOUT:   %Int.d4bbe0.1: type = class_type @Int, @Int(%N) [symbolic]
// CHECK:STDOUT:   %i32: type = class_type @Int, @Int(%int_32) [concrete]
// CHECK:STDOUT:   %pattern_type.d94: type = pattern_type %i32 [concrete]
// CHECK:STDOUT:   %ptr.a17: type = ptr_type %i32 [concrete]
// CHECK:STDOUT:   %pattern_type.7dc: type = pattern_type %ptr.a17 [concrete]
// CHECK:STDOUT:   %i32.builtin: type = int_type signed, %int_32 [concrete]
// CHECK:STDOUT:   %complete_type.f8a: <witness> = complete_type_witness %i32.builtin [concrete]
// CHECK:STDOUT:   %Div.facet.bd7: %Div.type = facet_value %C, (%DivWith.impl_witness.e74) [concrete]
// CHECK:STDOUT:   %DivAssign.facet.a01: %DivAssign.type = facet_value %C, (%DivAssignWith.impl_witness.8aa) [concrete]
// CHECK:STDOUT:   %Div.facet.f9b: %Div.type = facet_value %D, (%DivWith.impl_witness.940) [concrete]
// CHECK:STDOUT:   %DivAssign.facet.22c: %DivAssign.type = facet_value %D, (%DivAssignWith.impl_witness.b0e) [concrete]
// CHECK:STDOUT:   %Int.as.DivWith.impl.Op.type.e3b: type = fn_type @Int.as.DivWith.impl.Op.1, @Int.as.DivWith.impl.72a(%N) [symbolic]
// CHECK:STDOUT:   %Int.as.DivWith.impl.Op.256: %Int.as.DivWith.impl.Op.type.e3b = struct_value () [symbolic]
// CHECK:STDOUT:   %ImplicitAs.type.588eac.1: type = facet_type <@ImplicitAs, @ImplicitAs(%Int.d4bbe0.1)> [symbolic]
// CHECK:STDOUT:   %U.198: %ImplicitAs.type.588eac.1 = symbolic_binding U, 1 [symbolic]
// CHECK:STDOUT:   %DivWith.type.890: type = facet_type <@DivWith, @DivWith(%i32)> [concrete]
// CHECK:STDOUT:   %DivWith.impl_witness.827: <witness> = impl_witness imports.%DivWith.impl_witness_table.14a, @Int.as.DivWith.impl.72a(%int_32) [concrete]
// CHECK:STDOUT:   %DivWith.assoc_type.75d: type = assoc_entity_type @DivWith, @DivWith(%i32) [concrete]
// CHECK:STDOUT:   %assoc1.b60: %DivWith.assoc_type.75d = assoc_entity element1, imports.%Core.Op.491 [concrete]
// CHECK:STDOUT:   %complete_type.267: <witness> = complete_type_witness %DivWith.type.890 [concrete]
// CHECK:STDOUT:   %Int.as.DivWith.impl.Op.type.847: type = fn_type @Int.as.DivWith.impl.Op.1, @Int.as.DivWith.impl.72a(%int_32) [concrete]
// CHECK:STDOUT:   %Int.as.DivWith.impl.Op.38f: %Int.as.DivWith.impl.Op.type.847 = struct_value () [concrete]
// CHECK:STDOUT:   %Div.facet.fbf: %Div.type = facet_value %i32, (%DivWith.impl_witness.827) [concrete]
// CHECK:STDOUT:   %a.param_patt.076: %pattern_type.d94 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.96f: %pattern_type.d94 = wrapper_binding_pattern a, %a.param_patt.076 [concrete]
// CHECK:STDOUT:   %b.param_patt.1a2: %pattern_type.d94 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.3ca: %pattern_type.d94 = wrapper_binding_pattern b, %b.param_patt.1a2 [concrete]
// CHECK:STDOUT:   %.0b3: Core.Form = init_form %i32 [concrete]
// CHECK:STDOUT:   %return.param_patt.299: %pattern_type.d94 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.6fa: %pattern_type.d94 = return_slot_pattern %return.param_patt.299, %i32 [concrete]
// CHECK:STDOUT:   %Int.as.DivAssignWith.impl.Op.type.60d04a.1: type = fn_type @Int.as.DivAssignWith.impl.Op.1, @Int.as.DivAssignWith.impl(%N, %U.198) [symbolic]
// CHECK:STDOUT:   %Int.as.DivAssignWith.impl.Op.159847.1: %Int.as.DivAssignWith.impl.Op.type.60d04a.1 = struct_value () [symbolic]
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
// CHECK:STDOUT:   %DivAssignWith.type.3e4: type = facet_type <@DivAssignWith, @DivAssignWith(%i32)> [concrete]
// CHECK:STDOUT:   %DivAssignWith.impl_witness.40a: <witness> = impl_witness imports.%DivAssignWith.impl_witness_table, @Int.as.DivAssignWith.impl(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %DivAssign.facet.dd0: %DivAssign.type = facet_value %i32, (%DivAssignWith.impl_witness.40a) [concrete]
// CHECK:STDOUT:   %a.param_patt.977: %pattern_type.7dc = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.b70: %pattern_type.7dc = wrapper_binding_pattern a, %a.param_patt.977 [concrete]
// CHECK:STDOUT:   %complete_type.460: <witness> = complete_type_witness %DivWith.type.c12 [concrete]
// CHECK:STDOUT:   %complete_type.a56: <witness> = complete_type_witness %ptr.00e [concrete]
// CHECK:STDOUT:   %complete_type.85d: <witness> = complete_type_witness %DivAssignWith.type.44c [concrete]
// CHECK:STDOUT:   %complete_type.3fb: <witness> = complete_type_witness %DivWith.type.f77 [concrete]
// CHECK:STDOUT:   %complete_type.320: <witness> = complete_type_witness %ptr.4a5 [concrete]
// CHECK:STDOUT:   %complete_type.632: <witness> = complete_type_witness %DivAssignWith.type.bbc [concrete]
// CHECK:STDOUT:   %DivWith.facet.3bf: %DivWith.type.890 = facet_value %i32, (%DivWith.impl_witness.827) [concrete]
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type.98b: type = fn_type @DivWith.WithSelf.Op, @DivWith.WithSelf(%i32, %DivWith.facet.3bf) [concrete]
// CHECK:STDOUT:   %.622: type = fn_type_with_self_type %DivWith.WithSelf.Op.type.98b, %DivWith.facet.3bf [concrete]
// CHECK:STDOUT:   %Int.as.DivWith.impl.Op.specific_fn.e8e: <specific function> = specific_function %Int.as.DivWith.impl.Op.38f, @Int.as.DivWith.impl.Op.1(%int_32) [concrete]
// CHECK:STDOUT:   %complete_type.1b1: <witness> = complete_type_witness %ptr.a17 [concrete]
// CHECK:STDOUT:   %DivAssignWith.assoc_type.4b8: type = assoc_entity_type @DivAssignWith, @DivAssignWith(%i32) [concrete]
// CHECK:STDOUT:   %assoc0.ff9: %DivAssignWith.assoc_type.4b8 = assoc_entity element0, imports.%Core.Op.aa1 [concrete]
// CHECK:STDOUT:   %complete_type.fc7: <witness> = complete_type_witness %DivAssignWith.type.3e4 [concrete]
// CHECK:STDOUT:   %DivAssignWith.facet.bc3: %DivAssignWith.type.3e4 = facet_value %i32, (%DivAssignWith.impl_witness.40a) [concrete]
// CHECK:STDOUT:   %DivAssignWith.WithSelf.Op.type.23c: type = fn_type @DivAssignWith.WithSelf.Op, @DivAssignWith.WithSelf(%i32, %DivAssignWith.facet.bc3) [concrete]
// CHECK:STDOUT:   %.f6e: type = fn_type_with_self_type %DivAssignWith.WithSelf.Op.type.23c, %DivAssignWith.facet.bc3 [concrete]
// CHECK:STDOUT:   %Int.as.DivAssignWith.impl.Op.type.3fb340.2: type = fn_type @Int.as.DivAssignWith.impl.Op.1, @Int.as.DivAssignWith.impl(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %Int.as.DivAssignWith.impl.Op.2453be.2: %Int.as.DivAssignWith.impl.Op.type.3fb340.2 = struct_value () [concrete]
// CHECK:STDOUT:   %Int.as.DivAssignWith.impl.Op.specific_fn.3e03fc.1: <specific function> = specific_function %Int.as.DivAssignWith.impl.Op.2453be.2, @Int.as.DivAssignWith.impl.Op.1(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core.import_ref.c13: @DivWith.WithSelf.%DivWith.assoc_type (%DivWith.assoc_type.e7d) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @DivWith.WithSelf.%assoc1 (constants.%assoc1.8d1)]
// CHECK:STDOUT:   %Core.Op.491: @DivWith.WithSelf.%DivWith.WithSelf.Op.type (%DivWith.WithSelf.Op.type.03f) = import_ref Core//prelude/operators/arithmetic, Op, loaded [symbolic = @DivWith.WithSelf.%DivWith.WithSelf.Op (constants.%DivWith.WithSelf.Op.2a7)]
// CHECK:STDOUT:   %Core.import_ref.3040: @DivAssignWith.WithSelf.%DivAssignWith.assoc_type (%DivAssignWith.assoc_type.4e8a) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @DivAssignWith.WithSelf.%assoc0 (constants.%assoc0.3c2)]
// CHECK:STDOUT:   %Core.Op.aa1: @DivAssignWith.WithSelf.%DivAssignWith.WithSelf.Op.type (%DivAssignWith.WithSelf.Op.type.837) = import_ref Core//prelude/operators/arithmetic, Op, loaded [symbolic = @DivAssignWith.WithSelf.%DivAssignWith.WithSelf.Op (constants.%DivAssignWith.WithSelf.Op.875)]
// CHECK:STDOUT:   %Core.import_ref.ebd: type = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.DivWith.impl.72a.%Int (constants.%Int.d4bbe0.1)]
// CHECK:STDOUT:   %Core.import_ref.6dc: @Int.as.DivWith.impl.72a.%Int.as.DivWith.impl.Op.type (%Int.as.DivWith.impl.Op.type.e3b) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.DivWith.impl.72a.%Int.as.DivWith.impl.Op (constants.%Int.as.DivWith.impl.Op.256)]
// CHECK:STDOUT:   %DivWith.impl_witness_table.14a = impl_witness_table (%Core.import_ref.ebd, %Core.import_ref.6dc), @Int.as.DivWith.impl.72a [concrete]
// CHECK:STDOUT:   %Core.import_ref.35f: @Int.as.DivAssignWith.impl.%Int.as.DivAssignWith.impl.Op.type.2 (%Int.as.DivAssignWith.impl.Op.type.60d04a.1) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.DivAssignWith.impl.%Int.as.DivAssignWith.impl.Op.2 (constants.%Int.as.DivAssignWith.impl.Op.159847.1)]
// CHECK:STDOUT:   %DivAssignWith.impl_witness_table = impl_witness_table (%Core.import_ref.35f), @Int.as.DivAssignWith.impl [concrete]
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
// CHECK:STDOUT:   %impl.elem1: %.594 = impl_witness_access constants.%DivWith.impl_witness.e74, element1 [concrete = constants.%C.as.DivWith.impl.Op]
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
// CHECK:STDOUT:   %impl.elem0: %.1a7 = impl_witness_access constants.%DivAssignWith.impl_witness.8aa, element0 [concrete = constants.%C.as.DivAssignWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %.loc36, %impl.elem0
// CHECK:STDOUT:   %C.as.DivAssignWith.impl.Op.call: init %empty_tuple.type = call %bound_method(%.loc36, %b.ref)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestNamedConstraintOp(%a.param: %D, %b.param: %D) -> out %return.param: %D {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.ref: %D = name_ref a, %a
// CHECK:STDOUT:   %b.ref: %D = name_ref b, %b
// CHECK:STDOUT:   %impl.elem1: %.551 = impl_witness_access constants.%DivWith.impl_witness.940, element1 [concrete = constants.%D.as.DivWith.impl.Op]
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
// CHECK:STDOUT:   %impl.elem0: %.ccd = impl_witness_access constants.%DivAssignWith.impl_witness.b0e, element0 [concrete = constants.%D.as.DivAssignWith.impl.Op]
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
// CHECK:STDOUT:   %DivWith.type.loc65_12.2: type = facet_type <@DivWith, @DivWith(%T.as_type.loc63_34.1)> [symbolic = %DivWith.type.loc65_12.2 (constants.%DivWith.type.1675fd.2)]
// CHECK:STDOUT:   %require_complete.loc65: <witness> = require_complete_type %DivWith.type.loc65_12.2 [symbolic = %require_complete.loc65 (constants.%require_complete.331)]
// CHECK:STDOUT:   %DivWith.assoc_type: type = assoc_entity_type @DivWith, @DivWith(%T.as_type.loc63_34.1) [symbolic = %DivWith.assoc_type (constants.%DivWith.assoc_type.a47b31.2)]
// CHECK:STDOUT:   %assoc1: @TestGenericOp.%DivWith.assoc_type (%DivWith.assoc_type.a47b31.2) = assoc_entity element1, imports.%Core.Op.491 [symbolic = %assoc1 (constants.%assoc1.f0eff7.2)]
// CHECK:STDOUT:   %DivWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc63_19.1, @DivWith, @DivWith(%T.as_type.loc63_34.1) [symbolic = %DivWith.lookup_impl_witness (constants.%DivWith.lookup_impl_witness.3b1)]
// CHECK:STDOUT:   %DivWith.facet: @TestGenericOp.%DivWith.type.loc65_12.2 (%DivWith.type.1675fd.2) = facet_value %T.as_type.loc63_34.1, (%DivWith.lookup_impl_witness) [symbolic = %DivWith.facet (constants.%DivWith.facet.f3b)]
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type: type = fn_type @DivWith.WithSelf.Op, @DivWith.WithSelf(%T.as_type.loc63_34.1, %DivWith.facet) [symbolic = %DivWith.WithSelf.Op.type (constants.%DivWith.WithSelf.Op.type.fd7)]
// CHECK:STDOUT:   %.loc65_12.2: type = fn_type_with_self_type %DivWith.WithSelf.Op.type, %DivWith.facet [symbolic = %.loc65_12.2 (constants.%.2c7)]
// CHECK:STDOUT:   %impl.elem1.loc65_12.2: @TestGenericOp.%.loc65_12.2 (%.2c7) = impl_witness_access %DivWith.lookup_impl_witness, element1 [symbolic = %impl.elem1.loc65_12.2 (constants.%impl.elem1.d24)]
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2: <specific function> = specific_impl_function %impl.elem1.loc65_12.2, @DivWith.WithSelf.Op(%T.as_type.loc63_34.1, %DivWith.facet) [symbolic = %specific_impl_fn.loc65_12.2 (constants.%specific_impl_fn.622)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%a.param: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.961), %b.param: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.961)) -> out %return.param: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.961) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %a.ref: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.961) = name_ref a, %a
// CHECK:STDOUT:     %b.ref: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.961) = name_ref b, %b
// CHECK:STDOUT:     %DivWith.type.loc65_12.1: type = facet_type <@DivWith, @DivWith(constants.%T.as_type.961)> [symbolic = %DivWith.type.loc65_12.2 (constants.%DivWith.type.1675fd.2)]
// CHECK:STDOUT:     %.loc65_12.1: @TestGenericOp.%DivWith.assoc_type (%DivWith.assoc_type.a47b31.2) = specific_constant imports.%Core.import_ref.c13, @DivWith.WithSelf(constants.%T.as_type.961, constants.%Self.c91) [symbolic = %assoc1 (constants.%assoc1.f0eff7.2)]
// CHECK:STDOUT:     %Op.ref: @TestGenericOp.%DivWith.assoc_type (%DivWith.assoc_type.a47b31.2) = name_ref Op, %.loc65_12.1 [symbolic = %assoc1 (constants.%assoc1.f0eff7.2)]
// CHECK:STDOUT:     %impl.elem1.loc65_12.1: @TestGenericOp.%.loc65_12.2 (%.2c7) = impl_witness_access constants.%DivWith.lookup_impl_witness.3b1, element1 [symbolic = %impl.elem1.loc65_12.2 (constants.%impl.elem1.d24)]
// CHECK:STDOUT:     %bound_method.loc65_12.1: <bound method> = bound_method %a.ref, %impl.elem1.loc65_12.1
// CHECK:STDOUT:     %specific_impl_fn.loc65_12.1: <specific function> = specific_impl_function %impl.elem1.loc65_12.1, @DivWith.WithSelf.Op(constants.%T.as_type.961, constants.%DivWith.facet.f3b) [symbolic = %specific_impl_fn.loc65_12.2 (constants.%specific_impl_fn.622)]
// CHECK:STDOUT:     %bound_method.loc65_12.2: <bound method> = bound_method %a.ref, %specific_impl_fn.loc65_12.1
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %DivWith.WithSelf.Op.call: init @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.961) to %.loc63_46.1 = call %bound_method.loc65_12.2(%a.ref, %b.ref)
// CHECK:STDOUT:     return %DivWith.WithSelf.Op.call to %return.param
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestGenericAssign(%T.loc69_23.2: %DivAssign.type) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %DivAssignWith.type.loc71_6.2: type = facet_type <@DivAssignWith, @DivAssignWith(%T.as_type.loc69_45.1)> [symbolic = %DivAssignWith.type.loc71_6.2 (constants.%DivAssignWith.type.3922f0.2)]
// CHECK:STDOUT:   %require_complete.loc71: <witness> = require_complete_type %DivAssignWith.type.loc71_6.2 [symbolic = %require_complete.loc71 (constants.%require_complete.01e1c2.2)]
// CHECK:STDOUT:   %DivAssignWith.assoc_type: type = assoc_entity_type @DivAssignWith, @DivAssignWith(%T.as_type.loc69_45.1) [symbolic = %DivAssignWith.assoc_type (constants.%DivAssignWith.assoc_type.1adb3a.2)]
// CHECK:STDOUT:   %assoc0: @TestGenericAssign.%DivAssignWith.assoc_type (%DivAssignWith.assoc_type.1adb3a.2) = assoc_entity element0, imports.%Core.Op.aa1 [symbolic = %assoc0 (constants.%assoc0.5d70e7.2)]
// CHECK:STDOUT:   %DivAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc69_23.1, @DivAssignWith, @DivAssignWith(%T.as_type.loc69_45.1) [symbolic = %DivAssignWith.lookup_impl_witness (constants.%DivAssignWith.lookup_impl_witness)]
// CHECK:STDOUT:   %DivAssignWith.facet: @TestGenericAssign.%DivAssignWith.type.loc71_6.2 (%DivAssignWith.type.3922f0.2) = facet_value %T.as_type.loc69_45.1, (%DivAssignWith.lookup_impl_witness) [symbolic = %DivAssignWith.facet (constants.%DivAssignWith.facet.605)]
// CHECK:STDOUT:   %DivAssignWith.WithSelf.Op.type: type = fn_type @DivAssignWith.WithSelf.Op, @DivAssignWith.WithSelf(%T.as_type.loc69_45.1, %DivAssignWith.facet) [symbolic = %DivAssignWith.WithSelf.Op.type (constants.%DivAssignWith.WithSelf.Op.type.74f)]
// CHECK:STDOUT:   %.loc71_6.2: type = fn_type_with_self_type %DivAssignWith.WithSelf.Op.type, %DivAssignWith.facet [symbolic = %.loc71_6.2 (constants.%.a23)]
// CHECK:STDOUT:   %impl.elem0.loc71_6.2: @TestGenericAssign.%.loc71_6.2 (%.a23) = impl_witness_access %DivAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc71_6.2 (constants.%impl.elem0.b6f)]
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2: <specific function> = specific_impl_function %impl.elem0.loc71_6.2, @DivAssignWith.WithSelf.Op(%T.as_type.loc69_45.1, %DivAssignWith.facet) [symbolic = %specific_impl_fn.loc71_6.2 (constants.%specific_impl_fn.c1c)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%a.param: @TestGenericAssign.%ptr.loc69_45.1 (%ptr.4ae), %b.param: @TestGenericAssign.%T.as_type.loc69_45.1 (%T.as_type.e04)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %a.ref: @TestGenericAssign.%ptr.loc69_45.1 (%ptr.4ae) = name_ref a, %a
// CHECK:STDOUT:     %.loc71_3: ref @TestGenericAssign.%T.as_type.loc69_45.1 (%T.as_type.e04) = deref %a.ref
// CHECK:STDOUT:     %b.ref: @TestGenericAssign.%T.as_type.loc69_45.1 (%T.as_type.e04) = name_ref b, %b
// CHECK:STDOUT:     %DivAssignWith.type.loc71_6.1: type = facet_type <@DivAssignWith, @DivAssignWith(constants.%T.as_type.e04)> [symbolic = %DivAssignWith.type.loc71_6.2 (constants.%DivAssignWith.type.3922f0.2)]
// CHECK:STDOUT:     %.loc71_6.1: @TestGenericAssign.%DivAssignWith.assoc_type (%DivAssignWith.assoc_type.1adb3a.2) = specific_constant imports.%Core.import_ref.3040, @DivAssignWith.WithSelf(constants.%T.as_type.e04, constants.%Self.2ca) [symbolic = %assoc0 (constants.%assoc0.5d70e7.2)]
// CHECK:STDOUT:     %Op.ref: @TestGenericAssign.%DivAssignWith.assoc_type (%DivAssignWith.assoc_type.1adb3a.2) = name_ref Op, %.loc71_6.1 [symbolic = %assoc0 (constants.%assoc0.5d70e7.2)]
// CHECK:STDOUT:     %impl.elem0.loc71_6.1: @TestGenericAssign.%.loc71_6.2 (%.a23) = impl_witness_access constants.%DivAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc71_6.2 (constants.%impl.elem0.b6f)]
// CHECK:STDOUT:     %bound_method.loc71_6.1: <bound method> = bound_method %.loc71_3, %impl.elem0.loc71_6.1
// CHECK:STDOUT:     %specific_impl_fn.loc71_6.1: <specific function> = specific_impl_function %impl.elem0.loc71_6.1, @DivAssignWith.WithSelf.Op(constants.%T.as_type.e04, constants.%DivAssignWith.facet.605) [symbolic = %specific_impl_fn.loc71_6.2 (constants.%specific_impl_fn.c1c)]
// CHECK:STDOUT:     %bound_method.loc71_6.2: <bound method> = bound_method %.loc71_3, %specific_impl_fn.loc71_6.1
// CHECK:STDOUT:     %DivAssignWith.WithSelf.Op.call: init %empty_tuple.type = call %bound_method.loc71_6.2(%.loc71_3, %b.ref)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%T.46d) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.df4
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%T.46d
// CHECK:STDOUT:   %T.as_type.loc63_34.1 => constants.%T.as_type.961
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.413
// CHECK:STDOUT:   %a.param_patt.loc63_32.2 => constants.%a.param_patt.6a5
// CHECK:STDOUT:   %a.patt.loc63_32.2 => constants.%a.patt.cc8
// CHECK:STDOUT:   %b.param_patt.loc63_38.2 => constants.%b.param_patt.491
// CHECK:STDOUT:   %b.patt.loc63_38.2 => constants.%b.patt.d88
// CHECK:STDOUT:   %.loc63_46.2 => constants.%.02f
// CHECK:STDOUT:   %return.param_patt.loc63_46.2 => constants.%return.param_patt.21f
// CHECK:STDOUT:   %return.patt.loc63_43.2 => constants.%return.patt.7a2
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%T.289) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.199
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%T.289
// CHECK:STDOUT:   %T.as_type.loc69_45.1 => constants.%T.as_type.e04
// CHECK:STDOUT:   %ptr.loc69_45.1 => constants.%ptr.4ae
// CHECK:STDOUT:   %pattern_type.loc69_42 => constants.%pattern_type.473
// CHECK:STDOUT:   %a.param_patt.loc69_42.2 => constants.%a.param_patt.387
// CHECK:STDOUT:   %a.patt.loc69_42.2 => constants.%a.patt.1cf
// CHECK:STDOUT:   %pattern_type.loc69_49 => constants.%pattern_type.c71
// CHECK:STDOUT:   %b.param_patt.loc69_49.2 => constants.%b.param_patt.7c9
// CHECK:STDOUT:   %b.patt.loc69_49.2 => constants.%b.patt.b24
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%Div.facet.bd7) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.df4
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%Div.facet.bd7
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
// CHECK:STDOUT:   %DivWith.type.loc65_12.2 => constants.%DivWith.type.c12
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.460
// CHECK:STDOUT:   %DivWith.assoc_type => constants.%DivWith.assoc_type.64f
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.f71
// CHECK:STDOUT:   %DivWith.lookup_impl_witness => constants.%DivWith.impl_witness.e74
// CHECK:STDOUT:   %DivWith.facet => constants.%DivWith.facet.9b8
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type => constants.%DivWith.WithSelf.Op.type.0d1
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.594
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%C.as.DivWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%C.as.DivWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%DivAssign.facet.a01) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.199
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%DivAssign.facet.a01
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
// CHECK:STDOUT:   %DivAssignWith.type.loc71_6.2 => constants.%DivAssignWith.type.44c
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.85d
// CHECK:STDOUT:   %DivAssignWith.assoc_type => constants.%DivAssignWith.assoc_type.3a7
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.489
// CHECK:STDOUT:   %DivAssignWith.lookup_impl_witness => constants.%DivAssignWith.impl_witness.8aa
// CHECK:STDOUT:   %DivAssignWith.facet => constants.%DivAssignWith.facet.5bf
// CHECK:STDOUT:   %DivAssignWith.WithSelf.Op.type => constants.%DivAssignWith.WithSelf.Op.type.5bc
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.1a7
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%C.as.DivAssignWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%C.as.DivAssignWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%Div.facet.f9b) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.df4
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%Div.facet.f9b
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
// CHECK:STDOUT:   %DivWith.type.loc65_12.2 => constants.%DivWith.type.f77
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.3fb
// CHECK:STDOUT:   %DivWith.assoc_type => constants.%DivWith.assoc_type.3ec
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.2fd
// CHECK:STDOUT:   %DivWith.lookup_impl_witness => constants.%DivWith.impl_witness.940
// CHECK:STDOUT:   %DivWith.facet => constants.%DivWith.facet.c6e
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type => constants.%DivWith.WithSelf.Op.type.937
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.551
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%D.as.DivWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%D.as.DivWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%DivAssign.facet.22c) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.199
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%DivAssign.facet.22c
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
// CHECK:STDOUT:   %DivAssignWith.type.loc71_6.2 => constants.%DivAssignWith.type.bbc
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.632
// CHECK:STDOUT:   %DivAssignWith.assoc_type => constants.%DivAssignWith.assoc_type.4e8b
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.871
// CHECK:STDOUT:   %DivAssignWith.lookup_impl_witness => constants.%DivAssignWith.impl_witness.b0e
// CHECK:STDOUT:   %DivAssignWith.facet => constants.%DivAssignWith.facet.8b2
// CHECK:STDOUT:   %DivAssignWith.WithSelf.Op.type => constants.%DivAssignWith.WithSelf.Op.type.87a
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.ccd
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%D.as.DivAssignWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%D.as.DivAssignWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%Div.facet.fbf) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.df4
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%Div.facet.fbf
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
// CHECK:STDOUT:   %DivWith.type.loc65_12.2 => constants.%DivWith.type.890
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.267
// CHECK:STDOUT:   %DivWith.assoc_type => constants.%DivWith.assoc_type.75d
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.b60
// CHECK:STDOUT:   %DivWith.lookup_impl_witness => constants.%DivWith.impl_witness.827
// CHECK:STDOUT:   %DivWith.facet => constants.%DivWith.facet.3bf
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type => constants.%DivWith.WithSelf.Op.type.98b
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.622
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%Int.as.DivWith.impl.Op.38f
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%Int.as.DivWith.impl.Op.specific_fn.e8e
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%DivAssign.facet.dd0) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.199
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%DivAssign.facet.dd0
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
// CHECK:STDOUT:   %DivAssignWith.type.loc71_6.2 => constants.%DivAssignWith.type.3e4
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.fc7
// CHECK:STDOUT:   %DivAssignWith.assoc_type => constants.%DivAssignWith.assoc_type.4b8
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.ff9
// CHECK:STDOUT:   %DivAssignWith.lookup_impl_witness => constants.%DivAssignWith.impl_witness.40a
// CHECK:STDOUT:   %DivAssignWith.facet => constants.%DivAssignWith.facet.bc3
// CHECK:STDOUT:   %DivAssignWith.WithSelf.Op.type => constants.%DivAssignWith.WithSelf.Op.type.23c
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.f6e
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%Int.as.DivAssignWith.impl.Op.2453be.2
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%Int.as.DivAssignWith.impl.Op.specific_fn.3e03fc.1
// CHECK:STDOUT: }
// CHECK:STDOUT:
