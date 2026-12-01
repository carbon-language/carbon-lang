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
// CHECK:STDOUT:   %SubWith.type.2e4: type = facet_type <@SubWith, @SubWith(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.7d3: %SubWith.type.2e4 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %SubWith.assoc_type.300: type = assoc_entity_type @SubWith, @SubWith(%Other) [symbolic]
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type.be3: type = fn_type @SubWith.WithSelf.Op, @SubWith.WithSelf(%Other, %Self.7d3) [symbolic]
// CHECK:STDOUT:   %SubWith.WithSelf.Op.86c: %SubWith.WithSelf.Op.type.be3 = struct_value () [symbolic]
// CHECK:STDOUT:   %SubWith.type.cbd: type = facet_type <@SubWith, @SubWith(%C)> [concrete]
// CHECK:STDOUT:   %SubWith.assoc_type.4d9: type = assoc_entity_type @SubWith, @SubWith(%C) [concrete]
// CHECK:STDOUT:   %assoc1.bcc: %SubWith.assoc_type.4d9 = assoc_entity element1, imports.%Core.import_ref.4ed [concrete]
// CHECK:STDOUT:   %SubWith.impl_witness.f19: <witness> = impl_witness @C.as.SubWith.impl.%SubWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %pattern_type.4a7: type = pattern_type %C [concrete]
// CHECK:STDOUT:   %.79c: Core.Form = init_form %C [concrete]
// CHECK:STDOUT:   %return.param_patt.415: %pattern_type.4a7 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.340: %pattern_type.4a7 = return_slot_pattern %return.param_patt.415, %C [concrete]
// CHECK:STDOUT:   %C.as.SubWith.impl.Op.type: type = fn_type @C.as.SubWith.impl.Op [concrete]
// CHECK:STDOUT:   %C.as.SubWith.impl.Op: %C.as.SubWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubWith.facet.f9a: %SubWith.type.cbd = facet_value %C, (%SubWith.impl_witness.f19) [concrete]
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type.d18: type = fn_type @SubWith.WithSelf.Op, @SubWith.WithSelf(%C, %SubWith.facet.f9a) [concrete]
// CHECK:STDOUT:   %SubAssignWith.type.d6f: type = facet_type <@SubAssignWith, @SubAssignWith(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.ec7: %SubAssignWith.type.d6f = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %SubAssignWith.assoc_type.821: type = assoc_entity_type @SubAssignWith, @SubAssignWith(%Other) [symbolic]
// CHECK:STDOUT:   %SubAssignWith.WithSelf.Op.type.eec: type = fn_type @SubAssignWith.WithSelf.Op, @SubAssignWith.WithSelf(%Other, %Self.ec7) [symbolic]
// CHECK:STDOUT:   %SubAssignWith.WithSelf.Op.ad1: %SubAssignWith.WithSelf.Op.type.eec = struct_value () [symbolic]
// CHECK:STDOUT:   %SubAssignWith.type.ad3: type = facet_type <@SubAssignWith, @SubAssignWith(%C)> [concrete]
// CHECK:STDOUT:   %SubAssignWith.impl_witness.1f4: <witness> = impl_witness @C.as.SubAssignWith.impl.%SubAssignWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %SubAssignWith.assoc_type.4d8: type = assoc_entity_type @SubAssignWith, @SubAssignWith(%C) [concrete]
// CHECK:STDOUT:   %assoc0.42f: %SubAssignWith.assoc_type.4d8 = assoc_entity element0, imports.%Core.import_ref.121 [concrete]
// CHECK:STDOUT:   %C.as.SubAssignWith.impl.Op.type: type = fn_type @C.as.SubAssignWith.impl.Op [concrete]
// CHECK:STDOUT:   %C.as.SubAssignWith.impl.Op: %C.as.SubAssignWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubAssignWith.facet.b92: %SubAssignWith.type.ad3 = facet_value %C, (%SubAssignWith.impl_witness.1f4) [concrete]
// CHECK:STDOUT:   %SubAssignWith.WithSelf.Op.type.2a8: type = fn_type @SubAssignWith.WithSelf.Op, @SubAssignWith.WithSelf(%C, %SubAssignWith.facet.b92) [concrete]
// CHECK:STDOUT:   %a.param_patt.2a5: %pattern_type.4a7 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.a30: %pattern_type.4a7 = wrapper_binding_pattern a, %a.param_patt.2a5 [concrete]
// CHECK:STDOUT:   %b.param_patt.45f: %pattern_type.4a7 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.562: %pattern_type.4a7 = wrapper_binding_pattern b, %b.param_patt.45f [concrete]
// CHECK:STDOUT:   %assoc1.e84: %SubWith.assoc_type.300 = assoc_entity element1, imports.%Core.import_ref.d5d [symbolic]
// CHECK:STDOUT:   %.19e: type = fn_type_with_self_type %SubWith.WithSelf.Op.type.d18, %SubWith.facet.f9a [concrete]
// CHECK:STDOUT:   %ptr.00e: type = ptr_type %C [concrete]
// CHECK:STDOUT:   %pattern_type.842: type = pattern_type %ptr.00e [concrete]
// CHECK:STDOUT:   %a.param_patt.4fa: %pattern_type.842 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.eba: %pattern_type.842 = wrapper_binding_pattern a, %a.param_patt.4fa [concrete]
// CHECK:STDOUT:   %assoc0.7e5: %SubAssignWith.assoc_type.821 = assoc_entity element0, imports.%Core.import_ref.d79 [symbolic]
// CHECK:STDOUT:   %.1f3: type = fn_type_with_self_type %SubAssignWith.WithSelf.Op.type.2a8, %SubAssignWith.facet.b92 [concrete]
// CHECK:STDOUT:   %D: type = class_type @D [concrete]
// CHECK:STDOUT:   %Sub.type: type = facet_type <@Sub> [concrete]
// CHECK:STDOUT:   %SubWith.impl_witness.f30: <witness> = impl_witness @D.as.SubWith.impl.%SubWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %pattern_type.331: type = pattern_type %D [concrete]
// CHECK:STDOUT:   %.84d: Core.Form = init_form %D [concrete]
// CHECK:STDOUT:   %return.param_patt.835: %pattern_type.331 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.5ef: %pattern_type.331 = return_slot_pattern %return.param_patt.835, %D [concrete]
// CHECK:STDOUT:   %D.as.SubWith.impl.Op.type: type = fn_type @D.as.SubWith.impl.Op [concrete]
// CHECK:STDOUT:   %D.as.SubWith.impl.Op: %D.as.SubWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubWith.type.bd8: type = facet_type <@SubWith, @SubWith(%D)> [concrete]
// CHECK:STDOUT:   %SubWith.facet.53c: %SubWith.type.bd8 = facet_value %D, (%SubWith.impl_witness.f30) [concrete]
// CHECK:STDOUT:   %SubWith.assoc_type.12c: type = assoc_entity_type @SubWith, @SubWith(%D) [concrete]
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type.615: type = fn_type @SubWith.WithSelf.Op, @SubWith.WithSelf(%D, %SubWith.facet.53c) [concrete]
// CHECK:STDOUT:   %assoc1.acf: %SubWith.assoc_type.12c = assoc_entity element1, imports.%Core.import_ref.4ed [concrete]
// CHECK:STDOUT:   %SubAssign.type: type = facet_type <@SubAssign> [concrete]
// CHECK:STDOUT:   %SubAssignWith.impl_witness.1c4: <witness> = impl_witness @D.as.SubAssignWith.impl.%SubAssignWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %D.as.SubAssignWith.impl.Op.type: type = fn_type @D.as.SubAssignWith.impl.Op [concrete]
// CHECK:STDOUT:   %D.as.SubAssignWith.impl.Op: %D.as.SubAssignWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubAssignWith.type.364: type = facet_type <@SubAssignWith, @SubAssignWith(%D)> [concrete]
// CHECK:STDOUT:   %SubAssignWith.facet.74a: %SubAssignWith.type.364 = facet_value %D, (%SubAssignWith.impl_witness.1c4) [concrete]
// CHECK:STDOUT:   %SubAssignWith.WithSelf.Op.type.64a: type = fn_type @SubAssignWith.WithSelf.Op, @SubAssignWith.WithSelf(%D, %SubAssignWith.facet.74a) [concrete]
// CHECK:STDOUT:   %SubAssignWith.assoc_type.3bb: type = assoc_entity_type @SubAssignWith, @SubAssignWith(%D) [concrete]
// CHECK:STDOUT:   %assoc0.88a: %SubAssignWith.assoc_type.3bb = assoc_entity element0, imports.%Core.import_ref.121 [concrete]
// CHECK:STDOUT:   %a.param_patt.d0e: %pattern_type.331 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.ec5: %pattern_type.331 = wrapper_binding_pattern a, %a.param_patt.d0e [concrete]
// CHECK:STDOUT:   %b.param_patt.110: %pattern_type.331 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.14c: %pattern_type.331 = wrapper_binding_pattern b, %b.param_patt.110 [concrete]
// CHECK:STDOUT:   %.01e: type = fn_type_with_self_type %SubWith.WithSelf.Op.type.615, %SubWith.facet.53c [concrete]
// CHECK:STDOUT:   %ptr.4a5: type = ptr_type %D [concrete]
// CHECK:STDOUT:   %pattern_type.ceb: type = pattern_type %ptr.4a5 [concrete]
// CHECK:STDOUT:   %a.param_patt.609: %pattern_type.ceb = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.fac: %pattern_type.ceb = wrapper_binding_pattern a, %a.param_patt.609 [concrete]
// CHECK:STDOUT:   %.c7a: type = fn_type_with_self_type %SubAssignWith.WithSelf.Op.type.64a, %SubAssignWith.facet.74a [concrete]
// CHECK:STDOUT:   %pattern_type.f93: type = pattern_type %Sub.type [concrete]
// CHECK:STDOUT:   %T.patt.3af: %pattern_type.f93 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.c56: %Sub.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.00f: type = facet_access_type %T.c56 [symbolic]
// CHECK:STDOUT:   %pattern_type.afb: type = pattern_type %T.as_type.00f [symbolic]
// CHECK:STDOUT:   %a.param_patt.214: %pattern_type.afb = value_param_pattern [symbolic]
// CHECK:STDOUT:   %a.patt.caf: %pattern_type.afb = wrapper_binding_pattern a, %a.param_patt.214 [symbolic]
// CHECK:STDOUT:   %b.param_patt.fa2: %pattern_type.afb = value_param_pattern [symbolic]
// CHECK:STDOUT:   %b.patt.30f: %pattern_type.afb = wrapper_binding_pattern b, %b.param_patt.fa2 [symbolic]
// CHECK:STDOUT:   %.eae: Core.Form = init_form %T.as_type.00f [symbolic]
// CHECK:STDOUT:   %return.param_patt.aaf: %pattern_type.afb = out_param_pattern [symbolic]
// CHECK:STDOUT:   %return.patt.550: %pattern_type.afb = return_slot_pattern %return.param_patt.aaf, %T.as_type.00f [symbolic]
// CHECK:STDOUT:   %SubWith.type.0b27a7.2: type = facet_type <@SubWith, @SubWith(%T.as_type.00f)> [symbolic]
// CHECK:STDOUT:   %SubWith.assoc_type.01827e.2: type = assoc_entity_type @SubWith, @SubWith(%T.as_type.00f) [symbolic]
// CHECK:STDOUT:   %assoc1.4aa925.2: %SubWith.assoc_type.01827e.2 = assoc_entity element1, imports.%Core.import_ref.4ed [symbolic]
// CHECK:STDOUT:   %require_complete.3cd: <witness> = require_complete_type %SubWith.type.0b27a7.2 [symbolic]
// CHECK:STDOUT:   %SubWith.lookup_impl_witness.de3b82.2: <witness> = lookup_impl_witness %T.c56, @SubWith, @SubWith(%T.as_type.00f) [symbolic]
// CHECK:STDOUT:   %SubWith.facet.189: %SubWith.type.0b27a7.2 = facet_value %T.as_type.00f, (%SubWith.lookup_impl_witness.de3b82.2) [symbolic]
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type.a7a: type = fn_type @SubWith.WithSelf.Op, @SubWith.WithSelf(%T.as_type.00f, %SubWith.facet.189) [symbolic]
// CHECK:STDOUT:   %.8e0: type = fn_type_with_self_type %SubWith.WithSelf.Op.type.a7a, %SubWith.facet.189 [symbolic]
// CHECK:STDOUT:   %impl.elem1.d7a: %.8e0 = impl_witness_access %SubWith.lookup_impl_witness.de3b82.2, element1 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.578: <specific function> = specific_impl_function %impl.elem1.d7a, @SubWith.WithSelf.Op(%T.as_type.00f, %SubWith.facet.189) [symbolic]
// CHECK:STDOUT:   %pattern_type.ad6: type = pattern_type %SubAssign.type [concrete]
// CHECK:STDOUT:   %T.patt.c42: %pattern_type.ad6 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.e4e: %SubAssign.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.a68: type = facet_access_type %T.e4e [symbolic]
// CHECK:STDOUT:   %ptr.d64: type = ptr_type %T.as_type.a68 [symbolic]
// CHECK:STDOUT:   %pattern_type.a4a: type = pattern_type %ptr.d64 [symbolic]
// CHECK:STDOUT:   %a.param_patt.2bd: %pattern_type.a4a = value_param_pattern [symbolic]
// CHECK:STDOUT:   %a.patt.9ef: %pattern_type.a4a = wrapper_binding_pattern a, %a.param_patt.2bd [symbolic]
// CHECK:STDOUT:   %pattern_type.ef5: type = pattern_type %T.as_type.a68 [symbolic]
// CHECK:STDOUT:   %b.param_patt.1c1: %pattern_type.ef5 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %b.patt.95c: %pattern_type.ef5 = wrapper_binding_pattern b, %b.param_patt.1c1 [symbolic]
// CHECK:STDOUT:   %SubAssignWith.type.6be1b5.2: type = facet_type <@SubAssignWith, @SubAssignWith(%T.as_type.a68)> [symbolic]
// CHECK:STDOUT:   %SubAssignWith.assoc_type.87631d.2: type = assoc_entity_type @SubAssignWith, @SubAssignWith(%T.as_type.a68) [symbolic]
// CHECK:STDOUT:   %assoc0.06d218.2: %SubAssignWith.assoc_type.87631d.2 = assoc_entity element0, imports.%Core.import_ref.121 [symbolic]
// CHECK:STDOUT:   %require_complete.fd0c1a.2: <witness> = require_complete_type %SubAssignWith.type.6be1b5.2 [symbolic]
// CHECK:STDOUT:   %SubAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.e4e, @SubAssignWith, @SubAssignWith(%T.as_type.a68) [symbolic]
// CHECK:STDOUT:   %SubAssignWith.facet.7ad: %SubAssignWith.type.6be1b5.2 = facet_value %T.as_type.a68, (%SubAssignWith.lookup_impl_witness) [symbolic]
// CHECK:STDOUT:   %SubAssignWith.WithSelf.Op.type.959: type = fn_type @SubAssignWith.WithSelf.Op, @SubAssignWith.WithSelf(%T.as_type.a68, %SubAssignWith.facet.7ad) [symbolic]
// CHECK:STDOUT:   %.09b: type = fn_type_with_self_type %SubAssignWith.WithSelf.Op.type.959, %SubAssignWith.facet.7ad [symbolic]
// CHECK:STDOUT:   %impl.elem0.622: %.09b = impl_witness_access %SubAssignWith.lookup_impl_witness, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.f54: <specific function> = specific_impl_function %impl.elem0.622, @SubAssignWith.WithSelf.Op(%T.as_type.a68, %SubAssignWith.facet.7ad) [symbolic]
// CHECK:STDOUT:   %int_32: Core.IntLiteral = int_value 32 [concrete]
// CHECK:STDOUT:   %N: Core.IntLiteral = symbolic_binding N, 0 [symbolic]
// CHECK:STDOUT:   %Int.d4bbe0.1: type = class_type @Int, @Int(%N) [symbolic]
// CHECK:STDOUT:   %i32: type = class_type @Int, @Int(%int_32) [concrete]
// CHECK:STDOUT:   %pattern_type.d94: type = pattern_type %i32 [concrete]
// CHECK:STDOUT:   %ptr.a17: type = ptr_type %i32 [concrete]
// CHECK:STDOUT:   %pattern_type.7dc: type = pattern_type %ptr.a17 [concrete]
// CHECK:STDOUT:   %i32.builtin: type = int_type signed, %int_32 [concrete]
// CHECK:STDOUT:   %complete_type.f8a: <witness> = complete_type_witness %i32.builtin [concrete]
// CHECK:STDOUT:   %Sub.facet.55b: %Sub.type = facet_value %C, (%SubWith.impl_witness.f19) [concrete]
// CHECK:STDOUT:   %SubAssign.facet.35f: %SubAssign.type = facet_value %C, (%SubAssignWith.impl_witness.1f4) [concrete]
// CHECK:STDOUT:   %Sub.facet.e29: %Sub.type = facet_value %D, (%SubWith.impl_witness.f30) [concrete]
// CHECK:STDOUT:   %SubAssign.facet.193: %SubAssign.type = facet_value %D, (%SubAssignWith.impl_witness.1c4) [concrete]
// CHECK:STDOUT:   %Int.as.SubWith.impl.Op.type.300: type = fn_type @Int.as.SubWith.impl.Op.1, @Int.as.SubWith.impl.be0(%N) [symbolic]
// CHECK:STDOUT:   %Int.as.SubWith.impl.Op.680: %Int.as.SubWith.impl.Op.type.300 = struct_value () [symbolic]
// CHECK:STDOUT:   %ImplicitAs.type.2af437.1: type = facet_type <@ImplicitAs, @ImplicitAs(%Int.d4bbe0.1)> [symbolic]
// CHECK:STDOUT:   %U.4e4: %ImplicitAs.type.2af437.1 = symbolic_binding U, 1 [symbolic]
// CHECK:STDOUT:   %SubWith.type.65f: type = facet_type <@SubWith, @SubWith(%i32)> [concrete]
// CHECK:STDOUT:   %SubWith.impl_witness.6cb: <witness> = impl_witness imports.%SubWith.impl_witness_table.a85, @Int.as.SubWith.impl.be0(%int_32) [concrete]
// CHECK:STDOUT:   %SubWith.assoc_type.9b6: type = assoc_entity_type @SubWith, @SubWith(%i32) [concrete]
// CHECK:STDOUT:   %assoc1.b0c: %SubWith.assoc_type.9b6 = assoc_entity element1, imports.%Core.import_ref.4ed [concrete]
// CHECK:STDOUT:   %complete_type.ec9: <witness> = complete_type_witness %SubWith.type.65f [concrete]
// CHECK:STDOUT:   %Int.as.SubWith.impl.Op.type.8b2: type = fn_type @Int.as.SubWith.impl.Op.1, @Int.as.SubWith.impl.be0(%int_32) [concrete]
// CHECK:STDOUT:   %Int.as.SubWith.impl.Op.499: %Int.as.SubWith.impl.Op.type.8b2 = struct_value () [concrete]
// CHECK:STDOUT:   %Sub.facet.018: %Sub.type = facet_value %i32, (%SubWith.impl_witness.6cb) [concrete]
// CHECK:STDOUT:   %a.param_patt.076: %pattern_type.d94 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.96f: %pattern_type.d94 = wrapper_binding_pattern a, %a.param_patt.076 [concrete]
// CHECK:STDOUT:   %b.param_patt.1a2: %pattern_type.d94 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.3ca: %pattern_type.d94 = wrapper_binding_pattern b, %b.param_patt.1a2 [concrete]
// CHECK:STDOUT:   %.0b3: Core.Form = init_form %i32 [concrete]
// CHECK:STDOUT:   %return.param_patt.299: %pattern_type.d94 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.6fa: %pattern_type.d94 = return_slot_pattern %return.param_patt.299, %i32 [concrete]
// CHECK:STDOUT:   %Int.as.SubAssignWith.impl.Op.type.1ceaf0.1: type = fn_type @Int.as.SubAssignWith.impl.Op.1, @Int.as.SubAssignWith.impl(%N, %U.4e4) [symbolic]
// CHECK:STDOUT:   %Int.as.SubAssignWith.impl.Op.25d18b.1: %Int.as.SubAssignWith.impl.Op.type.1ceaf0.1 = struct_value () [symbolic]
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
// CHECK:STDOUT:   %SubAssignWith.type.00e: type = facet_type <@SubAssignWith, @SubAssignWith(%i32)> [concrete]
// CHECK:STDOUT:   %SubAssignWith.impl_witness.0d2: <witness> = impl_witness imports.%SubAssignWith.impl_witness_table, @Int.as.SubAssignWith.impl(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %SubAssign.facet.cce: %SubAssign.type = facet_value %i32, (%SubAssignWith.impl_witness.0d2) [concrete]
// CHECK:STDOUT:   %a.param_patt.977: %pattern_type.7dc = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.b70: %pattern_type.7dc = wrapper_binding_pattern a, %a.param_patt.977 [concrete]
// CHECK:STDOUT:   %complete_type.77d: <witness> = complete_type_witness %SubWith.type.cbd [concrete]
// CHECK:STDOUT:   %complete_type.a56: <witness> = complete_type_witness %ptr.00e [concrete]
// CHECK:STDOUT:   %complete_type.83c: <witness> = complete_type_witness %SubAssignWith.type.ad3 [concrete]
// CHECK:STDOUT:   %complete_type.9c3: <witness> = complete_type_witness %SubWith.type.bd8 [concrete]
// CHECK:STDOUT:   %complete_type.320: <witness> = complete_type_witness %ptr.4a5 [concrete]
// CHECK:STDOUT:   %complete_type.dce: <witness> = complete_type_witness %SubAssignWith.type.364 [concrete]
// CHECK:STDOUT:   %SubWith.facet.658: %SubWith.type.65f = facet_value %i32, (%SubWith.impl_witness.6cb) [concrete]
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type.518: type = fn_type @SubWith.WithSelf.Op, @SubWith.WithSelf(%i32, %SubWith.facet.658) [concrete]
// CHECK:STDOUT:   %.4c9: type = fn_type_with_self_type %SubWith.WithSelf.Op.type.518, %SubWith.facet.658 [concrete]
// CHECK:STDOUT:   %Int.as.SubWith.impl.Op.specific_fn.38c: <specific function> = specific_function %Int.as.SubWith.impl.Op.499, @Int.as.SubWith.impl.Op.1(%int_32) [concrete]
// CHECK:STDOUT:   %complete_type.1b1: <witness> = complete_type_witness %ptr.a17 [concrete]
// CHECK:STDOUT:   %SubAssignWith.assoc_type.ec0: type = assoc_entity_type @SubAssignWith, @SubAssignWith(%i32) [concrete]
// CHECK:STDOUT:   %assoc0.756: %SubAssignWith.assoc_type.ec0 = assoc_entity element0, imports.%Core.import_ref.121 [concrete]
// CHECK:STDOUT:   %complete_type.c65: <witness> = complete_type_witness %SubAssignWith.type.00e [concrete]
// CHECK:STDOUT:   %SubAssignWith.facet.4ae: %SubAssignWith.type.00e = facet_value %i32, (%SubAssignWith.impl_witness.0d2) [concrete]
// CHECK:STDOUT:   %SubAssignWith.WithSelf.Op.type.8f6: type = fn_type @SubAssignWith.WithSelf.Op, @SubAssignWith.WithSelf(%i32, %SubAssignWith.facet.4ae) [concrete]
// CHECK:STDOUT:   %.3a5: type = fn_type_with_self_type %SubAssignWith.WithSelf.Op.type.8f6, %SubAssignWith.facet.4ae [concrete]
// CHECK:STDOUT:   %Int.as.SubAssignWith.impl.Op.type.d1dc1a.2: type = fn_type @Int.as.SubAssignWith.impl.Op.1, @Int.as.SubAssignWith.impl(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %Int.as.SubAssignWith.impl.Op.38679f.2: %Int.as.SubAssignWith.impl.Op.type.d1dc1a.2 = struct_value () [concrete]
// CHECK:STDOUT:   %Int.as.SubAssignWith.impl.Op.specific_fn.ccf1c6.1: <specific function> = specific_function %Int.as.SubAssignWith.impl.Op.38679f.2, @Int.as.SubAssignWith.impl.Op.1(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core.import_ref.009: @SubWith.WithSelf.%SubWith.assoc_type (%SubWith.assoc_type.300) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @SubWith.WithSelf.%assoc1 (constants.%assoc1.e84)]
// CHECK:STDOUT:   %Core.import_ref.4ed: @SubWith.WithSelf.%SubWith.WithSelf.Op.type (%SubWith.WithSelf.Op.type.be3) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @SubWith.WithSelf.%SubWith.WithSelf.Op (constants.%SubWith.WithSelf.Op.86c)]
// CHECK:STDOUT:   %Core.import_ref.8a9: @SubAssignWith.WithSelf.%SubAssignWith.assoc_type (%SubAssignWith.assoc_type.821) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @SubAssignWith.WithSelf.%assoc0 (constants.%assoc0.7e5)]
// CHECK:STDOUT:   %Core.import_ref.121: @SubAssignWith.WithSelf.%SubAssignWith.WithSelf.Op.type (%SubAssignWith.WithSelf.Op.type.eec) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @SubAssignWith.WithSelf.%SubAssignWith.WithSelf.Op (constants.%SubAssignWith.WithSelf.Op.ad1)]
// CHECK:STDOUT:   %Core.import_ref.d5d = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %Core.import_ref.d79 = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %Core.import_ref.ebd: type = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.SubWith.impl.be0.%Int (constants.%Int.d4bbe0.1)]
// CHECK:STDOUT:   %Core.import_ref.b59: @Int.as.SubWith.impl.be0.%Int.as.SubWith.impl.Op.type (%Int.as.SubWith.impl.Op.type.300) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.SubWith.impl.be0.%Int.as.SubWith.impl.Op (constants.%Int.as.SubWith.impl.Op.680)]
// CHECK:STDOUT:   %SubWith.impl_witness_table.a85 = impl_witness_table (%Core.import_ref.ebd, %Core.import_ref.b59), @Int.as.SubWith.impl.be0 [concrete]
// CHECK:STDOUT:   %Core.import_ref.ee0: @Int.as.SubAssignWith.impl.%Int.as.SubAssignWith.impl.Op.type.2 (%Int.as.SubAssignWith.impl.Op.type.1ceaf0.1) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.SubAssignWith.impl.%Int.as.SubAssignWith.impl.Op.2 (constants.%Int.as.SubAssignWith.impl.Op.25d18b.1)]
// CHECK:STDOUT:   %SubAssignWith.impl_witness_table = impl_witness_table (%Core.import_ref.ee0), @Int.as.SubAssignWith.impl [concrete]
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
// CHECK:STDOUT:   %impl.elem1: %.19e = impl_witness_access constants.%SubWith.impl_witness.f19, element1 [concrete = constants.%C.as.SubWith.impl.Op]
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
// CHECK:STDOUT:   %impl.elem0: %.1f3 = impl_witness_access constants.%SubAssignWith.impl_witness.1f4, element0 [concrete = constants.%C.as.SubAssignWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %.loc36, %impl.elem0
// CHECK:STDOUT:   %C.as.SubAssignWith.impl.Op.call: init %empty_tuple.type = call %bound_method(%.loc36, %b.ref)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestNamedConstraintOp(%a.param: %D, %b.param: %D) -> out %return.param: %D {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.ref: %D = name_ref a, %a
// CHECK:STDOUT:   %b.ref: %D = name_ref b, %b
// CHECK:STDOUT:   %impl.elem1: %.01e = impl_witness_access constants.%SubWith.impl_witness.f30, element1 [concrete = constants.%D.as.SubWith.impl.Op]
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
// CHECK:STDOUT:   %impl.elem0: %.c7a = impl_witness_access constants.%SubAssignWith.impl_witness.1c4, element0 [concrete = constants.%D.as.SubAssignWith.impl.Op]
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
// CHECK:STDOUT:   %SubWith.type.loc65_12.2: type = facet_type <@SubWith, @SubWith(%T.as_type.loc63_34.1)> [symbolic = %SubWith.type.loc65_12.2 (constants.%SubWith.type.0b27a7.2)]
// CHECK:STDOUT:   %require_complete.loc65: <witness> = require_complete_type %SubWith.type.loc65_12.2 [symbolic = %require_complete.loc65 (constants.%require_complete.3cd)]
// CHECK:STDOUT:   %SubWith.assoc_type: type = assoc_entity_type @SubWith, @SubWith(%T.as_type.loc63_34.1) [symbolic = %SubWith.assoc_type (constants.%SubWith.assoc_type.01827e.2)]
// CHECK:STDOUT:   %assoc1: @TestGenericOp.%SubWith.assoc_type (%SubWith.assoc_type.01827e.2) = assoc_entity element1, imports.%Core.import_ref.4ed [symbolic = %assoc1 (constants.%assoc1.4aa925.2)]
// CHECK:STDOUT:   %SubWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc63_19.1, @SubWith, @SubWith(%T.as_type.loc63_34.1) [symbolic = %SubWith.lookup_impl_witness (constants.%SubWith.lookup_impl_witness.de3b82.2)]
// CHECK:STDOUT:   %SubWith.facet: @TestGenericOp.%SubWith.type.loc65_12.2 (%SubWith.type.0b27a7.2) = facet_value %T.as_type.loc63_34.1, (%SubWith.lookup_impl_witness) [symbolic = %SubWith.facet (constants.%SubWith.facet.189)]
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type: type = fn_type @SubWith.WithSelf.Op, @SubWith.WithSelf(%T.as_type.loc63_34.1, %SubWith.facet) [symbolic = %SubWith.WithSelf.Op.type (constants.%SubWith.WithSelf.Op.type.a7a)]
// CHECK:STDOUT:   %.loc65_12.2: type = fn_type_with_self_type %SubWith.WithSelf.Op.type, %SubWith.facet [symbolic = %.loc65_12.2 (constants.%.8e0)]
// CHECK:STDOUT:   %impl.elem1.loc65_12.2: @TestGenericOp.%.loc65_12.2 (%.8e0) = impl_witness_access %SubWith.lookup_impl_witness, element1 [symbolic = %impl.elem1.loc65_12.2 (constants.%impl.elem1.d7a)]
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2: <specific function> = specific_impl_function %impl.elem1.loc65_12.2, @SubWith.WithSelf.Op(%T.as_type.loc63_34.1, %SubWith.facet) [symbolic = %specific_impl_fn.loc65_12.2 (constants.%specific_impl_fn.578)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%a.param: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.00f), %b.param: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.00f)) -> out %return.param: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.00f) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %a.ref: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.00f) = name_ref a, %a
// CHECK:STDOUT:     %b.ref: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.00f) = name_ref b, %b
// CHECK:STDOUT:     %SubWith.type.loc65_12.1: type = facet_type <@SubWith, @SubWith(constants.%T.as_type.00f)> [symbolic = %SubWith.type.loc65_12.2 (constants.%SubWith.type.0b27a7.2)]
// CHECK:STDOUT:     %.loc65_12.1: @TestGenericOp.%SubWith.assoc_type (%SubWith.assoc_type.01827e.2) = specific_constant imports.%Core.import_ref.009, @SubWith.WithSelf(constants.%T.as_type.00f, constants.%Self.7d3) [symbolic = %assoc1 (constants.%assoc1.4aa925.2)]
// CHECK:STDOUT:     %Op.ref: @TestGenericOp.%SubWith.assoc_type (%SubWith.assoc_type.01827e.2) = name_ref Op, %.loc65_12.1 [symbolic = %assoc1 (constants.%assoc1.4aa925.2)]
// CHECK:STDOUT:     %impl.elem1.loc65_12.1: @TestGenericOp.%.loc65_12.2 (%.8e0) = impl_witness_access constants.%SubWith.lookup_impl_witness.de3b82.2, element1 [symbolic = %impl.elem1.loc65_12.2 (constants.%impl.elem1.d7a)]
// CHECK:STDOUT:     %bound_method.loc65_12.1: <bound method> = bound_method %a.ref, %impl.elem1.loc65_12.1
// CHECK:STDOUT:     %specific_impl_fn.loc65_12.1: <specific function> = specific_impl_function %impl.elem1.loc65_12.1, @SubWith.WithSelf.Op(constants.%T.as_type.00f, constants.%SubWith.facet.189) [symbolic = %specific_impl_fn.loc65_12.2 (constants.%specific_impl_fn.578)]
// CHECK:STDOUT:     %bound_method.loc65_12.2: <bound method> = bound_method %a.ref, %specific_impl_fn.loc65_12.1
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %SubWith.WithSelf.Op.call: init @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.00f) to %.loc63_46.1 = call %bound_method.loc65_12.2(%a.ref, %b.ref)
// CHECK:STDOUT:     return %SubWith.WithSelf.Op.call to %return.param
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestGenericAssign(%T.loc69_23.2: %SubAssign.type) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SubAssignWith.type.loc71_6.2: type = facet_type <@SubAssignWith, @SubAssignWith(%T.as_type.loc69_45.1)> [symbolic = %SubAssignWith.type.loc71_6.2 (constants.%SubAssignWith.type.6be1b5.2)]
// CHECK:STDOUT:   %require_complete.loc71: <witness> = require_complete_type %SubAssignWith.type.loc71_6.2 [symbolic = %require_complete.loc71 (constants.%require_complete.fd0c1a.2)]
// CHECK:STDOUT:   %SubAssignWith.assoc_type: type = assoc_entity_type @SubAssignWith, @SubAssignWith(%T.as_type.loc69_45.1) [symbolic = %SubAssignWith.assoc_type (constants.%SubAssignWith.assoc_type.87631d.2)]
// CHECK:STDOUT:   %assoc0: @TestGenericAssign.%SubAssignWith.assoc_type (%SubAssignWith.assoc_type.87631d.2) = assoc_entity element0, imports.%Core.import_ref.121 [symbolic = %assoc0 (constants.%assoc0.06d218.2)]
// CHECK:STDOUT:   %SubAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc69_23.1, @SubAssignWith, @SubAssignWith(%T.as_type.loc69_45.1) [symbolic = %SubAssignWith.lookup_impl_witness (constants.%SubAssignWith.lookup_impl_witness)]
// CHECK:STDOUT:   %SubAssignWith.facet: @TestGenericAssign.%SubAssignWith.type.loc71_6.2 (%SubAssignWith.type.6be1b5.2) = facet_value %T.as_type.loc69_45.1, (%SubAssignWith.lookup_impl_witness) [symbolic = %SubAssignWith.facet (constants.%SubAssignWith.facet.7ad)]
// CHECK:STDOUT:   %SubAssignWith.WithSelf.Op.type: type = fn_type @SubAssignWith.WithSelf.Op, @SubAssignWith.WithSelf(%T.as_type.loc69_45.1, %SubAssignWith.facet) [symbolic = %SubAssignWith.WithSelf.Op.type (constants.%SubAssignWith.WithSelf.Op.type.959)]
// CHECK:STDOUT:   %.loc71_6.2: type = fn_type_with_self_type %SubAssignWith.WithSelf.Op.type, %SubAssignWith.facet [symbolic = %.loc71_6.2 (constants.%.09b)]
// CHECK:STDOUT:   %impl.elem0.loc71_6.2: @TestGenericAssign.%.loc71_6.2 (%.09b) = impl_witness_access %SubAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc71_6.2 (constants.%impl.elem0.622)]
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2: <specific function> = specific_impl_function %impl.elem0.loc71_6.2, @SubAssignWith.WithSelf.Op(%T.as_type.loc69_45.1, %SubAssignWith.facet) [symbolic = %specific_impl_fn.loc71_6.2 (constants.%specific_impl_fn.f54)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%a.param: @TestGenericAssign.%ptr.loc69_45.1 (%ptr.d64), %b.param: @TestGenericAssign.%T.as_type.loc69_45.1 (%T.as_type.a68)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %a.ref: @TestGenericAssign.%ptr.loc69_45.1 (%ptr.d64) = name_ref a, %a
// CHECK:STDOUT:     %.loc71_3: ref @TestGenericAssign.%T.as_type.loc69_45.1 (%T.as_type.a68) = deref %a.ref
// CHECK:STDOUT:     %b.ref: @TestGenericAssign.%T.as_type.loc69_45.1 (%T.as_type.a68) = name_ref b, %b
// CHECK:STDOUT:     %SubAssignWith.type.loc71_6.1: type = facet_type <@SubAssignWith, @SubAssignWith(constants.%T.as_type.a68)> [symbolic = %SubAssignWith.type.loc71_6.2 (constants.%SubAssignWith.type.6be1b5.2)]
// CHECK:STDOUT:     %.loc71_6.1: @TestGenericAssign.%SubAssignWith.assoc_type (%SubAssignWith.assoc_type.87631d.2) = specific_constant imports.%Core.import_ref.8a9, @SubAssignWith.WithSelf(constants.%T.as_type.a68, constants.%Self.ec7) [symbolic = %assoc0 (constants.%assoc0.06d218.2)]
// CHECK:STDOUT:     %Op.ref: @TestGenericAssign.%SubAssignWith.assoc_type (%SubAssignWith.assoc_type.87631d.2) = name_ref Op, %.loc71_6.1 [symbolic = %assoc0 (constants.%assoc0.06d218.2)]
// CHECK:STDOUT:     %impl.elem0.loc71_6.1: @TestGenericAssign.%.loc71_6.2 (%.09b) = impl_witness_access constants.%SubAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc71_6.2 (constants.%impl.elem0.622)]
// CHECK:STDOUT:     %bound_method.loc71_6.1: <bound method> = bound_method %.loc71_3, %impl.elem0.loc71_6.1
// CHECK:STDOUT:     %specific_impl_fn.loc71_6.1: <specific function> = specific_impl_function %impl.elem0.loc71_6.1, @SubAssignWith.WithSelf.Op(constants.%T.as_type.a68, constants.%SubAssignWith.facet.7ad) [symbolic = %specific_impl_fn.loc71_6.2 (constants.%specific_impl_fn.f54)]
// CHECK:STDOUT:     %bound_method.loc71_6.2: <bound method> = bound_method %.loc71_3, %specific_impl_fn.loc71_6.1
// CHECK:STDOUT:     %SubAssignWith.WithSelf.Op.call: init %empty_tuple.type = call %bound_method.loc71_6.2(%.loc71_3, %b.ref)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%T.c56) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.3af
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%T.c56
// CHECK:STDOUT:   %T.as_type.loc63_34.1 => constants.%T.as_type.00f
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.afb
// CHECK:STDOUT:   %a.param_patt.loc63_32.2 => constants.%a.param_patt.214
// CHECK:STDOUT:   %a.patt.loc63_32.2 => constants.%a.patt.caf
// CHECK:STDOUT:   %b.param_patt.loc63_38.2 => constants.%b.param_patt.fa2
// CHECK:STDOUT:   %b.patt.loc63_38.2 => constants.%b.patt.30f
// CHECK:STDOUT:   %.loc63_46.2 => constants.%.eae
// CHECK:STDOUT:   %return.param_patt.loc63_46.2 => constants.%return.param_patt.aaf
// CHECK:STDOUT:   %return.patt.loc63_43.2 => constants.%return.patt.550
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%T.e4e) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.c42
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%T.e4e
// CHECK:STDOUT:   %T.as_type.loc69_45.1 => constants.%T.as_type.a68
// CHECK:STDOUT:   %ptr.loc69_45.1 => constants.%ptr.d64
// CHECK:STDOUT:   %pattern_type.loc69_42 => constants.%pattern_type.a4a
// CHECK:STDOUT:   %a.param_patt.loc69_42.2 => constants.%a.param_patt.2bd
// CHECK:STDOUT:   %a.patt.loc69_42.2 => constants.%a.patt.9ef
// CHECK:STDOUT:   %pattern_type.loc69_49 => constants.%pattern_type.ef5
// CHECK:STDOUT:   %b.param_patt.loc69_49.2 => constants.%b.param_patt.1c1
// CHECK:STDOUT:   %b.patt.loc69_49.2 => constants.%b.patt.95c
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%Sub.facet.55b) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.3af
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%Sub.facet.55b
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
// CHECK:STDOUT:   %SubWith.type.loc65_12.2 => constants.%SubWith.type.cbd
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.77d
// CHECK:STDOUT:   %SubWith.assoc_type => constants.%SubWith.assoc_type.4d9
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.bcc
// CHECK:STDOUT:   %SubWith.lookup_impl_witness => constants.%SubWith.impl_witness.f19
// CHECK:STDOUT:   %SubWith.facet => constants.%SubWith.facet.f9a
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type => constants.%SubWith.WithSelf.Op.type.d18
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.19e
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%C.as.SubWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%C.as.SubWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%SubAssign.facet.35f) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.c42
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%SubAssign.facet.35f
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
// CHECK:STDOUT:   %SubAssignWith.type.loc71_6.2 => constants.%SubAssignWith.type.ad3
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.83c
// CHECK:STDOUT:   %SubAssignWith.assoc_type => constants.%SubAssignWith.assoc_type.4d8
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.42f
// CHECK:STDOUT:   %SubAssignWith.lookup_impl_witness => constants.%SubAssignWith.impl_witness.1f4
// CHECK:STDOUT:   %SubAssignWith.facet => constants.%SubAssignWith.facet.b92
// CHECK:STDOUT:   %SubAssignWith.WithSelf.Op.type => constants.%SubAssignWith.WithSelf.Op.type.2a8
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.1f3
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%C.as.SubAssignWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%C.as.SubAssignWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%Sub.facet.e29) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.3af
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%Sub.facet.e29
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
// CHECK:STDOUT:   %SubWith.type.loc65_12.2 => constants.%SubWith.type.bd8
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.9c3
// CHECK:STDOUT:   %SubWith.assoc_type => constants.%SubWith.assoc_type.12c
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.acf
// CHECK:STDOUT:   %SubWith.lookup_impl_witness => constants.%SubWith.impl_witness.f30
// CHECK:STDOUT:   %SubWith.facet => constants.%SubWith.facet.53c
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type => constants.%SubWith.WithSelf.Op.type.615
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.01e
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%D.as.SubWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%D.as.SubWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%SubAssign.facet.193) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.c42
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%SubAssign.facet.193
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
// CHECK:STDOUT:   %SubAssignWith.type.loc71_6.2 => constants.%SubAssignWith.type.364
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.dce
// CHECK:STDOUT:   %SubAssignWith.assoc_type => constants.%SubAssignWith.assoc_type.3bb
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.88a
// CHECK:STDOUT:   %SubAssignWith.lookup_impl_witness => constants.%SubAssignWith.impl_witness.1c4
// CHECK:STDOUT:   %SubAssignWith.facet => constants.%SubAssignWith.facet.74a
// CHECK:STDOUT:   %SubAssignWith.WithSelf.Op.type => constants.%SubAssignWith.WithSelf.Op.type.64a
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.c7a
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%D.as.SubAssignWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%D.as.SubAssignWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%Sub.facet.018) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.3af
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%Sub.facet.018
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
// CHECK:STDOUT:   %SubWith.type.loc65_12.2 => constants.%SubWith.type.65f
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.ec9
// CHECK:STDOUT:   %SubWith.assoc_type => constants.%SubWith.assoc_type.9b6
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.b0c
// CHECK:STDOUT:   %SubWith.lookup_impl_witness => constants.%SubWith.impl_witness.6cb
// CHECK:STDOUT:   %SubWith.facet => constants.%SubWith.facet.658
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type => constants.%SubWith.WithSelf.Op.type.518
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.4c9
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%Int.as.SubWith.impl.Op.499
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%Int.as.SubWith.impl.Op.specific_fn.38c
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%SubAssign.facet.cce) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.c42
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%SubAssign.facet.cce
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
// CHECK:STDOUT:   %SubAssignWith.type.loc71_6.2 => constants.%SubAssignWith.type.00e
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.c65
// CHECK:STDOUT:   %SubAssignWith.assoc_type => constants.%SubAssignWith.assoc_type.ec0
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.756
// CHECK:STDOUT:   %SubAssignWith.lookup_impl_witness => constants.%SubAssignWith.impl_witness.0d2
// CHECK:STDOUT:   %SubAssignWith.facet => constants.%SubAssignWith.facet.4ae
// CHECK:STDOUT:   %SubAssignWith.WithSelf.Op.type => constants.%SubAssignWith.WithSelf.Op.type.8f6
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.3a5
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%Int.as.SubAssignWith.impl.Op.38679f.2
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%Int.as.SubAssignWith.impl.Op.specific_fn.ccf1c6.1
// CHECK:STDOUT: }
// CHECK:STDOUT:
