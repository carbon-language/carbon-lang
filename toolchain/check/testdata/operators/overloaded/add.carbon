// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/full.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/operators/overloaded/add.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/operators/overloaded/add.carbon

// This file was generated from binary_op.carbon.tmpl. Run make_tests.sh to regenerate.

package User;

class C {};

impl C as Core.AddWith(C) where .Result = C {
  fn Op(unused self: C, unused other: C) -> C {
    return {};
  }
}
impl C as Core.AddAssignWith(C) {
  fn Op(unused ref self: C, unused other: C) {}
}

fn TestOp(a: C, b: C) -> C {
  //@dump-sem-ir-begin
  return a + b;
  //@dump-sem-ir-end
}

fn TestAssign(a: C*, b: C) {
  //@dump-sem-ir-begin
  *a += b;
  //@dump-sem-ir-end
}

class D {};

impl D as Core.Add {
  fn Op(unused self: D, unused other: D) -> D {
    return {};
  }
}
impl D as Core.AddAssign {
  fn Op(unused ref self: D, unused other: D) {}
}

fn TestNamedConstraintOp(a: D, b: D) -> D {
  //@dump-sem-ir-begin
  return a + b;
  //@dump-sem-ir-end
}

fn TestNamedConstraintAssign(a: D*, b: D) {
  //@dump-sem-ir-begin
  *a += b;
  //@dump-sem-ir-end
}

fn TestGenericOp[T: Core.Add](a: T, b: T) -> T {
  //@dump-sem-ir-begin
  return a + b;
  //@dump-sem-ir-end
}

fn TestGenericAssign[T: Core.AddAssign](a: T*, b: T) {
  //@dump-sem-ir-begin
  *a += b;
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

// CHECK:STDOUT: --- add.carbon = $add
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %C: type = class_type @C [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %complete_type.357: <witness> = complete_type_witness %empty_struct_type [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %Other: type = symbolic_binding Other, 0 [symbolic]
// CHECK:STDOUT:   %AddWith.type.d0e: type = facet_type <@AddWith, @AddWith(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.8c5: %AddWith.type.d0e = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %AddWith.assoc_type.1d5: type = assoc_entity_type @AddWith, @AddWith(%Other) [symbolic]
// CHECK:STDOUT:   %assoc1.c2e: %AddWith.assoc_type.1d5 = assoc_entity element1, imports.%Core.Op.de3 [symbolic]
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type.bc6: type = fn_type @AddWith.WithSelf.Op, @AddWith.WithSelf(%Other, %Self.8c5) [symbolic]
// CHECK:STDOUT:   %AddWith.WithSelf.Op.de3: %AddWith.WithSelf.Op.type.bc6 = struct_value () [symbolic]
// CHECK:STDOUT:   %AddWith.type.c8f: type = facet_type <@AddWith, @AddWith(%C)> [concrete]
// CHECK:STDOUT:   %AddWith.assoc_type.d7a: type = assoc_entity_type @AddWith, @AddWith(%C) [concrete]
// CHECK:STDOUT:   %assoc1.799: %AddWith.assoc_type.d7a = assoc_entity element1, imports.%Core.Op.de3 [concrete]
// CHECK:STDOUT:   %AddWith.impl_witness.42d: <witness> = impl_witness @C.as.AddWith.impl.%AddWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %pattern_type.4a7: type = pattern_type %C [concrete]
// CHECK:STDOUT:   %.79c3: Core.Form = init_form %C [concrete]
// CHECK:STDOUT:   %return.param_patt.415: %pattern_type.4a7 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.340: %pattern_type.4a7 = return_slot_pattern %return.param_patt.415, %C [concrete]
// CHECK:STDOUT:   %C.as.AddWith.impl.Op.type: type = fn_type @C.as.AddWith.impl.Op [concrete]
// CHECK:STDOUT:   %C.as.AddWith.impl.Op: %C.as.AddWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %AddWith.facet.b5b: %AddWith.type.c8f = facet_value %C, (%AddWith.impl_witness.42d) [concrete]
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type.129: type = fn_type @AddWith.WithSelf.Op, @AddWith.WithSelf(%C, %AddWith.facet.b5b) [concrete]
// CHECK:STDOUT:   %AddAssignWith.type.1c0: type = facet_type <@AddAssignWith, @AddAssignWith(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.4a1: %AddAssignWith.type.1c0 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %AddAssignWith.assoc_type.084: type = assoc_entity_type @AddAssignWith, @AddAssignWith(%Other) [symbolic]
// CHECK:STDOUT:   %assoc0.f27: %AddAssignWith.assoc_type.084 = assoc_entity element0, imports.%Core.Op.ed9 [symbolic]
// CHECK:STDOUT:   %AddAssignWith.WithSelf.Op.type.894: type = fn_type @AddAssignWith.WithSelf.Op, @AddAssignWith.WithSelf(%Other, %Self.4a1) [symbolic]
// CHECK:STDOUT:   %AddAssignWith.WithSelf.Op.325: %AddAssignWith.WithSelf.Op.type.894 = struct_value () [symbolic]
// CHECK:STDOUT:   %AddAssignWith.type.243: type = facet_type <@AddAssignWith, @AddAssignWith(%C)> [concrete]
// CHECK:STDOUT:   %AddAssignWith.impl_witness.51b: <witness> = impl_witness @C.as.AddAssignWith.impl.%AddAssignWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %AddAssignWith.assoc_type.a0e: type = assoc_entity_type @AddAssignWith, @AddAssignWith(%C) [concrete]
// CHECK:STDOUT:   %assoc0.261: %AddAssignWith.assoc_type.a0e = assoc_entity element0, imports.%Core.Op.ed9 [concrete]
// CHECK:STDOUT:   %C.as.AddAssignWith.impl.Op.type: type = fn_type @C.as.AddAssignWith.impl.Op [concrete]
// CHECK:STDOUT:   %C.as.AddAssignWith.impl.Op: %C.as.AddAssignWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %AddAssignWith.facet.0be: %AddAssignWith.type.243 = facet_value %C, (%AddAssignWith.impl_witness.51b) [concrete]
// CHECK:STDOUT:   %AddAssignWith.WithSelf.Op.type.12e: type = fn_type @AddAssignWith.WithSelf.Op, @AddAssignWith.WithSelf(%C, %AddAssignWith.facet.0be) [concrete]
// CHECK:STDOUT:   %a.param_patt.2a5: %pattern_type.4a7 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.a30: %pattern_type.4a7 = wrapper_binding_pattern a, %a.param_patt.2a5 [concrete]
// CHECK:STDOUT:   %b.param_patt.45f: %pattern_type.4a7 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.562: %pattern_type.4a7 = wrapper_binding_pattern b, %b.param_patt.45f [concrete]
// CHECK:STDOUT:   %.736: type = fn_type_with_self_type %AddWith.WithSelf.Op.type.129, %AddWith.facet.b5b [concrete]
// CHECK:STDOUT:   %ptr.00e: type = ptr_type %C [concrete]
// CHECK:STDOUT:   %pattern_type.842: type = pattern_type %ptr.00e [concrete]
// CHECK:STDOUT:   %a.param_patt.4fa: %pattern_type.842 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.eba: %pattern_type.842 = wrapper_binding_pattern a, %a.param_patt.4fa [concrete]
// CHECK:STDOUT:   %.bdd: type = fn_type_with_self_type %AddAssignWith.WithSelf.Op.type.12e, %AddAssignWith.facet.0be [concrete]
// CHECK:STDOUT:   %D: type = class_type @D [concrete]
// CHECK:STDOUT:   %Add.type: type = facet_type <@Add> [concrete]
// CHECK:STDOUT:   %AddWith.impl_witness.dda: <witness> = impl_witness @D.as.AddWith.impl.%AddWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %pattern_type.331: type = pattern_type %D [concrete]
// CHECK:STDOUT:   %.84d: Core.Form = init_form %D [concrete]
// CHECK:STDOUT:   %return.param_patt.835: %pattern_type.331 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.5ef: %pattern_type.331 = return_slot_pattern %return.param_patt.835, %D [concrete]
// CHECK:STDOUT:   %D.as.AddWith.impl.Op.type: type = fn_type @D.as.AddWith.impl.Op [concrete]
// CHECK:STDOUT:   %D.as.AddWith.impl.Op: %D.as.AddWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %AddWith.type.ca0: type = facet_type <@AddWith, @AddWith(%D)> [concrete]
// CHECK:STDOUT:   %AddWith.facet.cd5: %AddWith.type.ca0 = facet_value %D, (%AddWith.impl_witness.dda) [concrete]
// CHECK:STDOUT:   %AddWith.assoc_type.805: type = assoc_entity_type @AddWith, @AddWith(%D) [concrete]
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type.397: type = fn_type @AddWith.WithSelf.Op, @AddWith.WithSelf(%D, %AddWith.facet.cd5) [concrete]
// CHECK:STDOUT:   %assoc1.aee: %AddWith.assoc_type.805 = assoc_entity element1, imports.%Core.Op.de3 [concrete]
// CHECK:STDOUT:   %AddAssign.type: type = facet_type <@AddAssign> [concrete]
// CHECK:STDOUT:   %AddAssignWith.impl_witness.4c3: <witness> = impl_witness @D.as.AddAssignWith.impl.%AddAssignWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %D.as.AddAssignWith.impl.Op.type: type = fn_type @D.as.AddAssignWith.impl.Op [concrete]
// CHECK:STDOUT:   %D.as.AddAssignWith.impl.Op: %D.as.AddAssignWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %AddAssignWith.type.fba: type = facet_type <@AddAssignWith, @AddAssignWith(%D)> [concrete]
// CHECK:STDOUT:   %AddAssignWith.facet.98d: %AddAssignWith.type.fba = facet_value %D, (%AddAssignWith.impl_witness.4c3) [concrete]
// CHECK:STDOUT:   %AddAssignWith.WithSelf.Op.type.99c: type = fn_type @AddAssignWith.WithSelf.Op, @AddAssignWith.WithSelf(%D, %AddAssignWith.facet.98d) [concrete]
// CHECK:STDOUT:   %AddAssignWith.assoc_type.fe5: type = assoc_entity_type @AddAssignWith, @AddAssignWith(%D) [concrete]
// CHECK:STDOUT:   %assoc0.6ab: %AddAssignWith.assoc_type.fe5 = assoc_entity element0, imports.%Core.Op.ed9 [concrete]
// CHECK:STDOUT:   %a.param_patt.d0e: %pattern_type.331 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.ec5: %pattern_type.331 = wrapper_binding_pattern a, %a.param_patt.d0e [concrete]
// CHECK:STDOUT:   %b.param_patt.110: %pattern_type.331 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.14c: %pattern_type.331 = wrapper_binding_pattern b, %b.param_patt.110 [concrete]
// CHECK:STDOUT:   %.7a7: type = fn_type_with_self_type %AddWith.WithSelf.Op.type.397, %AddWith.facet.cd5 [concrete]
// CHECK:STDOUT:   %ptr.4a5: type = ptr_type %D [concrete]
// CHECK:STDOUT:   %pattern_type.ceb: type = pattern_type %ptr.4a5 [concrete]
// CHECK:STDOUT:   %a.param_patt.609: %pattern_type.ceb = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.fac: %pattern_type.ceb = wrapper_binding_pattern a, %a.param_patt.609 [concrete]
// CHECK:STDOUT:   %.325: type = fn_type_with_self_type %AddAssignWith.WithSelf.Op.type.99c, %AddAssignWith.facet.98d [concrete]
// CHECK:STDOUT:   %pattern_type.d87: type = pattern_type %Add.type [concrete]
// CHECK:STDOUT:   %T.patt.c7f: %pattern_type.d87 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.c9b: %Add.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.dfd: type = facet_access_type %T.c9b [symbolic]
// CHECK:STDOUT:   %pattern_type.b97: type = pattern_type %T.as_type.dfd [symbolic]
// CHECK:STDOUT:   %a.param_patt.089: %pattern_type.b97 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %a.patt.8b6: %pattern_type.b97 = wrapper_binding_pattern a, %a.param_patt.089 [symbolic]
// CHECK:STDOUT:   %b.param_patt.aae: %pattern_type.b97 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %b.patt.af8: %pattern_type.b97 = wrapper_binding_pattern b, %b.param_patt.aae [symbolic]
// CHECK:STDOUT:   %.a12: Core.Form = init_form %T.as_type.dfd [symbolic]
// CHECK:STDOUT:   %return.param_patt.af4: %pattern_type.b97 = out_param_pattern [symbolic]
// CHECK:STDOUT:   %return.patt.8a1: %pattern_type.b97 = return_slot_pattern %return.param_patt.af4, %T.as_type.dfd [symbolic]
// CHECK:STDOUT:   %AddWith.type.994e27.2: type = facet_type <@AddWith, @AddWith(%T.as_type.dfd)> [symbolic]
// CHECK:STDOUT:   %AddWith.assoc_type.f27033.2: type = assoc_entity_type @AddWith, @AddWith(%T.as_type.dfd) [symbolic]
// CHECK:STDOUT:   %assoc1.8ee6cc.2: %AddWith.assoc_type.f27033.2 = assoc_entity element1, imports.%Core.Op.de3 [symbolic]
// CHECK:STDOUT:   %require_complete.d1b: <witness> = require_complete_type %AddWith.type.994e27.2 [symbolic]
// CHECK:STDOUT:   %AddWith.lookup_impl_witness.e89: <witness> = lookup_impl_witness %T.c9b, @AddWith, @AddWith(%T.as_type.dfd) [symbolic]
// CHECK:STDOUT:   %AddWith.facet.be0: %AddWith.type.994e27.2 = facet_value %T.as_type.dfd, (%AddWith.lookup_impl_witness.e89) [symbolic]
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type.f63: type = fn_type @AddWith.WithSelf.Op, @AddWith.WithSelf(%T.as_type.dfd, %AddWith.facet.be0) [symbolic]
// CHECK:STDOUT:   %.d95: type = fn_type_with_self_type %AddWith.WithSelf.Op.type.f63, %AddWith.facet.be0 [symbolic]
// CHECK:STDOUT:   %impl.elem1.184: %.d95 = impl_witness_access %AddWith.lookup_impl_witness.e89, element1 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.77d: <specific function> = specific_impl_function %impl.elem1.184, @AddWith.WithSelf.Op(%T.as_type.dfd, %AddWith.facet.be0) [symbolic]
// CHECK:STDOUT:   %pattern_type.8d8: type = pattern_type %AddAssign.type [concrete]
// CHECK:STDOUT:   %T.patt.997: %pattern_type.8d8 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.4ba: %AddAssign.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.b00: type = facet_access_type %T.4ba [symbolic]
// CHECK:STDOUT:   %ptr.513: type = ptr_type %T.as_type.b00 [symbolic]
// CHECK:STDOUT:   %pattern_type.663: type = pattern_type %ptr.513 [symbolic]
// CHECK:STDOUT:   %a.param_patt.278: %pattern_type.663 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %a.patt.c66: %pattern_type.663 = wrapper_binding_pattern a, %a.param_patt.278 [symbolic]
// CHECK:STDOUT:   %pattern_type.640: type = pattern_type %T.as_type.b00 [symbolic]
// CHECK:STDOUT:   %b.param_patt.dfd: %pattern_type.640 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %b.patt.c0e: %pattern_type.640 = wrapper_binding_pattern b, %b.param_patt.dfd [symbolic]
// CHECK:STDOUT:   %AddAssignWith.type.2c3ee6.2: type = facet_type <@AddAssignWith, @AddAssignWith(%T.as_type.b00)> [symbolic]
// CHECK:STDOUT:   %AddAssignWith.assoc_type.9b397d.2: type = assoc_entity_type @AddAssignWith, @AddAssignWith(%T.as_type.b00) [symbolic]
// CHECK:STDOUT:   %assoc0.2553a3.2: %AddAssignWith.assoc_type.9b397d.2 = assoc_entity element0, imports.%Core.Op.ed9 [symbolic]
// CHECK:STDOUT:   %require_complete.1e13b7.2: <witness> = require_complete_type %AddAssignWith.type.2c3ee6.2 [symbolic]
// CHECK:STDOUT:   %AddAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.4ba, @AddAssignWith, @AddAssignWith(%T.as_type.b00) [symbolic]
// CHECK:STDOUT:   %AddAssignWith.facet.079: %AddAssignWith.type.2c3ee6.2 = facet_value %T.as_type.b00, (%AddAssignWith.lookup_impl_witness) [symbolic]
// CHECK:STDOUT:   %AddAssignWith.WithSelf.Op.type.84a: type = fn_type @AddAssignWith.WithSelf.Op, @AddAssignWith.WithSelf(%T.as_type.b00, %AddAssignWith.facet.079) [symbolic]
// CHECK:STDOUT:   %.46e: type = fn_type_with_self_type %AddAssignWith.WithSelf.Op.type.84a, %AddAssignWith.facet.079 [symbolic]
// CHECK:STDOUT:   %impl.elem0.ee1: %.46e = impl_witness_access %AddAssignWith.lookup_impl_witness, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.d73: <specific function> = specific_impl_function %impl.elem0.ee1, @AddAssignWith.WithSelf.Op(%T.as_type.b00, %AddAssignWith.facet.079) [symbolic]
// CHECK:STDOUT:   %int_32: Core.IntLiteral = int_value 32 [concrete]
// CHECK:STDOUT:   %N: Core.IntLiteral = symbolic_binding N, 0 [symbolic]
// CHECK:STDOUT:   %Int.d4bbe0.1: type = class_type @Int, @Int(%N) [symbolic]
// CHECK:STDOUT:   %i32: type = class_type @Int, @Int(%int_32) [concrete]
// CHECK:STDOUT:   %pattern_type.d94: type = pattern_type %i32 [concrete]
// CHECK:STDOUT:   %ptr.a17: type = ptr_type %i32 [concrete]
// CHECK:STDOUT:   %pattern_type.7dc: type = pattern_type %ptr.a17 [concrete]
// CHECK:STDOUT:   %i32.builtin: type = int_type signed, %int_32 [concrete]
// CHECK:STDOUT:   %complete_type.f8a: <witness> = complete_type_witness %i32.builtin [concrete]
// CHECK:STDOUT:   %Add.facet.ced: %Add.type = facet_value %C, (%AddWith.impl_witness.42d) [concrete]
// CHECK:STDOUT:   %AddAssign.facet.93b: %AddAssign.type = facet_value %C, (%AddAssignWith.impl_witness.51b) [concrete]
// CHECK:STDOUT:   %Add.facet.e8c: %Add.type = facet_value %D, (%AddWith.impl_witness.dda) [concrete]
// CHECK:STDOUT:   %AddAssign.facet.1f6: %AddAssign.type = facet_value %D, (%AddAssignWith.impl_witness.4c3) [concrete]
// CHECK:STDOUT:   %Int.as.AddWith.impl.Op.type.18f: type = fn_type @Int.as.AddWith.impl.Op.1, @Int.as.AddWith.impl.d06(%N) [symbolic]
// CHECK:STDOUT:   %Int.as.AddWith.impl.Op.a8b: %Int.as.AddWith.impl.Op.type.18f = struct_value () [symbolic]
// CHECK:STDOUT:   %ImplicitAs.type.588eac.1: type = facet_type <@ImplicitAs, @ImplicitAs(%Int.d4bbe0.1)> [symbolic]
// CHECK:STDOUT:   %U.198: %ImplicitAs.type.588eac.1 = symbolic_binding U, 1 [symbolic]
// CHECK:STDOUT:   %AddWith.type.973: type = facet_type <@AddWith, @AddWith(%i32)> [concrete]
// CHECK:STDOUT:   %AddWith.impl_witness.4e1: <witness> = impl_witness imports.%AddWith.impl_witness_table.5d5, @Int.as.AddWith.impl.d06(%int_32) [concrete]
// CHECK:STDOUT:   %AddWith.assoc_type.ddd: type = assoc_entity_type @AddWith, @AddWith(%i32) [concrete]
// CHECK:STDOUT:   %assoc1.d24: %AddWith.assoc_type.ddd = assoc_entity element1, imports.%Core.Op.de3 [concrete]
// CHECK:STDOUT:   %complete_type.291: <witness> = complete_type_witness %AddWith.type.973 [concrete]
// CHECK:STDOUT:   %Int.as.AddWith.impl.Op.type.fe1: type = fn_type @Int.as.AddWith.impl.Op.1, @Int.as.AddWith.impl.d06(%int_32) [concrete]
// CHECK:STDOUT:   %Int.as.AddWith.impl.Op.522: %Int.as.AddWith.impl.Op.type.fe1 = struct_value () [concrete]
// CHECK:STDOUT:   %Add.facet.15f: %Add.type = facet_value %i32, (%AddWith.impl_witness.4e1) [concrete]
// CHECK:STDOUT:   %a.param_patt.076: %pattern_type.d94 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.96f: %pattern_type.d94 = wrapper_binding_pattern a, %a.param_patt.076 [concrete]
// CHECK:STDOUT:   %b.param_patt.1a2: %pattern_type.d94 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.3ca: %pattern_type.d94 = wrapper_binding_pattern b, %b.param_patt.1a2 [concrete]
// CHECK:STDOUT:   %.0b3: Core.Form = init_form %i32 [concrete]
// CHECK:STDOUT:   %return.param_patt.299: %pattern_type.d94 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.6fa: %pattern_type.d94 = return_slot_pattern %return.param_patt.299, %i32 [concrete]
// CHECK:STDOUT:   %Int.as.AddAssignWith.impl.Op.type.20b849.1: type = fn_type @Int.as.AddAssignWith.impl.Op.1, @Int.as.AddAssignWith.impl(%N, %U.198) [symbolic]
// CHECK:STDOUT:   %Int.as.AddAssignWith.impl.Op.4c3203.1: %Int.as.AddAssignWith.impl.Op.type.20b849.1 = struct_value () [symbolic]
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
// CHECK:STDOUT:   %AddAssignWith.type.3fa: type = facet_type <@AddAssignWith, @AddAssignWith(%i32)> [concrete]
// CHECK:STDOUT:   %AddAssignWith.impl_witness.64d: <witness> = impl_witness imports.%AddAssignWith.impl_witness_table, @Int.as.AddAssignWith.impl(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %AddAssign.facet.011: %AddAssign.type = facet_value %i32, (%AddAssignWith.impl_witness.64d) [concrete]
// CHECK:STDOUT:   %a.param_patt.977: %pattern_type.7dc = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.b70: %pattern_type.7dc = wrapper_binding_pattern a, %a.param_patt.977 [concrete]
// CHECK:STDOUT:   %complete_type.32b: <witness> = complete_type_witness %AddWith.type.c8f [concrete]
// CHECK:STDOUT:   %complete_type.a56: <witness> = complete_type_witness %ptr.00e [concrete]
// CHECK:STDOUT:   %complete_type.ca3: <witness> = complete_type_witness %AddAssignWith.type.243 [concrete]
// CHECK:STDOUT:   %complete_type.3f8: <witness> = complete_type_witness %AddWith.type.ca0 [concrete]
// CHECK:STDOUT:   %complete_type.320: <witness> = complete_type_witness %ptr.4a5 [concrete]
// CHECK:STDOUT:   %complete_type.63d: <witness> = complete_type_witness %AddAssignWith.type.fba [concrete]
// CHECK:STDOUT:   %AddWith.facet.94e: %AddWith.type.973 = facet_value %i32, (%AddWith.impl_witness.4e1) [concrete]
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type.d41: type = fn_type @AddWith.WithSelf.Op, @AddWith.WithSelf(%i32, %AddWith.facet.94e) [concrete]
// CHECK:STDOUT:   %.2f6: type = fn_type_with_self_type %AddWith.WithSelf.Op.type.d41, %AddWith.facet.94e [concrete]
// CHECK:STDOUT:   %Int.as.AddWith.impl.Op.specific_fn.bc5: <specific function> = specific_function %Int.as.AddWith.impl.Op.522, @Int.as.AddWith.impl.Op.1(%int_32) [concrete]
// CHECK:STDOUT:   %complete_type.1b1: <witness> = complete_type_witness %ptr.a17 [concrete]
// CHECK:STDOUT:   %AddAssignWith.assoc_type.144: type = assoc_entity_type @AddAssignWith, @AddAssignWith(%i32) [concrete]
// CHECK:STDOUT:   %assoc0.179: %AddAssignWith.assoc_type.144 = assoc_entity element0, imports.%Core.Op.ed9 [concrete]
// CHECK:STDOUT:   %complete_type.4f9: <witness> = complete_type_witness %AddAssignWith.type.3fa [concrete]
// CHECK:STDOUT:   %AddAssignWith.facet.b63: %AddAssignWith.type.3fa = facet_value %i32, (%AddAssignWith.impl_witness.64d) [concrete]
// CHECK:STDOUT:   %AddAssignWith.WithSelf.Op.type.8a5: type = fn_type @AddAssignWith.WithSelf.Op, @AddAssignWith.WithSelf(%i32, %AddAssignWith.facet.b63) [concrete]
// CHECK:STDOUT:   %.582: type = fn_type_with_self_type %AddAssignWith.WithSelf.Op.type.8a5, %AddAssignWith.facet.b63 [concrete]
// CHECK:STDOUT:   %Int.as.AddAssignWith.impl.Op.type.813fd7.2: type = fn_type @Int.as.AddAssignWith.impl.Op.1, @Int.as.AddAssignWith.impl(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %Int.as.AddAssignWith.impl.Op.edccf0.2: %Int.as.AddAssignWith.impl.Op.type.813fd7.2 = struct_value () [concrete]
// CHECK:STDOUT:   %Int.as.AddAssignWith.impl.Op.specific_fn.499877.1: <specific function> = specific_function %Int.as.AddAssignWith.impl.Op.edccf0.2, @Int.as.AddAssignWith.impl.Op.1(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core.import_ref.aae: @AddWith.WithSelf.%AddWith.assoc_type (%AddWith.assoc_type.1d5) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @AddWith.WithSelf.%assoc1 (constants.%assoc1.c2e)]
// CHECK:STDOUT:   %Core.Op.de3: @AddWith.WithSelf.%AddWith.WithSelf.Op.type (%AddWith.WithSelf.Op.type.bc6) = import_ref Core//prelude/operators/arithmetic, Op, loaded [symbolic = @AddWith.WithSelf.%AddWith.WithSelf.Op (constants.%AddWith.WithSelf.Op.de3)]
// CHECK:STDOUT:   %Core.import_ref.d2d: @AddAssignWith.WithSelf.%AddAssignWith.assoc_type (%AddAssignWith.assoc_type.084) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @AddAssignWith.WithSelf.%assoc0 (constants.%assoc0.f27)]
// CHECK:STDOUT:   %Core.Op.ed9: @AddAssignWith.WithSelf.%AddAssignWith.WithSelf.Op.type (%AddAssignWith.WithSelf.Op.type.894) = import_ref Core//prelude/operators/arithmetic, Op, loaded [symbolic = @AddAssignWith.WithSelf.%AddAssignWith.WithSelf.Op (constants.%AddAssignWith.WithSelf.Op.325)]
// CHECK:STDOUT:   %Core.import_ref.ebd: type = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.AddWith.impl.d06.%Int (constants.%Int.d4bbe0.1)]
// CHECK:STDOUT:   %Core.import_ref.d06: @Int.as.AddWith.impl.d06.%Int.as.AddWith.impl.Op.type (%Int.as.AddWith.impl.Op.type.18f) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.AddWith.impl.d06.%Int.as.AddWith.impl.Op (constants.%Int.as.AddWith.impl.Op.a8b)]
// CHECK:STDOUT:   %AddWith.impl_witness_table.5d5 = impl_witness_table (%Core.import_ref.ebd, %Core.import_ref.d06), @Int.as.AddWith.impl.d06 [concrete]
// CHECK:STDOUT:   %Core.import_ref.c8f: @Int.as.AddAssignWith.impl.%Int.as.AddAssignWith.impl.Op.type.2 (%Int.as.AddAssignWith.impl.Op.type.20b849.1) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.AddAssignWith.impl.%Int.as.AddAssignWith.impl.Op.2 (constants.%Int.as.AddAssignWith.impl.Op.4c3203.1)]
// CHECK:STDOUT:   %AddAssignWith.impl_witness_table = impl_witness_table (%Core.import_ref.c8f), @Int.as.AddAssignWith.impl [concrete]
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
// CHECK:STDOUT:   %impl.elem1: %.736 = impl_witness_access constants.%AddWith.impl_witness.42d, element1 [concrete = constants.%C.as.AddWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %a.ref, %impl.elem1
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %C.as.AddWith.impl.Op.call: init %C to %.loc28_26.1 = call %bound_method(%a.ref, %b.ref)
// CHECK:STDOUT:   return %C.as.AddWith.impl.Op.call to %return.param
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestAssign(%a.param: %ptr.00e, %b.param: %C) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.ref: %ptr.00e = name_ref a, %a
// CHECK:STDOUT:   %.loc36: ref %C = deref %a.ref
// CHECK:STDOUT:   %b.ref: %C = name_ref b, %b
// CHECK:STDOUT:   %impl.elem0: %.bdd = impl_witness_access constants.%AddAssignWith.impl_witness.51b, element0 [concrete = constants.%C.as.AddAssignWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %.loc36, %impl.elem0
// CHECK:STDOUT:   %C.as.AddAssignWith.impl.Op.call: init %empty_tuple.type = call %bound_method(%.loc36, %b.ref)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestNamedConstraintOp(%a.param: %D, %b.param: %D) -> out %return.param: %D {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.ref: %D = name_ref a, %a
// CHECK:STDOUT:   %b.ref: %D = name_ref b, %b
// CHECK:STDOUT:   %impl.elem1: %.7a7 = impl_witness_access constants.%AddWith.impl_witness.dda, element1 [concrete = constants.%D.as.AddWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %a.ref, %impl.elem1
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %D.as.AddWith.impl.Op.call: init %D to %.loc51_41.1 = call %bound_method(%a.ref, %b.ref)
// CHECK:STDOUT:   return %D.as.AddWith.impl.Op.call to %return.param
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestNamedConstraintAssign(%a.param: %ptr.4a5, %b.param: %D) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.ref: %ptr.4a5 = name_ref a, %a
// CHECK:STDOUT:   %.loc59: ref %D = deref %a.ref
// CHECK:STDOUT:   %b.ref: %D = name_ref b, %b
// CHECK:STDOUT:   %impl.elem0: %.325 = impl_witness_access constants.%AddAssignWith.impl_witness.4c3, element0 [concrete = constants.%D.as.AddAssignWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %.loc59, %impl.elem0
// CHECK:STDOUT:   %D.as.AddAssignWith.impl.Op.call: init %empty_tuple.type = call %bound_method(%.loc59, %b.ref)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestGenericOp(%T.loc63_19.2: %Add.type) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %AddWith.type.loc65_12.2: type = facet_type <@AddWith, @AddWith(%T.as_type.loc63_34.1)> [symbolic = %AddWith.type.loc65_12.2 (constants.%AddWith.type.994e27.2)]
// CHECK:STDOUT:   %require_complete.loc65: <witness> = require_complete_type %AddWith.type.loc65_12.2 [symbolic = %require_complete.loc65 (constants.%require_complete.d1b)]
// CHECK:STDOUT:   %AddWith.assoc_type: type = assoc_entity_type @AddWith, @AddWith(%T.as_type.loc63_34.1) [symbolic = %AddWith.assoc_type (constants.%AddWith.assoc_type.f27033.2)]
// CHECK:STDOUT:   %assoc1: @TestGenericOp.%AddWith.assoc_type (%AddWith.assoc_type.f27033.2) = assoc_entity element1, imports.%Core.Op.de3 [symbolic = %assoc1 (constants.%assoc1.8ee6cc.2)]
// CHECK:STDOUT:   %AddWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc63_19.1, @AddWith, @AddWith(%T.as_type.loc63_34.1) [symbolic = %AddWith.lookup_impl_witness (constants.%AddWith.lookup_impl_witness.e89)]
// CHECK:STDOUT:   %AddWith.facet: @TestGenericOp.%AddWith.type.loc65_12.2 (%AddWith.type.994e27.2) = facet_value %T.as_type.loc63_34.1, (%AddWith.lookup_impl_witness) [symbolic = %AddWith.facet (constants.%AddWith.facet.be0)]
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type: type = fn_type @AddWith.WithSelf.Op, @AddWith.WithSelf(%T.as_type.loc63_34.1, %AddWith.facet) [symbolic = %AddWith.WithSelf.Op.type (constants.%AddWith.WithSelf.Op.type.f63)]
// CHECK:STDOUT:   %.loc65_12.2: type = fn_type_with_self_type %AddWith.WithSelf.Op.type, %AddWith.facet [symbolic = %.loc65_12.2 (constants.%.d95)]
// CHECK:STDOUT:   %impl.elem1.loc65_12.2: @TestGenericOp.%.loc65_12.2 (%.d95) = impl_witness_access %AddWith.lookup_impl_witness, element1 [symbolic = %impl.elem1.loc65_12.2 (constants.%impl.elem1.184)]
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2: <specific function> = specific_impl_function %impl.elem1.loc65_12.2, @AddWith.WithSelf.Op(%T.as_type.loc63_34.1, %AddWith.facet) [symbolic = %specific_impl_fn.loc65_12.2 (constants.%specific_impl_fn.77d)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%a.param: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.dfd), %b.param: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.dfd)) -> out %return.param: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.dfd) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %a.ref: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.dfd) = name_ref a, %a
// CHECK:STDOUT:     %b.ref: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.dfd) = name_ref b, %b
// CHECK:STDOUT:     %AddWith.type.loc65_12.1: type = facet_type <@AddWith, @AddWith(constants.%T.as_type.dfd)> [symbolic = %AddWith.type.loc65_12.2 (constants.%AddWith.type.994e27.2)]
// CHECK:STDOUT:     %.loc65_12.1: @TestGenericOp.%AddWith.assoc_type (%AddWith.assoc_type.f27033.2) = specific_constant imports.%Core.import_ref.aae, @AddWith.WithSelf(constants.%T.as_type.dfd, constants.%Self.8c5) [symbolic = %assoc1 (constants.%assoc1.8ee6cc.2)]
// CHECK:STDOUT:     %Op.ref: @TestGenericOp.%AddWith.assoc_type (%AddWith.assoc_type.f27033.2) = name_ref Op, %.loc65_12.1 [symbolic = %assoc1 (constants.%assoc1.8ee6cc.2)]
// CHECK:STDOUT:     %impl.elem1.loc65_12.1: @TestGenericOp.%.loc65_12.2 (%.d95) = impl_witness_access constants.%AddWith.lookup_impl_witness.e89, element1 [symbolic = %impl.elem1.loc65_12.2 (constants.%impl.elem1.184)]
// CHECK:STDOUT:     %bound_method.loc65_12.1: <bound method> = bound_method %a.ref, %impl.elem1.loc65_12.1
// CHECK:STDOUT:     %specific_impl_fn.loc65_12.1: <specific function> = specific_impl_function %impl.elem1.loc65_12.1, @AddWith.WithSelf.Op(constants.%T.as_type.dfd, constants.%AddWith.facet.be0) [symbolic = %specific_impl_fn.loc65_12.2 (constants.%specific_impl_fn.77d)]
// CHECK:STDOUT:     %bound_method.loc65_12.2: <bound method> = bound_method %a.ref, %specific_impl_fn.loc65_12.1
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %AddWith.WithSelf.Op.call: init @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.dfd) to %.loc63_46.1 = call %bound_method.loc65_12.2(%a.ref, %b.ref)
// CHECK:STDOUT:     return %AddWith.WithSelf.Op.call to %return.param
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestGenericAssign(%T.loc69_23.2: %AddAssign.type) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %AddAssignWith.type.loc71_6.2: type = facet_type <@AddAssignWith, @AddAssignWith(%T.as_type.loc69_45.1)> [symbolic = %AddAssignWith.type.loc71_6.2 (constants.%AddAssignWith.type.2c3ee6.2)]
// CHECK:STDOUT:   %require_complete.loc71: <witness> = require_complete_type %AddAssignWith.type.loc71_6.2 [symbolic = %require_complete.loc71 (constants.%require_complete.1e13b7.2)]
// CHECK:STDOUT:   %AddAssignWith.assoc_type: type = assoc_entity_type @AddAssignWith, @AddAssignWith(%T.as_type.loc69_45.1) [symbolic = %AddAssignWith.assoc_type (constants.%AddAssignWith.assoc_type.9b397d.2)]
// CHECK:STDOUT:   %assoc0: @TestGenericAssign.%AddAssignWith.assoc_type (%AddAssignWith.assoc_type.9b397d.2) = assoc_entity element0, imports.%Core.Op.ed9 [symbolic = %assoc0 (constants.%assoc0.2553a3.2)]
// CHECK:STDOUT:   %AddAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc69_23.1, @AddAssignWith, @AddAssignWith(%T.as_type.loc69_45.1) [symbolic = %AddAssignWith.lookup_impl_witness (constants.%AddAssignWith.lookup_impl_witness)]
// CHECK:STDOUT:   %AddAssignWith.facet: @TestGenericAssign.%AddAssignWith.type.loc71_6.2 (%AddAssignWith.type.2c3ee6.2) = facet_value %T.as_type.loc69_45.1, (%AddAssignWith.lookup_impl_witness) [symbolic = %AddAssignWith.facet (constants.%AddAssignWith.facet.079)]
// CHECK:STDOUT:   %AddAssignWith.WithSelf.Op.type: type = fn_type @AddAssignWith.WithSelf.Op, @AddAssignWith.WithSelf(%T.as_type.loc69_45.1, %AddAssignWith.facet) [symbolic = %AddAssignWith.WithSelf.Op.type (constants.%AddAssignWith.WithSelf.Op.type.84a)]
// CHECK:STDOUT:   %.loc71_6.2: type = fn_type_with_self_type %AddAssignWith.WithSelf.Op.type, %AddAssignWith.facet [symbolic = %.loc71_6.2 (constants.%.46e)]
// CHECK:STDOUT:   %impl.elem0.loc71_6.2: @TestGenericAssign.%.loc71_6.2 (%.46e) = impl_witness_access %AddAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc71_6.2 (constants.%impl.elem0.ee1)]
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2: <specific function> = specific_impl_function %impl.elem0.loc71_6.2, @AddAssignWith.WithSelf.Op(%T.as_type.loc69_45.1, %AddAssignWith.facet) [symbolic = %specific_impl_fn.loc71_6.2 (constants.%specific_impl_fn.d73)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%a.param: @TestGenericAssign.%ptr.loc69_45.1 (%ptr.513), %b.param: @TestGenericAssign.%T.as_type.loc69_45.1 (%T.as_type.b00)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %a.ref: @TestGenericAssign.%ptr.loc69_45.1 (%ptr.513) = name_ref a, %a
// CHECK:STDOUT:     %.loc71_3: ref @TestGenericAssign.%T.as_type.loc69_45.1 (%T.as_type.b00) = deref %a.ref
// CHECK:STDOUT:     %b.ref: @TestGenericAssign.%T.as_type.loc69_45.1 (%T.as_type.b00) = name_ref b, %b
// CHECK:STDOUT:     %AddAssignWith.type.loc71_6.1: type = facet_type <@AddAssignWith, @AddAssignWith(constants.%T.as_type.b00)> [symbolic = %AddAssignWith.type.loc71_6.2 (constants.%AddAssignWith.type.2c3ee6.2)]
// CHECK:STDOUT:     %.loc71_6.1: @TestGenericAssign.%AddAssignWith.assoc_type (%AddAssignWith.assoc_type.9b397d.2) = specific_constant imports.%Core.import_ref.d2d, @AddAssignWith.WithSelf(constants.%T.as_type.b00, constants.%Self.4a1) [symbolic = %assoc0 (constants.%assoc0.2553a3.2)]
// CHECK:STDOUT:     %Op.ref: @TestGenericAssign.%AddAssignWith.assoc_type (%AddAssignWith.assoc_type.9b397d.2) = name_ref Op, %.loc71_6.1 [symbolic = %assoc0 (constants.%assoc0.2553a3.2)]
// CHECK:STDOUT:     %impl.elem0.loc71_6.1: @TestGenericAssign.%.loc71_6.2 (%.46e) = impl_witness_access constants.%AddAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc71_6.2 (constants.%impl.elem0.ee1)]
// CHECK:STDOUT:     %bound_method.loc71_6.1: <bound method> = bound_method %.loc71_3, %impl.elem0.loc71_6.1
// CHECK:STDOUT:     %specific_impl_fn.loc71_6.1: <specific function> = specific_impl_function %impl.elem0.loc71_6.1, @AddAssignWith.WithSelf.Op(constants.%T.as_type.b00, constants.%AddAssignWith.facet.079) [symbolic = %specific_impl_fn.loc71_6.2 (constants.%specific_impl_fn.d73)]
// CHECK:STDOUT:     %bound_method.loc71_6.2: <bound method> = bound_method %.loc71_3, %specific_impl_fn.loc71_6.1
// CHECK:STDOUT:     %AddAssignWith.WithSelf.Op.call: init %empty_tuple.type = call %bound_method.loc71_6.2(%.loc71_3, %b.ref)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%T.c9b) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.c7f
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%T.c9b
// CHECK:STDOUT:   %T.as_type.loc63_34.1 => constants.%T.as_type.dfd
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.b97
// CHECK:STDOUT:   %a.param_patt.loc63_32.2 => constants.%a.param_patt.089
// CHECK:STDOUT:   %a.patt.loc63_32.2 => constants.%a.patt.8b6
// CHECK:STDOUT:   %b.param_patt.loc63_38.2 => constants.%b.param_patt.aae
// CHECK:STDOUT:   %b.patt.loc63_38.2 => constants.%b.patt.af8
// CHECK:STDOUT:   %.loc63_46.2 => constants.%.a12
// CHECK:STDOUT:   %return.param_patt.loc63_46.2 => constants.%return.param_patt.af4
// CHECK:STDOUT:   %return.patt.loc63_43.2 => constants.%return.patt.8a1
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%T.4ba) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.997
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%T.4ba
// CHECK:STDOUT:   %T.as_type.loc69_45.1 => constants.%T.as_type.b00
// CHECK:STDOUT:   %ptr.loc69_45.1 => constants.%ptr.513
// CHECK:STDOUT:   %pattern_type.loc69_42 => constants.%pattern_type.663
// CHECK:STDOUT:   %a.param_patt.loc69_42.2 => constants.%a.param_patt.278
// CHECK:STDOUT:   %a.patt.loc69_42.2 => constants.%a.patt.c66
// CHECK:STDOUT:   %pattern_type.loc69_49 => constants.%pattern_type.640
// CHECK:STDOUT:   %b.param_patt.loc69_49.2 => constants.%b.param_patt.dfd
// CHECK:STDOUT:   %b.patt.loc69_49.2 => constants.%b.patt.c0e
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%Add.facet.ced) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.c7f
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%Add.facet.ced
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
// CHECK:STDOUT:   %AddWith.type.loc65_12.2 => constants.%AddWith.type.c8f
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.32b
// CHECK:STDOUT:   %AddWith.assoc_type => constants.%AddWith.assoc_type.d7a
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.799
// CHECK:STDOUT:   %AddWith.lookup_impl_witness => constants.%AddWith.impl_witness.42d
// CHECK:STDOUT:   %AddWith.facet => constants.%AddWith.facet.b5b
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type => constants.%AddWith.WithSelf.Op.type.129
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.736
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%C.as.AddWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%C.as.AddWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%AddAssign.facet.93b) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.997
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%AddAssign.facet.93b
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
// CHECK:STDOUT:   %AddAssignWith.type.loc71_6.2 => constants.%AddAssignWith.type.243
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.ca3
// CHECK:STDOUT:   %AddAssignWith.assoc_type => constants.%AddAssignWith.assoc_type.a0e
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.261
// CHECK:STDOUT:   %AddAssignWith.lookup_impl_witness => constants.%AddAssignWith.impl_witness.51b
// CHECK:STDOUT:   %AddAssignWith.facet => constants.%AddAssignWith.facet.0be
// CHECK:STDOUT:   %AddAssignWith.WithSelf.Op.type => constants.%AddAssignWith.WithSelf.Op.type.12e
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.bdd
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%C.as.AddAssignWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%C.as.AddAssignWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%Add.facet.e8c) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.c7f
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%Add.facet.e8c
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
// CHECK:STDOUT:   %AddWith.type.loc65_12.2 => constants.%AddWith.type.ca0
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.3f8
// CHECK:STDOUT:   %AddWith.assoc_type => constants.%AddWith.assoc_type.805
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.aee
// CHECK:STDOUT:   %AddWith.lookup_impl_witness => constants.%AddWith.impl_witness.dda
// CHECK:STDOUT:   %AddWith.facet => constants.%AddWith.facet.cd5
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type => constants.%AddWith.WithSelf.Op.type.397
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.7a7
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%D.as.AddWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%D.as.AddWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%AddAssign.facet.1f6) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.997
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%AddAssign.facet.1f6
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
// CHECK:STDOUT:   %AddAssignWith.type.loc71_6.2 => constants.%AddAssignWith.type.fba
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.63d
// CHECK:STDOUT:   %AddAssignWith.assoc_type => constants.%AddAssignWith.assoc_type.fe5
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.6ab
// CHECK:STDOUT:   %AddAssignWith.lookup_impl_witness => constants.%AddAssignWith.impl_witness.4c3
// CHECK:STDOUT:   %AddAssignWith.facet => constants.%AddAssignWith.facet.98d
// CHECK:STDOUT:   %AddAssignWith.WithSelf.Op.type => constants.%AddAssignWith.WithSelf.Op.type.99c
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.325
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%D.as.AddAssignWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%D.as.AddAssignWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%Add.facet.15f) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.c7f
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%Add.facet.15f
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
// CHECK:STDOUT:   %AddWith.type.loc65_12.2 => constants.%AddWith.type.973
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.291
// CHECK:STDOUT:   %AddWith.assoc_type => constants.%AddWith.assoc_type.ddd
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.d24
// CHECK:STDOUT:   %AddWith.lookup_impl_witness => constants.%AddWith.impl_witness.4e1
// CHECK:STDOUT:   %AddWith.facet => constants.%AddWith.facet.94e
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type => constants.%AddWith.WithSelf.Op.type.d41
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.2f6
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%Int.as.AddWith.impl.Op.522
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%Int.as.AddWith.impl.Op.specific_fn.bc5
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%AddAssign.facet.011) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.997
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%AddAssign.facet.011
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
// CHECK:STDOUT:   %AddAssignWith.type.loc71_6.2 => constants.%AddAssignWith.type.3fa
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.4f9
// CHECK:STDOUT:   %AddAssignWith.assoc_type => constants.%AddAssignWith.assoc_type.144
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.179
// CHECK:STDOUT:   %AddAssignWith.lookup_impl_witness => constants.%AddAssignWith.impl_witness.64d
// CHECK:STDOUT:   %AddAssignWith.facet => constants.%AddAssignWith.facet.b63
// CHECK:STDOUT:   %AddAssignWith.WithSelf.Op.type => constants.%AddAssignWith.WithSelf.Op.type.8a5
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.582
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%Int.as.AddAssignWith.impl.Op.edccf0.2
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%Int.as.AddAssignWith.impl.Op.specific_fn.499877.1
// CHECK:STDOUT: }
// CHECK:STDOUT:
