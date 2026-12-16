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
// CHECK:STDOUT:   %ModWith.type.bd0: type = facet_type <@ModWith, @ModWith(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.fad: %ModWith.type.bd0 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %ModWith.assoc_type.1f1: type = assoc_entity_type @ModWith, @ModWith(%Other) [symbolic]
// CHECK:STDOUT:   %assoc1.f23: %ModWith.assoc_type.1f1 = assoc_entity element1, imports.%Core.Op.4c9 [symbolic]
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type.4f4: type = fn_type @ModWith.WithSelf.Op, @ModWith.WithSelf(%Other, %Self.fad) [symbolic]
// CHECK:STDOUT:   %ModWith.WithSelf.Op.86b: %ModWith.WithSelf.Op.type.4f4 = struct_value () [symbolic]
// CHECK:STDOUT:   %ModWith.type.f23: type = facet_type <@ModWith, @ModWith(%C)> [concrete]
// CHECK:STDOUT:   %ModWith.assoc_type.828: type = assoc_entity_type @ModWith, @ModWith(%C) [concrete]
// CHECK:STDOUT:   %assoc1.c26: %ModWith.assoc_type.828 = assoc_entity element1, imports.%Core.Op.4c9 [concrete]
// CHECK:STDOUT:   %ModWith.impl_witness.19e: <witness> = impl_witness @C.as.ModWith.impl.%ModWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %pattern_type.4a7: type = pattern_type %C [concrete]
// CHECK:STDOUT:   %.79c3: Core.Form = init_form %C [concrete]
// CHECK:STDOUT:   %return.param_patt.415: %pattern_type.4a7 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.340: %pattern_type.4a7 = return_slot_pattern %return.param_patt.415, %C [concrete]
// CHECK:STDOUT:   %C.as.ModWith.impl.Op.type: type = fn_type @C.as.ModWith.impl.Op [concrete]
// CHECK:STDOUT:   %C.as.ModWith.impl.Op: %C.as.ModWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %ModWith.facet.982: %ModWith.type.f23 = facet_value %C, (%ModWith.impl_witness.19e) [concrete]
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type.4cc: type = fn_type @ModWith.WithSelf.Op, @ModWith.WithSelf(%C, %ModWith.facet.982) [concrete]
// CHECK:STDOUT:   %ModAssignWith.type.1dc: type = facet_type <@ModAssignWith, @ModAssignWith(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.5ee: %ModAssignWith.type.1dc = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %ModAssignWith.assoc_type.01d: type = assoc_entity_type @ModAssignWith, @ModAssignWith(%Other) [symbolic]
// CHECK:STDOUT:   %assoc0.886: %ModAssignWith.assoc_type.01d = assoc_entity element0, imports.%Core.Op.cf0 [symbolic]
// CHECK:STDOUT:   %ModAssignWith.WithSelf.Op.type.ea9: type = fn_type @ModAssignWith.WithSelf.Op, @ModAssignWith.WithSelf(%Other, %Self.5ee) [symbolic]
// CHECK:STDOUT:   %ModAssignWith.WithSelf.Op.cb3: %ModAssignWith.WithSelf.Op.type.ea9 = struct_value () [symbolic]
// CHECK:STDOUT:   %ModAssignWith.type.84a: type = facet_type <@ModAssignWith, @ModAssignWith(%C)> [concrete]
// CHECK:STDOUT:   %ModAssignWith.impl_witness.b40: <witness> = impl_witness @C.as.ModAssignWith.impl.%ModAssignWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %ModAssignWith.assoc_type.183: type = assoc_entity_type @ModAssignWith, @ModAssignWith(%C) [concrete]
// CHECK:STDOUT:   %assoc0.a0b: %ModAssignWith.assoc_type.183 = assoc_entity element0, imports.%Core.Op.cf0 [concrete]
// CHECK:STDOUT:   %C.as.ModAssignWith.impl.Op.type: type = fn_type @C.as.ModAssignWith.impl.Op [concrete]
// CHECK:STDOUT:   %C.as.ModAssignWith.impl.Op: %C.as.ModAssignWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %ModAssignWith.facet.9c9: %ModAssignWith.type.84a = facet_value %C, (%ModAssignWith.impl_witness.b40) [concrete]
// CHECK:STDOUT:   %ModAssignWith.WithSelf.Op.type.e56: type = fn_type @ModAssignWith.WithSelf.Op, @ModAssignWith.WithSelf(%C, %ModAssignWith.facet.9c9) [concrete]
// CHECK:STDOUT:   %a.param_patt.2a5: %pattern_type.4a7 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.a30: %pattern_type.4a7 = wrapper_binding_pattern a, %a.param_patt.2a5 [concrete]
// CHECK:STDOUT:   %b.param_patt.45f: %pattern_type.4a7 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.562: %pattern_type.4a7 = wrapper_binding_pattern b, %b.param_patt.45f [concrete]
// CHECK:STDOUT:   %.d79: type = fn_type_with_self_type %ModWith.WithSelf.Op.type.4cc, %ModWith.facet.982 [concrete]
// CHECK:STDOUT:   %ptr.00e: type = ptr_type %C [concrete]
// CHECK:STDOUT:   %pattern_type.842: type = pattern_type %ptr.00e [concrete]
// CHECK:STDOUT:   %a.param_patt.4fa: %pattern_type.842 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.eba: %pattern_type.842 = wrapper_binding_pattern a, %a.param_patt.4fa [concrete]
// CHECK:STDOUT:   %.c19: type = fn_type_with_self_type %ModAssignWith.WithSelf.Op.type.e56, %ModAssignWith.facet.9c9 [concrete]
// CHECK:STDOUT:   %D: type = class_type @D [concrete]
// CHECK:STDOUT:   %Mod.type: type = facet_type <@Mod> [concrete]
// CHECK:STDOUT:   %ModWith.impl_witness.72d: <witness> = impl_witness @D.as.ModWith.impl.%ModWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %pattern_type.331: type = pattern_type %D [concrete]
// CHECK:STDOUT:   %.84d: Core.Form = init_form %D [concrete]
// CHECK:STDOUT:   %return.param_patt.835: %pattern_type.331 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.5ef: %pattern_type.331 = return_slot_pattern %return.param_patt.835, %D [concrete]
// CHECK:STDOUT:   %D.as.ModWith.impl.Op.type: type = fn_type @D.as.ModWith.impl.Op [concrete]
// CHECK:STDOUT:   %D.as.ModWith.impl.Op: %D.as.ModWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %ModWith.type.7e0: type = facet_type <@ModWith, @ModWith(%D)> [concrete]
// CHECK:STDOUT:   %ModWith.facet.239: %ModWith.type.7e0 = facet_value %D, (%ModWith.impl_witness.72d) [concrete]
// CHECK:STDOUT:   %ModWith.assoc_type.53e: type = assoc_entity_type @ModWith, @ModWith(%D) [concrete]
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type.4e4: type = fn_type @ModWith.WithSelf.Op, @ModWith.WithSelf(%D, %ModWith.facet.239) [concrete]
// CHECK:STDOUT:   %assoc1.d39: %ModWith.assoc_type.53e = assoc_entity element1, imports.%Core.Op.4c9 [concrete]
// CHECK:STDOUT:   %ModAssign.type: type = facet_type <@ModAssign> [concrete]
// CHECK:STDOUT:   %ModAssignWith.impl_witness.8a1: <witness> = impl_witness @D.as.ModAssignWith.impl.%ModAssignWith.impl_witness_table [concrete]
// CHECK:STDOUT:   %D.as.ModAssignWith.impl.Op.type: type = fn_type @D.as.ModAssignWith.impl.Op [concrete]
// CHECK:STDOUT:   %D.as.ModAssignWith.impl.Op: %D.as.ModAssignWith.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %ModAssignWith.type.314: type = facet_type <@ModAssignWith, @ModAssignWith(%D)> [concrete]
// CHECK:STDOUT:   %ModAssignWith.facet.1f0: %ModAssignWith.type.314 = facet_value %D, (%ModAssignWith.impl_witness.8a1) [concrete]
// CHECK:STDOUT:   %ModAssignWith.WithSelf.Op.type.e58: type = fn_type @ModAssignWith.WithSelf.Op, @ModAssignWith.WithSelf(%D, %ModAssignWith.facet.1f0) [concrete]
// CHECK:STDOUT:   %ModAssignWith.assoc_type.d05: type = assoc_entity_type @ModAssignWith, @ModAssignWith(%D) [concrete]
// CHECK:STDOUT:   %assoc0.a65: %ModAssignWith.assoc_type.d05 = assoc_entity element0, imports.%Core.Op.cf0 [concrete]
// CHECK:STDOUT:   %a.param_patt.d0e: %pattern_type.331 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.ec5: %pattern_type.331 = wrapper_binding_pattern a, %a.param_patt.d0e [concrete]
// CHECK:STDOUT:   %b.param_patt.110: %pattern_type.331 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.14c: %pattern_type.331 = wrapper_binding_pattern b, %b.param_patt.110 [concrete]
// CHECK:STDOUT:   %.55a: type = fn_type_with_self_type %ModWith.WithSelf.Op.type.4e4, %ModWith.facet.239 [concrete]
// CHECK:STDOUT:   %ptr.4a5: type = ptr_type %D [concrete]
// CHECK:STDOUT:   %pattern_type.ceb: type = pattern_type %ptr.4a5 [concrete]
// CHECK:STDOUT:   %a.param_patt.609: %pattern_type.ceb = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.fac: %pattern_type.ceb = wrapper_binding_pattern a, %a.param_patt.609 [concrete]
// CHECK:STDOUT:   %.3c0f: type = fn_type_with_self_type %ModAssignWith.WithSelf.Op.type.e58, %ModAssignWith.facet.1f0 [concrete]
// CHECK:STDOUT:   %pattern_type.e0d: type = pattern_type %Mod.type [concrete]
// CHECK:STDOUT:   %T.patt.ab5: %pattern_type.e0d = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.2e1: %Mod.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.93a: type = facet_access_type %T.2e1 [symbolic]
// CHECK:STDOUT:   %pattern_type.d04: type = pattern_type %T.as_type.93a [symbolic]
// CHECK:STDOUT:   %a.param_patt.627: %pattern_type.d04 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %a.patt.806: %pattern_type.d04 = wrapper_binding_pattern a, %a.param_patt.627 [symbolic]
// CHECK:STDOUT:   %b.param_patt.0e9: %pattern_type.d04 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %b.patt.e2a: %pattern_type.d04 = wrapper_binding_pattern b, %b.param_patt.0e9 [symbolic]
// CHECK:STDOUT:   %.0fe: Core.Form = init_form %T.as_type.93a [symbolic]
// CHECK:STDOUT:   %return.param_patt.34f: %pattern_type.d04 = out_param_pattern [symbolic]
// CHECK:STDOUT:   %return.patt.caa: %pattern_type.d04 = return_slot_pattern %return.param_patt.34f, %T.as_type.93a [symbolic]
// CHECK:STDOUT:   %ModWith.type.6225c7.2: type = facet_type <@ModWith, @ModWith(%T.as_type.93a)> [symbolic]
// CHECK:STDOUT:   %ModWith.assoc_type.11f90c.2: type = assoc_entity_type @ModWith, @ModWith(%T.as_type.93a) [symbolic]
// CHECK:STDOUT:   %assoc1.4067f0.2: %ModWith.assoc_type.11f90c.2 = assoc_entity element1, imports.%Core.Op.4c9 [symbolic]
// CHECK:STDOUT:   %require_complete.e79: <witness> = require_complete_type %ModWith.type.6225c7.2 [symbolic]
// CHECK:STDOUT:   %ModWith.lookup_impl_witness.6bd: <witness> = lookup_impl_witness %T.2e1, @ModWith, @ModWith(%T.as_type.93a) [symbolic]
// CHECK:STDOUT:   %ModWith.facet.fad: %ModWith.type.6225c7.2 = facet_value %T.as_type.93a, (%ModWith.lookup_impl_witness.6bd) [symbolic]
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type.5dc: type = fn_type @ModWith.WithSelf.Op, @ModWith.WithSelf(%T.as_type.93a, %ModWith.facet.fad) [symbolic]
// CHECK:STDOUT:   %.d45: type = fn_type_with_self_type %ModWith.WithSelf.Op.type.5dc, %ModWith.facet.fad [symbolic]
// CHECK:STDOUT:   %impl.elem1.70d: %.d45 = impl_witness_access %ModWith.lookup_impl_witness.6bd, element1 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.a31: <specific function> = specific_impl_function %impl.elem1.70d, @ModWith.WithSelf.Op(%T.as_type.93a, %ModWith.facet.fad) [symbolic]
// CHECK:STDOUT:   %pattern_type.260: type = pattern_type %ModAssign.type [concrete]
// CHECK:STDOUT:   %T.patt.09b: %pattern_type.260 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.29f: %ModAssign.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.22e: type = facet_access_type %T.29f [symbolic]
// CHECK:STDOUT:   %ptr.313: type = ptr_type %T.as_type.22e [symbolic]
// CHECK:STDOUT:   %pattern_type.8b1: type = pattern_type %ptr.313 [symbolic]
// CHECK:STDOUT:   %a.param_patt.1c1: %pattern_type.8b1 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %a.patt.6e1: %pattern_type.8b1 = wrapper_binding_pattern a, %a.param_patt.1c1 [symbolic]
// CHECK:STDOUT:   %pattern_type.7fc: type = pattern_type %T.as_type.22e [symbolic]
// CHECK:STDOUT:   %b.param_patt.62c: %pattern_type.7fc = value_param_pattern [symbolic]
// CHECK:STDOUT:   %b.patt.7b9: %pattern_type.7fc = wrapper_binding_pattern b, %b.param_patt.62c [symbolic]
// CHECK:STDOUT:   %ModAssignWith.type.7b636c.2: type = facet_type <@ModAssignWith, @ModAssignWith(%T.as_type.22e)> [symbolic]
// CHECK:STDOUT:   %ModAssignWith.assoc_type.6e8cc5.2: type = assoc_entity_type @ModAssignWith, @ModAssignWith(%T.as_type.22e) [symbolic]
// CHECK:STDOUT:   %assoc0.bf8c59.2: %ModAssignWith.assoc_type.6e8cc5.2 = assoc_entity element0, imports.%Core.Op.cf0 [symbolic]
// CHECK:STDOUT:   %require_complete.d6fc3b.2: <witness> = require_complete_type %ModAssignWith.type.7b636c.2 [symbolic]
// CHECK:STDOUT:   %ModAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.29f, @ModAssignWith, @ModAssignWith(%T.as_type.22e) [symbolic]
// CHECK:STDOUT:   %ModAssignWith.facet.364: %ModAssignWith.type.7b636c.2 = facet_value %T.as_type.22e, (%ModAssignWith.lookup_impl_witness) [symbolic]
// CHECK:STDOUT:   %ModAssignWith.WithSelf.Op.type.ec8: type = fn_type @ModAssignWith.WithSelf.Op, @ModAssignWith.WithSelf(%T.as_type.22e, %ModAssignWith.facet.364) [symbolic]
// CHECK:STDOUT:   %.d59: type = fn_type_with_self_type %ModAssignWith.WithSelf.Op.type.ec8, %ModAssignWith.facet.364 [symbolic]
// CHECK:STDOUT:   %impl.elem0.37d: %.d59 = impl_witness_access %ModAssignWith.lookup_impl_witness, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.04f: <specific function> = specific_impl_function %impl.elem0.37d, @ModAssignWith.WithSelf.Op(%T.as_type.22e, %ModAssignWith.facet.364) [symbolic]
// CHECK:STDOUT:   %int_32: Core.IntLiteral = int_value 32 [concrete]
// CHECK:STDOUT:   %N: Core.IntLiteral = symbolic_binding N, 0 [symbolic]
// CHECK:STDOUT:   %Int.d4bbe0.1: type = class_type @Int, @Int(%N) [symbolic]
// CHECK:STDOUT:   %i32: type = class_type @Int, @Int(%int_32) [concrete]
// CHECK:STDOUT:   %pattern_type.d94: type = pattern_type %i32 [concrete]
// CHECK:STDOUT:   %ptr.a17: type = ptr_type %i32 [concrete]
// CHECK:STDOUT:   %pattern_type.7dc: type = pattern_type %ptr.a17 [concrete]
// CHECK:STDOUT:   %i32.builtin: type = int_type signed, %int_32 [concrete]
// CHECK:STDOUT:   %complete_type.f8a: <witness> = complete_type_witness %i32.builtin [concrete]
// CHECK:STDOUT:   %Mod.facet.c2b: %Mod.type = facet_value %C, (%ModWith.impl_witness.19e) [concrete]
// CHECK:STDOUT:   %ModAssign.facet.f11: %ModAssign.type = facet_value %C, (%ModAssignWith.impl_witness.b40) [concrete]
// CHECK:STDOUT:   %Mod.facet.86d: %Mod.type = facet_value %D, (%ModWith.impl_witness.72d) [concrete]
// CHECK:STDOUT:   %ModAssign.facet.e2d: %ModAssign.type = facet_value %D, (%ModAssignWith.impl_witness.8a1) [concrete]
// CHECK:STDOUT:   %Int.as.ModWith.impl.Op.type.8ab: type = fn_type @Int.as.ModWith.impl.Op.1, @Int.as.ModWith.impl.ea9(%N) [symbolic]
// CHECK:STDOUT:   %Int.as.ModWith.impl.Op.2e3: %Int.as.ModWith.impl.Op.type.8ab = struct_value () [symbolic]
// CHECK:STDOUT:   %ImplicitAs.type.588eac.1: type = facet_type <@ImplicitAs, @ImplicitAs(%Int.d4bbe0.1)> [symbolic]
// CHECK:STDOUT:   %U.198: %ImplicitAs.type.588eac.1 = symbolic_binding U, 1 [symbolic]
// CHECK:STDOUT:   %ModWith.type.08f: type = facet_type <@ModWith, @ModWith(%i32)> [concrete]
// CHECK:STDOUT:   %ModWith.impl_witness.ec1: <witness> = impl_witness imports.%ModWith.impl_witness_table.2db, @Int.as.ModWith.impl.ea9(%int_32) [concrete]
// CHECK:STDOUT:   %ModWith.assoc_type.61d: type = assoc_entity_type @ModWith, @ModWith(%i32) [concrete]
// CHECK:STDOUT:   %assoc1.9b4: %ModWith.assoc_type.61d = assoc_entity element1, imports.%Core.Op.4c9 [concrete]
// CHECK:STDOUT:   %complete_type.69e: <witness> = complete_type_witness %ModWith.type.08f [concrete]
// CHECK:STDOUT:   %Int.as.ModWith.impl.Op.type.808: type = fn_type @Int.as.ModWith.impl.Op.1, @Int.as.ModWith.impl.ea9(%int_32) [concrete]
// CHECK:STDOUT:   %Int.as.ModWith.impl.Op.46c: %Int.as.ModWith.impl.Op.type.808 = struct_value () [concrete]
// CHECK:STDOUT:   %Mod.facet.db6: %Mod.type = facet_value %i32, (%ModWith.impl_witness.ec1) [concrete]
// CHECK:STDOUT:   %a.param_patt.076: %pattern_type.d94 = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.96f: %pattern_type.d94 = wrapper_binding_pattern a, %a.param_patt.076 [concrete]
// CHECK:STDOUT:   %b.param_patt.1a2: %pattern_type.d94 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt.3ca: %pattern_type.d94 = wrapper_binding_pattern b, %b.param_patt.1a2 [concrete]
// CHECK:STDOUT:   %.0b3: Core.Form = init_form %i32 [concrete]
// CHECK:STDOUT:   %return.param_patt.299: %pattern_type.d94 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.6fa: %pattern_type.d94 = return_slot_pattern %return.param_patt.299, %i32 [concrete]
// CHECK:STDOUT:   %Int.as.ModAssignWith.impl.Op.type.17fac1.1: type = fn_type @Int.as.ModAssignWith.impl.Op.1, @Int.as.ModAssignWith.impl(%N, %U.198) [symbolic]
// CHECK:STDOUT:   %Int.as.ModAssignWith.impl.Op.6ddd17.1: %Int.as.ModAssignWith.impl.Op.type.17fac1.1 = struct_value () [symbolic]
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
// CHECK:STDOUT:   %ModAssignWith.type.da5: type = facet_type <@ModAssignWith, @ModAssignWith(%i32)> [concrete]
// CHECK:STDOUT:   %ModAssignWith.impl_witness.136: <witness> = impl_witness imports.%ModAssignWith.impl_witness_table, @Int.as.ModAssignWith.impl(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %ModAssign.facet.de8: %ModAssign.type = facet_value %i32, (%ModAssignWith.impl_witness.136) [concrete]
// CHECK:STDOUT:   %a.param_patt.977: %pattern_type.7dc = value_param_pattern [concrete]
// CHECK:STDOUT:   %a.patt.b70: %pattern_type.7dc = wrapper_binding_pattern a, %a.param_patt.977 [concrete]
// CHECK:STDOUT:   %complete_type.c71: <witness> = complete_type_witness %ModWith.type.f23 [concrete]
// CHECK:STDOUT:   %complete_type.a56: <witness> = complete_type_witness %ptr.00e [concrete]
// CHECK:STDOUT:   %complete_type.d1c: <witness> = complete_type_witness %ModAssignWith.type.84a [concrete]
// CHECK:STDOUT:   %complete_type.7ab: <witness> = complete_type_witness %ModWith.type.7e0 [concrete]
// CHECK:STDOUT:   %complete_type.320: <witness> = complete_type_witness %ptr.4a5 [concrete]
// CHECK:STDOUT:   %complete_type.e39: <witness> = complete_type_witness %ModAssignWith.type.314 [concrete]
// CHECK:STDOUT:   %ModWith.facet.bc7: %ModWith.type.08f = facet_value %i32, (%ModWith.impl_witness.ec1) [concrete]
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type.ffc: type = fn_type @ModWith.WithSelf.Op, @ModWith.WithSelf(%i32, %ModWith.facet.bc7) [concrete]
// CHECK:STDOUT:   %.cc6: type = fn_type_with_self_type %ModWith.WithSelf.Op.type.ffc, %ModWith.facet.bc7 [concrete]
// CHECK:STDOUT:   %Int.as.ModWith.impl.Op.specific_fn.58f: <specific function> = specific_function %Int.as.ModWith.impl.Op.46c, @Int.as.ModWith.impl.Op.1(%int_32) [concrete]
// CHECK:STDOUT:   %complete_type.1b1: <witness> = complete_type_witness %ptr.a17 [concrete]
// CHECK:STDOUT:   %ModAssignWith.assoc_type.dae: type = assoc_entity_type @ModAssignWith, @ModAssignWith(%i32) [concrete]
// CHECK:STDOUT:   %assoc0.598: %ModAssignWith.assoc_type.dae = assoc_entity element0, imports.%Core.Op.cf0 [concrete]
// CHECK:STDOUT:   %complete_type.0c1: <witness> = complete_type_witness %ModAssignWith.type.da5 [concrete]
// CHECK:STDOUT:   %ModAssignWith.facet.7b1: %ModAssignWith.type.da5 = facet_value %i32, (%ModAssignWith.impl_witness.136) [concrete]
// CHECK:STDOUT:   %ModAssignWith.WithSelf.Op.type.bdb: type = fn_type @ModAssignWith.WithSelf.Op, @ModAssignWith.WithSelf(%i32, %ModAssignWith.facet.7b1) [concrete]
// CHECK:STDOUT:   %.436: type = fn_type_with_self_type %ModAssignWith.WithSelf.Op.type.bdb, %ModAssignWith.facet.7b1 [concrete]
// CHECK:STDOUT:   %Int.as.ModAssignWith.impl.Op.type.83e846.2: type = fn_type @Int.as.ModAssignWith.impl.Op.1, @Int.as.ModAssignWith.impl(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %Int.as.ModAssignWith.impl.Op.2c0fbe.2: %Int.as.ModAssignWith.impl.Op.type.83e846.2 = struct_value () [concrete]
// CHECK:STDOUT:   %Int.as.ModAssignWith.impl.Op.specific_fn.9255a1.1: <specific function> = specific_function %Int.as.ModAssignWith.impl.Op.2c0fbe.2, @Int.as.ModAssignWith.impl.Op.1(%int_32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core.import_ref.071: @ModWith.WithSelf.%ModWith.assoc_type (%ModWith.assoc_type.1f1) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @ModWith.WithSelf.%assoc1 (constants.%assoc1.f23)]
// CHECK:STDOUT:   %Core.Op.4c9: @ModWith.WithSelf.%ModWith.WithSelf.Op.type (%ModWith.WithSelf.Op.type.4f4) = import_ref Core//prelude/operators/arithmetic, Op, loaded [symbolic = @ModWith.WithSelf.%ModWith.WithSelf.Op (constants.%ModWith.WithSelf.Op.86b)]
// CHECK:STDOUT:   %Core.import_ref.bf1: @ModAssignWith.WithSelf.%ModAssignWith.assoc_type (%ModAssignWith.assoc_type.01d) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @ModAssignWith.WithSelf.%assoc0 (constants.%assoc0.886)]
// CHECK:STDOUT:   %Core.Op.cf0: @ModAssignWith.WithSelf.%ModAssignWith.WithSelf.Op.type (%ModAssignWith.WithSelf.Op.type.ea9) = import_ref Core//prelude/operators/arithmetic, Op, loaded [symbolic = @ModAssignWith.WithSelf.%ModAssignWith.WithSelf.Op (constants.%ModAssignWith.WithSelf.Op.cb3)]
// CHECK:STDOUT:   %Core.import_ref.ebd: type = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.ModWith.impl.ea9.%Int (constants.%Int.d4bbe0.1)]
// CHECK:STDOUT:   %Core.import_ref.900: @Int.as.ModWith.impl.ea9.%Int.as.ModWith.impl.Op.type (%Int.as.ModWith.impl.Op.type.8ab) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.ModWith.impl.ea9.%Int.as.ModWith.impl.Op (constants.%Int.as.ModWith.impl.Op.2e3)]
// CHECK:STDOUT:   %ModWith.impl_witness_table.2db = impl_witness_table (%Core.import_ref.ebd, %Core.import_ref.900), @Int.as.ModWith.impl.ea9 [concrete]
// CHECK:STDOUT:   %Core.import_ref.b88: @Int.as.ModAssignWith.impl.%Int.as.ModAssignWith.impl.Op.type.2 (%Int.as.ModAssignWith.impl.Op.type.17fac1.1) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.ModAssignWith.impl.%Int.as.ModAssignWith.impl.Op.2 (constants.%Int.as.ModAssignWith.impl.Op.6ddd17.1)]
// CHECK:STDOUT:   %ModAssignWith.impl_witness_table = impl_witness_table (%Core.import_ref.b88), @Int.as.ModAssignWith.impl [concrete]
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
// CHECK:STDOUT:   %impl.elem1: %.d79 = impl_witness_access constants.%ModWith.impl_witness.19e, element1 [concrete = constants.%C.as.ModWith.impl.Op]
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
// CHECK:STDOUT:   %impl.elem0: %.c19 = impl_witness_access constants.%ModAssignWith.impl_witness.b40, element0 [concrete = constants.%C.as.ModAssignWith.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %.loc36, %impl.elem0
// CHECK:STDOUT:   %C.as.ModAssignWith.impl.Op.call: init %empty_tuple.type = call %bound_method(%.loc36, %b.ref)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestNamedConstraintOp(%a.param: %D, %b.param: %D) -> out %return.param: %D {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.ref: %D = name_ref a, %a
// CHECK:STDOUT:   %b.ref: %D = name_ref b, %b
// CHECK:STDOUT:   %impl.elem1: %.55a = impl_witness_access constants.%ModWith.impl_witness.72d, element1 [concrete = constants.%D.as.ModWith.impl.Op]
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
// CHECK:STDOUT:   %impl.elem0: %.3c0f = impl_witness_access constants.%ModAssignWith.impl_witness.8a1, element0 [concrete = constants.%D.as.ModAssignWith.impl.Op]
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
// CHECK:STDOUT:   %ModWith.type.loc65_12.2: type = facet_type <@ModWith, @ModWith(%T.as_type.loc63_34.1)> [symbolic = %ModWith.type.loc65_12.2 (constants.%ModWith.type.6225c7.2)]
// CHECK:STDOUT:   %require_complete.loc65: <witness> = require_complete_type %ModWith.type.loc65_12.2 [symbolic = %require_complete.loc65 (constants.%require_complete.e79)]
// CHECK:STDOUT:   %ModWith.assoc_type: type = assoc_entity_type @ModWith, @ModWith(%T.as_type.loc63_34.1) [symbolic = %ModWith.assoc_type (constants.%ModWith.assoc_type.11f90c.2)]
// CHECK:STDOUT:   %assoc1: @TestGenericOp.%ModWith.assoc_type (%ModWith.assoc_type.11f90c.2) = assoc_entity element1, imports.%Core.Op.4c9 [symbolic = %assoc1 (constants.%assoc1.4067f0.2)]
// CHECK:STDOUT:   %ModWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc63_19.1, @ModWith, @ModWith(%T.as_type.loc63_34.1) [symbolic = %ModWith.lookup_impl_witness (constants.%ModWith.lookup_impl_witness.6bd)]
// CHECK:STDOUT:   %ModWith.facet: @TestGenericOp.%ModWith.type.loc65_12.2 (%ModWith.type.6225c7.2) = facet_value %T.as_type.loc63_34.1, (%ModWith.lookup_impl_witness) [symbolic = %ModWith.facet (constants.%ModWith.facet.fad)]
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type: type = fn_type @ModWith.WithSelf.Op, @ModWith.WithSelf(%T.as_type.loc63_34.1, %ModWith.facet) [symbolic = %ModWith.WithSelf.Op.type (constants.%ModWith.WithSelf.Op.type.5dc)]
// CHECK:STDOUT:   %.loc65_12.2: type = fn_type_with_self_type %ModWith.WithSelf.Op.type, %ModWith.facet [symbolic = %.loc65_12.2 (constants.%.d45)]
// CHECK:STDOUT:   %impl.elem1.loc65_12.2: @TestGenericOp.%.loc65_12.2 (%.d45) = impl_witness_access %ModWith.lookup_impl_witness, element1 [symbolic = %impl.elem1.loc65_12.2 (constants.%impl.elem1.70d)]
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2: <specific function> = specific_impl_function %impl.elem1.loc65_12.2, @ModWith.WithSelf.Op(%T.as_type.loc63_34.1, %ModWith.facet) [symbolic = %specific_impl_fn.loc65_12.2 (constants.%specific_impl_fn.a31)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%a.param: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.93a), %b.param: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.93a)) -> out %return.param: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.93a) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %a.ref: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.93a) = name_ref a, %a
// CHECK:STDOUT:     %b.ref: @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.93a) = name_ref b, %b
// CHECK:STDOUT:     %ModWith.type.loc65_12.1: type = facet_type <@ModWith, @ModWith(constants.%T.as_type.93a)> [symbolic = %ModWith.type.loc65_12.2 (constants.%ModWith.type.6225c7.2)]
// CHECK:STDOUT:     %.loc65_12.1: @TestGenericOp.%ModWith.assoc_type (%ModWith.assoc_type.11f90c.2) = specific_constant imports.%Core.import_ref.071, @ModWith.WithSelf(constants.%T.as_type.93a, constants.%Self.fad) [symbolic = %assoc1 (constants.%assoc1.4067f0.2)]
// CHECK:STDOUT:     %Op.ref: @TestGenericOp.%ModWith.assoc_type (%ModWith.assoc_type.11f90c.2) = name_ref Op, %.loc65_12.1 [symbolic = %assoc1 (constants.%assoc1.4067f0.2)]
// CHECK:STDOUT:     %impl.elem1.loc65_12.1: @TestGenericOp.%.loc65_12.2 (%.d45) = impl_witness_access constants.%ModWith.lookup_impl_witness.6bd, element1 [symbolic = %impl.elem1.loc65_12.2 (constants.%impl.elem1.70d)]
// CHECK:STDOUT:     %bound_method.loc65_12.1: <bound method> = bound_method %a.ref, %impl.elem1.loc65_12.1
// CHECK:STDOUT:     %specific_impl_fn.loc65_12.1: <specific function> = specific_impl_function %impl.elem1.loc65_12.1, @ModWith.WithSelf.Op(constants.%T.as_type.93a, constants.%ModWith.facet.fad) [symbolic = %specific_impl_fn.loc65_12.2 (constants.%specific_impl_fn.a31)]
// CHECK:STDOUT:     %bound_method.loc65_12.2: <bound method> = bound_method %a.ref, %specific_impl_fn.loc65_12.1
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %ModWith.WithSelf.Op.call: init @TestGenericOp.%T.as_type.loc63_34.1 (%T.as_type.93a) to %.loc63_46.1 = call %bound_method.loc65_12.2(%a.ref, %b.ref)
// CHECK:STDOUT:     return %ModWith.WithSelf.Op.call to %return.param
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestGenericAssign(%T.loc69_23.2: %ModAssign.type) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %ModAssignWith.type.loc71_6.2: type = facet_type <@ModAssignWith, @ModAssignWith(%T.as_type.loc69_45.1)> [symbolic = %ModAssignWith.type.loc71_6.2 (constants.%ModAssignWith.type.7b636c.2)]
// CHECK:STDOUT:   %require_complete.loc71: <witness> = require_complete_type %ModAssignWith.type.loc71_6.2 [symbolic = %require_complete.loc71 (constants.%require_complete.d6fc3b.2)]
// CHECK:STDOUT:   %ModAssignWith.assoc_type: type = assoc_entity_type @ModAssignWith, @ModAssignWith(%T.as_type.loc69_45.1) [symbolic = %ModAssignWith.assoc_type (constants.%ModAssignWith.assoc_type.6e8cc5.2)]
// CHECK:STDOUT:   %assoc0: @TestGenericAssign.%ModAssignWith.assoc_type (%ModAssignWith.assoc_type.6e8cc5.2) = assoc_entity element0, imports.%Core.Op.cf0 [symbolic = %assoc0 (constants.%assoc0.bf8c59.2)]
// CHECK:STDOUT:   %ModAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc69_23.1, @ModAssignWith, @ModAssignWith(%T.as_type.loc69_45.1) [symbolic = %ModAssignWith.lookup_impl_witness (constants.%ModAssignWith.lookup_impl_witness)]
// CHECK:STDOUT:   %ModAssignWith.facet: @TestGenericAssign.%ModAssignWith.type.loc71_6.2 (%ModAssignWith.type.7b636c.2) = facet_value %T.as_type.loc69_45.1, (%ModAssignWith.lookup_impl_witness) [symbolic = %ModAssignWith.facet (constants.%ModAssignWith.facet.364)]
// CHECK:STDOUT:   %ModAssignWith.WithSelf.Op.type: type = fn_type @ModAssignWith.WithSelf.Op, @ModAssignWith.WithSelf(%T.as_type.loc69_45.1, %ModAssignWith.facet) [symbolic = %ModAssignWith.WithSelf.Op.type (constants.%ModAssignWith.WithSelf.Op.type.ec8)]
// CHECK:STDOUT:   %.loc71_6.2: type = fn_type_with_self_type %ModAssignWith.WithSelf.Op.type, %ModAssignWith.facet [symbolic = %.loc71_6.2 (constants.%.d59)]
// CHECK:STDOUT:   %impl.elem0.loc71_6.2: @TestGenericAssign.%.loc71_6.2 (%.d59) = impl_witness_access %ModAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc71_6.2 (constants.%impl.elem0.37d)]
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2: <specific function> = specific_impl_function %impl.elem0.loc71_6.2, @ModAssignWith.WithSelf.Op(%T.as_type.loc69_45.1, %ModAssignWith.facet) [symbolic = %specific_impl_fn.loc71_6.2 (constants.%specific_impl_fn.04f)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%a.param: @TestGenericAssign.%ptr.loc69_45.1 (%ptr.313), %b.param: @TestGenericAssign.%T.as_type.loc69_45.1 (%T.as_type.22e)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %a.ref: @TestGenericAssign.%ptr.loc69_45.1 (%ptr.313) = name_ref a, %a
// CHECK:STDOUT:     %.loc71_3: ref @TestGenericAssign.%T.as_type.loc69_45.1 (%T.as_type.22e) = deref %a.ref
// CHECK:STDOUT:     %b.ref: @TestGenericAssign.%T.as_type.loc69_45.1 (%T.as_type.22e) = name_ref b, %b
// CHECK:STDOUT:     %ModAssignWith.type.loc71_6.1: type = facet_type <@ModAssignWith, @ModAssignWith(constants.%T.as_type.22e)> [symbolic = %ModAssignWith.type.loc71_6.2 (constants.%ModAssignWith.type.7b636c.2)]
// CHECK:STDOUT:     %.loc71_6.1: @TestGenericAssign.%ModAssignWith.assoc_type (%ModAssignWith.assoc_type.6e8cc5.2) = specific_constant imports.%Core.import_ref.bf1, @ModAssignWith.WithSelf(constants.%T.as_type.22e, constants.%Self.5ee) [symbolic = %assoc0 (constants.%assoc0.bf8c59.2)]
// CHECK:STDOUT:     %Op.ref: @TestGenericAssign.%ModAssignWith.assoc_type (%ModAssignWith.assoc_type.6e8cc5.2) = name_ref Op, %.loc71_6.1 [symbolic = %assoc0 (constants.%assoc0.bf8c59.2)]
// CHECK:STDOUT:     %impl.elem0.loc71_6.1: @TestGenericAssign.%.loc71_6.2 (%.d59) = impl_witness_access constants.%ModAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc71_6.2 (constants.%impl.elem0.37d)]
// CHECK:STDOUT:     %bound_method.loc71_6.1: <bound method> = bound_method %.loc71_3, %impl.elem0.loc71_6.1
// CHECK:STDOUT:     %specific_impl_fn.loc71_6.1: <specific function> = specific_impl_function %impl.elem0.loc71_6.1, @ModAssignWith.WithSelf.Op(constants.%T.as_type.22e, constants.%ModAssignWith.facet.364) [symbolic = %specific_impl_fn.loc71_6.2 (constants.%specific_impl_fn.04f)]
// CHECK:STDOUT:     %bound_method.loc71_6.2: <bound method> = bound_method %.loc71_3, %specific_impl_fn.loc71_6.1
// CHECK:STDOUT:     %ModAssignWith.WithSelf.Op.call: init %empty_tuple.type = call %bound_method.loc71_6.2(%.loc71_3, %b.ref)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%T.2e1) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.ab5
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%T.2e1
// CHECK:STDOUT:   %T.as_type.loc63_34.1 => constants.%T.as_type.93a
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.d04
// CHECK:STDOUT:   %a.param_patt.loc63_32.2 => constants.%a.param_patt.627
// CHECK:STDOUT:   %a.patt.loc63_32.2 => constants.%a.patt.806
// CHECK:STDOUT:   %b.param_patt.loc63_38.2 => constants.%b.param_patt.0e9
// CHECK:STDOUT:   %b.patt.loc63_38.2 => constants.%b.patt.e2a
// CHECK:STDOUT:   %.loc63_46.2 => constants.%.0fe
// CHECK:STDOUT:   %return.param_patt.loc63_46.2 => constants.%return.param_patt.34f
// CHECK:STDOUT:   %return.patt.loc63_43.2 => constants.%return.patt.caa
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%T.29f) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.09b
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%T.29f
// CHECK:STDOUT:   %T.as_type.loc69_45.1 => constants.%T.as_type.22e
// CHECK:STDOUT:   %ptr.loc69_45.1 => constants.%ptr.313
// CHECK:STDOUT:   %pattern_type.loc69_42 => constants.%pattern_type.8b1
// CHECK:STDOUT:   %a.param_patt.loc69_42.2 => constants.%a.param_patt.1c1
// CHECK:STDOUT:   %a.patt.loc69_42.2 => constants.%a.patt.6e1
// CHECK:STDOUT:   %pattern_type.loc69_49 => constants.%pattern_type.7fc
// CHECK:STDOUT:   %b.param_patt.loc69_49.2 => constants.%b.param_patt.62c
// CHECK:STDOUT:   %b.patt.loc69_49.2 => constants.%b.patt.7b9
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%Mod.facet.c2b) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.ab5
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%Mod.facet.c2b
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
// CHECK:STDOUT:   %ModWith.type.loc65_12.2 => constants.%ModWith.type.f23
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.c71
// CHECK:STDOUT:   %ModWith.assoc_type => constants.%ModWith.assoc_type.828
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.c26
// CHECK:STDOUT:   %ModWith.lookup_impl_witness => constants.%ModWith.impl_witness.19e
// CHECK:STDOUT:   %ModWith.facet => constants.%ModWith.facet.982
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type => constants.%ModWith.WithSelf.Op.type.4cc
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.d79
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%C.as.ModWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%C.as.ModWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%ModAssign.facet.f11) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.09b
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%ModAssign.facet.f11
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
// CHECK:STDOUT:   %ModAssignWith.type.loc71_6.2 => constants.%ModAssignWith.type.84a
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.d1c
// CHECK:STDOUT:   %ModAssignWith.assoc_type => constants.%ModAssignWith.assoc_type.183
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.a0b
// CHECK:STDOUT:   %ModAssignWith.lookup_impl_witness => constants.%ModAssignWith.impl_witness.b40
// CHECK:STDOUT:   %ModAssignWith.facet => constants.%ModAssignWith.facet.9c9
// CHECK:STDOUT:   %ModAssignWith.WithSelf.Op.type => constants.%ModAssignWith.WithSelf.Op.type.e56
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.c19
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%C.as.ModAssignWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%C.as.ModAssignWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%Mod.facet.86d) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.ab5
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%Mod.facet.86d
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
// CHECK:STDOUT:   %ModWith.type.loc65_12.2 => constants.%ModWith.type.7e0
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.7ab
// CHECK:STDOUT:   %ModWith.assoc_type => constants.%ModWith.assoc_type.53e
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.d39
// CHECK:STDOUT:   %ModWith.lookup_impl_witness => constants.%ModWith.impl_witness.72d
// CHECK:STDOUT:   %ModWith.facet => constants.%ModWith.facet.239
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type => constants.%ModWith.WithSelf.Op.type.4e4
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.55a
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%D.as.ModWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%D.as.ModWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%ModAssign.facet.e2d) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.09b
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%ModAssign.facet.e2d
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
// CHECK:STDOUT:   %ModAssignWith.type.loc71_6.2 => constants.%ModAssignWith.type.314
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.e39
// CHECK:STDOUT:   %ModAssignWith.assoc_type => constants.%ModAssignWith.assoc_type.d05
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.a65
// CHECK:STDOUT:   %ModAssignWith.lookup_impl_witness => constants.%ModAssignWith.impl_witness.8a1
// CHECK:STDOUT:   %ModAssignWith.facet => constants.%ModAssignWith.facet.1f0
// CHECK:STDOUT:   %ModAssignWith.WithSelf.Op.type => constants.%ModAssignWith.WithSelf.Op.type.e58
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.3c0f
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%D.as.ModAssignWith.impl.Op
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%D.as.ModAssignWith.impl.Op
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericOp(constants.%Mod.facet.db6) {
// CHECK:STDOUT:   %T.patt.loc63_19.2 => constants.%T.patt.ab5
// CHECK:STDOUT:   %T.loc63_19.1 => constants.%Mod.facet.db6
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
// CHECK:STDOUT:   %ModWith.type.loc65_12.2 => constants.%ModWith.type.08f
// CHECK:STDOUT:   %require_complete.loc65 => constants.%complete_type.69e
// CHECK:STDOUT:   %ModWith.assoc_type => constants.%ModWith.assoc_type.61d
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.9b4
// CHECK:STDOUT:   %ModWith.lookup_impl_witness => constants.%ModWith.impl_witness.ec1
// CHECK:STDOUT:   %ModWith.facet => constants.%ModWith.facet.bc7
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type => constants.%ModWith.WithSelf.Op.type.ffc
// CHECK:STDOUT:   %.loc65_12.2 => constants.%.cc6
// CHECK:STDOUT:   %impl.elem1.loc65_12.2 => constants.%Int.as.ModWith.impl.Op.46c
// CHECK:STDOUT:   %specific_impl_fn.loc65_12.2 => constants.%Int.as.ModWith.impl.Op.specific_fn.58f
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestGenericAssign(constants.%ModAssign.facet.de8) {
// CHECK:STDOUT:   %T.patt.loc69_23.2 => constants.%T.patt.09b
// CHECK:STDOUT:   %T.loc69_23.1 => constants.%ModAssign.facet.de8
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
// CHECK:STDOUT:   %ModAssignWith.type.loc71_6.2 => constants.%ModAssignWith.type.da5
// CHECK:STDOUT:   %require_complete.loc71 => constants.%complete_type.0c1
// CHECK:STDOUT:   %ModAssignWith.assoc_type => constants.%ModAssignWith.assoc_type.dae
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.598
// CHECK:STDOUT:   %ModAssignWith.lookup_impl_witness => constants.%ModAssignWith.impl_witness.136
// CHECK:STDOUT:   %ModAssignWith.facet => constants.%ModAssignWith.facet.7b1
// CHECK:STDOUT:   %ModAssignWith.WithSelf.Op.type => constants.%ModAssignWith.WithSelf.Op.type.bdb
// CHECK:STDOUT:   %.loc71_6.2 => constants.%.436
// CHECK:STDOUT:   %impl.elem0.loc71_6.2 => constants.%Int.as.ModAssignWith.impl.Op.2c0fbe.2
// CHECK:STDOUT:   %specific_impl_fn.loc71_6.2 => constants.%Int.as.ModAssignWith.impl.Op.specific_fn.9255a1.1
// CHECK:STDOUT: }
// CHECK:STDOUT:
