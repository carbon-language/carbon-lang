// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/int.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/class/generic/member_lookup.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/class/generic/member_lookup.carbon

// --- member_access.carbon

library "[[@TEST_NAME]]";

base class Base(T: type) {
  var b: T;
}

class Derived(T: type) {
  extend base: Base(T);
  var d: T;
}

fn AccessDerived[T: Core.Copy](x: Derived(T)) -> T {
  //@dump-sem-ir-begin
  return x.d;
  //@dump-sem-ir-end
}

fn AccessBase[T: Core.Copy](x: Derived(T)) -> T {
  //@dump-sem-ir-begin
  return x.b;
  //@dump-sem-ir-end
}

fn AccessConcrete(x: Derived(i32)) -> i32 {
  return x.b;
}

// --- fail_no_member.carbon

library "[[@TEST_NAME]]";

base class Base(T: type) {
  var b: T;
}

class Derived(T: type) {
  extend base: Base(T);
  var d: T;
}

fn AccessMissingBase[T: type](x: Base(T)) -> T {
  // CHECK:STDERR:        ╭─┤ fail_no_member.carbon:[[@LINE+11]]:10
  // CHECK:STDERR:        │ base class Base(T: type) {
  // CHECK:STDERR:        ·            ──┬─
  // CHECK:STDERR:        ·              ╰──┤ `Base(T)` defined here [MemberNameNotFoundSpecificScope]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   return x.nonesuch;
  // CHECK:STDERR:        ·          ━━━━━┳━━━━
  // CHECK:STDERR:        ·               ┗━━┫ error: member name `nonesuch` not found in `Base(T)`
  // CHECK:STDERR:        ·                  ┃        [MemberNameNotFoundInSpecificScope]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  return x.nonesuch;
}

fn AccessMissingDerived[T: type](x: Derived(T)) -> T {
  // CHECK:STDERR:        ╭─┤ fail_no_member.carbon:[[@LINE+11]]:10
  // CHECK:STDERR:        │ class Derived(T: type) {
  // CHECK:STDERR:        ·       ───┬───
  // CHECK:STDERR:        ·          ╰──┤ `Derived(T)` defined here [MemberNameNotFoundSpecificScope]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   return x.nonesuch;
  // CHECK:STDERR:        ·          ━━━━━┳━━━━
  // CHECK:STDERR:        ·               ┗━━┫ error: member name `nonesuch` not found in `Derived(T)`
  // CHECK:STDERR:        ·                  ┃        [MemberNameNotFoundInSpecificScope]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  return x.nonesuch;
}

fn AccessMissingConcrete(x: Derived(i32)) -> i32 {
  // CHECK:STDERR:        ╭─┤ fail_no_member.carbon:[[@LINE+11]]:10
  // CHECK:STDERR:        │ class Derived(T: type) {
  // CHECK:STDERR:        ·       ───┬───
  // CHECK:STDERR:        ·          ╰──┤ `Derived(i32)` defined here [MemberNameNotFoundSpecificScope]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   return x.nonesuch;
  // CHECK:STDERR:        ·          ━━━━━┳━━━━
  // CHECK:STDERR:        ·               ┗━━┫ error: member name `nonesuch` not found in `Derived(i32)`
  // CHECK:STDERR:        ·                  ┃        [MemberNameNotFoundInSpecificScope]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  return x.nonesuch;
}


// CHECK:STDOUT: --- member_access.carbon = $member_access
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %Copy.type: type = facet_type <@Copy> [concrete]
// CHECK:STDOUT:   %pattern_type.966: type = pattern_type %Copy.type [concrete]
// CHECK:STDOUT:   %T.patt.b0b: %pattern_type.966 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.dd2: %Copy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type: type = facet_access_type %T.dd2 [symbolic]
// CHECK:STDOUT:   %Derived.c6b: type = class_type @Derived, @Derived(%T.as_type) [symbolic]
// CHECK:STDOUT:   %pattern_type.b59: type = pattern_type %Derived.c6b [symbolic]
// CHECK:STDOUT:   %x.param_patt.33b: %pattern_type.b59 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %x.patt.fe6: %pattern_type.b59 = wrapper_binding_pattern x, %x.param_patt.33b [symbolic]
// CHECK:STDOUT:   %.762d30.2: Core.Form = init_form %T.as_type [symbolic]
// CHECK:STDOUT:   %pattern_type.4af751.2: type = pattern_type %T.as_type [symbolic]
// CHECK:STDOUT:   %return.param_patt.70fc53.2: %pattern_type.4af751.2 = out_param_pattern [symbolic]
// CHECK:STDOUT:   %return.patt.fa7: %pattern_type.4af751.2 = return_slot_pattern %return.param_patt.70fc53.2, %T.as_type [symbolic]
// CHECK:STDOUT:   %Base.b42: type = class_type @Base, @Base(%T.as_type) [symbolic]
// CHECK:STDOUT:   %require_complete.efd: <witness> = require_complete_type %Base.b42 [symbolic]
// CHECK:STDOUT:   %require_complete.c97: <witness> = require_complete_type %T.as_type [symbolic]
// CHECK:STDOUT:   %Derived.elem.377: type = unbound_element_type %Derived.c6b, %T.as_type [symbolic]
// CHECK:STDOUT:   %Base.elem.5b7: type = unbound_element_type %Base.b42, %T.as_type [symbolic]
// CHECK:STDOUT:   %Copy.lookup_impl_witness.f23: <witness> = lookup_impl_witness %T.dd2, @Copy [symbolic]
// CHECK:STDOUT:   %Copy.WithSelf.Op.type.0c13a8.2: type = fn_type @Copy.WithSelf.Op, @Copy.WithSelf(%T.dd2) [symbolic]
// CHECK:STDOUT:   %.212: type = fn_type_with_self_type %Copy.WithSelf.Op.type.0c13a8.2, %T.dd2 [symbolic]
// CHECK:STDOUT:   %impl.elem0.8b3: %.212 = impl_witness_access %Copy.lookup_impl_witness.f23, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.a27: <specific function> = specific_impl_function %impl.elem0.8b3, @Copy.WithSelf.Op(%T.dd2) [symbolic]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @AccessDerived(%T.loc13_19.2: %Copy.type) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %Derived.elem: type = unbound_element_type %Derived.loc13_44.1, %T.as_type.loc13_44.1 [symbolic = %Derived.elem (constants.%Derived.elem.377)]
// CHECK:STDOUT:   %require_complete.loc15: <witness> = require_complete_type %T.as_type.loc13_44.1 [symbolic = %require_complete.loc15 (constants.%require_complete.c97)]
// CHECK:STDOUT:   %Copy.WithSelf.Op.type: type = fn_type @Copy.WithSelf.Op, @Copy.WithSelf(%T.loc13_19.1) [symbolic = %Copy.WithSelf.Op.type (constants.%Copy.WithSelf.Op.type.0c13a8.2)]
// CHECK:STDOUT:   %.loc15_11.5: type = fn_type_with_self_type %Copy.WithSelf.Op.type, %T.loc13_19.1 [symbolic = %.loc15_11.5 (constants.%.212)]
// CHECK:STDOUT:   %Copy.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc13_19.1, @Copy [symbolic = %Copy.lookup_impl_witness (constants.%Copy.lookup_impl_witness.f23)]
// CHECK:STDOUT:   %impl.elem0.loc15_11.2: @AccessDerived.%.loc15_11.5 (%.212) = impl_witness_access %Copy.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc15_11.2 (constants.%impl.elem0.8b3)]
// CHECK:STDOUT:   %specific_impl_fn.loc15_11.2: <specific function> = specific_impl_function %impl.elem0.loc15_11.2, @Copy.WithSelf.Op(%T.loc13_19.1) [symbolic = %specific_impl_fn.loc15_11.2 (constants.%specific_impl_fn.a27)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%x.param: @AccessDerived.%Derived.loc13_44.1 (%Derived.c6b)) -> out %return.param: @AccessDerived.%T.as_type.loc13_44.1 (%T.as_type) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %x.ref: @AccessDerived.%Derived.loc13_44.1 (%Derived.c6b) = name_ref x, %x
// CHECK:STDOUT:     %d.ref: @AccessDerived.%Derived.elem (%Derived.elem.377) = name_ref d, @Derived.%field_decl [concrete = @Derived.%field_decl]
// CHECK:STDOUT:     %.loc15_11.1: ref @AccessDerived.%T.as_type.loc13_44.1 (%T.as_type) = class_element_access %x.ref, element1
// CHECK:STDOUT:     %.loc15_11.2: @AccessDerived.%T.as_type.loc13_44.1 (%T.as_type) = acquire_value %.loc15_11.1
// CHECK:STDOUT:     %impl.elem0.loc15_11.1: @AccessDerived.%.loc15_11.5 (%.212) = impl_witness_access constants.%Copy.lookup_impl_witness.f23, element0 [symbolic = %impl.elem0.loc15_11.2 (constants.%impl.elem0.8b3)]
// CHECK:STDOUT:     %bound_method.loc15_11.1: <bound method> = bound_method %.loc15_11.2, %impl.elem0.loc15_11.1
// CHECK:STDOUT:     %.loc15_11.3: %Copy.type = converted constants.%T.as_type, constants.%T.dd2 [symbolic = %T.loc13_19.1 (constants.%T.dd2)]
// CHECK:STDOUT:     %.loc15_11.4: %Copy.type = converted constants.%T.as_type, constants.%T.dd2 [symbolic = %T.loc13_19.1 (constants.%T.dd2)]
// CHECK:STDOUT:     %specific_impl_fn.loc15_11.1: <specific function> = specific_impl_function %impl.elem0.loc15_11.1, @Copy.WithSelf.Op(constants.%T.dd2) [symbolic = %specific_impl_fn.loc15_11.2 (constants.%specific_impl_fn.a27)]
// CHECK:STDOUT:     %bound_method.loc15_11.2: <bound method> = bound_method %.loc15_11.2, %specific_impl_fn.loc15_11.1
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %Copy.WithSelf.Op.call: init @AccessDerived.%T.as_type.loc13_44.1 (%T.as_type) to %.loc13_50.1 = call %bound_method.loc15_11.2(%.loc15_11.2)
// CHECK:STDOUT:     return %Copy.WithSelf.Op.call to %return.param
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @AccessBase(%T.loc19_16.2: %Copy.type) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %Base: type = class_type @Base, @Base(%T.as_type.loc19_41.1) [symbolic = %Base (constants.%Base.b42)]
// CHECK:STDOUT:   %Base.elem: type = unbound_element_type %Base, %T.as_type.loc19_41.1 [symbolic = %Base.elem (constants.%Base.elem.5b7)]
// CHECK:STDOUT:   %require_complete.loc21_11: <witness> = require_complete_type %Base [symbolic = %require_complete.loc21_11 (constants.%require_complete.efd)]
// CHECK:STDOUT:   %require_complete.loc21_13: <witness> = require_complete_type %T.as_type.loc19_41.1 [symbolic = %require_complete.loc21_13 (constants.%require_complete.c97)]
// CHECK:STDOUT:   %Copy.WithSelf.Op.type: type = fn_type @Copy.WithSelf.Op, @Copy.WithSelf(%T.loc19_16.1) [symbolic = %Copy.WithSelf.Op.type (constants.%Copy.WithSelf.Op.type.0c13a8.2)]
// CHECK:STDOUT:   %.loc21_11.7: type = fn_type_with_self_type %Copy.WithSelf.Op.type, %T.loc19_16.1 [symbolic = %.loc21_11.7 (constants.%.212)]
// CHECK:STDOUT:   %Copy.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc19_16.1, @Copy [symbolic = %Copy.lookup_impl_witness (constants.%Copy.lookup_impl_witness.f23)]
// CHECK:STDOUT:   %impl.elem0.loc21_11.2: @AccessBase.%.loc21_11.7 (%.212) = impl_witness_access %Copy.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc21_11.2 (constants.%impl.elem0.8b3)]
// CHECK:STDOUT:   %specific_impl_fn.loc21_11.2: <specific function> = specific_impl_function %impl.elem0.loc21_11.2, @Copy.WithSelf.Op(%T.loc19_16.1) [symbolic = %specific_impl_fn.loc21_11.2 (constants.%specific_impl_fn.a27)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%x.param: @AccessBase.%Derived.loc19_41.1 (%Derived.c6b)) -> out %return.param: @AccessBase.%T.as_type.loc19_41.1 (%T.as_type) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %x.ref: @AccessBase.%Derived.loc19_41.1 (%Derived.c6b) = name_ref x, %x
// CHECK:STDOUT:     %b.ref: @AccessBase.%Base.elem (%Base.elem.5b7) = name_ref b, @Base.%field_decl [concrete = @Base.%field_decl]
// CHECK:STDOUT:     %.loc21_11.1: ref @AccessBase.%Base (%Base.b42) = class_element_access %x.ref, element0
// CHECK:STDOUT:     %.loc21_11.2: ref @AccessBase.%Base (%Base.b42) = converted %x.ref, %.loc21_11.1
// CHECK:STDOUT:     %.loc21_11.3: ref @AccessBase.%T.as_type.loc19_41.1 (%T.as_type) = class_element_access %.loc21_11.2, element0
// CHECK:STDOUT:     %.loc21_11.4: @AccessBase.%T.as_type.loc19_41.1 (%T.as_type) = acquire_value %.loc21_11.3
// CHECK:STDOUT:     %impl.elem0.loc21_11.1: @AccessBase.%.loc21_11.7 (%.212) = impl_witness_access constants.%Copy.lookup_impl_witness.f23, element0 [symbolic = %impl.elem0.loc21_11.2 (constants.%impl.elem0.8b3)]
// CHECK:STDOUT:     %bound_method.loc21_11.1: <bound method> = bound_method %.loc21_11.4, %impl.elem0.loc21_11.1
// CHECK:STDOUT:     %.loc21_11.5: %Copy.type = converted constants.%T.as_type, constants.%T.dd2 [symbolic = %T.loc19_16.1 (constants.%T.dd2)]
// CHECK:STDOUT:     %.loc21_11.6: %Copy.type = converted constants.%T.as_type, constants.%T.dd2 [symbolic = %T.loc19_16.1 (constants.%T.dd2)]
// CHECK:STDOUT:     %specific_impl_fn.loc21_11.1: <specific function> = specific_impl_function %impl.elem0.loc21_11.1, @Copy.WithSelf.Op(constants.%T.dd2) [symbolic = %specific_impl_fn.loc21_11.2 (constants.%specific_impl_fn.a27)]
// CHECK:STDOUT:     %bound_method.loc21_11.2: <bound method> = bound_method %.loc21_11.4, %specific_impl_fn.loc21_11.1
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %Copy.WithSelf.Op.call: init @AccessBase.%T.as_type.loc19_41.1 (%T.as_type) to %.loc19_47.1 = call %bound_method.loc21_11.2(%.loc21_11.4)
// CHECK:STDOUT:     return %Copy.WithSelf.Op.call to %return.param
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @AccessDerived(constants.%T.dd2) {
// CHECK:STDOUT:   %T.patt.loc13_19.2 => constants.%T.patt.b0b
// CHECK:STDOUT:   %T.loc13_19.1 => constants.%T.dd2
// CHECK:STDOUT:   %T.as_type.loc13_44.1 => constants.%T.as_type
// CHECK:STDOUT:   %Derived.loc13_44.1 => constants.%Derived.c6b
// CHECK:STDOUT:   %pattern_type.loc13_33 => constants.%pattern_type.b59
// CHECK:STDOUT:   %x.param_patt.loc13_33.2 => constants.%x.param_patt.33b
// CHECK:STDOUT:   %x.patt.loc13_33.2 => constants.%x.patt.fe6
// CHECK:STDOUT:   %.loc13_50.2 => constants.%.762d30.2
// CHECK:STDOUT:   %pattern_type.loc13_50 => constants.%pattern_type.4af751.2
// CHECK:STDOUT:   %return.param_patt.loc13_50.2 => constants.%return.param_patt.70fc53.2
// CHECK:STDOUT:   %return.patt.loc13_47.2 => constants.%return.patt.fa7
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @AccessBase(constants.%T.dd2) {
// CHECK:STDOUT:   %T.patt.loc19_16.2 => constants.%T.patt.b0b
// CHECK:STDOUT:   %T.loc19_16.1 => constants.%T.dd2
// CHECK:STDOUT:   %T.as_type.loc19_41.1 => constants.%T.as_type
// CHECK:STDOUT:   %Derived.loc19_41.1 => constants.%Derived.c6b
// CHECK:STDOUT:   %pattern_type.loc19_30 => constants.%pattern_type.b59
// CHECK:STDOUT:   %x.param_patt.loc19_30.2 => constants.%x.param_patt.33b
// CHECK:STDOUT:   %x.patt.loc19_30.2 => constants.%x.patt.fe6
// CHECK:STDOUT:   %.loc19_47.2 => constants.%.762d30.2
// CHECK:STDOUT:   %pattern_type.loc19_47 => constants.%pattern_type.4af751.2
// CHECK:STDOUT:   %return.param_patt.loc19_47.2 => constants.%return.param_patt.70fc53.2
// CHECK:STDOUT:   %return.patt.loc19_44.2 => constants.%return.patt.fa7
// CHECK:STDOUT: }
// CHECK:STDOUT:
