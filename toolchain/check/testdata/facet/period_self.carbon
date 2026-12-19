// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/convert.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/facet/period_self.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/facet/period_self.carbon

// --- period_self_param.carbon
library "[[@TEST_NAME]]";

//@dump-sem-ir-begin
interface I(T: type) {
  let I1: type;
}

fn F(generic T: I(.Self) where .I1 = ()) -> T.I1 {
  return ();
}

fn G(generic T: I(.Self as type) where .I1 = ()) -> T.I1 {
  return ();
}
//@dump-sem-ir-end

// --- underscore_identifier_name.carbon
library "[[@TEST_NAME]]";

interface I(T: type) {
  let I1: type;
}

// Underscore as the identifier name produces a different parse tree for the
// binding pattern.
fn G(generic _: I(.Self) where .I1 = ()) {}

// --- fail_period_self_as_type.carbon
library "[[@TEST_NAME]]";

// CHECK:STDERR:        ╭─┤ fail_period_self_as_type.carbon:[[@LINE+7]]:16
// CHECK:STDERR: ->     │ interface I(T: .Self) {
// CHECK:STDERR:        ·                ━━┳━━
// CHECK:STDERR:        ·                  ┗━━┫ error: `.Self` used in a type that is not a facet type
// CHECK:STDERR:        ·                     ┃        [PeriodSelfInNonFacetType]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
interface I(T: .Self) {
  fn G() -> T;
}

// --- convert_period_self_to_full_facet_value.carbon
library "[[@TEST_NAME]]";

interface I(T: type) {}

fn F(generic U: I(.Self)) {
  U as I(U);
  (U as type) as I(U);
}

// --- convert_period_self_to_full_facet_value_with_assoc_constant.carbon
library "[[@TEST_NAME]]";

interface I(T: type) {
  let X: type;
}

fn F(generic U: I(.Self) where .X = .Self) {
  U as (I(U) where .X = U);
  (U as type) as (I(U) where .X = U);
}

// --- fail_todo_return_of_type_period_self.carbon
library "[[@TEST_NAME]]";

interface I(T: type) {
  fn G() -> T*;
}

interface J(T: type) {
  fn J1() -> T*;
}

fn F2[U: I(.Self)](unused T: U*) {}

fn F(generic U: I(.Self)) {
  // Caller sees the returned `.Self` type from `F()` as the full `U`.
  // CHECK:STDERR:        ╭─┤ fail_todo_return_of_type_period_self.carbon:[[@LINE+7]]:3
  // CHECK:STDERR: ->     │   U.G()->G()->G();
  // CHECK:STDERR:        ·   ━━━━┳━━━
  // CHECK:STDERR:        ·       ┗━━┫ error: type `.Self` does not support qualified expressions
  // CHECK:STDERR:        ·          ┃        [QualifiedExprUnsupported]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  U.G()->G()->G();
  // Conversion to `type` retains access to all of `U`.
  // CHECK:STDERR:        ╭─┤ fail_todo_return_of_type_period_self.carbon:[[@LINE+7]]:3
  // CHECK:STDERR: ->     │   (U as type).G()->G()->G();
  // CHECK:STDERR:        ·   ━━━━━━━━━┳━━━━━━━━
  // CHECK:STDERR:        ·            ┗━━┫ error: type `.Self` does not support qualified expressions
  // CHECK:STDERR:        ·               ┃        [QualifiedExprUnsupported]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  (U as type).G()->G()->G();

  // Using the returned `.Self` as a facet value works, not just member lookup
  // on its facet type.
  // CHECK:STDERR:        ╭─┤ fail_todo_return_of_type_period_self.carbon:[[@LINE+7]]:6
  // CHECK:STDERR: ->     │   F2(U.G()->G()->G());
  // CHECK:STDERR:        ·      ━━━━┳━━━
  // CHECK:STDERR:        ·          ┗━━┫ error: type `.Self` does not support qualified expressions
  // CHECK:STDERR:        ·             ┃        [QualifiedExprUnsupported]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  F2(U.G()->G()->G());
}

// --- fail_todo_return_of_type_period_self_extends_interface.carbon
library "[[@TEST_NAME]]";

interface I(T: type) {
  fn I1() -> T*;
}

interface J(T: type) {
  fn J1() -> T*;
}

fn F2[U: I(.Self) & J(.Self)](unused T: U*) {}

fn F(generic U: I(.Self) & J(.Self)) {
  // TODO: The returned value of `I1` and `J1` has type `U` which has access to
  // the methods of `I` and `J`.
  // CHECK:STDERR:        ╭─┤ fail_todo_return_of_type_period_self_extends_interface.carbon:[[@LINE+7]]:3
  // CHECK:STDERR: ->     │   U.I1()->J1()->I1()->J1()->I1()->J1();
  // CHECK:STDERR:        ·   ━━━━━┳━━━━
  // CHECK:STDERR:        ·        ┗━━┫ error: type `.Self` does not support qualified expressions
  // CHECK:STDERR:        ·           ┃        [QualifiedExprUnsupported]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  U.I1()->J1()->I1()->J1()->I1()->J1();
  // CHECK:STDERR:        ╭─┤ fail_todo_return_of_type_period_self_extends_interface.carbon:[[@LINE+7]]:3
  // CHECK:STDERR: ->     │   (U as type).I1()->J1()->I1()->J1()->I1()->J1();
  // CHECK:STDERR:        ·   ━━━━━━━━━━┳━━━━━━━━━
  // CHECK:STDERR:        ·             ┗━━┫ error: type `.Self` does not support qualified expressions
  // CHECK:STDERR:        ·                ┃        [QualifiedExprUnsupported]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  (U as type).I1()->J1()->I1()->J1()->I1()->J1();

  // TODO: Using the returned value of type `U` as a facet value works.
  // CHECK:STDERR:        ╭─┤ fail_todo_return_of_type_period_self_extends_interface.carbon:[[@LINE+7]]:6
  // CHECK:STDERR: ->     │   F2(U.I1()->J1()->I1()->J1()->I1()->J1());
  // CHECK:STDERR:        ·      ━━━━━┳━━━━
  // CHECK:STDERR:        ·           ┗━━┫ error: type `.Self` does not support qualified expressions
  // CHECK:STDERR:        ·              ┃        [QualifiedExprUnsupported]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  F2(U.I1()->J1()->I1()->J1()->I1()->J1());
}

// --- fail_todo_return_of_period_self_impls_interface.carbon
library "[[@TEST_NAME]]";

interface I(T: type) {
  fn I1() -> T;
}

interface J(T: type) {
  fn J1() -> T;
}

fn G(generic U: I(.Self) where .Self impls J(.Self)) {
  // Compound member lookup through a non-type value is possible for methods
  // which take a `self` parameter. But it's not possible for methods without
  // `self`. For those you need to go directly throug the type.
  // See: https://github.com/carbon-language/carbon-lang/issues/6025

  // TODO: This step should work.
  //
  // CHECK:STDERR:        ╭─┤ fail_todo_return_of_period_self_impls_interface.carbon:[[@LINE+9]]:14
  // CHECK:STDERR: ->     │   let u: U = U.I1();
  // CHECK:STDERR:        ·       ──┬─   ┳━━━━━
  // CHECK:STDERR:        ·         │    ┗━━┫ error: cannot implicitly convert expression of type `.Self` to
  // CHECK:STDERR:        ·         │       ┃        `U`
  // CHECK:STDERR:        ·         │       ┃        [ConversionFailure]
  // CHECK:STDERR:        ·         ╰─────────┤ initializing this binding [InPatternInit]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  let u: U = U.I1();
  // `u` is a non-type value. Can call methods with `self` through compound
  // member lookup, but can't call methods without `self`. See the
  // `compound_access_through_call_with_self_param.carbon` test for the former.
  //
  // CHECK:STDERR:        ╭─┤ fail_todo_return_of_period_self_impls_interface.carbon:[[@LINE+7]]:6
  // CHECK:STDERR: ->     │   u.(J.J1)();
  // CHECK:STDERR:        ·      ━━┳━
  // CHECK:STDERR:        ·        ┗━━┫ error: type `<type of J>` does not support qualified expressions
  // CHECK:STDERR:        ·           ┃        [QualifiedExprUnsupported]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  u.(J.J1)();

  // This is the same as the above, since U.I1() returns a non-type value of
  // type `U`.
  //
  // CHECK:STDERR:        ╭─┤ fail_todo_return_of_period_self_impls_interface.carbon:[[@LINE+7]]:11
  // CHECK:STDERR: ->     │   U.I1().(J.J1)();
  // CHECK:STDERR:        ·           ━┳━━
  // CHECK:STDERR:        ·            ┗━━┫ error: type `<type of J>` does not support qualified expressions
  // CHECK:STDERR:        ·               ┃        [QualifiedExprUnsupported]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  U.I1().(J.J1)();
}

// --- fail_todo_return_of_type_period_self_has_type_u.carbon
library "[[@TEST_NAME]]";

interface I(T: type) {
  fn G() -> T;
}

fn F(generic U: I(.Self)) {
  // CHECK:STDERR:        ╭─┤ fail_todo_return_of_type_period_self_has_type_u.carbon:[[@LINE+9]]:21
  // CHECK:STDERR: ->     │   let unused a: U = U.G();
  // CHECK:STDERR:        ·              ──┬─   ┳━━━━
  // CHECK:STDERR:        ·                │    ┗━━┫ error: cannot implicitly convert expression of type
  // CHECK:STDERR:        ·                │       ┃        `.Self` to `U`
  // CHECK:STDERR:        ·                │       ┃        [ConversionFailure]
  // CHECK:STDERR:        ·                ╰─────────┤ initializing this binding [InPatternInit]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  let unused a: U = U.G();
}

// --- return_of_type_period_self_assoc_const_has_type_u.carbon
library "[[@TEST_NAME]]";

interface I {
  let X: type;
  fn G() -> X;
}

fn F(generic U: Core.Destroy & I where .X = .Self) {
  let unused a: U = U.G();
}

// --- period_self_parameter_sees_lhs_of_where_expr.carbon
library "[[@TEST_NAME]]";

interface I(T: Core.Destroy) {}

// The `.Self` can see the LHS of the `where` to know `U` impls Core.Destroy.
fn F(unused generic U: Core.Destroy where .Self impls I(.Self)) {}

// --- fail_todo_period_self_parameter_constraint_satisfied_with_type_and.carbon
library "[[@TEST_NAME]]";

interface I(T: Core.Destroy) {}

// TODO: Implied constraints that `.Self` impls `Core.Destroy` are satisfied by
// the `&` expression.
//
// CHECK:STDERR:        ╭─┤ fail_todo_period_self_parameter_constraint_satisfied_with_type_and.carbon:[[@LINE+14]]:41
// CHECK:STDERR:        │ interface I(T: Core.Destroy) {}
// CHECK:STDERR:        ·             ───────┬───────
// CHECK:STDERR:        ·                    ╰──┤ initializing generic parameter `T` declared here
// CHECK:STDERR:        ·                       │ [InitializingGenericParam]
// CHECK:STDERR:        ┆
// CHECK:STDERR: ->     │ fn F(unused generic U: Core.Destroy & I(.Self)) {}
// CHECK:STDERR:        ·                                         ┳━━━━
// CHECK:STDERR:        ·                                         ┗━━┫ error: cannot convert type `.Self`
// CHECK:STDERR:        ·                                            ┃        into type implementing
// CHECK:STDERR:        ·                                            ┃        `Core.Destroy`
// CHECK:STDERR:        ·                                            ┃        [ConversionFailureTypeToFacet]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(unused generic U: Core.Destroy & I(.Self)) {}

// --- compound_lookup_on_returned_period_self_parameter.carbon
library "[[@TEST_NAME]]";

interface I(T: Core.Destroy) {
  fn G(self) -> T;
}

fn F[U: Core.Destroy where .Self impls I(.Self)](u: U) {
  // This tests that both `I.G` is accessible and that `Destroy` is preserved;
  // we'd get an error for missing Destroy otherwise since G() returns an
  // initializing expression.
  u.(I(U).G)().(I(U).G)().(I(U).G)();
}

// --- impl_as_rewrite_with_period_self.carbon
library "[[@TEST_NAME]]";

interface Z {
  let Z1: type;
}

class C;
impl C as Z where .Z1 = .Self {}

fn F() {
  C as (Z where .Z1 = C);
}

// --- impl_as_impls_with_period_self.carbon
library "[[@TEST_NAME]]";

interface Z {
  let Z1: type;
}
interface Y {}

class C;
impl C as Z where .Z1 = .Self {}
impl C as Y {}

fn F() {
  C as (Z where .Z1 impls Y);
}

// --- fail_infinite_cycle_identifying_associated_constant_as_impls_type_missing_impls_m.carbon
library "[[@TEST_NAME]]";

interface L { let W: type; }

interface M {}
final impl forall [T: M] T as L where .W = {} {}

interface Z {}

// This is missing `.Self impls M` so the `final impl` is not used, through
// deduction is attempted.
//
// CHECK:STDERR:        ╭─┤ fail_infinite_cycle_identifying_associated_constant_as_impls_type_missing_impls_m.carbon:[[@LINE+11]]:60
// CHECK:STDERR: ->     │ fn F(generic T: L where .W impls Z, a: T.W) -> {} { return a; }
// CHECK:STDERR:        ·                                                ─┬          ┳
// CHECK:STDERR:        · ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛
// CHECK:STDERR:        · ┃ error: cannot implicitly convert expression of type `T.(L.W)` to `{}`
// CHECK:STDERR:        · ┃        [ConversionFailure]
// CHECK:STDERR:        ·                                                 ╰─────────────┤ return type
// CHECK:STDERR:        ·                                                               │ declared here
// CHECK:STDERR:        ·                                                               │ [ReturnTypeDeclaredHere]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(generic T: L where .W impls Z, a: T.W) -> {} { return a; }

// --- infinite_cycle_identifying_associated_constant_as_impls_type.carbon
library "[[@TEST_NAME]]";

interface L { let W: type; }

interface M {}
final impl forall [T: M] T as L where .W = {} {}

interface Z {}

// This can make an infinite cycle in the toolchain:
// 0. `T.W` looks for a witness for `L` in the facet type of `T`
// 1. We identify the facet type of `T` and replace `.Self` with `T` throughout.
// 2. The `.W` becomes `T.W` which is evaluated and does an impl lookup `T as L`.
// 3. We find the final impl for `T: M` and try to convert `T as M`.
// 4. We look for a witness for `M` in the facet type of `T`.
// 5. Go to step 1.
//
// Because the `.W` is part of an `impls` constraint, it is substituted as part
// of identifying.
fn F(generic T: L where .W impls Z and .Self impls M, a: T.W) -> {} { return a; }

// --- fail_infinite_cycle_identifying_associated_constant_in_impls_interface_as_type_missing_m.carbon
library "[[@TEST_NAME]]";

interface L { let W: type; }

interface M {}
final impl forall [T: M] T as L where .W = () {}

interface Z(T: type) {}

// This is missing `.Self impls M` so the `final impl` is not used, through
// deduction is attempted.
//
// CHECK:STDERR:        ╭─┤ fail_infinite_cycle_identifying_associated_constant_in_impls_interface_as_type_missing_m.carbon:[[@LINE+13]]:67
// CHECK:STDERR: ->     │ fn F(generic T: L where .Self impls Z(.W), a: T.W) -> () { return a; }
// CHECK:STDERR:        ·                                                       ─┬          ┳
// CHECK:STDERR:        · ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛
// CHECK:STDERR:        · ┃ error: cannot implicitly convert expression of type `T.(L.W)` to `()`
// CHECK:STDERR:        · ┃        [ConversionFailure]
// CHECK:STDERR:        ·                                                        ╰─────────────┤ return
// CHECK:STDERR:        ·                                                                      │ type
// CHECK:STDERR:        ·                                                                      │ declared
// CHECK:STDERR:        ·                                                                      │ here
// CHECK:STDERR:        ·                                                                      │ [ReturnTypeDeclaredHere]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(generic T: L where .Self impls Z(.W), a: T.W) -> () { return a; }

// --- fail_infinite_cycle_identifying_period_self_in_impls_interface_as_type_missing_m.carbon
library "[[@TEST_NAME]]";

interface L { let W: type; }

interface M {}
final impl forall [T: M] T as L where .W = () {}

interface Z(T: L) {}

// This is missing `.Self impls M` so the `final impl` is not used, through
// deduction is attempted.
//
// CHECK:STDERR:        ╭─┤ fail_infinite_cycle_identifying_period_self_in_impls_interface_as_type_missing_m.carbon:[[@LINE+10]]:70
// CHECK:STDERR: ->     │ fn F(generic T: L where .Self impls Z(.Self), a: T.W) -> () { return a; }
// CHECK:STDERR:        ·                                                          ─┬          ┳
// CHECK:STDERR:        · ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛
// CHECK:STDERR:        · ┃ error: cannot implicitly convert expression of type `T.(L.W)` to `()`
// CHECK:STDERR:        · ┃        [ConversionFailure]
// CHECK:STDERR:        · ╭─────────────────────────────────────────────────────────╯
// CHECK:STDERR:        · │ return type declared here [ReturnTypeDeclaredHere]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(generic T: L where .Self impls Z(.Self), a: T.W) -> () { return a; }

// --- infinite_cycle_identifying_associated_constant_in_impls_interface_as_type.carbon
library "[[@TEST_NAME]]";

interface L { let W: type; }

interface M {}
final impl forall [T: M] T as L where .W = () {}

interface Z(T: type) {}

// This can make an infinite cycle in the toolchain:
// 0. `T.W` looks for a witness for `L` in the facet type of `T`
// 1. We identify the facet type of `T` and replace `.Self` with `T` throughout.
// 2. The `.W` becomes `T.W` which is evaluated and does an impl lookup `T as L`.
// 3. We find the final impl for `T: M` and try to convert `T as M`.
// 4. We look for a witness for `M` in the facet type of `T`.
// 5. Go to step 1.
//
// Because the `.W` is part of an `impls` constraint, it is substituted as part
// of identifying. In this case it is inside a FacetAccessType instruction.
fn F(generic T: L where .Self impls Z(.W) and .Self impls M, a: T.W) -> () { return a; }

// --- fail_infinite_cycle_identifying_associated_constant_in_impls_interface_as_facet_type_missing_m.carbon
library "[[@TEST_NAME]]";

interface L { let W: type; }

interface M {}
final impl forall [T: M] T as L where .W = () {}

interface Y {}
interface Z(T: Y) {}

// This is missing `.Self impls M` so the `final impl` is not used, through
// deduction is attempted.
//
// CHECK:STDERR:        ╭─┤ fail_infinite_cycle_identifying_associated_constant_in_impls_interface_as_facet_type_missing_m.carbon:[[@LINE+10]]:82
// CHECK:STDERR: ->     │ ...c T: L where .W impls Y and .Self impls Z(.W), a: T.W) -> () { return a; }
// CHECK:STDERR:        ·                                                              ─┬          ┳
// CHECK:STDERR:        · ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛
// CHECK:STDERR:        · ┃ error: cannot implicitly convert expression of type `T.(L.W)` to `()`
// CHECK:STDERR:        · ┃        [ConversionFailure]
// CHECK:STDERR:        · ╭─────────────────────────────────────────────────────────────╯
// CHECK:STDERR:        · │ return type declared here [ReturnTypeDeclaredHere]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(generic T: L where .W impls Y and .Self impls Z(.W), a: T.W) -> () { return a; }

// --- infinite_cycle_identifying_associated_constant_in_impls_interface_as_facet_type.carbon
library "[[@TEST_NAME]]";

interface L { let W: type; }

interface M {}
final impl forall [T: M] T as L where .W = () {}

interface Y {}
interface Z(T: Y) {}

// This can make an infinite cycle in the toolchain:
// 0. `T.W` looks for a witness for `L` in the facet type of `T`
// 1. We identify the facet type of `T` and replace `.Self` with `T` throughout.
// 2. The `.W` becomes `T.W` which is evaluated and does an impl lookup `T as L`.
// 3. We find the final impl for `T: M` and try to convert `T as M`.
// 4. We look for a witness for `M` in the facet type of `T`.
// 5. Go to step 1.
//
// Because the `.W` is part of an `impls` constraint, it is substituted as part
// of identifying. In this case it is inside a FacetValue instruction, which is
// converting it to `Y`.
fn F(generic T: L where .W impls Y and .Self impls Z(.W) and .Self impls M, a: T.W) -> () { return a; }

// --- fail_todo_specific_resolves_final_impl_while_collecting_witnesses.carbon
library "[[@TEST_NAME]]";

interface L { let L1: type; }

interface M {}
final impl forall [T: M] T as L where .L1 = () {}

interface Y { let Y1: L; }
class C(U: Y, v: U.Y1.L1) {
  // The type `U.Y1.L1` remains symbolic here, since we don't know that `U.Y1`
  // impls `M` and can't use the `final impl` above. So `C1` is a symbolic type
  // in the self specific.
  alias C1 = U.Y1.L1;
}

// When we form the specific `C(T, ())` for the return type, we replace `U`
// with `T` which knows that `.Y1 impls M`. This means `T.Y1.L1 = ()` so
// `C(T, ()).C1 = ()`.
//
// However while forming that specific we must convert `T` to `Y` which does
// the lookup `T as Y`. This identifies the type of `T` to collect witnesses
// (like `.Y1 impls M`). But we also collect the witness
// `C(.Self, ()) impls M` which forms the specific `C(T, ())`.
//
// During the collection of witnesses, we prevent cycles by preventing witnesses
// that are substituted to replace `.Self` from evaluating. That means the
// specific `C(T, ())` is formed without being able to use the `final impl` to
// resolve the access of `C(T, ()).C1` which would remain symbolic.
//
// This creates a bug in the toolchain since the specific is now wrong and we're
// unable to get the concrete value of `C(T, ()).C1`.
fn F(generic T: Y where .Y1 impls M and C(.Self, ()) impls M) -> C(T, ()).C1 {
  // CHECK:STDERR:        ╭─┤ fail_todo_specific_resolves_final_impl_while_collecting_witnesses.carbon:[[@LINE+16]]:10
  // CHECK:STDERR:        │ fn F(generic T: Y where .Y1 impls M and C(.Self, ()) impls M) -> C(T, ()).C1 {
  // CHECK:STDERR:        ·                                                                  ┬──────────
  // CHECK:STDERR:        ·                                                                  ╰──┤ return
  // CHECK:STDERR:        ·                                                                     │ type
  // CHECK:STDERR:        ·                                                                     │ declared
  // CHECK:STDERR:        ·                                                                     │ here
  // CHECK:STDERR:        ·                                                                     │ [ReturnTypeDeclaredHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   return ();
  // CHECK:STDERR:        ·          ┳━
  // CHECK:STDERR:        ·          ┗━━┫ error: cannot implicitly convert expression of type `()` to
  // CHECK:STDERR:        ·             ┃        `T.(Y.Y1).(L.L1)`
  // CHECK:STDERR:        ·             ┃        [ConversionFailure]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  return ();
}

// --- concrete_access_witness_m_in_extend_constraint.carbon
library "[[@TEST_NAME]]";

interface L { let W: type; }

interface M {}
final impl forall [T: M] T as L where .W = () {}

interface Z(Z1: type) {}

class C(C1: type);

// Should pass. `.W` can resolve to `()` immediately through the type of `.Self`
// (since the type of `.Self` contains `M`) and the `final impl`. So we can get
// a witness for `C(())` from `T`.
fn I(generic T: (L & M) where C(.W) impls Z(.Self)) {
  C(()) as Z(T);
}

// --- concrete_access_witness_m_in_extend_constraint_compound_access.carbon
library "[[@TEST_NAME]]";

interface L { let W: type; }

interface M {}
final impl forall [T: M] T as L where .W = () {}

interface Z(Z1: type) {}

class C(C1: type);

// Should pass. `.W` can resolve to `()` immediately through the type of `.Self`
// (since the type of `.Self` contains `M`) and the `final impl`. So we can get
// a witness for `C(())` from `T`.
fn I(generic T: (L & M) where C(.Self.(L.W)) impls Z(.Self)) {
  C(()) as Z(T);
}

// --- concrete_access_witness_m_in_impls_interface.carbon
library "[[@TEST_NAME]]";

interface L { let W: type; }

interface M {}
final impl forall [T: M] T as L where .W = () {}

interface Z(Z1: type) {}

class C(C1: type);

// Should pass. `.W` can resolve to `()` immediately through the type of `.Self`
// (since the type of `.Self` contains `M`) and the `final impl`. So we can get
// a witness for `C(())` from `T`.
fn H(generic T: (L where .Self impls M) where C(.W) impls Z(.Self)) {
  C(()) as Z(T);
}

// --- concrete_access_witness_m_in_impls_constraint.carbon
library "[[@TEST_NAME]]";

interface L { let W: type; }

interface M {}
constraint GivesM { require impls M; }
final impl forall [T: M] T as L where .W = () {}

interface Z(Z1: type) {}

class C(C1: type);

// Should pass. `.W` can resolve to `()` immediately through the type of `.Self`
// (since the type of `.Self` contains `M`) and the `final impl`. So we can get
// a witness for `C(())` from `T`.
fn H(generic T: (L where .Self impls GivesM) where C(.W) impls Z(.Self)) {
  C(()) as Z(T);
}

// --- concrete_access_witness_m_in_type_impls_interface.carbon
library "[[@TEST_NAME]]";

interface L { let W: type; }

interface M {}
final impl forall [T: M] T as L where .W = () {}

interface Z(Z1: type) {}

class C(C1: type);
class D(D1: type);

// Should pass. `.(L.W)` can resolve to `()` immediately through the type of
// `D(.Self)` (since we know `D(.Self)` impls `M`) and the `final impl` as `L`.
// So we can get a witness for `C(())` from `T`.
fn H(generic T: (type where D(.Self) impls M) where C(D(.Self).(L.W)) impls Z(.Self)) {
  C(()) as Z(T);
}

// --- concrete_access_witness_m_in_type_impls_constraint.carbon
library "[[@TEST_NAME]]";

interface L { let W: type; }

interface M {}
constraint GivesM { require impls M; }
final impl forall [T: M] T as L where .W = () {}

interface Z(Z1: type) {}

class C(C1: type);
class D(D1: type);

// Should pass. `.(L.W)` can resolve to `()` immediately through the type of
// `D(.Self)` (since we know `D(.Self)` impls `M`) and the `final impl` as `L`.
// So we can get a witness for `C(())` from `T`.
fn H(generic T: (type where D(.Self) impls GivesM) where C(D(.Self).(L.W)) impls Z(.Self)) {
  C(()) as Z(T);
}

// --- concrete_access_witness_m_in_earlier_requirement.carbon
library "[[@TEST_NAME]]";

interface L { let W: type; }

interface M {}
final impl forall [T: M] T as L where .W = () {}

interface Z(Z1: type) {}

class C(C1: type);

// Should pass. `.W` can resolve to `()` immediately through the type of `.Self`
// (since the type of `.Self` contains `M`) and the `final impl`. So we can get
// a witness for `C(())` from `T`.
fn G(generic T: L where .Self impls M and C(.W) impls Z(.Self)) {
  C(()) as Z(T);
}

// --- concrete_access_witness_generic_m_in_extend_constraint.carbon
library "[[@TEST_NAME]]";

interface L(L1: type) { let W: type; }

interface M(M1: type) {}
final impl forall [U: type, T: M(U)] T as L(U) where .W = () {}

interface Z(Z1: type) {}

class C(C1: type);

// Should pass. `.W` can resolve to `()` immediately through the type of `.Self`
// (since the type of `.Self` contains `M`) and the `final impl`. So we can get
// a witness for `C(())` from `T`.
fn H(generic T: (L(.Self) & M(.Self)) where C(.W) impls Z(.Self)) {
  C(()) as Z(T);
}

// --- fail_todo_concrete_access_witness_generic_m_in_extend_constraint_compound_access.carbon
library "[[@TEST_NAME]]";

interface L(L1: type) { let W: type; }

interface M(M1: type) {}
final impl forall [U: type, T: M(U)] T as L(U) where .W = () {}

interface Z(Z1: type) {}

class C(C1: type);

// Should pass. `.W` can resolve to `()` immediately through the type of `.Self`
// (since the type of `.Self` contains `M`) and the `final impl`. So we can get
// a witness for `C(())` from `T`.
//
// TODO: We have a witness for `L(.Self: type)` but we need a witness for
// `L(.Self: (L(.Self: type) & M(.Self: type)))`, so this fails to convert.
// CHECK:STDERR:        ╭─┤ fail_todo_concrete_access_witness_generic_m_in_extend_constraint_compound_access.carbon:[[@LINE+16]]:47
// CHECK:STDERR: ->     │ ...ric T: (L(.Self) & M(.Self)) where C(.Self.(L(.Self).W)) impls Z(.Self)) {
// CHECK:STDERR:        ·                                         ━━┳━━ ┬───────────
// CHECK:STDERR:        ·                                           ┗━━━━━━┫ error: cannot convert type
// CHECK:STDERR:        ·                                               │  ┃        `.Self` that
// CHECK:STDERR:        ·                                               │  ┃        implements
// CHECK:STDERR:        ·                                               │  ┃        `L(.Self) & M(.Self)`
// CHECK:STDERR:        ·                                               │  ┃        into type implementing
// CHECK:STDERR:        ·                                               │  ┃        `L(.Self)`
// CHECK:STDERR:        ·                                               │  ┃        [ConversionFailureFacetToFacet]
// CHECK:STDERR:        ·                                               ╰────┤ in order to access the
// CHECK:STDERR:        ·                                                    │ member of its impl of
// CHECK:STDERR:        ·                                                    │ `L(.Self)`
// CHECK:STDERR:        ·                                                    │ [AccessingMemberOfImpl]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn H(generic T: (L(.Self) & M(.Self)) where C(.Self.(L(.Self).W)) impls Z(.Self)) {
  C(()) as Z(T);
}

// --- fail_todo_concrete_access_witness_generic_m_in_impls_interface.carbon
library "[[@TEST_NAME]]";

interface L(L1: type) { let W: type; }

interface M(M1: type) {}
final impl forall [U: type, T: M(U)] T as L(U) where .W = () {}

interface Z(Z1: type) {}

class C(C1: type);

// Should pass. `.W` can resolve to `()` immediately through the type of `.Self`
// (since the type of `.Self` contains `M`) and the `final impl`. So we can get
// a witness for `C(())` from `T`.
//
// TODO: The `.W` contains `.Self: L(.Self: type)`. Notably the `.Self` in the
// specific of `L` has type `type`. When we find the `final impl` we deduce `U`
// as `.Self: type` and need a witness for `M(.Self: type)`. But we have a
// witness for `M(.Self: L(.Self: type))` instead, so we don't use the impl.
// The test passes if we write `.W` as `.Self.(L(.Self).W)` instead.
fn H(generic T: (L(.Self) where .Self impls M(.Self)) where C(.W) impls Z(.Self)) {
  // CHECK:STDERR:        ╭─┤ fail_todo_concrete_access_witness_generic_m_in_impls_interface.carbon:[[@LINE+7]]:9
  // CHECK:STDERR: ->     │   C(()) as Z(T);
  // CHECK:STDERR:        ·         ━━━┳━━━
  // CHECK:STDERR:        ·            ┗━━┫ error: cannot convert type `C(())` into type implementing `Z(T)`
  // CHECK:STDERR:        ·               ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  C(()) as Z(T);
}

// --- fail_todo_concrete_access_witness_generic_m_in_impls_constraint.carbon
library "[[@TEST_NAME]]";

interface L(L1: type) { let W: type; }

interface M(M1: type) {}
constraint GivesM(M1: type) { require impls M(M1); }
final impl forall [U: type, T: M(U)] T as L(U) where .W = () {}

interface Z(Z1: type) {}

class C(C1: type);

// Should pass. `.W` can resolve to `()` immediately through the type of `.Self`
// (since the type of `.Self` contains `M`) and the `final impl`. So we can get
// a witness for `C(())` from `T`.
//
// TODO: The `.W` contains `.Self: L(.Self: type)`. Notably the `.Self` in the
// specific of `L` has type `type`. When we find the `final impl` we deduce `U`
// as `.Self: type` and need a witness for `M(.Self: type)`. But we have a
// witness for `M(.Self: L(.Self: type))` instead, so we don't use the impl.
// The test passes if we write `.W` as `.Self.(L(.Self).W)` instead.
fn H(generic T: (L(.Self) where .Self impls GivesM(.Self)) where C(.W) impls Z(.Self)) {
  // CHECK:STDERR:        ╭─┤ fail_todo_concrete_access_witness_generic_m_in_impls_constraint.carbon:[[@LINE+7]]:9
  // CHECK:STDERR: ->     │   C(()) as Z(T);
  // CHECK:STDERR:        ·         ━━━┳━━━
  // CHECK:STDERR:        ·            ┗━━┫ error: cannot convert type `C(())` into type implementing `Z(T)`
  // CHECK:STDERR:        ·               ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  C(()) as Z(T);
}

// --- concrete_access_witness_generic_m_in_type_impls_interface.carbon
library "[[@TEST_NAME]]";

interface L(L1: type) { let W: type; }

interface M(M1: type) {}
final impl forall [U: type, T: M(U)] T as L(U) where .W = () {}

interface Z(Z1: type) {}

class C(C1: type);
class D(D1: type);

// Should pass. `.W` can resolve to `()` immediately through the type of `.Self`
// (since the type of `.Self` contains `M`) and the `final impl`. So we can get
// a witness for `C(())` from `T`.
fn H(generic T: (L(.Self) where D(.Self) impls M(.Self)) where C(D(.Self).(L(.Self).W)) impls Z(.Self)) {
  C(()) as Z(T);
}

// --- concrete_access_witness_generic_m_in_type_impls_constraint.carbon
library "[[@TEST_NAME]]";

interface L(L1: type) { let W: type; }

interface M(M1: type) {}
constraint GivesM(M1: type) { require impls M(M1); }
final impl forall [U: type, T: M(U)] T as L(U) where .W = () {}

interface Z(Z1: type) {}

class C(C1: type);
class D(D1: type);

// Should pass. `.W` can resolve to `()` immediately through the type of `.Self`
// (since the type of `.Self` contains `M`) and the `final impl`. So we can get
// a witness for `C(())` from `T`.
fn H(generic T: (L(.Self) where D(.Self) impls GivesM(.Self)) where C(D(.Self).(L(.Self).W)) impls Z(.Self)) {
  C(()) as Z(T);
}

// --- fail_todo_concrete_access_witness_generic_m_in_earlier_requirement.carbon
library "[[@TEST_NAME]]";

interface L(L1: type) { let W: type; }

interface M(M1: type) {}
final impl forall [U: type, T: M(U)] T as L(U) where .W = () {}

interface Z(Z1: type) {}

class C(C1: type);

// Should pass. `.W` can resolve to `()` immediately through the type of `.Self`
// (since the type of `.Self` contains `M`) and the `final impl`. So we can get
// a witness for `C(())` from `T`.
//
// TODO: The `.W` contains `.Self: L(.Self: type)`. Notably the `.Self` in the
// specific of `L` has type `type`. When we find the `final impl` we deduce `U`
// as `.Self: type` and need a witness for `M(.Self: type)`. But we have a
// witness for `M(.Self: L(.Self: type))` instead, so we don't use the impl.
// The test passes if we write `.W` as `.Self.(L(.Self).W)` instead.
fn H(generic T: L(.Self) where .Self impls M(.Self) and C(.W) impls Z(.Self)) {
  // CHECK:STDERR:        ╭─┤ fail_todo_concrete_access_witness_generic_m_in_earlier_requirement.carbon:[[@LINE+7]]:9
  // CHECK:STDERR: ->     │   C(()) as Z(T);
  // CHECK:STDERR:        ·         ━━━┳━━━
  // CHECK:STDERR:        ·            ┗━━┫ error: cannot convert type `C(())` into type implementing `Z(T)`
  // CHECK:STDERR:        ·               ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  C(()) as Z(T);
}

// --- fail_todo_concrete_access_witness.carbon
library "[[@TEST_NAME]]";

interface L { let W: type; }

interface M {}
final impl forall [T: M] T as L where .W = () {}

interface Z(Z1: type) {}

class C(C1: type);

// This does not pass because `.W` can't resolve to `()` where it is written.
// The fact that `T impls M` comes later in the facet type. And we don't allow
// `.W` to evaluate to `()` later when identifying the type of `T` to look for a
// witness for `C(()) as Z(T)` in order to avoid cycles.
//
// TODO: We would like this to pass though, without introducing an infinite
// cycle that identifies `T`, which deduces `T: M` for the `impl`, which
// identifies `T`. See TODO in CollectFacetWitnessSources for ideas.
fn F(generic T: L where C(.W) impls Z(.Self) and .Self impls M) {
  // CHECK:STDERR:        ╭─┤ fail_todo_concrete_access_witness.carbon:[[@LINE+7]]:9
  // CHECK:STDERR: ->     │   C(()) as Z(T);
  // CHECK:STDERR:        ·         ━━━┳━━━
  // CHECK:STDERR:        ·            ┗━━┫ error: cannot convert type `C(())` into type implementing `Z(T)`
  // CHECK:STDERR:        ·               ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  C(()) as Z(T);
}

// --- fail_period_self_in_class_argument.carbon
library "[[@TEST_NAME]]";

class C(T: type);

// CHECK:STDERR:        ╭─┤ fail_period_self_in_class_argument.carbon:[[@LINE+7]]:17
// CHECK:STDERR: ->     │ fn F(generic _: C(.Self)) {}
// CHECK:STDERR:        ·                 ━━━━┳━━━
// CHECK:STDERR:        ·                     ┗━━┫ error: `.Self` used in a type that is not a facet type
// CHECK:STDERR:        ·                        ┃        [PeriodSelfInNonFacetType]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(generic _: C(.Self)) {}

// --- fail_period_self_in_class_argument_in_where.carbon
library "[[@TEST_NAME]]";

class C(T: type);

// CHECK:STDERR:        ╭─┤ fail_period_self_in_class_argument_in_where.carbon:[[@LINE+17]]:17
// CHECK:STDERR: ->     │ fn F(generic _: C(.Self) where type == type) {}
// CHECK:STDERR:        ·                 ┳━━━━━━━
// CHECK:STDERR:        ·                 ┗━━┫ error: left argument of `where` operator must be a facet
// CHECK:STDERR:        ·                    ┃        type
// CHECK:STDERR:        ·                    ┃        [WhereOnNonFacetType]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
// CHECK:STDERR:        ╭─┤ fail_period_self_in_class_argument_in_where.carbon:[[@LINE+9]]:32
// CHECK:STDERR: ->     │ fn F(generic _: C(.Self) where type == type) {}
// CHECK:STDERR:        ·                                ┳━━━━━━━━━━━
// CHECK:STDERR:        ·                                ┗━━┫ error: constraint in `where` clause without
// CHECK:STDERR:        ·                                   ┃        a designator; expected `.Self` or a
// CHECK:STDERR:        ·                                   ┃        member access like `.M`
// CHECK:STDERR:        ·                                   ┃        [WhereWithoutDesignator]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(generic _: C(.Self) where type == type) {}

// --- fail_period_self_in_interface_argument_in_class_argument.carbon
library "[[@TEST_NAME]]";

class C(T: type);
interface Z(T: type);

// CHECK:STDERR:        ╭─┤ fail_period_self_in_interface_argument_in_class_argument.carbon:[[@LINE+7]]:17
// CHECK:STDERR: ->     │ fn F(generic _: C(Z(.Self))) {}
// CHECK:STDERR:        ·                 ━━━━━┳━━━━━
// CHECK:STDERR:        ·                      ┗━━┫ error: `.Self` used in a type that is not a facet type
// CHECK:STDERR:        ·                         ┃        [PeriodSelfInNonFacetType]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(generic _: C(Z(.Self))) {}

// --- fail_period_self_in_interface_generic_argument.carbon
library "[[@TEST_NAME]]";

interface Z {
  let Z1: type;
}
interface Y(T: type) {
  // The type here is `Z where .Z1 = ()` with a thawed `.Self` in the access of `.Z1`.
  let Y1: Z where .Z1 = ();
  // If freezing `.Self` recurses into nested `where` facet types, the type here
  // ends up being `Z where .Z1 = ()` with a frozen `.Self` in the access of
  // `.Z1`, which would fail to convert to the type of `Y1`.
  eval fn YF() -> T;
}

// We don't get an error that .YF() can't convert to .Y1. But we do find
// a where expression on the RHS of a where expression.
// CHECK:STDERR:        ╭─┤ fail_period_self_in_interface_generic_argument.carbon:[[@LINE+13]]:49
// CHECK:STDERR: ->     │ fn F(generic _: Y(Z where .Z1 = ()) where .Y1 = .YF());
// CHECK:STDERR:        ·                 ────────────┬────────────       ┳━━━━
// CHECK:STDERR:        ·                             │                   ┗━━┫ error: found `where`
// CHECK:STDERR:        ·                             │                      ┃        expression nested on
// CHECK:STDERR:        ·                             │                      ┃        the right-hand side
// CHECK:STDERR:        ·                             │                      ┃        of `where`
// CHECK:STDERR:        ·                             │                      ┃        [NestedWhereInsideWhere]
// CHECK:STDERR:        ·                             ╰────────────────────────┤ on right-hand side of
// CHECK:STDERR:        ·                                                      │ `where` here
// CHECK:STDERR:        ·                                                      │ [NestedWhereInsideWhereOuterNote]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(generic _: Y(Z where .Z1 = ()) where .Y1 = .YF());

// --- period_self_in_function_generic_argument.carbon
library "[[@TEST_NAME]]";

interface Z {
  let Z1: type;
}
interface Y {
  eval fn Y1(generic T: type) -> type;
}

// This uses the generic binding `T` to form symbolic instructions
// inside the `where` expression. It also contains `.Self`. We don't
// propagate `.Self` dependencies in the `where` expression up to the
// impl's eval block, but we do need to propagate this symbolic call
// to `T.Y1`.
//@dump-sem-ir-begin
impl forall [T: Y] T as Z where .Z1 = T.Y1(.Self) {}
//@dump-sem-ir-end

impl () as Y {
  eval fn Y1(generic _: type) -> type {
    return Self;
  }
}
fn F() {
  () as (Z where .Z1 = ());
}

// --- lookups_outside_period_self_type_find_final_witness.carbon
library "[[@TEST_NAME]]";

interface Z {}
impl () as Z {}

interface Y { let Y1: type; }
final impl forall [T: Z] T as Y where .Y1 = () {}

interface X(U: Z) {}
class Other(T: type) {}

constraint N {
  extend require impls Z;
  require Other(Self) impls Y;
}

// `X` needs a value of type `Z`. `Y1` has been set to `()` which impls
// `Z`.
//
// The named constraint `N` provides multiple required impls constraints.
// The `Other(Self) impls Y` constraint in the type of `.Self` shouldn't
// interfere with our ability to find the value of `.Y1` from the final
// impl.
fn F(_: N where .Self impls X(.Self.(Y.Y1))) {}

// --- type_with_witness_of_self.carbon
library "[[@TEST_NAME]]";

interface I {
  let I1: type;
  let I2: I1;
}
interface J(T: type, U: T) {
  let J1: type;
}
constraint N {
  require impls I;
  // The type of `U` is `Self.(I.I1)` here. That is, an access through a
  // witness for `Self as I`. When we identify a facet type containing `N`
  // we will replace `Self` in the type of `U`, which will rebuild a
  // modified witness.
  require impls J(Self.(I.I1), Self.(I.I2));
}
fn F(generic S: N) {
  // This makes a specific for `J` with `S` in all the same places as `Self`
  // exists in the constraint `N`.
  //
  // Then we convert `S` to it. To find a witness we identify `N` and replace
  // all the `Self` with `S`, which should give us the same specific interface
  // for `J`.
  //
  // This test is notable because it puts `Self` in the _type_ of `I2` inside a
  // witness for I (inside an access of `I1`), and thus in the type of the `U`
  // parameter. So when we replace all `Self` with `S` during identify to form
  // the specific interface of `J`, we must be sure to substitute witnesses in
  // the type of `U` or the witness (and access) coming from the facet type
  // written on the RHS of the `as` will not match.
  //
  S as J(S.(I.I1), S.(I.I2));
}

// --- access_in_rewrite_lhs_with_period_self_in_specific.carbon
library "[[@TEST_NAME]]";

interface J { let Y: type; }
interface I(V: J) { let X: type; }
final impl forall [T: J] T as I(T) where .X = () {}

constraint N {
  extend require impls J;
  // The specific of I holds a FacetValue with a witness `Self as J`, which
  // gets replaced with `.Self as J`
  extend require impls I(Self);
}

// T.Y performs an access lookup into the facet type of T, which walks
// through each rewrite constraint. The `.X` can be replaced by `()` via
// the final impl, but shouldn't cause a crash or diagnostics.
fn F[T: N where .X = ()]() -> T.Y;

// --- access_in_rewrite_lhs_with_period_self_in_nested_specific.carbon
library "[[@TEST_NAME]]";

interface J { let Y: type; }
class C(T: type) {}
interface I(V: type) { let X: type; }
final impl forall [T: J] T as I(C(T)) where .X = () {}

constraint N {
  extend require impls J;
  // This puts `Self` into a nested specific in the type of `.Self` when
  // `N` is on the LHS of `where`. Identifying the type of `.Self` means
  // constructing nested specifics as a result.
  extend require impls I(C(Self));
}

// T.Y performs an access lookup into the facet type of T, which walks
// through each rewrite constraint. The `.X` can be replaced by `()` via
// the final impl, but shouldn't cause a crash or diagnostics.
fn F[T: N where .X = ()]() -> T.Y;

// --- access_in_rewrite_lhs_with_period_self_pointer_final_witness_in_specific.carbon
library "[[@TEST_NAME]]";

interface K {}
interface J { let Y: type; }
interface I(V: K) { let X: type; }

constraint N {
  extend require impls J;
  require Self* impls K;
  extend require impls I(Self*);
}

final impl forall [T: type] T* as K {}
final impl forall [T: J] T as I(T*) where .X = () {}

// T.Y performs an access lookup into the facet type of T, which walks
// through each rewrite constraint. The `.X` can be replaced by `()` via
// the final impl, but shouldn't cause a crash or diagnostics.
fn F[T: N where .X = ()]() -> T.Y;

// --- access_through_single_extended_interface.carbon
library "[[@TEST_NAME]]";

interface I { let I1: type; let I2: type; }

final impl forall [T: type] T as I where .I1 = {} and .I2 = () {}

interface Tuple {}
impl () as Tuple {}
interface J(T: Tuple) {}

// .I2 is an access into the single extended interface, which has the same
// shape as for an `impl as` facet type. The .I2 access needs to find the
// final impl saying `.I2 = ()` above for J(.I2) to be valid.
fn F(T: I where .I1 impls J(.I2));

// --- period_self_cycle_during_eval.carbon
library "[[@TEST_NAME]]";

interface I(V: type) {}
class NeedI(T: I(())) {}
impl forall [T: type] T as I(()) {}

constraint N {
  extend require impls I(NeedI(Self));
}

// When we evaluate `NeedI(.Self)` we do a lookup for `.Self as I(())`.
// If eval identifies the type of `.Self`, causing evaluation, it will
// cycle back into the same lookup again, which repeats forever.
fn F(_: N where .Self impls I(NeedI(.Self)));

// --- period_self_cycle_through_deduce_during_eval.carbon
library "[[@TEST_NAME]]";

interface K {}
impl () as K {}
interface J(V: K) {}

// If T impls J(()) then Wrapper(T) impls K.
class Wrapper(T: type) {}
final impl forall [T: J(())] Wrapper(T) as K {}

constraint N {
  require Wrapper(Self) impls K;
  extend require impls J(Wrapper(Self));
}

final impl forall [T: type] T as J(()) {}

interface I(T: J(())) {}
// This requires the final impl `T as J(())` to satisfy the requirements of
// I which require `.Self impls J(())`.
//
// When we look in the type of `.Self` we find `.Self as J(Wrapper(.Self))`
// with J requiring `Wrapper(.Self) impls K`. We have an impl for
// `Wrapper(T) as K` but it does deduction and requires `T impls J(())`, so
// this causes a query of `.Self as J(())`. This was the original query we
// started with in the evaluation of the facet type, which will repeat
// causing a cycle through deduction during evaluation.
//
// This cycle is avoided if we look for the final impl before trying the
// type of `.Self`, and we don't try to identify the facet type of `.Self`.
fn F(_: N where .Self impls I(.Self));

// --- fail_todo_different_view_of_early_rewrites_through_period_self.carbon
library "[[@TEST_NAME]]";

interface Z {
  let Z1: type;
  let Z2: type;
  let Z3: type;
  let Z4: type;
}
class C(T: Z) {
  alias C1 = T.(Z.Z1);
  alias C2 = T.(Z.Z2);
}
interface Expected(U: type) {}
impl forall [T: type] T as Expected(T) {}
class SameType(U: type, T: Expected(U)) {}

// `.Z1` is set before `C(.Self).C1`, and `.Z2` is set before `C(.Self).C2`.
// Resolving `C(.Self)`'s definition at `.Z3` evaluates both `C1` and `C2`
// before `.Z2 = {}` is in `where_stack`, so `.Z4` sees a stale `C2` if
// the lack of early rewrites is baked into the specific definition of
// `C(.Self)`.
// CHECK:STDERR:        ╭─┤ fail_todo_different_view_of_early_rewrites_through_period_self.carbon:[[@LINE+15]]:44
// CHECK:STDERR:        │ class SameType(U: type, T: Expected(U)) {}
// CHECK:STDERR:        ·       ────┬───
// CHECK:STDERR:        ·           ╰──┤ while deducing parameters of generic declared here
// CHECK:STDERR:        ·              │ [DeductionGenericHere]
// CHECK:STDERR:        ┆
// CHECK:STDERR: ->     │ fn F(generic _: Z where .Z1 = () and .Z3 = SameType((), C(.Self).C1) and
// CHECK:STDERR:        ·                                            ┳━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                                            ┗━━┫ error: cannot convert type
// CHECK:STDERR:        ·                                               ┃        `.(Z.Z1)` into type
// CHECK:STDERR:        ·                                               ┃        implementing
// CHECK:STDERR:        ·                                               ┃        `Expected(())`
// CHECK:STDERR:        ·                                               ┃        [ConversionFailureTypeToFacet]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(generic _: Z where .Z1 = () and .Z3 = SameType((), C(.Self).C1) and
                        // CHECK:STDERR:        ╭─┤ fail_todo_different_view_of_early_rewrites_through_period_self.carbon:[[@LINE+15]]:44
                        // CHECK:STDERR:        │ class SameType(U: type, T: Expected(U)) {}
                        // CHECK:STDERR:        ·       ────┬───
                        // CHECK:STDERR:        ·           ╰──┤ while deducing parameters of generic declared here
                        // CHECK:STDERR:        ·              │ [DeductionGenericHere]
                        // CHECK:STDERR:        ┆
                        // CHECK:STDERR: ->     │                         .Z2 = {} and .Z4 = SameType({}, C(.Self).C2)) {}
                        // CHECK:STDERR:        ·                                            ┳━━━━━━━━━━━━━━━━━━━━━━━━
                        // CHECK:STDERR:        ·                                            ┗━━┫ error: cannot convert type
                        // CHECK:STDERR:        ·                                               ┃        `.(Z.Z2)` into type
                        // CHECK:STDERR:        ·                                               ┃        implementing
                        // CHECK:STDERR:        ·                                               ┃        `Expected({})`
                        // CHECK:STDERR:        ·                                               ┃        [ConversionFailureTypeToFacet]
                        // CHECK:STDERR:        ╰────
                        // CHECK:STDERR:
                        .Z2 = {} and .Z4 = SameType({}, C(.Self).C2)) {}

// --- type_equality_across_early_rewrites.carbon
library "[[@TEST_NAME]]";

interface Z {
  let Z1: type;
  let Z2: type;
  let Z3: type;
}
class C(T: Z) {
  alias C1 = T.(Z.Z2);
}
interface Expected(U: type) {}
impl forall [T: type] T as Expected(T) {}
class SameType(U: type, T: Expected(U)) {}

// `C(.Self)` is formed before `.Z2 = ()`, and then again after. It should
// be the same type in both places, which means the specific for `C(.Self)`
// is the _same_ specific in both places.
//
// Note the specific contains a reference to `.Z2` in its definition, which
// could see a different value before vs after `.Z2` is set.
fn F(generic _: Z where .Z1 = C(.Self) and .Z2 = () and
                        .Z3 = SameType(.Z1, C(.Self))) {}

// --- fail_todo_same_specific_with_period_self_in_different_facet_types.carbon
library "[[@TEST_NAME]]";

interface Z {
  let Z1: type;
  let Z2: type;
}
class C(T: Z) {
  alias C1 = T.(Z.Z1);
}
interface Expected(U: type) {}
impl forall [T: type] T as Expected(T) {}
class SameType(U: type, T: Expected(U)) {}

// Both facet types attempt to resolve `C(.Self).C1` to their own `.Z1`
// value during the `where` clause. But that can't cause us to fix the
// specific `C(.Self)` to always contain a concrete value, which gets used
// for `.C1` across both facet types.
// CHECK:STDERR:        ╭─┤ fail_todo_same_specific_with_period_self_in_different_facet_types.carbon:[[@LINE+15]]:44
// CHECK:STDERR:        │ class SameType(U: type, T: Expected(U)) {}
// CHECK:STDERR:        ·       ────┬───
// CHECK:STDERR:        ·           ╰──┤ while deducing parameters of generic declared here
// CHECK:STDERR:        ·              │ [DeductionGenericHere]
// CHECK:STDERR:        ┆
// CHECK:STDERR: ->     │ fn F(generic _: Z where .Z1 = () and .Z2 = SameType((), C(.Self).C1)) {}
// CHECK:STDERR:        ·                                            ┳━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                                            ┗━━┫ error: cannot convert type
// CHECK:STDERR:        ·                                               ┃        `.(Z.Z1)` into type
// CHECK:STDERR:        ·                                               ┃        implementing
// CHECK:STDERR:        ·                                               ┃        `Expected(())`
// CHECK:STDERR:        ·                                               ┃        [ConversionFailureTypeToFacet]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(generic _: Z where .Z1 = () and .Z2 = SameType((), C(.Self).C1)) {}
// CHECK:STDERR:        ╭─┤ fail_todo_same_specific_with_period_self_in_different_facet_types.carbon:[[@LINE+15]]:44
// CHECK:STDERR:        │ class SameType(U: type, T: Expected(U)) {}
// CHECK:STDERR:        ·       ────┬───
// CHECK:STDERR:        ·           ╰──┤ while deducing parameters of generic declared here
// CHECK:STDERR:        ·              │ [DeductionGenericHere]
// CHECK:STDERR:        ┆
// CHECK:STDERR: ->     │ fn G(generic _: Z where .Z1 = {} and .Z2 = SameType({}, C(.Self).C1)) {}
// CHECK:STDERR:        ·                                            ┳━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                                            ┗━━┫ error: cannot convert type
// CHECK:STDERR:        ·                                               ┃        `.(Z.Z1)` into type
// CHECK:STDERR:        ·                                               ┃        implementing
// CHECK:STDERR:        ·                                               ┃        `Expected({})`
// CHECK:STDERR:        ·                                               ┃        [ConversionFailureTypeToFacet]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn G(generic _: Z where .Z1 = {} and .Z2 = SameType({}, C(.Self).C1)) {}

// --- redeclarations_with_period_self_in_specific_args.carbon
library "[[@TEST_NAME]]";

interface Z {
  let Z1: type;
  let Z2: type;
}
class C(T: Z) {
  alias C1 = T.(Z.Z1);
}

// Redeclaration matching checks that two identical `where` clauses produce
// the same `DeclaredFacetType`, which means the specific `C(.Self)` must
// be the same specific in both cases. This could break if we attempted to
// tag specifics to allow them to differ between `where` clauses.
fn F(generic _: Z where .Z2 = C(.Self));
fn F(generic _: Z where .Z2 = C(.Self)) {}

// --- todo_fail_should_not_cache_early_impls_in_impl_lookup.carbon
library "[[@TEST_NAME]]";

interface X {}
interface Y {}
interface Z { let Z1: type; }
final impl forall [T: X] T as Y {}
class NeedY(T: Y) {}

// `.Self impls X` lets us use the `final impl` to lookup `.Self as Y`. A
// naive implementation may cache the lookup result for `.Self as Y`
// allowing future queries of the same shape to pass when they should not.
fn F(generic _: Z where .Self impls X and .Z1 = NeedY(.Self)) {}

// `.Self` doesn't implement `X` here, so `.Self as Y` should fail.
fn G(generic _: Z where .Z1 = NeedY(.Self)) {}

// --- fail_todo_should_not_cache_early_rewrites_in_impl_lookup.carbon
library "[[@TEST_NAME]]";

interface Z {
  let Z1: type;
  let Z2: type;
}
interface Y(V: type) {}
final impl forall [T: Z] T as Y(T.Z1) {}
class NeedY(T: Y(())) {}

// `.Z1 = ()` lets us use the `final impl` to lookup `.Self as Y(())`. A
// naive implementation may cache the lookup result for `.Self as Y(())`
// allowing future queries of the same shape to pass when they should not.
// TODO: This part should pass.
// CHECK:STDERR:        ╭─┤ fail_todo_should_not_cache_early_rewrites_in_impl_lookup.carbon:[[@LINE+16]]:50
// CHECK:STDERR:        │ class NeedY(T: Y(())) {}
// CHECK:STDERR:        ·             ────┬───
// CHECK:STDERR:        ·                 ╰──┤ initializing generic parameter `T` declared here
// CHECK:STDERR:        ·                    │ [InitializingGenericParam]
// CHECK:STDERR:        ┆
// CHECK:STDERR: ->     │ fn F(generic _: Z where .Z1 = () and .Z2 = NeedY(.Self)) {}
// CHECK:STDERR:        ·                                                  ┳━━━━
// CHECK:STDERR:        ·                                                  ┗━━┫ error: cannot convert type
// CHECK:STDERR:        ·                                                     ┃        `.Self` that
// CHECK:STDERR:        ·                                                     ┃        implements `Z` into
// CHECK:STDERR:        ·                                                     ┃        type implementing
// CHECK:STDERR:        ·                                                     ┃        `Y(())`
// CHECK:STDERR:        ·                                                     ┃        [ConversionFailureFacetToFacet]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(generic _: Z where .Z1 = () and .Z2 = NeedY(.Self)) {}

// Here `.Z1` is `{}` instead of `()` so the `final impl` provides
// `.Self as Y({})`. So the lookup for `.Self as Y(())` should fail.
// CHECK:STDERR:        ╭─┤ fail_todo_should_not_cache_early_rewrites_in_impl_lookup.carbon:[[@LINE+16]]:50
// CHECK:STDERR:        │ class NeedY(T: Y(())) {}
// CHECK:STDERR:        ·             ────┬───
// CHECK:STDERR:        ·                 ╰──┤ initializing generic parameter `T` declared here
// CHECK:STDERR:        ·                    │ [InitializingGenericParam]
// CHECK:STDERR:        ┆
// CHECK:STDERR: ->     │ fn G(generic _: Z where .Z1 = {} and .Z2 = NeedY(.Self)) {}
// CHECK:STDERR:        ·                                                  ┳━━━━
// CHECK:STDERR:        ·                                                  ┗━━┫ error: cannot convert type
// CHECK:STDERR:        ·                                                     ┃        `.Self` that
// CHECK:STDERR:        ·                                                     ┃        implements `Z` into
// CHECK:STDERR:        ·                                                     ┃        type implementing
// CHECK:STDERR:        ·                                                     ┃        `Y(())`
// CHECK:STDERR:        ·                                                     ┃        [ConversionFailureFacetToFacet]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn G(generic _: Z where .Z1 = {} and .Z2 = NeedY(.Self)) {}

// --- subst_period_self_in_types.carbon
library "[[@TEST_NAME]]";

interface X(U: type) {}
interface Y(U: type, x: X(U)) {}
interface Z {
  let Z1: type;
}

fn F(generic T: Z where .Self impls X(.Self) and .Z1 = Y(.Self, .Self),
     generic U: Y(T, T)) {
  // The value of .Z1 is `Y(.Self, .Self as X(.Self))`. Notably this encodes
  // `X(.Self)` into the _type_ of a FacetValue in the specific of `Y`.
  //
  // When we identify `T.(Z.Z1)` we need to find the `.Self` everywhere in
  // the specific of `Y` including in the FacetValue's type, or the specific
  // won't match `Y(T, T)` and this conversion will fail.
  //
  // The same is true if we don't thaw the `.Self` everywhere, as that also
  // prevents replacement during identify.
  U as T.(Z.Z1);
}

// CHECK:STDOUT: --- period_self_param.carbon = $period_self_param
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %.Self.frozen.e58: type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.e48: type = pattern_type type [concrete]
// CHECK:STDOUT:   %T.patt.a4c: %pattern_type.e48 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.67d: type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %I.type.335: type = generic_interface_type @I [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %I.generic: %I.type.335 = struct_value () [concrete]
// CHECK:STDOUT:   %I.type.188: type = facet_type <@I, @I(%T.67d)> [symbolic]
// CHECK:STDOUT:   %Self.81f: %I.type.188 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %I.assoc_type.a2b: type = assoc_entity_type @I, @I(%T.67d) [symbolic]
// CHECK:STDOUT:   %assoc0.062: %I.assoc_type.a2b = assoc_entity element0, @I.WithSelf.%I1 [symbolic]
// CHECK:STDOUT:   %I.type.2fb: type = facet_type <@I, @I(%.Self.frozen.e58)> [symbolic_self]
// CHECK:STDOUT:   %.Self.frozen.740: %I.type.2fb = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %Self.6c7: %I.type.2fb = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %I.assoc_type.d56: type = assoc_entity_type @I, @I(%.Self.frozen.e58) [symbolic_self]
// CHECK:STDOUT:   %assoc0.aed: %I.assoc_type.d56 = assoc_entity element0, @I.WithSelf.%I1 [symbolic_self]
// CHECK:STDOUT:   %.Self.frozen.as_type: type = facet_access_type %.Self.frozen.740 [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.548: type = rewrite_target %.Self.frozen.740, @I, @I(%.Self.frozen.e58), element0 [symbolic_self]
// CHECK:STDOUT:   %empty_tuple: %empty_tuple.type = tuple_value () [concrete]
// CHECK:STDOUT:   %.Self.c86: type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %I.type.4a1: type = facet_type <@I, @I(%.Self.c86)> [symbolic_self]
// CHECK:STDOUT:   %.Self.8f3: %I.type.2fb = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.970: type = rewrite_target %.Self.8f3, @I, @I(%.Self.c86), element0 [symbolic_self]
// CHECK:STDOUT:   %I_where.type.508: type = facet_type <@I, @I(%.Self.c86) where %rewrite.elem0.970 = %empty_tuple.type> [symbolic_self]
// CHECK:STDOUT:   %.Self.37d: %I.type.4a1 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.3e8: type = rewrite_target %.Self.37d, @I, @I(%.Self.c86), element0 [symbolic_self]
// CHECK:STDOUT:   %I_where.type.7ba: type = facet_type <@I, @I(%.Self.c86) where %rewrite.elem0.3e8 = %empty_tuple.type> [symbolic_self]
// CHECK:STDOUT:   %pattern_type.057: type = pattern_type %I_where.type.7ba [symbolic_self]
// CHECK:STDOUT:   %T.patt.1a7: %pattern_type.057 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.f0b: %I_where.type.7ba = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %Self.cb1: %I.type.4a1 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %I.assoc_type.46d: type = assoc_entity_type @I, @I(%.Self.c86) [symbolic_self]
// CHECK:STDOUT:   %assoc0.1a5: %I.assoc_type.46d = assoc_entity element0, @I.WithSelf.%I1 [symbolic_self]
// CHECK:STDOUT:   %T.as_type: type = facet_access_type %T.f0b [symbolic]
// CHECK:STDOUT:   %I.lookup_impl_witness.a01: <witness> = lookup_impl_witness %T.f0b, @I, @I(%T.as_type) [symbolic]
// CHECK:STDOUT:   %I.facet.740: %I.type.4a1 = facet_value %T.as_type, (%I.lookup_impl_witness.a01) [symbolic]
// CHECK:STDOUT:   %.262: Core.Form = init_form %empty_tuple.type [concrete]
// CHECK:STDOUT:   %pattern_type.cb1: type = pattern_type %empty_tuple.type [concrete]
// CHECK:STDOUT:   %return.param_patt: %pattern_type.cb1 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt: %pattern_type.cb1 = return_slot_pattern %return.param_patt, %empty_tuple.type [concrete]
// CHECK:STDOUT:   %F.type: type = fn_type @F [concrete]
// CHECK:STDOUT:   %F: %F.type = struct_value () [concrete]
// CHECK:STDOUT:   %G.type: type = fn_type @G [concrete]
// CHECK:STDOUT:   %G: %G.type = struct_value () [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   %I.decl: %I.type.335 = interface_decl @I [concrete = constants.%I.generic] {
// CHECK:STDOUT:     %T.patt.loc4_14.1: %pattern_type.e48 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc4_14.2 (constants.%T.patt.a4c)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %.loc4_16.1: type = splice_block %.loc4_16.2 [concrete = type] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.e58]
// CHECK:STDOUT:       %.loc4_16.2: type = type_literal type [concrete = type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc4_14.2: type = symbolic_binding T, 0 [symbolic = %T.loc4_14.1 (constants.%T.67d)]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %F.decl: %F.type = fn_decl @F [concrete = constants.%F] {
// CHECK:STDOUT:     %T.patt.loc8_15.1: %pattern_type.057 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc8_15.2 (constants.%T.patt.1a7)]
// CHECK:STDOUT:     %return.param_patt: %pattern_type.cb1 = out_param_pattern [concrete = constants.%return.param_patt]
// CHECK:STDOUT:     %return.patt: %pattern_type.cb1 = return_slot_pattern %return.param_patt, %impl.elem0 [concrete = constants.%return.patt]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %T.ref: %I_where.type.7ba = name_ref T, %T.loc8_15.2 [symbolic = %T.loc8_15.1 (constants.%T.f0b)]
// CHECK:STDOUT:     %T.as_type.loc8_46.2: type = facet_access_type %T.ref [symbolic = %T.as_type.loc8_46.1 (constants.%T.as_type)]
// CHECK:STDOUT:     %.loc8_46.1: type = converted %T.ref, %T.as_type.loc8_46.2 [symbolic = %T.as_type.loc8_46.1 (constants.%T.as_type)]
// CHECK:STDOUT:     %.loc8_46.2: %I.assoc_type.46d = specific_constant @I1.%assoc0, @I.WithSelf(constants.%.Self.c86, constants.%T.f0b) [symbolic_self = constants.%assoc0.1a5]
// CHECK:STDOUT:     %I1.ref.loc8_46: %I.assoc_type.46d = name_ref I1, %.loc8_46.2 [symbolic_self = constants.%assoc0.1a5]
// CHECK:STDOUT:     %impl.elem0: type = impl_witness_access constants.%I.lookup_impl_witness.a01, element0 [concrete = constants.%empty_tuple.type]
// CHECK:STDOUT:     %.loc8_46.3: Core.Form = init_form %impl.elem0 [concrete = constants.%.262]
// CHECK:STDOUT:     %.loc8_26.1: type = splice_block %.loc8_26.3 [symbolic_self = constants.%I_where.type.7ba] {
// CHECK:STDOUT:       %.Self.frozen.loc8_15: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.e58]
// CHECK:STDOUT:       %I.ref: %I.type.335 = name_ref I, file.%I.decl [concrete = constants.%I.generic]
// CHECK:STDOUT:       %.Self.ref.loc8_19: type = name_ref .Self, %.Self.frozen.loc8_15 [symbolic_self = constants.%.Self.frozen.e58]
// CHECK:STDOUT:       %I.type.loc8_24.1: type = facet_type <@I, @I(constants.%.Self.frozen.e58)> [symbolic_self = constants.%I.type.2fb]
// CHECK:STDOUT:       %.Self.frozen.loc8_26: %I.type.2fb = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.740]
// CHECK:STDOUT:       %base_facet_type.loc8_26.1 = requirement_base_facet_type %I.type.loc8_24.1 [concrete]
// CHECK:STDOUT:       %.Self.ref.loc8_32: %I.type.2fb = name_ref .Self, %.Self.frozen.loc8_26 [symbolic_self = constants.%.Self.frozen.740]
// CHECK:STDOUT:       %.Self.as_type: type = facet_access_type %.Self.ref.loc8_32 [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:       %.loc8_32.1: type = converted %.Self.ref.loc8_32, %.Self.as_type [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:       %.loc8_32.2: %I.assoc_type.d56 = specific_constant @I1.%assoc0, @I.WithSelf(constants.%.Self.frozen.e58, constants.%.Self.frozen.740) [symbolic_self = constants.%assoc0.aed]
// CHECK:STDOUT:       %I1.ref.loc8_32: %I.assoc_type.d56 = name_ref I1, %.loc8_32.2 [symbolic_self = constants.%assoc0.aed]
// CHECK:STDOUT:       %rewrite.elem0.loc8_32.1: type = rewrite_target constants.%.Self.frozen.740, @I, @I(constants.%.Self.frozen.e58), element0 [symbolic_self = constants.%rewrite.elem0.548]
// CHECK:STDOUT:       %.loc8_39.1: %empty_tuple.type = tuple_literal () [concrete = constants.%empty_tuple]
// CHECK:STDOUT:       %.loc8_39.2: type = converted %.loc8_39.1, constants.%empty_tuple.type [concrete = constants.%empty_tuple.type]
// CHECK:STDOUT:       %rewrite.loc8_36.1 = requirement_rewrite %rewrite.elem0.loc8_32.1, %.loc8_39.2 [concrete]
// CHECK:STDOUT:       %I.type.loc8_24.2: type = facet_type <@I, @I(constants.%.Self.c86)> [symbolic_self = constants.%I.type.4a1]
// CHECK:STDOUT:       %base_facet_type.loc8_26.2 = requirement_base_facet_type %I.type.loc8_24.2 [concrete]
// CHECK:STDOUT:       %rewrite.elem0.loc8_32.2: type = rewrite_target constants.%.Self.8f3, @I, @I(constants.%.Self.c86), element0 [symbolic_self = constants.%rewrite.elem0.970]
// CHECK:STDOUT:       %rewrite.loc8_36.2 = requirement_rewrite %rewrite.elem0.loc8_32.2, %.loc8_39.2 [concrete]
// CHECK:STDOUT:       %.loc8_26.2: type = where_expr [symbolic_self = constants.%I_where.type.508] {
// CHECK:STDOUT:         %base_facet_type.loc8_26.2 = requirement_base_facet_type %I.type.loc8_24.2 [concrete]
// CHECK:STDOUT:         %rewrite.loc8_36.2 = requirement_rewrite %rewrite.elem0.loc8_32.2, %.loc8_39.2 [concrete]
// CHECK:STDOUT:       }
// CHECK:STDOUT:       %rewrite.elem0.loc8_32.3: type = rewrite_target constants.%.Self.37d, @I, @I(constants.%.Self.c86), element0 [symbolic_self = constants.%rewrite.elem0.3e8]
// CHECK:STDOUT:       %rewrite.loc8_36.3 = requirement_rewrite %rewrite.elem0.loc8_32.3, %.loc8_39.2 [concrete]
// CHECK:STDOUT:       %.loc8_26.3: type = where_expr [symbolic_self = constants.%I_where.type.7ba] {
// CHECK:STDOUT:         %base_facet_type.loc8_26.2 = requirement_base_facet_type %I.type.loc8_24.2 [concrete]
// CHECK:STDOUT:         %rewrite.loc8_36.3 = requirement_rewrite %rewrite.elem0.loc8_32.3, %.loc8_39.2 [concrete]
// CHECK:STDOUT:       }
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc8_15.2: %I_where.type.7ba = symbolic_binding T, 0 [symbolic = %T.loc8_15.1 (constants.%T.f0b)]
// CHECK:STDOUT:     %return.param: ref %empty_tuple.type = out_param call_param0
// CHECK:STDOUT:     %return: ref %empty_tuple.type = return_slot %return.param
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %G.decl: %G.type = fn_decl @G [concrete = constants.%G] {
// CHECK:STDOUT:     %T.patt.loc12_15.1: %pattern_type.057 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc12_15.2 (constants.%T.patt.1a7)]
// CHECK:STDOUT:     %return.param_patt: %pattern_type.cb1 = out_param_pattern [concrete = constants.%return.param_patt]
// CHECK:STDOUT:     %return.patt: %pattern_type.cb1 = return_slot_pattern %return.param_patt, %impl.elem0 [concrete = constants.%return.patt]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %T.ref: %I_where.type.7ba = name_ref T, %T.loc12_15.2 [symbolic = %T.loc12_15.1 (constants.%T.f0b)]
// CHECK:STDOUT:     %T.as_type.loc12_54.2: type = facet_access_type %T.ref [symbolic = %T.as_type.loc12_54.1 (constants.%T.as_type)]
// CHECK:STDOUT:     %.loc12_54.1: type = converted %T.ref, %T.as_type.loc12_54.2 [symbolic = %T.as_type.loc12_54.1 (constants.%T.as_type)]
// CHECK:STDOUT:     %.loc12_54.2: %I.assoc_type.46d = specific_constant @I1.%assoc0, @I.WithSelf(constants.%.Self.c86, constants.%T.f0b) [symbolic_self = constants.%assoc0.1a5]
// CHECK:STDOUT:     %I1.ref.loc12_54: %I.assoc_type.46d = name_ref I1, %.loc12_54.2 [symbolic_self = constants.%assoc0.1a5]
// CHECK:STDOUT:     %impl.elem0: type = impl_witness_access constants.%I.lookup_impl_witness.a01, element0 [concrete = constants.%empty_tuple.type]
// CHECK:STDOUT:     %.loc12_54.3: Core.Form = init_form %impl.elem0 [concrete = constants.%.262]
// CHECK:STDOUT:     %.loc12_34.1: type = splice_block %.loc12_34.3 [symbolic_self = constants.%I_where.type.7ba] {
// CHECK:STDOUT:       %.Self.frozen.loc12_15: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.e58]
// CHECK:STDOUT:       %I.ref: %I.type.335 = name_ref I, file.%I.decl [concrete = constants.%I.generic]
// CHECK:STDOUT:       %.Self.ref.loc12_19: type = name_ref .Self, %.Self.frozen.loc12_15 [symbolic_self = constants.%.Self.frozen.e58]
// CHECK:STDOUT:       %.loc12_28: type = type_literal type [concrete = type]
// CHECK:STDOUT:       %I.type.loc12_32.1: type = facet_type <@I, @I(constants.%.Self.frozen.e58)> [symbolic_self = constants.%I.type.2fb]
// CHECK:STDOUT:       %.Self.frozen.loc12_34: %I.type.2fb = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.740]
// CHECK:STDOUT:       %base_facet_type.loc12_34.1 = requirement_base_facet_type %I.type.loc12_32.1 [concrete]
// CHECK:STDOUT:       %.Self.ref.loc12_40: %I.type.2fb = name_ref .Self, %.Self.frozen.loc12_34 [symbolic_self = constants.%.Self.frozen.740]
// CHECK:STDOUT:       %.Self.as_type: type = facet_access_type %.Self.ref.loc12_40 [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:       %.loc12_40.1: type = converted %.Self.ref.loc12_40, %.Self.as_type [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:       %.loc12_40.2: %I.assoc_type.d56 = specific_constant @I1.%assoc0, @I.WithSelf(constants.%.Self.frozen.e58, constants.%.Self.frozen.740) [symbolic_self = constants.%assoc0.aed]
// CHECK:STDOUT:       %I1.ref.loc12_40: %I.assoc_type.d56 = name_ref I1, %.loc12_40.2 [symbolic_self = constants.%assoc0.aed]
// CHECK:STDOUT:       %rewrite.elem0.loc12_40.1: type = rewrite_target constants.%.Self.frozen.740, @I, @I(constants.%.Self.frozen.e58), element0 [symbolic_self = constants.%rewrite.elem0.548]
// CHECK:STDOUT:       %.loc12_47.1: %empty_tuple.type = tuple_literal () [concrete = constants.%empty_tuple]
// CHECK:STDOUT:       %.loc12_47.2: type = converted %.loc12_47.1, constants.%empty_tuple.type [concrete = constants.%empty_tuple.type]
// CHECK:STDOUT:       %rewrite.loc12_44.1 = requirement_rewrite %rewrite.elem0.loc12_40.1, %.loc12_47.2 [concrete]
// CHECK:STDOUT:       %I.type.loc12_32.2: type = facet_type <@I, @I(constants.%.Self.c86)> [symbolic_self = constants.%I.type.4a1]
// CHECK:STDOUT:       %base_facet_type.loc12_34.2 = requirement_base_facet_type %I.type.loc12_32.2 [concrete]
// CHECK:STDOUT:       %rewrite.elem0.loc12_40.2: type = rewrite_target constants.%.Self.8f3, @I, @I(constants.%.Self.c86), element0 [symbolic_self = constants.%rewrite.elem0.970]
// CHECK:STDOUT:       %rewrite.loc12_44.2 = requirement_rewrite %rewrite.elem0.loc12_40.2, %.loc12_47.2 [concrete]
// CHECK:STDOUT:       %.loc12_34.2: type = where_expr [symbolic_self = constants.%I_where.type.508] {
// CHECK:STDOUT:         %base_facet_type.loc12_34.2 = requirement_base_facet_type %I.type.loc12_32.2 [concrete]
// CHECK:STDOUT:         %rewrite.loc12_44.2 = requirement_rewrite %rewrite.elem0.loc12_40.2, %.loc12_47.2 [concrete]
// CHECK:STDOUT:       }
// CHECK:STDOUT:       %rewrite.elem0.loc12_40.3: type = rewrite_target constants.%.Self.37d, @I, @I(constants.%.Self.c86), element0 [symbolic_self = constants.%rewrite.elem0.3e8]
// CHECK:STDOUT:       %rewrite.loc12_44.3 = requirement_rewrite %rewrite.elem0.loc12_40.3, %.loc12_47.2 [concrete]
// CHECK:STDOUT:       %.loc12_34.3: type = where_expr [symbolic_self = constants.%I_where.type.7ba] {
// CHECK:STDOUT:         %base_facet_type.loc12_34.2 = requirement_base_facet_type %I.type.loc12_32.2 [concrete]
// CHECK:STDOUT:         %rewrite.loc12_44.3 = requirement_rewrite %rewrite.elem0.loc12_40.3, %.loc12_47.2 [concrete]
// CHECK:STDOUT:       }
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc12_15.2: %I_where.type.7ba = symbolic_binding T, 0 [symbolic = %T.loc12_15.1 (constants.%T.f0b)]
// CHECK:STDOUT:     %return.param: ref %empty_tuple.type = out_param call_param0
// CHECK:STDOUT:     %return: ref %empty_tuple.type = return_slot %return.param
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic interface @I(%T.loc4_14.2: type) {
// CHECK:STDOUT:   %T.patt.loc4_14.2: %pattern_type.e48 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc4_14.2 (constants.%T.patt.a4c)]
// CHECK:STDOUT:   %T.loc4_14.1: type = symbolic_binding T, 0 [symbolic = %T.loc4_14.1 (constants.%T.67d)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %I.type: type = facet_type <@I, @I(%T.loc4_14.1)> [symbolic = %I.type (constants.%I.type.188)]
// CHECK:STDOUT:   %Self.loc4_22.2: @I.%I.type (%I.type.188) = symbolic_binding Self, 1 [symbolic = %Self.loc4_22.2 (constants.%Self.81f)]
// CHECK:STDOUT:
// CHECK:STDOUT:   interface {
// CHECK:STDOUT:     %Self.loc4_22.1: @I.%I.type (%I.type.188) = symbolic_binding Self, 1 [symbolic = %Self.loc4_22.2 (constants.%Self.81f)]
// CHECK:STDOUT:     %I.WithSelf.decl = interface_with_self_decl @I [concrete]
// CHECK:STDOUT:
// CHECK:STDOUT:   !with Self:
// CHECK:STDOUT:     %I1: type = assoc_const_decl @I1 [concrete] {
// CHECK:STDOUT:       %assoc0: @I.WithSelf.%I.assoc_type (%I.assoc_type.a2b) = assoc_entity element0, @I.WithSelf.%I1 [symbolic = @I.WithSelf.%assoc0 (constants.%assoc0.062)]
// CHECK:STDOUT:     }
// CHECK:STDOUT:
// CHECK:STDOUT:   !members:
// CHECK:STDOUT:     .Self = %Self.loc4_22.1
// CHECK:STDOUT:     .I1 = @I1.%assoc0
// CHECK:STDOUT:     witness = (@I.WithSelf.%I1)
// CHECK:STDOUT:
// CHECK:STDOUT:   !requires:
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @F(%T.loc8_15.2: %I_where.type.7ba) {
// CHECK:STDOUT:   %T.patt.loc8_15.2: %pattern_type.057 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc8_15.2 (constants.%T.patt.1a7)]
// CHECK:STDOUT:   %T.loc8_15.1: %I_where.type.7ba = symbolic_binding T, 0 [symbolic = %T.loc8_15.1 (constants.%T.f0b)]
// CHECK:STDOUT:   %T.as_type.loc8_46.1: type = facet_access_type %T.loc8_15.1 [symbolic = %T.as_type.loc8_46.1 (constants.%T.as_type)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:
// CHECK:STDOUT:   fn() -> out %return.param: %empty_tuple.type {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %.loc9_11.1: %empty_tuple.type = tuple_literal () [concrete = constants.%empty_tuple]
// CHECK:STDOUT:     %.loc9_11.2: init %empty_tuple.type = tuple_init () [concrete = constants.%empty_tuple]
// CHECK:STDOUT:     %.loc9_12: init %empty_tuple.type = converted %.loc9_11.1, %.loc9_11.2 [concrete = constants.%empty_tuple]
// CHECK:STDOUT:     return %.loc9_12
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @G(%T.loc12_15.2: %I_where.type.7ba) {
// CHECK:STDOUT:   %T.patt.loc12_15.2: %pattern_type.057 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc12_15.2 (constants.%T.patt.1a7)]
// CHECK:STDOUT:   %T.loc12_15.1: %I_where.type.7ba = symbolic_binding T, 0 [symbolic = %T.loc12_15.1 (constants.%T.f0b)]
// CHECK:STDOUT:   %T.as_type.loc12_54.1: type = facet_access_type %T.loc12_15.1 [symbolic = %T.as_type.loc12_54.1 (constants.%T.as_type)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:
// CHECK:STDOUT:   fn() -> out %return.param: %empty_tuple.type {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %.loc13_11.1: %empty_tuple.type = tuple_literal () [concrete = constants.%empty_tuple]
// CHECK:STDOUT:     %.loc13_11.2: init %empty_tuple.type = tuple_init () [concrete = constants.%empty_tuple]
// CHECK:STDOUT:     %.loc13_12: init %empty_tuple.type = converted %.loc13_11.1, %.loc13_11.2 [concrete = constants.%empty_tuple]
// CHECK:STDOUT:     return %.loc13_12
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I(constants.%T.67d) {
// CHECK:STDOUT:   %T.patt.loc4_14.2 => constants.%T.patt.a4c
// CHECK:STDOUT:   %T.loc4_14.1 => constants.%T.67d
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf(constants.%T.67d, constants.%Self.81f) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I(constants.%.Self.frozen.e58) {
// CHECK:STDOUT:   %T.patt.loc4_14.2 => constants.%T.patt.a4c
// CHECK:STDOUT:   %T.loc4_14.1 => constants.%.Self.frozen.e58
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %I.type => constants.%I.type.2fb
// CHECK:STDOUT:   %Self.loc4_22.2 => constants.%Self.6c7
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf(constants.%.Self.frozen.e58, constants.%Self.81f) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T => constants.%.Self.frozen.e58
// CHECK:STDOUT:   %I.assoc_type => constants.%I.assoc_type.d56
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.aed
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf(constants.%.Self.frozen.e58, constants.%.Self.frozen.740) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T => constants.%.Self.frozen.e58
// CHECK:STDOUT:   %I.assoc_type => constants.%I.assoc_type.d56
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.aed
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I(constants.%.Self.c86) {
// CHECK:STDOUT:   %T.patt.loc4_14.2 => constants.%T.patt.a4c
// CHECK:STDOUT:   %T.loc4_14.1 => constants.%.Self.c86
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %I.type => constants.%I.type.4a1
// CHECK:STDOUT:   %Self.loc4_22.2 => constants.%Self.cb1
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf(constants.%.Self.c86, constants.%Self.81f) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T => constants.%.Self.c86
// CHECK:STDOUT:   %I.assoc_type => constants.%I.assoc_type.46d
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.1a5
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf(constants.%.Self.c86, constants.%T.f0b) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T => constants.%.Self.c86
// CHECK:STDOUT:   %I.assoc_type => constants.%I.assoc_type.46d
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.1a5
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I(constants.%T.as_type):identified {
// CHECK:STDOUT:   %T.patt.loc4_14.2 => constants.%T.patt.a4c
// CHECK:STDOUT:   %T.loc4_14.1 => constants.%T.as_type
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I(constants.%T.as_type) {
// CHECK:STDOUT:   %T.patt.loc4_14.2 => constants.%T.patt.a4c
// CHECK:STDOUT:   %T.loc4_14.1 => constants.%T.as_type
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf(constants.%.Self.c86, constants.%I.facet.740) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T => constants.%.Self.c86
// CHECK:STDOUT:   %I.assoc_type => constants.%I.assoc_type.46d
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.1a5
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @F(constants.%T.f0b) {
// CHECK:STDOUT:   %T.patt.loc8_15.2 => constants.%T.patt.1a7
// CHECK:STDOUT:   %T.loc8_15.1 => constants.%T.f0b
// CHECK:STDOUT:   %T.as_type.loc8_46.1 => constants.%T.as_type
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @G(constants.%T.f0b) {
// CHECK:STDOUT:   %T.patt.loc12_15.2 => constants.%T.patt.1a7
// CHECK:STDOUT:   %T.loc12_15.1 => constants.%T.f0b
// CHECK:STDOUT:   %T.as_type.loc12_54.1 => constants.%T.as_type
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- period_self_in_function_generic_argument.carbon = $period_self_in_function_generic_argument
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %Z.type: type = facet_type <@Z> [concrete]
// CHECK:STDOUT:   %Z.assoc_type: type = assoc_entity_type @Z [concrete]
// CHECK:STDOUT:   %assoc0.3fa: %Z.assoc_type = assoc_entity element0, @Z.WithSelf.%Z1 [concrete]
// CHECK:STDOUT:   %Y.type: type = facet_type <@Y> [concrete]
// CHECK:STDOUT:   %.Self.frozen.e58: type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %Y.assoc_type: type = assoc_entity_type @Y [concrete]
// CHECK:STDOUT:   %assoc0.08c: %Y.assoc_type = assoc_entity element0, @Y.WithSelf.%Y.WithSelf.Y1.decl [concrete]
// CHECK:STDOUT:   %pattern_type.edb: type = pattern_type %Y.type [concrete]
// CHECK:STDOUT:   %T.patt.322: %pattern_type.edb = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.b6b: %Y.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.d42: type = facet_access_type %T.b6b [symbolic]
// CHECK:STDOUT:   %.Self.frozen.493: %Z.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %.Self.frozen.as_type: type = facet_access_type %.Self.frozen.493 [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.3f6: type = rewrite_target %.Self.frozen.493, @Z, element0 [symbolic_self]
// CHECK:STDOUT:   %Y.WithSelf.Y1.type.dc4: type = fn_type @Y.WithSelf.Y1, @Y.WithSelf(%T.b6b) [symbolic]
// CHECK:STDOUT:   %Y.lookup_impl_witness: <witness> = lookup_impl_witness %T.b6b, @Y [symbolic]
// CHECK:STDOUT:   %.10c: type = fn_type_with_self_type %Y.WithSelf.Y1.type.dc4, %T.b6b [symbolic]
// CHECK:STDOUT:   %impl.elem0.1fa: %.10c = impl_witness_access %Y.lookup_impl_witness, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.f8d: <specific function> = specific_impl_function %impl.elem0.1fa, @Y.WithSelf.Y1(%T.b6b, %.Self.frozen.as_type) [symbolic]
// CHECK:STDOUT:   %Y.WithSelf.Y1.call.333: init type = call %specific_impl_fn.f8d() [template]
// CHECK:STDOUT:   %.Self: %Z.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.d28: type = rewrite_target %.Self, @Z, element0 [symbolic_self]
// CHECK:STDOUT:   %.Self.as_type: type = facet_access_type %.Self [symbolic_self]
// CHECK:STDOUT:   %specific_impl_fn.043: <specific function> = specific_impl_function %impl.elem0.1fa, @Y.WithSelf.Y1(%T.b6b, %.Self.as_type) [symbolic]
// CHECK:STDOUT:   %Y.WithSelf.Y1.call.f44: init type = call %specific_impl_fn.043() [template]
// CHECK:STDOUT:   %Z_where.type.e6a: type = facet_type <@Z where %rewrite.elem0.d28 = %Y.WithSelf.Y1.call.f44> [template]
// CHECK:STDOUT:   %specific_impl_fn.c50: <specific function> = specific_impl_function %impl.elem0.1fa, @Y.WithSelf.Y1(%T.b6b, %T.as_type.d42):identified [symbolic]
// CHECK:STDOUT:   %.cae: <witness> = impl_self_witness %T.b6b, @Z [symbolic]
// CHECK:STDOUT:   %Z.impl_witness.25b: <witness> = impl_witness @T.as_type.as.Z.impl.%Z.impl_witness_table, @T.as_type.as.Z.impl(%T.b6b) [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.221: <specific function> = specific_impl_function %impl.elem0.1fa, @Y.WithSelf.Y1(%T.b6b, %T.as_type.d42) [symbolic]
// CHECK:STDOUT:   %Y.WithSelf.Y1.call.bc5: init type = call %specific_impl_fn.221() [template]
// CHECK:STDOUT:   %Y.impl_witness: <witness> = impl_witness @empty_tuple.type.as.Y.impl.%Y.impl_witness_table [concrete]
// CHECK:STDOUT:   %empty_tuple.type.as.Y.impl.Y1.type: type = fn_type @empty_tuple.type.as.Y.impl.Y1 [concrete]
// CHECK:STDOUT:   %empty_tuple.type.as.Y.impl.Y1: %empty_tuple.type.as.Y.impl.Y1.type = struct_value () [concrete]
// CHECK:STDOUT:   %Y.facet: %Y.type = facet_value %empty_tuple.type, (%Y.impl_witness) [concrete]
// CHECK:STDOUT:   %Y.WithSelf.Y1.type.80f: type = fn_type @Y.WithSelf.Y1, @Y.WithSelf(%Y.facet) [concrete]
// CHECK:STDOUT:   %.87e: type = fn_type_with_self_type %Y.WithSelf.Y1.type.80f, %Y.facet [concrete]
// CHECK:STDOUT:   %empty_tuple.type.as.Y.impl.Y1.specific_fn.9f8: <specific function> = specific_function %empty_tuple.type.as.Y.impl.Y1, @empty_tuple.type.as.Y.impl.Y1(%.Self.as_type) [symbolic_self]
// CHECK:STDOUT:   %empty_tuple.type.as.Y.impl.Y1.call: init type = call %empty_tuple.type.as.Y.impl.Y1.specific_fn.9f8() [symbolic_self]
// CHECK:STDOUT:   %Z_where.type.371: type = facet_type <@Z where %rewrite.elem0.d28 = %empty_tuple.type.as.Y.impl.Y1.call> [concrete]
// CHECK:STDOUT:   %empty_tuple.type.as.Y.impl.Y1.specific_fn.c56: <specific function> = specific_function %empty_tuple.type.as.Y.impl.Y1, @empty_tuple.type.as.Y.impl.Y1(%empty_tuple.type) [concrete]
// CHECK:STDOUT:   %.78e: <witness> = impl_self_witness %empty_tuple.type, @Z [symbolic_self]
// CHECK:STDOUT:   %Z.impl_witness.2ee: <witness> = impl_witness @T.as_type.as.Z.impl.%Z.impl_witness_table, @T.as_type.as.Z.impl(%Y.facet) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   impl_decl @T.as_type.as.Z.impl [concrete] {
// CHECK:STDOUT:     %T.patt.loc16_15.1: %pattern_type.edb = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc16_15.2 (constants.%T.patt.322)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %T.ref.loc16_20: %Y.type = name_ref T, %T.loc16_15.1 [symbolic = %T.loc16_15.2 (constants.%T.b6b)]
// CHECK:STDOUT:     %T.as_type.loc16_20.1: type = facet_access_type %T.ref.loc16_20 [symbolic = %T.as_type.loc16_20.2 (constants.%T.as_type.d42)]
// CHECK:STDOUT:     %.loc16_20: type = converted %T.ref.loc16_20, %T.as_type.loc16_20.1 [symbolic = %T.as_type.loc16_20.2 (constants.%T.as_type.d42)]
// CHECK:STDOUT:     %Z.ref: type = name_ref Z, file.%Z.decl [concrete = constants.%Z.type]
// CHECK:STDOUT:     %.Self.frozen.loc16_27: %Z.type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.493]
// CHECK:STDOUT:     %base_facet_type = requirement_base_facet_type %Z.ref [concrete]
// CHECK:STDOUT:     %.Self.ref.loc16_33: %Z.type = name_ref .Self, %.Self.frozen.loc16_27 [symbolic_self = constants.%.Self.frozen.493]
// CHECK:STDOUT:     %.Self.as_type.loc16_33: type = facet_access_type %.Self.ref.loc16_33 [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:     %.loc16_33: type = converted %.Self.ref.loc16_33, %.Self.as_type.loc16_33 [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:     %Z1.ref: %Z.assoc_type = name_ref Z1, @Z1.%assoc0 [concrete = constants.%assoc0.3fa]
// CHECK:STDOUT:     %rewrite.elem0.loc16_33.1: type = rewrite_target constants.%.Self.frozen.493, @Z, element0 [symbolic_self = constants.%rewrite.elem0.3f6]
// CHECK:STDOUT:     %T.ref.loc16_39: %Y.type = name_ref T, %T.loc16_15.1 [symbolic = constants.%T.b6b]
// CHECK:STDOUT:     %T.as_type.loc16_40: type = facet_access_type %T.ref.loc16_39 [symbolic = constants.%T.as_type.d42]
// CHECK:STDOUT:     %.loc16_40: type = converted %T.ref.loc16_39, %T.as_type.loc16_40 [symbolic = constants.%T.as_type.d42]
// CHECK:STDOUT:     %Y1.ref: %Y.assoc_type = name_ref Y1, @Y.WithSelf.%assoc0 [concrete = constants.%assoc0.08c]
// CHECK:STDOUT:     %impl.elem0.loc16_40: %.10c = impl_witness_access constants.%Y.lookup_impl_witness, element0 [symbolic = constants.%impl.elem0.1fa]
// CHECK:STDOUT:     %.Self.ref.loc16_44: %Z.type = name_ref .Self, %.Self.frozen.loc16_27 [symbolic_self = constants.%.Self.frozen.493]
// CHECK:STDOUT:     %.Self.as_type.loc16_49: type = facet_access_type %.Self.ref.loc16_44 [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:     %.loc16_49.1: type = converted %.Self.ref.loc16_44, %.Self.as_type.loc16_49 [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:     %specific_impl_fn.loc16_40.1: <specific function> = specific_impl_function %impl.elem0.loc16_40, @Y.WithSelf.Y1(constants.%T.b6b, constants.%.Self.frozen.as_type) [symbolic = constants.%specific_impl_fn.f8d]
// CHECK:STDOUT:     %Y.WithSelf.Y1.call.loc16_49.1: init type = call %specific_impl_fn.loc16_40.1() [template = constants.%Y.WithSelf.Y1.call.333]
// CHECK:STDOUT:     %.loc16_49.2: type = value_of_initializer %Y.WithSelf.Y1.call.loc16_49.1 [template = constants.%Y.WithSelf.Y1.call.333]
// CHECK:STDOUT:     %.loc16_49.3: type = converted %Y.WithSelf.Y1.call.loc16_49.1, %.loc16_49.2 [template = constants.%Y.WithSelf.Y1.call.333]
// CHECK:STDOUT:     %rewrite.loc16_37.1 = requirement_rewrite %rewrite.elem0.loc16_33.1, %.loc16_49.3 [concrete]
// CHECK:STDOUT:     %rewrite.elem0.loc16_33.2: type = rewrite_target constants.%.Self, @Z, element0 [symbolic_self = constants.%rewrite.elem0.d28]
// CHECK:STDOUT:     %specific_impl_fn.loc16_40.2: <specific function> = specific_impl_function %impl.elem0.loc16_40, @Y.WithSelf.Y1(constants.%T.b6b, constants.%.Self.as_type) [symbolic = constants.%specific_impl_fn.043]
// CHECK:STDOUT:     %Y.WithSelf.Y1.call.loc16_49.2: init type = call %specific_impl_fn.loc16_40.2() [template = constants.%Y.WithSelf.Y1.call.f44]
// CHECK:STDOUT:     %.loc16_49.4: type = value_of_initializer %Y.WithSelf.Y1.call.loc16_49.2 [template = constants.%Y.WithSelf.Y1.call.f44]
// CHECK:STDOUT:     %.loc16_49.5: type = converted %Y.WithSelf.Y1.call.loc16_49.1, %.loc16_49.4 [template = constants.%Y.WithSelf.Y1.call.f44]
// CHECK:STDOUT:     %rewrite.loc16_37.2 = requirement_rewrite %rewrite.elem0.loc16_33.2, %.loc16_49.5 [concrete]
// CHECK:STDOUT:     %.loc16_27.1: type = where_expr [template = %Z_where.type (constants.%Z_where.type.e6a)] {
// CHECK:STDOUT:       %base_facet_type = requirement_base_facet_type %Z.ref [concrete]
// CHECK:STDOUT:       %rewrite.loc16_37.2 = requirement_rewrite %rewrite.elem0.loc16_33.2, %.loc16_49.5 [concrete]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %.loc16_17: type = splice_block %Y.ref [concrete = constants.%Y.type] {
// CHECK:STDOUT:       %.Self.frozen.loc16_15: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.e58]
// CHECK:STDOUT:       %Y.ref: type = name_ref Y, file.%Y.decl [concrete = constants.%Y.type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc16_15.1: %Y.type = symbolic_binding T, 0 [symbolic = %T.loc16_15.2 (constants.%T.b6b)]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %specific_impl_fn: <specific function> = specific_impl_function constants.%impl.elem0.1fa, @Y.WithSelf.Y1(constants.%T.b6b, constants.%T.as_type.d42):identified [symbolic = @T.as_type.as.Z.impl.%specific_impl_fn.loc16_27.2 (constants.%specific_impl_fn.c50)]
// CHECK:STDOUT:   %.loc16: <witness> = impl_self_witness @T.as_type.as.Z.impl.%.loc16_20, @Z [symbolic = @T.as_type.as.Z.impl.%.loc16_51 (constants.%.cae)]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic impl @T.as_type.as.Z.impl(%T.loc16_15.1: %Y.type) {
// CHECK:STDOUT:   %T.patt.loc16_15.2: %pattern_type.edb = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc16_15.2 (constants.%T.patt.322)]
// CHECK:STDOUT:   %T.loc16_15.2: %Y.type = symbolic_binding T, 0 [symbolic = %T.loc16_15.2 (constants.%T.b6b)]
// CHECK:STDOUT:   %T.as_type.loc16_20.2: type = facet_access_type %T.loc16_15.2 [symbolic = %T.as_type.loc16_20.2 (constants.%T.as_type.d42)]
// CHECK:STDOUT:   %Y.WithSelf.Y1.type: type = fn_type @Y.WithSelf.Y1, @Y.WithSelf(%T.loc16_15.2) [symbolic = %Y.WithSelf.Y1.type (constants.%Y.WithSelf.Y1.type.dc4)]
// CHECK:STDOUT:   %.loc16_27.2: type = fn_type_with_self_type %Y.WithSelf.Y1.type, %T.loc16_15.2 [symbolic = %.loc16_27.2 (constants.%.10c)]
// CHECK:STDOUT:   %Y.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc16_15.2, @Y [symbolic = %Y.lookup_impl_witness (constants.%Y.lookup_impl_witness)]
// CHECK:STDOUT:   %impl.elem0.loc16_27: @T.as_type.as.Z.impl.%.loc16_27.2 (%.10c) = impl_witness_access %Y.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc16_27 (constants.%impl.elem0.1fa)]
// CHECK:STDOUT:   %specific_impl_fn.loc16_27.1: <specific function> = specific_impl_function %impl.elem0.loc16_27, @Y.WithSelf.Y1(%T.loc16_15.2, constants.%.Self.as_type) [symbolic = %specific_impl_fn.loc16_27.1 (constants.%specific_impl_fn.043)]
// CHECK:STDOUT:   %Y.WithSelf.Y1.call.loc16_27.1: init type = call %specific_impl_fn.loc16_27.1() [template = %Y.WithSelf.Y1.call.loc16_27.1 (constants.%Y.WithSelf.Y1.call.f44)]
// CHECK:STDOUT:   %Z_where.type: type = facet_type <@Z where constants.%rewrite.elem0.d28 = %Y.WithSelf.Y1.call.loc16_27.1> [template = %Z_where.type (constants.%Z_where.type.e6a)]
// CHECK:STDOUT:   %specific_impl_fn.loc16_27.2: <specific function> = specific_impl_function %impl.elem0.loc16_27, @Y.WithSelf.Y1(%T.loc16_15.2, %T.as_type.loc16_20.2):identified [symbolic = %specific_impl_fn.loc16_27.2 (constants.%specific_impl_fn.c50)]
// CHECK:STDOUT:   %.loc16_51: <witness> = impl_self_witness %T.loc16_15.2, @Z [symbolic = %.loc16_51 (constants.%.cae)]
// CHECK:STDOUT:   %Z.impl_witness.loc16_51.2: <witness> = impl_witness %Z.impl_witness_table, @T.as_type.as.Z.impl(%T.loc16_15.2) [symbolic = %Z.impl_witness.loc16_51.2 (constants.%Z.impl_witness.25b)]
// CHECK:STDOUT:   %specific_impl_fn.loc16_51.2: <specific function> = specific_impl_function %impl.elem0.loc16_27, @Y.WithSelf.Y1(%T.loc16_15.2, %T.as_type.loc16_20.2) [symbolic = %specific_impl_fn.loc16_51.2 (constants.%specific_impl_fn.221)]
// CHECK:STDOUT:   %Y.WithSelf.Y1.call.loc16_27.2: init type = call %specific_impl_fn.loc16_51.2() [template = %Y.WithSelf.Y1.call.loc16_27.2 (constants.%Y.WithSelf.Y1.call.bc5)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:
// CHECK:STDOUT:   impl: %.loc16_20 as %Z.ref {
// CHECK:STDOUT:     %Z.impl_witness_table = impl_witness_table (%impl_witness_assoc_constant), @T.as_type.as.Z.impl [concrete]
// CHECK:STDOUT:     %Z.impl_witness.loc16_51.1: <witness> = impl_witness %Z.impl_witness_table, @T.as_type.as.Z.impl(constants.%T.b6b) [symbolic = %Z.impl_witness.loc16_51.2 (constants.%Z.impl_witness.25b)]
// CHECK:STDOUT:     %specific_impl_fn.loc16_51.1: <specific function> = specific_impl_function constants.%impl.elem0.1fa, @Y.WithSelf.Y1(constants.%T.b6b, constants.%T.as_type.d42) [symbolic = %specific_impl_fn.loc16_51.2 (constants.%specific_impl_fn.221)]
// CHECK:STDOUT:     %impl_witness_assoc_constant: init type = impl_witness_assoc_constant constants.%Y.WithSelf.Y1.call.bc5 [template = %Y.WithSelf.Y1.call.loc16_27.2 (constants.%Y.WithSelf.Y1.call.bc5)]
// CHECK:STDOUT:
// CHECK:STDOUT:   !members:
// CHECK:STDOUT:     extend %Z.ref
// CHECK:STDOUT:     witness = %Z.impl_witness.loc16_51.1
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @T.as_type.as.Z.impl(constants.%T.b6b) {
// CHECK:STDOUT:   %T.patt.loc16_15.2 => constants.%T.patt.322
// CHECK:STDOUT:   %T.loc16_15.2 => constants.%T.b6b
// CHECK:STDOUT:   %T.as_type.loc16_20.2 => constants.%T.as_type.d42
// CHECK:STDOUT:   %Y.WithSelf.Y1.type => constants.%Y.WithSelf.Y1.type.dc4
// CHECK:STDOUT:   %.loc16_27.2 => constants.%.10c
// CHECK:STDOUT:   %Y.lookup_impl_witness => constants.%Y.lookup_impl_witness
// CHECK:STDOUT:   %impl.elem0.loc16_27 => constants.%impl.elem0.1fa
// CHECK:STDOUT:   %specific_impl_fn.loc16_27.1 => constants.%specific_impl_fn.043
// CHECK:STDOUT:   %Y.WithSelf.Y1.call.loc16_27.1 => constants.%Y.WithSelf.Y1.call.f44
// CHECK:STDOUT:   %Z_where.type => constants.%Z_where.type.e6a
// CHECK:STDOUT:   %specific_impl_fn.loc16_27.2 => constants.%specific_impl_fn.c50
// CHECK:STDOUT:   %.loc16_51 => constants.%.cae
// CHECK:STDOUT:   %Z.impl_witness.loc16_51.2 => constants.%Z.impl_witness.25b
// CHECK:STDOUT:   %specific_impl_fn.loc16_51.2 => constants.%specific_impl_fn.221
// CHECK:STDOUT:   %Y.WithSelf.Y1.call.loc16_27.2 => constants.%Y.WithSelf.Y1.call.bc5
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @T.as_type.as.Z.impl(constants.%Y.facet) {
// CHECK:STDOUT:   %T.patt.loc16_15.2 => constants.%T.patt.322
// CHECK:STDOUT:   %T.loc16_15.2 => constants.%Y.facet
// CHECK:STDOUT:   %T.as_type.loc16_20.2 => constants.%empty_tuple.type
// CHECK:STDOUT:   %Y.WithSelf.Y1.type => constants.%Y.WithSelf.Y1.type.80f
// CHECK:STDOUT:   %.loc16_27.2 => constants.%.87e
// CHECK:STDOUT:   %Y.lookup_impl_witness => constants.%Y.impl_witness
// CHECK:STDOUT:   %impl.elem0.loc16_27 => constants.%empty_tuple.type.as.Y.impl.Y1
// CHECK:STDOUT:   %specific_impl_fn.loc16_27.1 => constants.%empty_tuple.type.as.Y.impl.Y1.specific_fn.9f8
// CHECK:STDOUT:   %Y.WithSelf.Y1.call.loc16_27.1 => constants.%empty_tuple.type.as.Y.impl.Y1.call
// CHECK:STDOUT:   %Z_where.type => constants.%Z_where.type.371
// CHECK:STDOUT:   %specific_impl_fn.loc16_27.2 => constants.%empty_tuple.type.as.Y.impl.Y1.specific_fn.c56
// CHECK:STDOUT:   %.loc16_51 => constants.%.78e
// CHECK:STDOUT:   %Z.impl_witness.loc16_51.2 => constants.%Z.impl_witness.2ee
// CHECK:STDOUT:   %specific_impl_fn.loc16_51.2 => constants.%empty_tuple.type.as.Y.impl.Y1.specific_fn.c56
// CHECK:STDOUT:   %Y.WithSelf.Y1.call.loc16_27.2 => constants.%empty_tuple.type
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
