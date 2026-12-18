// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/convert.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/facet/early_rewrites.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/facet/early_rewrites.carbon

// Tests where `ImplWitnessAccess` on the RHS of a rewrite constraint is used in
// other constraints within the same facet type in ways that require the RHS to
// be evaluated to a concrete value before the facet type is resolved (such as
// by passing it as a parameter to a generic class). This can be done either by
// eagerly reading rewrite constraints from the same facet type, or by relying
// on implied constraints which are checked later.

// --- fail_todo_implied_constraint_on_self.carbon
library "[[@TEST_NAME]]";

interface Z {
  let Z1: type;
  let Z2: type;
}

class C(T: Z where .Z1 = ()) {}

interface J {
  // Implied: .Z1 == ()
  // CHECK:STDERR:        ╭─┤ fail_todo_implied_constraint_on_self.carbon:[[@LINE+14]]:25
  // CHECK:STDERR:        │ class C(T: Z where .Z1 = ()) {}
  // CHECK:STDERR:        ·         ─────────┬─────────
  // CHECK:STDERR:        ·                  ╰──┤ initializing generic parameter `T` declared here
  // CHECK:STDERR:        ·                     │ [InitializingGenericParam]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   let J1: Z where .Z2 = C(.Self);
  // CHECK:STDERR:        ·                         ┳━━━━━━━
  // CHECK:STDERR:        ·                         ┗━━┫ error: cannot convert type `.Self` that implements
  // CHECK:STDERR:        ·                            ┃        `Z` into type implementing
  // CHECK:STDERR:        ·                            ┃        `Z where .(Z.Z1) = ()`
  // CHECK:STDERR:        ·                            ┃        [ConversionFailureFacetToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  let J1: Z where .Z2 = C(.Self);
}

fn F(unused generic T: J) {}

class D;
// Satisfies the implied constraint in J.J1.
impl D as Z where .Z1 = () and .Z2 = C(.Self) {}
fn G(generic T: J where .J1 = D) {
  F(T);
}

// --- fail_todo_implied_constraint_on_associated_constant.carbon
library "[[@TEST_NAME]]";

interface Z {
  let Z1: type;
  let Z2: type;
}

interface Tuple {}
impl () as Tuple {}

class C(T: Tuple) {}

interface J {
  // Implied: .Z1 impls Tuple
  // CHECK:STDERR:        ╭─┤ fail_todo_implied_constraint_on_associated_constant.carbon:[[@LINE+13]]:25
  // CHECK:STDERR:        │ class C(T: Tuple) {}
  // CHECK:STDERR:        ·         ────┬───
  // CHECK:STDERR:        ·             ╰──┤ initializing generic parameter `T` declared here
  // CHECK:STDERR:        ·                │ [InitializingGenericParam]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   let J1: Z where .Z2 = C(.Z1);
  // CHECK:STDERR:        ·                         ┳━━━━━
  // CHECK:STDERR:        ·                         ┗━━┫ error: cannot convert type `.(Z.Z1)` into type
  // CHECK:STDERR:        ·                            ┃        implementing `Tuple`
  // CHECK:STDERR:        ·                            ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  let J1: Z where .Z2 = C(.Z1);
}

fn F(unused generic T: J) {}

class D;
// Satisfies the implied constraint in J.J1.
impl D as Z where .Z1 = () and .Z2 = C(()) {}
fn G(generic T: J where .J1 = D) {
  F(T);
}

// --- period_self_used_in_access_in_nested_specific.carbon
library "[[@TEST_NAME]]";

interface Z {
  let Z1: type;
  let Z2: ();
  let Z3: type;
}

interface Y {}
impl forall [T: Z] T as Y {}

class C(T: Z & Y, U: T.(Z.Z1)) {}

class D;
// This forms the specific `C(.Self)` where `.Self` is of type `Z`
// but we need type `Z & Y` so a conversion takes place. This forms
// a FacetValue with two witnesses. The witness for `Y` is symbolic
// (due to .Self) and points to the impl above. But the witness for
// `Z` is not symbolic and points to the impl being declared here.
// The use of `T.(Z.Z1)` in the class decl ensures we find the value
// from this impl declaration.
impl D as Z where .Z1 = () and .Z2 = () and .Z3 = C(.Self, .Z2) {}

// --- fail_period_self_used_in_access_in_nested_specific_before_rewrite_of_access.carbon
library "[[@TEST_NAME]]";

interface Z {
  let Z1: type;
  let Z2: ();
  let Z3: type;
}

interface Y {}
impl forall [T: Z] T as Y {}

class C(T: Z & Y, U: T.(Z.Z1)) {}

class D;
// We form the RHS of .Z3 before we see a value for .Z1, so the type of `U`
// in the specific of `C` will be a symbolic type. We can't convert .Z2 to
// an unknown symbolic type.
//
// CHECK:STDERR:        ╭─┤ fail_period_self_used_in_access_in_nested_specific_before_rewrite_of_access.carbon:[[@LINE+13]]:25
// CHECK:STDERR:        │ class C(T: Z & Y, U: T.(Z.Z1)) {}
// CHECK:STDERR:        ·       ┬
// CHECK:STDERR:        ·       ╰──┤ while deducing parameters of generic declared here
// CHECK:STDERR:        ·          │ [DeductionGenericHere]
// CHECK:STDERR:        ┆
// CHECK:STDERR: ->     │ impl D as Z where .Z3 = C(.Self, .Z2) and .Z2 = () and .Z1 = () {}
// CHECK:STDERR:        ·                         ┳━━━━━━━━━━━━
// CHECK:STDERR:        ·                         ┗━━┫ error: cannot implicitly convert expression of type
// CHECK:STDERR:        ·                            ┃        `()` to `.(Z.Z1)`
// CHECK:STDERR:        ·                            ┃        [ConversionFailure]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
impl D as Z where .Z3 = C(.Self, .Z2) and .Z2 = () and .Z1 = () {}

// --- nested_constraint_visible_in_type_parameter.carbon
library "[[@TEST_NAME]]";

interface Z {
  let Z1: type;
  let Z2: type;
}

class C(T: Z where .Z1 = ()) {}

interface J {
  // Implied: .Z1 == (), but this is also explicitly required for J1.
  let J1: (Z where .Z1 = ()) where .Z2 = C(.Self);
}

fn F(unused generic T: J) {}

class D;
// Satisfies the implied constraint in J.J1.
impl D as Z where .Z1 = () and .Z2 = C(.Self) {}
fn G(generic T: J where .J1 = D) {
  F(T);
}

// --- fail_todo_outer_nested_constraint_visible_in_type_parameter.carbon
library "[[@TEST_NAME]]";

interface Z {
  let Z1: type;
  let Z2: type;
}

class C(T: Z where .Z1 = ()) {}

interface J {
  // Implied: .Z1 == (), but this is also explicitly required for J1.
  // CHECK:STDERR:        ╭─┤ fail_todo_outer_nested_constraint_visible_in_type_parameter.carbon:[[@LINE+14]]:26
  // CHECK:STDERR:        │ class C(T: Z where .Z1 = ()) {}
  // CHECK:STDERR:        ·         ─────────┬─────────
  // CHECK:STDERR:        ·                  ╰──┤ initializing generic parameter `T` declared here
  // CHECK:STDERR:        ·                     │ [InitializingGenericParam]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   let J1: (Z where .Z2 = C(.Self)) where .Z1 = ();
  // CHECK:STDERR:        ·                          ┳━━━━━━━
  // CHECK:STDERR:        ·                          ┗━━┫ error: cannot convert type `.Self` that implements
  // CHECK:STDERR:        ·                             ┃        `Z` into type implementing
  // CHECK:STDERR:        ·                             ┃        `Z where .(Z.Z1) = ()`
  // CHECK:STDERR:        ·                             ┃        [ConversionFailureFacetToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  let J1: (Z where .Z2 = C(.Self)) where .Z1 = ();
}

fn F(unused generic T: J) {}

class D;
// Satisfies the implied constraint in J.J1.
impl D as Z where .Z1 = () and .Z2 = C(.Self) {}
fn G(generic T: J where .J1 = D) {
  F(T);
}

// --- earlier_constraint_visible_in_type_parameter.carbon
library "[[@TEST_NAME]]";

interface Z {
  let Z1: type;
  let Z2: type;
}

class C(T: Z where .Z1 = ()) {}

interface J {
  // Implied: .Z1 == (), but this is also explicitly required for J1.
  let J1: Z where .Z1 = () and .Z2 = C(.Self);
}

fn F(unused generic T: J) {}

class D;
// Satisfies the implied constraint in J.J1.
impl D as Z where .Z1 = () and .Z2 = C(.Self) {}
fn G(generic T: J where .J1 = D) {
  F(T);
}

// --- fail_todo_later_constraint_visible_in_type_parameter.carbon
library "[[@TEST_NAME]]";

interface Z {
  let Z1: type;
  let Z2: type;
}

class C(T: Z where .Z1 = ()) {}

interface J {
  // Implied: .Z1 == (), but this is also explicitly required for J1.
  // CHECK:STDERR:        ╭─┤ fail_todo_later_constraint_visible_in_type_parameter.carbon:[[@LINE+14]]:25
  // CHECK:STDERR:        │ class C(T: Z where .Z1 = ()) {}
  // CHECK:STDERR:        ·         ─────────┬─────────
  // CHECK:STDERR:        ·                  ╰──┤ initializing generic parameter `T` declared here
  // CHECK:STDERR:        ·                     │ [InitializingGenericParam]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   let J1: Z where .Z2 = C(.Self) and .Z1 = ();
  // CHECK:STDERR:        ·                         ┳━━━━━━━
  // CHECK:STDERR:        ·                         ┗━━┫ error: cannot convert type `.Self` that implements
  // CHECK:STDERR:        ·                            ┃        `Z` into type implementing
  // CHECK:STDERR:        ·                            ┃        `Z where .(Z.Z1) = ()`
  // CHECK:STDERR:        ·                            ┃        [ConversionFailureFacetToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  let J1: Z where .Z2 = C(.Self) and .Z1 = ();
}

fn F(unused generic T: J) {}

class D;
// Satisfies the implied constraint in J.J1.
impl D as Z where .Z1 = () and .Z2 = C(.Self) {}
fn G(generic T: J where .J1 = D) {
  F(T);
}

// --- early_rewrite_applied.carbon
library "[[@TEST_NAME]]";

interface Z {
  let Z1: type;
  let Z2: type;
}

interface Tuple {}
impl () as Tuple {}
class C(T: Tuple) {}

interface J {
  // Implied: .Z1 == (), but this is also explicitly required for J1.
  let J1: Z where .Z1 = () and .Z2 = C(.Z1);
}

fn F(unused generic T: J) {}

class D;
// Satisfies the implied constraint in J.J1.
impl D as Z where .Z1 = () and .Z2 = C(()) {}
fn G(generic T: J where .J1 = D) {
  F(T);
}

// --- early_rewrite_applied_from_nested_self.carbon
library "[[@TEST_NAME]]";

interface Z {
  let Z1: type;
  let Z2: type;
}

interface Tuple {}
impl () as Tuple {}
class C(T: Tuple) {}

interface J {
  // Implied: .Z1 == (), but this is also explicitly required for J1.
  let J1: (Z where .Z1 = ()) where .Z2 = C(.Z1);
}

fn F(unused generic T: J) {}

class D;
// Satisfies the implied constraint in J.J1.
impl D as Z where .Z1 = () and .Z2 = C(()) {}
fn G(generic T: J where .J1 = D) {
  F(T);
}

// --- early_rewrite_applied_extra_indirection.carbon
library "[[@TEST_NAME]]";

interface Z {
  let Z1: type;
  let Z2: type;
}

interface Y {
  let Y1: Z;
}

interface Tuple {}
impl () as Tuple {}
class C(T: Tuple) {}

interface J {
  // .Z2 depends on an two nested accesses of rewrite constraints.
  let J1: Y & Z where .Y1 = .Self and .Z1 = () and .Z2 = C(.Y1.Z1);
}

fn F(unused generic T: J) {}

class D;
impl D as Z where .Z1 = () and .Z2 = C(()) {}
impl D as Y where .Y1 = D {}
fn G(generic T: J where .J1 = D) {
  F(T);
}

// --- named_constraint_before_early_rewrite.carbon
library "[[@TEST_NAME]]";

interface Z {
  let Z1: type;
  let Z2: type;
}
constraint N {
  extend require impls Z where .Z1 = ();
}

// No cycle because N sets `.Z1 = ()` first.
fn F(unused generic T: N where .Z1 = .Z2 and .Z2 = .Z1) {}

// --- early_rewrite_of_compound_access.carbon
library "[[@TEST_NAME]]";

interface Z {
  let Z1: type;
  let Z2: type;
}

interface Y {}
class NeedY(T: Y) {}

impl () as Y {}

// These are written differently but should behave the same.

// Designator access of `.Z1`.
fn F(generic _: Z where .Z1 = () and .Z2 = NeedY(.Z1)) {}

// Compound member access of `.Z1`.
fn G(generic _: Z where .Z1 = () and .Z2 = NeedY(.Self.(Z.Z1))) {}

// --- fail_todo_resolved_constraint_visible_in_type_parameter.carbon
library "[[@TEST_NAME]]";

interface Y {
  let Y1: type;
}

interface Z {
  let Z1: Y;
  let Z2: type;
  let Z3: type;
}

interface Tuple {}
impl () as Tuple {}
class C(T: Tuple) {}

interface J {
  // Implied: .Y1 impls Tuple, but this is also explicitly required for J1.
  let J1: Z & Y where .Y1 = () and .Z1 = .Self and .Z2 = .Z1.Y1 and .Z3 = C(.Z2);
}

fn F(unused generic T: J) {}

class D;
// Satisfies the implied constraint in J.J1.
impl D as Y where .Y1 = () {}
// CHECK:STDERR:        ╭─┤ fail_todo_resolved_constraint_visible_in_type_parameter.carbon:[[@LINE+8]]:25
// CHECK:STDERR: ->     │ impl D as Z where .Z1 = .Self and .Z2 = () and .Z3 = C(()) {}
// CHECK:STDERR:        ·                         ┳━━━━
// CHECK:STDERR:        ·                         ┗━━┫ error: cannot convert type `.Self` that implements
// CHECK:STDERR:        ·                            ┃        `Z` into type implementing `Y`
// CHECK:STDERR:        ·                            ┃        [ConversionFailureFacetToFacet]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
impl D as Z where .Z1 = .Self and .Z2 = () and .Z3 = C(()) {}
// CHECK:STDERR:        ╭─┤ fail_todo_resolved_constraint_visible_in_type_parameter.carbon:[[@LINE+9]]:31
// CHECK:STDERR: ->     │ fn G(generic T: J where .J1 = D) {
// CHECK:STDERR:        ·                               ┳
// CHECK:STDERR:        · ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛
// CHECK:STDERR:        · ┃ error: cannot convert type `D` into type implementing
// CHECK:STDERR:        · ┃        `Y & Z where .(Y.Y1) = () and .(Z.Z1) = .Self as Y and .(Z.Z2) = () and .(Z.Z3) = C(() as Tuple)`
// CHECK:STDERR:        · ┃        [ConversionFailureTypeToFacet]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn G(generic T: J where .J1 = D) {
  F(T);
}

// --- fail_todo_early_rewrite_from_previous_impls_constraint.carbon
library "[[@TEST_NAME]]";

interface Z {
  let Z1: type;
  let Z2: type;
}
interface Y {
  let Y1: type;
}

interface Tuple {}
impl () as Tuple {}
class C(U: Tuple);

constraint NY(V: type) {
  extend require impls Y where .Y1 = V;
}

// CHECK:STDERR:        ╭─┤ fail_todo_early_rewrite_from_previous_impls_constraint.carbon:[[@LINE+13]]:59
// CHECK:STDERR:        │ class C(U: Tuple);
// CHECK:STDERR:        ·         ────┬───
// CHECK:STDERR:        ·             ╰──┤ initializing generic parameter `U` declared here
// CHECK:STDERR:        ·                │ [InitializingGenericParam]
// CHECK:STDERR:        ┆
// CHECK:STDERR: ->     │ fn F(unused generic T: Z where .Z1 impls NY(()) and .Z2 = C(.Z1.(Y.Y1))) {}
// CHECK:STDERR:        ·                                                           ━━━━━━┳━━━━━━
// CHECK:STDERR:        · ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛
// CHECK:STDERR:        · ┃ error: cannot convert type `.(Z.Z1).(Y.Y1)` into type implementing `Tuple`
// CHECK:STDERR:        · ┃        [ConversionFailureTypeToFacet]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(unused generic T: Z where .Z1 impls NY(()) and .Z2 = C(.Z1.(Y.Y1))) {}

// --- fail_early_rewrite_correct_interface_wrong_self_access_rewrite_in_period_self.carbon
library "[[@TEST_NAME]]";

interface Z {
  let Z1: type;
  let Z2: type;
}
interface Y {
  let Y1: type;
}

interface Tuple {}
impl () as Tuple {}
class C(U: Tuple);

constraint NY(V: type) {
  extend require impls Y where .Y1 = V;
}

// This should fail: `T.(Y.Y1)` is rewritten to be `()` but `T.(Z.Z1).(Y.Y1)`
// is used in the argument to `C`.
//
// CHECK:STDERR:        ╭─┤ fail_early_rewrite_correct_interface_wrong_self_access_rewrite_in_period_self.carbon:[[@LINE+13]]:77
// CHECK:STDERR:        │ class C(U: Tuple);
// CHECK:STDERR:        ·         ────┬───
// CHECK:STDERR:        ·             ╰──┤ initializing generic parameter `U` declared here
// CHECK:STDERR:        ·                │ [InitializingGenericParam]
// CHECK:STDERR:        ┆
// CHECK:STDERR: ->     │ ... T: Z where .Self impls NY(()) and .Z1 impls Y and .Z2 = C(.Z1.(Y.Y1))) {}
// CHECK:STDERR:        ·                                                             ━━━━━━┳━━━━━━
// CHECK:STDERR:        · ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛
// CHECK:STDERR:        · ┃ error: cannot convert type `.(Z.Z1).(Y.Y1)` into type implementing `Tuple`
// CHECK:STDERR:        · ┃        [ConversionFailureTypeToFacet]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(unused generic T: Z where .Self impls NY(()) and .Z1 impls Y and .Z2 = C(.Z1.(Y.Y1))) {}

// --- fail_early_rewrite_correct_interface_wrong_self_access_rewrite_in_associated_constant.carbon
library "[[@TEST_NAME]]";

interface Z {
  let Z1: type;
  let Z2: type;
}
interface Y {
  let Y1: type;
}

interface Tuple {}
impl () as Tuple {}
class C(U: Tuple);

constraint NY(V: type) {
  extend require impls Y where .Y1 = V;
}

// This should fail: `T.(Z.Z1).(Y.Y1)` is rewritten to be `()` but `T.(Y.Y1)` is used
// in the argument to `C`.
//
// CHECK:STDERR:        ╭─┤ fail_early_rewrite_correct_interface_wrong_self_access_rewrite_in_associated_constant.carbon:[[@LINE+13]]:77
// CHECK:STDERR:        │ class C(U: Tuple);
// CHECK:STDERR:        ·         ────┬───
// CHECK:STDERR:        ·             ╰──┤ initializing generic parameter `U` declared here
// CHECK:STDERR:        ·                │ [InitializingGenericParam]
// CHECK:STDERR:        ┆
// CHECK:STDERR: ->     │ ...: Z where .Z1 impls NY(()) and .Self impls Y and .Z2 = C(.Self.(Y.Y1))) {}
// CHECK:STDERR:        ·                                                           ━━━━━━━┳━━━━━━━
// CHECK:STDERR:        · ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛
// CHECK:STDERR:        · ┃ error: cannot convert type `.(Y.Y1)` into type implementing `Tuple`
// CHECK:STDERR:        · ┃        [ConversionFailureTypeToFacet]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn G(unused generic T: Z where .Z1 impls NY(()) and .Self impls Y and .Z2 = C(.Self.(Y.Y1))) {}

// --- access_of_rewrite_from_nested_facet_type.carbon
library "[[@TEST_NAME]]";

interface Z {
  let X: type;
  let Y: type;
}

constraint NZ(PeriodY: type) {
  extend require impls Z where .X = PeriodY;
}

fn F(generic T: Z where .Y = {} and .X = NZ(.Y), generic U: T.X) -> U.(Z.X) {
  return {};
}

// --- fail_todo_chain_of_two.carbon
library "[[@TEST_NAME]]";

interface Z { let Z1: type; let Z2: type; let Z3: type; }

interface Tuple {}
impl () as Tuple {}
class C(T: Tuple) {}

// - The `() == .Z1` verifies that we can see a designator in the constraint,
//   even though `.Z1` could be replaced by `()`.
// - The `C(.Z1)` verifies that we can see the value of .Z1 even though it
//   comes through a chain of rewrites.
// CHECK:STDERR:        ╭─┤ fail_todo_chain_of_two.carbon:[[@LINE+13]]:72
// CHECK:STDERR:        │ class C(T: Tuple) {}
// CHECK:STDERR:        ·         ────┬───
// CHECK:STDERR:        ·             ╰──┤ initializing generic parameter `T` declared here
// CHECK:STDERR:        ·                │ [InitializingGenericParam]
// CHECK:STDERR:        ┆
// CHECK:STDERR: ->     │ fn F(generic _: Z where .Z1 = .Z2 and .Z2 = () and () == .Z1 and .Z3 = C(.Z1));
// CHECK:STDERR:        ·                                                                        ━━━┳━━
// CHECK:STDERR:        · ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛
// CHECK:STDERR:        · ┃ error: cannot convert type `.(Z.Z1)` into type implementing `Tuple`
// CHECK:STDERR:        · ┃        [ConversionFailureTypeToFacet]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(generic _: Z where .Z1 = .Z2 and .Z2 = () and () == .Z1 and .Z3 = C(.Z1));

// --- fail_todo_chain_of_three.carbon
library "[[@TEST_NAME]]";

interface Z { let Z1: type; let Z2: type; let Z3: type; let Z4: type; }

interface Tuple {}
impl () as Tuple {}
class C(T: Tuple) {}

// - The `() == .Z1` verifies that we can see a designator in the constraint,
//   even though `.Z1` could be replaced by `()`.
// - The `C(.Z1)` verifies that we can see the value of .Z1 even though it
//   comes through a chain of rewrites.
// CHECK:STDERR:        ╭─┤ fail_todo_chain_of_three.carbon:[[@LINE+13]]:86
// CHECK:STDERR:        │ class C(T: Tuple) {}
// CHECK:STDERR:        ·         ────┬───
// CHECK:STDERR:        ·             ╰──┤ initializing generic parameter `T` declared here
// CHECK:STDERR:        ·                │ [InitializingGenericParam]
// CHECK:STDERR:        ┆
// CHECK:STDERR: ->     │ ...here .Z1 = .Z2 and .Z2 = .Z3 and .Z3 = () and () == .Z1 and .Z4 = C(.Z1));
// CHECK:STDERR:        ·                                                                      ━━━┳━━
// CHECK:STDERR:        · ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛
// CHECK:STDERR:        · ┃ error: cannot convert type `.(Z.Z1)` into type implementing `Tuple`
// CHECK:STDERR:        · ┃        [ConversionFailureTypeToFacet]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(generic _: Z where .Z1 = .Z2 and .Z2 = .Z3 and .Z3 = () and () == .Z1 and .Z4 = C(.Z1));

// --- different_period_self_type_in_rewrite_and_use.carbon
library "[[@TEST_NAME]]";

interface Z { let Z1: type; let Z2: type; }
interface Y {}

interface Tuple {}
impl () as Tuple {}
class NeedTuple(T: Tuple) {}

// The type of `.Self` in the rewrite `.Z1 = ()` is `Z`. The type of `.Self`
// in the use of `.Z1` is `(Z & Y)`. If we need the `.Self` to have an equal
// constant value, then the lookup of `.Z1` will not find the rewrite.

fn F(generic _: (Z where .Z1 = ()) & Y where .Z2 = NeedTuple(.Z1));

interface X { let X1: type; }

// Now add a third layer. In the first facet type `.Self` has type `Z`. In
// the second, it has type `Z & X`. And in the third, it has type
// `Z & X & Y`.

fn G(generic _: ((Z where .Z1 = ()) & X where .X1 = .Z1) & Y where .Z2 = NeedTuple(.X1));

// --- access_through_period_self_param.carbon
library "[[@TEST_NAME]]";

class C { alias C1 = (); }

interface I(T: type) {
  let I1: type;
  let I2: type;
}

// The `where` introduces `.Self` of type `I(.Self)`. This verifies
// the type `I(.Self)` is seen consistently in the facet type. The `.Self`
// in `I(.Self)` is introduced as frozen and should be used as frozen
// throughout.
fn F(generic _: I(.Self) where .I1 = C and .I2 = .I1.C1) {}

// --- access_through_indirect_period_self_param.carbon
library "[[@TEST_NAME]]";

class C { alias C1 = (); }

interface I(T: type) {
  let I1: type;
  let I2: type;
}

// The `where` introduces `.Self` of type `I(.Self)`. This verifies
// the type `I(.Self)` is seen consistently in the facet type. The type
// `typeof(T)` is `I(.Self)` but the `.Self` value is thawed at that point
// since it refers to `T`. Whereas the `.Self` value introduced by `where`
// is frozen. So the result of `typeof(T)` when used in the facet type
// should be a new `I(.Self)` that refers to the current binding, and is
// frozen.
fn F(generic T: I(.Self),
     generic _: typeof(T) where .I1 = C and .I2 = .I1.C1) {}
