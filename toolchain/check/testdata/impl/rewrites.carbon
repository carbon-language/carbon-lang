// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/int.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/impl/rewrites.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/impl/rewrites.carbon

// --- rewrite_in_facet_type_before.carbon
library "[[@TEST_NAME]]";

interface I { let X: type; }
interface J {}

impl () as J {}

// This uses the earlier rewrite to see that we need `() impls J`.
impl forall [T: type] T as I where .X = () and .X impls J {}

// --- fail_rewrite_in_facet_type_before_missing_impl.carbon
library "[[@TEST_NAME]]";

interface I { let X: type; }
interface J {}

// .X does not impl J.
// CHECK:STDERR:        ╭─┤ fail_rewrite_in_facet_type_before_missing_impl.carbon:[[@LINE+8]]:1
// CHECK:STDERR: ->     │ impl forall [T: type] T as I where .X = () and .X impls J {}
// CHECK:STDERR:        · ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        · ┗━━┫ error: constraint `I where .(I.X) impls J and .(I.X) = ()` being
// CHECK:STDERR:        ·    ┃        implemented requires that `()` implements `J`
// CHECK:STDERR:        ·    ┃        [IdentifiedRequireImplsNotImplemented]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
impl forall [T: type] T as I where .X = () and .X impls J {}

// --- rewrite_in_facet_type_after.carbon
library "[[@TEST_NAME]]";

interface I { let X: type; }
interface J {}

impl () as J {}

// We don't see the rewrite until later, but when we look at the constraints
// required, we still need to see that we need `() impls J`.
impl forall [T: type] T as I where .X impls J and .X = () {}

// --- fail_rewrite_in_facet_type_after_missing_impl.carbon
library "[[@TEST_NAME]]";

interface I { let X: type; }
interface J {}

// .X does not impl J.
// CHECK:STDERR:        ╭─┤ fail_rewrite_in_facet_type_after_missing_impl.carbon:[[@LINE+8]]:1
// CHECK:STDERR: ->     │ impl forall [T: type] T as I where .X impls J and .X = () {}
// CHECK:STDERR:        · ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        · ┗━━┫ error: constraint `I where .(I.X) impls J and .(I.X) = ()` being
// CHECK:STDERR:        ·    ┃        implemented requires that `()` implements `J`
// CHECK:STDERR:        ·    ┃        [IdentifiedRequireImplsNotImplemented]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
impl forall [T: type] T as I where .X impls J and .X = () {}

// --- rewrite_in_named_constraint.carbon
library "[[@TEST_NAME]]";

interface I { let X: type; }
interface J {}

constraint GivesI {
  extend require impls I where .X = ();
}

impl () as J {}

// The rewrite from `extend` is inherited and should satisfy that `.X impls J`.
impl forall [T: type] T as GivesI where .X impls J {}

// --- fail_rewrite_in_named_constraint_missing_impl.carbon
library "[[@TEST_NAME]]";

interface I { let X: type; }
interface J {}

constraint GivesI {
  extend require impls I where .X = ();
}

// .X does not impl J.
// CHECK:STDERR:        ╭─┤ fail_rewrite_in_named_constraint_missing_impl.carbon:[[@LINE+8]]:1
// CHECK:STDERR: ->     │ impl forall [T: type] T as GivesI where .X impls J {}
// CHECK:STDERR:        · ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        · ┗━━┫ error: constraint `GivesI where () impls J` being implemented requires that
// CHECK:STDERR:        ·    ┃        `()` implements `J`
// CHECK:STDERR:        ·    ┃        [IdentifiedRequireImplsNotImplemented]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
impl forall [T: type] T as GivesI where .X impls J {}

// --- rewrite_and_impls_in_named_constraint.carbon
library "[[@TEST_NAME]]";

interface I { let X: type; }
interface J {}

constraint GivesI {
  extend require impls I where .X = ();
  require impls I where .X impls J;
}

impl () as J {}

// The rewrite from `extend` is inherited and should satisfy that `.X impls J`.
impl forall [T: type] T as GivesI {}

// --- fail_rewrite_and_impls_in_named_constraint_missing_impl.carbon
library "[[@TEST_NAME]]";

interface I { let X: type; }
interface J {}

constraint GivesI {
  extend require impls I where .X = ();
  require impls I where .X impls J;
}

// .X does not impl J.
// CHECK:STDERR:        ╭─┤ fail_rewrite_and_impls_in_named_constraint_missing_impl.carbon:[[@LINE+8]]:1
// CHECK:STDERR: ->     │ impl forall [T: type] T as GivesI {}
// CHECK:STDERR:        · ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        · ┗━━┫ error: constraint `GivesI` being implemented requires that `()` implements
// CHECK:STDERR:        ·    ┃        `J`
// CHECK:STDERR:        ·    ┃        [IdentifiedRequireImplsNotImplemented]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
impl forall [T: type] T as GivesI {}

// --- rewrite_in_facet_type_before_with_generic_param.carbon
library "[[@TEST_NAME]]";

interface I { let X: type; }
interface J(T: type) {}

impl () as J(()) {}

// This uses the earlier rewrite to see that we need `() impls J(())`.
impl forall [T: type] T as I where .X = () and .X impls J(.X) {}

// --- rewrite_in_facet_type_after_with_generic_param.carbon
library "[[@TEST_NAME]]";

interface I { let X: type; }
interface J(T: type) {}

impl () as J(()) {}

// We don't see the rewrite until later, but when we look at the constraints
// required, we still need to see that we need `() impls J(())`.
impl forall [T: type] T as I where .X impls J(.X) and .X = () {}

// --- impl_lookups_in_declaration_find_own_impl.carbon
library "[[@TEST_NAME]]";

class C {}
class G(T: type) {}

interface Z(R: type) {
  let Z1: type;
}
interface Y(S: type) {}

impl forall [T: type] () as Y(G(T)) {}
impl forall [T: type] {} as Y(G(T)) {}

// This is a blanket impl that overlaps with (but is less specific than)
// `G(C) as Z(G(C))`, which is the next impl below.
impl forall [T: type, U: type] G(T) as Z(U) where .Z1 impls Y(G(T)) and .Z1 = {} {}

// The query `G(C) as Z(G(C))` is concrete so any lookups will result in a final
// witness. The constraint facet type contains `.Z1` which causes a lookup
// for `G(C) as Z(G(C))`. But this lookup occurs before the impl declaration
// is even completed, so the impl does not yet exist according to check.
//
// The naive result is that the lookup finds overlapping impl above, and
// `.Z1` evaluates to `{}` which is incorrect. Then a later query finds this
// impl and `.Z1` evaluates to `()`. We diagnose that as a poisoning error,
// where this impl changes the possible value of `.Z1` after a concrete
// query was made for it.
//
// The correct result is for the witness of `G(C) as Z(G(C))` to point to
// this impl, even though it does not yet exist. No impl lookup should occur
// for the interface being impl'd from within the declaration. Then `.Z1`
// consistently evaluates to `()`.
impl G(C) as Z(G(C)) where .Z1 impls Y(G(C)) and .Z1 = () {}

fn F() {
  G(C) as Z(G(C));
}

// --- impl_lookups_in_declaration_find_own_impl_with_compound_member_access.carbon
library "[[@TEST_NAME]]";

class C {}
class D(T: type) {}

interface Z(R: type) {
  let Z1: type;
  let Z2: type;
}

// This is a blanket impl that overlaps with (but is less specific than)
// `D(C) as Z(D(C))`, which is the next impl below.
impl forall [T: type, U: type] D(T) as Z(U) where .Z1 = {} and .Z2 = {} {}

// The query `D(C) as Z(D(C))` is concrete so any lookups will result in a
// final witness. The constraint facet type contains an assignment to `.Z1`
// which causes a lookup for `D(C) as Z(D(C))`. But this lookup occurs
// before the impl declaration is even completed, so the impl does not yet
// exist according to check.
//
// This is like `impl_lookups_in_declaration_find_own_impl.carbon` above,
// but the access of `.Z2` into the impl is done through compound member
// access which tests different semir construction paths. It should resolve
// to `()`, not to `{}` from the blanket impl above.
impl D(C) as Z(D(C)) where .Z1 = .Self.(Z(D(C)).Z2) and .Z2 = () {}

fn F() {
  D(C) as (Z(D(C)) where .Z1 = () and .Z2 = ());
}

// --- fail_impl_lookups_in_declaration_with_concrete_self_find_other_impl.carbon
library "[[@TEST_NAME]]";

class C {}
class G(T: type) {}

interface Z(R: type) {
  let Z1: type;
  let Z2: type;
}

// This is a blanket impl that overlaps with (but is less specific than)
// `G(C) as Z(G(C))`, which is the next impl below.
impl forall [T: type, U: type] G(T) as Z(U) where .Z1 = {} and .Z2 = {} {}

// The query `G(C) as Z(G(C))` is concrete so any lookups will result in a
// final witness. Since the query is not done through `.Self` we find the
// impl above, which poisons this impl.
// CHECK:STDERR:        ╭─┤ fail_impl_lookups_in_declaration_with_concrete_self_find_other_impl.carbon:[[@LINE+17]]:34
// CHECK:STDERR:        │ impl forall [T: type, U: type] G(T) as Z(U) where .Z1 = {} and .Z2 = {} {}
// CHECK:STDERR:        · ────────────────────────────────────┬────────────────────────────────────
// CHECK:STDERR:        ·                                     ╰──┤ the use had selected the `impl` here
// CHECK:STDERR:        ·                                        │ [PoisonedImplLookupConcreteResultNotePreviousImpl]
// CHECK:STDERR:        ┆
// CHECK:STDERR: ->     │ impl G(C) as Z(G(C)) where .Z1 = G(C).(Z(G(C)).Z2) and .Z2 = () {}
// CHECK:STDERR:        · ────────────────────────────────┬┳━━━━━━━━━━━━━━━━───────────────
// CHECK:STDERR:        ·                                 │┗━━┫ error: found `impl` that would change the
// CHECK:STDERR:        ·                                 │   ┃        result of an earlier use of
// CHECK:STDERR:        ·                                 │   ┃        `G(C) as Z(G(C))`
// CHECK:STDERR:        ·                                 │   ┃        [PoisonedImplLookupConcreteResult]
// CHECK:STDERR:        ·                                 ╰─────┤ the use would select the `impl` here but
// CHECK:STDERR:        ·                                       │ it was not found yet
// CHECK:STDERR:        ·                                       │ [PoisonedImplLookupConcreteResultNoteBadImpl]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
impl G(C) as Z(G(C)) where .Z1 = G(C).(Z(G(C)).Z2) and .Z2 = () {}

// --- impl_lookups_in_declaration_find_own_impl_with_named_constraint.carbon
library "[[@TEST_NAME]]";

class C {}
class G(T: type) {}

interface Z(R: type) {
  let Z1: type;
}
interface Y(S: type) {}

impl forall [T: type] () as Y(G(T)) {}
impl forall [T: type] {} as Y(G(T)) {}

impl forall [T: type, U: type] G(T) as Z(U) where .Z1 impls Y(G(T)) and .Z1 = {} {}

constraint N(T: type) {
  extend require impls Z(G(T));
}

// See impl_lookups_in_declaration_find_own_impl.carbon for an explanation of
// this test. We are testing the same things, except we put the impl's
// target interface into a named constraint.
impl G(C) as N(C) where .Z1 impls Y(G(C)) and .Z1 = () {}

fn F() {
  G(C) as Z(G(C));
}

// --- lookup_for_impl_with_period_self_in_constraint.carbon
library "[[@TEST_NAME]]";

class C {}
class G(T: type) {}

interface Z(R: type) {
  let Z1: type;
}
interface Y(S: type) {}

impl forall [T: type] () as Y(G(T)) {}

// We don't want `.Self` references to escape the `impl` decl, so this tests
// a scenario where they used to escape and cause an infinite cycle.
//
// The impl lookup in `F()` finds this impl, which has a `.Self` in its set
// of constraints (in `.Z1 impls ...`). The lookup operation can't
// identify the constraint and replace `.Self` without creating a new
// witness that causes a lookup for this impl again.
impl forall [T: type, U: type] G(T) as Z(U) where .Z1 impls Y(G(T)) and .Z1 = () {}

fn F() {
  G(C) as Z(G(C));
}

// --- where_that_does_not_constrain_impl.carbon
library "[[@TEST_NAME]]";

interface Z {
  let Z1: type;
}
interface Y(T: type) {}

interface Tuple {}
impl () as Tuple {}

// This test puts a `where` expression in two problematic places:
// - The `where` in the generic constraint for the impl should _not_ refer to
//   the impl. It should have a non-final witness for the `.Z1` access.
// - The `where` in the generic argument to `Y` does not constrain the impl's
//   self type so the access `.Z1` should also have a symbolic witness, not a
//   witness for the impl itself.
//
// If done incorrectly, either of the above may become a witness for the impl
// itself, which is incorrect and results in a lookup into an empty witness
// table (for `Y`) when looking for `.Z1`.
//
// Also if done incorrectly, we may declare that lookups in `Z` are for the
// current impl, because of the `Z where ...` in the argument for `Y` if we
// mistake that as being `impl as Z where ...`. That would result in the later
// access `.Self.(Z.Z1)` becoming a witness for the impl itself, which would try
// to find a value for `.Z1` in the empty witness table for `Y`.
impl forall [T: Z where .Z1 = ()] T as Y(Z where .Z1 = ())
  where .Self impls Z and .Self.(Z.Z1) impls Tuple {}

// --- fail_rewrite_error_on_lhs.carbon
library "[[@TEST_NAME]]";

interface Y {
  let Y1: type;
}
interface Z(T: type) {
  let Z1: type;
}
class C(T: Y) {
  // CHECK:STDERR:        ╭─┤ fail_rewrite_error_on_lhs.carbon:[[@LINE+14]]:9
  // CHECK:STDERR: ->     │   alias A = Z(T.Y1) where .Z1 = ();
  // CHECK:STDERR:        ·         ┳
  // CHECK:STDERR:        ·         ┗━━┫ error: accessing member from impl before it has a defined value
  // CHECK:STDERR:        ·            ┃        [ImplAccessMemberBeforeSet]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        │   alias B = C(Self).A;
  // CHECK:STDERR:        ·             ────┬────
  // CHECK:STDERR:        ·                 ╰──┤ in monomorphization of `C(() as Y)` here
  // CHECK:STDERR:        ·                 │  │ [ResolvingSpecificHere]
  // CHECK:STDERR:        ·                 ╰────┤ in completion of type `C(() as Y)` here
  // CHECK:STDERR:        ·                      │ [InTypeCompletion]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  alias A = Z(T.Y1) where .Z1 = ();
}
impl () as Y {
  // This instantiates the template `Z(Self.Y1) where .Z1 = ()`. But Y1 is
  // not set yet, so the access evaluates to an error. That makes the type
  // of the implied `.Self` in `.Z1` an error, which ultimately makes the
  // LHS of the `.Z1 = ()` rewrite into an error.
  alias B = C(Self).A;
  where Y1 = ();
}
