// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/convert.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/impl/period_self.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/impl/period_self.carbon

// --- period_self_converted_in_impl_as_decl.carbon
library "[[@TEST_NAME]]";

interface Z {
  let Z1: type;
}

interface Y {}
impl forall [T: Z] T as Y {}

class C(T: Z & Y) {}

class D;
// This forms the specific `C(.Self)` where `.Self` is of type `Z`
// but we need type `Z & Y` so a conversion takes place. This forms
// a FacetValue with two witnesses. The witness for `Y` is symbolic
// (due to .Self) and points to the impl above. But the witness for
// `Z` is not symbolic and points to the impl being declared here.
//@dump-sem-ir-begin
impl D as Z where .Z1 = C(.Self) {}
//@dump-sem-ir-end

// --- fail_todo_period_self_converted_in_specific_in_named_constraint.carbon
library "[[@TEST_NAME]]";

interface Z {
  let Z1: type;
}

interface Y {}
impl forall [T: Z] T as Y {}

class C(T: Z & Y) {}

constraint N(PeriodSelf: Z & Y) {
  //@dump-sem-ir-begin
  extend require impls Z where .Z1 = C(PeriodSelf);
  //@dump-sem-ir-end
}

class D;
// Verify that the FacetValue in the specific of `C` gets the same witness,
// which is for this impl, both when written directly in the facet type and
// through a named constraint.
//@dump-sem-ir-begin
// CHECK:STDERR:        ╭─┤ fail_todo_period_self_converted_in_specific_in_named_constraint.carbon:[[@LINE+11]]:1
// CHECK:STDERR: ->     │ impl D as Z where .Z1 = C(.Self) and .Self impls N(.Self) {}
// CHECK:STDERR:        · ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        · ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛
// CHECK:STDERR:        · ┃ error: constraint
// CHECK:STDERR:        · ┃        `Z where .Self impls N(.Self as Z & Y) and .(Z.Z1) = C(.Self as Z & Y)`
// CHECK:STDERR:        · ┃        being implemented requires that `D.(Z.Z1)` equals `C(D as Z & Y)`;
// CHECK:STDERR:        · ┃        found `C(D as Z & Y)` and `C(D as Z & Y)`
// CHECK:STDERR:        · ┃        [IdentifiedRequireImplsNotEquivalent]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
impl D as Z where .Z1 = C(.Self) and .Self impls N(.Self) {}
//@dump-sem-ir-end

// --- period_self_converted_in_specific_in_named_constraint_from_generic_impl.carbon
library "[[@TEST_NAME]]";

interface Z {
  let Z1: type;
}

interface Y {}
impl forall [T: Z] T as Y {}

class C(T: Z & Y) {}

constraint N(PeriodSelf: Z & Y) {
  //@dump-sem-ir-begin
  require impls Z where .Z1 = C(PeriodSelf);
  //@dump-sem-ir-end
}

interface X {}
// Verify that the FacetValue in the specific of `C` gets the same witness,
// which is for this impl, both when written directly in the facet type and
// through a named constraint.
//@dump-sem-ir-begin
impl forall [U: X] U as Z where .Z1 = C(.Self) and .Self impls N(.Self) {}
//@dump-sem-ir-end

// --- fail_todo_early_rewrite_query_indirectly_in_interface_specific.carbon
library "[[@TEST_NAME]]";

interface Z {
  let Z1: type;
  let Z2: type;
}
interface Y(V: type) {}

class B(U: type) {}
impl forall [T: Z] T as Y(B(T.Z1)) {}

class C(T: Y(B({}))) {}
// Forming the specific C(.Self) does a lookup for `.Self as Y(B({}))`.
// That matches the type structure of the first impl, so it forms
// the specific `Y(B(.Self.(Z.Z1)))` which requires the access of `.Z1` to
// evaluate to `{}` from the facet type being declared.
//
// TODO: Using an `ImplWitnessAccess` to pull a value out of a specific
// (through a symbolic witness on `.Self`) doesn't look on the
// `where_stack` for rewrites into `.Self`.
//
// CHECK:STDERR:        ╭─┤ fail_todo_early_rewrite_query_indirectly_in_interface_specific.carbon:[[@LINE+14]]:39
// CHECK:STDERR:        │ class C(T: Y(B({}))) {}
// CHECK:STDERR:        ·         ─────┬─────
// CHECK:STDERR:        ·              ╰──┤ initializing generic parameter `T` declared here
// CHECK:STDERR:        ·                 │ [InitializingGenericParam]
// CHECK:STDERR:        ┆
// CHECK:STDERR: ->     │ impl () as Z where .Z1 = {} and .Z2 = C(.Self) {}
// CHECK:STDERR:        ·                                       ┳━━━━━━━
// CHECK:STDERR:        ·                                       ┗━━┫ error: cannot convert type `.Self`
// CHECK:STDERR:        ·                                          ┃        that implements `Z` into type
// CHECK:STDERR:        ·                                          ┃        implementing `Y(B({}))`
// CHECK:STDERR:        ·                                          ┃        [ConversionFailureFacetToFacet]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
impl () as Z where .Z1 = {} and .Z2 = C(.Self) {}

fn F() {
  // TODO: Once the above works, we are left with a specific for
  // `C(() as Y(B({})))` in the impl decl, which should find the blanket
  // impl `T as Y(...)` above. But the witness with `()` in it loses the
  // fact that `() impls Z` if we just replace `.Self` with `()` directly,
  // so the lookup witness doesn't find an impl and stays symbolic.
  //
  // Then we form the same specific here, with `C(())` but this one doesn't
  // go through `.Self` substitution. It converts `()` to `Y(B({}))` which
  // uses the `() as Z` impl and the `T as Y(...)` impl above, resulting in
  // final witnesses. The mismatch in the witnesses causes the conversion
  // here to fail.
  //
  // We can:
  // - Defer substing `.Self` until even later for identified facet types,
  //   until the point where we replace witnesses. Then we can replace it
  //   with a FacetValue that knows `() impls Z`.
  // - When replacing witnesses to collect rewrites, modify
  //   LookupImplWitness query self if it's the impls self to be a facet
  //   value that knows `() impls Z`.
  // - Note that the witness will ultimately strip that FacetValue again,
  //   and we can only use it in eval if it has a single interface in its
  //   type and it matches the query type, so we may need more than this.
  //
  // CHECK:STDERR:        ╭─┤ fail_todo_early_rewrite_query_indirectly_in_interface_specific.carbon:[[@LINE+13]]:37
  // CHECK:STDERR:        │ class C(T: Y(B({}))) {}
  // CHECK:STDERR:        ·         ─────┬─────
  // CHECK:STDERR:        ·              ╰──┤ initializing generic parameter `T` declared here
  // CHECK:STDERR:        ·                 │ [InitializingGenericParam]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   () as (Z where .Z1 = {} and .Z2 = C(()));
  // CHECK:STDERR:        ·                                     ┳━━━━
  // CHECK:STDERR:        ·                                     ┗━━┫ error: cannot convert type `()` into
  // CHECK:STDERR:        ·                                        ┃        type implementing `Y(B({}))`
  // CHECK:STDERR:        ·                                        ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  () as (Z where .Z1 = {} and .Z2 = C(()));
}

// --- fail_early_rewrite_query_indirectly_in_interface_specific_out_of_order.carbon
library "[[@TEST_NAME]]";

interface Z {
  let Z1: type;
  let Z2: type;
}
interface Y(V: type) {}

class B(U: type) {}
// Forming a specific for this impl forms the specific `B(T.Z2)`, which
// tries to perform the access `T.Z2`.
impl forall [T: Z] T as Y(B(T.Z2)) {}

class C(T: Y(B({}))) {}
// We form the RHS of Z1 before we see the value for Z2. That means that
// `C` requires `.Z2 == {}` before we know a value for Z2.
//
// CHECK:STDERR:        ╭─┤ fail_early_rewrite_query_indirectly_in_interface_specific_out_of_order.carbon:[[@LINE+13]]:26
// CHECK:STDERR:        │ class C(T: Y(B({}))) {}
// CHECK:STDERR:        ·         ─────┬─────
// CHECK:STDERR:        ·              ╰──┤ initializing generic parameter `T` declared here
// CHECK:STDERR:        ·                 │ [InitializingGenericParam]
// CHECK:STDERR:        ┆
// CHECK:STDERR: ->     │ impl () as Z where .Z1 = C(.Self) and .Z2 = {} {}
// CHECK:STDERR:        ·                          ┳━━━━━━━
// CHECK:STDERR:        ·                          ┗━━┫ error: cannot convert type `.Self` that implements
// CHECK:STDERR:        ·                             ┃        `Z` into type implementing `Y(B({}))`
// CHECK:STDERR:        ·                             ┃        [ConversionFailureFacetToFacet]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
impl () as Z where .Z1 = C(.Self) and .Z2 = {} {}

// --- fail_todo_early_rewrite_query_indirectly_in_where.carbon
library "[[@TEST_NAME]]";

interface Z {
  let Z1: type;
  let Z2: type;
}
interface Y { let Y1: type; }
impl forall [T: Z] T as Y where .Y1 = T.Z1 {}

impl () as Z where .Z1 = {} and .Z2 = .Self.(Y.Y1) {}

fn F() {
  // TODO: This requires the impl to have determined that .Z2 = {}.
  //
  // CHECK:STDERR:        ╭─┤ fail_todo_early_rewrite_query_indirectly_in_where.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   () as (Z where .Z1 = {} and .Z2 = {});
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `()` into type implementing
  // CHECK:STDERR:        ·      ┃        `Z where .(Z.Z1) = {} and .(Z.Z2) = {}`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  () as (Z where .Z1 = {} and .Z2 = {});
}

// --- fail_todo_early_rewrite_query_indirectly_in_where_with_constant_id_ordering.carbon
library "[[@TEST_NAME]]";

interface Z {
  let Z1: type;
  let Z2: type;
}
interface Y { let Y1: type; }
impl forall [T: Z] T as Y where .Y1 = T.Z1 {}

// The identified facet type of the impl stores rewrite constraints in
// some order. It happens to be in the order of the rewrite LHS
// constant ids. This manufactures a constant id for `.Z2` before `.Z1`
// which makes the order we visit rewrites in the impl's identified facet
// type go in the same order.
//
// TODO: The order of constant ids should not affect the ability of
// .Z2 to see .Z1, when .Z1 is written first.
impl {} as Z where .Z2 = () and .Z1 = () {}

impl () as Z where .Z1 = {} and .Z2 = .Self.(Y.Y1) {}

fn F() {
  // CHECK:STDERR:        ╭─┤ fail_todo_early_rewrite_query_indirectly_in_where_with_constant_id_ordering.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   () as (Z where .Z1 = {} and .Z2 = {});
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `()` into type implementing
  // CHECK:STDERR:        ·      ┃        `Z where .(Z.Z2) = {} and .(Z.Z1) = {}`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  () as (Z where .Z1 = {} and .Z2 = {});
}

// --- fail_todo_early_rewrite_query_indirectly_in_where_out_of_order.carbon
library "[[@TEST_NAME]]";

interface Z {
  let Z1: type;
  let Z2: type;
}
interface Y { let Y1: type; }
impl forall [T: Z] T as Y where .Y1 = T.Z2 {}

// TODO: This should resolve to `.Z1 = {} and .Z2 = {}`, but .Z2 is not known
// yet when we evaluate the RHS of `.Z1`. Maybe through the use of implied
// constraints?
impl () as Z where .Z1 = .Self.(Y.Y1) and .Z2 = {} {}

fn F() {
  // CHECK:STDERR:        ╭─┤ fail_todo_early_rewrite_query_indirectly_in_where_out_of_order.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   () as (Z where .Z1 = {} and .Z2 = {});
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `()` into type implementing
  // CHECK:STDERR:        ·      ┃        `Z where .(Z.Z1) = {} and .(Z.Z2) = {}`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  () as (Z where .Z1 = {} and .Z2 = {});
}

// --- fail_todo_early_rewrite_query_in_deduce.carbon
library "[[@TEST_NAME]]";

interface Z {
  let Z1: type;
  let Z2: type;
}

interface Y {}
impl forall [T: Z where .Z1 = {}] T as Y {}

class C(T: Y) {}
impl () as Z where .Z1 = {} and .Z2 = C(.Self) {}

fn F() {
  // TODO: We need the fact that `.Self impls Z` and `.Z1 = {}` to survive
  // when `.Self` is being converted to `Y`. We end up with a symbolic
  // witness for `() as Y` in the witness table for `.Z2` but a  final
  // witness from the `T as Y` impl above in the facet type here.
  // CHECK:STDERR:        ╭─┤ fail_todo_early_rewrite_query_in_deduce.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   () as (Z where .Z1 = {} and .Z2 = C(.Self));
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `()` into type implementing
  // CHECK:STDERR:        ·      ┃        `Z where .(Z.Z1) = {} and .(Z.Z2) = C(.Self as Y)`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  () as (Z where .Z1 = {} and .Z2 = C(.Self));
}

// --- period_self_conversion_in_generic_impl.carbon
library "[[@TEST_NAME]]";

interface X {}
interface Y {}
interface Z { let Z1: type; }
impl forall [T: Z] T as Y {}
class C(T: Z & Y) {}

// C(.Self) makes a FacetValue with witnesses for Z and Y. The witness for Z
// should be an `ImplWitness` for the generic impl in the witness table.
//@dump-sem-ir-begin
impl forall [U: X] U as Z where .Z1 = C(.Self) {}
//@dump-sem-ir-end

// --- fail_todo_class_specific_accesses_impl_witness_table_order_one.carbon
library "[[@TEST_NAME]]";

interface Z {
  let Z1: type;
  let Z2: type;
  fn F();
}
constraint N {
  extend require impls Z where .Z1 = {};
}

class C(T: Z) { alias C1 = T.Z1; }
// TODO: What order should we resolve rewrite constraints in when some
// come from a named constraint? Should this fail? Or should the inverse
// ordering fail? Or neither?
// CHECK:STDERR:        ╭─┤ fail_todo_class_specific_accesses_impl_witness_table_order_one.carbon:[[@LINE+7]]:1
// CHECK:STDERR: ->     │ impl () as N where .Z2 = C(.Self).C1 {
// CHECK:STDERR:        · ━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·             ┗━━┫ error: accessing member from impl before it has a defined value
// CHECK:STDERR:        ·                ┃        [ImplAccessMemberBeforeSet]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
impl () as N where .Z2 = C(.Self).C1 {
  fn F() {
    let _: ().(Z.Z1) = {};
    let _: ().(Z.Z2) = {};
  }
}

// --- class_specific_accesses_impl_witness_table_order_two.carbon
library "[[@TEST_NAME]]";

interface Z {
  let Z1: type;
  let Z2: type;
  fn F();
}

class C(T: Z) { alias C1 = T.Z1; }
constraint N {
  extend require impls Z where .Z2 = C(.Self).C1;
}

impl () as N where .Z1 = {} {
  fn F() {
    let _: ().(Z.Z1) = {};
    let _: ().(Z.Z2) = {};
  }
}

// --- fail_concrete_query_from_impl_decl_for_impl_target.carbon
library "[[@TEST_NAME]]";

interface X {}
interface Z { let Z1: type; let Z2: type; }
impl forall [U: X] U as Z where .Z1 = {} and .Z2 = {} {}
// CHECK:STDERR:        ╭─┤ fail_concrete_query_from_impl_decl_for_impl_target.carbon:[[@LINE+18]]:23
// CHECK:STDERR:        │ impl forall [U: X] U as Z where .Z1 = {} and .Z2 = {} {}
// CHECK:STDERR:        · ───────────────────────────┬───────────────────────────
// CHECK:STDERR:        ·                            ╰──┤ the use had selected the `impl` here
// CHECK:STDERR:        ·                               │ [PoisonedImplLookupConcreteResultNotePreviousImpl]
// CHECK:STDERR:        ┆
// CHECK:STDERR: ->     │ class C(U: X) { alias C1 = U.(Z.Z1); }
// CHECK:STDERR:        ·                       ┳━
// CHECK:STDERR:        ·                       ┗━━┫ error: found `impl` that would change the result of
// CHECK:STDERR:        ·                          ┃        an earlier use of `() as Z`
// CHECK:STDERR:        ·                          ┃        [PoisonedImplLookupConcreteResult]
// CHECK:STDERR:        ┆
// CHECK:STDERR:        │ impl () as Z where .Z1 = () and .Z2 = C(()).C1 {}
// CHECK:STDERR:        · ──────────────┬─────────────────────────────────
// CHECK:STDERR:        ·               ╰──┤ the use would select the `impl` here but it was not found yet
// CHECK:STDERR:        ·                  │ [PoisonedImplLookupConcreteResultNoteBadImpl]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
class C(U: X) { alias C1 = U.(Z.Z1); }

impl () as X {}
// `C(())` performs a lookup for `() as Z` which finds the impl above
// because this impl doesn't yet exist. Then the concrete query for
// `() as Z` is changed to find this impl, which creates a poison error.
//
// Note, C(.Self) would behave differently, allowing the lookup to be
// attached to this impl.
impl () as Z where .Z1 = () and .Z2 = C(()).C1 {}

// --- symbolic_query_from_impl_decl_for_impl_target.carbon
library "[[@TEST_NAME]]";

interface X {}
interface Z { let Z1: type; let Z2: type; }
impl forall [U: X] U as Z where .Z1 = {} and .Z2 = {} {}
class C(U: X) { alias C1 = U.(Z.Z1); }

// Support both C(()) and C({}) concrete types.
impl () as X {}
impl {} as X {}

// This creates a specific C(.Self) with a witness for `.Self as Z` that
// should refer back to this impl so that `U.(Z.Z1)` finds the concrete
// value `()`.
impl () as Z where .Self impls X and .Z1 = () and .Z2 = C(.Self).C1 {}

// Outside the impl we form specific `C(.Self)` again. The specific here
// should be symbolic. `C(()).C1` should be `()` from the concrete impl,
// but C({}).C1 should be `{}` from the generic impl.
eval fn G(generic T: Z where .Self impls X and .Z2 = C(.Self).C1) -> type {
  return T.Z2;
}

fn F() {
  let _: G(()) = ();
  let _: G({}) = {};
}

// --- fail_todo_period_self_loses_interior_type_u_impls_x.carbon
library "[[@TEST_NAME]]";

interface X {}
interface Y(T: X) {}
interface Z { let Z1: type; }

impl forall [U: X] (U,) as X {}

// TODO: U impls X, and `.Self` represents `(U,)`, but we lose that fact
// when we lookup `.Self as X`, so we don't find the `(U,) as X` impl
// above. Implied constraints should allow this to work since `Y(.Self)`
// implies that `.Self impls X` and we don't need to check for the
// constraints until the end of the impl definition, when we can replace
// `.Self` with `(U,)` and thus find the impls we need.
// CHECK:STDERR:        ╭─┤ fail_todo_period_self_loses_interior_type_u_impls_x.carbon:[[@LINE+15]]:46
// CHECK:STDERR:        │ interface Y(T: X) {}
// CHECK:STDERR:        ·             ──┬─
// CHECK:STDERR:        ·               ╰──┤ initializing generic parameter `T` declared here
// CHECK:STDERR:        ·                  │ [InitializingGenericParam]
// CHECK:STDERR:        ┆
// CHECK:STDERR: ->     │ impl forall [U: X] (U,) as Z where .Z1 impls Y(.Self) {}
// CHECK:STDERR:        ·                                              ┳━━━━━━━
// CHECK:STDERR:        ·                                              ┗━━┫ error: cannot convert type
// CHECK:STDERR:        ·                                                 ┃        `.Self` that implements
// CHECK:STDERR:        ·                                                 ┃        `Z` into type
// CHECK:STDERR:        ·                                                 ┃        implementing `X`
// CHECK:STDERR:        ·                                                 ┃        [ConversionFailureFacetToFacet]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
impl forall [U: X] (U,) as Z where .Z1 impls Y(.Self) {}

// --- concrete_specific_inside_impl_decl.carbon
library "[[@TEST_NAME]]";

class C(U: type) {}
interface Z { let Z1: C(()); }
// Inside an impl decl, we use ImplSelfWitness to replace LookupImplWitness
// into `.Self`. If we then tag specifics indiscriminately so that we keep
// such specifics separate, we can also tag specifics without any
// ImplSelfWitness involved, such as `C(())`. Then that specific has a
// different ID than the specific `C(())` written in `Z`, and the types
// don't match when they should.
impl () as Z where .Z1 = ({} as C(())) {}

// --- nested_period_self_not_substed_in_identify.carbon
library "[[@TEST_NAME]]";

interface Z {
  let Z1: type;
  let Z2: type;
}
interface Y(T: type) {}

// Provides an impl for `Y(Z where .Z2 = .Self.(Z.Z1))`. Notably this `.Self`
// does not refer to the `()` type from the `impl as`, it remains abstract.
impl () as Y(Z where .Z2 = .Z1) {}

// Pollute lookups for `().(Z.Z1)` so that we can find mistakes below.
impl () as Z where .Z1 = {} and .Z2 = {} {}

fn F() {
  // Identifies the facet type `Y(Z where .Z2 = .Self.(Z.Z1))`. We are testing
  // that identify does not recurse into the nested facet type and replace the
  // `.Self` in the .Z1 access. If it does, we get `Y(Z where .Z2 = {})` which
  // does not match the `impl as`, so the conversion fails.
  () as Y(Z where .Z2 = .Z1);
}

// --- nested_where_facet_type_in_require.carbon
library "[[@TEST_NAME]]";

interface Z {
  let Z1: type;
  let Z2: type;
}
interface Y(T: type) {}

constraint N {
  // Extends facet type `Y(Z where .Z2 = .Self.(Z.Z1))`. Notably this `.Self`
  // does not refer to the `Self` binding, it remains abstract.
  extend require impls Y(Z where .Z2 = .Z1);
}
// Provides an impl for `Y(Z where .Z2 = .Self.(Z.Z1))`. When identifying the
// facet type N, we must not substitute `()` into the nested `.Self` found in
// the extended facet type.
impl () as N {}

// Pollute lookups for `().(Z.Z1)` so that we can find mistakes below.
impl () as Z where .Z1 = {} and .Z2 = {} {}

fn F() {
  // Verifies we don't substitute .Self in the access of .Z1 here, and that we
  // didn't substitute it in the targeted interface of `impl () as N`. If we did
  // the former, we get `.Z2 = {}` here. If we did the latter, we get
  // `.Z2 = ().(Z.Z1)` in the impl's constraint. In either case, this
  // conversion would fail.
  () as Y(Z where .Z2 = .Z1);
}

// --- period_self_in_forall_binding_type.carbon
library "[[@TEST_NAME]]";

interface Z(T: type) {}
interface Y(T: type) {}
class C(T: type) {}

// The type of `T` contains a `.Self` that refers to `T`. When we identify
// `Y(T)` we must not recurse into the type of `T` and replace `.Self` with
// `C(T)`.
impl forall [T: Z(.Self)] C(T) as Y(T) {}

impl forall [T: type] T as Z(T) {}

fn F(generic T: type) {
  // Verify that we're converting to `Y(T)` where `T impls Z(T)`. Not where
  // `T impls Z(C(T))`, which would mean we replaced the `.Self` incorrectly.
  C(T) as Y(T);
}

// CHECK:STDOUT: --- period_self_converted_in_impl_as_decl.carbon = $period_self_converted_in_impl_as_decl
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %Z.type: type = facet_type <@Z> [concrete]
// CHECK:STDOUT:   %Z.assoc_type: type = assoc_entity_type @Z [concrete]
// CHECK:STDOUT:   %assoc0.3fa: %Z.assoc_type = assoc_entity element0, @Z.WithSelf.%Z1 [concrete]
// CHECK:STDOUT:   %facet_type: type = facet_type <@Z & @Y> [concrete]
// CHECK:STDOUT:   %C.type: type = parameterized_class_name_type @C [concrete]
// CHECK:STDOUT:   %C.generic: %C.type = struct_value () [concrete]
// CHECK:STDOUT:   %D: type = class_type @D [concrete]
// CHECK:STDOUT:   %.Self.frozen.493: %Z.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %.Self.frozen.as_type: type = facet_access_type %.Self.frozen.493 [symbolic_self]
// CHECK:STDOUT:   %.67f: <witness> = impl_self_witness %.Self.frozen.493, @Z [symbolic_self]
// CHECK:STDOUT:   %rewrite.payload.084: <rewrite_target_payload> = rewrite_target_payload %.Self.frozen.493, @Z [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.7aa: type = rewrite_target %rewrite.payload.084, element0 [symbolic_self]
// CHECK:STDOUT:   %Y.lookup_impl_witness.8af: <witness> = lookup_impl_witness %.Self.frozen.493, @Y [symbolic_self]
// CHECK:STDOUT:   %facet_value.f15: %facet_type = facet_value %.Self.frozen.as_type, (%.67f, %Y.lookup_impl_witness.8af) [symbolic_self]
// CHECK:STDOUT:   %C.029: type = class_type @C, @C(%facet_value.f15) [symbolic_self]
// CHECK:STDOUT:   %.Self: %Z.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.payload.5cf: <rewrite_target_payload> = rewrite_target_payload %.Self, @Z [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.a8a: type = rewrite_target %rewrite.payload.5cf, element0 [symbolic_self]
// CHECK:STDOUT:   %.Self.as_type: type = facet_access_type %.Self [symbolic_self]
// CHECK:STDOUT:   %.c96: <witness> = impl_self_witness %.Self, @Z [symbolic_self]
// CHECK:STDOUT:   %Y.lookup_impl_witness.8fb: <witness> = lookup_impl_witness %.Self, @Y [symbolic_self]
// CHECK:STDOUT:   %facet_value.26c: %facet_type = facet_value %.Self.as_type, (%.c96, %Y.lookup_impl_witness.8fb) [symbolic_self]
// CHECK:STDOUT:   %C.440: type = class_type @C, @C(%facet_value.26c) [symbolic_self]
// CHECK:STDOUT:   %Z_where.type.eb3: type = facet_type <@Z where %rewrite.elem0.a8a = %C.440> [concrete]
// CHECK:STDOUT:   %.822: <witness> = impl_self_witness %D, @Z [symbolic_self]
// CHECK:STDOUT:   %Z.impl_witness: <witness> = impl_witness @D.as.Z.impl.%Z.impl_witness_table [concrete]
// CHECK:STDOUT:   %Y.lookup_impl_witness.7e5: <witness> = lookup_impl_witness %D, @Y [concrete]
// CHECK:STDOUT:   %facet_value.889: %facet_type = facet_value %D, (%Z.impl_witness, %Y.lookup_impl_witness.7e5) [concrete]
// CHECK:STDOUT:   %C.c03: type = class_type @C, @C(%facet_value.889) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   impl_decl @D.as.Z.impl [concrete] {} {
// CHECK:STDOUT:     %D.ref: type = name_ref D, file.%D.decl [concrete = constants.%D]
// CHECK:STDOUT:     %Z.ref: type = name_ref Z, file.%Z.decl [concrete = constants.%Z.type]
// CHECK:STDOUT:     %.Self.frozen: %Z.type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.493]
// CHECK:STDOUT:     %base_facet_type = requirement_base_facet_type %Z.ref [concrete]
// CHECK:STDOUT:     %.Self.ref.loc19_19: %Z.type = name_ref .Self, %.Self.frozen [symbolic_self = constants.%.Self.frozen.493]
// CHECK:STDOUT:     %.Self.as_type.loc19_19: type = facet_access_type %.Self.ref.loc19_19 [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:     %.loc19_19: type = converted %.Self.ref.loc19_19, %.Self.as_type.loc19_19 [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:     %Z1.ref: %Z.assoc_type = name_ref Z1, @Z1.%assoc0 [concrete = constants.%assoc0.3fa]
// CHECK:STDOUT:     %rewrite.payload.loc19_19.1: <rewrite_target_payload> = rewrite_target_payload constants.%.Self.frozen.493, @Z [symbolic_self = constants.%rewrite.payload.084]
// CHECK:STDOUT:     %rewrite.elem0.loc19_19.1: type = rewrite_target %rewrite.payload.loc19_19.1, element0 [symbolic_self = constants.%rewrite.elem0.7aa]
// CHECK:STDOUT:     %C.ref: %C.type = name_ref C, file.%C.decl [concrete = constants.%C.generic]
// CHECK:STDOUT:     %.Self.ref.loc19_27: %Z.type = name_ref .Self, %.Self.frozen [symbolic_self = constants.%.Self.frozen.493]
// CHECK:STDOUT:     %.Self.as_type.loc19_32: type = facet_access_type %.Self.ref.loc19_27 [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:     %facet_value: %facet_type = facet_value %.Self.as_type.loc19_32, (constants.%.67f, constants.%Y.lookup_impl_witness.8af) [symbolic_self = constants.%facet_value.f15]
// CHECK:STDOUT:     %.loc19_32: %facet_type = converted %.Self.ref.loc19_27, %facet_value [symbolic_self = constants.%facet_value.f15]
// CHECK:STDOUT:     %C.loc19_32.1: type = class_type @C, @C(constants.%facet_value.f15) [symbolic_self = constants.%C.029]
// CHECK:STDOUT:     %rewrite.loc19_23.1 = requirement_rewrite %rewrite.elem0.loc19_19.1, %C.loc19_32.1 [concrete]
// CHECK:STDOUT:     %rewrite.payload.loc19_19.2: <rewrite_target_payload> = rewrite_target_payload constants.%.Self, @Z [symbolic_self = constants.%rewrite.payload.5cf]
// CHECK:STDOUT:     %rewrite.elem0.loc19_19.2: type = rewrite_target %rewrite.payload.loc19_19.2, element0 [symbolic_self = constants.%rewrite.elem0.a8a]
// CHECK:STDOUT:     %C.loc19_32.2: type = class_type @C, @C(constants.%facet_value.26c) [symbolic_self = constants.%C.440]
// CHECK:STDOUT:     %rewrite.loc19_23.2 = requirement_rewrite %rewrite.elem0.loc19_19.2, %C.loc19_32.2 [concrete]
// CHECK:STDOUT:     %.loc19_13: type = where_expr [concrete = constants.%Z_where.type.eb3] {
// CHECK:STDOUT:       %base_facet_type = requirement_base_facet_type %Z.ref [concrete]
// CHECK:STDOUT:       %rewrite.loc19_23.2 = requirement_rewrite %rewrite.elem0.loc19_19.2, %C.loc19_32.2 [concrete]
// CHECK:STDOUT:     }
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc19: <witness> = impl_self_witness @D.as.Z.impl.%D.ref, @Z [symbolic_self = constants.%.822]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: impl @D.as.Z.impl: %D.ref as %Z.ref {
// CHECK:STDOUT:   %Z.impl_witness_table = impl_witness_table (%impl_witness_assoc_constant), @D.as.Z.impl [concrete]
// CHECK:STDOUT:   %Z.impl_witness: <witness> = impl_witness %Z.impl_witness_table [concrete = constants.%Z.impl_witness]
// CHECK:STDOUT:   %impl_witness_assoc_constant: type = impl_witness_assoc_constant constants.%C.c03 [concrete = constants.%C.c03]
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   extend %Z.ref
// CHECK:STDOUT:   witness = %Z.impl_witness
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- fail_todo_period_self_converted_in_specific_in_named_constraint.carbon = $fail_todo_period_self_converted_in_specific_in_named_constraint
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %Z.type: type = facet_type <@Z> [concrete]
// CHECK:STDOUT:   %Z.assoc_type: type = assoc_entity_type @Z [concrete]
// CHECK:STDOUT:   %assoc0.3fa: %Z.assoc_type = assoc_entity element0, @Z.WithSelf.%Z1 [concrete]
// CHECK:STDOUT:   %facet_type: type = facet_type <@Z & @Y> [concrete]
// CHECK:STDOUT:   %pattern_type.fe5: type = pattern_type %facet_type [concrete]
// CHECK:STDOUT:   %C.type: type = parameterized_class_name_type @C [concrete]
// CHECK:STDOUT:   %C.generic: %C.type = struct_value () [concrete]
// CHECK:STDOUT:   %PeriodSelf.patt: %pattern_type.fe5 = symbolic_binding_pattern PeriodSelf, 0 [symbolic]
// CHECK:STDOUT:   %PeriodSelf: %facet_type = symbolic_binding PeriodSelf, 0 [symbolic]
// CHECK:STDOUT:   %N.type.b76: type = generic_named_constaint_type @N [concrete]
// CHECK:STDOUT:   %empty_struct: %N.type.b76 = struct_value () [concrete]
// CHECK:STDOUT:   %N.type.d89: type = facet_type <@N, @N(%PeriodSelf)> [symbolic]
// CHECK:STDOUT:   %Self.2e6: %N.type.d89 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %Self.as_type.ed8: type = facet_access_type %Self.2e6 [symbolic]
// CHECK:STDOUT:   %.Self.frozen.493: %Z.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %.Self.frozen.as_type: type = facet_access_type %.Self.frozen.493 [symbolic_self]
// CHECK:STDOUT:   %rewrite.payload.084: <rewrite_target_payload> = rewrite_target_payload %.Self.frozen.493, @Z [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.7aa: type = rewrite_target %rewrite.payload.084, element0 [symbolic_self]
// CHECK:STDOUT:   %C.f7e7e4.2: type = class_type @C, @C(%PeriodSelf) [symbolic]
// CHECK:STDOUT:   %.Self: %Z.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.payload.5cf: <rewrite_target_payload> = rewrite_target_payload %.Self, @Z [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.a8a: type = rewrite_target %rewrite.payload.5cf, element0 [symbolic_self]
// CHECK:STDOUT:   %Z_where.type.cc9: type = facet_type <@Z where %rewrite.elem0.a8a = %C.f7e7e4.2> [symbolic]
// CHECK:STDOUT:   %rewrite.payload.fd9: <rewrite_target_payload> = rewrite_target_payload %Self.2e6, @Z [symbolic]
// CHECK:STDOUT:   %rewrite.elem0.0f9: type = rewrite_target %rewrite.payload.fd9, element0 [symbolic]
// CHECK:STDOUT:   %Z_where.type.0c2: type = facet_type <@Z where %rewrite.elem0.0f9 = %C.f7e7e4.2> [symbolic]
// CHECK:STDOUT:   %D: type = class_type @D [concrete]
// CHECK:STDOUT:   %.67f: <witness> = impl_self_witness %.Self.frozen.493, @Z [symbolic_self]
// CHECK:STDOUT:   %Y.lookup_impl_witness.8af: <witness> = lookup_impl_witness %.Self.frozen.493, @Y [symbolic_self]
// CHECK:STDOUT:   %facet_value.f15: %facet_type = facet_value %.Self.frozen.as_type, (%.67f, %Y.lookup_impl_witness.8af) [symbolic_self]
// CHECK:STDOUT:   %C.029: type = class_type @C, @C(%facet_value.f15) [symbolic_self]
// CHECK:STDOUT:   %N.type.0dc: type = facet_type <@N, @N(%facet_value.f15)> [symbolic_self]
// CHECK:STDOUT:   %.Self.as_type: type = facet_access_type %.Self [symbolic_self]
// CHECK:STDOUT:   %.c96: <witness> = impl_self_witness %.Self, @Z [symbolic_self]
// CHECK:STDOUT:   %Y.lookup_impl_witness.8fb: <witness> = lookup_impl_witness %.Self, @Y [symbolic_self]
// CHECK:STDOUT:   %facet_value.26c: %facet_type = facet_value %.Self.as_type, (%.c96, %Y.lookup_impl_witness.8fb) [symbolic_self]
// CHECK:STDOUT:   %C.440: type = class_type @C, @C(%facet_value.26c) [symbolic_self]
// CHECK:STDOUT:   %N.type.cd9: type = facet_type <@N, @N(%facet_value.26c)> [symbolic_self]
// CHECK:STDOUT:   %Z_where.type.41f: type = facet_type <@Z where .Self impls @N, @N(%facet_value.26c) and %rewrite.elem0.a8a = %C.440> [concrete]
// CHECK:STDOUT:   %.822: <witness> = impl_self_witness %D, @Z [symbolic_self]
// CHECK:STDOUT:   %.627: <witness> = identified_witness %D, @Y [symbolic_self]
// CHECK:STDOUT:   %facet_value.a85: %facet_type = facet_value %D, (%.822, %.627) [symbolic_self]
// CHECK:STDOUT:   %rewrite.payload.b60: <rewrite_target_payload> = rewrite_target_payload %D, @Z [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.6a0: type = rewrite_target %rewrite.payload.b60, element0 [symbolic_self]
// CHECK:STDOUT:   %C.e9e: type = class_type @C, @C(%facet_value.a85):identified [symbolic_self]
// CHECK:STDOUT:   %N.type.c8c: type = facet_type <@N, @N(%facet_value.a85):identified> [symbolic_self]
// CHECK:STDOUT:   %Z_where.type.f43: type = facet_type <@Z where %rewrite.elem0.6a0 = %C.e9e> [concrete]
// CHECK:STDOUT:   %complete_type.7b0: <witness> = complete_type_witness %Z_where.type.f43 [concrete]
// CHECK:STDOUT:   %Z_where.type.c23: type = facet_type <@Z where %rewrite.elem0.a8a = %C.e9e> [concrete]
// CHECK:STDOUT:   %Z.impl_witness: <witness> = impl_witness @D.as.Z.impl.%Z.impl_witness_table [concrete]
// CHECK:STDOUT:   %Y.lookup_impl_witness.7e5: <witness> = lookup_impl_witness %D, @Y [concrete]
// CHECK:STDOUT:   %facet_value.889: %facet_type = facet_value %D, (%Z.impl_witness, %Y.lookup_impl_witness.7e5) [concrete]
// CHECK:STDOUT:   %C.c03: type = class_type @C, @C(%facet_value.889) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   impl_decl @D.as.Z.impl [concrete] {} {
// CHECK:STDOUT:     %D.ref: type = name_ref D, file.%D.decl [concrete = constants.%D]
// CHECK:STDOUT:     %Z.ref: type = name_ref Z, file.%Z.decl [concrete = constants.%Z.type]
// CHECK:STDOUT:     %.Self.frozen: %Z.type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.493]
// CHECK:STDOUT:     %base_facet_type = requirement_base_facet_type %Z.ref [concrete]
// CHECK:STDOUT:     %.Self.ref.loc34_19: %Z.type = name_ref .Self, %.Self.frozen [symbolic_self = constants.%.Self.frozen.493]
// CHECK:STDOUT:     %.Self.as_type.loc34_19: type = facet_access_type %.Self.ref.loc34_19 [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:     %.loc34_19: type = converted %.Self.ref.loc34_19, %.Self.as_type.loc34_19 [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:     %Z1.ref: %Z.assoc_type = name_ref Z1, @Z1.%assoc0 [concrete = constants.%assoc0.3fa]
// CHECK:STDOUT:     %rewrite.payload.loc34_19.1: <rewrite_target_payload> = rewrite_target_payload constants.%.Self.frozen.493, @Z [symbolic_self = constants.%rewrite.payload.084]
// CHECK:STDOUT:     %rewrite.elem0.loc34_19.1: type = rewrite_target %rewrite.payload.loc34_19.1, element0 [symbolic_self = constants.%rewrite.elem0.7aa]
// CHECK:STDOUT:     %C.ref: %C.type = name_ref C, file.%C.decl [concrete = constants.%C.generic]
// CHECK:STDOUT:     %.Self.ref.loc34_27: %Z.type = name_ref .Self, %.Self.frozen [symbolic_self = constants.%.Self.frozen.493]
// CHECK:STDOUT:     %.Self.as_type.loc34_32: type = facet_access_type %.Self.ref.loc34_27 [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:     %facet_value.loc34_32: %facet_type = facet_value %.Self.as_type.loc34_32, (constants.%.67f, constants.%Y.lookup_impl_witness.8af) [symbolic_self = constants.%facet_value.f15]
// CHECK:STDOUT:     %.loc34_32: %facet_type = converted %.Self.ref.loc34_27, %facet_value.loc34_32 [symbolic_self = constants.%facet_value.f15]
// CHECK:STDOUT:     %C.loc34_32.1: type = class_type @C, @C(constants.%facet_value.f15) [symbolic_self = constants.%C.029]
// CHECK:STDOUT:     %rewrite.loc34_23.1 = requirement_rewrite %rewrite.elem0.loc34_19.1, %C.loc34_32.1 [concrete]
// CHECK:STDOUT:     %.Self.ref.loc34_38.1: %Z.type = name_ref .Self, %.Self.frozen [symbolic_self = constants.%.Self.frozen.493]
// CHECK:STDOUT:     %N.ref: %N.type.b76 = name_ref N, file.%N.decl [concrete = constants.%empty_struct]
// CHECK:STDOUT:     %.Self.ref.loc34_52: %Z.type = name_ref .Self, %.Self.frozen [symbolic_self = constants.%.Self.frozen.493]
// CHECK:STDOUT:     %.Self.as_type.loc34_57: type = facet_access_type %.Self.ref.loc34_52 [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:     %facet_value.loc34_57: %facet_type = facet_value %.Self.as_type.loc34_57, (constants.%.67f, constants.%Y.lookup_impl_witness.8af) [symbolic_self = constants.%facet_value.f15]
// CHECK:STDOUT:     %.loc34_57: %facet_type = converted %.Self.ref.loc34_52, %facet_value.loc34_57 [symbolic_self = constants.%facet_value.f15]
// CHECK:STDOUT:     %N.type.loc34_57.1: type = facet_type <@N, @N(constants.%facet_value.f15)> [symbolic_self = constants.%N.type.0dc]
// CHECK:STDOUT:     %.Self.as_type.loc34_38.1: type = facet_access_type %.Self.ref.loc34_38.1 [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:     %.loc34_38.1: type = converted %.Self.ref.loc34_38.1, %.Self.as_type.loc34_38.1 [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:     %impls.loc34_44.1 = requirement_impls %.loc34_38.1, %N.type.loc34_57.1 [concrete]
// CHECK:STDOUT:     %rewrite.payload.loc34_19.2: <rewrite_target_payload> = rewrite_target_payload constants.%.Self, @Z [symbolic_self = constants.%rewrite.payload.5cf]
// CHECK:STDOUT:     %rewrite.elem0.loc34_19.2: type = rewrite_target %rewrite.payload.loc34_19.2, element0 [symbolic_self = constants.%rewrite.elem0.a8a]
// CHECK:STDOUT:     %C.loc34_32.2: type = class_type @C, @C(constants.%facet_value.26c) [symbolic_self = constants.%C.440]
// CHECK:STDOUT:     %rewrite.loc34_23.2 = requirement_rewrite %rewrite.elem0.loc34_19.2, %C.loc34_32.2 [concrete]
// CHECK:STDOUT:     %.Self: %Z.type = symbolic_binding .Self [symbolic_self = constants.%.Self]
// CHECK:STDOUT:     %.Self.ref.loc34_38.2: %Z.type = name_ref .Self, %.Self [symbolic_self = constants.%.Self]
// CHECK:STDOUT:     %.Self.as_type.loc34_38.2: type = facet_access_type %.Self.ref.loc34_38.2 [symbolic_self = constants.%.Self.as_type]
// CHECK:STDOUT:     %.loc34_38.2: type = converted %.Self.ref.loc34_38.1, %.Self.as_type.loc34_38.2 [symbolic_self = constants.%.Self.as_type]
// CHECK:STDOUT:     %N.type.loc34_57.2: type = facet_type <@N, @N(constants.%facet_value.26c)> [symbolic_self = constants.%N.type.cd9]
// CHECK:STDOUT:     %impls.loc34_44.2 = requirement_impls %.loc34_38.2, %N.type.loc34_57.2 [concrete]
// CHECK:STDOUT:     %.loc34_13: type = where_expr [concrete = constants.%Z_where.type.41f] {
// CHECK:STDOUT:       %base_facet_type = requirement_base_facet_type %Z.ref [concrete]
// CHECK:STDOUT:       %rewrite.loc34_23.2 = requirement_rewrite %rewrite.elem0.loc34_19.2, %C.loc34_32.2 [concrete]
// CHECK:STDOUT:       %impls.loc34_44.2 = requirement_impls %.loc34_38.2, %N.type.loc34_57.2 [concrete]
// CHECK:STDOUT:     }
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc34: <witness> = impl_self_witness @D.as.Z.impl.%D.ref, @Z [symbolic_self = constants.%.822]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic constraint @N(%PeriodSelf.loc12_24.2: %facet_type) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT:   constraint {
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:
// CHECK:STDOUT:   !with Self:
// CHECK:STDOUT:     %N.WithSelf.Self.as_type.impls.Z_where.type.require.decl = require_decl @N.WithSelf.Self.as_type.impls.Z_where.type.require [concrete] {
// CHECK:STDOUT:       require %Self.as_type.loc14_18.1 impls %Z_where.type.loc14_26.1
// CHECK:STDOUT:     } {
// CHECK:STDOUT:       %Self.as_type.loc14_18.1: type = facet_access_type @N.%Self.loc12_33.1 [symbolic = %Self.as_type.loc14_18.2 (constants.%Self.as_type.ed8)]
// CHECK:STDOUT:       %Z.ref: type = name_ref Z, file.%Z.decl [concrete = constants.%Z.type]
// CHECK:STDOUT:       %.Self.frozen: %Z.type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.493]
// CHECK:STDOUT:       %base_facet_type = requirement_base_facet_type %Z.ref [concrete]
// CHECK:STDOUT:       %.Self.ref: %Z.type = name_ref .Self, %.Self.frozen [symbolic_self = constants.%.Self.frozen.493]
// CHECK:STDOUT:       %.Self.as_type: type = facet_access_type %.Self.ref [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:       %.loc14_32: type = converted %.Self.ref, %.Self.as_type [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:       %Z1.ref: %Z.assoc_type = name_ref Z1, @Z1.%assoc0 [concrete = constants.%assoc0.3fa]
// CHECK:STDOUT:       %rewrite.payload.loc14_32.1: <rewrite_target_payload> = rewrite_target_payload constants.%.Self.frozen.493, @Z [symbolic_self = constants.%rewrite.payload.084]
// CHECK:STDOUT:       %rewrite.elem0.loc14_32.1: type = rewrite_target %rewrite.payload.loc14_32.1, element0 [symbolic_self = constants.%rewrite.elem0.7aa]
// CHECK:STDOUT:       %C.ref: %C.type = name_ref C, file.%C.decl [concrete = constants.%C.generic]
// CHECK:STDOUT:       %.loc14_40: %facet_type = specific_constant @N.%PeriodSelf.loc12_24.2, @N(constants.%PeriodSelf) [symbolic = constants.%PeriodSelf]
// CHECK:STDOUT:       %PeriodSelf.ref: %facet_type = name_ref PeriodSelf, %.loc14_40 [symbolic = constants.%PeriodSelf]
// CHECK:STDOUT:       %C.loc14_50: type = class_type @C, @C(constants.%PeriodSelf) [symbolic = constants.%C.f7e7e4.2]
// CHECK:STDOUT:       %rewrite.loc14_36.1 = requirement_rewrite %rewrite.elem0.loc14_32.1, %C.loc14_50 [concrete]
// CHECK:STDOUT:       %rewrite.payload.loc14_32.2: <rewrite_target_payload> = rewrite_target_payload constants.%.Self, @Z [symbolic_self = constants.%rewrite.payload.5cf]
// CHECK:STDOUT:       %rewrite.elem0.loc14_32.2: type = rewrite_target %rewrite.payload.loc14_32.2, element0 [symbolic_self = constants.%rewrite.elem0.a8a]
// CHECK:STDOUT:       %rewrite.loc14_36.2 = requirement_rewrite %rewrite.elem0.loc14_32.2, %C.loc14_50 [concrete]
// CHECK:STDOUT:       %.loc14_26: type = where_expr [symbolic = %Z_where.type.loc14_26.2 (constants.%Z_where.type.cc9)] {
// CHECK:STDOUT:         %base_facet_type = requirement_base_facet_type %Z.ref [concrete]
// CHECK:STDOUT:         %rewrite.loc14_36.2 = requirement_rewrite %rewrite.elem0.loc14_32.2, %C.loc14_50 [concrete]
// CHECK:STDOUT:       }
// CHECK:STDOUT:       %Z_where.type.loc14_26.1: type = facet_type <@Z where constants.%rewrite.elem0.0f9 = constants.%C.f7e7e4.2> [symbolic = %Z_where.type.loc14_26.3 (constants.%Z_where.type.0c2)]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %.loc14: type = specific_constant @N.WithSelf.Self.as_type.impls.Z_where.type.require.%.loc14_26, @N.WithSelf.Self.as_type.impls.Z_where.type.require(constants.%PeriodSelf, constants.%Self.2e6) [symbolic = %Z_where.type.loc14_51 (constants.%Z_where.type.cc9)]
// CHECK:STDOUT:
// CHECK:STDOUT:   !members:
// CHECK:STDOUT:     .Self = %Self.loc12_33.1
// CHECK:STDOUT:     .Z = <poisoned>
// CHECK:STDOUT:     .C = <poisoned>
// CHECK:STDOUT:     .PeriodSelf = <poisoned>
// CHECK:STDOUT:     .Z = <poisoned>
// CHECK:STDOUT:     .C = <poisoned>
// CHECK:STDOUT:     .PeriodSelf = <poisoned>
// CHECK:STDOUT:     extend @N.WithSelf.%.loc14
// CHECK:STDOUT:
// CHECK:STDOUT:   !requires:
// CHECK:STDOUT:     @N.WithSelf.Self.as_type.impls.Z_where.type.require {
// CHECK:STDOUT:       require @N.WithSelf.Self.as_type.impls.Z_where.type.require.%Self.as_type.loc14_18.1 impls @N.WithSelf.Self.as_type.impls.Z_where.type.require.%Z_where.type.loc14_26.1
// CHECK:STDOUT:     }
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic require @N.WithSelf.Self.as_type.impls.Z_where.type.require(@N.%PeriodSelf.loc12_24.2: %facet_type, @N.%Self.loc12_33.1: @N.%N.type (%N.type.d89)) {
// CHECK:STDOUT:   %PeriodSelf: %facet_type = symbolic_binding PeriodSelf, 0 [symbolic = %PeriodSelf (constants.%PeriodSelf)]
// CHECK:STDOUT:   %N.type: type = facet_type <@N, @N(%PeriodSelf)> [symbolic = %N.type (constants.%N.type.d89)]
// CHECK:STDOUT:   %Self: @N.WithSelf.Self.as_type.impls.Z_where.type.require.%N.type (%N.type.d89) = symbolic_binding Self, 1 [symbolic = %Self (constants.%Self.2e6)]
// CHECK:STDOUT:   %Self.as_type.loc14_18.2: type = facet_access_type %Self [symbolic = %Self.as_type.loc14_18.2 (constants.%Self.as_type.ed8)]
// CHECK:STDOUT:   %C.loc14_26: type = class_type @C, @C(%PeriodSelf) [symbolic = %C.loc14_26 (constants.%C.f7e7e4.2)]
// CHECK:STDOUT:   %Z_where.type.loc14_26.2: type = facet_type <@Z where constants.%rewrite.elem0.a8a = %C.loc14_26> [symbolic = %Z_where.type.loc14_26.2 (constants.%Z_where.type.cc9)]
// CHECK:STDOUT:   %rewrite.payload.loc14_26: <rewrite_target_payload> = rewrite_target_payload %Self, @Z [symbolic = %rewrite.payload.loc14_26 (constants.%rewrite.payload.fd9)]
// CHECK:STDOUT:   %rewrite.elem0.loc14_26: type = rewrite_target %rewrite.payload.loc14_26, element0 [symbolic = %rewrite.elem0.loc14_26 (constants.%rewrite.elem0.0f9)]
// CHECK:STDOUT:   %Z_where.type.loc14_26.3: type = facet_type <@Z where %rewrite.elem0.loc14_26 = %C.loc14_26> [symbolic = %Z_where.type.loc14_26.3 (constants.%Z_where.type.0c2)]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: impl @D.as.Z.impl: %D.ref as %Z.ref {
// CHECK:STDOUT:   %Z.impl_witness_table = impl_witness_table (%impl_witness_assoc_constant), @D.as.Z.impl [concrete]
// CHECK:STDOUT:   %Z.impl_witness: <witness> = impl_witness %Z.impl_witness_table [concrete = constants.%Z.impl_witness]
// CHECK:STDOUT:   %impl_witness_assoc_constant: type = impl_witness_assoc_constant constants.%C.c03 [concrete = constants.%C.c03]
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   extend %Z.ref
// CHECK:STDOUT:   witness = <error>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @N(constants.%PeriodSelf) {
// CHECK:STDOUT:   %PeriodSelf.patt.loc12_24.2 => constants.%PeriodSelf.patt
// CHECK:STDOUT:   %PeriodSelf.loc12_24.1 => constants.%PeriodSelf
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @N.WithSelf(constants.%PeriodSelf, constants.%Self.2e6) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @N.WithSelf.Self.as_type.impls.Z_where.type.require(constants.%PeriodSelf, constants.%Self.2e6) {
// CHECK:STDOUT:   %PeriodSelf => constants.%PeriodSelf
// CHECK:STDOUT:   %N.type => constants.%N.type.d89
// CHECK:STDOUT:   %Self => constants.%Self.2e6
// CHECK:STDOUT:   %Self.as_type.loc14_18.2 => constants.%Self.as_type.ed8
// CHECK:STDOUT:   %C.loc14_26 => constants.%C.f7e7e4.2
// CHECK:STDOUT:   %Z_where.type.loc14_26.2 => constants.%Z_where.type.cc9
// CHECK:STDOUT:   %rewrite.payload.loc14_26 => constants.%rewrite.payload.fd9
// CHECK:STDOUT:   %rewrite.elem0.loc14_26 => constants.%rewrite.elem0.0f9
// CHECK:STDOUT:   %Z_where.type.loc14_26.3 => constants.%Z_where.type.0c2
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @N(constants.%facet_value.f15) {
// CHECK:STDOUT:   %PeriodSelf.patt.loc12_24.2 => constants.%PeriodSelf.patt
// CHECK:STDOUT:   %PeriodSelf.loc12_24.1 => constants.%facet_value.f15
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @N(constants.%facet_value.26c) {
// CHECK:STDOUT:   %PeriodSelf.patt.loc12_24.2 => constants.%PeriodSelf.patt
// CHECK:STDOUT:   %PeriodSelf.loc12_24.1 => constants.%facet_value.26c
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @N(constants.%facet_value.a85):identified {
// CHECK:STDOUT:   %PeriodSelf.patt.loc12_24.2 => constants.%PeriodSelf.patt
// CHECK:STDOUT:   %PeriodSelf.loc12_24.1 => constants.%facet_value.a85
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @N.WithSelf(constants.%facet_value.a85, constants.%D):identified {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %PeriodSelf => constants.%facet_value.a85
// CHECK:STDOUT:   %N.type => constants.%N.type.c8c
// CHECK:STDOUT:   %Self => constants.%D
// CHECK:STDOUT:   %rewrite.payload => constants.%rewrite.payload.b60
// CHECK:STDOUT:   %rewrite.elem0 => constants.%rewrite.elem0.6a0
// CHECK:STDOUT:   %C => constants.%C.e9e
// CHECK:STDOUT:   %Z_where.type.loc14_26 => constants.%Z_where.type.f43
// CHECK:STDOUT:   %require_complete => constants.%complete_type.7b0
// CHECK:STDOUT:   %Z_where.type.loc14_51 => constants.%Z_where.type.c23
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @N.WithSelf.Self.as_type.impls.Z_where.type.require(constants.%facet_value.a85, constants.%D):identified {
// CHECK:STDOUT:   %PeriodSelf => constants.%facet_value.a85
// CHECK:STDOUT:   %N.type => constants.%N.type.c8c
// CHECK:STDOUT:   %Self => constants.%D
// CHECK:STDOUT:   %Self.as_type.loc14_18.2 => constants.%D
// CHECK:STDOUT:   %C.loc14_26 => constants.%C.e9e
// CHECK:STDOUT:   %Z_where.type.loc14_26.2 => constants.%Z_where.type.c23
// CHECK:STDOUT:   %rewrite.payload.loc14_26 => constants.%rewrite.payload.b60
// CHECK:STDOUT:   %rewrite.elem0.loc14_26 => constants.%rewrite.elem0.6a0
// CHECK:STDOUT:   %Z_where.type.loc14_26.3 => constants.%Z_where.type.f43
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- period_self_converted_in_specific_in_named_constraint_from_generic_impl.carbon = $period_self_converted_in_specific_in_named_constraint_from_generic_impl
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %Z.type: type = facet_type <@Z> [concrete]
// CHECK:STDOUT:   %Z.assoc_type: type = assoc_entity_type @Z [concrete]
// CHECK:STDOUT:   %assoc0.3fa: %Z.assoc_type = assoc_entity element0, @Z.WithSelf.%Z1 [concrete]
// CHECK:STDOUT:   %.Self.frozen.e58: type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %facet_type: type = facet_type <@Z & @Y> [concrete]
// CHECK:STDOUT:   %pattern_type.fe5: type = pattern_type %facet_type [concrete]
// CHECK:STDOUT:   %C.type: type = parameterized_class_name_type @C [concrete]
// CHECK:STDOUT:   %C.generic: %C.type = struct_value () [concrete]
// CHECK:STDOUT:   %PeriodSelf.patt: %pattern_type.fe5 = symbolic_binding_pattern PeriodSelf, 0 [symbolic]
// CHECK:STDOUT:   %PeriodSelf: %facet_type = symbolic_binding PeriodSelf, 0 [symbolic]
// CHECK:STDOUT:   %N.type.b76: type = generic_named_constaint_type @N [concrete]
// CHECK:STDOUT:   %empty_struct: %N.type.b76 = struct_value () [concrete]
// CHECK:STDOUT:   %N.type.d89: type = facet_type <@N, @N(%PeriodSelf)> [symbolic]
// CHECK:STDOUT:   %Self.2e6: %N.type.d89 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %Self.as_type.ed8: type = facet_access_type %Self.2e6 [symbolic]
// CHECK:STDOUT:   %.Self.frozen.493: %Z.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %.Self.frozen.as_type: type = facet_access_type %.Self.frozen.493 [symbolic_self]
// CHECK:STDOUT:   %rewrite.payload.084: <rewrite_target_payload> = rewrite_target_payload %.Self.frozen.493, @Z [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.7aa: type = rewrite_target %rewrite.payload.084, element0 [symbolic_self]
// CHECK:STDOUT:   %C.f7e7e4.2: type = class_type @C, @C(%PeriodSelf) [symbolic]
// CHECK:STDOUT:   %.Self: %Z.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.payload.5cf: <rewrite_target_payload> = rewrite_target_payload %.Self, @Z [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.a8a: type = rewrite_target %rewrite.payload.5cf, element0 [symbolic_self]
// CHECK:STDOUT:   %Z_where.type.cc9: type = facet_type <@Z where %rewrite.elem0.a8a = %C.f7e7e4.2> [symbolic]
// CHECK:STDOUT:   %rewrite.payload.fd9: <rewrite_target_payload> = rewrite_target_payload %Self.2e6, @Z [symbolic]
// CHECK:STDOUT:   %rewrite.elem0.0f9: type = rewrite_target %rewrite.payload.fd9, element0 [symbolic]
// CHECK:STDOUT:   %Z_where.type.0c2: type = facet_type <@Z where %rewrite.elem0.0f9 = %C.f7e7e4.2> [symbolic]
// CHECK:STDOUT:   %X.type: type = facet_type <@X> [concrete]
// CHECK:STDOUT:   %pattern_type.c92: type = pattern_type %X.type [concrete]
// CHECK:STDOUT:   %U.patt: %pattern_type.c92 = symbolic_binding_pattern U, 0 [symbolic]
// CHECK:STDOUT:   %U: %X.type = symbolic_binding U, 0 [symbolic]
// CHECK:STDOUT:   %U.as_type: type = facet_access_type %U [symbolic]
// CHECK:STDOUT:   %.67f: <witness> = impl_self_witness %.Self.frozen.493, @Z [symbolic_self]
// CHECK:STDOUT:   %Y.lookup_impl_witness.8af: <witness> = lookup_impl_witness %.Self.frozen.493, @Y [symbolic_self]
// CHECK:STDOUT:   %facet_value.f15: %facet_type = facet_value %.Self.frozen.as_type, (%.67f, %Y.lookup_impl_witness.8af) [symbolic_self]
// CHECK:STDOUT:   %C.029: type = class_type @C, @C(%facet_value.f15) [symbolic_self]
// CHECK:STDOUT:   %N.type.0dc: type = facet_type <@N, @N(%facet_value.f15)> [symbolic_self]
// CHECK:STDOUT:   %.Self.as_type: type = facet_access_type %.Self [symbolic_self]
// CHECK:STDOUT:   %.c96: <witness> = impl_self_witness %.Self, @Z [symbolic_self]
// CHECK:STDOUT:   %Y.lookup_impl_witness.8fb: <witness> = lookup_impl_witness %.Self, @Y [symbolic_self]
// CHECK:STDOUT:   %facet_value.26c: %facet_type = facet_value %.Self.as_type, (%.c96, %Y.lookup_impl_witness.8fb) [symbolic_self]
// CHECK:STDOUT:   %C.440: type = class_type @C, @C(%facet_value.26c) [symbolic_self]
// CHECK:STDOUT:   %N.type.cd9: type = facet_type <@N, @N(%facet_value.26c)> [symbolic_self]
// CHECK:STDOUT:   %Z_where.type.41f: type = facet_type <@Z where .Self impls @N, @N(%facet_value.26c) and %rewrite.elem0.a8a = %C.440> [concrete]
// CHECK:STDOUT:   %.f54: <witness> = impl_self_witness %U, @Z [symbolic]
// CHECK:STDOUT:   %.c7e: <witness> = identified_witness %U, @Y [symbolic]
// CHECK:STDOUT:   %facet_value.e86: %facet_type = facet_value %U.as_type, (%.f54, %.c7e) [symbolic]
// CHECK:STDOUT:   %rewrite.payload.077: <rewrite_target_payload> = rewrite_target_payload %U, @Z [symbolic]
// CHECK:STDOUT:   %rewrite.elem0.b7a: type = rewrite_target %rewrite.payload.077, element0 [symbolic]
// CHECK:STDOUT:   %C.fd9: type = class_type @C, @C(%facet_value.e86):identified [symbolic]
// CHECK:STDOUT:   %N.type.544: type = facet_type <@N, @N(%facet_value.e86):identified> [symbolic]
// CHECK:STDOUT:   %Z_where.type.592: type = facet_type <@Z where %rewrite.elem0.a8a = %C.fd9> [symbolic]
// CHECK:STDOUT:   %Z_where.type.7c9: type = facet_type <@Z where %rewrite.elem0.b7a = %C.fd9> [symbolic]
// CHECK:STDOUT:   %Z.impl_witness: <witness> = impl_witness @U.as_type.as.Z.impl.%Z.impl_witness_table, @U.as_type.as.Z.impl(%U) [symbolic]
// CHECK:STDOUT:   %Y.lookup_impl_witness.44f: <witness> = lookup_impl_witness %U, @Y [symbolic]
// CHECK:STDOUT:   %facet_value.44b: %facet_type = facet_value %U.as_type, (%Z.impl_witness, %Y.lookup_impl_witness.44f) [symbolic]
// CHECK:STDOUT:   %C.08c: type = class_type @C, @C(%facet_value.44b) [symbolic]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   impl_decl @U.as_type.as.Z.impl [concrete] {
// CHECK:STDOUT:     %U.patt.loc23_15.1: %pattern_type.c92 = symbolic_binding_pattern U, 0 [symbolic = %U.patt.loc23_15.2 (constants.%U.patt)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %U.ref: %X.type = name_ref U, %U.loc23_15.1 [symbolic = %U.loc23_15.2 (constants.%U)]
// CHECK:STDOUT:     %U.as_type.loc23_20.1: type = facet_access_type %U.ref [symbolic = %U.as_type.loc23_20.2 (constants.%U.as_type)]
// CHECK:STDOUT:     %.loc23_20: type = converted %U.ref, %U.as_type.loc23_20.1 [symbolic = %U.as_type.loc23_20.2 (constants.%U.as_type)]
// CHECK:STDOUT:     %Z.ref: type = name_ref Z, file.%Z.decl [concrete = constants.%Z.type]
// CHECK:STDOUT:     %.Self.frozen.loc23_27: %Z.type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.493]
// CHECK:STDOUT:     %base_facet_type = requirement_base_facet_type %Z.ref [concrete]
// CHECK:STDOUT:     %.Self.ref.loc23_33: %Z.type = name_ref .Self, %.Self.frozen.loc23_27 [symbolic_self = constants.%.Self.frozen.493]
// CHECK:STDOUT:     %.Self.as_type.loc23_33: type = facet_access_type %.Self.ref.loc23_33 [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:     %.loc23_33: type = converted %.Self.ref.loc23_33, %.Self.as_type.loc23_33 [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:     %Z1.ref: %Z.assoc_type = name_ref Z1, @Z1.%assoc0 [concrete = constants.%assoc0.3fa]
// CHECK:STDOUT:     %rewrite.payload.loc23_33.1: <rewrite_target_payload> = rewrite_target_payload constants.%.Self.frozen.493, @Z [symbolic_self = constants.%rewrite.payload.084]
// CHECK:STDOUT:     %rewrite.elem0.loc23_33.1: type = rewrite_target %rewrite.payload.loc23_33.1, element0 [symbolic_self = constants.%rewrite.elem0.7aa]
// CHECK:STDOUT:     %C.ref: %C.type = name_ref C, file.%C.decl [concrete = constants.%C.generic]
// CHECK:STDOUT:     %.Self.ref.loc23_41: %Z.type = name_ref .Self, %.Self.frozen.loc23_27 [symbolic_self = constants.%.Self.frozen.493]
// CHECK:STDOUT:     %.Self.as_type.loc23_46: type = facet_access_type %.Self.ref.loc23_41 [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:     %facet_value.loc23_46: %facet_type = facet_value %.Self.as_type.loc23_46, (constants.%.67f, constants.%Y.lookup_impl_witness.8af) [symbolic_self = constants.%facet_value.f15]
// CHECK:STDOUT:     %.loc23_46: %facet_type = converted %.Self.ref.loc23_41, %facet_value.loc23_46 [symbolic_self = constants.%facet_value.f15]
// CHECK:STDOUT:     %C.loc23_46.1: type = class_type @C, @C(constants.%facet_value.f15) [symbolic_self = constants.%C.029]
// CHECK:STDOUT:     %rewrite.loc23_37.1 = requirement_rewrite %rewrite.elem0.loc23_33.1, %C.loc23_46.1 [concrete]
// CHECK:STDOUT:     %.Self.ref.loc23_52.1: %Z.type = name_ref .Self, %.Self.frozen.loc23_27 [symbolic_self = constants.%.Self.frozen.493]
// CHECK:STDOUT:     %N.ref: %N.type.b76 = name_ref N, file.%N.decl [concrete = constants.%empty_struct]
// CHECK:STDOUT:     %.Self.ref.loc23_66: %Z.type = name_ref .Self, %.Self.frozen.loc23_27 [symbolic_self = constants.%.Self.frozen.493]
// CHECK:STDOUT:     %.Self.as_type.loc23_71: type = facet_access_type %.Self.ref.loc23_66 [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:     %facet_value.loc23_71: %facet_type = facet_value %.Self.as_type.loc23_71, (constants.%.67f, constants.%Y.lookup_impl_witness.8af) [symbolic_self = constants.%facet_value.f15]
// CHECK:STDOUT:     %.loc23_71: %facet_type = converted %.Self.ref.loc23_66, %facet_value.loc23_71 [symbolic_self = constants.%facet_value.f15]
// CHECK:STDOUT:     %N.type.loc23_71.1: type = facet_type <@N, @N(constants.%facet_value.f15)> [symbolic_self = constants.%N.type.0dc]
// CHECK:STDOUT:     %.Self.as_type.loc23_52.1: type = facet_access_type %.Self.ref.loc23_52.1 [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:     %.loc23_52.1: type = converted %.Self.ref.loc23_52.1, %.Self.as_type.loc23_52.1 [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:     %impls.loc23_58.1 = requirement_impls %.loc23_52.1, %N.type.loc23_71.1 [concrete]
// CHECK:STDOUT:     %rewrite.payload.loc23_33.2: <rewrite_target_payload> = rewrite_target_payload constants.%.Self, @Z [symbolic_self = constants.%rewrite.payload.5cf]
// CHECK:STDOUT:     %rewrite.elem0.loc23_33.2: type = rewrite_target %rewrite.payload.loc23_33.2, element0 [symbolic_self = constants.%rewrite.elem0.a8a]
// CHECK:STDOUT:     %C.loc23_46.2: type = class_type @C, @C(constants.%facet_value.26c) [symbolic_self = constants.%C.440]
// CHECK:STDOUT:     %rewrite.loc23_37.2 = requirement_rewrite %rewrite.elem0.loc23_33.2, %C.loc23_46.2 [concrete]
// CHECK:STDOUT:     %.Self: %Z.type = symbolic_binding .Self [symbolic_self = constants.%.Self]
// CHECK:STDOUT:     %.Self.ref.loc23_52.2: %Z.type = name_ref .Self, %.Self [symbolic_self = constants.%.Self]
// CHECK:STDOUT:     %.Self.as_type.loc23_52.2: type = facet_access_type %.Self.ref.loc23_52.2 [symbolic_self = constants.%.Self.as_type]
// CHECK:STDOUT:     %.loc23_52.2: type = converted %.Self.ref.loc23_52.1, %.Self.as_type.loc23_52.2 [symbolic_self = constants.%.Self.as_type]
// CHECK:STDOUT:     %N.type.loc23_71.2: type = facet_type <@N, @N(constants.%facet_value.26c)> [symbolic_self = constants.%N.type.cd9]
// CHECK:STDOUT:     %impls.loc23_58.2 = requirement_impls %.loc23_52.2, %N.type.loc23_71.2 [concrete]
// CHECK:STDOUT:     %.loc23_27: type = where_expr [concrete = constants.%Z_where.type.41f] {
// CHECK:STDOUT:       %base_facet_type = requirement_base_facet_type %Z.ref [concrete]
// CHECK:STDOUT:       %rewrite.loc23_37.2 = requirement_rewrite %rewrite.elem0.loc23_33.2, %C.loc23_46.2 [concrete]
// CHECK:STDOUT:       %impls.loc23_58.2 = requirement_impls %.loc23_52.2, %N.type.loc23_71.2 [concrete]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %.loc23_17: type = splice_block %X.ref [concrete = constants.%X.type] {
// CHECK:STDOUT:       %.Self.frozen.loc23_15: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.e58]
// CHECK:STDOUT:       %X.ref: type = name_ref X, file.%X.decl [concrete = constants.%X.type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %U.loc23_15.1: %X.type = symbolic_binding U, 0 [symbolic = %U.loc23_15.2 (constants.%U)]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc23: <witness> = impl_self_witness @U.as_type.as.Z.impl.%.loc23_20, @Z [symbolic = @U.as_type.as.Z.impl.%.loc23_73 (constants.%.f54)]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic constraint @N(%PeriodSelf.loc12_24.2: %facet_type) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT:   constraint {
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:
// CHECK:STDOUT:   !with Self:
// CHECK:STDOUT:     %N.WithSelf.Self.as_type.impls.Z_where.type.require.decl = require_decl @N.WithSelf.Self.as_type.impls.Z_where.type.require [concrete] {
// CHECK:STDOUT:       require %Self.as_type.loc14_11.1 impls %Z_where.type.loc14_19.1
// CHECK:STDOUT:     } {
// CHECK:STDOUT:       %Self.as_type.loc14_11.1: type = facet_access_type @N.%Self.loc12_33.1 [symbolic = %Self.as_type.loc14_11.2 (constants.%Self.as_type.ed8)]
// CHECK:STDOUT:       %Z.ref: type = name_ref Z, file.%Z.decl [concrete = constants.%Z.type]
// CHECK:STDOUT:       %.Self.frozen: %Z.type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.493]
// CHECK:STDOUT:       %base_facet_type = requirement_base_facet_type %Z.ref [concrete]
// CHECK:STDOUT:       %.Self.ref: %Z.type = name_ref .Self, %.Self.frozen [symbolic_self = constants.%.Self.frozen.493]
// CHECK:STDOUT:       %.Self.as_type: type = facet_access_type %.Self.ref [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:       %.loc14_25: type = converted %.Self.ref, %.Self.as_type [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:       %Z1.ref: %Z.assoc_type = name_ref Z1, @Z1.%assoc0 [concrete = constants.%assoc0.3fa]
// CHECK:STDOUT:       %rewrite.payload.loc14_25.1: <rewrite_target_payload> = rewrite_target_payload constants.%.Self.frozen.493, @Z [symbolic_self = constants.%rewrite.payload.084]
// CHECK:STDOUT:       %rewrite.elem0.loc14_25.1: type = rewrite_target %rewrite.payload.loc14_25.1, element0 [symbolic_self = constants.%rewrite.elem0.7aa]
// CHECK:STDOUT:       %C.ref: %C.type = name_ref C, file.%C.decl [concrete = constants.%C.generic]
// CHECK:STDOUT:       %.loc14_33: %facet_type = specific_constant @N.%PeriodSelf.loc12_24.2, @N(constants.%PeriodSelf) [symbolic = constants.%PeriodSelf]
// CHECK:STDOUT:       %PeriodSelf.ref: %facet_type = name_ref PeriodSelf, %.loc14_33 [symbolic = constants.%PeriodSelf]
// CHECK:STDOUT:       %C.loc14_43: type = class_type @C, @C(constants.%PeriodSelf) [symbolic = constants.%C.f7e7e4.2]
// CHECK:STDOUT:       %rewrite.loc14_29.1 = requirement_rewrite %rewrite.elem0.loc14_25.1, %C.loc14_43 [concrete]
// CHECK:STDOUT:       %rewrite.payload.loc14_25.2: <rewrite_target_payload> = rewrite_target_payload constants.%.Self, @Z [symbolic_self = constants.%rewrite.payload.5cf]
// CHECK:STDOUT:       %rewrite.elem0.loc14_25.2: type = rewrite_target %rewrite.payload.loc14_25.2, element0 [symbolic_self = constants.%rewrite.elem0.a8a]
// CHECK:STDOUT:       %rewrite.loc14_29.2 = requirement_rewrite %rewrite.elem0.loc14_25.2, %C.loc14_43 [concrete]
// CHECK:STDOUT:       %.loc14_19: type = where_expr [symbolic = %Z_where.type.loc14_19.2 (constants.%Z_where.type.cc9)] {
// CHECK:STDOUT:         %base_facet_type = requirement_base_facet_type %Z.ref [concrete]
// CHECK:STDOUT:         %rewrite.loc14_29.2 = requirement_rewrite %rewrite.elem0.loc14_25.2, %C.loc14_43 [concrete]
// CHECK:STDOUT:       }
// CHECK:STDOUT:       %Z_where.type.loc14_19.1: type = facet_type <@Z where constants.%rewrite.elem0.0f9 = constants.%C.f7e7e4.2> [symbolic = %Z_where.type.loc14_19.3 (constants.%Z_where.type.0c2)]
// CHECK:STDOUT:     }
// CHECK:STDOUT:
// CHECK:STDOUT:   !members:
// CHECK:STDOUT:     .Self = %Self.loc12_33.1
// CHECK:STDOUT:     .Z = <poisoned>
// CHECK:STDOUT:     .C = <poisoned>
// CHECK:STDOUT:     .PeriodSelf = <poisoned>
// CHECK:STDOUT:     .Z = <poisoned>
// CHECK:STDOUT:     .C = <poisoned>
// CHECK:STDOUT:     .PeriodSelf = <poisoned>
// CHECK:STDOUT:
// CHECK:STDOUT:   !requires:
// CHECK:STDOUT:     @N.WithSelf.Self.as_type.impls.Z_where.type.require {
// CHECK:STDOUT:       require @N.WithSelf.Self.as_type.impls.Z_where.type.require.%Self.as_type.loc14_11.1 impls @N.WithSelf.Self.as_type.impls.Z_where.type.require.%Z_where.type.loc14_19.1
// CHECK:STDOUT:     }
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic require @N.WithSelf.Self.as_type.impls.Z_where.type.require(@N.%PeriodSelf.loc12_24.2: %facet_type, @N.%Self.loc12_33.1: @N.%N.type (%N.type.d89)) {
// CHECK:STDOUT:   %PeriodSelf: %facet_type = symbolic_binding PeriodSelf, 0 [symbolic = %PeriodSelf (constants.%PeriodSelf)]
// CHECK:STDOUT:   %N.type: type = facet_type <@N, @N(%PeriodSelf)> [symbolic = %N.type (constants.%N.type.d89)]
// CHECK:STDOUT:   %Self: @N.WithSelf.Self.as_type.impls.Z_where.type.require.%N.type (%N.type.d89) = symbolic_binding Self, 1 [symbolic = %Self (constants.%Self.2e6)]
// CHECK:STDOUT:   %Self.as_type.loc14_11.2: type = facet_access_type %Self [symbolic = %Self.as_type.loc14_11.2 (constants.%Self.as_type.ed8)]
// CHECK:STDOUT:   %C.loc14_19: type = class_type @C, @C(%PeriodSelf) [symbolic = %C.loc14_19 (constants.%C.f7e7e4.2)]
// CHECK:STDOUT:   %Z_where.type.loc14_19.2: type = facet_type <@Z where constants.%rewrite.elem0.a8a = %C.loc14_19> [symbolic = %Z_where.type.loc14_19.2 (constants.%Z_where.type.cc9)]
// CHECK:STDOUT:   %rewrite.payload.loc14_19: <rewrite_target_payload> = rewrite_target_payload %Self, @Z [symbolic = %rewrite.payload.loc14_19 (constants.%rewrite.payload.fd9)]
// CHECK:STDOUT:   %rewrite.elem0.loc14_19: type = rewrite_target %rewrite.payload.loc14_19, element0 [symbolic = %rewrite.elem0.loc14_19 (constants.%rewrite.elem0.0f9)]
// CHECK:STDOUT:   %Z_where.type.loc14_19.3: type = facet_type <@Z where %rewrite.elem0.loc14_19 = %C.loc14_19> [symbolic = %Z_where.type.loc14_19.3 (constants.%Z_where.type.0c2)]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic impl @U.as_type.as.Z.impl(%U.loc23_15.1: %X.type) {
// CHECK:STDOUT:   %U.patt.loc23_15.2: %pattern_type.c92 = symbolic_binding_pattern U, 0 [symbolic = %U.patt.loc23_15.2 (constants.%U.patt)]
// CHECK:STDOUT:   %U.loc23_15.2: %X.type = symbolic_binding U, 0 [symbolic = %U.loc23_15.2 (constants.%U)]
// CHECK:STDOUT:   %U.as_type.loc23_20.2: type = facet_access_type %U.loc23_15.2 [symbolic = %U.as_type.loc23_20.2 (constants.%U.as_type)]
// CHECK:STDOUT:   %.loc23_73: <witness> = impl_self_witness %U.loc23_15.2, @Z [symbolic = %.loc23_73 (constants.%.f54)]
// CHECK:STDOUT:   %Z.impl_witness.loc23_73.2: <witness> = impl_witness %Z.impl_witness_table, @U.as_type.as.Z.impl(%U.loc23_15.2) [symbolic = %Z.impl_witness.loc23_73.2 (constants.%Z.impl_witness)]
// CHECK:STDOUT:   %Y.lookup_impl_witness: <witness> = lookup_impl_witness %U.loc23_15.2, @Y [symbolic = %Y.lookup_impl_witness (constants.%Y.lookup_impl_witness.44f)]
// CHECK:STDOUT:   %facet_value.loc23_27: %facet_type = facet_value %U.as_type.loc23_20.2, (%Z.impl_witness.loc23_73.2, %Y.lookup_impl_witness) [symbolic = %facet_value.loc23_27 (constants.%facet_value.44b)]
// CHECK:STDOUT:   %C.loc23_27: type = class_type @C, @C(%facet_value.loc23_27) [symbolic = %C.loc23_27 (constants.%C.08c)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:
// CHECK:STDOUT:   impl: %.loc23_20 as %Z.ref {
// CHECK:STDOUT:     %Z.impl_witness_table = impl_witness_table (%impl_witness_assoc_constant), @U.as_type.as.Z.impl [concrete]
// CHECK:STDOUT:     %Z.impl_witness.loc23_73.1: <witness> = impl_witness %Z.impl_witness_table, @U.as_type.as.Z.impl(constants.%U) [symbolic = %Z.impl_witness.loc23_73.2 (constants.%Z.impl_witness)]
// CHECK:STDOUT:     %impl_witness_assoc_constant: type = impl_witness_assoc_constant constants.%C.08c [symbolic = %C.loc23_27 (constants.%C.08c)]
// CHECK:STDOUT:
// CHECK:STDOUT:   !members:
// CHECK:STDOUT:     extend %Z.ref
// CHECK:STDOUT:     witness = %Z.impl_witness.loc23_73.1
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @N(constants.%PeriodSelf) {
// CHECK:STDOUT:   %PeriodSelf.patt.loc12_24.2 => constants.%PeriodSelf.patt
// CHECK:STDOUT:   %PeriodSelf.loc12_24.1 => constants.%PeriodSelf
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @N.WithSelf(constants.%PeriodSelf, constants.%Self.2e6) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @N.WithSelf.Self.as_type.impls.Z_where.type.require(constants.%PeriodSelf, constants.%Self.2e6) {
// CHECK:STDOUT:   %PeriodSelf => constants.%PeriodSelf
// CHECK:STDOUT:   %N.type => constants.%N.type.d89
// CHECK:STDOUT:   %Self => constants.%Self.2e6
// CHECK:STDOUT:   %Self.as_type.loc14_11.2 => constants.%Self.as_type.ed8
// CHECK:STDOUT:   %C.loc14_19 => constants.%C.f7e7e4.2
// CHECK:STDOUT:   %Z_where.type.loc14_19.2 => constants.%Z_where.type.cc9
// CHECK:STDOUT:   %rewrite.payload.loc14_19 => constants.%rewrite.payload.fd9
// CHECK:STDOUT:   %rewrite.elem0.loc14_19 => constants.%rewrite.elem0.0f9
// CHECK:STDOUT:   %Z_where.type.loc14_19.3 => constants.%Z_where.type.0c2
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @N(constants.%facet_value.f15) {
// CHECK:STDOUT:   %PeriodSelf.patt.loc12_24.2 => constants.%PeriodSelf.patt
// CHECK:STDOUT:   %PeriodSelf.loc12_24.1 => constants.%facet_value.f15
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @N(constants.%facet_value.26c) {
// CHECK:STDOUT:   %PeriodSelf.patt.loc12_24.2 => constants.%PeriodSelf.patt
// CHECK:STDOUT:   %PeriodSelf.loc12_24.1 => constants.%facet_value.26c
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @N(constants.%facet_value.e86):identified {
// CHECK:STDOUT:   %PeriodSelf.patt.loc12_24.2 => constants.%PeriodSelf.patt
// CHECK:STDOUT:   %PeriodSelf.loc12_24.1 => constants.%facet_value.e86
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @N.WithSelf(constants.%facet_value.e86, constants.%U):identified {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @N.WithSelf.Self.as_type.impls.Z_where.type.require(constants.%facet_value.e86, constants.%U):identified {
// CHECK:STDOUT:   %PeriodSelf => constants.%facet_value.e86
// CHECK:STDOUT:   %N.type => constants.%N.type.544
// CHECK:STDOUT:   %Self => constants.%U
// CHECK:STDOUT:   %Self.as_type.loc14_11.2 => constants.%U.as_type
// CHECK:STDOUT:   %C.loc14_19 => constants.%C.fd9
// CHECK:STDOUT:   %Z_where.type.loc14_19.2 => constants.%Z_where.type.592
// CHECK:STDOUT:   %rewrite.payload.loc14_19 => constants.%rewrite.payload.077
// CHECK:STDOUT:   %rewrite.elem0.loc14_19 => constants.%rewrite.elem0.b7a
// CHECK:STDOUT:   %Z_where.type.loc14_19.3 => constants.%Z_where.type.7c9
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @U.as_type.as.Z.impl(constants.%U) {
// CHECK:STDOUT:   %U.patt.loc23_15.2 => constants.%U.patt
// CHECK:STDOUT:   %U.loc23_15.2 => constants.%U
// CHECK:STDOUT:   %U.as_type.loc23_20.2 => constants.%U.as_type
// CHECK:STDOUT:   %.loc23_73 => constants.%.f54
// CHECK:STDOUT:   %Z.impl_witness.loc23_73.2 => constants.%Z.impl_witness
// CHECK:STDOUT:   %Y.lookup_impl_witness => constants.%Y.lookup_impl_witness.44f
// CHECK:STDOUT:   %facet_value.loc23_27 => constants.%facet_value.44b
// CHECK:STDOUT:   %C.loc23_27 => constants.%C.08c
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- period_self_conversion_in_generic_impl.carbon = $period_self_conversion_in_generic_impl
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %X.type: type = facet_type <@X> [concrete]
// CHECK:STDOUT:   %Z.type: type = facet_type <@Z> [concrete]
// CHECK:STDOUT:   %Z.assoc_type: type = assoc_entity_type @Z [concrete]
// CHECK:STDOUT:   %assoc0.3fa: %Z.assoc_type = assoc_entity element0, @Z.WithSelf.%Z1 [concrete]
// CHECK:STDOUT:   %.Self.frozen.e58: type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %facet_type: type = facet_type <@Y & @Z> [concrete]
// CHECK:STDOUT:   %C.type: type = parameterized_class_name_type @C [concrete]
// CHECK:STDOUT:   %C.generic: %C.type = struct_value () [concrete]
// CHECK:STDOUT:   %pattern_type.c92: type = pattern_type %X.type [concrete]
// CHECK:STDOUT:   %U.patt: %pattern_type.c92 = symbolic_binding_pattern U, 0 [symbolic]
// CHECK:STDOUT:   %U: %X.type = symbolic_binding U, 0 [symbolic]
// CHECK:STDOUT:   %U.as_type: type = facet_access_type %U [symbolic]
// CHECK:STDOUT:   %.Self.frozen.493: %Z.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %.Self.frozen.as_type: type = facet_access_type %.Self.frozen.493 [symbolic_self]
// CHECK:STDOUT:   %.67f: <witness> = impl_self_witness %.Self.frozen.493, @Z [symbolic_self]
// CHECK:STDOUT:   %rewrite.payload.084: <rewrite_target_payload> = rewrite_target_payload %.Self.frozen.493, @Z [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.7aa: type = rewrite_target %rewrite.payload.084, element0 [symbolic_self]
// CHECK:STDOUT:   %Y.lookup_impl_witness.8af: <witness> = lookup_impl_witness %.Self.frozen.493, @Y [symbolic_self]
// CHECK:STDOUT:   %facet_value.24b: %facet_type = facet_value %.Self.frozen.as_type, (%Y.lookup_impl_witness.8af, %.67f) [symbolic_self]
// CHECK:STDOUT:   %C.b56: type = class_type @C, @C(%facet_value.24b) [symbolic_self]
// CHECK:STDOUT:   %.Self: %Z.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.payload.5cf: <rewrite_target_payload> = rewrite_target_payload %.Self, @Z [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.a8a: type = rewrite_target %rewrite.payload.5cf, element0 [symbolic_self]
// CHECK:STDOUT:   %.Self.as_type: type = facet_access_type %.Self [symbolic_self]
// CHECK:STDOUT:   %Y.lookup_impl_witness.8fb: <witness> = lookup_impl_witness %.Self, @Y [symbolic_self]
// CHECK:STDOUT:   %.c96: <witness> = impl_self_witness %.Self, @Z [symbolic_self]
// CHECK:STDOUT:   %facet_value.81e: %facet_type = facet_value %.Self.as_type, (%Y.lookup_impl_witness.8fb, %.c96) [symbolic_self]
// CHECK:STDOUT:   %C.5fe: type = class_type @C, @C(%facet_value.81e) [symbolic_self]
// CHECK:STDOUT:   %Z_where.type.157: type = facet_type <@Z where %rewrite.elem0.a8a = %C.5fe> [concrete]
// CHECK:STDOUT:   %.f54: <witness> = impl_self_witness %U, @Z [symbolic]
// CHECK:STDOUT:   %Z.impl_witness: <witness> = impl_witness @U.as_type.as.Z.impl.%Z.impl_witness_table, @U.as_type.as.Z.impl(%U) [symbolic]
// CHECK:STDOUT:   %Y.lookup_impl_witness.44f: <witness> = lookup_impl_witness %U, @Y [symbolic]
// CHECK:STDOUT:   %facet_value.143: %facet_type = facet_value %U.as_type, (%Y.lookup_impl_witness.44f, %Z.impl_witness) [symbolic]
// CHECK:STDOUT:   %C.723: type = class_type @C, @C(%facet_value.143) [symbolic]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   impl_decl @U.as_type.as.Z.impl [concrete] {
// CHECK:STDOUT:     %U.patt.loc12_15.1: %pattern_type.c92 = symbolic_binding_pattern U, 0 [symbolic = %U.patt.loc12_15.2 (constants.%U.patt)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %U.ref: %X.type = name_ref U, %U.loc12_15.1 [symbolic = %U.loc12_15.2 (constants.%U)]
// CHECK:STDOUT:     %U.as_type.loc12_20.1: type = facet_access_type %U.ref [symbolic = %U.as_type.loc12_20.2 (constants.%U.as_type)]
// CHECK:STDOUT:     %.loc12_20: type = converted %U.ref, %U.as_type.loc12_20.1 [symbolic = %U.as_type.loc12_20.2 (constants.%U.as_type)]
// CHECK:STDOUT:     %Z.ref: type = name_ref Z, file.%Z.decl [concrete = constants.%Z.type]
// CHECK:STDOUT:     %.Self.frozen.loc12_27: %Z.type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.493]
// CHECK:STDOUT:     %base_facet_type = requirement_base_facet_type %Z.ref [concrete]
// CHECK:STDOUT:     %.Self.ref.loc12_33: %Z.type = name_ref .Self, %.Self.frozen.loc12_27 [symbolic_self = constants.%.Self.frozen.493]
// CHECK:STDOUT:     %.Self.as_type.loc12_33: type = facet_access_type %.Self.ref.loc12_33 [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:     %.loc12_33: type = converted %.Self.ref.loc12_33, %.Self.as_type.loc12_33 [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:     %Z1.ref: %Z.assoc_type = name_ref Z1, @Z1.%assoc0 [concrete = constants.%assoc0.3fa]
// CHECK:STDOUT:     %rewrite.payload.loc12_33.1: <rewrite_target_payload> = rewrite_target_payload constants.%.Self.frozen.493, @Z [symbolic_self = constants.%rewrite.payload.084]
// CHECK:STDOUT:     %rewrite.elem0.loc12_33.1: type = rewrite_target %rewrite.payload.loc12_33.1, element0 [symbolic_self = constants.%rewrite.elem0.7aa]
// CHECK:STDOUT:     %C.ref: %C.type = name_ref C, file.%C.decl [concrete = constants.%C.generic]
// CHECK:STDOUT:     %.Self.ref.loc12_41: %Z.type = name_ref .Self, %.Self.frozen.loc12_27 [symbolic_self = constants.%.Self.frozen.493]
// CHECK:STDOUT:     %.Self.as_type.loc12_46: type = facet_access_type %.Self.ref.loc12_41 [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:     %facet_value.loc12_46: %facet_type = facet_value %.Self.as_type.loc12_46, (constants.%Y.lookup_impl_witness.8af, constants.%.67f) [symbolic_self = constants.%facet_value.24b]
// CHECK:STDOUT:     %.loc12_46: %facet_type = converted %.Self.ref.loc12_41, %facet_value.loc12_46 [symbolic_self = constants.%facet_value.24b]
// CHECK:STDOUT:     %C.loc12_46.1: type = class_type @C, @C(constants.%facet_value.24b) [symbolic_self = constants.%C.b56]
// CHECK:STDOUT:     %rewrite.loc12_37.1 = requirement_rewrite %rewrite.elem0.loc12_33.1, %C.loc12_46.1 [concrete]
// CHECK:STDOUT:     %rewrite.payload.loc12_33.2: <rewrite_target_payload> = rewrite_target_payload constants.%.Self, @Z [symbolic_self = constants.%rewrite.payload.5cf]
// CHECK:STDOUT:     %rewrite.elem0.loc12_33.2: type = rewrite_target %rewrite.payload.loc12_33.2, element0 [symbolic_self = constants.%rewrite.elem0.a8a]
// CHECK:STDOUT:     %C.loc12_46.2: type = class_type @C, @C(constants.%facet_value.81e) [symbolic_self = constants.%C.5fe]
// CHECK:STDOUT:     %rewrite.loc12_37.2 = requirement_rewrite %rewrite.elem0.loc12_33.2, %C.loc12_46.2 [concrete]
// CHECK:STDOUT:     %.loc12_27: type = where_expr [concrete = constants.%Z_where.type.157] {
// CHECK:STDOUT:       %base_facet_type = requirement_base_facet_type %Z.ref [concrete]
// CHECK:STDOUT:       %rewrite.loc12_37.2 = requirement_rewrite %rewrite.elem0.loc12_33.2, %C.loc12_46.2 [concrete]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %.loc12_17: type = splice_block %X.ref [concrete = constants.%X.type] {
// CHECK:STDOUT:       %.Self.frozen.loc12_15: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.e58]
// CHECK:STDOUT:       %X.ref: type = name_ref X, file.%X.decl [concrete = constants.%X.type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %U.loc12_15.1: %X.type = symbolic_binding U, 0 [symbolic = %U.loc12_15.2 (constants.%U)]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc12: <witness> = impl_self_witness @U.as_type.as.Z.impl.%.loc12_20, @Z [symbolic = @U.as_type.as.Z.impl.%.loc12_48 (constants.%.f54)]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic impl @U.as_type.as.Z.impl(%U.loc12_15.1: %X.type) {
// CHECK:STDOUT:   %U.patt.loc12_15.2: %pattern_type.c92 = symbolic_binding_pattern U, 0 [symbolic = %U.patt.loc12_15.2 (constants.%U.patt)]
// CHECK:STDOUT:   %U.loc12_15.2: %X.type = symbolic_binding U, 0 [symbolic = %U.loc12_15.2 (constants.%U)]
// CHECK:STDOUT:   %U.as_type.loc12_20.2: type = facet_access_type %U.loc12_15.2 [symbolic = %U.as_type.loc12_20.2 (constants.%U.as_type)]
// CHECK:STDOUT:   %.loc12_48: <witness> = impl_self_witness %U.loc12_15.2, @Z [symbolic = %.loc12_48 (constants.%.f54)]
// CHECK:STDOUT:   %Z.impl_witness.loc12_48.2: <witness> = impl_witness %Z.impl_witness_table, @U.as_type.as.Z.impl(%U.loc12_15.2) [symbolic = %Z.impl_witness.loc12_48.2 (constants.%Z.impl_witness)]
// CHECK:STDOUT:   %Y.lookup_impl_witness: <witness> = lookup_impl_witness %U.loc12_15.2, @Y [symbolic = %Y.lookup_impl_witness (constants.%Y.lookup_impl_witness.44f)]
// CHECK:STDOUT:   %facet_value.loc12_27: %facet_type = facet_value %U.as_type.loc12_20.2, (%Y.lookup_impl_witness, %Z.impl_witness.loc12_48.2) [symbolic = %facet_value.loc12_27 (constants.%facet_value.143)]
// CHECK:STDOUT:   %C.loc12_27: type = class_type @C, @C(%facet_value.loc12_27) [symbolic = %C.loc12_27 (constants.%C.723)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:
// CHECK:STDOUT:   impl: %.loc12_20 as %Z.ref {
// CHECK:STDOUT:     %Z.impl_witness_table = impl_witness_table (%impl_witness_assoc_constant), @U.as_type.as.Z.impl [concrete]
// CHECK:STDOUT:     %Z.impl_witness.loc12_48.1: <witness> = impl_witness %Z.impl_witness_table, @U.as_type.as.Z.impl(constants.%U) [symbolic = %Z.impl_witness.loc12_48.2 (constants.%Z.impl_witness)]
// CHECK:STDOUT:     %impl_witness_assoc_constant: type = impl_witness_assoc_constant constants.%C.723 [symbolic = %C.loc12_27 (constants.%C.723)]
// CHECK:STDOUT:
// CHECK:STDOUT:   !members:
// CHECK:STDOUT:     extend %Z.ref
// CHECK:STDOUT:     witness = %Z.impl_witness.loc12_48.1
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @U.as_type.as.Z.impl(constants.%U) {
// CHECK:STDOUT:   %U.patt.loc12_15.2 => constants.%U.patt
// CHECK:STDOUT:   %U.loc12_15.2 => constants.%U
// CHECK:STDOUT:   %U.as_type.loc12_20.2 => constants.%U.as_type
// CHECK:STDOUT:   %.loc12_48 => constants.%.f54
// CHECK:STDOUT:   %Z.impl_witness.loc12_48.2 => constants.%Z.impl_witness
// CHECK:STDOUT:   %Y.lookup_impl_witness => constants.%Y.lookup_impl_witness.44f
// CHECK:STDOUT:   %facet_value.loc12_27 => constants.%facet_value.143
// CHECK:STDOUT:   %C.loc12_27 => constants.%C.723
// CHECK:STDOUT: }
// CHECK:STDOUT:
